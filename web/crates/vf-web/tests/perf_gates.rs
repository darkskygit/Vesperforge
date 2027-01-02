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
        mod_primary: false,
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
    // An empty session starts as a team. This gate sends a single agent's prompt, picked from the
    // last row of the permission menu.
    let closed = frame(&mut app, 0);
    click(&mut app, &closed, "composer:perm_menu", false);
    let menu = frame(&mut app, 400);
    click(&mut app, &menu, "launchpad:mode", false);
    let launchpad = frame(&mut app, 1_000);
    assert!(launchpad.composer_placeholder != "Brief the team", "the switch row picked a single agent");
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
    thought_measures: Cell<usize>,
}

impl TextMeasurer for CountingMeasurer {
    fn measure_width(&self, text: &str, size: f32, mono: bool, weight: FontWeight) -> f32 {
        if text.starts_with("Review marker ") && !text.starts_with("Review marker 200.") {
            self.history_reflows.set(self.history_reflows.get() + 1);
        }
        if text.contains("ThoughtLine") {
            self.thought_measures.set(self.thought_measures.get() + 1);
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
    app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 1, shift: false, mod_primary: false, button: 0, touch: false });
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

fn long_thought_body(lines: usize) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(lines * 68);
    for i in 1..=lines {
        writeln!(s, "ThoughtLine{i:05} analyzing state transition and verifying layout invariants.").unwrap();
    }
    s
}

#[test]
fn pg8_long_thought_5000_lines_virtualized_and_cached() {
    let body = long_thought_body(5_000);
    let snapshot: PathSnapshot = serde_json::from_value(json!({
        "addr": {"session": "thought5k", "branch": "main"},
        "head": 3, "rev": 1, "last_seq": 1, "title": "Long thought",
        "nodes": [
            {"id": 1, "session_uid": "thought5k", "parent_id": null, "kind": "user", "body": "Explain deeply.", "created_ms": 1000},
            {"id": 2, "session_uid": "thought5k", "parent_id": 1, "kind": "reasoning", "body": body, "created_ms": 2000, "meta": {"duration_ms": 6000}},
            {"id": 3, "session_uid": "thought5k", "parent_id": 2, "kind": "assistant", "body": "Done.", "created_ms": 3000}
        ]
    }))
    .expect("valid snapshot");

    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.load_path_snapshot(snapshot);

    // 1. Collapsed state: 0 string clone, 0 thought measure_width calls
    let collapsed_turns = vf_web::bridge::build_stream_turns(&app.state, 3_000);
    let Some(TurnBlock::Thought { detail, .. }) = collapsed_turns[0].blocks.first() else {
        panic!("missing thought block");
    };
    assert!(detail.as_str().is_empty() && !detail.is_empty(), "collapsed thought must not clone body");

    let measure = CountingMeasurer::default();
    let mut fold = StreamFold::default();
    let mut scene0 = SceneBuilder::new(1440.0, 900.0, 2.0);
    render_work_stream(
        &mut scene0, &Palette2026::for_mode(ThemeMode::Light), &measure, LONG_STAGE, 0.0,
        &collapsed_turns, Some(1), None, &mut fold, &mut Vec::new(), 3_500, false, LONG_BOTTOM_PAD, false,
        false, Keycaps::default(), true, None,
    );
    assert_eq!(measure.thought_measures.get(), 0, "collapsed thought must do 0 measure_width calls");

    // 2. Open state: warm 1 frame, then steady + inner scroll = 0 thought measures & <= 13 draws
    app.state.open_thought_nodes.insert(2);
    let turns = vf_web::bridge::build_stream_turns(&app.state, 3_000);
    fold.toggle_step(2, 3_600);
    let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
    render_work_stream(
        &mut scene, &Palette2026::for_mode(ThemeMode::Light), &measure, LONG_STAGE, 0.0,
        &turns, None, None, &mut fold, &mut Vec::new(), 4_000, false, LONG_BOTTOM_PAD, false,
        false, Keycaps::default(), true, None,
    );
    let open_frame = scene.finish();
    let thought_draws = open_frame.commands.iter().filter(|cmd| {
        matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.starts_with("ThoughtLine"))
    }).count();
    assert!(thought_draws > 0 && thought_draws <= 13, "expected <= 13 virtualized thought draws, got {thought_draws}");
    assert!(!open_frame.commands.iter().any(|cmd| {
        matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.contains("more lines"))
    }), "thought must not render 'more lines'");

    // Steady open frame must do 0 new width measurements and 0 thought measures
    measure.new_widths.set(0);
    measure.thought_measures.set(0);
    let mut scene2 = SceneBuilder::new(1440.0, 900.0, 2.0);
    render_work_stream(
        &mut scene2, &Palette2026::for_mode(ThemeMode::Light), &measure, LONG_STAGE, 0.0,
        &turns, None, None, &mut fold, &mut Vec::new(), 4_016, false, LONG_BOTTOM_PAD, false,
        false, Keycaps::default(), true, None,
    );
    assert_eq!(measure.new_widths.get(), 0, "steady open thought frame measured new widths");
    assert_eq!(measure.thought_measures.get(), 0, "steady open thought frame re-measured thought");

    // 3. Closing spring transition frame: 0 thought measures & <= 13 draws
    fold.toggle_step(2, 4_032);
    measure.thought_measures.set(0);
    let mut closing_scene = SceneBuilder::new(1440.0, 900.0, 2.0);
    render_work_stream(
        &mut closing_scene, &Palette2026::for_mode(ThemeMode::Light), &measure, LONG_STAGE, 0.0,
        &turns, None, None, &mut fold, &mut Vec::new(), 4_080, false, LONG_BOTTOM_PAD, false,
        false, Keycaps::default(), true, None,
    );
    let closing_frame = closing_scene.finish();
    let closing_draws = closing_frame.commands.iter().filter(|cmd| {
        matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.starts_with("ThoughtLine"))
    }).count();
    assert_eq!(measure.thought_measures.get(), 0, "closing spring must do 0 thought measure_width calls");
    assert!(closing_draws <= 13, "closing spring drew {closing_draws} thought lines");

    // 4. Streaming append 80B: only measures tail paragraph (<= 4 lines) & draws <= 13 lines
    let mut live_turns = turns.clone();
    if let TurnBlock::Thought { node_id, detail, live, .. } = &mut live_turns[0].blocks[0] {
        *node_id = 0;
        *live = true;
        let base = format!("{}TailLineStart ", body);
        *detail = vf_web::stream::ThoughtText::open(base);
    }
    let mut live_fold = StreamFold::default();
    live_fold.steps.insert(0);
    let mut warm_live = SceneBuilder::new(1440.0, 900.0, 2.0);
    render_work_stream(
        &mut warm_live, &Palette2026::for_mode(ThemeMode::Light), &measure, LONG_STAGE, 0.0,
        &live_turns, None, None, &mut live_fold, &mut Vec::new(), 5_000, false, LONG_BOTTOM_PAD, false,
        false, Keycaps::default(), true, None,
    );
    if let TurnBlock::Thought { detail, .. } = &mut live_turns[0].blocks[0] {
        let mut appended = detail.as_str().to_owned();
        appended.push_str("appending eighty bytes of streaming reasoning delta to verify incremental wrap!!");
        *detail = vf_web::stream::ThoughtText::open(appended);
    }
    measure.thought_measures.set(0);
    let mut delta_scene = SceneBuilder::new(1440.0, 900.0, 2.0);
    render_work_stream(
        &mut delta_scene, &Palette2026::for_mode(ThemeMode::Light), &measure, LONG_STAGE, 0.0,
        &live_turns, None, None, &mut live_fold, &mut Vec::new(), 5_016, false, LONG_BOTTOM_PAD, false,
        false, Keycaps::default(), true, None,
    );
    let delta_frame = delta_scene.finish();
    let delta_draws = delta_frame.commands.iter().filter(|cmd| {
        matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.starts_with("ThoughtLine") || text.starts_with("TailLineStart"))
    }).count();
    assert_eq!(measure.thought_measures.get(), 0, "streaming append must not re-measure earlier ThoughtLine paragraphs");
    assert!(delta_draws > 0 && delta_draws <= 13, "streaming append drew {delta_draws} thought lines");

    // 5. Coarse pointer: no nested scroll hit region, shows bottom tail
    let mut coarse_app = VfWebApp::new(ThemeMode::Light, false);
    coarse_app.set_input_modality(InputModality { coarse_pointer: true, can_hover: false, ..InputModality::default() });
    coarse_app.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "thought5k", "branch": "main"},
        "head": 3, "rev": 1, "last_seq": 1, "title": "Long thought",
        "nodes": [
            {"id": 1, "session_uid": "thought5k", "parent_id": null, "kind": "user", "body": "Explain deeply.", "created_ms": 1000},
            {"id": 2, "session_uid": "thought5k", "parent_id": 1, "kind": "reasoning", "body": body, "created_ms": 2000, "meta": {"duration_ms": 6000}},
            {"id": 3, "session_uid": "thought5k", "parent_id": 2, "kind": "assistant", "body": "Done.", "created_ms": 3000}
        ]
    })).unwrap());
    coarse_app.fold.toggle_step(2, 6_000);
    let coarse_frame = frame(&mut coarse_app, 6_200);
    assert!(!coarse_frame.scene.hit_regions.iter().any(|h| h.action == "thought:scroll"), "coarse pointer must not register nested thought scroll");
    assert!(coarse_frame.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.contains("ThoughtLine05000"))), "coarse pointer must show bottom tail");
}

#[test]
fn pg9_fast_bash_under_400ms_and_600ms_hold_state_machine() {
    let snapshot: PathSnapshot = serde_json::from_value(json!({
        "addr": {"session": "fastbash", "branch": "main"},
        "head": 2, "rev": 1, "last_seq": 1, "title": "Fast bash",
        "nodes": [
            {"id": 1, "session_uid": "fastbash", "parent_id": null, "kind": "user", "body": "Run quick command.", "created_ms": 1000},
            {"id": 2, "session_uid": "fastbash", "parent_id": 1, "kind": "tool_call", "body": "", "created_ms": 1000,
             "meta": {"tool": "bash", "args": {"command": "echo hi"}}}
        ]
    }))
    .expect("valid snapshot");
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.load_path_snapshot(snapshot);
    stream_event(&mut app, json!({
        "type": "run_state", "session_uid": "fastbash", "branch_id": "main",
        "run_id": 1, "epoch": 1, "phase": "running"
    }));
    stream_event(&mut app, json!({
        "type": "tool_call_updated", "session_uid": "fastbash", "branch_id": "main",
        "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "intent"
    }));
    stream_event(&mut app, json!({
        "type": "exec_output_delta", "session_uid": "fastbash", "branch_id": "main",
        "call_node_id": 2, "chunk": "LIVE_BASH_LINE\n"
    }));

    let has_tail = |f: &RenderedAppFrame| {
        f.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.contains("LIVE_BASH_LINE")))
    };

    // 0ms & 399ms: stays TurnBlock::Tool, 0 tail shown, timer scheduled for 400ms
    let turns = vf_web::bridge::build_stream_turns(&app.state, 1_399);
    assert!(turns[0].blocks.iter().any(|b| matches!(b, TurnBlock::Tool(_))));
    let f0 = frame(&mut app, 1_000);
    assert!(!has_tail(&f0), "0ms must not show live tail");
    assert!(f0.next_timer_ms.is_some(), "0ms must schedule wake for 400ms threshold");
    let f399 = frame(&mut app, 1_399);
    assert!(!has_tail(&f399), "399ms must not show live tail");
    assert_eq!(f399.next_timer_ms, Some(1), "399ms must schedule 1ms wake to 400ms");

    // 400ms: tail opens!
    let f400 = frame(&mut app, 1_400);
    assert!(has_tail(&f400), "400ms must expand live tail");

    // Tool completes at 1_500ms (< 1_400 + 600 = 2_000ms): must hold until 2_000ms!
    stream_event(&mut app, json!({
        "type": "tool_call_updated", "session_uid": "fastbash", "branch_id": "main",
        "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "done"
    }));
    let f_done = frame(&mut app, 1_500);
    assert!(has_tail(&f_done), "done at 500ms must hold tail until t_open + 600ms");
    let f599 = frame(&mut app, 1_999);
    assert!(has_tail(&f599), "t_open + 599ms must still hold tail");
    assert_eq!(f599.next_timer_ms, Some(1), "t_open + 599ms must schedule 1ms wake");

    // t_open + 600ms (2_000ms): collapses cleanly (instant with reduced_motion)
    let f600 = frame(&mut app, 2_000);
    assert!(!has_tail(&f600), "t_open + 600ms must close live tail");

    // Fast command finishing at 350ms (< 400ms) never expands at all
    let mut fast = VfWebApp::new(ThemeMode::Light, false);
    fast.set_reduced_motion(true);
    fast.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "fast2", "branch": "main"},
        "head": 2, "rev": 1, "last_seq": 1, "title": "Fast 2",
        "nodes": [
            {"id": 1, "session_uid": "fast2", "parent_id": null, "kind": "user", "body": "Quick.", "created_ms": 1000},
            {"id": 2, "session_uid": "fast2", "parent_id": 1, "kind": "tool_call", "body": "", "created_ms": 1000,
             "meta": {"tool": "bash", "args": {"command": "true"}}}
        ]
    })).unwrap());
    stream_event(&mut fast, json!({"type": "run_state", "session_uid": "fast2", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "running"}));
    stream_event(&mut fast, json!({"type": "tool_call_updated", "session_uid": "fast2", "branch_id": "main", "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "intent"}));
    stream_event(&mut fast, json!({"type": "exec_output_delta", "session_uid": "fast2", "branch_id": "main", "call_node_id": 2, "chunk": "LIVE_BASH_LINE\n"}));
    assert!(!has_tail(&frame(&mut fast, 1_200)));
    stream_event(&mut fast, json!({"type": "tool_call_updated", "session_uid": "fast2", "branch_id": "main", "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "done"}));
    assert!(!has_tail(&frame(&mut fast, 1_350)));
    assert!(!has_tail(&frame(&mut fast, 1_500)));

    // Manual expand stays open after tool completion and shows up to 14 lines
    let fourteen_lines: String = (1..=16).map(|i| format!("MANUAL_LINE_{i:02}\n")).collect();
    fast.fold.toggle_step(2, 1_600);
    stream_event(&mut fast, json!({
        "type": "node_committed", "session_uid": "fast2", "branch_id": "main",
        "node": {"id": 3, "session_uid": "fast2", "parent_id": 2, "kind": "tool_result", "call_node_id": 2,
                 "body": fourteen_lines, "created_ms": 1650, "meta": {"tool": "bash", "status": "done", "is_error": false, "duration_ms": 50}}
    }));
    let manual = frame(&mut fast, 2_500);
    assert!(fast.fold.steps.contains(&2), "manually opened step must remain open after completion");
    let manual_lines = manual.scene.commands.iter().filter(|cmd| {
        matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.starts_with("MANUAL_LINE_"))
    }).count();
    assert_eq!(manual_lines, 14, "manual expand must show 14 tail lines, got {manual_lines}");

    // Auto live tail caps at 5 lines, shows >=1s running elapsed time, and leaves 0 timers at rest
    // across both multi-step Work folding (bash -> read) and final-step bash -> Exposed transitions.
    let mut elapsed_app = VfWebApp::new(ThemeMode::Light, false);
    elapsed_app.set_reduced_motion(true);
    elapsed_app.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "elap", "branch": "main"},
        "head": 2, "rev": 1, "last_seq": 1, "title": "Elapsed",
        "nodes": [
            {"id": 1, "session_uid": "elap", "parent_id": null, "kind": "user", "body": "Run.", "created_ms": 1000},
            {"id": 2, "session_uid": "elap", "parent_id": 1, "kind": "tool_call", "body": "", "created_ms": 1000,
             "meta": {"tool": "bash", "args": {"command": "cargo test"}}}
        ]
    })).unwrap());
    let ten_lines: String = (1..=10).map(|i| format!("TAIL_LINE_{i:02}\n")).collect();
    stream_event(&mut elapsed_app, json!({"type": "run_state", "session_uid": "elap", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "running"}));
    stream_event(&mut elapsed_app, json!({"type": "tool_call_updated", "session_uid": "elap", "branch_id": "main", "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "intent"}));
    stream_event(&mut elapsed_app, json!({"type": "exec_output_delta", "session_uid": "elap", "branch_id": "main", "call_node_id": 2, "chunk": ten_lines}));
    let f900 = frame(&mut elapsed_app, 1_900);
    let auto_tail_lines = f900.scene.commands.iter().filter(|cmd| {
        matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.starts_with("TAIL_LINE_"))
    }).count();
    assert_eq!(auto_tail_lines, 5, "auto live tail must cap at 5 lines, got {auto_tail_lines}");
    assert!(!f900.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == "1s")), "<1000ms must not display running elapsed time");
    let f1000 = frame(&mut elapsed_app, 2_000);
    assert!(f1000.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == "1s")), ">=1000ms running bash must display 1s");

    // Multi-step Work transition: bash finishes and a read step starts so bash folds into Work.
    stream_event(&mut elapsed_app, json!({"type": "tool_call_updated", "session_uid": "elap", "branch_id": "main", "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "done"}));
    stream_event(&mut elapsed_app, json!({
        "type": "node_committed", "session_uid": "elap", "branch_id": "main",
        "node": {"id": 3, "session_uid": "elap", "parent_id": 2, "kind": "tool_result", "call_node_id": 2,
                 "body": "ok", "created_ms": 2100, "meta": {"tool": "bash", "status": "done", "is_error": false, "duration_ms": 1100}}
    }));
    stream_event(&mut elapsed_app, json!({
        "type": "node_committed", "session_uid": "elap", "branch_id": "main",
        "node": {"id": 4, "session_uid": "elap", "parent_id": 3, "kind": "tool_call", "body": "", "created_ms": 2150,
                 "meta": {"tool": "read", "args": {"path": "README.md"}}}
    }));
    stream_event(&mut elapsed_app, json!({
        "type": "node_committed", "session_uid": "elap", "branch_id": "main",
        "node": {"id": 5, "session_uid": "elap", "parent_id": 4, "kind": "tool_result", "call_node_id": 4,
                 "body": "hi", "created_ms": 2200, "meta": {"tool": "read", "status": "done", "is_error": false, "duration_ms": 50}}
    }));
    stream_event(&mut elapsed_app, json!({"type": "run_state", "session_uid": "elap", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "done"}));
    let work_settled = frame(&mut elapsed_app, 3_000);
    assert_eq!(work_settled.next_timer_ms, None, "multi-step Work settled state must have no orphan timers");
    assert_eq!(elapsed_app.compute_next_timer_ms(), None, "compute_next_timer_ms must be None after Work folds bash");

    // Final-step bash -> Exposed transition: turn ends right after bash so it becomes an Exposed card.
    let mut exp_app = VfWebApp::new(ThemeMode::Light, false);
    exp_app.set_reduced_motion(true);
    exp_app.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "exp", "branch": "main"},
        "head": 2, "rev": 1, "last_seq": 1, "title": "Exposed",
        "nodes": [
            {"id": 1, "session_uid": "exp", "parent_id": null, "kind": "user", "body": "Run.", "created_ms": 1000},
            {"id": 2, "session_uid": "exp", "parent_id": 1, "kind": "tool_call", "body": "", "created_ms": 1000,
             "meta": {"tool": "bash", "args": {"command": "echo done"}}}
        ]
    })).unwrap());
    stream_event(&mut exp_app, json!({"type": "run_state", "session_uid": "exp", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "running"}));
    stream_event(&mut exp_app, json!({"type": "tool_call_updated", "session_uid": "exp", "branch_id": "main", "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "intent"}));
    stream_event(&mut exp_app, json!({"type": "exec_output_delta", "session_uid": "exp", "branch_id": "main", "call_node_id": 2, "chunk": "done\n"}));
    frame(&mut exp_app, 1_500);
    stream_event(&mut exp_app, json!({"type": "tool_call_updated", "session_uid": "exp", "branch_id": "main", "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "done"}));
    stream_event(&mut exp_app, json!({
        "type": "node_committed", "session_uid": "exp", "branch_id": "main",
        "node": {"id": 3, "session_uid": "exp", "parent_id": 2, "kind": "tool_result", "call_node_id": 2,
                 "body": "done\n", "created_ms": 1600, "meta": {"tool": "bash", "status": "done", "is_error": false, "duration_ms": 600}}
    }));
    stream_event(&mut exp_app, json!({"type": "run_state", "session_uid": "exp", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "done"}));
    let exp_settled = frame(&mut exp_app, 2_500);
    assert_eq!(exp_settled.next_timer_ms, None, "bash -> Exposed settled frame must have no orphan timers");
    assert_eq!(exp_app.compute_next_timer_ms(), None, "compute_next_timer_ms must be None after bash -> Exposed");
}

#[test]
fn pg8b_thought_wheel_gesture_lock_and_commit_migration() {
    let body = long_thought_body(400);
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    let mut nodes = Vec::new();
    for i in 1..=20 {
        let u = (i - 1) * 2 + 1;
        let a = u + 1;
        nodes.push(json!({"id": u, "session_uid": "lock", "parent_id": (u > 1).then_some(u - 1), "kind": "user", "body": format!("Prompt {i}"), "created_ms": u * 100}));
        nodes.push(json!({"id": a, "session_uid": "lock", "parent_id": u, "kind": "assistant", "body": format!("Reply {i}\n\nMore text for turn {i}."), "created_ms": a * 100}));
    }
    nodes.push(json!({"id": 41, "session_uid": "lock", "parent_id": 40, "kind": "user", "body": "Long thought turn", "created_ms": 4100}));
    nodes.push(json!({"id": 42, "session_uid": "lock", "parent_id": 41, "kind": "reasoning", "body": body, "created_ms": 4200, "meta": {"duration_ms": 2000}}));
    nodes.push(json!({"id": 43, "session_uid": "lock", "parent_id": 42, "kind": "assistant", "body": "Final answer.", "created_ms": 4300}));
    app.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "lock", "branch": "main"},
        "head": 43, "rev": 1, "last_seq": 1, "title": "Wheel lock", "nodes": nodes,
    })).unwrap());
    app.fold.toggle_step(42, 1_000);
    frame(&mut app, 1_000);
    let open = frame(&mut app, 1_016);
    let box_rect = hit_rect(&open, "thought:scroll");
    let cx = box_rect.x + box_rect.w * 0.5;
    let cy = box_rect.y + box_rect.h * 0.5;

    // Starts at bottom: new gesture (>150ms) scrolling UP scrolls the thought box, not timeline
    let tl_before = app.transcript_scroll.scroll_y;
    app.set_now_ms(1_300);
    app.dispatch_ui_event(UiEvent::Wheel { x: cx, y: cy, delta_x: 0.0, delta_y: -80.0, delta_mode: 0 });
    assert_eq!(app.transcript_scroll.scroll_y, tl_before, "thought box must consume upward scroll");

    // Scroll back to bottom within the same gesture (<150ms), then extra downward delta must NOT chain to timeline
    app.set_now_ms(1_350);
    app.dispatch_ui_event(UiEvent::Wheel { x: cx, y: cy, delta_x: 0.0, delta_y: 200.0, delta_mode: 0 });
    app.set_now_ms(1_400);
    app.dispatch_ui_event(UiEvent::Wheel { x: cx, y: cy, delta_x: 0.0, delta_y: 200.0, delta_mode: 0 });
    assert_eq!(app.transcript_scroll.scroll_y, tl_before, "same gesture hitting bottom edge must not chain to timeline");

    // Start a gesture on timeline outside the thought box, then move over the thought box within 150ms: timeline keeps it
    app.set_now_ms(1_700);
    app.dispatch_ui_event(UiEvent::Wheel { x: cx, y: 100.0, delta_x: 0.0, delta_y: -60.0, delta_mode: 0 });
    let tl_after_first = app.transcript_scroll.scroll_y;
    assert!(tl_after_first < tl_before, "timeline scrolled up");
    app.set_now_ms(1_750);
    app.dispatch_ui_event(UiEvent::Wheel { x: cx, y: cy, delta_x: 0.0, delta_y: -60.0, delta_mode: 0 });
    assert!(app.transcript_scroll.scroll_y < tl_after_first, "latched timeline gesture crossing thought box must stay on timeline");

    // Dragging inside the expanded thought:scroll viewport selects reasoning text
    app.set_now_ms(1_900);
    app.dispatch_ui_event(UiEvent::PointerDown { x: box_rect.x + 8.0, y: box_rect.y + 12.0, button: 0, clicks: 1, shift: false, mod_primary: false, touch: false });
    app.dispatch_ui_event(UiEvent::PointerMove { x: box_rect.x + 220.0, y: box_rect.y + 36.0 });
    app.dispatch_ui_event(UiEvent::PointerUp { x: box_rect.x + 220.0, y: box_rect.y + 36.0 });
    assert!(!app.selected_text().trim().is_empty(), "dragging inside thought:scroll must produce a non-empty text selection");

    // Streaming reasoning (sentinel 0) migrates open state to committed node id on NodeCommitted(Reasoning)
    let mut live_app = VfWebApp::new(ThemeMode::Light, false);
    live_app.set_reduced_motion(true);
    live_app.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "mig", "branch": "main"},
        "head": 1, "rev": 1, "last_seq": 1, "title": "Migrate",
        "nodes": [{"id": 1, "session_uid": "mig", "parent_id": null, "kind": "user", "body": "Think.", "created_ms": 1000}]
    })).unwrap());
    stream_event(&mut live_app, json!({"type": "run_state", "session_uid": "mig", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "running"}));
    stream_event(&mut live_app, json!({"type": "reasoning_delta", "session_uid": "mig", "branch_id": "main", "run_id": 1, "epoch": 1, "delta": "Step 1\nStep 2"}));
    live_app.fold.toggle_step(0, 1_100);
    frame(&mut live_app, 1_100);
    assert!(live_app.fold.steps.contains(&0));
    stream_event(&mut live_app, json!({
        "type": "node_committed", "session_uid": "mig", "branch_id": "main",
        "node": {"id": 2, "session_uid": "mig", "parent_id": 1, "kind": "reasoning", "body": "Step 1\nStep 2", "created_ms": 1200}
    }));
    assert!(!live_app.fold.steps.contains(&0) && live_app.fold.steps.contains(&2), "NodeCommitted(Reasoning) must migrate sentinel 0 to node id 2");
}

#[test]
fn pg9b_non_sticky_live_tail_collapse_anchors_viewport() {
    let mut nodes = Vec::new();
    // Put a bash tool call in turn 1, followed by 15 turns so the viewport can scroll below it.
    nodes.push(json!({"id": 1, "session_uid": "anchor", "parent_id": null, "kind": "user", "body": "Run build.", "created_ms": 1000}));
    nodes.push(json!({"id": 2, "session_uid": "anchor", "parent_id": 1, "kind": "tool_call", "body": "", "created_ms": 1000,
        "meta": {"tool": "bash", "args": {"command": "cargo check"}}}));
    let mut prev = 2;
    for i in 2..=18 {
        let u = prev + 1;
        let a = u + 1;
        nodes.push(json!({"id": u, "session_uid": "anchor", "parent_id": prev, "kind": "user", "body": format!("Turn {i}"), "created_ms": i * 1000}));
        nodes.push(json!({"id": a, "session_uid": "anchor", "parent_id": u, "kind": "assistant", "body": format!("ANCHOR_MARKER_{i}\n\nParagraph text for turn {i}."), "created_ms": i * 1000 + 100}));
        prev = a;
    }
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "anchor", "branch": "main"},
        "head": prev, "rev": 1, "last_seq": 1, "title": "Anchor", "nodes": nodes,
    })).unwrap());
    stream_event(&mut app, json!({"type": "run_state", "session_uid": "anchor", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "running"}));
    stream_event(&mut app, json!({"type": "tool_call_updated", "session_uid": "anchor", "branch_id": "main", "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "intent"}));
    stream_event(&mut app, json!({"type": "exec_output_delta", "session_uid": "anchor", "branch_id": "main", "call_node_id": 2, "chunk": "line1\nline2\nline3\nline4\nline5\nline6\n"}));
    // Open live tail at 1400ms
    frame(&mut app, 1_400);
    // Scroll down into the middle of the stream (unpinned from bottom, above tail)
    app.transcript_scroll.follow_tail = false;
    app.transcript_scroll.scroll_y = 600.0;
    let before = frame(&mut app, 1_450);
    let marker_y = |f: &RenderedAppFrame| {
        f.scene.commands.iter().find_map(|cmd| match cmd {
            vf_gpui::scene::DrawCommand::Text { text, y, .. }
                if text.starts_with("ANCHOR_MARKER_") && *y >= 150.0 && *y <= 600.0 =>
            {
                Some((text.clone(), *y))
            }
            _ => None,
        })
    };
    let (m_text, y_before) = marker_y(&before).expect("visible anchor marker");
    // Complete tool and advance past 600ms hold so live tail collapses above viewport
    stream_event(&mut app, json!({"type": "tool_call_updated", "session_uid": "anchor", "branch_id": "main", "run_id": 1, "call_node_id": 2, "tool": "bash", "status": "done"}));
    let after = frame(&mut app, 2_050);
    let y_after = after.scene.commands.iter().find_map(|cmd| match cmd {
        vf_gpui::scene::DrawCommand::Text { text, y, .. } if *text == m_text => Some(*y),
        _ => None,
    }).expect("marker still visible after collapse");
    assert!((y_after - y_before).abs() <= 0.5, "non-sticky collapse drifted viewport: before={y_before} after={y_after}");
}

#[test]
fn pg8c_member_peek_open_thought_renders_and_scrolls_without_polluting_lead() {
    use vf_harness_proto::team::TeamSnapshot;
    use vf_web::inspector::RightStageMode;

    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    let team_snap: TeamSnapshot = serde_json::from_value(json!({
        "team": 7,
        "name": "Audit",
        "lead": "lead-1",
        "preset": "workspace_write",
        "allow_full_preset": true,
        "archived": false,
        "last_seq": 1,
        "members": [
            {"session": "lead-1", "name": "Lead", "lead": true, "status": "active", "role": "lead"},
            {"session": "worker-1", "name": "Worker", "lead": false, "status": "active", "role": "worker"}
        ]
    })).expect("valid team snapshot");
    app.load_team_snapshot(team_snap);
    app.right_stage = RightStageMode::MemberPeek { session_uid: "worker-1".to_owned() };
    let worker_body = long_thought_body(60);
    app.load_peek_stream(
        "worker-1",
        serde_json::from_value(json!({
            "addr": {"session": "worker-1", "branch": "main"},
            "head": 3, "rev": 1, "last_seq": 1, "title": "Worker",
            "nodes": [
                {"id": 1, "session_uid": "worker-1", "parent_id": null, "kind": "user", "body": "Inspect.", "created_ms": 1000},
                {"id": 2, "session_uid": "worker-1", "parent_id": 1, "kind": "reasoning", "body": worker_body, "created_ms": 1200, "meta": {"duration_ms": 1200}},
                {"id": 3, "session_uid": "worker-1", "parent_id": 2, "kind": "assistant", "body": "Checked.", "created_ms": 2000}
            ]
        })).unwrap(),
    );
    let initial = frame(&mut app, 2_000);
    // Latest step opens by default in MemberPeek, so clicking collapses it and clicking again reopens it.
    let toggle = hit_rect(&initial, "team:peek_step");
    let tx = toggle.x + toggle.w * 0.5;
    let ty = toggle.y + toggle.h * 0.5;
    app.dispatch_ui_event(UiEvent::PointerDown { x: tx, y: ty, button: 0, clicks: 1, shift: false, mod_primary: false, touch: false });
    app.dispatch_ui_event(UiEvent::PointerUp { x: tx, y: ty });
    let closed = frame(&mut app, 2_050);
    assert!(
        !closed.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.contains("ThoughtLine00060"))),
        "clicking team:peek_step collapses the followed latest thought"
    );
    let reopen = hit_rect(&closed, "team:peek_step");
    let rx = reopen.x + reopen.w * 0.5;
    let ry = reopen.y + reopen.h * 0.5;
    app.dispatch_ui_event(UiEvent::PointerDown { x: rx, y: ry, button: 0, clicks: 1, shift: false, mod_primary: false, touch: false });
    app.dispatch_ui_event(UiEvent::PointerUp { x: rx, y: ry });
    let opened = frame(&mut app, 2_100);
    assert!(
        opened.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.contains("ThoughtLine00060"))),
        "MemberPeek expanded thought must render reasoning lines instead of blank body"
    );
    assert!(!app.state.open_thought_nodes.contains(&2), "MemberPeek open thought must not pollute lead open_thought_nodes");
    let scroll_r = hit_rect(&opened, "team:peek_thought_scroll");
    app.set_now_ms(2_400);
    app.dispatch_ui_event(UiEvent::Wheel { x: scroll_r.x + 12.0, y: scroll_r.y + 12.0, delta_x: 0.0, delta_y: -120.0, delta_mode: 0 });
    let scrolled = frame(&mut app, 2_416);
    assert!(
        !scrolled.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text.contains("ThoughtLine00060"))),
        "wheel inside team:peek_thought_scroll must scroll the peek thought viewport upward"
    );
}

#[test]
fn pg7b_streaming_tool_drafts_auto_expand_member_peek_and_zero_history_reflows() {
    use vf_harness_proto::team::TeamSnapshot;
    use vf_web::inspector::RightStageMode;

    // 1. 200-turn stream stays at 0 history reflows while 4 parallel streaming tools update.
    let snapshot = streaming_snapshot(rich_stream_snapshot("stream", 200), 200);
    let mut running = rich_stream_app(snapshot, 200);
    start_stream(&mut running, "Inspecting in parallel.");
    let measure = CountingMeasurer::default();
    let turns = vf_web::bridge::build_stream_turns(&running.state, 0);
    let mut fold = running.fold.clone();
    let (full, _) = measure_stream(&mut fold, &turns, &measure, 0.0, 2_000);
    let tail = (full.total_h - LONG_STAGE.h).max(0.0);
    measure_stream(&mut fold, &turns, &measure, tail, 2_016);
    frame(&mut running, 2_000);
    frame(&mut running, 2_016);
    for i in 0..20 {
        let bytes = 64 + i * 128;
        stream_event(&mut running, json!({
            "type": "tool_call_draft", "session_uid": "stream", "branch_id": "main",
            "run_id": 7, "epoch": 1,
            "calls": [
                {"call_id": "c1", "tool": "read", "summary": "src/a.rs", "arg_bytes": 48, "done": true},
                {"call_id": "c2", "tool": "search", "summary": "needle in src", "arg_bytes": 96, "done": true},
                {"call_id": "c3", "tool": "bash", "summary": "cargo test", "arg_bytes": bytes, "done": false},
                {"call_id": "c4", "tool": "start_member", "summary": format!("worker-{i}"), "arg_bytes": bytes + 512, "done": false}
            ]
        }));
        let rendered = frame(&mut running, 3_000 + i * 16);
        assert!(rendered.scene.commands.len() <= 400, "tool draft frame {i} exceeded draw budget");
        assert!(
            rendered.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == "src/a.rs")),
            "concurrent tail batch auto-expands on frame {i}"
        );
        let built = vf_web::bridge::build_stream_turns(&running.state, 3_000 + i * 16);
        assert!(!built.last().unwrap().show_caret, "prose caret hides while streaming tools");
        measure.history_reflows.set(0);
        measure_stream(&mut fold, &built, &measure, tail, 3_000 + i * 16);
        assert_eq!(measure.history_reflows.get(), 0, "tool draft {i} reflowed history");
    }
    // Manual collapse overrides auto-expand, and hides individual step rows on the rail.
    let built = vf_web::bridge::build_stream_turns(&running.state, 3_500);
    let last_turn = built.last().unwrap();
    let tail_ord = match vf_web::stream::layout_turn(last_turn).last() {
        Some(vf_web::stream::TurnPiece::Work(seg)) => seg.ordinal,
        other => panic!("expected tail Work segment, got {other:?}"),
    };
    let work_key = (last_turn.node_id, tail_ord);
    assert!(running.fold.is_work_open(work_key));
    running.fold.toggle_work(work_key, 3_500);
    assert!(!running.fold.is_work_open(work_key));
    let folded = frame(&mut running, 3_600);
    assert!(!folded.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == "src/a.rs")));

    // 2. MemberPeek ingests ToolCallDraft automatically without expanding non-expandable streaming rows.
    let mut team_app = VfWebApp::new(ThemeMode::Light, false);
    team_app.set_reduced_motion(true);
    let team_snap: TeamSnapshot = serde_json::from_value(json!({
        "team": 7, "name": "Audit", "lead": "lead-1", "preset": "workspace_write",
        "allow_full_preset": true, "archived": false, "last_seq": 1,
        "members": [
            {"session": "lead-1", "name": "Lead", "lead": true, "status": "active", "role": "lead"},
            {"session": "worker-1", "name": "Worker", "lead": false, "status": "active", "role": "worker"}
        ]
    })).unwrap();
    team_app.load_team_snapshot(team_snap);
    team_app.right_stage = RightStageMode::MemberPeek { session_uid: "worker-1".to_owned() };
    team_app.load_peek_stream("worker-1", serde_json::from_value(json!({
        "addr": {"session": "worker-1", "branch": "main"},
        "head": 1, "rev": 1, "last_seq": 1, "title": "Worker",
        "nodes": [{"id": 1, "session_uid": "worker-1", "parent_id": null, "kind": "user", "body": "Inspect.", "created_ms": 1000}]
    })).unwrap());
    team_app.ingest_peek_event("worker-1", serde_json::from_value(json!({
        "addr": {"session": "worker-1", "branch": "main"}, "run": 1, "seq": 2,
        "ev": {"type": "run_state", "session_uid": "worker-1", "branch_id": "main", "run_id": 1, "epoch": 1, "phase": "running"}
    })).unwrap());
    team_app.ingest_peek_event("worker-1", serde_json::from_value(json!({
        "addr": {"session": "worker-1", "branch": "main"}, "run": 1, "seq": null,
        "ev": {"type": "tool_call_draft", "session_uid": "worker-1", "branch_id": "main", "run_id": 1, "epoch": 1, "calls": [
            {"call_id": "w1", "tool": "start_member", "summary": "sub-worker", "arg_bytes": 512, "done": false}
        ]}
    })).unwrap());
    let peek = frame(&mut team_app, 2_000);
    assert!(
        peek.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == "sub-worker")),
        "MemberPeek renders streaming tool draft summary"
    );
    assert!(
        peek.scene.commands.iter().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == "512 B")),
        "MemberPeek renders streaming tool byte count"
    );
}
