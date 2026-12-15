use serde_json::json;
use vf_gpui::input::CursorKind;
use vf_gpui::theme::ThemeMode;
use vf_web::app::{RenderedAppFrame, UiEvent, VfWebApp};
use vf_web::state::{InputModality, PathSnapshot};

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
fn wide_turn_detail_opens_without_a_drawer_timer() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    load(&mut app, "detail", 1);
    frame(&mut app, 1_000);
    let settled = frame(&mut app, 2_000);
    click(&mut app, &settled, "turn:details", true);
    let opened = frame(&mut app, 2_000);
    assert!(opened.scene.hit_regions.iter().any(|hit| hit.action == "detail:back"));
    assert_eq!(opened.next_timer_ms, None);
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
    let before = frame(&mut app, 3_000);
    app.set_input_modality(InputModality {
        coarse_pointer: true,
        can_hover: false,
        ..InputModality::default()
    });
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
    assert!(frame(&mut app, 2_600).content_unchanged);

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
