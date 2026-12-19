use vf_gpui::anchor::DomAnchor;
use vf_gpui::input::CursorKind;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, FontWeight, SceneFrame};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::ThemeMode;
use vf_web::app::{ComposerDomTheme, RenderedAppFrame, UiEvent};
use vf_web::tokens::{HAIRLINE, Palette2026, R_DECK_BTN, TypeRole};

use super::{CARET_BLINK_MS, FocusTarget, ImeHostOp, KeyMods, TextInputHost};

struct FixedMeasurer(f32);

impl TextMeasurer for FixedMeasurer {
    fn measure_width(&self, text: &str, _size_px: f32, _mono: bool, _weight: FontWeight) -> f32 {
        text.chars().count() as f32 * self.0
    }
}

fn frame_with_anchors(anchors: Vec<DomAnchor>, composer_text: &str) -> RenderedAppFrame {
    let scene = SceneFrame {
        width: 1280.0,
        height: 800.0,
        dpr: 2.0,
        commands: Vec::new(),
        overlay: Vec::new(),
        hit_regions: Vec::new(),
        dom_anchors: anchors,
        cursor: CursorKind::Default,
        host: vf_gpui::scene::HostGeometry::default(),
        tooltips: std::collections::BTreeMap::new(),
        context_regions: Vec::new(),
    };
    RenderedAppFrame {
        scene,
        content_unchanged: false,
        content_damage: None,
        overlay_unchanged: false,
        scrim: None,
        float_plates: Vec::new(),
        composer_text: composer_text.to_owned(),
        composer_placeholder: "Ask anything".to_owned(),
        composer_disabled: false,
        composer_theme: ComposerDomTheme {
            foreground: "#111827".to_owned(),
            muted_foreground: "#6b7280".to_owned(),
            font_sans: "system-ui".to_owned(),
            font_size_px: 14.0,
            line_height_px: 22.0,
            ui_font_size_px: 13.0,
            mono_font_size_px: 13.0,
        },
        ephemeral_opacity: Some(1.0),
        safe_mode: false,
        title: "Vesperforge".to_owned(),
        security_dialog_open: false,
        reduced_motion: false,
        next_timer_ms: None,
        live_announcement: None,
        composer_clip: None,
        composer_scrolls: false,
        intents: Vec::new(),
        away: None,
    }
}

#[test]
fn ground_state_text_inserts_while_preedit_silences_keys_and_commit_inserts_once() {
    let m = FixedMeasurer(8.0);
    let mut host = TextInputHost::new();
    let frame = frame_with_anchors(
        vec![DomAnchor::composer(
            "vf-composer",
            Rect::new(40.0, 700.0, 600.0, 44.0),
            true,
        )],
        "",
    );
    let _ = host.sync_frame(&frame, ("s1", "main"), 100);
    assert_eq!(host.focus, FocusTarget::Composer);

    let key_out = host.handle_key_down(
        "a",
        Some("a"),
        KeyMods::default(),
        false,
        false,
        false,
        &m,
        110,
    );
    assert!(key_out.consumed);
    assert_eq!(host.composer.text, "a");
    assert!(key_out.ui_events.contains(&UiEvent::ComposerInput {
        text: "a".to_owned()
    }));

    let pre_evs = host.handle_ime_preedit("nihao".to_owned(), Some((0, 2)), 115);
    assert!(pre_evs.contains(&UiEvent::ComposerComposition { active: true }));
    assert!(pre_evs.contains(&UiEvent::ComposerInput {
        text: "anihao".to_owned()
    }));

    for key in ["Enter", "Escape", "/", "@", "ArrowUp", "ArrowDown"] {
        let out = host.handle_key_down(
            key,
            Some(key),
            KeyMods::default(),
            false,
            true,
            true,
            &m,
            120,
        );
        assert!(
            out.consumed && out.ui_events.is_empty() && !out.route_to_app,
            "key {key} leaked during preedit"
        );
    }

    let commit_evs = host.handle_ime_commit("你好".to_owned(), 130);
    assert_eq!(host.composer.text, "a你好");
    assert!(!host.is_composing());
    assert!(commit_evs.contains(&UiEvent::ComposerComposition { active: false }));
    assert!(commit_evs.contains(&UiEvent::ComposerInput {
        text: "a你好".to_owned()
    }));
}

#[test]
fn focus_switch_emits_reset_ime_and_commits_active_preedit() {
    let mut host = TextInputHost::new();
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
    let _ = host.sync_frame(
        &frame_with_anchors(vec![comp.clone()], ""),
        ("s1", "main"),
        100,
    );
    let _ = host.take_ime_ops();
    let _ = host.handle_ime_preedit("zhong".to_owned(), Some((0, 5)), 110);
    assert!(host.composer.is_composing());
    let cmdk = DomAnchor::ephemeral_input(
        "vf-cmdk",
        "palette",
        Rect::new(300.0, 120.0, 480.0, 36.0),
        "Type a command",
        "",
    );
    let evs = host.sync_frame(
        &frame_with_anchors(vec![comp, cmdk], ""),
        ("s1", "main"),
        120,
    );
    assert_eq!(host.focus, FocusTarget::Ephemeral);
    assert!(!host.composer.is_composing());
    assert_eq!(host.composer.text, "zhong");
    assert!(evs.contains(&UiEvent::ComposerComposition { active: false }));
    assert!(evs.contains(&UiEvent::ComposerInput {
        text: "zhong".to_owned()
    }));
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));
}

#[test]
fn window_unfocus_stops_caret_blink_timer_for_zero_idle_cpu() {
    let mut host = TextInputHost::new();
    let frame = frame_with_anchors(
        vec![DomAnchor::composer(
            "vf-composer",
            Rect::new(40.0, 700.0, 600.0, 44.0),
            true,
        )],
        "hello",
    );
    let _ = host.sync_frame(&frame, ("s1", "main"), 1000);
    assert_eq!(host.caret_blink_delay_ms(1000), Some(CARET_BLINK_MS));
    assert!(host.tick_caret_blink(1000 + CARET_BLINK_MS));
    let _ = host.set_window_focused(false, 2000);
    assert_eq!(host.caret_blink_delay_ms(2000), None);
    assert!(
        host.take_ime_ops()
            .contains(&ImeHostOp::SetImeAllowed(false))
    );
    let _ = host.set_window_focused(true, 3000);
    assert_eq!(host.caret_blink_delay_ms(3000), Some(CARET_BLINK_MS));
}

#[test]
fn multi_modifier_shortcuts_and_soft_wrap_arrows_respect_menus() {
    let m = FixedMeasurer(10.0);
    let mut host = TextInputHost::new();
    let frame = frame_with_anchors(
        vec![DomAnchor::composer(
            "vf-composer",
            Rect::new(40.0, 700.0, 65.0, 66.0),
            true,
        )],
        "hello world rust",
    );
    let _ = host.sync_frame(&frame, ("s1", "main"), 100);

    let opt_cmd_b = host.handle_key_down(
        "b",
        Some("b"),
        KeyMods {
            mod_primary: true,
            ctrl: false,
            alt: true,
            shift: false,
        },
        false,
        false,
        false,
        &m,
        110,
    );
    assert!(!opt_cmd_b.consumed && opt_cmd_b.route_to_app);

    let opt_enter = host.handle_key_down(
        "Enter",
        None,
        KeyMods {
            mod_primary: false,
            ctrl: false,
            alt: true,
            shift: false,
        },
        false,
        false,
        false,
        &m,
        115,
    );
    assert!(!opt_enter.consumed && opt_enter.route_to_app);

    let before = host.composer.cursor;
    let menu_up = host.handle_key_down(
        "ArrowUp",
        None,
        KeyMods::default(),
        false,
        true,
        false,
        &m,
        120,
    );
    assert!(menu_up.consumed);
    assert_eq!(host.composer.cursor, before);

    let free_up = host.handle_key_down(
        "ArrowUp",
        None,
        KeyMods::default(),
        false,
        false,
        false,
        &m,
        125,
    );
    assert!(free_up.consumed);
    assert!(host.composer.cursor < before);
    assert!(matches!(
        free_up.ui_events.first(),
        Some(UiEvent::ComposerKeyDown { inner: true, .. })
    ));
}

#[test]
fn cross_session_rename_cancels_previous_and_isolates_title() {
    let mut host = TextInputHost::new();
    let mut evs = Vec::new();
    host.begin_rename("s-a".to_owned(), &mut evs);
    let rename_a = DomAnchor::ephemeral_input(
        "vf-session-title",
        "session-title",
        Rect::new(20.0, 60.0, 200.0, 28.0),
        "Title",
        "Alpha",
    );
    let _ = host.sync_frame(
        &frame_with_anchors(vec![rename_a], ""),
        ("s-a", "main"),
        100,
    );
    let _ = host.handle_ime_commit(" edited".to_owned(), 110);

    host.begin_rename("s-b".to_owned(), &mut evs);
    assert!(evs.contains(&UiEvent::SessionTitleEdited {
        session_uid: "s-a".to_owned(),
        title: None,
    }));
    let rename_b = DomAnchor::ephemeral_input(
        "vf-session-title",
        "session-title",
        Rect::new(20.0, 100.0, 200.0, 28.0),
        "Title",
        "Beta",
    );
    let _ = host.sync_frame(
        &frame_with_anchors(vec![rename_b], ""),
        ("s-b", "main"),
        120,
    );
    assert_eq!(
        host.ephemeral.as_ref().map(|e| e.editor.text.as_str()),
        Some("Beta")
    );
}

#[test]
fn pointer_click_outside_blurs_composer_and_surface_click_returns_entrypoint() {
    let m = FixedMeasurer(8.0);
    let mut host = TextInputHost::new();
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
    let surf = DomAnchor::surface(
        "s1",
        "demo",
        "/plugins/demo/surfaces/index.html",
        Rect::new(40.0, 100.0, 300.0, 200.0),
        false,
    );
    let frame = frame_with_anchors(vec![comp, surf], "hi");
    let _ = host.sync_frame(&frame, ("s1", "main"), 100);
    assert_eq!(host.cursor_at(60.0, 710.0), Some(CursorKind::Text));
    assert_eq!(host.cursor_at(60.0, 150.0), Some(CursorKind::Pointer));

    let hit_surf = host.handle_pointer_down(60.0, 150.0, 1, false, &m, 110);
    assert!(hit_surf.consumed);
    assert_eq!(
        hit_surf.open_surface.as_deref(),
        Some("/plugins/demo/surfaces/index.html")
    );
    assert_eq!(host.focus, FocusTarget::None);

    let _ = host.sync_frame(&frame, ("s1", "main"), 120);
    assert_eq!(host.focus, FocusTarget::None);
}

#[test]
fn unfocus_security_dialog_and_ime_disabled_flush_preedit_idempotently_without_swallowing_keys() {
    let m = FixedMeasurer(8.0);
    let mut host = TextInputHost::new();
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
    let _ = host.sync_frame(
        &frame_with_anchors(vec![comp.clone()], "hi"),
        ("s1", "main"),
        100,
    );
    let _ = host.take_ime_ops();

    // Window blur commits active preedit instead of dropping it.
    let _ = host.handle_ime_preedit("nihao".to_owned(), Some((0, 5)), 110);
    let blur_evs = host.set_window_focused(false, 120);
    assert_eq!(host.composer.text, "hinihao");
    assert!(!host.is_composing());
    assert!(blur_evs.contains(&UiEvent::ComposerComposition { active: false }));
    assert!(blur_evs.contains(&UiEvent::ComposerInput {
        text: "hinihao".to_owned()
    }));
    assert!(
        host.take_ime_ops()
            .contains(&ImeHostOp::SetImeAllowed(false))
    );
    // Async Ime::Disabled arriving after blur is idempotent.
    assert!(host.handle_ime_disabled(125).is_empty());
    assert_eq!(host.composer.text, "hinihao");

    let _ = host.set_window_focused(true, 130);
    let _ = host.take_ime_ops();

    // Security dialog opening flushes preedit once. Follow-up Ime::Disabled does not double commit.
    let _ = host.handle_ime_preedit("sec".to_owned(), None, 140);
    let mut sec_frame = frame_with_anchors(vec![comp.clone()], "hinihaosec");
    sec_frame.security_dialog_open = true;
    let sec_evs = host.sync_frame(&sec_frame, ("s1", "main"), 150);
    assert_eq!(host.composer.text, "hinihaosec");
    assert!(!host.is_composing());
    assert!(sec_evs.contains(&UiEvent::ComposerComposition { active: false }));
    assert!(
        host.take_ime_ops()
            .contains(&ImeHostOp::SetImeAllowed(false))
    );
    assert!(host.handle_ime_disabled(155).is_empty());
    assert_eq!(host.composer.text, "hinihaosec");

    // Closing security dialog and switching IME via Ime::Disabled releases composing state so English keys work.
    let normal_frame = frame_with_anchors(vec![comp], "hinihaosec");
    let _ = host.sync_frame(&normal_frame, ("s1", "main"), 160);
    let _ = host.handle_ime_preedit("abc".to_owned(), Some((0, 3)), 170);
    assert!(host.is_composing());
    let disabled_evs = host.handle_ime_disabled(180);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "hinihaosecabc");
    assert!(disabled_evs.contains(&UiEvent::ComposerComposition { active: false }));

    let key_out = host.handle_key_down(
        "x",
        Some("x"),
        KeyMods::default(),
        false,
        false,
        false,
        &m,
        190,
    );
    assert!(key_out.consumed);
    assert_eq!(host.composer.text, "hinihaosecabcx");
}

#[test]
fn session_switch_resets_ime_and_clears_composing_without_polluting_next_draft() {
    let mut host = TextInputHost::new();
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
    let _ = host.sync_frame(
        &frame_with_anchors(vec![comp.clone()], "old"),
        ("s1", "main"),
        100,
    );
    let _ = host.take_ime_ops();
    let _ = host.handle_ime_preedit("pinyin".to_owned(), Some((0, 6)), 110);
    assert!(host.is_composing());

    let evs = host.sync_frame(
        &frame_with_anchors(vec![comp], "fresh"),
        ("s2", "main"),
        120,
    );
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "fresh");
    assert!(evs.contains(&UiEvent::ComposerComposition { active: false }));
    assert!(
        !evs.iter()
            .any(|e| matches!(e, UiEvent::ComposerInput { .. })),
        "session switch must not overwrite next session draft with stale composer input"
    );
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));
}

#[test]
fn edit_actions_and_same_box_click_flush_preedit_and_preserve_utf8_hit_testing() {
    let m = FixedMeasurer(10.0);
    let mut host = TextInputHost::new();
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
    let _ = host.sync_frame(
        &frame_with_anchors(vec![comp.clone()], "你好"),
        ("s1", "main"),
        100,
    );
    let _ = host.take_ime_ops();

    // Select All flushes preedit, resets IME, and selects entire committed text.
    let _ = host.handle_ime_preedit("世界".to_owned(), Some((0, 6)), 110);
    let sel_evs = host.select_all_active(115);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "你好世界");
    assert_eq!(host.composer.selection_range(), (0, "你好世界".len()));
    assert!(sel_evs.contains(&UiEvent::ComposerComposition { active: false }));
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));

    // Cut flushes preedit before cutting selection (here preedit replaces nothing after collapsing).
    host.composer.move_doc(true, false);
    let _ = host.handle_ime_preedit("测试".to_owned(), None, 120);
    let cut_res = host.cut_active_selection(125);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "你好世界测试");
    assert!(cut_res.is_some());
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));

    // Paste flushes preedit then appends pasted text.
    let _ = host.handle_ime_preedit("甲".to_owned(), None, 130);
    let paste_evs = host.paste_text("乙丙", 135);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "你好世界测试甲乙丙");
    assert!(paste_evs.contains(&UiEvent::ComposerInput {
        text: "你好世界测试甲乙丙".to_owned()
    }));
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));

    // Undo flushes preedit and undoes it cleanly.
    let _ = host.handle_ime_preedit("丁戊".to_owned(), None, 140);
    let _ = host.undo_active(145);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "你好世界测试甲乙丙");
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));

    // Insert composer token flushes preedit first.
    let _ = host.handle_ime_preedit("己".to_owned(), None, 150);
    let _ = host.insert_composer_token("@file", 155);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "你好世界测试甲乙丙己 @file ");
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));

    // Same-box click while composing commits preedit first and hits exact UTF-8 Chinese boundary.
    let _ = host.sync_frame(&frame_with_anchors(vec![comp], "你好"), ("s2", "main"), 160);
    let _ = host.take_ime_ops();
    let _ = host.handle_ime_preedit("世界".to_owned(), Some((0, 6)), 165);
    // Rect x=40, FixedMeasurer(10.0): x=70 is 30px = after 3 chars ("你好世").
    let click = host.handle_pointer_down(70.0, 710.0, 1, false, &m, 170);
    assert!(click.consumed);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "你好世界");
    assert_eq!(
        host.composer.text.get(..host.composer.cursor),
        Some("你好世")
    );
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));

    // Empty preedit (Esc) discards preedit without committing.
    let _ = host.handle_ime_preedit("discardme".to_owned(), Some((0, 9)), 180);
    assert!(host.is_composing());
    let esc_evs = host.handle_ime_preedit(String::new(), None, 185);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "你好世界");
    assert!(esc_evs.contains(&UiEvent::ComposerComposition { active: false }));
}

#[test]
fn zero_width_preedit_draws_static_caret_and_anchors_candidate_window_at_preedit_start() {
    let m = FixedMeasurer(10.0);
    let mut host = TextInputHost::new();
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
    let _ = host.sync_frame(&frame_with_anchors(vec![comp], "ab"), ("s1", "main"), 100);
    let _ = host.take_ime_ops();

    // Zero-width clause at offset 2 inside preedit "nihao": static caret drawn, blink timer stays None.
    let _ = host.handle_ime_preedit("nihao".to_owned(), Some((2, 2)), 110);
    assert_eq!(host.caret_blink_delay_ms(110), None);
    let overlay = host.build_overlay(&m, false);
    let caret_rect = overlay.stage1.iter().find_map(|cmd| match cmd {
        DrawCommand::FillRect { rect, .. } if (rect.w - 1.5).abs() < 0.01 => Some(*rect),
        _ => None,
    });
    // "ab" (20px) + "ni" (20px) + rect.x (40px) = 80px.
    assert!(caret_rect.is_some_and(|r| (r.x - 80.0).abs() < 0.5));

    // Candidate window anchors at preedit start ("ab" => 40 + 20 = 60px), width 2px.
    host.update_ime_cursor_area(&m);
    let ops = host.take_ime_ops();
    assert!(ops.contains(&ImeHostOp::SetImeCursorArea {
        x: 60,
        y: 700,
        w: 2,
        h: 22,
    }));

    // Non-empty clause (2..5 => "hao", 30px): no caret drawn, candidate window anchors at sa + 2 (80px), w=30.
    let _ = host.handle_ime_preedit("nihao".to_owned(), Some((2, 5)), 120);
    let overlay_clause = host.build_overlay(&m, false);
    let has_caret = overlay_clause.stage1.iter().any(
        |cmd| matches!(cmd, DrawCommand::FillRect { rect, .. } if (rect.w - 1.5).abs() < 0.01),
    );
    assert!(!has_caret);
    host.update_ime_cursor_area(&m);
    let ops_clause = host.take_ime_ops();
    assert!(ops_clause.contains(&ImeHostOp::SetImeCursorArea {
        x: 80,
        y: 700,
        w: 30,
        h: 22,
    }));
}

#[test]
fn build_overlay_uses_palette2026_tokens_in_light_and_dark_modes() {
    let m = FixedMeasurer(10.0);
    let mut host = TextInputHost::new();
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
    let surf = DomAnchor::surface(
        "s1",
        "demo",
        "/plugins/demo/surfaces/index.html",
        Rect::new(40.0, 100.0, 300.0, 200.0),
        false,
    );
    let _ = host.sync_frame(
        &frame_with_anchors(vec![comp, surf], "hello"),
        ("s1", "main"),
        100,
    );
    let _ = host.select_all_active(110);

    for dark in [false, true] {
        let pal = Palette2026::for_mode(if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        });
        let ui = TypeRole::Ui.metrics();
        let overlay = host.build_overlay(&m, dark);
        assert!(overlay.stage1.iter().any(|cmd| matches!(
            cmd,
            DrawCommand::Text { text, color, .. } if text == "hello" && color == &pal.fg1.to_css()
        )));
        assert!(overlay.stage1.iter().any(|cmd| matches!(
            cmd,
            DrawCommand::FillRect { color, .. } if color == &pal.selection_wash.to_css()
        )));
        assert!(overlay.stage1.iter().any(|cmd| matches!(
            cmd,
            DrawCommand::FillRect { color, radius, .. }
                if color == &pal.card_well.to_css() && (*radius - R_DECK_BTN).abs() < 0.01
        )));
        assert!(overlay.stage1.iter().any(|cmd| matches!(
            cmd,
            DrawCommand::StrokeRect { color, width, radius, .. }
                if color == &pal.line2.to_css()
                    && (*width - HAIRLINE).abs() < 0.01
                    && (*radius - R_DECK_BTN).abs() < 0.01
        )));
        assert!(overlay.stage1.iter().any(|cmd| matches!(
            cmd,
            DrawCommand::Text { color, size, line_height, .. }
                if color == &pal.fg3.to_css()
                    && (*size - ui.size).abs() < 0.01
                    && (*line_height - ui.line_height).abs() < 0.01
        )));
    }
}

#[test]
fn ephemeral_outside_click_and_close_commit_preedit_before_rename_and_blur() {
    let m = FixedMeasurer(10.0);
    let mut host = TextInputHost::new();
    let mut evs = Vec::new();
    host.begin_rename("s-rename".to_owned(), &mut evs);
    let rename = DomAnchor::ephemeral_input(
        "vf-session-title",
        "session-title",
        Rect::new(20.0, 60.0, 200.0, 28.0),
        "Title",
        "Draft",
    );
    let _ = host.sync_frame(
        &frame_with_anchors(vec![rename], ""),
        ("s-rename", "main"),
        100,
    );
    // Move cursor to end so preedit appends to "Draft".
    if let Some(e) = &mut host.ephemeral {
        e.editor.move_doc(true, false);
    }
    let _ = host.handle_ime_preedit("pinyin".to_owned(), Some((0, 6)), 110);
    let click_out = host.handle_pointer_down(500.0, 500.0, 1, false, &m, 120);
    assert!(click_out.ui_events.contains(&UiEvent::SessionTitleEdited {
        session_uid: "s-rename".to_owned(),
        title: Some("Draftpinyin".to_owned()),
    }));

    // Plugin form field composing then clicking outside emits EphemeralInput with preedit before EphemeralBlur.
    let field = DomAnchor::ephemeral_input(
        "vf-plugin-1",
        "plugin-field-text",
        Rect::new(40.0, 120.0, 300.0, 32.0),
        "Value",
        "base",
    );
    let _ = host.sync_frame(&frame_with_anchors(vec![field], ""), ("s1", "main"), 200);
    let _ = host.handle_ime_preedit("zhongwen".to_owned(), Some((0, 8)), 210);
    let out = host.handle_pointer_down(600.0, 600.0, 1, false, &m, 220);
    let input_idx = out.ui_events.iter().rposition(|ev| {
        matches!(
            ev,
            UiEvent::EphemeralInput {
                id,
                text,
                is_composing: false,
                ..
            } if id == "vf-plugin-1" && text == "basezhongwen"
        )
    });
    let blur_idx = out.ui_events.iter().position(|ev| {
        matches!(
            ev,
            UiEvent::EphemeralBlur { id, .. } if id == "vf-plugin-1"
        )
    });
    assert!(
        input_idx.is_some() && blur_idx.is_some() && input_idx < blur_idx,
        "expected EphemeralInput with committed preedit before EphemeralBlur, got {:?}",
        out.ui_events
    );
}

#[test]
fn flush_composing_commits_preedit_resets_os_ime_and_is_idempotent() {
    let mut host = TextInputHost::new();
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 700.0, 600.0, 44.0), true);
    let _ = host.sync_frame(&frame_with_anchors(vec![comp], "hi"), ("s1", "main"), 100);
    let _ = host.take_ime_ops();

    let _ = host.handle_ime_preedit("nihao".to_owned(), Some((0, 5)), 110);
    let evs = host.flush_composing(120);
    assert!(!host.is_composing());
    assert_eq!(host.composer.text, "hinihao");
    assert!(evs.contains(&UiEvent::ComposerComposition { active: false }));
    assert!(evs.contains(&UiEvent::ComposerInput {
        text: "hinihao".to_owned()
    }));
    assert!(host.take_ime_ops().contains(&ImeHostOp::ResetIme));

    assert!(host.flush_composing(130).is_empty());
    assert_eq!(host.composer.text, "hinihao");
}

#[test]
fn composer_anchor_height_matches_editor_wrapped_lines_at_cjk_and_english_boundaries() {
    use std::rc::Rc;

    use vf_gpui::anchor::DomAnchorKind;
    use vf_harness_proto::tree::{Branch, Node, NodeKind, SessionMeta};
    use vf_web::app::VfWebApp;

    let measurer = Rc::new(FixedMeasurer(10.0));
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.measurer
        .set_backend(Rc::clone(&measurer) as Rc<dyn TextMeasurer>);
    app.set_native_text_input(true);
    app.state.session = Some(SessionMeta {
        uid: "s-wrap".to_owned(),
        title: "Wrap parity".to_owned(),
        workspace_root: "/tmp/repo".to_owned(),
        active_branch: "main".to_owned(),
        created_ms: 1000,
        archived: false,
    });
    app.state.branches.insert(
        "main".to_owned(),
        Branch {
            session_uid: "s-wrap".to_owned(),
            id: "main".to_owned(),
            name: "main".to_owned(),
            head_node_id: Some(1),
            rev: 1,
            updated_ms: 1000,
        },
    );
    app.state.nodes.insert(
        1,
        Node {
            id: 1,
            session_uid: "s-wrap".to_owned(),
            parent_id: None,
            gen_id: None,
            kind: NodeKind::User,
            call_node_id: None,
            call_id: None,
            body: "seed".to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta: None,
            blobs: Vec::new(),
            created_ms: 1000,
        },
    );

    // Establish single-line baseline height and exact composer anchor width.
    app.composer
        .set_draft_text("s-wrap", "main", "a".to_owned());
    let base_frame = app.render_frame(1280.0, 800.0, 2.0);
    let base_anchor = base_frame
        .scene
        .dom_anchors
        .iter()
        .find(|a| matches!(a.kind, DomAnchorKind::ComposerTextarea))
        .expect("composer anchor must exist");
    let base_h = base_anchor.rect.h;
    let anchor_w = base_anchor.rect.w;
    let cols = (anchor_w / 10.0).floor() as usize;
    assert!(cols >= 20);

    // Construct CJK (with punctuation at the exact wrap edge) and English drafts right on wrap boundaries.
    let cjk_draft = format!(
        "{}，{}。{}",
        "甲".repeat(cols - 1),
        "乙".repeat(cols - 1),
        "丙丁"
    );
    let eng_draft = format!(
        "{} {} {}",
        "word".repeat((cols / 4).max(4)),
        "boundary".repeat((cols / 8).max(3)),
        "tail"
    );

    let mut host = TextInputHost::new();
    for (idx, draft) in [cjk_draft, eng_draft].into_iter().enumerate() {
        app.composer.set_draft_text("s-wrap", "main", draft.clone());
        let frame = app.render_frame(1280.0, 800.0, 2.0);
        let anchor = frame
            .scene
            .dom_anchors
            .iter()
            .find(|a| matches!(a.kind, DomAnchorKind::ComposerTextarea))
            .expect("composer anchor must exist");
        let _ = host.sync_frame(&frame, ("s-wrap", "main"), 200 + idx as u64 * 10);
        let _ = host.build_overlay(&*measurer, false);

        let fs = frame.composer_theme.font_size_px;
        let lh = frame.composer_theme.line_height_px;
        let lines = host
            .composer
            .layout_lines(&*measurer, anchor.rect.w, fs, false);
        assert!(lines.len() >= 2, "draft must wrap to at least 2 lines");
        let expected_growth = (lines.len() - 1) as f32 * lh;
        let actual_growth = anchor.rect.h - base_h;
        assert!(
            (actual_growth - expected_growth).abs() <= 0.5,
            "composer anchor height growth {actual_growth} != expected {expected_growth} (lines={})",
            lines.len()
        );
        assert!(anchor.rect.h >= lines.len() as f32 * lh);
        assert_eq!(host.composer.scroll_y, 0.0);
    }
}

#[test]
fn a_composer_below_its_line_limit_never_scrolls_and_one_past_it_fades_its_clipped_edges() {
    let m = FixedMeasurer(8.0);
    let text = (0..8)
        .map(|i| format!("line {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let comp = DomAnchor::composer("vf-composer", Rect::new(40.0, 500.0, 600.0, 88.0), true);
    let fades = |overlay: &super::AnchorOverlay| {
        overlay
            .stage1
            .iter()
            .filter(|cmd| matches!(cmd, DrawCommand::GradientFill { .. }))
            .count()
    };
    for (scrolls, expected_fades) in [(false, 0), (true, 1)] {
        let mut host = TextInputHost::new();
        let mut frame = frame_with_anchors(vec![comp.clone()], &text);
        frame.composer_scrolls = scrolls;
        let _ = host.sync_frame(&frame, ("s1", "main"), 100);
        host.composer.cursor = host.composer.text.len();
        assert_eq!(
            host.handle_wheel(60.0, 520.0, 40.0, &m),
            scrolls,
            "the wheel scrolls only past the limit"
        );
        let overlay = host.build_overlay(&m, false);
        if scrolls {
            assert!(host.composer.scroll_y > 0.0, "the caret line stays in view");
        } else {
            assert_eq!(
                host.composer.scroll_y, 0.0,
                "below its limit the composer holds every line"
            );
        }
        assert_eq!(fades(&overlay), expected_fades, "scrolls {scrolls}");
    }
}
