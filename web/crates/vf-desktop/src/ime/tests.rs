use vf_gpui::anchor::DomAnchor;
use vf_gpui::input::CursorKind;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneFrame};
use vf_gpui::text::TextMeasurer;
use vf_web::app::{ComposerDomTheme, RenderedAppFrame, UiEvent};

use super::{CARET_BLINK_MS, FocusTarget, ImeHostOp, KeyMods, TextInputHost};

struct FixedMeasurer(f32);

impl TextMeasurer for FixedMeasurer {
    fn measure_weighted(&self, text: &str, _size_px: f32, _mono: bool, _weight: FontWeight) -> f32 {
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
fn focus_switch_emits_reset_ime_and_clears_residual_preedit() {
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
    let _ = host.sync_frame(
        &frame_with_anchors(vec![comp, cmdk], ""),
        ("s1", "main"),
        120,
    );
    assert_eq!(host.focus, FocusTarget::Ephemeral);
    assert!(!host.composer.is_composing());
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
