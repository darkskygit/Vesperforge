use std::path::Path;
use std::time::{Duration, Instant};

use vf_gpui::input::CursorKind;
use vf_gpui::theme::ThemeMode;
use vf_web::app::{AwayMark, VfWebApp};
use winit::window::CursorIcon;

use super::{
    AWAY_NOTIFY_DEDUP_WINDOW, ClosePolicy, FrameSchedule, ScheduleAction, WindowBadgeEntry,
    WindowOrder, aggregate_multi_window_dock_badge, cascade_window_position, classify_window_close,
    cursor_icon, format_window_title, next_app_visibility_event, next_multi_window_deadline,
    parse_window_config, resolve_initial_cwd, should_post_away_notification,
};

#[test]
fn resolve_initial_cwd_ignores_root_and_preserves_project_directory() {
    assert_eq!(resolve_initial_cwd(None), None);
    assert_eq!(resolve_initial_cwd(Some(Path::new("/"))), None);
    assert_eq!(resolve_initial_cwd(Some(Path::new(""))), None);
    assert_eq!(
        resolve_initial_cwd(Some(Path::new("/Users/example/proj"))),
        Some("/Users/example/proj".to_owned())
    );
}

#[test]
fn should_post_away_notification_suppresses_focused_session_and_deduplicates_within_2s() {
    let t0 = Instant::now();

    // Disabled preference suppresses all notifications.
    assert!(!should_post_away_notification(
        false,
        Some("s1"),
        "Run finished",
        std::iter::empty(),
        None,
        t0
    ));

    // Suppress when any visible focused window is viewing the same session.
    assert!(!should_post_away_notification(
        true,
        Some("s1"),
        "Run finished",
        ["s1"],
        None,
        t0
    ));

    // Two unfocused windows viewing the same session deduplicate within 2 seconds.
    assert!(should_post_away_notification(
        true,
        Some("s1"),
        "Run finished",
        std::iter::empty(),
        None,
        t0
    ));
    assert!(!should_post_away_notification(
        true,
        Some("s1"),
        "Run finished",
        std::iter::empty(),
        Some((Some("s1"), "Run finished", t0)),
        t0 + Duration::from_millis(500)
    ));
    assert!(should_post_away_notification(
        true,
        Some("s1"),
        "Run finished",
        std::iter::empty(),
        Some((Some("s1"), "Run finished", t0)),
        t0 + AWAY_NOTIFY_DEDUP_WINDOW
    ));

    // Two unfocused windows on distinct sessions both notify cleanly.
    assert!(should_post_away_notification(
        true,
        Some("s2"),
        "Run finished",
        ["s1"],
        Some((Some("s1"), "Run finished", t0)),
        t0 + Duration::from_millis(100)
    ));
}

#[test]
fn cascade_window_position_offsets_and_wraps_at_monitor_edges() {
    // Normal cascade steps by 24 logical points (48 physical pixels at 2x DPR).
    assert_eq!(
        cascade_window_position((100, 100), (1440, 900), Some(((0, 0), (3024, 1964))), 2.0),
        (148, 148)
    );

    // Overflowing right and bottom edges wraps back to monitor origin plus 48 logical points.
    assert_eq!(
        cascade_window_position(
            (1700, 1100),
            (1440, 900),
            Some(((100, 50), (3000, 1900))),
            2.0
        ),
        (196, 146)
    );
}

#[test]
fn classify_window_close_destroys_secondary_and_hides_last_window() {
    assert_eq!(classify_window_close(3), ClosePolicy::DestroyWindow);
    assert_eq!(classify_window_close(2), ClosePolicy::DestroyWindow);
    assert_eq!(classify_window_close(1), ClosePolicy::HideToDock);
    assert_eq!(classify_window_close(0), ClosePolicy::HideToDock);
}

#[test]
fn aggregate_multi_window_dock_badge_deduplicates_same_session_and_sums_distinct() {
    // Two windows open on the same session with 2 pending approvals deduplicate to "2".
    let same_session = vec![
        WindowBadgeEntry {
            active_session_uid: Some("s1".to_owned()),
            pending_local: 2,
            asks_you_session_uids: vec!["s1".to_owned()],
            away_mark: None,
            window_focused: true,
        },
        WindowBadgeEntry {
            active_session_uid: Some("s1".to_owned()),
            pending_local: 2,
            asks_you_session_uids: vec!["s1".to_owned()],
            away_mark: None,
            window_focused: false,
        },
    ];
    assert_eq!(
        aggregate_multi_window_dock_badge(&same_session).as_deref(),
        Some("2")
    );

    // Two windows on distinct sessions sum cleanly, and shared left-rail AsksYou deduplicates.
    let distinct_sessions = vec![
        WindowBadgeEntry {
            active_session_uid: Some("s1".to_owned()),
            pending_local: 1,
            asks_you_session_uids: vec!["s1".to_owned(), "s3".to_owned()],
            away_mark: None,
            window_focused: true,
        },
        WindowBadgeEntry {
            active_session_uid: Some("s2".to_owned()),
            pending_local: 2,
            asks_you_session_uids: vec!["s2".to_owned(), "s3".to_owned()],
            away_mark: None,
            window_focused: false,
        },
    ];
    assert_eq!(
        aggregate_multi_window_dock_badge(&distinct_sessions).as_deref(),
        Some("4")
    );

    // No pending items and one background window done shows the away dot.
    let away_done = vec![
        WindowBadgeEntry {
            active_session_uid: Some("s1".to_owned()),
            pending_local: 0,
            asks_you_session_uids: Vec::new(),
            away_mark: Some(AwayMark::Done),
            window_focused: true,
        },
        WindowBadgeEntry {
            active_session_uid: Some("s2".to_owned()),
            pending_local: 0,
            asks_you_session_uids: Vec::new(),
            away_mark: Some(AwayMark::Done),
            window_focused: false,
        },
    ];
    assert_eq!(
        aggregate_multi_window_dock_badge(&away_done).as_deref(),
        Some("•")
    );

    // All clear returns None.
    let clear = vec![WindowBadgeEntry {
        active_session_uid: Some("s1".to_owned()),
        pending_local: 0,
        asks_you_session_uids: Vec::new(),
        away_mark: None,
        window_focused: false,
    }];
    assert_eq!(aggregate_multi_window_dock_badge(&clear), None);
}

#[test]
fn multi_window_schedule_ignores_hidden_windows_and_picks_min_deadline() {
    let base = Instant::now();
    let t_hidden = base + Duration::from_millis(5);
    let t_slow = base + Duration::from_millis(200);
    let t_fast = base + Duration::from_millis(16);

    // Hidden window with an earlier deadline is ignored in favor of visible windows.
    assert_eq!(
        next_multi_window_deadline([
            (false, Some(t_hidden)),
            (true, Some(t_slow)),
            (true, Some(t_fast)),
        ]),
        Some(t_fast)
    );

    // All hidden or idle windows yield None so the runloop parks in Wait.
    assert_eq!(
        next_multi_window_deadline([(false, Some(t_hidden)), (true, None)]),
        None
    );
    assert_eq!(next_multi_window_deadline([]), None);
}

#[test]
fn window_order_tracks_mru_and_falls_back_on_close() {
    let mut order: WindowOrder<u64> = WindowOrder::default();
    assert!(order.is_empty());
    assert_eq!(order.active(), None);

    order.touch(1);
    order.touch(2);
    order.touch(3);
    assert_eq!(order.len(), 3);
    assert_eq!(order.active(), Some(3));

    order.touch(1);
    assert_eq!(order.active(), Some(1));
    assert_eq!(order.iter_mru().collect::<Vec<_>>(), vec![1, 3, 2]);

    assert!(order.remove(1));
    assert!(!order.remove(1));
    assert_eq!(order.active(), Some(3));
    assert_eq!(order.iter_mru().collect::<Vec<_>>(), vec![3, 2]);
}

#[test]
fn format_window_title_tracks_session_and_fallback() {
    let app = VfWebApp::new(ThemeMode::Light, false);
    assert_eq!(format_window_title(&app), "Vesperforge");
}

#[test]
fn visibility_latch_prevents_duplicate_hidden_or_visible_events() {
    let mut app_hidden = false;

    // Losing focus transitions to hidden once.
    let ev1 = next_app_visibility_event(true, false, app_hidden);
    assert_eq!(ev1, Some(true));
    app_hidden = ev1.unwrap_or(app_hidden);

    // Hiding an already unfocused window does not re-emit hidden.
    assert_eq!(next_app_visibility_event(false, false, app_hidden), None);

    // Showing and focusing transitions back to visible once.
    let ev2 = next_app_visibility_event(true, true, app_hidden);
    assert_eq!(ev2, Some(false));
    app_hidden = ev2.unwrap_or(app_hidden);

    // A follow-up Focused(true) event does not re-emit visible.
    assert_eq!(next_app_visibility_event(true, true, app_hidden), None);
}

#[test]
fn parse_window_config_supports_connect_data_dir_and_rejects_plaintext_token() {
    let args: Vec<String> = [
        "--connect",
        "http://127.0.0.1:7878/",
        "--data-dir",
        "/tmp/vf-data",
        "--token-env",
        "CUSTOM_TOKEN",
        "--theme",
        "dark",
    ]
    .into_iter()
    .map(ToOwned::to_owned)
    .collect();
    let Ok(cfg) = parse_window_config(&args) else {
        panic!("valid window config should parse");
    };
    assert_eq!(cfg.connect.as_deref(), Some("http://127.0.0.1:7878"));
    assert_eq!(
        cfg.data_dir.as_deref(),
        Some(std::path::Path::new("/tmp/vf-data"))
    );
    assert_eq!(cfg.token_env, "CUSTOM_TOKEN");

    let bad: Vec<String> = ["--token", "secret"]
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
    assert!(parse_window_config(&bad).is_err());
}

#[test]
fn frame_schedule_waits_when_idle_and_sets_timer_when_animating() {
    assert_eq!(
        FrameSchedule::plan(None),
        FrameSchedule {
            action: ScheduleAction::Wait,
            redraw_requested: false,
        }
    );
    assert_eq!(
        FrameSchedule::plan(Some(16)),
        FrameSchedule {
            action: ScheduleAction::WaitUntilMs(16),
            redraw_requested: false,
        }
    );
    assert_eq!(
        FrameSchedule::plan(Some(0)),
        FrameSchedule {
            action: ScheduleAction::WaitUntilMs(1),
            redraw_requested: false,
        }
    );
    assert_eq!(
        FrameSchedule::plan_for_visibility(false, Some(16)),
        FrameSchedule {
            action: ScheduleAction::Wait,
            redraw_requested: false,
        }
    );
    assert_eq!(
        FrameSchedule::plan_for_visibility(true, Some(16)),
        FrameSchedule {
            action: ScheduleAction::WaitUntilMs(16),
            redraw_requested: false,
        }
    );
}

#[test]
fn cursor_kind_maps_all_five_variants() {
    let cases = [
        (CursorKind::Default, CursorIcon::Default),
        (CursorKind::Pointer, CursorIcon::Pointer),
        (CursorKind::Text, CursorIcon::Text),
        (CursorKind::ColResize, CursorIcon::ColResize),
        (CursorKind::RowResize, CursorIcon::RowResize),
    ];
    for (kind, expected) in cases {
        assert_eq!(cursor_icon(kind), expected);
    }
}

#[cfg(feature = "visual-fixture")]
#[test]
fn static_scene_converges_to_idle_wait_and_active_animates() {
    use crate::core_text::CoreTextMeasurer;
    use std::rc::Rc;
    use vf_gpui::theme::ThemeMode;
    use vf_web::app::VfWebApp;
    use vf_web::state::InputModality;

    let measurer: Rc<dyn vf_gpui::text::TextMeasurer> = Rc::new(CoreTextMeasurer::new());
    let wall_origin: u64 = 1_735_689_600_000;

    let mut static_app = VfWebApp::new(ThemeMode::Light, false);
    static_app.measurer.set_backend(Rc::clone(&measurer));
    static_app.set_input_modality(InputModality {
        coarse_pointer: false,
        can_hover: true,
    });
    static_app.set_now_ms(1000);
    static_app.set_local_clock_ms(wall_origin + 1000);
    static_app.load_demo_state("cjk-mixed-prose");
    static_app.set_native_text_input(false);
    let mut static_frame = static_app.render_frame(1440.0, 900.0, 2.0);
    for step in 1..=3u64 {
        let now = 1000 + step * 1000;
        static_app.set_now_ms(now);
        static_app.set_local_clock_ms(wall_origin + now);
        static_frame = static_app.render_frame(1440.0, 900.0, 2.0);
    }
    assert_eq!(static_frame.next_timer_ms, None);
    assert_eq!(
        FrameSchedule::plan(static_frame.next_timer_ms),
        FrameSchedule {
            action: ScheduleAction::Wait,
            redraw_requested: false,
        }
    );

    let mut active_app = VfWebApp::new(ThemeMode::Light, false);
    active_app.measurer.set_backend(measurer);
    active_app.set_input_modality(InputModality {
        coarse_pointer: false,
        can_hover: true,
    });
    active_app.set_now_ms(1000);
    active_app.set_local_clock_ms(wall_origin + 1000);
    active_app.load_demo_state("active");
    active_app.set_native_text_input(false);
    let mut active_frame = active_app.render_frame(1440.0, 900.0, 2.0);
    for step in 1..=3u64 {
        let now = 1000 + step * 1000;
        active_app.set_now_ms(now);
        active_app.set_local_clock_ms(wall_origin + now);
        active_frame = active_app.render_frame(1440.0, 900.0, 2.0);
    }
    assert_eq!(active_frame.next_timer_ms, Some(16));
    assert_eq!(
        FrameSchedule::plan(active_frame.next_timer_ms),
        FrameSchedule {
            action: ScheduleAction::WaitUntilMs(16),
            redraw_requested: false,
        }
    );
}

#[cfg(feature = "visual-fixture")]
#[test]
fn demo_clock_advances_active_spinner_after_convergence() {
    use crate::core_text::CoreTextMeasurer;
    use std::rc::Rc;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::ThemeMode;
    use vf_web::app::VfWebApp;
    use vf_web::state::InputModality;

    let measurer: Rc<dyn vf_gpui::text::TextMeasurer> = Rc::new(CoreTextMeasurer::new());
    let wall_origin: u64 = 1_735_689_600_000;
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.measurer.set_backend(measurer);
    app.set_input_modality(InputModality {
        coarse_pointer: false,
        can_hover: true,
    });
    app.set_now_ms(1000);
    app.set_local_clock_ms(wall_origin + 1000);
    app.load_demo_state("active");
    app.set_native_text_input(false);
    let _ = app.render_frame(1440.0, 900.0, 2.0);
    for step in 1..=3u64 {
        let now = 1000 + step * 1000;
        app.set_now_ms(now);
        app.set_local_clock_ms(wall_origin + now);
        let _ = app.render_frame(1440.0, 900.0, 2.0);
    }

    let base_now_ms = 4000;
    let base_wall_ms = Some(wall_origin + 4000);
    super::apply_clock_offset(&mut app, base_now_ms, base_wall_ms, 0, 0);
    let frame0 = app.render_frame(1440.0, 900.0, 2.0);
    super::apply_clock_offset(&mut app, base_now_ms, base_wall_ms, 250, 0);
    let frame1 = app.render_frame(1440.0, 900.0, 2.0);

    let spinner_phase = |cmds: &[DrawCommand]| -> Option<f32> {
        cmds.iter().find_map(|c| match c {
            DrawCommand::Spinner { phase_deg, .. } => Some(*phase_deg),
            _ => None,
        })
    };
    let p0 = spinner_phase(&frame0.scene.commands);
    let p1 = spinner_phase(&frame1.scene.commands);
    assert!(
        p0.is_some() && p1.is_some(),
        "active scene must draw a spinner"
    );
    assert_ne!(p0, p1, "spinner phase must advance with demo elapsed_ms");
}
