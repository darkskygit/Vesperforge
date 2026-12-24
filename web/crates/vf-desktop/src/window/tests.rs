use std::path::Path;
use std::time::{Duration, Instant};

use vf_gpui::input::CursorKind;
use vf_gpui::theme::ThemeMode;
use vf_web::app::{AwayMark, VfWebApp};
use vf_web::state::{ClientIntent, ToastMessage, ToastTone};
use winit::window::CursorIcon;

use super::{
    AWAY_NOTIFY_DEDUP_WINDOW, ClosePolicy, DEEP_LINK_CONFIRM_ACTION, DEEP_LINK_CONFIRM_TTL_MS,
    DeepLinkBatchLimiter, DeepLinkDispatchDecision, FrameSchedule, MAX_DEEP_LINK_LABEL_CHARS,
    ScheduleAction, WindowBadgeEntry, WindowDeepLinkSummary, WindowOrder,
    aggregate_multi_window_dock_badge, arm_deep_link_open_confirm, cascade_window_position,
    classify_raw_deep_link, classify_window_close, confirm_deep_link_open_toast, cursor_icon,
    deep_link_requires_open_confirmation, expire_deep_link_open_confirm_if_needed,
    find_known_session_for_workspace, format_deep_link_open_prompt, format_window_title,
    match_existing_window_for_deep_link, next_app_visibility_event, next_multi_window_deadline,
    parse_window_config, resolve_initial_cwd, should_post_away_notification,
};
use crate::deep_link::{DeepLink, MAX_PENDING_DEEP_LINKS};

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
fn a_sandbox_wait_counts_once_across_windows() {
    let mut fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../../fixtures/sandbox-protocol.json"))
            .expect("fixture");
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.load_path_snapshot(serde_json::from_value(fixture["waiting"].take()).expect("snapshot"));
    let waiting = WindowBadgeEntry::from_app(&app, true);
    assert_eq!(waiting.pending_local, 1);

    let other = WindowBadgeEntry {
        active_session_uid: Some("s2".to_owned()),
        pending_local: 0,
        asks_you_session_uids: vec!["sandbox-1".to_owned()],
        away_mark: None,
        window_focused: false,
    };
    for entries in [vec![waiting.clone()], vec![waiting, other]] {
        assert_eq!(
            aggregate_multi_window_dock_badge(&entries).as_deref(),
            Some("1")
        );
    }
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
fn parse_window_config_validates_open_url_and_rejects_demo_combination() {
    let args: Vec<String> = [
        "--open-url",
        "vesperforge://session/s1?branch=feat",
        "--open-url",
        "vesperforge://team/7?window=new",
    ]
    .into_iter()
    .map(ToOwned::to_owned)
    .collect();
    let Ok(cfg) = parse_window_config(&args) else {
        panic!("valid --open-url arguments should parse");
    };
    assert_eq!(cfg.open_urls.len(), 2);

    let bad_url: Vec<String> = ["--open-url", "vesperforge://session/s1?token=evil"]
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
    assert!(parse_window_config(&bad_url).is_err());

    let missing_url: Vec<String> = ["--open-url"].into_iter().map(ToOwned::to_owned).collect();
    assert!(parse_window_config(&missing_url).is_err());

    let with_demo: Vec<String> = ["--demo", "active", "--open-url", "vesperforge://session/s1"]
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
    assert!(parse_window_config(&with_demo).is_err());

    let mut too_many = Vec::new();
    for _ in 0..=MAX_PENDING_DEEP_LINKS {
        too_many.push("--open-url".to_owned());
        too_many.push("vesperforge://new".to_owned());
    }
    assert!(parse_window_config(&too_many).is_err());
}

#[test]
fn deep_link_window_matching_respects_mru_and_new_window_overrides() {
    let mut order = WindowOrder::default();
    order.touch(1u64);
    order.touch(2u64);
    order.touch(3u64);

    let summary = |id: u64| -> Option<WindowDeepLinkSummary<'static>> {
        match id {
            1 => Some(WindowDeepLinkSummary {
                active_session_uid: Some("s1"),
                active_team_id: None,
                workspace_root: Some("/Users/dev/repo-a"),
            }),
            2 => Some(WindowDeepLinkSummary {
                active_session_uid: Some("s1"),
                active_team_id: Some(9),
                workspace_root: Some("/Users/dev/repo-a"),
            }),
            3 => Some(WindowDeepLinkSummary {
                active_session_uid: Some("s1"),
                active_team_id: None,
                workspace_root: Some("/Users/dev/repo-b"),
            }),
            _ => None,
        }
    };

    // Session matches most-recently-used non-team window viewing s1 (window 3 over window 1).
    let link_s1 = DeepLink::Session {
        uid: "s1".to_owned(),
        branch: "main".to_owned(),
        new_window: false,
    };
    assert_eq!(
        match_existing_window_for_deep_link(order.iter_mru(), summary, &link_s1),
        Some(3)
    );

    // Touching window 1 makes it win MRU selection.
    order.touch(1);
    assert_eq!(
        match_existing_window_for_deep_link(order.iter_mru(), summary, &link_s1),
        Some(1)
    );

    // Team matches window 2 by active_team_id.
    let link_team = DeepLink::Team {
        team_id: 9,
        new_window: false,
    };
    assert_eq!(
        match_existing_window_for_deep_link(order.iter_mru(), summary, &link_team),
        Some(2)
    );

    // OpenWorkspace ignores team window 2 and matches non-team window 1.
    let link_ws = DeepLink::OpenWorkspace {
        path: "/Users/dev/repo-a".to_owned(),
        new_window: false,
    };
    assert_eq!(
        match_existing_window_for_deep_link(order.iter_mru(), summary, &link_ws),
        Some(1)
    );

    // window=new and NewSession always return None to force a new window or fresh session.
    let link_new_win = DeepLink::Session {
        uid: "s1".to_owned(),
        branch: "main".to_owned(),
        new_window: true,
    };
    assert_eq!(
        match_existing_window_for_deep_link(order.iter_mru(), summary, &link_new_win),
        None
    );

    let link_new_session = DeepLink::NewSession {
        path: Some("/Users/dev/repo-a".to_owned()),
        new_window: false,
    };
    assert_eq!(
        match_existing_window_for_deep_link(order.iter_mru(), summary, &link_new_session),
        None
    );
}

#[test]
fn classify_raw_deep_link_silently_drops_untrusted_and_routes_nonexistent_path_without_disk_io() {
    assert!(matches!(
        classify_raw_deep_link("vesperforge://session/abc?token=evil"),
        DeepLinkDispatchDecision::SilentDrop(_)
    ));
    assert!(matches!(
        classify_raw_deep_link("https://example.com/session/abc"),
        DeepLinkDispatchDecision::SilentDrop(_)
    ));
    assert_eq!(
        classify_raw_deep_link("vesperforge://open?path=/nonexistent-vf-dir-xyz/"),
        DeepLinkDispatchDecision::Route(DeepLink::OpenWorkspace {
            path: "/nonexistent-vf-dir-xyz".to_owned(),
            new_window: false,
        })
    );
}

#[test]
fn deep_link_workspace_open_and_new_path_require_confirmation_and_bound_toast_text() {
    let long_tail = "x".repeat(120);
    let long_path = format!("/Users/dev/{}/{long_tail}", "seg/".repeat(200));
    let open_unmatched = DeepLink::OpenWorkspace {
        path: long_path.clone(),
        new_window: false,
    };
    let new_with_path = DeepLink::NewSession {
        path: Some("/Users/dev/untrusted-repo".to_owned()),
        new_window: false,
    };
    let new_without_path = DeepLink::NewSession {
        path: None,
        new_window: false,
    };

    // Unmatched open?path and all new links require explicit confirmation.
    assert_eq!(
        deep_link_requires_open_confirmation(&open_unmatched, false, false),
        Some(long_path.as_str())
    );
    assert_eq!(
        deep_link_requires_open_confirmation(&new_with_path, false, true),
        Some("/Users/dev/untrusted-repo")
    );
    assert_eq!(
        deep_link_requires_open_confirmation(&new_without_path, false, false),
        Some(".")
    );
    // Matched window or known unarchived session for open?path routes directly without prompt.
    assert_eq!(
        deep_link_requires_open_confirmation(&open_unmatched, true, false),
        None
    );
    assert_eq!(
        deep_link_requires_open_confirmation(&open_unmatched, false, true),
        None
    );
    assert_eq!(
        find_known_session_for_workspace(
            "/Users/dev/repo-a",
            [
                ("s-arch", "/Users/dev/repo-a", true),
                ("s-live", "/Users/dev/repo-a/", false),
            ]
        ),
        Some("s-live".to_owned())
    );
    assert_eq!(
        find_known_session_for_workspace(
            "/Users/dev/repo-b",
            [("s-live", "/Users/dev/repo-a", false)]
        ),
        None
    );

    // First two segments disambiguate volumes and user directories for three or more segments.
    assert_eq!(
        format_deep_link_open_prompt("/Volumes/Evil/my-repo"),
        "Open workspace \"/Volumes/Evil/my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/Volumes/MyDisk/my-repo"),
        "Open workspace \"/Volumes/MyDisk/my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/Volumes/Evil/nested/my-repo"),
        "Open workspace \"/Volumes/Evil/.../my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/Volumes/MyDisk/nested/my-repo"),
        "Open workspace \"/Volumes/MyDisk/.../my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/Users/Shared/my-repo"),
        "Open workspace \"/Users/Shared/my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/Users/me/my-repo"),
        "Open workspace \"/Users/me/my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/Users/Shared/nested/my-repo"),
        "Open workspace \"/Users/Shared/.../my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/Users/me/nested/my-repo"),
        "Open workspace \"/Users/me/.../my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/Users/my-repo"),
        "Open workspace \"/Users/my-repo\"?"
    );
    assert_eq!(
        format_deep_link_open_prompt("/my-repo"),
        "Open workspace \"/my-repo\"?"
    );
    let long_three_seg = format!("/Volumes/{}/{}", "d".repeat(30), "r".repeat(70));
    assert!(
        super::sanitize_deep_link_dir_name(&long_three_seg)
            .chars()
            .count()
            <= MAX_DEEP_LINK_LABEL_CHARS
    );

    // Arming confirmation produces 0 ClientIntents and bounds toast text (no 4 KB path echo).
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    let mut pending = Some(arm_deep_link_open_confirm(
        &mut app,
        long_path.clone(),
        10_000,
        "dl-1".to_owned(),
        false,
    ));
    assert!(app.take_frame_intents().is_empty());
    let toast = app.state.toast.as_ref().expect("confirmation toast armed");
    assert!(
        toast.text.chars().count() <= MAX_DEEP_LINK_LABEL_CHARS + 20,
        "toast text must be bounded and never echo full 4 KB path: len={}",
        toast.text.chars().count()
    );
    assert!(toast.text.contains("/Users/dev/.../"));
    assert!(!toast.text.contains("seg/"));
    let action = app.state.toast_action.as_ref().expect("toast action armed");
    assert_eq!(action.label, "Open");
    assert_eq!(action.action, DEEP_LINK_CONFIRM_ACTION);
    assert_eq!(action.payload, "dl-1");
    assert_eq!(action.expires_at_ms, 10_000 + DEEP_LINK_CONFIRM_TTL_MS);

    // Forged payload or wrong action yields 0 intents and preserves pending state.
    assert_eq!(
        confirm_deep_link_open_toast(
            &mut app,
            &mut pending,
            DEEP_LINK_CONFIRM_ACTION,
            "forged",
            12_000
        ),
        None
    );
    assert!(pending.is_some());

    // Clicking Open with the matching token before expiry emits ClientIntent::NewSession.
    assert_eq!(
        confirm_deep_link_open_toast(
            &mut app,
            &mut pending,
            DEEP_LINK_CONFIRM_ACTION,
            "dl-1",
            12_000
        ),
        Some(ClientIntent::NewSession { cwd: long_path })
    );
    assert!(pending.is_none());
    assert!(app.state.toast.is_none());
    assert!(app.state.toast_action.is_none());

    // Expired confirmation click produces 0 intents and clears both pending state and toast UI.
    let mut expired = Some(arm_deep_link_open_confirm(
        &mut app,
        "/Users/dev/untrusted-repo".to_owned(),
        20_000,
        "dl-2".to_owned(),
        false,
    ));
    assert_eq!(
        confirm_deep_link_open_toast(
            &mut app,
            &mut expired,
            DEEP_LINK_CONFIRM_ACTION,
            "dl-2",
            20_000 + DEEP_LINK_CONFIRM_TTL_MS
        ),
        None
    );
    assert!(expired.is_none());
    assert!(app.state.toast.is_none());
    assert!(app.state.toast_action.is_none());

    // Overwritten toast text invalidates confirmation even if a stale Open action remains.
    let mut mismatched = Some(arm_deep_link_open_confirm(
        &mut app,
        "/Users/dev/untrusted-repo".to_owned(),
        30_000,
        "dl-3".to_owned(),
        false,
    ));
    app.state.toast = Some(ToastMessage {
        text: "Unrelated error notice".to_owned(),
        tone: ToastTone::Danger,
    });
    assert_eq!(
        confirm_deep_link_open_toast(
            &mut app,
            &mut mismatched,
            DEEP_LINK_CONFIRM_ACTION,
            "dl-3",
            32_000
        ),
        None
    );
    assert!(mismatched.is_none());
    assert!(app.state.toast_action.is_none());
}

#[test]
fn expire_deep_link_open_confirm_clears_matching_toast_and_preserves_others() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    let mut pending = Some(arm_deep_link_open_confirm(
        &mut app,
        "/Users/dev/repo".to_owned(),
        5_000,
        "dl-10".to_owned(),
        false,
    ));

    // Before the 15s deadline, expiration is a no-op.
    assert!(!expire_deep_link_open_confirm_if_needed(
        &mut app,
        &mut pending,
        5_000 + DEEP_LINK_CONFIRM_TTL_MS - 1
    ));
    assert!(pending.is_some());
    assert!(app.state.toast.is_some());
    assert!(app.state.toast_action.is_some());

    // At the 15s deadline, both pending state and matching toast disappear automatically.
    assert!(expire_deep_link_open_confirm_if_needed(
        &mut app,
        &mut pending,
        5_000 + DEEP_LINK_CONFIRM_TTL_MS
    ));
    assert!(pending.is_none());
    assert!(app.state.toast.is_none());
    assert!(app.state.toast_action.is_none());

    // If another toast replaced the confirmation toast, expiration must not clear it.
    let mut replaced = Some(arm_deep_link_open_confirm(
        &mut app,
        "/Users/dev/repo".to_owned(),
        10_000,
        "dl-11".to_owned(),
        false,
    ));
    app.state.toast = Some(ToastMessage {
        text: "Copied".to_owned(),
        tone: ToastTone::Default,
    });
    app.state.toast_action = None;
    assert!(expire_deep_link_open_confirm_if_needed(
        &mut app,
        &mut replaced,
        10_000 + DEEP_LINK_CONFIRM_TTL_MS
    ));
    assert!(replaced.is_none());
    assert_eq!(
        app.state.toast.as_ref().map(|t| t.text.as_str()),
        Some("Copied")
    );
}

#[test]
fn deferred_cold_start_deep_link_confirm_does_not_expire_before_display() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    let mut pending = Some(super::PendingDeepLinkConfirm {
        cwd: "/Volumes/MyDisk/repo".to_owned(),
        token: "dl-deferred".to_owned(),
        expires_at_ms: 5_000 + DEEP_LINK_CONFIRM_TTL_MS,
        reapply_after_boot: true,
    });

    // Even well past the initial deadline, a deferred prompt stays pending until shown.
    assert!(!expire_deep_link_open_confirm_if_needed(
        &mut app,
        &mut pending,
        5_000 + DEEP_LINK_CONFIRM_TTL_MS * 3
    ));
    assert!(pending.is_some());

    // Once displayed and refreshed, it expires normally at the refreshed deadline.
    let shown_at = 5_000 + DEEP_LINK_CONFIRM_TTL_MS * 3;
    if let Some(p) = pending.as_mut() {
        p.reapply_after_boot = false;
        p.expires_at_ms = shown_at + DEEP_LINK_CONFIRM_TTL_MS;
    }
    assert!(!expire_deep_link_open_confirm_if_needed(
        &mut app,
        &mut pending,
        shown_at + DEEP_LINK_CONFIRM_TTL_MS - 1
    ));
    assert!(expire_deep_link_open_confirm_if_needed(
        &mut app,
        &mut pending,
        shown_at + DEEP_LINK_CONFIRM_TTL_MS
    ));
    assert!(pending.is_none());
}

#[test]
fn deep_link_batch_limiter_caps_window_and_session_creation_to_one_per_batch() {
    let mut limiter = DeepLinkBatchLimiter::default();
    let new_win_a = DeepLink::Session {
        uid: "s1".to_owned(),
        branch: "main".to_owned(),
        new_window: true,
    };
    let new_win_b = DeepLink::Team {
        team_id: 2,
        new_window: true,
    };
    let new_session = DeepLink::NewSession {
        path: Some("/Users/dev/repo".to_owned()),
        new_window: false,
    };
    let read_only_session = DeepLink::Session {
        uid: "s3".to_owned(),
        branch: "main".to_owned(),
        new_window: false,
    };
    let matched_open = DeepLink::OpenWorkspace {
        path: "/Users/dev/repo".to_owned(),
        new_window: false,
    };

    // First creation-class link succeeds and subsequent ones in the same batch are dropped.
    assert!(limiter.allow(&new_win_a, false));
    assert!(!limiter.allow(&new_win_b, false));
    assert!(!limiter.allow(&new_session, false));
    assert!(!limiter.allow(&matched_open, false));

    // Read-only focus/switch links remain unaffected in the same batch.
    assert!(limiter.allow(&read_only_session, false));
    assert!(limiter.allow(&matched_open, true));

    // Cold-start budget carryover blocks creation links in the immediate follow-up drain.
    let mut carried = DeepLinkBatchLimiter::with_creation_used(true);
    assert!(!carried.allow(&new_win_a, false));
    assert!(!carried.allow(&new_session, false));
    assert!(carried.allow(&read_only_session, false));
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

#[test]
fn min_window_size_clamps_policy_cli_restore_and_persistence() {
    use std::sync::Arc;

    // 1. Policy helper table-driven cases.
    let cases = [
        ((0, 0), (super::MIN_WINDOW_WIDTH, super::MIN_WINDOW_HEIGHT)),
        ((200, 300), (390, 480)),
        ((300, 600), (390, 600)),
        ((800, 300), (800, 480)),
        ((390, 480), (390, 480)),
        ((1440, 900), (1440, 900)),
    ];
    for ((w, h), expected) in cases {
        assert_eq!(super::clamp_window_size(w, h), expected, "input ({w}, {h})");
    }

    // 2. CLI `--size` clamping and zero rejection.
    let small = parse_window_config(&["--size".to_owned(), "300x400".to_owned()])
        .expect("small --size should clamp");
    assert_eq!((small.width, small.height), (390, 480));
    assert!(small.size_explicit);

    let zero_w = parse_window_config(&["--size".to_owned(), "0x480".to_owned()]);
    assert!(zero_w.is_err(), "0x480 must still be rejected");

    let normal = parse_window_config(&["--size".to_owned(), "1280x800".to_owned()])
        .expect("normal --size should parse");
    assert_eq!((normal.width, normal.height), (1280, 800));

    // 3. Restoring legacy undersized `ui-state.json` window_size clamps to 390x480.
    let mut restored = parse_window_config(&[]).expect("default config");
    super::apply_saved_window_size(&mut restored, Some((280, 360)));
    assert_eq!((restored.width, restored.height), (390, 480));

    let mut explicit = parse_window_config(&["--size".to_owned(), "1200x760".to_owned()])
        .expect("explicit config");
    super::apply_saved_window_size(&mut explicit, Some((280, 360)));
    assert_eq!((explicit.width, explicit.height), (1200, 760));

    // 4. `LiveTransport::save_window_size` clamps before writing to `ui-state.json`.
    let tmp_dir =
        std::env::temp_dir().join(format!("vf-desktop-min-size-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let state_path = tmp_dir.join("ui-state.json");
    let _ = std::fs::remove_file(&state_path);
    let mut transport = crate::live_transport::LiveTransport::new(
        "http://127.0.0.1:1".to_owned(),
        None,
        Some(state_path.clone()),
        Arc::new(|_| {}),
    );
    transport.save_window_size(200, 300);
    let loaded = crate::storage::load_ui_state(&state_path);
    assert_eq!(loaded.window_size, Some((390, 480)));
    let _ = std::fs::remove_file(&state_path);
    let _ = std::fs::remove_dir(&tmp_dir);
}
