//! Dock badge aggregation and app-bundle-guarded macOS system notifications.

use std::sync::{Arc, Mutex};

use vf_harness_proto::session::SessionStatus;
use vf_web::app::{AwayMark, VfWebApp};

static ACTIVATE_CALLBACK: Mutex<Option<Arc<dyn Fn() + Send + Sync>>> = Mutex::new(None);

/// Registers the callback invoked when a user clicks a macOS system notification.
pub fn register_activate_callback(cb: Arc<dyn Fn() + Send + Sync>) {
    if let Ok(mut guard) = ACTIVATE_CALLBACK.lock() {
        *guard = Some(cb);
    }
}

#[cfg(any(target_os = "macos", test))]
fn invoke_activate_callback() -> bool {
    let cb = ACTIVATE_CALLBACK
        .lock()
        .ok()
        .and_then(|guard| guard.clone());
    if let Some(callback) = cb {
        callback();
        true
    } else {
        false
    }
}

/// Computes the macOS Dock tile badge label from pending local items, waiting sessions, and
/// background completion state.
pub fn compute_dock_badge(
    pending_local: usize,
    asks_you_sessions: usize,
    away: Option<AwayMark>,
    window_focused: bool,
) -> Option<String> {
    let total = pending_local.saturating_add(asks_you_sessions);
    if total > 0 {
        return Some(total.to_string());
    }
    if away == Some(AwayMark::Done) && !window_focused {
        return Some("•".to_owned());
    }
    None
}

/// Counts pending attention items in the active session or team and deduplicates other left-rail
/// sessions in `SessionStatus::AsksYou`.
pub fn count_pending_attention(app: &VfWebApp) -> (usize, usize) {
    let approvals = app.state.pending_approvals().len();
    let sandbox_waits = app.state.active_sandbox_denials().len();
    let questions = app.state.pending_questions.len();
    let team_questions = app
        .team
        .as_ref()
        .map_or(0, |t| usize::from(t.latest_question().is_some()));
    let pending_local = approvals
        .saturating_add(sandbox_waits)
        .saturating_add(questions)
        .saturating_add(team_questions);

    let active_uid: Option<&str> = if let Some(team) = &app.team {
        Some(team.snapshot.lead.as_str())
    } else {
        app.state.session.as_ref().map(|s| s.uid.as_str())
    };

    let asks_you_sessions = app
        .sessions
        .rows
        .iter()
        .filter(|row| {
            !row.archived
                && row.status == SessionStatus::AsksYou
                && !(pending_local > 0 && Some(row.uid.as_str()) == active_uid)
        })
        .count();

    (pending_local, asks_you_sessions)
}

/// Computes the Dock badge label directly from `VfWebApp` state and current window focus.
pub fn dock_badge_for_app(app: &VfWebApp, window_focused: bool) -> Option<String> {
    let (pending_local, asks_you_sessions) = count_pending_attention(app);
    compute_dock_badge(
        pending_local,
        asks_you_sessions,
        app.away_mark(),
        window_focused,
    )
}

/// Returns whether bundle metadata represents a real `.app` bundle with a non-empty identifier.
pub fn is_valid_app_bundle_meta(bundle_path: Option<&str>, bundle_id: Option<&str>) -> bool {
    let Some(path) = bundle_path else {
        return false;
    };
    let Some(id) = bundle_id else {
        return false;
    };
    let trimmed = path.trim_end_matches('/');
    trimmed.ends_with(".app") && !id.trim().is_empty()
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyClass, AnyObject, Bool};
    use objc2::{AnyThread, class, define_class, msg_send};
    use objc2_foundation::{NSObject, NSObjectProtocol, NSString, NSURL};

    use super::is_valid_app_bundle_meta;

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "UserNotifications", kind = "framework")]
    unsafe extern "C" {}

    unsafe extern "C" {
        static _NSConcreteGlobalBlock: c_void;
    }

    const BLOCK_IS_GLOBAL: i32 = 1 << 28;
    const UN_AUTH_OPTION_BADGE: usize = 1 << 0;
    const UN_AUTH_OPTION_SOUND: usize = 1 << 1;
    const UN_AUTH_OPTION_ALERT: usize = 1 << 2;

    static NOTIFY_SEQ: AtomicU64 = AtomicU64::new(1);

    #[repr(C)]
    struct BlockDescriptor {
        reserved: usize,
        size: usize,
    }

    #[repr(C)]
    struct AuthCompletionBlock {
        isa: *const c_void,
        flags: i32,
        reserved: i32,
        invoke: extern "C" fn(*const c_void, Bool, *mut AnyObject),
        descriptor: *const BlockDescriptor,
    }

    unsafe impl Sync for AuthCompletionBlock {}

    #[repr(C)]
    struct VoidCompletionBlockHeader {
        _isa: *const c_void,
        _flags: i32,
        _reserved: i32,
        invoke: unsafe extern "C" fn(*const c_void),
    }

    #[repr(C)]
    struct OptionCompletionBlockHeader {
        _isa: *const c_void,
        _flags: i32,
        _reserved: i32,
        invoke: unsafe extern "C" fn(*const c_void, usize),
    }

    const UN_PRESENTATION_OPTION_SOUND: usize = 1 << 1;
    const UN_PRESENTATION_OPTION_BANNER: usize = 1 << 4;

    extern "C" fn noop_auth_completion(
        _block: *const c_void,
        _granted: Bool,
        _error: *mut AnyObject,
    ) {
    }

    static AUTH_BLOCK_DESC: BlockDescriptor = BlockDescriptor {
        reserved: 0,
        size: std::mem::size_of::<AuthCompletionBlock>(),
    };

    static NOOP_AUTH_BLOCK: AuthCompletionBlock = AuthCompletionBlock {
        isa: &raw const _NSConcreteGlobalBlock,
        flags: BLOCK_IS_GLOBAL,
        reserved: 0,
        invoke: noop_auth_completion,
        descriptor: &raw const AUTH_BLOCK_DESC,
    };

    define_class!(
        #[unsafe(super(NSObject))]
        #[name = "VfNotificationCenterDelegate"]
        struct VfNotificationCenterDelegate;

        unsafe impl NSObjectProtocol for VfNotificationCenterDelegate {}

        impl VfNotificationCenterDelegate {
            #[unsafe(method(userNotificationCenter:willPresentNotification:withCompletionHandler:))]
            fn will_present_notification(
                &self,
                _center: *mut AnyObject,
                _notification: *mut AnyObject,
                completion_handler: *const c_void,
            ) {
                if !completion_handler.is_null() {
                    unsafe {
                        let header = &*(completion_handler.cast::<OptionCompletionBlockHeader>());
                        (header.invoke)(
                            completion_handler,
                            UN_PRESENTATION_OPTION_BANNER | UN_PRESENTATION_OPTION_SOUND,
                        );
                    }
                }
            }

            #[unsafe(method(userNotificationCenter:didReceiveNotificationResponse:withCompletionHandler:))]
            fn did_receive_response(
                &self,
                _center: *mut AnyObject,
                _response: *mut AnyObject,
                completion_handler: *const c_void,
            ) {
                unsafe {
                    let ns_app: *mut AnyObject =
                        msg_send![class!(NSApplication), sharedApplication];
                    if !ns_app.is_null() {
                        let _: () = msg_send![ns_app, activateIgnoringOtherApps: true];
                    }
                    let _ = super::invoke_activate_callback();
                    if !completion_handler.is_null() {
                        let header = &*(completion_handler.cast::<VoidCompletionBlockHeader>());
                        (header.invoke)(completion_handler);
                    }
                }
            }
        }
    );

    struct DelegateHolder(Retained<VfNotificationCenterDelegate>);
    unsafe impl Send for DelegateHolder {}
    unsafe impl Sync for DelegateHolder {}

    static NOTIFICATION_DELEGATE: OnceLock<DelegateHolder> = OnceLock::new();

    fn shared_delegate() -> &'static VfNotificationCenterDelegate {
        &NOTIFICATION_DELEGATE
            .get_or_init(|| {
                let this = VfNotificationCenterDelegate::alloc().set_ivars(());
                let retained: Retained<VfNotificationCenterDelegate> =
                    unsafe { msg_send![super(this), init] };
                DelegateHolder(retained)
            })
            .0
    }

    /// Returns true only when running inside a real `.app` bundle with a bundle identifier.
    pub fn has_valid_app_bundle() -> bool {
        autoreleasepool(|_| unsafe {
            let bundle: *mut AnyObject = msg_send![class!(NSBundle), mainBundle];
            if bundle.is_null() {
                return false;
            }
            let url: Option<Retained<NSURL>> = msg_send![bundle, bundleURL];
            let path = url.and_then(|u| u.path()).map(|p| p.to_string());
            let id: Option<Retained<NSString>> = msg_send![bundle, bundleIdentifier];
            let id_str = id.map(|s| s.to_string());
            is_valid_app_bundle_meta(path.as_deref(), id_str.as_deref())
        })
    }

    /// Updates the macOS Dock tile badge label.
    pub fn set_dock_badge(label: Option<&str>) {
        autoreleasepool(|_| unsafe {
            let ns_app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
            if ns_app.is_null() {
                return;
            }
            let tile: *mut AnyObject = msg_send![ns_app, dockTile];
            if tile.is_null() {
                return;
            }
            match label {
                Some(text) if !text.is_empty() => {
                    let ns_label = NSString::from_str(text);
                    let _: () = msg_send![tile, setBadgeLabel: &*ns_label];
                }
                _ => {
                    let nil_str: *const NSString = ptr::null();
                    let _: () = msg_send![tile, setBadgeLabel: nil_str];
                }
            }
        });
    }

    /// Requests macOS user notification authorization when running inside a valid `.app` bundle.
    /// Safely degrades to `false` without touching `UNUserNotificationCenter` in bare binaries.
    pub fn request_authorization() -> bool {
        if !has_valid_app_bundle() {
            return false;
        }
        autoreleasepool(|_| unsafe {
            let Some(center_cls) = AnyClass::get(c"UNUserNotificationCenter") else {
                return false;
            };
            let center: *mut AnyObject = msg_send![center_cls, currentNotificationCenter];
            if center.is_null() {
                return false;
            }
            let delegate = shared_delegate();
            let _: () = msg_send![center, setDelegate: delegate];
            let options = UN_AUTH_OPTION_BADGE | UN_AUTH_OPTION_SOUND | UN_AUTH_OPTION_ALERT;
            let block_ptr = (&raw const NOOP_AUTH_BLOCK).cast::<c_void>();
            let _: () = msg_send![
                center,
                requestAuthorizationWithOptions: options,
                completionHandler: block_ptr
            ];
            true
        })
    }

    /// Posts an away completion notification when running inside a valid `.app` bundle.
    /// Safely degrades to `false` without touching `UNUserNotificationCenter` in bare binaries.
    pub fn post_away_notification(title: &str) -> bool {
        if !has_valid_app_bundle() || title.trim().is_empty() {
            return false;
        }
        autoreleasepool(|_| unsafe {
            let Some(center_cls) = AnyClass::get(c"UNUserNotificationCenter") else {
                return false;
            };
            let Some(content_cls) = AnyClass::get(c"UNMutableNotificationContent") else {
                return false;
            };
            let Some(req_cls) = AnyClass::get(c"UNNotificationRequest") else {
                return false;
            };
            let center: *mut AnyObject = msg_send![center_cls, currentNotificationCenter];
            if center.is_null() {
                return false;
            }
            let delegate = shared_delegate();
            let _: () = msg_send![center, setDelegate: delegate];

            let content_alloc: *mut AnyObject = msg_send![content_cls, alloc];
            let content_raw: *mut AnyObject = msg_send![content_alloc, init];
            let Some(content) = Retained::from_raw(content_raw) else {
                return false;
            };
            let ns_title = NSString::from_str("Vesperforge");
            let ns_body = NSString::from_str(title);
            let _: () = msg_send![&*content, setTitle: &*ns_title];
            let _: () = msg_send![&*content, setBody: &*ns_body];

            let seq = NOTIFY_SEQ.fetch_add(1, Ordering::Relaxed);
            let ns_id = NSString::from_str(&format!("vf-away-{seq}"));
            let nil_trigger: *const AnyObject = ptr::null();
            let req: *mut AnyObject = msg_send![
                req_cls,
                requestWithIdentifier: &*ns_id,
                content: &*content,
                trigger: nil_trigger
            ];
            if req.is_null() {
                return false;
            }
            let nil_block: *const c_void = ptr::null();
            let _: () = msg_send![
                center,
                addNotificationRequest: req,
                withCompletionHandler: nil_block
            ];
            true
        })
    }
}

/// Returns true only when running inside a valid macOS `.app` bundle.
#[cfg(target_os = "macos")]
pub fn has_valid_app_bundle() -> bool {
    macos::has_valid_app_bundle()
}

/// Returns false on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn has_valid_app_bundle() -> bool {
    false
}

/// Updates the macOS Dock tile badge label.
#[cfg(target_os = "macos")]
pub fn set_dock_badge(label: Option<&str>) {
    macos::set_dock_badge(label);
}

/// No-op on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn set_dock_badge(_label: Option<&str>) {}

/// Requests system notification authorization when running inside a valid `.app` bundle.
#[cfg(target_os = "macos")]
pub fn request_authorization() -> bool {
    macos::request_authorization()
}

/// No-op on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn request_authorization() -> bool {
    false
}

/// Posts a background completion notification when running inside a valid `.app` bundle.
#[cfg(target_os = "macos")]
pub fn post_away_notification(title: &str) -> bool {
    macos::post_away_notification(title)
}

/// No-op on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn post_away_notification(_title: &str) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use vf_gpui::theme::ThemeMode;
    use vf_harness_proto::session::{SessionStatus, SessionSummary};
    use vf_web::app::{AwayMark, VfWebApp};

    use super::{
        compute_dock_badge, count_pending_attention, has_valid_app_bundle,
        invoke_activate_callback, is_valid_app_bundle_meta, post_away_notification,
        register_activate_callback, request_authorization,
    };

    fn session_row(uid: &str, status: SessionStatus, archived: bool) -> SessionSummary {
        SessionSummary {
            uid: uid.to_owned(),
            workspace: "/tmp/repo".to_owned(),
            source_workspace: None,
            title: uid.to_owned(),
            archived,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: 1000,
            team: None,
            isolation: None,
        }
    }

    #[test]
    fn dock_badge_matrix_covers_counts_done_dot_and_focus_clear() {
        assert_eq!(compute_dock_badge(0, 0, None, true), None);
        assert_eq!(compute_dock_badge(0, 0, None, false), None);
        assert_eq!(
            compute_dock_badge(0, 0, Some(AwayMark::Done), false),
            Some("•".to_owned())
        );
        assert_eq!(compute_dock_badge(0, 0, Some(AwayMark::Done), true), None);
        assert_eq!(
            compute_dock_badge(0, 0, Some(AwayMark::Waiting), false),
            None
        );
        assert_eq!(
            compute_dock_badge(2, 0, Some(AwayMark::Done), false),
            Some("2".to_owned())
        );
        assert_eq!(compute_dock_badge(1, 3, None, true), Some("4".to_owned()));
    }

    #[test]
    fn count_pending_attention_deduplicates_active_session_asks_you() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.sessions.rows = vec![
            session_row("s-active", SessionStatus::AsksYou, false),
            session_row("s-other", SessionStatus::AsksYou, false),
            session_row("s-archived", SessionStatus::AsksYou, true),
            session_row("s-idle", SessionStatus::Idle, false),
        ];
        app.state.session = Some(vf_harness_proto::tree::SessionMeta {
            uid: "s-active".to_owned(),
            title: "Active".to_owned(),
            workspace_root: "/tmp/repo".to_owned(),
            active_branch: "main".to_owned(),
            created_ms: 1000,
            archived: false,
        });

        // With zero local pending overlays, both active and other AsksYou rows count once.
        let (local0, asks0) = count_pending_attention(&app);
        assert_eq!((local0, asks0), (0, 2));

        // When a local pending question exists on s-active, s-active is deduplicated from asks.
        app.state.pending_questions.insert(
            10,
            vf_harness_proto::plan::AskUserRequest {
                call_node_id: 10,
                fingerprint: "fp1".to_owned(),
                run_id: 1,
                question: vf_harness_proto::plan::AskUserQuestion {
                    question: "Proceed?".to_owned(),
                    options: Vec::new(),
                    multiple: false,
                    allow_custom: true,
                    placeholder: None,
                },
            },
        );
        let (local1, asks1) = count_pending_attention(&app);
        assert_eq!((local1, asks1), (1, 1));
        assert_eq!(
            compute_dock_badge(local1, asks1, None, true),
            Some("2".to_owned())
        );
    }

    #[test]
    fn a_sandbox_wait_counts_once_before_and_after_the_list_shows_it() {
        let mut fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../fixtures/sandbox-protocol.json"))
                .expect("fixture");
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_path_snapshot(
            serde_json::from_value(fixture["waiting"].take()).expect("snapshot"),
        );
        for status in [SessionStatus::Running, SessionStatus::AsksYou] {
            app.sessions.rows = vec![session_row("sandbox-1", status, false)];
            assert_eq!(count_pending_attention(&app), (1, 0), "{status:?}");
        }
    }

    #[test]
    fn app_bundle_metadata_guard_rejects_bare_binaries() {
        assert!(!is_valid_app_bundle_meta(None, None));
        assert!(!is_valid_app_bundle_meta(
            Some("/Applications/Vesperforge.app"),
            None
        ));
        assert!(!is_valid_app_bundle_meta(
            Some("/Applications/Vesperforge.app"),
            Some("")
        ));
        assert!(!is_valid_app_bundle_meta(
            Some("/Applications/Vesperforge.app"),
            Some("   ")
        ));
        assert!(!is_valid_app_bundle_meta(
            Some("/target/debug/deps"),
            Some("dev.vesperforge.desktop")
        ));
        assert!(is_valid_app_bundle_meta(
            Some("/Applications/Vesperforge.app"),
            Some("dev.vesperforge.desktop")
        ));
        assert!(is_valid_app_bundle_meta(
            Some("/tmp/Vesperforge.app/"),
            Some("dev.vesperforge.desktop")
        ));
    }

    #[test]
    fn bare_binary_notification_calls_degrade_without_exception() {
        assert!(!has_valid_app_bundle());
        assert!(!request_authorization());
        assert!(!post_away_notification("Done"));
    }

    #[test]
    fn activate_callback_registration_invokes_registered_handler() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        register_activate_callback(Arc::new(move || {
            hits_clone.fetch_add(1, Ordering::SeqCst);
        }));
        assert!(invoke_activate_callback());
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert!(invoke_activate_callback());
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }
}
