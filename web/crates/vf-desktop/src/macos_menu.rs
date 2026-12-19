//! Native macOS NSMenu bar and cross-platform desktop shortcut routing.

use std::time::{Duration, Instant};

use vf_gpui::theme::FONT_SCALE_RANGE;
use vf_web::app::{UiEvent, VfWebApp};
use vf_web::state::ClientIntent;

/// Font scale step for zoom actions.
pub const FONT_SCALE_STEP: f32 = 0.1;

/// Window within which a duplicate non-repeat menu/keyboard shortcut event is suppressed.
pub const SHORTCUT_DEDUP_WINDOW: Duration = Duration::from_millis(25);

/// Native desktop menu and keyboard actions shared across menu items and key routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(isize)]
pub enum DesktopAction {
    NewSession = 1,
    NewWorktreeSession = 2,
    NewTeam = 3,
    CloseLayerOrWindow = 4,
    FocusComposer = 5,
    OpenSettings = 6,
    CommandPalette = 7,
    ToggleLeftSidebar = 8,
    ToggleRightSidebar = 9,
    ZoomIn = 10,
    ZoomOut = 11,
    ZoomReset = 12,
    Undo = 13,
    Redo = 14,
    Cut = 15,
    Copy = 16,
    Paste = 17,
    SelectAll = 18,
    Quit = 19,
    ShowWindow = 20,
    AppDidBecomeActive = 21,
    NewWindow = 22,
}

impl DesktopAction {
    /// Decodes a menu item integer tag back into a desktop action.
    pub fn from_tag(tag: isize) -> Option<Self> {
        match tag {
            1 => Some(Self::NewSession),
            2 => Some(Self::NewWorktreeSession),
            3 => Some(Self::NewTeam),
            4 => Some(Self::CloseLayerOrWindow),
            5 => Some(Self::FocusComposer),
            6 => Some(Self::OpenSettings),
            7 => Some(Self::CommandPalette),
            8 => Some(Self::ToggleLeftSidebar),
            9 => Some(Self::ToggleRightSidebar),
            10 => Some(Self::ZoomIn),
            11 => Some(Self::ZoomOut),
            12 => Some(Self::ZoomReset),
            13 => Some(Self::Undo),
            14 => Some(Self::Redo),
            15 => Some(Self::Cut),
            16 => Some(Self::Copy),
            17 => Some(Self::Paste),
            18 => Some(Self::SelectAll),
            19 => Some(Self::Quit),
            20 => Some(Self::ShowWindow),
            21 => Some(Self::AppDidBecomeActive),
            22 => Some(Self::NewWindow),
            _ => None,
        }
    }
}

/// Deduplicates a single physical keystroke delivered through both `NSMenu` and `KeyboardInput`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShortcutDedup {
    last_handled: Option<(DesktopAction, Instant)>,
}

impl ShortcutDedup {
    /// Returns true when the same action arrived again within `SHORTCUT_DEDUP_WINDOW` and is not
    /// an intentional key-repeat event.
    pub fn should_skip(&self, action: DesktopAction, now: Instant, is_repeat: bool) -> bool {
        if is_repeat {
            return false;
        }
        matches!(
            self.last_handled,
            Some((prev, at)) if prev == action && now.saturating_duration_since(at) < SHORTCUT_DEDUP_WINDOW
        )
    }

    /// Records that `action` was handled at `now`.
    pub fn record(&mut self, action: DesktopAction, now: Instant) {
        self.last_handled = Some((action, now));
    }
}

/// Standard edit menu actions routed to the active text input or canvas selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditAction {
    Undo,
    Redo,
    Cut,
    Copy,
    Paste,
    SelectAll,
}

/// Outcome of a Cmd+W close request against the current workbench layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseLayerOutcome {
    ClosedLayer,
    CloseWindow,
}

/// Result of routing a `DesktopAction` against `VfWebApp`.
#[derive(Debug, Default)]
pub struct ActionOutcome {
    pub intents: Vec<ClientIntent>,
    pub ui_events: Vec<UiEvent>,
    pub close_window: bool,
    pub show_window: bool,
    pub app_did_become_active: bool,
    pub new_window: bool,
    pub quit_app: bool,
    pub focus_composer: bool,
    pub font_scale_changed: Option<f32>,
    pub edit_action: Option<EditAction>,
}

/// Computes the next clamped font scale rounded to one decimal place.
pub fn step_font_scale(current: f32, delta_steps: i8) -> f32 {
    let base = if current.is_finite() { current } else { 1.0 };
    let next = base + f32::from(delta_steps) * FONT_SCALE_STEP;
    let rounded = (next * 10.0).round() / 10.0;
    rounded.clamp(*FONT_SCALE_RANGE.start(), *FONT_SCALE_RANGE.end())
}

/// Matches desktop-reclaimed and standard edit keyboard shortcuts so keyboard and native menu
/// items share one deduplicated action pipeline.
pub fn match_desktop_shortcut(
    super_key: bool,
    ctrl: bool,
    alt: bool,
    shift: bool,
    key: &str,
    in_tree_search: bool,
) -> Option<DesktopAction> {
    if !super_key {
        return None;
    }
    let lower = key.to_ascii_lowercase();
    if ctrl {
        return match (alt, shift, lower.as_str()) {
            (false, false, "n") => Some(DesktopAction::NewWindow),
            _ => None,
        };
    }
    match (alt, shift, lower.as_str()) {
        (false, false, "n") => Some(DesktopAction::NewSession),
        (false, true, "n") => Some(DesktopAction::NewWorktreeSession),
        (true, false, "n") => Some(DesktopAction::NewTeam),
        (false, false, "w") => Some(DesktopAction::CloseLayerOrWindow),
        (false, false, "l") if !in_tree_search => Some(DesktopAction::FocusComposer),
        (false, false, ",") => Some(DesktopAction::OpenSettings),
        (false, false, "k") => Some(DesktopAction::CommandPalette),
        (false, false, "b") => Some(DesktopAction::ToggleLeftSidebar),
        (true, false, "b") => Some(DesktopAction::ToggleRightSidebar),
        (false, _, "+" | "=") => Some(DesktopAction::ZoomIn),
        (false, false, "-") => Some(DesktopAction::ZoomOut),
        (false, false, "0") => Some(DesktopAction::ZoomReset),
        (false, false, "z") => Some(DesktopAction::Undo),
        (false, true, "z") => Some(DesktopAction::Redo),
        (false, false, "x") => Some(DesktopAction::Cut),
        (false, false, "c") => Some(DesktopAction::Copy),
        (false, false, "v") => Some(DesktopAction::Paste),
        (false, false, "a") => Some(DesktopAction::SelectAll),
        (false, false, "q") => Some(DesktopAction::Quit),
        _ => None,
    }
}

/// Closes one open modal, popover, tree overlay, drawer, or global page through `VfWebApp`'s
/// `SurfaceId` table, or requests closing the desktop window when the workbench is clean.
/// Never terminates the background harness daemon.
pub fn close_top_layer_or_window(app: &mut VfWebApp) -> (CloseLayerOutcome, ActionOutcome) {
    let mut out = ActionOutcome::default();
    if let Some(intents) = app.close_top_desktop_layer() {
        out.intents = intents;
        (CloseLayerOutcome::ClosedLayer, out)
    } else {
        out.close_window = true;
        (CloseLayerOutcome::CloseWindow, out)
    }
}

/// Routes a `DesktopAction` to `VfWebApp` and returns follow-up intents and shell effects.
pub fn route_desktop_action(
    app: &mut VfWebApp,
    action: DesktopAction,
    in_tree_search: bool,
    current_font_scale: f32,
    sid: &str,
    bid: &str,
) -> ActionOutcome {
    let mut out = ActionOutcome::default();
    let cwd = app
        .state
        .session
        .as_ref()
        .map(|s| s.workspace_root.clone())
        .unwrap_or_default();
    match action {
        DesktopAction::NewSession => {
            out.intents.push(ClientIntent::NewSession { cwd });
        }
        DesktopAction::NewWorktreeSession => {
            out.intents.push(ClientIntent::NewWorktreeSession { cwd });
        }
        DesktopAction::NewTeam => {
            let (_, intents) = app.route_key_down_with_repeat(
                true,
                false,
                true,
                false,
                "n".to_owned(),
                false,
                sid,
                bid,
            );
            out.intents = intents;
        }
        DesktopAction::CloseLayerOrWindow => {
            let (_, close_out) = close_top_layer_or_window(app);
            return close_out;
        }
        DesktopAction::FocusComposer => {
            if in_tree_search {
                out.ui_events.push(UiEvent::EphemeralKeyDown {
                    id: "vf-tree-search".to_owned(),
                    purpose: "tree-search".to_owned(),
                    key: "l".to_owned(),
                    shift: false,
                    mod_primary: true,
                });
            } else {
                out.focus_composer = true;
            }
        }
        DesktopAction::OpenSettings => {
            let (_, intents) = app.route_key_down_with_repeat(
                true,
                false,
                false,
                false,
                ",".to_owned(),
                false,
                sid,
                bid,
            );
            out.intents = intents;
        }
        DesktopAction::CommandPalette => {
            let (_, intents) = app.route_key_down_with_repeat(
                true,
                false,
                false,
                false,
                "k".to_owned(),
                false,
                sid,
                bid,
            );
            out.intents = intents;
        }
        DesktopAction::ToggleLeftSidebar => {
            let (_, intents) = app.route_key_down_with_repeat(
                true,
                false,
                false,
                false,
                "b".to_owned(),
                false,
                sid,
                bid,
            );
            out.intents = intents;
        }
        DesktopAction::ToggleRightSidebar => {
            let (_, intents) = app.route_key_down_with_repeat(
                true,
                false,
                true,
                false,
                "b".to_owned(),
                false,
                sid,
                bid,
            );
            out.intents = intents;
        }
        DesktopAction::ZoomIn => {
            let next = step_font_scale(current_font_scale, 1);
            let applied = app.set_font_scale(next);
            out.font_scale_changed = Some(applied);
        }
        DesktopAction::ZoomOut => {
            let next = step_font_scale(current_font_scale, -1);
            let applied = app.set_font_scale(next);
            out.font_scale_changed = Some(applied);
        }
        DesktopAction::ZoomReset => {
            let applied = app.set_font_scale(1.0);
            out.font_scale_changed = Some(applied);
        }
        DesktopAction::Undo => out.edit_action = Some(EditAction::Undo),
        DesktopAction::Redo => out.edit_action = Some(EditAction::Redo),
        DesktopAction::Cut => out.edit_action = Some(EditAction::Cut),
        DesktopAction::Copy => out.edit_action = Some(EditAction::Copy),
        DesktopAction::Paste => out.edit_action = Some(EditAction::Paste),
        DesktopAction::SelectAll => out.edit_action = Some(EditAction::SelectAll),
        DesktopAction::Quit => out.quit_app = true,
        DesktopAction::ShowWindow => out.show_window = true,
        DesktopAction::AppDidBecomeActive => out.app_did_become_active = true,
        DesktopAction::NewWindow => out.new_window = true,
    }
    out
}

#[cfg(target_os = "macos")]
mod macos {
    use std::sync::Arc;

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyObject, Sel};
    use objc2::{AnyThread, DeclaredClass, class, define_class, msg_send, sel};
    use objc2_foundation::{NSObject, NSObjectProtocol, NSString};

    use super::DesktopAction;

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}

    const MOD_SHIFT: usize = 1 << 17;
    const MOD_CONTROL: usize = 1 << 18;
    const MOD_OPTION: usize = 1 << 19;
    const MOD_COMMAND: usize = 1 << 20;
    const K_CORE_EVENT_CLASS: u32 = 0x6165_7674;
    const K_AE_REOPEN_APPLICATION: u32 = 0x7261_7070;
    const K_INTERNET_EVENT_CLASS: u32 = 0x4755_524c;
    const K_AE_GET_URL: u32 = 0x4755_524c;
    const KEY_DIRECT_OBJECT: u32 = 0x2d2d_2d2d;

    struct MenuTargetIvars {
        callback: Arc<dyn Fn(DesktopAction) + Send + Sync>,
    }

    define_class!(
        #[unsafe(super(NSObject))]
        #[name = "VfDesktopMenuTarget"]
        #[ivars = MenuTargetIvars]
        struct VfDesktopMenuTarget;

        unsafe impl NSObjectProtocol for VfDesktopMenuTarget {}

        impl VfDesktopMenuTarget {
            #[unsafe(method(handleMenuAction:))]
            fn handle_menu_action(&self, sender: *mut AnyObject) {
                if sender.is_null() {
                    return;
                }
                let tag: isize = unsafe { msg_send![sender, tag] };
                if let Some(action) = DesktopAction::from_tag(tag) {
                    (self.ivars().callback)(action);
                }
            }

            #[unsafe(method(handleAppDidBecomeActive:))]
            fn handle_app_did_become_active(&self, _notification: *mut AnyObject) {
                (self.ivars().callback)(DesktopAction::AppDidBecomeActive);
            }

            #[unsafe(method(handleReopenAppleEvent:withReplyEvent:))]
            fn handle_reopen_apple_event(&self, _event: *mut AnyObject, _reply: *mut AnyObject) {
                (self.ivars().callback)(DesktopAction::ShowWindow);
            }
        }
    );

    impl VfDesktopMenuTarget {
        fn new(callback: Arc<dyn Fn(DesktopAction) + Send + Sync>) -> Retained<Self> {
            let this = Self::alloc().set_ivars(MenuTargetIvars { callback });
            unsafe { msg_send![super(this), init] }
        }
    }

    /// Retains the native Objective-C menu target for the lifetime of the desktop application.
    pub struct MenuHandle {
        target: Retained<VfDesktopMenuTarget>,
        _main_menu: Option<Retained<AnyObject>>,
    }

    impl Drop for MenuHandle {
        fn drop(&mut self) {
            autoreleasepool(|_| unsafe {
                let center: *mut AnyObject = msg_send![class!(NSNotificationCenter), defaultCenter];
                if !center.is_null() {
                    let _: () = msg_send![center, removeObserver: &*self.target];
                }
                let ae_mgr: *mut AnyObject =
                    msg_send![class!(NSAppleEventManager), sharedAppleEventManager];
                if !ae_mgr.is_null() {
                    let _: () = msg_send![
                        ae_mgr,
                        removeEventHandlerForEventClass: K_CORE_EVENT_CLASS,
                        andEventID: K_AE_REOPEN_APPLICATION
                    ];
                }
            });
        }
    }

    fn new_menu(title: &str) -> Option<Retained<AnyObject>> {
        let ns_title = NSString::from_str(title);
        unsafe {
            let alloc: *mut AnyObject = msg_send![class!(NSMenu), alloc];
            let ptr: *mut AnyObject = msg_send![alloc, initWithTitle: &*ns_title];
            Retained::from_raw(ptr)
        }
    }

    fn add_separator(menu: &AnyObject) {
        unsafe {
            let sep: *mut AnyObject = msg_send![class!(NSMenuItem), separatorItem];
            if !sep.is_null() {
                let _: () = msg_send![menu, addItem: sep];
            }
        }
    }

    fn add_action_item(
        menu: &AnyObject,
        target: &VfDesktopMenuTarget,
        title: &str,
        key: &str,
        mods: usize,
        action: DesktopAction,
    ) {
        let ns_title = NSString::from_str(title);
        let ns_key = NSString::from_str(key);
        let sel_action: Sel = sel!(handleMenuAction:);
        unsafe {
            let alloc: *mut AnyObject = msg_send![class!(NSMenuItem), alloc];
            let raw: *mut AnyObject = msg_send![
                alloc,
                initWithTitle: &*ns_title,
                action: sel_action,
                keyEquivalent: &*ns_key
            ];
            let Some(item) = Retained::from_raw(raw) else {
                return;
            };
            let _: () = msg_send![&*item, setKeyEquivalentModifierMask: mods];
            let _: () = msg_send![&*item, setTarget: target];
            let _: () = msg_send![&*item, setTag: action as isize];
            let _: () = msg_send![menu, addItem: &*item];
        }
    }

    fn add_responder_item(menu: &AnyObject, title: &str, action_sel: Sel, key: &str, mods: usize) {
        let ns_title = NSString::from_str(title);
        let ns_key = NSString::from_str(key);
        unsafe {
            let alloc: *mut AnyObject = msg_send![class!(NSMenuItem), alloc];
            let raw: *mut AnyObject = msg_send![
                alloc,
                initWithTitle: &*ns_title,
                action: action_sel,
                keyEquivalent: &*ns_key
            ];
            let Some(item) = Retained::from_raw(raw) else {
                return;
            };
            let _: () = msg_send![&*item, setKeyEquivalentModifierMask: mods];
            let _: () = msg_send![menu, addItem: &*item];
        }
    }

    fn attach_submenu(main_menu: &AnyObject, title: &str, submenu: &AnyObject) {
        let ns_title = NSString::from_str(title);
        let empty = NSString::from_str("");
        unsafe {
            let alloc: *mut AnyObject = msg_send![class!(NSMenuItem), alloc];
            let raw: *mut AnyObject = msg_send![
                alloc,
                initWithTitle: &*ns_title,
                action: Option::<Sel>::None,
                keyEquivalent: &*empty
            ];
            let Some(root_item) = Retained::from_raw(raw) else {
                return;
            };
            let _: () = msg_send![&*root_item, setSubmenu: submenu];
            let _: () = msg_send![main_menu, addItem: &*root_item];
        }
    }

    /// Installs the native macOS Vesperforge, File, Edit, View, and Window menus.
    pub fn install_main_menu(callback: Arc<dyn Fn(DesktopAction) + Send + Sync>) -> MenuHandle {
        autoreleasepool(|_| {
            let target = VfDesktopMenuTarget::new(callback);
            let Some(main_menu) = new_menu("MainMenu") else {
                return MenuHandle {
                    target,
                    _main_menu: None,
                };
            };

            if let Some(app_menu) = new_menu("Vesperforge") {
                add_action_item(
                    &app_menu,
                    &target,
                    "Settings...",
                    ",",
                    MOD_COMMAND,
                    DesktopAction::OpenSettings,
                );
                add_separator(&app_menu);
                add_action_item(
                    &app_menu,
                    &target,
                    "Quit Vesperforge",
                    "q",
                    MOD_COMMAND,
                    DesktopAction::Quit,
                );
                attach_submenu(&main_menu, "Vesperforge", &app_menu);
            }

            if let Some(file_menu) = new_menu("File") {
                add_action_item(
                    &file_menu,
                    &target,
                    "New Session",
                    "n",
                    MOD_COMMAND,
                    DesktopAction::NewSession,
                );
                add_action_item(
                    &file_menu,
                    &target,
                    "New Worktree Session",
                    "N",
                    MOD_COMMAND | MOD_SHIFT,
                    DesktopAction::NewWorktreeSession,
                );
                add_action_item(
                    &file_menu,
                    &target,
                    "New Agent Team",
                    "n",
                    MOD_COMMAND | MOD_OPTION,
                    DesktopAction::NewTeam,
                );
                add_action_item(
                    &file_menu,
                    &target,
                    "New Window",
                    "n",
                    MOD_COMMAND | MOD_CONTROL,
                    DesktopAction::NewWindow,
                );
                add_separator(&file_menu);
                add_action_item(
                    &file_menu,
                    &target,
                    "Close",
                    "w",
                    MOD_COMMAND,
                    DesktopAction::CloseLayerOrWindow,
                );
                attach_submenu(&main_menu, "File", &file_menu);
            }

            if let Some(edit_menu) = new_menu("Edit") {
                add_action_item(
                    &edit_menu,
                    &target,
                    "Undo",
                    "z",
                    MOD_COMMAND,
                    DesktopAction::Undo,
                );
                add_action_item(
                    &edit_menu,
                    &target,
                    "Redo",
                    "Z",
                    MOD_COMMAND | MOD_SHIFT,
                    DesktopAction::Redo,
                );
                add_separator(&edit_menu);
                add_action_item(
                    &edit_menu,
                    &target,
                    "Cut",
                    "x",
                    MOD_COMMAND,
                    DesktopAction::Cut,
                );
                add_action_item(
                    &edit_menu,
                    &target,
                    "Copy",
                    "c",
                    MOD_COMMAND,
                    DesktopAction::Copy,
                );
                add_action_item(
                    &edit_menu,
                    &target,
                    "Paste",
                    "v",
                    MOD_COMMAND,
                    DesktopAction::Paste,
                );
                add_action_item(
                    &edit_menu,
                    &target,
                    "Select All",
                    "a",
                    MOD_COMMAND,
                    DesktopAction::SelectAll,
                );
                attach_submenu(&main_menu, "Edit", &edit_menu);
            }

            if let Some(view_menu) = new_menu("View") {
                add_action_item(
                    &view_menu,
                    &target,
                    "Command Palette",
                    "k",
                    MOD_COMMAND,
                    DesktopAction::CommandPalette,
                );
                add_action_item(
                    &view_menu,
                    &target,
                    "Focus Composer",
                    "l",
                    MOD_COMMAND,
                    DesktopAction::FocusComposer,
                );
                add_separator(&view_menu);
                add_action_item(
                    &view_menu,
                    &target,
                    "Toggle Left Sidebar",
                    "b",
                    MOD_COMMAND,
                    DesktopAction::ToggleLeftSidebar,
                );
                add_action_item(
                    &view_menu,
                    &target,
                    "Toggle Right Sidebar",
                    "b",
                    MOD_COMMAND | MOD_OPTION,
                    DesktopAction::ToggleRightSidebar,
                );
                add_separator(&view_menu);
                add_action_item(
                    &view_menu,
                    &target,
                    "Zoom In",
                    "=",
                    MOD_COMMAND,
                    DesktopAction::ZoomIn,
                );
                add_action_item(
                    &view_menu,
                    &target,
                    "Zoom Out",
                    "-",
                    MOD_COMMAND,
                    DesktopAction::ZoomOut,
                );
                add_action_item(
                    &view_menu,
                    &target,
                    "Actual Size",
                    "0",
                    MOD_COMMAND,
                    DesktopAction::ZoomReset,
                );
                attach_submenu(&main_menu, "View", &view_menu);
            }

            let window_menu = new_menu("Window");
            if let Some(window_menu) = &window_menu {
                add_action_item(
                    window_menu,
                    &target,
                    "Show Main Window",
                    "",
                    0,
                    DesktopAction::ShowWindow,
                );
                add_separator(window_menu);
                add_responder_item(
                    window_menu,
                    "Minimize",
                    sel!(performMiniaturize:),
                    "m",
                    MOD_COMMAND,
                );
                add_responder_item(window_menu, "Zoom", sel!(performZoom:), "", 0);
                attach_submenu(&main_menu, "Window", window_menu);
            }

            unsafe {
                let ns_app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
                if !ns_app.is_null() {
                    let _: () = msg_send![ns_app, setMainMenu: &*main_menu];
                    if let Some(window_menu) = &window_menu {
                        let _: () = msg_send![ns_app, setWindowsMenu: &**window_menu];
                    }
                }
                let center: *mut AnyObject = msg_send![class!(NSNotificationCenter), defaultCenter];
                if !center.is_null() {
                    let active_name =
                        NSString::from_str("NSApplicationDidBecomeActiveNotification");
                    let nil_obj: *const AnyObject = std::ptr::null();
                    let _: () = msg_send![
                        center,
                        addObserver: &*target,
                        selector: sel!(handleAppDidBecomeActive:),
                        name: &*active_name,
                        object: nil_obj
                    ];
                }
                let ae_mgr: *mut AnyObject =
                    msg_send![class!(NSAppleEventManager), sharedAppleEventManager];
                if !ae_mgr.is_null() {
                    let _: () = msg_send![
                        ae_mgr,
                        setEventHandler: &*target,
                        andSelector: sel!(handleReopenAppleEvent:withReplyEvent:),
                        forEventClass: K_CORE_EVENT_CLASS,
                        andEventID: K_AE_REOPEN_APPLICATION
                    ];
                }
            }

            MenuHandle {
                target,
                _main_menu: Some(main_menu),
            }
        })
    }

    struct AppleUrlTargetIvars {
        on_url: Arc<dyn Fn(String) + Send + Sync>,
    }

    define_class!(
        #[unsafe(super(NSObject))]
        #[name = "VfAppleUrlTarget"]
        #[ivars = AppleUrlTargetIvars]
        struct VfAppleUrlTarget;

        unsafe impl NSObjectProtocol for VfAppleUrlTarget {}

        impl VfAppleUrlTarget {
            #[unsafe(method(handleGetUrlAppleEvent:withReplyEvent:))]
            fn handle_get_url_apple_event(&self, event: *mut AnyObject, _reply: *mut AnyObject) {
                if event.is_null() {
                    return;
                }
                autoreleasepool(|_| unsafe {
                    let desc: Option<Retained<AnyObject>> =
                        msg_send![event, paramDescriptorForKeyword: KEY_DIRECT_OBJECT];
                    let Some(desc) = desc else {
                        return;
                    };
                    let ns_str: Option<Retained<NSString>> = msg_send![&*desc, stringValue];
                    if let Some(ns_str) = ns_str {
                        let utf16_len: usize = msg_send![&*ns_str, length];
                        if utf16_len == 0 {
                            return;
                        }
                        if utf16_len > crate::deep_link::MAX_DEEP_LINK_LEN + 64 {
                            eprintln!(
                                "vf-desktop: ignored oversized AppleEvent URL ({utf16_len} UTF-16 units)"
                            );
                            return;
                        }
                        let url = ns_str.to_string();
                        if !url.is_empty() {
                            (self.ivars().on_url)(url);
                        }
                    }
                });
            }
        }
    );

    impl VfAppleUrlTarget {
        fn new(on_url: Arc<dyn Fn(String) + Send + Sync>) -> Retained<Self> {
            let this = Self::alloc().set_ivars(AppleUrlTargetIvars { on_url });
            unsafe { msg_send![super(this), init] }
        }
    }

    /// Retains the native Objective-C AppleEvent URL target for the lifetime of the desktop app.
    pub struct UrlEventHandle {
        _target: Retained<VfAppleUrlTarget>,
    }

    impl Drop for UrlEventHandle {
        fn drop(&mut self) {
            autoreleasepool(|_| unsafe {
                let ae_mgr: *mut AnyObject =
                    msg_send![class!(NSAppleEventManager), sharedAppleEventManager];
                if !ae_mgr.is_null() {
                    let _: () = msg_send![
                        ae_mgr,
                        removeEventHandlerForEventClass: K_INTERNET_EVENT_CLASS,
                        andEventID: K_AE_GET_URL
                    ];
                }
            });
        }
    }

    /// Registers the macOS `'GURL'` AppleEvent handler for `vesperforge://` deep links.
    pub fn install_apple_url_handler(on_url: Arc<dyn Fn(String) + Send + Sync>) -> UrlEventHandle {
        autoreleasepool(|_| {
            let target = VfAppleUrlTarget::new(on_url);
            unsafe {
                let ae_mgr: *mut AnyObject =
                    msg_send![class!(NSAppleEventManager), sharedAppleEventManager];
                if !ae_mgr.is_null() {
                    let _: () = msg_send![
                        ae_mgr,
                        setEventHandler: &*target,
                        andSelector: sel!(handleGetUrlAppleEvent:withReplyEvent:),
                        forEventClass: K_INTERNET_EVENT_CLASS,
                        andEventID: K_AE_GET_URL
                    ];
                }
            }
            UrlEventHandle { _target: target }
        })
    }

    /// Activates the desktop application in the foreground across other apps.
    pub fn activate_app_ignoring_other_apps() {
        autoreleasepool(|_| unsafe {
            let ns_app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
            if !ns_app.is_null() {
                let _: () = msg_send![ns_app, activateIgnoringOtherApps: true];
            }
        });
    }
}

#[cfg(target_os = "macos")]
pub use macos::{
    MenuHandle, UrlEventHandle, activate_app_ignoring_other_apps, install_apple_url_handler,
    install_main_menu,
};

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::time::{Duration, Instant};

    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::{CachedTextMeasurer, TextMeasurer};
    use vf_gpui::theme::{FONT_SCALE_RANGE, ThemeMode};
    use vf_web::app::{UiEvent, VfWebApp};
    use vf_web::inspector::RightStageMode;
    use vf_web::state::{ClientIntent, PluginTier, ToastMessage, ToastTone, TrustRequest};

    use crate::storage::{DesktopUiState, load_ui_state, save_ui_state};

    use super::{
        CloseLayerOutcome, DesktopAction, ShortcutDedup, close_top_layer_or_window,
        match_desktop_shortcut, route_desktop_action, step_font_scale,
    };

    #[test]
    fn shortcut_dedup_blocks_duplicate_within_25ms_and_allows_repeat_or_other_actions() {
        let mut dedup = ShortcutDedup::default();
        let t0 = Instant::now();
        assert!(!dedup.should_skip(DesktopAction::NewSession, t0, false));
        dedup.record(DesktopAction::NewSession, t0);

        // Same action within 25 ms is suppressed.
        assert!(dedup.should_skip(
            DesktopAction::NewSession,
            t0 + Duration::from_millis(10),
            false
        ));
        // Intentional key repeat is allowed even within 25 ms.
        assert!(!dedup.should_skip(
            DesktopAction::NewSession,
            t0 + Duration::from_millis(10),
            true
        ));
        // Different action within 25 ms is allowed.
        assert!(!dedup.should_skip(
            DesktopAction::CommandPalette,
            t0 + Duration::from_millis(10),
            false
        ));
        // Same action at or after 25 ms is allowed.
        assert!(!dedup.should_skip(
            DesktopAction::NewSession,
            t0 + Duration::from_millis(25),
            false
        ));
    }

    #[test]
    fn close_layer_unwinds_surfaces_ignores_toast_and_blocks_security_dialog() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);

        // A toast alone is not a dismissible overlay layer so Cmd+W closes the window cleanly.
        app.state.toast = Some(ToastMessage {
            text: "Copied".to_owned(),
            tone: ToastTone::Default,
        });
        let (clean_step, clean_out) = close_top_layer_or_window(&mut app);
        assert_eq!(clean_step, CloseLayerOutcome::CloseWindow);
        assert!(clean_out.close_window);

        // A mandatory security dialog consumes Cmd+W without dismissing itself or closing window.
        app.dialogs.enqueue_trust(
            TrustRequest {
                plugin_id: "demo-plugin".to_owned(),
                content_hash: "abc123".to_owned(),
                manifest_path: ".vf/plugins/demo-plugin/plugin.toml".to_owned(),
                tier: PluginTier::B,
                capabilities: Vec::new(),
                permissions: Vec::new(),
                sandbox_summary: "Runs in a JS worker.".to_owned(),
                previous_trust: None,
            },
            1000,
            None,
        );
        let (sec_step, sec_out) = close_top_layer_or_window(&mut app);
        assert_eq!(sec_step, CloseLayerOutcome::ClosedLayer);
        assert!(!sec_out.close_window);
        assert!(app.dialogs.is_open());
        app.dialogs.active = None;

        // Stack CommandPalette, Shortcuts, TurnDetail/RightStage, and Global Settings page.
        let _ = route_desktop_action(
            &mut app,
            DesktopAction::OpenSettings,
            false,
            1.0,
            "s1",
            "main",
        );
        app.right_stage = RightStageMode::PluginPanel {
            plugin_id: "p1".to_owned(),
            view_id: "v1".to_owned(),
            param: None,
        };
        app.shortcuts_open = true;
        app.command_palette_open = true;
        app.palette_query = "find".to_owned();

        let (step1, out1) = close_top_layer_or_window(&mut app);
        assert_eq!(step1, CloseLayerOutcome::ClosedLayer);
        assert!(!out1.close_window);
        assert!(!app.command_palette_open);
        assert!(app.palette_query.is_empty());

        let (step2, out2) = close_top_layer_or_window(&mut app);
        assert_eq!(step2, CloseLayerOutcome::ClosedLayer);
        assert!(!out2.close_window);
        assert!(!app.shortcuts_open);

        let (step3, out3) = close_top_layer_or_window(&mut app);
        assert_eq!(step3, CloseLayerOutcome::ClosedLayer);
        assert!(!out3.close_window);
        assert!(!app.right_stage.is_drawer());

        let (step4, out4) = close_top_layer_or_window(&mut app);
        assert_eq!(step4, CloseLayerOutcome::ClosedLayer);
        assert!(!out4.close_window);

        let (step5, out5) = close_top_layer_or_window(&mut app);
        assert_eq!(step5, CloseLayerOutcome::CloseWindow);
        assert!(out5.close_window);
        assert!(out5.intents.is_empty());
    }

    #[test]
    fn desktop_shortcuts_and_actions_cover_reclaimed_chords() {
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, "n", false),
            Some(DesktopAction::NewSession)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, true, "N", false),
            Some(DesktopAction::NewWorktreeSession)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, true, false, "n", false),
            Some(DesktopAction::NewTeam)
        );
        assert_eq!(
            match_desktop_shortcut(true, true, false, false, "n", false),
            Some(DesktopAction::NewWindow)
        );
        assert_eq!(
            match_desktop_shortcut(true, true, false, false, "N", false),
            Some(DesktopAction::NewWindow)
        );
        assert_eq!(
            match_desktop_shortcut(true, true, false, true, "n", false),
            None
        );
        assert_eq!(
            match_desktop_shortcut(true, true, true, false, "n", false),
            None
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, "w", false),
            Some(DesktopAction::CloseLayerOrWindow)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, "l", false),
            Some(DesktopAction::FocusComposer)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, "l", true),
            None
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, ",", false),
            Some(DesktopAction::OpenSettings)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, "+", false),
            Some(DesktopAction::ZoomIn)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, true, "=", false),
            Some(DesktopAction::ZoomIn)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, "-", false),
            Some(DesktopAction::ZoomOut)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, "0", false),
            Some(DesktopAction::ZoomReset)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, false, "c", false),
            Some(DesktopAction::Copy)
        );
        assert_eq!(
            match_desktop_shortcut(true, false, false, true, "Z", false),
            Some(DesktopAction::Redo)
        );

        let mut app = VfWebApp::new(ThemeMode::Light, false);

        let new_s =
            route_desktop_action(&mut app, DesktopAction::NewSession, false, 1.0, "", "main");
        assert!(matches!(
            new_s.intents.as_slice(),
            [ClientIntent::NewSession { .. }]
        ));

        let new_wt = route_desktop_action(
            &mut app,
            DesktopAction::NewWorktreeSession,
            false,
            1.0,
            "",
            "main",
        );
        assert!(matches!(
            new_wt.intents.as_slice(),
            [ClientIntent::NewWorktreeSession { .. }]
        ));

        let _new_team =
            route_desktop_action(&mut app, DesktopAction::NewTeam, false, 1.0, "", "main");

        let focus = route_desktop_action(
            &mut app,
            DesktopAction::FocusComposer,
            false,
            1.0,
            "",
            "main",
        );
        assert!(focus.focus_composer);

        let tree_focus = route_desktop_action(
            &mut app,
            DesktopAction::FocusComposer,
            true,
            1.0,
            "",
            "main",
        );
        assert!(!tree_focus.focus_composer);
        assert!(matches!(
            tree_focus.ui_events.as_slice(),
            [UiEvent::EphemeralKeyDown { id, purpose, key, shift: false, mod_primary: true }]
                if id == "vf-tree-search" && purpose == "tree-search" && key == "l"
        ));

        let settings = route_desktop_action(
            &mut app,
            DesktopAction::OpenSettings,
            false,
            1.0,
            "",
            "main",
        );
        assert!(
            settings
                .intents
                .iter()
                .any(|i| matches!(i, ClientIntent::SetGlobalRoute { route: Some(_) }))
        );

        let show =
            route_desktop_action(&mut app, DesktopAction::ShowWindow, false, 1.0, "", "main");
        assert!(show.show_window);
        assert!(!show.app_did_become_active);
        assert!(!show.quit_app);
        assert!(!show.close_window);

        let become_active = route_desktop_action(
            &mut app,
            DesktopAction::AppDidBecomeActive,
            false,
            1.0,
            "",
            "main",
        );
        assert!(become_active.app_did_become_active);
        assert!(!become_active.show_window);

        let new_window =
            route_desktop_action(&mut app, DesktopAction::NewWindow, false, 1.0, "", "main");
        assert!(new_window.new_window);
        assert!(!new_window.quit_app);
        assert!(!new_window.close_window);

        for tag in 1..=22 {
            assert!(DesktopAction::from_tag(tag).is_some());
        }
        assert!(DesktopAction::from_tag(0).is_none());
        assert!(DesktopAction::from_tag(23).is_none());
    }

    #[test]
    fn zoom_actions_clamp_font_scale_increment_revision_and_scale_rendered_text() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.dialogs.enqueue_trust(
            TrustRequest {
                plugin_id: "zoom-check".to_owned(),
                content_hash: "deadbeef".to_owned(),
                manifest_path: ".vf/plugins/zoom-check/plugin.toml".to_owned(),
                tier: PluginTier::B,
                capabilities: Vec::new(),
                permissions: Vec::new(),
                sandbox_summary: "Runs in a JS worker.".to_owned(),
                previous_trust: None,
            },
            1000,
            None,
        );
        let backend: Rc<dyn TextMeasurer> = Rc::new(CachedTextMeasurer::new());
        app.measurer.set_backend(Rc::clone(&backend));
        let rev0 = app.measurer.measurement_revision();
        let base0 = app.theme.geometry().text_base;

        let text_size_sum = |frame: &vf_web::app::RenderedAppFrame| -> f32 {
            frame
                .scene
                .commands
                .iter()
                .chain(frame.scene.overlay.iter())
                .filter_map(|cmd| match cmd {
                    DrawCommand::Text { size, .. } => Some(*size),
                    _ => None,
                })
                .sum()
        };

        let frame0 = app.render_frame(1280.0, 800.0, 2.0);
        let sum0 = text_size_sum(&frame0);
        assert!(sum0 > 0.0);

        let mut scale = 1.0f32;
        let out_up1 =
            route_desktop_action(&mut app, DesktopAction::ZoomIn, false, scale, "", "main");
        scale = out_up1.font_scale_changed.unwrap_or(scale);
        app.measurer.set_backend(Rc::clone(&backend));
        let rev1 = app.measurer.measurement_revision();
        assert!(rev1 > rev0);

        let out_up2 =
            route_desktop_action(&mut app, DesktopAction::ZoomIn, false, scale, "", "main");
        scale = out_up2.font_scale_changed.unwrap_or(scale);
        app.measurer.set_backend(Rc::clone(&backend));
        let rev2 = app.measurer.measurement_revision();
        assert!(rev2 > rev1);
        assert!(app.theme.geometry().text_base > base0);

        let frame1 = app.render_frame(1280.0, 800.0, 2.0);
        let sum1 = text_size_sum(&frame1);
        assert!(sum1 > sum0);

        for _ in 0..8 {
            let out =
                route_desktop_action(&mut app, DesktopAction::ZoomIn, false, scale, "", "main");
            scale = out.font_scale_changed.unwrap_or(scale);
        }
        assert_eq!(scale, *FONT_SCALE_RANGE.end());

        let out_down =
            route_desktop_action(&mut app, DesktopAction::ZoomOut, false, scale, "", "main");
        assert_eq!(out_down.font_scale_changed, Some(1.4));

        assert_eq!(step_font_scale(1.0, -1), *FONT_SCALE_RANGE.start());
        let out_reset =
            route_desktop_action(&mut app, DesktopAction::ZoomReset, false, 1.4, "", "main");
        assert_eq!(out_reset.font_scale_changed, Some(1.0));

        let path = std::env::temp_dir()
            .join(format!("vf-desktop-zoom-test-{}", std::process::id()))
            .join("ui-state.json");
        let state = DesktopUiState {
            font_scale: Some(1.3),
            ..DesktopUiState::default()
        };
        assert!(save_ui_state(&path, &state).is_ok());
        assert_eq!(load_ui_state(&path).font_scale, Some(1.3));
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }
}
