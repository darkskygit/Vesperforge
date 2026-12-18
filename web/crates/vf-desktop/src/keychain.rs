//! Native macOS Security.framework Keychain storage and secure token prompt.

pub const KEYCHAIN_SERVICE: &str = "dev.vesperforge.desktop";

/// Normalizes a harness base URL for use as a Keychain account identifier.
pub fn normalize_keychain_account(base_url: &str) -> String {
    let trimmed = base_url.trim();
    if trimmed.len() > 1 {
        trimmed.trim_end_matches('/').to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Resolves the active bearer token with explicit environment variables taking precedence over
/// Keychain storage.
pub fn resolve_bearer_token(
    env_token: Option<String>,
    keychain_lookup: impl FnOnce() -> Option<String>,
) -> Option<String> {
    if let Some(tok) = env_token.filter(|v| !v.is_empty()) {
        return Some(tok);
    }
    keychain_lookup().filter(|v| !v.is_empty())
}

const MOD_DEVICE_INDEPENDENT_MASK: usize = 0xFFFF_0000;
const MOD_SHIFT: usize = 1 << 17;
const MOD_CONTROL: usize = 1 << 18;
const MOD_OPTION: usize = 1 << 19;
const MOD_COMMAND: usize = 1 << 20;

/// Maps standard Command edit chords inside the modal secure token field to responder selectors.
pub fn map_secure_field_edit_shortcut(modifier_flags: usize, chars: &str) -> Option<&'static str> {
    let mods = modifier_flags & MOD_DEVICE_INDEPENDENT_MASK;
    if (mods & MOD_COMMAND) == 0 || (mods & (MOD_OPTION | MOD_CONTROL)) != 0 {
        return None;
    }
    let shift = (mods & MOD_SHIFT) != 0;
    match (shift, chars) {
        (false, "v" | "V") => Some("paste:"),
        (false, "a" | "A") => Some("selectAll:"),
        (false, "x" | "X") => Some("cut:"),
        (false, "c" | "C") => Some("copy:"),
        (false, "z") => Some("undo:"),
        (true, "z" | "Z") => Some("redo:"),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;
    use std::ptr;
    use std::slice;
    use std::sync::atomic::{AtomicBool, Ordering};

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyObject, Bool};
    use objc2::{AnyThread, class, define_class, extern_class, msg_send, sel};
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_foundation::{NSObject, NSObjectProtocol, NSString};

    use super::{KEYCHAIN_SERVICE, map_secure_field_edit_shortcut, normalize_keychain_account};

    type CFTypeRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFDataRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type CFIndex = isize;
    type OSStatus = i32;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const ERR_SEC_SUCCESS: OSStatus = 0;
    const ERR_SEC_DUPLICATE_ITEM: OSStatus = -25299;
    const ERR_SEC_ITEM_NOT_FOUND: OSStatus = -25300;
    const NS_ALERT_FIRST_BUTTON_RETURN: isize = 1000;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFBooleanTrue: CFTypeRef;
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;

        fn CFRelease(cf: CFTypeRef);
        fn CFStringCreateWithBytes(
            alloc: CFAllocatorRef,
            bytes: *const u8,
            num_bytes: CFIndex,
            encoding: u32,
            is_external_representation: u8,
        ) -> CFStringRef;
        fn CFDataCreate(alloc: CFAllocatorRef, bytes: *const u8, length: CFIndex) -> CFDataRef;
        fn CFDataGetLength(the_data: CFDataRef) -> CFIndex;
        fn CFDataGetBytePtr(the_data: CFDataRef) -> *const u8;
        fn CFDictionaryCreate(
            allocator: CFAllocatorRef,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            num_values: CFIndex,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFDictionaryRef;
    }

    #[link(name = "Security", kind = "framework")]
    unsafe extern "C" {
        static kSecClass: CFTypeRef;
        static kSecClassGenericPassword: CFTypeRef;
        static kSecAttrService: CFTypeRef;
        static kSecAttrAccount: CFTypeRef;
        static kSecValueData: CFTypeRef;
        static kSecReturnData: CFTypeRef;
        static kSecMatchLimit: CFTypeRef;
        static kSecMatchLimitOne: CFTypeRef;

        fn SecItemCopyMatching(query: CFDictionaryRef, result: *mut CFTypeRef) -> OSStatus;
        fn SecItemAdd(attributes: CFDictionaryRef, result: *mut CFTypeRef) -> OSStatus;
        fn SecItemUpdate(query: CFDictionaryRef, attributes_to_update: CFDictionaryRef)
        -> OSStatus;
        fn SecItemDelete(query: CFDictionaryRef) -> OSStatus;
    }

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}

    extern_class!(
        #[unsafe(super(NSObject))]
        #[name = "NSSecureTextField"]
        struct NSSecureTextField;
    );

    define_class!(
        #[unsafe(super(NSSecureTextField))]
        #[name = "VfSecureTokenField"]
        struct VfSecureTokenField;

        unsafe impl NSObjectProtocol for VfSecureTokenField {}

        impl VfSecureTokenField {
            #[unsafe(method(performKeyEquivalent:))]
            fn perform_key_equivalent(&self, event: *mut AnyObject) -> Bool {
                if !event.is_null() {
                    let flags: usize = unsafe { msg_send![event, modifierFlags] };
                    let chars: Option<Retained<NSString>> =
                        unsafe { msg_send![event, charactersIgnoringModifiers] };
                    if let Some(action_name) = chars
                        .as_deref()
                        .and_then(|s| map_secure_field_edit_shortcut(flags, &s.to_string()))
                    {
                        let action_sel = match action_name {
                            "paste:" => sel!(paste:),
                            "selectAll:" => sel!(selectAll:),
                            "cut:" => sel!(cut:),
                            "copy:" => sel!(copy:),
                            "undo:" => sel!(undo:),
                            "redo:" => sel!(redo:),
                            _ => return unsafe { msg_send![super(self), performKeyEquivalent: event] },
                        };
                        let ns_app: *mut AnyObject =
                            unsafe { msg_send![class!(NSApplication), sharedApplication] };
                        if !ns_app.is_null() {
                            let nil_target: *const AnyObject = ptr::null();
                            let sent: Bool = unsafe {
                                msg_send![ns_app, sendAction: action_sel, to: nil_target, from: self]
                            };
                            if sent.as_bool() {
                                return Bool::YES;
                            }
                        }
                    }
                }
                unsafe { msg_send![super(self), performKeyEquivalent: event] }
            }
        }
    );

    struct CfOwned(CFTypeRef);

    impl CfOwned {
        fn new(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() { None } else { Some(Self(ptr)) }
        }

        fn as_ptr(&self) -> CFTypeRef {
            self.0
        }
    }

    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CFRelease(self.0);
                }
            }
        }
    }

    fn cf_string(text: &str) -> Option<CfOwned> {
        let bytes = text.as_bytes();
        let raw = unsafe {
            CFStringCreateWithBytes(
                ptr::null(),
                bytes.as_ptr(),
                bytes.len() as CFIndex,
                K_CF_STRING_ENCODING_UTF8,
                0,
            )
        };
        CfOwned::new(raw)
    }

    fn cf_data(bytes: &[u8]) -> Option<CfOwned> {
        let raw = unsafe { CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as CFIndex) };
        CfOwned::new(raw)
    }

    fn cf_dict(keys: &[CFTypeRef], values: &[CFTypeRef]) -> Option<CfOwned> {
        if keys.len() != values.len() {
            return None;
        }
        let raw = unsafe {
            CFDictionaryCreate(
                ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                keys.len() as CFIndex,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            )
        };
        CfOwned::new(raw)
    }

    pub fn load_bearer_token(base_url: &str) -> Option<String> {
        let account_str = normalize_keychain_account(base_url);
        if account_str.is_empty() {
            return None;
        }
        let service = cf_string(KEYCHAIN_SERVICE)?;
        let account = cf_string(&account_str)?;
        let query = unsafe {
            cf_dict(
                &[
                    kSecClass,
                    kSecAttrService,
                    kSecAttrAccount,
                    kSecReturnData,
                    kSecMatchLimit,
                ],
                &[
                    kSecClassGenericPassword,
                    service.as_ptr(),
                    account.as_ptr(),
                    kCFBooleanTrue,
                    kSecMatchLimitOne,
                ],
            )
        }?;
        let mut result: CFTypeRef = ptr::null();
        let status = unsafe { SecItemCopyMatching(query.as_ptr(), &mut result) };
        if status != ERR_SEC_SUCCESS || result.is_null() {
            return None;
        }
        let owned = CfOwned::new(result)?;
        let len = unsafe { CFDataGetLength(owned.as_ptr()) };
        if len <= 0 {
            return None;
        }
        let ptr = unsafe { CFDataGetBytePtr(owned.as_ptr()) };
        if ptr.is_null() {
            return None;
        }
        let bytes = unsafe { slice::from_raw_parts(ptr, len as usize) };
        std::str::from_utf8(bytes)
            .ok()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    }

    pub fn save_bearer_token(base_url: &str, token: &str) -> Result<(), String> {
        let account_str = normalize_keychain_account(base_url);
        let trimmed = token.trim();
        if account_str.is_empty() || trimmed.is_empty() {
            return Err("Keychain account and bearer token must be non-empty".to_owned());
        }
        let service = cf_string(KEYCHAIN_SERVICE)
            .ok_or_else(|| "failed to allocate Keychain service string".to_owned())?;
        let account = cf_string(&account_str)
            .ok_or_else(|| "failed to allocate Keychain account string".to_owned())?;
        let data = cf_data(trimmed.as_bytes())
            .ok_or_else(|| "failed to allocate Keychain value data".to_owned())?;

        let query = unsafe {
            cf_dict(
                &[kSecClass, kSecAttrService, kSecAttrAccount],
                &[kSecClassGenericPassword, service.as_ptr(), account.as_ptr()],
            )
        }
        .ok_or_else(|| "failed to build Keychain query".to_owned())?;
        let update = unsafe { cf_dict(&[kSecValueData], &[data.as_ptr()]) }
            .ok_or_else(|| "failed to build Keychain update dictionary".to_owned())?;

        let status = unsafe { SecItemUpdate(query.as_ptr(), update.as_ptr()) };
        if status == ERR_SEC_SUCCESS {
            return Ok(());
        }
        if status != ERR_SEC_ITEM_NOT_FOUND {
            return Err(format!("Keychain update failed with OSStatus {status}"));
        }

        let attrs = unsafe {
            cf_dict(
                &[kSecClass, kSecAttrService, kSecAttrAccount, kSecValueData],
                &[
                    kSecClassGenericPassword,
                    service.as_ptr(),
                    account.as_ptr(),
                    data.as_ptr(),
                ],
            )
        }
        .ok_or_else(|| "failed to build Keychain attributes".to_owned())?;
        let add_status = unsafe { SecItemAdd(attrs.as_ptr(), ptr::null_mut()) };
        if add_status == ERR_SEC_SUCCESS {
            return Ok(());
        }
        if add_status == ERR_SEC_DUPLICATE_ITEM {
            let retry = unsafe { SecItemUpdate(query.as_ptr(), update.as_ptr()) };
            if retry == ERR_SEC_SUCCESS {
                return Ok(());
            }
            return Err(format!(
                "Keychain update retry failed with OSStatus {retry}"
            ));
        }
        Err(format!("Keychain save failed with OSStatus {add_status}"))
    }

    pub fn delete_bearer_token(base_url: &str) {
        let account_str = normalize_keychain_account(base_url);
        if account_str.is_empty() {
            return;
        }
        let Some(service) = cf_string(KEYCHAIN_SERVICE) else {
            return;
        };
        let Some(account) = cf_string(&account_str) else {
            return;
        };
        let Some(query) = (unsafe {
            cf_dict(
                &[kSecClass, kSecAttrService, kSecAttrAccount],
                &[kSecClassGenericPassword, service.as_ptr(), account.as_ptr()],
            )
        }) else {
            return;
        };
        let _ = unsafe { SecItemDelete(query.as_ptr()) };
    }

    static PROMPT_ACTIVE: AtomicBool = AtomicBool::new(false);

    struct PromptGuard;

    impl PromptGuard {
        fn try_acquire() -> Option<Self> {
            PROMPT_ACTIVE
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .ok()
                .map(|_| Self)
        }
    }

    impl Drop for PromptGuard {
        fn drop(&mut self) {
            PROMPT_ACTIVE.store(false, Ordering::Release);
        }
    }

    pub fn prompt_bearer_token(base_url: &str) -> Option<String> {
        autoreleasepool(|_| {
            let Some(_guard) = PromptGuard::try_acquire() else {
                return None;
            };
            unsafe {
                let alert_alloc: *mut AnyObject = msg_send![class!(NSAlert), alloc];
                let alert_raw: *mut AnyObject = msg_send![alert_alloc, init];
                let alert = Retained::from_raw(alert_raw)?;

                let title = NSString::from_str("Sign in to Vesperforge");
                let info = NSString::from_str(&format!(
                    "Enter the bearer token for {}. It will be stored in your macOS Keychain.",
                    normalize_keychain_account(base_url)
                ));
                let sign_in = NSString::from_str("Sign In");
                let cancel = NSString::from_str("Cancel");
                let _: () = msg_send![&*alert, setMessageText: &*title];
                let _: () = msg_send![&*alert, setInformativeText: &*info];
                let _: *mut AnyObject = msg_send![&*alert, addButtonWithTitle: &*sign_in];
                let _: *mut AnyObject = msg_send![&*alert, addButtonWithTitle: &*cancel];

                let frame = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(320.0, 24.0));
                let field_alloc = VfSecureTokenField::alloc().set_ivars(());
                let field: Retained<VfSecureTokenField> =
                    msg_send![super(field_alloc), initWithFrame: frame];
                let placeholder = NSString::from_str("Bearer token");
                let _: () = msg_send![&*field, setPlaceholderString: &*placeholder];
                let _: () = msg_send![&*alert, setAccessoryView: &*field];
                let _: () = msg_send![&*alert, layout];

                let alert_window: *mut AnyObject = msg_send![&*alert, window];
                if !alert_window.is_null() {
                    let _: () = msg_send![alert_window, setInitialFirstResponder: &*field];
                    let _: Bool = msg_send![alert_window, makeFirstResponder: &*field];
                }

                let response: isize = msg_send![&*alert, runModal];
                if response != NS_ALERT_FIRST_BUTTON_RETURN {
                    return None;
                }
                let value: Option<Retained<NSString>> = msg_send![&*field, stringValue];
                value
                    .map(|s| s.to_string())
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            }
        })
    }
}

/// Loads a stored bearer token for `base_url` from the macOS Keychain.
#[cfg(target_os = "macos")]
pub fn load_bearer_token(base_url: &str) -> Option<String> {
    macos::load_bearer_token(base_url)
}

/// Returns `None` on non-macOS hosts where Keychain storage is unavailable.
#[cfg(not(target_os = "macos"))]
pub fn load_bearer_token(_base_url: &str) -> Option<String> {
    None
}

/// Saves or updates a bearer token for `base_url` in the macOS Keychain.
#[cfg(target_os = "macos")]
pub fn save_bearer_token(base_url: &str, token: &str) -> Result<(), String> {
    macos::save_bearer_token(base_url, token)
}

/// Returns an unsupported error on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn save_bearer_token(_base_url: &str, _token: &str) -> Result<(), String> {
    Err("Keychain storage is only available on macOS".to_owned())
}

/// Removes any stored bearer token for `base_url` from the macOS Keychain.
#[cfg(target_os = "macos")]
pub fn delete_bearer_token(base_url: &str) {
    macos::delete_bearer_token(base_url);
}

/// No-op on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn delete_bearer_token(_base_url: &str) {}

/// Prompts for a bearer token using a native macOS `NSAlert` with `NSSecureTextField`.
#[cfg(target_os = "macos")]
pub fn prompt_bearer_token(base_url: &str) -> Option<String> {
    macos::prompt_bearer_token(base_url)
}

/// Returns `None` on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn prompt_bearer_token(_base_url: &str) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::{
        MOD_COMMAND, MOD_CONTROL, MOD_OPTION, MOD_SHIFT, map_secure_field_edit_shortcut,
        normalize_keychain_account, resolve_bearer_token, save_bearer_token,
    };

    #[test]
    fn secure_field_edit_shortcuts_map_command_chords_and_ignore_others() {
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND, "v"),
            Some("paste:")
        );
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND, "V"),
            Some("paste:")
        );
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND, "a"),
            Some("selectAll:")
        );
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND, "x"),
            Some("cut:")
        );
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND, "c"),
            Some("copy:")
        );
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND, "z"),
            Some("undo:")
        );
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND | MOD_SHIFT, "z"),
            Some("redo:")
        );
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND | MOD_SHIFT, "Z"),
            Some("redo:")
        );
        assert_eq!(map_secure_field_edit_shortcut(0, "v"), None);
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND | MOD_OPTION, "v"),
            None
        );
        assert_eq!(
            map_secure_field_edit_shortcut(MOD_COMMAND | MOD_CONTROL, "a"),
            None
        );
        assert_eq!(map_secure_field_edit_shortcut(MOD_COMMAND, "q"), None);
    }

    #[test]
    fn normalize_keychain_account_trims_whitespace_and_trailing_slashes() {
        assert_eq!(
            normalize_keychain_account(" http://127.0.0.1:7878/// "),
            "http://127.0.0.1:7878"
        );
        assert_eq!(
            normalize_keychain_account("https://harness.example.com"),
            "https://harness.example.com"
        );
        assert_eq!(normalize_keychain_account("   "), "");
    }

    #[test]
    fn resolve_bearer_token_prefers_env_over_keychain_and_ignores_empty_values() {
        let mut looked_up = false;
        let from_env = resolve_bearer_token(Some("env-secret".to_owned()), || {
            looked_up = true;
            Some("kc-secret".to_owned())
        });
        assert_eq!(from_env.as_deref(), Some("env-secret"));
        assert!(!looked_up);

        let from_kc = resolve_bearer_token(Some(String::new()), || Some("kc-secret".to_owned()));
        assert_eq!(from_kc.as_deref(), Some("kc-secret"));

        let missing = resolve_bearer_token(None, || Some(String::new()));
        assert_eq!(missing, None);
    }

    #[test]
    fn save_bearer_token_rejects_empty_inputs() {
        assert!(save_bearer_token("", "secret").is_err());
        assert!(save_bearer_token("http://127.0.0.1:7878", "   ").is_err());
    }
}
