//! Native file drop path routing, open/save panels, and NSWorkspace target opening.

use std::path::{Component, Path, PathBuf};

/// Action resolved for one dropped filesystem path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DropAction {
    SetWorkspaceDir(String),
    InsertComposerText(String),
    UploadFiles(Vec<PathBuf>),
    Toast(String),
}

/// Validated target action for `ClientIntent::OpenTarget`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenAction {
    Url(String),
    RevealFile(PathBuf),
}

/// Lexically normalizes a path by resolving `.` and `..` without touching the filesystem.
pub fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    let mut has_root = false;
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => {
                out.push(comp.as_os_str());
                has_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = out
                    .components()
                    .next_back()
                    .is_some_and(|c| matches!(c, Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !has_root {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(part) => out.push(part),
        }
    }
    if out.as_os_str().is_empty() && has_root {
        out.push("/");
    }
    out
}

fn canonical_or_lexical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical(path))
}

fn path_to_slash_string(path: &Path) -> String {
    let raw = path.to_string_lossy();
    if cfg!(windows) {
        raw.replace('\\', "/")
    } else {
        raw.into_owned()
    }
}

fn format_token_with_prefix(prefix: &str, raw: &str) -> String {
    if raw.chars().any(char::is_whitespace) {
        format!("{prefix}\"{raw}\"")
    } else {
        format!("{prefix}{raw}")
    }
}

/// Formats an Option-dropped path as `@relative/path` when inside `session_cwd`, or as the real
/// absolute path otherwise.
pub fn format_option_drop_token(path: &Path, session_cwd: Option<&Path>) -> String {
    let norm_path = canonical_or_lexical(path);
    if let Some(cwd) = session_cwd
        && !cwd.as_os_str().is_empty()
    {
        let norm_cwd = canonical_or_lexical(cwd);
        if let Ok(rel) = norm_path.strip_prefix(&norm_cwd) {
            let rel_str = path_to_slash_string(rel);
            if !rel_str.is_empty() {
                return format_token_with_prefix("@", &rel_str);
            }
        }
    }
    let abs = path_to_slash_string(&norm_path);
    format_token_with_prefix("", &abs)
}

/// Normalizes a dropped directory path for the workspace selector.
pub fn normalize_workspace_dir(path: &Path) -> String {
    let norm = canonical_or_lexical(path);
    let raw = path_to_slash_string(&norm);
    if raw.len() > 1 {
        raw.trim_end_matches('/').to_owned()
    } else {
        raw
    }
}

/// Classifies a dropped filesystem path according to modifier keys and workspace drop readiness.
pub fn classify_drop(
    path: &Path,
    is_dir: bool,
    option_held: bool,
    workspace_drop_ready: bool,
    session_cwd: Option<&Path>,
) -> DropAction {
    if is_dir && workspace_drop_ready && !option_held {
        return DropAction::SetWorkspaceDir(normalize_workspace_dir(path));
    }
    if option_held {
        return DropAction::InsertComposerText(format_option_drop_token(path, session_cwd));
    }
    if is_dir {
        return DropAction::Toast(
            "Drop a folder on Launchpad to set workspace, or hold Option to insert its path"
                .to_owned(),
        );
    }
    DropAction::UploadFiles(vec![path.to_path_buf()])
}

/// Sanitizes a suggested filename for `NSSavePanel` by stripping separators and control bytes.
pub fn sanitize_save_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let leaf = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .trim_matches('.');
    let cleaned: String = leaf
        .chars()
        .filter(|c| !c.is_control() && !matches!(c, '/' | '\\' | ':'))
        .collect();
    if cleaned.is_empty() {
        "download".to_owned()
    } else {
        cleaned
    }
}

/// Validates an `OpenTarget` request before invoking `NSWorkspace`.
pub fn validate_open_target(target_kind: &str, target: &str) -> Result<OpenAction, String> {
    let trimmed = target.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return Err("empty or invalid open target".to_owned());
    }
    match target_kind {
        "url" => {
            if (trimmed.starts_with("https://") || trimmed.starts_with("http://"))
                && !trimmed.chars().any(char::is_whitespace)
            {
                Ok(OpenAction::Url(trimmed.to_owned()))
            } else {
                Err(format!("unsupported URL scheme: {trimmed}"))
            }
        }
        "file" | "path" | "reveal" => {
            let path = PathBuf::from(trimmed);
            if !path.is_absolute() {
                return Err(format!("refusing to open relative path: {trimmed}"));
            }
            let canonical = std::fs::canonicalize(&path)
                .map_err(|err| format!("path does not exist: {err}"))?;
            Ok(OpenAction::RevealFile(canonical))
        }
        other => Err(format!("unsupported target kind: {other}")),
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use objc2_foundation::{NSString, NSURL};

    use super::{OpenAction, sanitize_save_name, validate_open_target};

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}

    static PANEL_ACTIVE: AtomicBool = AtomicBool::new(false);

    struct PanelGuard;

    impl PanelGuard {
        fn try_acquire() -> Option<Self> {
            PANEL_ACTIVE
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .ok()
                .map(|_| Self)
        }
    }

    impl Drop for PanelGuard {
        fn drop(&mut self) {
            PANEL_ACTIVE.store(false, Ordering::Release);
        }
    }

    fn downloads_dir() -> Option<PathBuf> {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|h| h.join("Downloads"))
            .filter(|p| p.is_dir())
    }

    pub fn pick_attachments_panel() -> Vec<PathBuf> {
        autoreleasepool(|_| {
            let Some(_guard) = PanelGuard::try_acquire() else {
                return Vec::new();
            };
            let panel: *mut AnyObject = unsafe { msg_send![class!(NSOpenPanel), openPanel] };
            if panel.is_null() {
                return Vec::new();
            }
            unsafe {
                let _: () = msg_send![panel, setCanChooseFiles: true];
                let _: () = msg_send![panel, setCanChooseDirectories: false];
                let _: () = msg_send![panel, setAllowsMultipleSelection: true];
            }
            let response: isize = unsafe { msg_send![panel, runModal] };
            if response != 1 {
                return Vec::new();
            }
            let urls: *mut AnyObject = unsafe { msg_send![panel, URLs] };
            if urls.is_null() {
                return Vec::new();
            }
            let count: usize = unsafe { msg_send![urls, count] };
            let mut out = Vec::with_capacity(count);
            for idx in 0..count {
                let url: *mut AnyObject = unsafe { msg_send![urls, objectAtIndex: idx] };
                if url.is_null() {
                    continue;
                }
                let path: Option<Retained<NSString>> = unsafe { msg_send![url, path] };
                if let Some(p) = path {
                    let pb = PathBuf::from(p.to_string());
                    if pb.is_file() {
                        out.push(pb);
                    }
                }
            }
            out
        })
    }

    pub fn save_bytes_panel(default_name: &str, bytes: &[u8]) -> Result<Option<PathBuf>, String> {
        autoreleasepool(|_| {
            let Some(_guard) = PanelGuard::try_acquire() else {
                return Ok(None);
            };
            let panel: *mut AnyObject = unsafe { msg_send![class!(NSSavePanel), savePanel] };
            if panel.is_null() {
                return Err("NSSavePanel unavailable".to_owned());
            }
            let safe_name = sanitize_save_name(default_name);
            let ns_name = NSString::from_str(&safe_name);
            unsafe {
                let _: () = msg_send![panel, setNameFieldStringValue: &*ns_name];
                let _: () = msg_send![panel, setCanCreateDirectories: true];
            }
            if let Some(dir) = downloads_dir() {
                let ns_dir = NSString::from_str(&dir.to_string_lossy());
                let dir_url = NSURL::fileURLWithPath(&ns_dir);
                unsafe {
                    let _: () = msg_send![panel, setDirectoryURL: &*dir_url];
                }
            }
            let response: isize = unsafe { msg_send![panel, runModal] };
            if response != 1 {
                return Ok(None);
            }
            let url: *mut AnyObject = unsafe { msg_send![panel, URL] };
            if url.is_null() {
                return Ok(None);
            }
            let ns_path: Option<Retained<NSString>> = unsafe { msg_send![url, path] };
            let Some(ns_path) = ns_path else {
                return Ok(None);
            };
            let dest = PathBuf::from(ns_path.to_string());
            std::fs::write(&dest, bytes)
                .map_err(|err| format!("write {}: {err}", dest.display()))?;
            Ok(Some(dest))
        })
    }

    pub fn open_target_native(target_kind: &str, target: &str) -> Result<(), String> {
        autoreleasepool(|_| {
            let action = validate_open_target(target_kind, target)?;
            let ws: *mut AnyObject = unsafe { msg_send![class!(NSWorkspace), sharedWorkspace] };
            if ws.is_null() {
                return Err("NSWorkspace unavailable".to_owned());
            }
            match action {
                OpenAction::Url(url_str) => {
                    let ns_str = NSString::from_str(&url_str);
                    let url = NSURL::URLWithString(&ns_str)
                        .ok_or_else(|| format!("invalid URL: {url_str}"))?;
                    let ok: bool = unsafe { msg_send![ws, openURL: &*url] };
                    if ok {
                        Ok(())
                    } else {
                        Err(format!("failed to open URL: {url_str}"))
                    }
                }
                OpenAction::RevealFile(path) => {
                    let ns_path = NSString::from_str(&path.to_string_lossy());
                    let file_url = NSURL::fileURLWithPath(&ns_path);
                    let arr: *mut AnyObject =
                        unsafe { msg_send![class!(NSArray), arrayWithObject: &*file_url] };
                    if arr.is_null() {
                        return Err("failed to allocate NSArray for Finder reveal".to_owned());
                    }
                    unsafe {
                        let _: () = msg_send![ws, activateFileViewerSelectingURLs: arr];
                    }
                    Ok(())
                }
            }
        })
    }
}

/// Opens a native multi-file `NSOpenPanel` on macOS.
#[cfg(target_os = "macos")]
pub fn pick_attachments_panel() -> Vec<PathBuf> {
    macos::pick_attachments_panel()
}

/// Returns no files on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn pick_attachments_panel() -> Vec<PathBuf> {
    Vec::new()
}

/// Opens a native `NSSavePanel` defaulting to `~/Downloads` and writes `bytes` on macOS.
#[cfg(target_os = "macos")]
pub fn save_bytes_panel(default_name: &str, bytes: &[u8]) -> Result<Option<PathBuf>, String> {
    macos::save_bytes_panel(default_name, bytes)
}

/// Returns an unsupported error on non-macOS hosts.
#[cfg(not(target_os = "macos"))]
pub fn save_bytes_panel(_default_name: &str, _bytes: &[u8]) -> Result<Option<PathBuf>, String> {
    Err("NSSavePanel is only available on macOS".to_owned())
}

/// Opens a validated HTTP/HTTPS URL or reveals an existing local path in Finder via `NSWorkspace`.
#[cfg(target_os = "macos")]
pub fn open_target_native(target_kind: &str, target: &str) -> Result<(), String> {
    macos::open_target_native(target_kind, target)
}

/// Validates the target on non-macOS hosts without spawning a browser.
#[cfg(not(target_os = "macos"))]
pub fn open_target_native(target_kind: &str, target: &str) -> Result<(), String> {
    let _ = validate_open_target(target_kind, target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_drop_formats_relative_inside_cwd_and_absolute_outside() {
        let cwd = Path::new("/workspace/project");
        assert_eq!(
            format_option_drop_token(Path::new("/workspace/project/src/main.rs"), Some(cwd)),
            "@src/main.rs"
        );
        assert_eq!(
            format_option_drop_token(
                Path::new("/workspace/project/src/../docs/my guide.md"),
                Some(cwd)
            ),
            "@\"docs/my guide.md\""
        );
        assert_eq!(
            format_option_drop_token(Path::new("/outside/other/file.txt"), Some(cwd)),
            "/outside/other/file.txt"
        );
        assert_eq!(
            format_option_drop_token(Path::new("/outside/with space/a.txt"), Some(cwd)),
            "\"/outside/with space/a.txt\""
        );
        assert_eq!(
            format_option_drop_token(Path::new("/workspace/project"), Some(cwd)),
            "/workspace/project"
        );
        assert_eq!(
            format_option_drop_token(Path::new("/workspace/project/src/a.rs"), None),
            "/workspace/project/src/a.rs"
        );
    }

    #[test]
    fn option_drop_resolves_dotdot_escape_outside_workspace() {
        let cwd = Path::new("/workspace/project");
        assert_eq!(
            format_option_drop_token(Path::new("/workspace/project/../../etc/hosts"), Some(cwd)),
            "/etc/hosts"
        );
    }

    #[test]
    fn classify_drop_handles_workspace_option_and_upload_routes() {
        let cwd = Path::new("/workspace/project");
        assert_eq!(
            classify_drop(Path::new("/workspace/other/"), true, false, true, Some(cwd)),
            DropAction::SetWorkspaceDir("/workspace/other".to_owned())
        );
        assert_eq!(
            classify_drop(
                Path::new("/workspace/project/crates"),
                true,
                true,
                true,
                Some(cwd)
            ),
            DropAction::InsertComposerText("@crates".to_owned())
        );
        assert!(matches!(
            classify_drop(
                Path::new("/workspace/project/crates"),
                true,
                false,
                false,
                Some(cwd)
            ),
            DropAction::Toast(_)
        ));
        assert_eq!(
            classify_drop(
                Path::new("/workspace/project/shot.png"),
                false,
                false,
                true,
                Some(cwd)
            ),
            DropAction::UploadFiles(vec![PathBuf::from("/workspace/project/shot.png")])
        );
    }

    #[test]
    fn validate_open_target_rejects_unsafe_schemes_and_relative_paths() {
        assert_eq!(
            validate_open_target("url", "https://example.com/docs"),
            Ok(OpenAction::Url("https://example.com/docs".to_owned()))
        );
        assert!(validate_open_target("url", "javascript:alert(1)").is_err());
        assert!(validate_open_target("url", "file:///etc/passwd").is_err());
        assert!(validate_open_target("url", "https://example.com --flag").is_err());
        assert!(validate_open_target("file", "relative/path.rs").is_err());
        assert!(validate_open_target("unknown", "https://example.com").is_err());
        assert_eq!(sanitize_save_name("../../evil/shot.png"), "shot.png");
        assert_eq!(sanitize_save_name("..."), "download");
    }

    #[cfg(unix)]
    #[test]
    fn option_drop_normalizes_symlink_inside_temp_workspace() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "vf-drop-test-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let real_ws = root.join("real-ws");
        let link_ws = root.join("link-ws");
        let _ = std::fs::create_dir_all(real_ws.join("src"));
        let file = real_ws.join("src/lib.rs");
        let _ = std::fs::write(&file, b"pub fn x() {}");
        let _ = std::os::unix::fs::symlink(&real_ws, &link_ws);

        let token = format_option_drop_token(&file, Some(&link_ws));
        assert_eq!(token, "@src/lib.rs");

        let _ = std::fs::remove_dir_all(&root);
    }
}
