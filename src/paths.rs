//! Default locations under one home directory.
//!
//! `VESPERFORGE_HOME` selects the home (a leading `~` expands to `$HOME`). Without it the
//! home is `$HOME/.vesperforge`, laid out as:
//!
//! ```text
//! vesperforge.toml   server configuration
//! models/            default checkpoints, not backed up
//! workspace/         harness working directory
//! cache/             weight digests and other rebuildable data, not backed up
//! state/             daemon database, private to the user and backed up
//! ```

use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};

pub const CONFIG_FILE: &str = "vesperforge.toml";

/// The home directory from `VESPERFORGE_HOME`, or `$HOME/.vesperforge`.
pub fn vesperforge_home() -> io::Result<PathBuf> {
    home_from(std::env::var_os("VESPERFORGE_HOME"), std::env::var_os("HOME"))
}

/// Resolves the home directory from the values of `VESPERFORGE_HOME` and `HOME`.
pub fn home_from(override_dir: Option<OsString>, user_home: Option<OsString>) -> io::Result<PathBuf> {
    let user_home = user_home.map(PathBuf::from).filter(|home| home.is_absolute());
    if let Some(dir) = override_dir.filter(|dir| !dir.is_empty()).map(PathBuf::from) {
        return expand_tilde_with(&dir, user_home.as_deref());
    }
    user_home
        .map(|home| home.join(".vesperforge"))
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "Set VESPERFORGE_HOME or HOME"))
}

/// Replaces a leading `~` component of `path` with `$HOME`. Reads `HOME` only for such a path.
pub fn expand_tilde(path: &Path) -> io::Result<PathBuf> {
    if !path.starts_with("~") {
        return Ok(path.to_path_buf());
    }
    let user_home = std::env::var_os("HOME").map(PathBuf::from).filter(|home| home.is_absolute());
    expand_tilde_with(path, user_home.as_deref())
}

/// Replaces a leading `~` component of `path` with `user_home`, which must be absolute.
/// `~name` stays as it is.
pub fn expand_tilde_with(path: &Path, user_home: Option<&Path>) -> io::Result<PathBuf> {
    let Ok(rest) = path.strip_prefix("~") else { return Ok(path.to_path_buf()) };
    user_home
        .filter(|home| home.is_absolute())
        .map(|home| home.join(rest))
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Set HOME to an absolute path to expand {}", path.display()))
        })
}

pub fn default_config_path() -> io::Result<PathBuf> {
    Ok(vesperforge_home()?.join(CONFIG_FILE))
}

pub fn default_models_dir() -> io::Result<PathBuf> {
    Ok(vesperforge_home()?.join("models"))
}

pub fn default_cache_dir() -> io::Result<PathBuf> {
    Ok(vesperforge_home()?.join("cache"))
}

/// `VESPERFORGE_STATE_DIR` when set, otherwise `<home>/state`.
pub fn default_state_dir() -> io::Result<PathBuf> {
    match std::env::var_os("VESPERFORGE_STATE_DIR").filter(|dir| !dir.is_empty()) {
        Some(dir) => expand_tilde(Path::new(&dir)),
        None => Ok(vesperforge_home()?.join("state")),
    }
}

/// Creates every layout directory under `home`.
pub fn prepare_home(home: &Path) -> io::Result<()> {
    create_dir(&home.join("workspace"))?;
    prepare_cache_dir(&home.join("models"))?;
    prepare_cache_dir(&home.join("cache"))?;
    prepare_state_dir(&home.join("state"))
}

/// Creates `dir` for large data that can be downloaded or rebuilt, and keeps it out of
/// Spotlight and Time Machine, which is best effort.
pub fn prepare_cache_dir(dir: &Path) -> io::Result<()> {
    create_dir(dir)?;
    mark_never_index(dir);
    exclude_from_backup(dir);
    Ok(())
}

/// Creates `dir` private to the user (mode `0700`) and keeps it out of Spotlight. Time
/// Machine still backs it up because it holds data that cannot be rebuilt.
pub fn prepare_state_dir(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    create_dir(dir)?;
    mark_never_index(dir);
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
        .map_err(|err| io::Error::new(err.kind(), format!("Cannot restrict {}: {err}", dir.display())))
}

fn mark_never_index(dir: &Path) {
    let marker = dir.join(".metadata_never_index");
    if !marker.exists() {
        let _ = std::fs::write(marker, b"");
    }
}

fn create_dir(dir: &Path) -> io::Result<()> {
    std::fs::create_dir_all(dir)
        .map_err(|err| io::Error::new(err.kind(), format!("Cannot create {}: {err}", dir.display())))
}

#[cfg(target_os = "macos")]
fn exclude_from_backup(dir: &Path) {
    use std::os::unix::ffi::OsStrExt;
    // A binary property list holding the string `com.apple.backupd`, the value `tmutil addexclusion` writes.
    const VALUE: &[u8] = b"bplist00\x5f\x10\x11com.apple.backupd\x08\
        \x00\x00\x00\x00\x00\x00\x01\x01\
        \x00\x00\x00\x00\x00\x00\x00\x01\
        \x00\x00\x00\x00\x00\x00\x00\x00\
        \x00\x00\x00\x00\x00\x00\x00\x1c";
    let Ok(path) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else { return };
    let name = c"com.apple.metadata:com_apple_backup_excludeItem";
    // SAFETY: both strings are NUL terminated and VALUE outlives the call.
    unsafe {
        libc::setxattr(path.as_ptr(), name.as_ptr(), VALUE.as_ptr().cast(), VALUE.len(), 0, 0);
    }
}

#[cfg(not(target_os = "macos"))]
fn exclude_from_backup(_dir: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_resolves_from_override_then_user_home() {
        let some = |value: &str| Some(OsString::from(value));
        for (override_dir, user_home, expected) in [
            (None, some("/Users/lin"), Some("/Users/lin/.vesperforge")),
            (some(""), some("/Users/lin"), Some("/Users/lin/.vesperforge")),
            (some("/srv/vf"), some("/Users/lin"), Some("/srv/vf")),
            (some("/srv/vf"), None, Some("/srv/vf")),
            (some("~"), some("/Users/lin"), Some("/Users/lin")),
            (some("~/vf-home"), some("/Users/lin"), Some("/Users/lin/vf-home")),
            (some("~/vf-home"), None, None),
            (some("~/vf-home"), some("relative"), None),
            (some("~other/vf"), some("/Users/lin"), Some("~other/vf")),
            (None, some("relative"), None),
            (None, None, None),
        ] {
            let resolved = home_from(override_dir.clone(), user_home.clone()).ok();
            assert_eq!(resolved.as_deref(), expected.map(Path::new), "{override_dir:?} {user_home:?}");
        }
    }

    #[test]
    fn prepare_home_creates_private_state_and_unindexed_caches() {
        use std::os::unix::fs::PermissionsExt;
        let home = std::env::temp_dir().join(format!("vf-paths-home-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        for _ in 0..2 {
            prepare_home(&home).unwrap();
        }
        for name in ["models", "workspace", "cache", "state"] {
            assert!(home.join(name).is_dir(), "{name}");
            let marked = home.join(name).join(".metadata_never_index").is_file();
            assert_eq!(marked, name != "workspace", "{name}");
            #[cfg(target_os = "macos")]
            assert_eq!(backup_excluded(&home.join(name)), matches!(name, "models" | "cache"), "{name}");
        }
        let mode = std::fs::metadata(home.join("state")).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[cfg(target_os = "macos")]
    fn backup_excluded(dir: &Path) -> bool {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        let name = c"com.apple.metadata:com_apple_backup_excludeItem";
        // SAFETY: both strings are NUL terminated and a null buffer only asks for the size.
        unsafe { libc::getxattr(path.as_ptr(), name.as_ptr(), std::ptr::null_mut(), 0, 0, 0) > 0 }
    }
}
