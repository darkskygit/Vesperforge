//! Default directory layout under `$VESPERFORGE_HOME` (or `~/.vesperforge`).

use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

/// Reads `$HOME` when set to an absolute path.
pub fn user_home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
}

/// Expands a leading `~` or `~/...` against `home`, which must be absolute.
pub fn expand_tilde_with_home(raw: &Path, home: Option<&Path>) -> Result<PathBuf, String> {
    let home = home.filter(|dir| dir.is_absolute());
    if raw == Path::new("~") {
        return home
            .map(Path::to_path_buf)
            .ok_or_else(|| "HOME is not set to an absolute path".to_owned());
    }
    if let Ok(rest) = raw.strip_prefix("~") {
        let home = home.ok_or_else(|| "HOME is not set to an absolute path".to_owned())?;
        return Ok(home.join(rest));
    }
    Ok(raw.to_path_buf())
}

/// Expands a leading `~` or `~/...` against the current `HOME` environment variable.
pub fn expand_tilde(raw: &Path) -> Result<PathBuf, String> {
    let home = user_home();
    expand_tilde_with_home(raw, home.as_deref())
}

/// Resolves `$VESPERFORGE_HOME` (expanding a leading `~`), falling back to `$HOME/.vesperforge`.
pub fn resolve_vesperforge_home() -> Option<PathBuf> {
    let vf_home = std::env::var_os("VESPERFORGE_HOME").filter(|value| !value.is_empty());
    let home = user_home();
    resolve_vesperforge_home_from(vf_home.as_deref().map(Path::new), home.as_deref())
}

pub fn resolve_vesperforge_home_from(
    vf_home: Option<&Path>,
    home: Option<&Path>,
) -> Option<PathBuf> {
    let home = home.filter(|dir| dir.is_absolute());
    if let Some(raw) = vf_home {
        return expand_tilde_with_home(raw, home).ok();
    }
    home.map(|dir| dir.join(".vesperforge"))
}

/// Default `--data-dir`: `<vesperforge_home>/state/harness`.
pub fn default_data_dir() -> Result<PathBuf, String> {
    resolve_vesperforge_home()
        .map(|home| home.join("state").join("harness"))
        .ok_or_else(|| "HOME is not set, pass --data-dir".to_owned())
}

/// Default `--default-workspace`: `<vesperforge_home>/workspace`.
pub fn default_workspace_dir() -> Result<PathBuf, String> {
    resolve_vesperforge_home()
        .map(|home| home.join("workspace"))
        .ok_or_else(|| "HOME is not set, pass --default-workspace".to_owned())
}

/// Default `--base-url` for a local `vesperforge-serve` daemon.
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8080/v1";

/// Legacy database path from earlier builds (`~/.vf/harness.sqlite`).
pub fn legacy_sqlite_path() -> Option<PathBuf> {
    user_home().map(|home| home.join(".vf").join("harness.sqlite"))
}

/// Creates `data_dir` private to the user (`0700` on Unix) and marks state directories to skip
/// Spotlight indexing. Time Machine still backs them up because session state and isolated
/// worktrees cannot be rebuilt.
pub fn prepare_state_dir(data_dir: &Path, vesperforge_home: Option<&Path>) -> io::Result<()> {
    fs::create_dir_all(data_dir)?;
    set_private_dir_mode(data_dir)?;
    write_never_index_marker(data_dir);

    if let Some(vf_home) = vesperforge_home {
        let state_dir = vf_home.join("state");
        if data_dir.starts_with(&state_dir) && state_dir.is_dir() {
            let _ = set_private_dir_mode(&state_dir);
            write_never_index_marker(&state_dir);
        }
    }
    Ok(())
}

#[cfg(unix)]
fn set_private_dir_mode(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

#[cfg(not(unix))]
fn set_private_dir_mode(_dir: &Path) -> io::Result<()> {
    Ok(())
}

fn write_never_index_marker(dir: &Path) {
    let marker = dir.join(".metadata_never_index");
    if !marker.exists() {
        let _ = OpenOptions::new().create(true).write(true).open(marker);
    }
}
