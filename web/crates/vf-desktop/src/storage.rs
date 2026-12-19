//! Atomic local persistence for desktop drafts and UI preferences.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use vf_web::draft_store::{Stored, Writes};

use crate::endpoint::resolve_vesperforge_home;

static WRITE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DesktopUiState {
    #[serde(default)]
    pub drafts: BTreeMap<String, Stored>,
    #[serde(default)]
    pub collapsed_groups: Vec<String>,
    #[serde(default)]
    pub tree_summary: bool,
    #[serde(default)]
    pub notify_when_away: bool,
    #[serde(default)]
    pub theme_preference: Option<String>,
    #[serde(default)]
    pub team_activity_open: BTreeMap<String, bool>,
    #[serde(default)]
    pub window_size: Option<(u32, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_scale: Option<f32>,
}

impl DesktopUiState {
    pub fn draft_entries(&self) -> Vec<(String, String)> {
        self.drafts
            .iter()
            .filter_map(|(key, value)| {
                serde_json::to_string(value)
                    .ok()
                    .map(|raw| (key.clone(), raw))
            })
            .collect()
    }

    pub fn apply_draft_writes(&mut self, writes: &Writes) -> bool {
        if writes.is_empty() {
            return false;
        }
        let mut changed = false;
        if writes.clear && !self.drafts.is_empty() {
            self.drafts.clear();
            changed = true;
        }
        for key in &writes.remove {
            if self.drafts.remove(key).is_some() {
                changed = true;
            }
        }
        for (key, value) in &writes.set {
            if self.drafts.get(key) != Some(value) {
                self.drafts.insert(key.clone(), value.clone());
                changed = true;
            }
        }
        changed
    }
}

#[derive(Debug)]
struct UiStateInner {
    path: Option<PathBuf>,
    state: DesktopUiState,
}

/// Process-shared desktop UI state guarded by a mutex so multiple windows merge drafts and
/// preferences without overwriting each other's writes to `ui-state.json`.
#[derive(Clone, Debug)]
pub struct SharedUiState(Arc<Mutex<UiStateInner>>);

impl SharedUiState {
    pub fn from_path(path: Option<PathBuf>) -> Self {
        let state = path.as_deref().map(load_ui_state).unwrap_or_default();
        Self(Arc::new(Mutex::new(UiStateInner { path, state })))
    }

    pub fn snapshot(&self) -> DesktopUiState {
        self.0
            .lock()
            .map(|guard| guard.state.clone())
            .unwrap_or_default()
    }

    pub fn mutate_and_save(&self, f: impl FnOnce(&mut DesktopUiState) -> bool) {
        if let Ok(mut guard) = self.0.lock()
            && f(&mut guard.state)
            && let Some(path) = guard.path.clone()
        {
            let _ = save_ui_state(&path, &guard.state);
        }
    }

    pub fn mutate_in_memory(&self, f: impl FnOnce(&mut DesktopUiState)) {
        if let Ok(mut guard) = self.0.lock() {
            f(&mut guard.state);
        }
    }
}

pub fn default_ui_state_path() -> Option<PathBuf> {
    resolve_vesperforge_home().map(|home| home.join("state").join("desktop").join("ui-state.json"))
}

pub fn ui_state_path_for_data_dir(data_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = data_dir
        && let Some(parent) = dir.parent()
    {
        return Some(parent.join("desktop").join("ui-state.json"));
    }
    default_ui_state_path()
}

pub fn load_ui_state(path: &Path) -> DesktopUiState {
    let Ok(raw) = fs::read_to_string(path) else {
        return DesktopUiState::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn save_ui_state(path: &Path, state: &DesktopUiState) -> io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "ui state path has no parent")
    })?;
    create_private_dir(parent)?;
    let payload = serde_json::to_string(state)
        .map(String::into_bytes)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    let seq = WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp = parent.join(format!(".ui-state-{}-{seq}.json", std::process::id()));
    let mut file = open_private_new(&temp)?;
    let result = (|| {
        set_private_file_mode(&file)?;
        file.write_all(&payload)?;
        file.sync_all()?;
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(unix)]
fn create_private_dir(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
}

#[cfg(not(unix))]
fn create_private_dir(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)
}

#[cfg(unix)]
fn open_private_new(path: &Path) -> io::Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

#[cfg(not(unix))]
fn open_private_new(path: &Path) -> io::Result<fs::File> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

#[cfg(unix)]
fn set_private_file_mode(file: &fs::File) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(fs::Permissions::from_mode(0o600))
}

#[cfg(not(unix))]
fn set_private_file_mode(_file: &fs::File) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use vf_web::draft_store::{Stored, Writes};

    use super::{DesktopUiState, load_ui_state, save_ui_state};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_state_path() -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir()
            .join(format!("vf-desktop-storage-{}-{seq}", std::process::id()))
            .join("ui-state.json")
    }

    #[test]
    fn ui_state_round_trips_atomically_with_private_mode() {
        let path = temp_state_path();
        let mut state = DesktopUiState {
            collapsed_groups: vec!["/repo/a".to_owned()],
            tree_summary: true,
            notify_when_away: true,
            theme_preference: Some("dark".to_owned()),
            window_size: Some((1440, 900)),
            font_scale: Some(1.2),
            ..DesktopUiState::default()
        };
        let writes = Writes {
            clear: false,
            remove: Vec::new(),
            set: vec![(
                "vf.draft:s1:main".to_owned(),
                Stored {
                    t: "hello draft".to_owned(),
                    at: 1234,
                },
            )],
        };
        assert!(state.apply_draft_writes(&writes));
        assert!(save_ui_state(&path, &state).is_ok());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let Ok(meta) = fs::metadata(&path) else {
                panic!("missing saved state file");
            };
            assert_eq!(meta.mode() & 0o777, 0o600);
        }
        let loaded = load_ui_state(&path);
        assert_eq!(loaded, state);
        if let Some(parent) = path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }
}
