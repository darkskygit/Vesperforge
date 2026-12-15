//! The work directory of one quantize run: an exclusive lock and a journal that makes a
//! rerun of the same command continue where the last one stopped.
//!
//! `<target>.vf-quantize.work/` sits beside the target on the same volume. It holds
//! `journal.json`, the staged output in `out/` and fetched shards in `.src/`. The journal is
//! replaced atomically after every committed step, so a crash at any point leaves either
//! the previous or the next state on disk.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use super::writer;

pub(crate) const JOURNAL: &str = "journal.json";
pub(crate) const LOCK: &str = "lock";
pub(crate) const INCOMPLETE: &str = ".vf-quantize-incomplete";

/// `<target>.vf-quantize.work`, the work directory of `target`.
pub(crate) fn work_dir(target: &Path) -> PathBuf {
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(".vf-quantize.work");
    target.with_file_name(name)
}

/// An exclusive `flock` on the work directory, held until dropped.
pub(crate) struct WorkLock(#[allow(dead_code)] File);

impl WorkLock {
    pub(crate) fn acquire(work: &Path) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        fs::create_dir_all(work).map_err(|err| format!("{}: {err}", work.display()))?;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(work.join(LOCK))
            .map_err(|err| err.to_string())?;
        // SAFETY: `flock` takes an open descriptor and a flag set.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == -1 {
            return Err(format!("another quantize run holds {}", work.display()));
        }
        Ok(Self(file))
    }
}

/// One committed output file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct OutputFile {
    /// Path relative to the output root.
    pub path: String,
    pub size: u64,
    pub sha256: String,
    /// Start of the SafeTensors payload and its SHA-256, when the run computed them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<(u64, String)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TargetMode {
    Out,
    InPlace,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Phase {
    #[default]
    Running,
    /// The output passed its checks and replaces the target.
    Swapping,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct JournalState {
    pub version: u32,
    /// `hf:<repo>@<commit>` or `dir:<canonical path>`.
    pub source: String,
    /// Whether the run writes to a new directory (`out`) or replaces `--model` (`in_place`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_mode: Option<TargetMode>,
    /// Canonical target path recorded when the run started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_path: Option<String>,
    /// SHA-256 of the source `config.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_sha256: Option<String>,
    /// SHA-256 of the plan: tool version, options, source identity and shard identities.
    pub plan: String,
    /// The identity of each source shard: its LFS SHA-256, or its size and header digest.
    pub source_shards: BTreeMap<String, String>,
    /// Committed steps by output path.
    pub done: BTreeMap<String, OutputFile>,
    /// Source shards that no later step reads and that the run deleted or let go.
    pub released: BTreeSet<String>,
    /// Committed step outputs that a calibrated recipe replaced and deleted.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub replaced: BTreeSet<String>,
    pub phase: Phase,
}

impl JournalState {
    /// Whether the recorded run targets `target` in place. Legacy journals without
    /// `target_mode` fall back to comparing `source` against `dir:<target>`.
    pub(crate) fn is_in_place(&self, target: &Path) -> bool {
        match self.target_mode {
            Some(TargetMode::InPlace) => true,
            Some(TargetMode::Out) => false,
            None => self.source == format!("dir:{}", target.display()),
        }
    }

    /// Whether the recorded run already deleted or moved in-place source files.
    pub(crate) fn has_irreversible_in_place_state(&self, target: &Path) -> bool {
        self.is_in_place(target)
            && (!self.released.is_empty() || !self.replaced.is_empty() || self.phase == Phase::Swapping)
    }
}

pub(crate) struct Journal {
    path: PathBuf,
    pub state: JournalState,
}

impl Journal {
    /// The journal in `work`, if a run started there.
    pub(crate) fn load(work: &Path) -> Result<Option<Self>, String> {
        let path = work.join(JOURNAL);
        match fs::read(&path) {
            Ok(bytes) => {
                let state: JournalState =
                    serde_json::from_slice(&bytes).map_err(|err| format!("{}: {err}", path.display()))?;
                if state.version != 1 {
                    return Err(format!("{}: unsupported journal version {}", path.display(), state.version));
                }
                Ok(Some(Self { path, state }))
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(format!("{}: {err}", path.display())),
        }
    }

    pub(crate) fn new(work: &Path, state: JournalState) -> Self {
        Self { path: work.join(JOURNAL), state }
    }

    /// Replace `journal.json` with the current state durably.
    pub(crate) fn save(&self) -> Result<(), String> {
        let bytes = serde_json::to_vec_pretty(&self.state).map_err(|err| err.to_string())?;
        writer::write_atomic(&self.path, &bytes).map_err(|err| format!("{}: {err}", self.path.display()))
    }
}

/// Bytes the volume holding `dir` can still give this user. `statfs` keeps 64-bit block
/// counts on macOS, where `statvfs` truncates them to 32 bits.
pub(crate) fn free_bytes(dir: &Path) -> Result<u64, String> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let path = CString::new(dir.as_os_str().as_bytes()).map_err(|_| "path holds a NUL byte".to_owned())?;
    let mut stat = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: `path` is NUL-terminated and `stat` has room for one `statfs`.
    if unsafe { libc::statfs(path.as_ptr(), stat.as_mut_ptr()) } != 0 {
        return Err(format!("{}: {}", dir.display(), io::Error::last_os_error()));
    }
    // SAFETY: `statfs` filled `stat` on success.
    let stat = unsafe { stat.assume_init() };
    #[allow(clippy::unnecessary_cast)]
    Ok((stat.f_bavail as u64).saturating_mul(stat.f_bsize as u64))
}

/// Remove the `*.part` files directly in `dir`, the unfinished writes of a stopped run.
/// Fetched shards resume from their `.part` files, which live elsewhere.
pub(crate) fn remove_parts(dir: &Path) -> Result<(), String> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Ok(());
    };
    for entry in entries {
        let path = entry.map_err(|err| err.to_string())?.path();
        if path.extension().is_some_and(|ext| ext == "part") && path.is_file() {
            fs::remove_file(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        }
    }
    Ok(())
}
