//! Bind grants to workspace identity and the exact bytes of a plugin.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError, atomic::{AtomicU64, Ordering}};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use vf_harness_proto::ext::{Origin, PluginRunner};

use super::manifest::{Diagnostic, ValidatedManifest};

const MANIFEST_LIMIT: u64 = 256 * 1024;
pub(crate) const ENTRY_LIMIT: u64 = 32 * 1024 * 1024;
const STORE_LIMIT: u64 = 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PinnedEntries {
    None,
    Single(String),
    Multi(Vec<String>),
}

pub(crate) struct PluginContent {
    pub validated: ValidatedManifest,
    pub workspace: PathBuf,
    pub directory: PathBuf,
    pub hash: String,
    pub entry: Option<Vec<u8>>,
    pub pinned_entries: PinnedEntries,
    pub surfaces: BTreeMap<PathBuf, Vec<u8>>,
}

fn open_plugin_root(
    workspace: &Path,
    directory: &Path,
    require_canonical_workspace: bool,
    observe: &mut dyn FnMut(&Path, bool),
) -> Result<(PathBuf, PathBuf, File, Vec<u8>), Diagnostic> {
    let canonical = workspace
        .canonicalize()
        .map_err(|err| Diagnostic::new("", err))?;
    if require_canonical_workspace && canonical != workspace {
        return Err(Diagnostic::new("", "workspace path changed after approval"));
    }
    let relative = if directory.is_absolute() {
        directory
            .strip_prefix(&canonical)
            .or_else(|_| directory.strip_prefix(workspace))
            .map_err(|_| Diagnostic::new("", "plugin directory must be within the workspace"))?
    } else {
        directory
    };
    let directory = canonical.join(relative);
    observe(&directory, false);
    let root =
        safe_files::directory(&canonical, relative).map_err(|err| Diagnostic::new("", err))?;
    observe(&directory.join("plugin.toml"), false);
    let manifest = safe_files::read(&root, Path::new("plugin.toml"), MANIFEST_LIMIT)
        .map_err(|err| Diagnostic::new("", err))?;
    Ok((canonical, directory, root, manifest))
}

fn framed_entry_header_len(path: &str, body_len: usize) -> u64 {
    let digits = if body_len == 0 {
        1
    } else {
        body_len.ilog10() as u64 + 1
    };
    "/*#vf-entry::*/\n".len() as u64 + digits + path.len() as u64
}

impl PluginContent {
    pub(crate) fn read(workspace: &Path, directory: &Path) -> Result<Self, Diagnostic> {
        Self::read_observing(workspace, directory, &mut |_, _| {})
    }

    pub(crate) fn read_observing(
        workspace: &Path,
        directory: &Path,
        observe: &mut dyn FnMut(&Path, bool),
    ) -> Result<Self, Diagnostic> {
        Self::read_from(workspace, directory, Origin::Project, observe)
    }

    pub(crate) fn read_from(
        workspace: &Path, directory: &Path, origin: Origin, observe: &mut dyn FnMut(&Path, bool),
    ) -> Result<Self, Diagnostic> {
        let (workspace, directory, root, manifest) =
            open_plugin_root(workspace, directory, false, observe)?;
        let validated = ValidatedManifest::parse(
            std::str::from_utf8(&manifest).map_err(|err| Diagnostic::new("", err))?,
            origin,
        )?;
        let mut hasher = Sha256::new();
        hash_part(&mut hasher, b"vf-plugin-v1");
        hash_part(&mut hasher, &manifest);
        let read_entry = |pointer: &str, path: &str, limit: u64, observe: &mut dyn FnMut(&Path, bool)| {
            let mut entry_path = directory.clone();
            for part in Path::new(path).components() {
                if let std::path::Component::Normal(name) = part {
                    entry_path.push(name);
                    observe(&entry_path, false);
                }
            }
            safe_files::read(&root, Path::new(path), limit)
                .map_err(|err| Diagnostic::new(pointer, err))
        };
        let (entry, pinned_entries) = match &validated.manifest.runner {
            PluginRunner::Command { argv } => {
                let path = argv[0].as_str();
                let bytes = read_entry("/run/0", path, ENTRY_LIMIT, observe)?;
                hash_part(&mut hasher, path.as_bytes());
                hash_part(&mut hasher, &bytes);
                (Some(bytes), PinnedEntries::Single(argv[0].clone()))
            }
            PluginRunner::JsWorker { entry, entries } if entries.is_empty() => {
                let bytes = read_entry("/entry", entry.as_str(), ENTRY_LIMIT, observe)?;
                hash_part(&mut hasher, entry.as_bytes());
                hash_part(&mut hasher, &bytes);
                (Some(bytes), PinnedEntries::Single(entry.clone()))
            }
            PluginRunner::JsWorker { entries, .. } => {
                let mut framed = Vec::new();
                for (i, path) in entries.iter().enumerate() {
                    let pointer = format!("/entries/{i}");
                    let remaining = ENTRY_LIMIT.saturating_sub(framed.len() as u64);
                    let bytes = read_entry(&pointer, path.as_str(), remaining, observe)?;
                    hash_part(&mut hasher, path.as_bytes());
                    hash_part(&mut hasher, &bytes);
                    let header = format!("/*#vf-entry:{}:{path}*/\n", bytes.len());
                    if (framed.len() + header.len() + bytes.len()) as u64 > ENTRY_LIMIT {
                        return Err(Diagnostic::new(pointer, "entries exceed size limit"));
                    }
                    framed.extend_from_slice(header.as_bytes());
                    framed.extend_from_slice(&bytes);
                }
                (Some(framed), PinnedEntries::Multi(entries.clone()))
            }
            PluginRunner::Declarative => (None, PinnedEntries::None),
        };
        let surfaces = read_surfaces(&root, &directory, observe)?;
        for (i, view) in validated.manifest.views.iter().enumerate() {
            if let Some(entry) = &view.entrypoint && !surfaces.contains_key(Path::new(entry)) {
                return Err(Diagnostic::new(format!("/view/{i}/entrypoint"), "canvas entry is missing"));
            }
        }
        for (path, bytes) in &surfaces {
            hash_part(&mut hasher, b"surface");
            hash_part(&mut hasher, path.as_os_str().as_encoded_bytes());
            hash_part(&mut hasher, bytes);
        }
        Ok(Self {
            validated,
            workspace,
            directory,
            hash: format!("{:x}", hasher.finalize()),
            entry,
            pinned_entries,
            surfaces,
        })
    }

    pub(crate) fn hash_from(
        workspace: &Path,
        directory: &Path,
        pinned_entries: &PinnedEntries,
    ) -> Result<String, Diagnostic> {
        let (_, directory, root, manifest) =
            open_plugin_root(workspace, directory, true, &mut |_, _| {})?;
        let mut hasher = Sha256::new();
        hash_part(&mut hasher, b"vf-plugin-v1");
        hash_part(&mut hasher, &manifest);
        match pinned_entries {
            PinnedEntries::None => {}
            PinnedEntries::Single(path) => {
                let bytes = safe_files::read(&root, Path::new(path), ENTRY_LIMIT)
                    .map_err(|err| Diagnostic::new("/entry", err))?;
                hash_part(&mut hasher, path.as_bytes());
                hash_part(&mut hasher, &bytes);
            }
            PinnedEntries::Multi(paths) => {
                let mut framed_len = 0u64;
                for (i, path) in paths.iter().enumerate() {
                    let pointer = format!("/entries/{i}");
                    let remaining = ENTRY_LIMIT.saturating_sub(framed_len);
                    let bytes = safe_files::read(&root, Path::new(path), remaining)
                        .map_err(|err| Diagnostic::new(&pointer, err))?;
                    hash_part(&mut hasher, path.as_bytes());
                    hash_part(&mut hasher, &bytes);
                    let next_len = framed_len
                        .saturating_add(framed_entry_header_len(path, bytes.len()))
                        .saturating_add(bytes.len() as u64);
                    if next_len > ENTRY_LIMIT {
                        return Err(Diagnostic::new(pointer, "entries exceed size limit"));
                    }
                    framed_len = next_len;
                }
            }
        }
        let surfaces = read_surfaces(&root, &directory, &mut |_, _| {})?;
        for (path, bytes) in &surfaces {
            hash_part(&mut hasher, b"surface");
            hash_part(&mut hasher, path.as_os_str().as_encoded_bytes());
            hash_part(&mut hasher, bytes);
        }
        Ok(format!("{:x}", hasher.finalize()))
    }
}

pub(crate) fn surface_mime(path: &Path) -> Option<&'static str> {
    Some(match path.extension()?.to_str()? {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "woff2" => "font/woff2",
        _ => return None,
    })
}

fn read_surfaces(
    root: &File,
    directory: &Path,
    observe: &mut dyn FnMut(&Path, bool),
) -> Result<BTreeMap<PathBuf, Vec<u8>>, Diagnostic> {
    fn collect(
        root: &File,
        directory: &Path,
        relative: &Path,
        assets: &mut BTreeMap<PathBuf, Vec<u8>>,
        budget: &mut u64,
        depth: usize,
        observe: &mut dyn FnMut(&Path, bool),
    ) -> io::Result<()> {
        if depth > 16 {
            return Err(io::Error::other("surface directory is too deep"));
        }
        for entry in fs::read_dir(directory.join(relative))? {
            let entry = entry?;
            let path = relative.join(entry.file_name());
            let kind = entry.file_type()?;
            if kind.is_dir() {
                observe(&directory.join(&path), true);
                collect(root, directory, &path, assets, budget, depth + 1, observe)?;
            } else if kind.is_file() && surface_mime(&path).is_some() {
                if assets.len() >= 512 {
                    return Err(io::Error::other("too many surface files"));
                }
                observe(&directory.join(&path), false);
                let bytes = safe_files::read(root, &path, *budget)?;
                *budget -= bytes.len() as u64;
                assets.insert(path, bytes);
            }
        }
        Ok(())
    }

    let relative = Path::new("surfaces");
    let mut assets = BTreeMap::new();
    let read = || -> io::Result<BTreeMap<PathBuf, Vec<u8>>> {
        observe(&directory.join(relative), true);
        match fs::symlink_metadata(directory.join(relative)) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Err(io::Error::other("expected a surface directory")),
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(assets),
            Err(err) => return Err(err),
        }
        let mut budget = ENTRY_LIMIT;
        collect(root, directory, relative, &mut assets, &mut budget, 0, observe)?;
        Ok(assets)
    };
    read().map_err(|err| Diagnostic::new("/surfaces", err))
}

fn hash_part(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Grant {
    workspace: PathBuf,
    plugin_id: String,
    content_hash: String,
    #[serde(default)]
    trusted_at: u64,
}

/// Trust lives in memory or in a host-owned JSON file shared by harness processes.
pub struct TrustStore {
    path: Option<PathBuf>,
    grants: Mutex<Vec<Grant>>,
    revision: AtomicU64,
    revoked: tokio::sync::watch::Sender<()>,
}

impl Default for TrustStore {
    fn default() -> Self {
        Self {
            path: None,
            grants: Mutex::new(Vec::new()),
            revision: AtomicU64::new(0),
            revoked: tokio::sync::watch::channel(()).0,
        }
    }
}

impl TrustStore {
    /// The parent directory must already exist and be controlled by the host.
    pub fn json_file(path: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let name = path
            .file_name()
            .ok_or_else(|| io::Error::other("missing trust file name"))?;
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let path = parent.canonicalize()?.join(name);
        let store = Self {
            path: Some(path),
            ..Self::default()
        };
        store.access(false, |_| Ok(()))?;
        Ok(store)
    }

    pub(crate) fn stamp(&self) -> (u64, Option<&Path>) {
        (self.revision.load(Ordering::Acquire), self.path.as_deref())
    }

    pub fn is_trusted(&self, workspace: &Path, plugin_id: &str, hash: &str) -> io::Result<bool> {
        self.with_grant(workspace, plugin_id, hash, Ok)
    }

    pub(crate) fn previous_version(
        &self,
        workspace: &Path,
        plugin_id: &str,
        current_hash: &str,
    ) -> io::Result<Option<(String, u64)>> {
        let workspace = workspace.canonicalize()?;
        self.access(false, |grants| {
            Ok(grants
                .iter()
                .rev()
                .find(|grant| {
                    grant.workspace == workspace
                        && grant.plugin_id == plugin_id
                        && grant.content_hash != current_hash
                })
                .map(|grant| (grant.content_hash.clone(), grant.trusted_at)))
        })
    }

    pub(crate) fn with_grant<T>(
        &self,
        workspace: &Path,
        plugin_id: &str,
        hash: &str,
        use_grant: impl FnOnce(bool) -> io::Result<T>,
    ) -> io::Result<T> {
        let workspace = workspace.canonicalize()?;
        self.access(false, |grants| {
            use_grant(grants.iter().any(|grant| {
                grant.workspace == workspace
                    && grant.plugin_id == plugin_id
                    && grant.content_hash == hash
            }))
        })
    }

    /// Authorize exactly this version. An older published snapshot keeps its own grant.
    pub fn grant(&self, workspace: &Path, plugin_id: &str, hash: &str) -> io::Result<()> {
        self.grant_and_publish(workspace, plugin_id, hash, || ())
    }

    pub(crate) fn grant_and_publish(
        &self,
        workspace: &Path,
        plugin_id: &str,
        hash: &str,
        publish: impl FnOnce(),
    ) -> io::Result<()> {
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid SHA-256 content hash",
            ));
        }
        let workspace = workspace.canonicalize()?;
        self.access_committed(
            true,
            |grants| {
                grants.retain(|grant| {
                    grant.workspace != workspace
                        || grant.plugin_id != plugin_id
                        || grant.content_hash != hash
                });
                grants.push(Grant {
                    workspace,
                    plugin_id: plugin_id.to_owned(),
                    content_hash: hash.to_owned(),
                    trusted_at: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs(),
                });
                Ok(())
            },
            |()| {
                publish();
                self.revision.fetch_add(1, Ordering::AcqRel);
            },
        )
    }

    pub fn revoke(&self, workspace: &Path, plugin_id: &str) -> io::Result<()> {
        let workspace = workspace.canonicalize()?;
        self.access(true, |grants| {
            grants.retain(|grant| grant.workspace != workspace || grant.plugin_id != plugin_id);
            Ok(())
        })?;
        self.revision.fetch_add(1, Ordering::AcqRel);
        self.revoked.send_replace(());
        Ok(())
    }

    pub(crate) fn revoked(&self) -> tokio::sync::watch::Receiver<()> {
        self.revoked.subscribe()
    }

    fn access<T>(
        &self,
        write: bool,
        use_grants: impl FnOnce(&mut Vec<Grant>) -> io::Result<T>,
    ) -> io::Result<T> {
        self.access_committed(write, use_grants, |result| result)
    }

    fn access_committed<T, U>(
        &self,
        write: bool,
        use_grants: impl FnOnce(&mut Vec<Grant>) -> io::Result<T>,
        publish: impl FnOnce(T) -> U,
    ) -> io::Result<U> {
        let mut memory = self.grants.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(path) = &self.path else {
            return use_grants(&mut memory).map(publish);
        };
        let _lock = file_lock(path)?;
        let mut grants = match File::open(path) {
            Ok(file) => serde_json::from_slice(&limited_read(file, STORE_LIMIT)?)?,
            Err(err) if err.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(err) => return Err(err),
        };
        let result = use_grants(&mut grants)?;
        if write {
            let bytes = serde_json::to_vec(&grants)?;
            if bytes.len() as u64 > STORE_LIMIT {
                return Err(io::Error::other("trust file exceeds its size limit"));
            }
            atomic_write(path, &bytes)?;
        }
        Ok(publish(result))
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().expect("trust file path is absolute");
    let temp = parent.join(format!(".trust-{}", Uuid::new_v4()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp)?;
    let result = (|| {
        file.write_all(bytes)?;
        file.sync_all()?;
        let parent_file = File::open(parent)?;
        fs::rename(&temp, path)?;
        // The rename is the commit point. A later sync error cannot undo publication.
        let _ = parent_file.sync_all();
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(unix)]
fn file_lock(path: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    let mut lock_path = path.as_os_str().to_owned();
    lock_path.push(".lock");
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(lock_path)?;
    const LOCK_EX: i32 = 2;
    loop {
        // SAFETY: The lock file owns the descriptor until this function returns or the caller drops it.
        if unsafe { flock(lock.as_raw_fd(), LOCK_EX) } == 0 {
            return Ok(lock);
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

#[cfg(not(unix))]
fn file_lock(_path: &Path) -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "persistent trust requires file locking",
    ))
}

fn limited_read(file: File, max: u64) -> io::Result<Vec<u8>> {
    if !file.metadata()?.is_file() {
        return Err(io::Error::other("expected a regular file"));
    }
    let mut bytes = Vec::new();
    file.take(max + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        return Err(io::Error::other("file exceeds its size limit"));
    }
    Ok(bytes)
}

#[cfg(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod safe_files {
    use std::ffi::{CString, OsStr};
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::{Component, Path};

    unsafe extern "C" {
        fn openat(dirfd: i32, path: *const std::ffi::c_char, flags: i32, ...) -> i32;
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    const NOFOLLOW_NONBLOCK_CLOEXEC: i32 = 0o400000 | 0o4000 | 0o2000000;
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    const NOFOLLOW_NONBLOCK_CLOEXEC: i32 = 0o100000 | 0o4000 | 0o2000000;
    #[cfg(target_os = "macos")]
    const NOFOLLOW_NONBLOCK_CLOEXEC: i32 = 0x100 | 0x4 | 0x1000000;

    pub(super) fn open(dir: &File, name: &OsStr) -> io::Result<File> {
        let name = CString::new(name.as_bytes())?;
        // SAFETY: The descriptor and C string are live and the call uses no creation flags.
        let fd = unsafe { openat(dir.as_raw_fd(), name.as_ptr(), NOFOLLOW_NONBLOCK_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: A successful open returned a new owned file descriptor.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    fn descend(mut dir: File, path: &Path) -> io::Result<File> {
        for component in path.components() {
            match component {
                Component::Normal(name) => {
                    dir = open(&dir, name)?;
                    if !dir.metadata()?.is_dir() {
                        return Err(io::Error::other("expected a plugin directory"));
                    }
                }
                Component::RootDir | Component::CurDir => {}
                _ => return Err(io::Error::other("invalid plugin directory")),
            }
        }
        Ok(dir)
    }

    pub(super) fn directory(workspace: &Path, relative: &Path) -> io::Result<File> {
        let root = OpenOptions::new()
            .read(true)
            .custom_flags(NOFOLLOW_NONBLOCK_CLOEXEC)
            .open(workspace)?;
        if !root.metadata()?.is_dir() {
            return Err(io::Error::other("workspace must be a directory"));
        }
        descend(root, relative)
    }

    pub(super) fn read(dir: &File, path: &Path, limit: u64) -> io::Result<Vec<u8>> {
        let parent = path
            .parent()
            .ok_or_else(|| io::Error::other("missing file parent"))?;
        let dir = descend(dir.try_clone()?, parent)?;
        let name = path
            .file_name()
            .ok_or_else(|| io::Error::other("missing file name"))?;
        super::limited_read(open(&dir, name)?, limit)
    }
}

#[cfg(not(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
)))]
mod safe_files {
    use std::fs::File;
    use std::io;
    use std::path::Path;

    pub(super) fn open(_dir: &File, _name: &std::ffi::OsStr) -> io::Result<File> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "safe service loading is unavailable",
        ))
    }

    pub(super) fn directory(_workspace: &Path, _relative: &Path) -> io::Result<File> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "safe plugin file loading is unavailable",
        ))
    }

    pub(super) fn read(_dir: &File, _path: &Path, _limit: u64) -> io::Result<Vec<u8>> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "safe plugin file loading is unavailable",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ext::manifest::Manifest;

    #[test]
    fn entries_hash_is_order_sensitive_and_framed() {
        let root = tempfile::tempdir().unwrap();
        let plugin = root.path().join(".vf/plugins/multi");
        fs::create_dir_all(plugin.join("src")).unwrap();
        fs::write(plugin.join("src/a.js"), "const A = 1;\n").unwrap();
        fs::write(plugin.join("src/b.js"), "const B = 2;\n").unwrap();

        fs::write(
            plugin.join("plugin.toml"),
            "id = \"demo.multi\"\nversion = \"1\"\nentries = [\"src/a.js\", \"src/b.js\"]\n",
        )
        .unwrap();
        let first = PluginContent::read(root.path(), &plugin).unwrap();

        fs::write(
            plugin.join("plugin.toml"),
            "id = \"demo.multi\"\nversion = \"1\"\nentries = [\"src/b.js\", \"src/a.js\"]\n",
        )
        .unwrap();
        let second = PluginContent::read(root.path(), &plugin).unwrap();

        assert_ne!(first.hash, second.hash);
        let framed = String::from_utf8(first.entry.unwrap()).unwrap();
        assert_eq!(
            framed,
            "/*#vf-entry:13:src/a.js*/\nconst A = 1;\n/*#vf-entry:13:src/b.js*/\nconst B = 2;\n"
        );
    }

    #[test]
    fn entries_reject_path_escapes_and_conflicts() {
        for bad in [
            "id = \"demo.bad\"\nversion = \"1\"\nentries = [\"../escape.js\"]\n",
            "id = \"demo.bad\"\nversion = \"1\"\nentries = [\"/etc/passwd\"]\n",
            "id = \"demo.bad\"\nversion = \"1\"\nentries = []\n",
            "id = \"demo.bad\"\nversion = \"1\"\nentry = \"a.js\"\nentries = [\"b.js\"]\n",
            "id = \"demo.bad\"\nversion = \"1\"\nentries = [\"src/a.js\", \"src/a.js\"]\n",
        ] {
            assert!(Manifest::parse(bad).is_err(), "expected error for: {bad}");
        }
        #[cfg(unix)]
        {
            let root = tempfile::tempdir().unwrap();
            let outside = root.path().join("outside.js");
            fs::write(&outside, "const X = 1;\n").unwrap();
            let plugin = root.path().join(".vf/plugins/sym");
            fs::create_dir_all(plugin.join("src")).unwrap();
            std::os::unix::fs::symlink(&outside, plugin.join("src/link.js")).unwrap();
            fs::write(
                plugin.join("plugin.toml"),
                "id = \"demo.sym\"\nversion = \"1\"\nentries = [\"src/link.js\"]\n",
            )
            .unwrap();
            assert!(PluginContent::read(root.path(), &plugin).is_err());
        }
    }

    #[test]
    fn hash_from_matches_read_from_across_runners_and_surfaces() {
        let cases: &[(&str, &str, &[(&str, &str)])] = &[
            (
                "single",
                "id = \"demo.single\"\nversion = \"1\"\nentry = \"main.js\"\n",
                &[("main.js", "export default {};\n")],
            ),
            (
                "multi",
                "id = \"demo.multi\"\nversion = \"1\"\nentries = [\"src/a.js\", \"src/b.js\"]\n",
                &[("src/a.js", "const A = 1;\n"), ("src/b.js", "const B = 2;\n")],
            ),
            (
                "command",
                "id = \"demo.cmd\"\nversion = \"1\"\nrun = [\"bin/worker\"]\n",
                &[("bin/worker", "#!/bin/sh\nexit 0\n")],
            ),
            (
                "declarative",
                "id = \"demo.decl\"\nversion = \"1\"\n",
                &[],
            ),
            (
                "surfaces",
                "id = \"demo.surf\"\nversion = \"1\"\nentry = \"index.js\"\n",
                &[
                    ("index.js", "const S = 1;\n"),
                    ("surfaces/index.html", "<!doctype html><html></html>\n"),
                    ("surfaces/nested/app.js", "console.log('ok');\n"),
                ],
            ),
        ];

        for (name, manifest, files) in cases {
            let root = tempfile::tempdir().unwrap();
            let plugin = root.path().join(".vf/plugins").join(name);
            fs::create_dir_all(&plugin).unwrap();
            fs::write(plugin.join("plugin.toml"), manifest).unwrap();
            for (rel, body) in *files {
                let path = plugin.join(rel);
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                fs::write(path, body).unwrap();
            }
            let content = PluginContent::read(root.path(), &plugin).unwrap();
            let fast_hash = PluginContent::hash_from(
                &content.workspace,
                &content.directory,
                &content.pinned_entries,
            )
            .unwrap();
            assert_eq!(fast_hash, content.hash, "case {name} hash mismatch");
        }
    }
}
