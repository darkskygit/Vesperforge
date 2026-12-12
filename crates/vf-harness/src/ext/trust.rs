//! Bind grants to workspace identity and the exact bytes of a plugin.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use vf_harness_proto::ext::PluginRunner;

use super::manifest::{Diagnostic, ValidatedManifest};

const MANIFEST_LIMIT: u64 = 256 * 1024;
pub(crate) const ENTRY_LIMIT: u64 = 32 * 1024 * 1024;
const STORE_LIMIT: u64 = 1024 * 1024;

pub(crate) struct PluginContent {
    pub validated: ValidatedManifest,
    pub workspace: PathBuf,
    pub directory: PathBuf,
    pub hash: String,
    pub entry: Option<Vec<u8>>,
    pub surfaces: BTreeMap<PathBuf, Vec<u8>>,
}

impl PluginContent {
    pub(crate) fn read(workspace: &Path, directory: &Path) -> Result<Self, Diagnostic> {
        let canonical = workspace
            .canonicalize()
            .map_err(|err| Diagnostic::new("", err))?;
        let relative = if directory.is_absolute() {
            directory
                .strip_prefix(&canonical)
                .or_else(|_| directory.strip_prefix(workspace))
                .map_err(|_| Diagnostic::new("", "plugin directory must be within the workspace"))?
        } else {
            directory
        };
        let directory = canonical.join(relative);
        let root =
            safe_files::directory(&canonical, relative).map_err(|err| Diagnostic::new("", err))?;
        let workspace = canonical;
        let manifest = safe_files::read(&root, Path::new("plugin.toml"), MANIFEST_LIMIT)
            .map_err(|err| Diagnostic::new("", err))?;
        let validated = ValidatedManifest::parse(
            std::str::from_utf8(&manifest).map_err(|err| Diagnostic::new("", err))?,
        )?;
        let mut hasher = Sha256::new();
        hash_part(&mut hasher, b"vf-plugin-v1");
        hash_part(&mut hasher, &manifest);
        let entry = match &validated.manifest.runner {
            PluginRunner::Command { argv } => Some(("/run/0", argv[0].as_str())),
            PluginRunner::JsWorker { entry } => Some(("/entry", entry.as_str())),
            _ => None,
        }
        .map(|(pointer, path)| {
            let bytes = safe_files::read(&root, Path::new(path), ENTRY_LIMIT)
                .map_err(|err| Diagnostic::new(pointer, err))?;
            hash_part(&mut hasher, path.as_bytes());
            hash_part(&mut hasher, &bytes);
            Ok::<_, Diagnostic>(bytes)
        })
        .transpose()?;
        let surfaces = read_surfaces(&root, &directory)?;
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
            surfaces,
        })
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

fn read_surfaces(root: &File, directory: &Path) -> Result<BTreeMap<PathBuf, Vec<u8>>, Diagnostic> {
    fn collect(
        root: &File,
        directory: &Path,
        relative: &Path,
        assets: &mut BTreeMap<PathBuf, Vec<u8>>,
        budget: &mut u64,
        depth: usize,
    ) -> io::Result<()> {
        if depth > 16 {
            return Err(io::Error::other("surface directory is too deep"));
        }
        for entry in fs::read_dir(directory.join(relative))? {
            let entry = entry?;
            let path = relative.join(entry.file_name());
            let kind = entry.file_type()?;
            if kind.is_dir() {
                collect(root, directory, &path, assets, budget, depth + 1)?;
            } else if kind.is_file() && surface_mime(&path).is_some() {
                if assets.len() >= 512 {
                    return Err(io::Error::other("too many surface files"));
                }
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
        match fs::symlink_metadata(directory.join(relative)) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Err(io::Error::other("expected a surface directory")),
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(assets),
            Err(err) => return Err(err),
        }
        let mut budget = ENTRY_LIMIT;
        collect(root, directory, relative, &mut assets, &mut budget, 0)?;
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
    #[serde(default)]
    generation: String,
}

pub(crate) struct ServiceFiles {
    pub manifest: Vec<u8>,
    pub metadata: fs::Metadata,
    pub daemon: Vec<u8>,
}

/// Trust lives in memory or in a host-owned JSON file shared by harness processes.
pub struct TrustStore {
    path: Option<PathBuf>,
    grants: Mutex<Vec<Grant>>,
}

impl Default for TrustStore {
    fn default() -> Self {
        Self {
            path: None,
            grants: Mutex::new(Vec::new()),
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

    pub fn is_trusted(&self, workspace: &Path, plugin_id: &str, hash: &str) -> io::Result<bool> {
        self.with_grant(workspace, plugin_id, hash, Ok)
    }

    pub(crate) fn grant_generation(
        &self,
        workspace: &Path,
        plugin_id: &str,
        hash: &str,
    ) -> io::Result<Option<String>> {
        self.access(false, |grants| {
            Ok(grants
                .iter()
                .find(|grant| {
                    grant.workspace == workspace
                        && grant.plugin_id == plugin_id
                        && grant.content_hash == hash
                })
                .map(|grant| grant.generation.clone()))
        })
    }

    pub(crate) fn service_root(&self) -> io::Result<&Path> {
        self.path
            .as_deref()
            .and_then(Path::parent)
            .ok_or_else(|| io::Error::other("services require a host data directory"))
    }

    /// Resolve both files under one open directory, independently of the project.
    pub(crate) fn service_files(&self, name: &str, workspace: &Path) -> io::Result<ServiceFiles> {
        let root = self.service_root()?;
        if root.starts_with(workspace)
            || workspace.starts_with(root)
            || name.is_empty()
            || matches!(name, "." | "..")
            || name.len() > 128
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-@".contains(&c))
        {
            return Err(io::Error::other("invalid service location"));
        }
        let dir = safe_files::directory(root, &Path::new("services").join(name))?;
        let read = |name: &str, limit| -> io::Result<_> {
            let file = safe_files::open(&dir, std::ffi::OsStr::new(name))?;
            let metadata = file.metadata()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if metadata.nlink() != 1 {
                    return Err(io::Error::other("expected a private service file"));
                }
            }
            Ok((limited_read(file, limit)?, metadata))
        };
        let (manifest, metadata) = read("service.toml", MANIFEST_LIMIT)?;
        let (daemon, _) = read("daemon", ENTRY_LIMIT)?;
        Ok(ServiceFiles {
            manifest,
            metadata,
            daemon,
        })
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
                    generation: Uuid::new_v4().to_string(),
                    trusted_at: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs(),
                });
                Ok(())
            },
            |()| publish(),
        )
    }

    pub fn revoke(&self, workspace: &Path, plugin_id: &str) -> io::Result<()> {
        let workspace = workspace.canonicalize()?;
        self.access(true, |grants| {
            grants.retain(|grant| grant.workspace != workspace || grant.plugin_id != plugin_id);
            Ok(())
        })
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
