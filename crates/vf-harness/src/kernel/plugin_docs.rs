//! Private atomic documents under a plugin's user or workspace directory.

use std::{
    collections::BTreeMap,
    ffi::{CStr, CString},
    fs::{File, OpenOptions},
    io::{self, Read},
    os::{
        fd::{AsRawFd, IntoRawFd},
        unix::fs::{MetadataExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
};

use serde_json::Value;
use vf_harness_proto::ext::{DocScope, PluginDocument};

use super::{KernelError, SessionKernel, memory};

const MAX_BYTES: usize = 256 * 1024;

pub(super) fn validate_name(name: &str) -> Result<(), KernelError> {
    let atom = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    if name.len() <= 64
        && name.bytes().next().is_some_and(atom)
        && !name.contains("..")
        && name.bytes().all(|b| atom(b) || matches!(b, b'.' | b'_' | b'-'))
    {
        return Ok(());
    }
    Err(KernelError::Invalid("invalid plugin document name".into()))
}

fn subdir(dir: &File, name: &CStr, create: bool) -> io::Result<File> {
    if create && unsafe { libc::mkdirat(dir.as_raw_fd(), name.as_ptr(), 0o700) } < 0 {
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::AlreadyExists {
            return Err(error);
        }
    }
    memory::open_at(dir, name, libc::O_RDONLY | libc::O_DIRECTORY)
}

fn regular(file: &File) -> Result<(), KernelError> {
    let meta = file.metadata()?;
    if !meta.is_file() || meta.nlink() != 1 {
        return Err(KernelError::Invalid("plugin document path must name a regular file".into()));
    }
    Ok(())
}

fn read(dir: &File, name: &CStr) -> Result<Option<PluginDocument>, KernelError> {
    let file = match memory::open_at(dir, name, libc::O_RDONLY | libc::O_NONBLOCK) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    regular(&file)?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_BYTES {
        return Err(KernelError::Invalid("plugin document exceeds 256 KiB".into()));
    }
    serde_json::from_slice(&bytes).map(Some).map_err(|err| KernelError::Invalid(err.to_string()))
}

/// A namespace bound by the host before it delegates document access to a plugin.
pub struct PluginDocuments<'a> {
    root: PathBuf,
    scope: DocScope,
    plugin: &'a str,
}

impl SessionKernel {
    pub fn plugin_documents<'a>(
        &'a self,
        plugin: &'a str,
        workspace: Option<&Path>,
    ) -> Result<PluginDocuments<'a>, KernelError> {
        validate_name(plugin)?;
        let (root, scope) =
            workspace.map_or((self.inner.plugin_dir.as_path(), DocScope::User), |path| (path, DocScope::Workspace));
        Ok(PluginDocuments { root: root.canonicalize()?, scope, plugin })
    }
}

impl PluginDocuments<'_> {
    fn collection(&self, collection: &str, create: bool) -> Result<File, KernelError> {
        validate_name(collection)?;
        let mut dir = OpenOptions::new().read(true).custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW).open(&self.root)?;
        if self.scope == DocScope::Workspace {
            dir = subdir(&dir, c".vf", create)?;
        }
        dir = subdir(&dir, c"plugins", create)?;
        dir = subdir(&dir, &CString::new(self.plugin).unwrap(), create)?;
        Ok(subdir(&dir, &CString::new(collection).unwrap(), create)?)
    }

    pub(super) fn list_collection(&self, collection: &str) -> Result<BTreeMap<String, PluginDocument>, KernelError> {
        if self.scope != DocScope::Workspace {
            return Err(KernelError::Invalid("only workspace documents can be listed".into()));
        }
        let dir = match self.collection(collection, false) {
            Ok(dir) => dir,
            Err(KernelError::Io(err)) if err.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(err) => return Err(err),
        };
        struct Entries(*mut libc::DIR);
        impl Drop for Entries {
            fn drop(&mut self) { unsafe { libc::closedir(self.0) }; }
        }
        let fd = dir.try_clone()?;
        let entries = unsafe { libc::fdopendir(fd.as_raw_fd()) };
        if entries.is_null() { return Err(io::Error::last_os_error().into()); }
        let _ = fd.into_raw_fd();
        let entries = Entries(entries);
        let mut docs = BTreeMap::new();
        loop {
            let item = unsafe { libc::readdir(entries.0) };
            if item.is_null() { break; }
            let file = unsafe { CStr::from_ptr((*item).d_name.as_ptr()) };
            let Some(key) = file.to_str().ok().and_then(|name| name.strip_suffix(".json")) else { continue };
            if validate_name(key).is_ok() && let Some(doc) = read(&dir, file)? {
                docs.insert(key.to_owned(), doc);
            }
        }
        Ok(docs)
    }

    pub fn get(&self, collection: &str, name: &str) -> Result<Option<PluginDocument>, KernelError> {
        validate_name(name)?;
        match self.collection(collection, false) {
            Ok(dir) => read(&dir, &CString::new(format!("{name}.json")).unwrap()),
            Err(KernelError::Io(err)) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub fn put(
        &self,
        collection: &str,
        name: &str,
        expected_rev: Option<u64>,
        value: Value,
    ) -> Result<PluginDocument, KernelError> {
        validate_name(name)?;
        let dir = self.collection(collection, true)?;
        let name = CString::new(format!("{name}.json")).unwrap();
        let guard = memory::open_at(&dir, c".doc.lock", libc::O_CREAT | libc::O_RDWR | libc::O_NONBLOCK)?;
        regular(&guard)?;
        guard.lock()?;
        let current = read(&dir, &name)?.map(|doc| doc.rev);
        if current.is_some() && current != expected_rev || current.is_none() && expected_rev.unwrap_or(0) != 0 {
            return Err(KernelError::Conflict("plugin document revision changed".into()));
        }
        let rev = current
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| KernelError::Conflict("plugin document revision limit reached".into()))?;
        let doc = PluginDocument { rev, value };
        let json = serde_json::to_string(&doc).map_err(|err| KernelError::Invalid(err.to_string()))?;
        if json.len() > MAX_BYTES {
            return Err(KernelError::Invalid("plugin document exceeds 256 KiB".into()));
        }
        if self.scope == DocScope::Workspace {
            memory::check_content_safety(&json).map_err(KernelError::Invalid)?;
        }
        memory::atomic_write_private_at(&dir, &name, &json)?;
        Ok(doc)
    }
}
