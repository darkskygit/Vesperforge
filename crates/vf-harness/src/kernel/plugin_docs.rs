//! Plugin documents stored in the host database or a workspace directory.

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

use serde::Deserialize;
use serde_json::Value;
use vf_harness_proto::ext::PluginDocument;

use super::{KernelError, SessionKernel, memory, plugin_store::PluginStore};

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

pub(super) fn subdir(dir: &File, name: &CStr, create: bool) -> io::Result<File> {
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

fn names(dir: &File) -> io::Result<Vec<String>> {
    struct Entries(*mut libc::DIR);
    impl Drop for Entries {
        fn drop(&mut self) { unsafe { libc::closedir(self.0) }; }
    }
    let fd = dir.try_clone()?;
    let entries = unsafe { libc::fdopendir(fd.as_raw_fd()) };
    if entries.is_null() { return Err(io::Error::last_os_error()); }
    let _ = fd.into_raw_fd();
    let entries = Entries(entries);
    let mut names = Vec::new();
    loop {
        let item = unsafe { libc::readdir(entries.0) };
        if item.is_null() { break; }
        let name = unsafe { CStr::from_ptr((*item).d_name.as_ptr()) };
        if let Ok(name) = name.to_str() { names.push(name.to_owned()); }
    }
    Ok(names)
}

pub(super) fn visit_legacy_documents(
    root: &Path, mut visit: impl FnMut(&str, &str, &str, PluginDocument) -> Result<(), KernelError>,
) -> Result<(), KernelError> {
    let root = OpenOptions::new().read(true).custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(root.canonicalize()?)?;
    let plugins = match subdir(&root, c"plugins", false) {
        Ok(plugins) => plugins,
        Err(error) if error.kind() == io::ErrorKind::NotFound
            || matches!(error.raw_os_error(), Some(libc::ENOTDIR | libc::ELOOP)) => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for plugin in names(&plugins)?.into_iter().filter(|name| validate_name(name).is_ok()) {
        let Ok(dir) = subdir(&plugins, &CString::new(plugin.as_str()).unwrap(), false) else { continue; };
        for collection in names(&dir)?.into_iter().filter(|name| validate_name(name).is_ok()) {
            let Ok(dir) = subdir(&dir, &CString::new(collection.as_str()).unwrap(), false) else { continue; };
            for file in names(&dir)? {
                let Some(key) = file.strip_suffix(".json").filter(|key| validate_name(key).is_ok()) else { continue; };
                if let Ok(Some(doc)) = read(&dir, &CString::new(file.as_str()).unwrap())
                    && (1..=i64::MAX as u64).contains(&doc.rev)
                {
                    visit(&plugin, &collection, key, doc)?;
                }
            }
        }
    }
    Ok(())
}

/// A namespace bound by the host before it delegates document access to a plugin.
pub struct PluginDocuments<'a> {
    root: Option<PathBuf>,
    store: &'a PluginStore,
    plugin: &'a str,
}

#[derive(Deserialize)]
pub(super) struct DocEdit {
    pub collection: String,
    pub key: String,
    pub expected_rev: Option<u64>,
    #[serde(flatten)]
    pub op: DocOperation,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub(super) enum DocOperation {
    Put { value: Value },
    Delete,
}

impl SessionKernel {
    pub fn plugin_documents<'a>(
        &'a self,
        plugin: &'a str,
        workspace: Option<&Path>,
    ) -> Result<PluginDocuments<'a>, KernelError> {
        validate_name(plugin)?;
        let root = workspace.map(Path::canonicalize).transpose()?;
        Ok(PluginDocuments { root, store: &self.inner.plugin_store, plugin })
    }
}

impl PluginDocuments<'_> {
    fn collection(&self, collection: &str, create: bool) -> Result<File, KernelError> {
        validate_name(collection)?;
        let root = self.root.as_ref().expect("workspace document root");
        let dir = OpenOptions::new().read(true).custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW).open(root)?;
        let mut dir = subdir(&dir, c".vf", create)?;
        dir = subdir(&dir, c"plugins", create)?;
        dir = subdir(&dir, &CString::new(self.plugin).unwrap(), create)?;
        Ok(subdir(&dir, &CString::new(collection).unwrap(), create)?)
    }

    pub(super) fn list_collection(&self, collection: &str) -> Result<BTreeMap<String, PluginDocument>, KernelError> {
        if self.root.is_none() {
            return self.store.doc_list(self.plugin, collection);
        }
        let dir = match self.collection(collection, false) {
            Ok(dir) => dir,
            Err(KernelError::Io(err)) if err.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(err) => return Err(err),
        };
        let mut docs = BTreeMap::new();
        for file in names(&dir)? {
            let Some(key) = file.strip_suffix(".json") else { continue; };
            if validate_name(key).is_ok() && let Some(doc) = read(&dir, &CString::new(file.as_str()).unwrap())? {
                docs.insert(key.to_owned(), doc);
            }
        }
        Ok(docs)
    }

    pub(super) fn list_collection_page(
        &self,
        collection: &str,
        after_key: Option<&str>,
        max_bytes: usize,
    ) -> Result<(Vec<(String, PluginDocument)>, Option<String>), KernelError> {
        if self.root.is_none() {
            return self.store.doc_list_page(self.plugin, collection, after_key, max_bytes);
        }
        let budget = max_bytes.clamp(1024, 2 * 1024 * 1024);
        let dir = match self.collection(collection, false) {
            Ok(dir) => dir,
            Err(KernelError::Io(err)) if err.kind() == io::ErrorKind::NotFound => return Ok((Vec::new(), None)),
            Err(err) => return Err(err),
        };
        let mut keys: Vec<String> = names(&dir)?.into_iter().filter_map(|file| {
            let key = file.strip_suffix(".json")?;
            (validate_name(key).is_ok() && after_key.is_none_or(|after| key > after)).then(|| key.to_owned())
        }).collect();
        keys.sort();
        let mut items = Vec::new();
        let mut used = 0usize;
        let mut has_more = false;
        for key in keys {
            let file = format!("{key}.json");
            let Some(doc) = read(&dir, &CString::new(file.as_str()).unwrap())? else { continue; };
            let size = serde_json::to_string(&doc).map(|s| s.len()).unwrap_or(0) + key.len() + 32;
            if !items.is_empty() && used + size > budget {
                has_more = true;
                break;
            }
            items.push((key, doc));
            used += size;
        }
        let next_key = has_more.then(|| items.last().map(|(k, _)| k.clone())).flatten();
        Ok((items, next_key))
    }

    pub fn get(&self, collection: &str, name: &str) -> Result<Option<PluginDocument>, KernelError> {
        if self.root.is_none() {
            return self.store.doc_get(self.plugin, collection, name);
        }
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
        if self.root.is_none() {
            return self.store.doc_put(self.plugin, collection, name, expected_rev, value);
        }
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
        memory::check_content_safety(&json).map_err(KernelError::Invalid)?;
        memory::atomic_write_private_at(&dir, &name, &json)?;
        Ok(doc)
    }

    pub(super) fn delete(&self, collection: &str, name: &str, expected_rev: Option<u64>)
        -> Result<PluginDocument, KernelError>
    {
        if self.root.is_none() {
            return self.store.doc_delete(self.plugin, collection, name, expected_rev);
        }
        validate_name(name)?;
        let dir = self.collection(collection, false)?;
        let name = CString::new(format!("{name}.json")).unwrap();
        let guard = memory::open_at(&dir, c".doc.lock", libc::O_CREAT | libc::O_RDWR | libc::O_NONBLOCK)?;
        regular(&guard)?;
        guard.lock()?;
        let doc = read(&dir, &name)?.filter(|doc| Some(doc.rev) == expected_rev)
            .ok_or_else(|| KernelError::Conflict("plugin document revision changed".into()))?;
        let rev = doc.rev.checked_add(1)
            .ok_or_else(|| KernelError::Conflict("plugin document revision limit reached".into()))?;
        if unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), 0) } < 0 {
            return Err(io::Error::last_os_error().into());
        }
        dir.sync_all()?;
        Ok(PluginDocument { rev, value: Value::Null })
    }

    pub(super) fn batch(&self, edits: Vec<DocEdit>) -> Result<Vec<PluginDocument>, KernelError> {
        if self.root.is_some() {
            return Err(KernelError::Invalid("document batches require user scope".into()));
        }
        self.store.doc_batch(self.plugin, edits)
    }

}
