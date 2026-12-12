//! Bounded file images and descriptor-relative workspace access.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use vf_harness_proto::rollback::FileRollbackImage;

pub(crate) const CAPTURE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Image<T> {
    Missing,
    Unavailable,
    Present(T),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FileImage {
    pub bytes: Vec<u8>,
    pub modified_ms: Option<i64>,
    pub mode: Option<u32>,
}

impl FileImage {
    pub(crate) fn describe(&self) -> FileRollbackImage {
        let mut facts = describe(&self.bytes);
        facts.modified_ms = self.modified_ms;
        facts.mode = self.mode;
        facts
    }
}

pub(crate) fn describe(bytes: &[u8]) -> FileRollbackImage {
    let lines = std::str::from_utf8(bytes)
        .ok()
        .filter(|text| !text.contains('\0'))
        .map(|text| text.lines().count() as u64);
    FileRollbackImage {
        hash: assetpack::Hash32::sha3_256(bytes).to_hex(),
        bytes: bytes.len() as u64,
        lines,
        modified_ms: None,
        mode: None,
    }
}

fn read(file: File) -> io::Result<FileImage> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::other("expected a regular file"));
    }
    let modified_ms = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .and_then(|elapsed| i64::try_from(elapsed.as_millis()).ok());
    let mut bytes = Vec::new();
    file.take(CAPTURE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > CAPTURE_BYTES {
        return Err(io::Error::other("file exceeds the capture limit"));
    }
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt;
        Some(meta.permissions().mode() & 0o777)
    };
    #[cfg(not(unix))]
    let mode = None;
    Ok(FileImage {
        bytes,
        modified_ms,
        mode,
    })
}

pub(crate) fn denied(root: &Path, relative: &Path) -> bool {
    let target = root.join(relative);
    let Ok(denials) = crate::sandbox::default_denied_read_paths() else {
        return true;
    };
    denials.iter().any(|path| {
        let path = Path::new(path);
        target.starts_with(path)
            || crate::sandbox::resolve_existing_or_lexical(path)
                .is_ok_and(|(_, canonical)| target.starts_with(canonical))
    })
}

pub(crate) fn workspace_image(root: &Path, relative: &Path) -> io::Result<Option<FileImage>> {
    match Target::open(root, relative) {
        Ok(target) => target.image(),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

pub(crate) fn capture(root: &Path, relative: &Path) -> Image<FileImage> {
    match workspace_image(root, relative) {
        Ok(Some(image)) => Image::Present(image),
        Ok(None) => Image::Missing,
        Err(_) => Image::Unavailable,
    }
}

pub(crate) fn error_code(err: &io::Error) -> String {
    #[cfg(any(
        target_os = "macos",
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    ))]
    if err.raw_os_error() == Some(libc::ELOOP) {
        return "symlink".to_owned();
    }
    err.to_string()
}

pub(crate) use safe::Target;

pub(crate) enum Replacement {
    Applied,
    Stale,
    Conflict(String),
}

#[cfg(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod safe {
    use std::ffi::{CStr, CString, OsStr, c_int};
    use std::fs::{File, OpenOptions, Permissions};
    use std::io::{self, Write};
    use std::os::fd::{AsRawFd, FromRawFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::path::{Component, Path, PathBuf};

    use super::{FileImage, FileRollbackImage, Replacement, denied, read};

    const NOFOLLOW_NONBLOCK_CLOEXEC: c_int = libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    const CREATE_EXCLUSIVE_WRITE: c_int = libc::O_CREAT | libc::O_EXCL | libc::O_WRONLY;

    fn open(dir: RawFd, name: &CStr, flags: c_int) -> io::Result<File> {
        // SAFETY: The directory and C string are live. The last argument is the creation mode.
        let fd = unsafe {
            libc::openat(
                dir,
                name.as_ptr(),
                NOFOLLOW_NONBLOCK_CLOEXEC | flags,
                0o600 as c_int,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: A successful open returns a new owned descriptor.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    fn name(raw: &OsStr) -> io::Result<CString> {
        CString::new(raw.as_bytes()).map_err(io::Error::other)
    }

    fn directory_id(file: &File) -> io::Result<(u64, u64)> {
        let meta = file.metadata()?;
        if !meta.is_dir() {
            return Err(io::Error::other("expected a directory"));
        }
        Ok((meta.dev(), meta.ino()))
    }

    fn open_workspace(root: &Path) -> io::Result<File> {
        OpenOptions::new()
            .read(true)
            .custom_flags(NOFOLLOW_NONBLOCK_CLOEXEC)
            .open(root)
    }

    fn open_parent(workspace: File, parent: &Path, create: bool) -> io::Result<File> {
        let mut dir = workspace;
        for part in parent.components() {
            let part = name(part.as_os_str())?;
            let fd = dir.as_raw_fd();
            dir = match open(fd, &part, 0) {
                Err(err) if create && err.kind() == io::ErrorKind::NotFound => {
                    // SAFETY: The directory and checked basename are live.
                    let made = status(unsafe { libc::mkdirat(fd, part.as_ptr(), 0o777) });
                    if let Err(err) = made
                        && err.kind() != io::ErrorKind::AlreadyExists
                    {
                        return Err(err);
                    }
                    open(fd, &part, 0)?
                }
                result => result?,
            };
            directory_id(&dir)?;
        }
        Ok(dir)
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RenamePhase {
        Before,
        After,
    }

    struct ParentChanged {
        renamed: bool,
        error: io::Error,
    }

    pub(crate) struct Target {
        dir: File,
        name: CString,
        root: PathBuf,
        parent: PathBuf,
        workspace_id: (u64, u64),
        parent_id: (u64, u64),
    }

    impl Target {
        pub(crate) fn open(root: &Path, relative: &Path) -> io::Result<Self> {
            Self::open_for_write(root, relative, false)
        }

        pub(crate) fn open_for_write(
            root: &Path,
            relative: &Path,
            create_parents: bool,
        ) -> io::Result<Self> {
            if !root.is_absolute()
                || relative
                    .components()
                    .any(|part| !matches!(part, Component::Normal(_)))
                || denied(root, relative)
            {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "path is outside rollback scope",
                ));
            }
            let file_name = relative
                .file_name()
                .ok_or_else(|| io::Error::other("missing file name"))?;
            let parent = relative
                .parent()
                .ok_or_else(|| io::Error::other("missing parent"))?;
            let workspace = open_workspace(root)?;
            let workspace_id = directory_id(&workspace)?;
            let dir = open_parent(workspace, parent, create_parents)?;
            let parent_id = directory_id(&dir)?;
            Ok(Self {
                dir,
                name: name(file_name)?,
                root: root.to_owned(),
                parent: parent.to_owned(),
                workspace_id,
                parent_id,
            })
        }

        fn verify_parent(&self) -> io::Result<()> {
            let workspace = open_workspace(&self.root)?;
            if directory_id(&workspace)? != self.workspace_id
                || directory_id(&open_parent(workspace, &self.parent, false)?)? != self.parent_id
            {
                return Err(io::Error::other("directory identity changed"));
            }
            Ok(())
        }

        fn checked_rename(
            &self,
            from: &CStr,
            to: &CStr,
            mode: Rename,
            on_rename: &mut impl FnMut(RenamePhase),
        ) -> Result<io::Result<()>, ParentChanged> {
            on_rename(RenamePhase::Before);
            self.verify_parent().map_err(|error| ParentChanged {
                renamed: false,
                error,
            })?;
            let moved = rename(self.dir.as_raw_fd(), from, to, mode);
            if moved.is_ok() {
                on_rename(RenamePhase::After);
                self.verify_parent().map_err(|error| ParentChanged {
                    renamed: true,
                    error,
                })?;
            }
            Ok(moved)
        }

        fn parent_conflict(
            &self,
            error: io::Error,
            renamed: bool,
            retained: Option<&CStr>,
        ) -> Replacement {
            let (dev, ino) = self.parent_id;
            let effect = if renamed {
                format!(
                    "Rollback may have changed {} in the opened directory.",
                    self.name.to_string_lossy(),
                )
            } else {
                "Rollback did not rename the target.".to_owned()
            };
            let mut message = format!(
                "Could not verify the parent directory during rollback ({error}). {effect} The opened directory has device {dev} and inode {ino}."
            );
            if let Some(retained) = retained {
                message.push_str(&format!(
                    " Recovery file {} is in the opened directory.",
                    retained.to_string_lossy(),
                ));
            }
            Replacement::Conflict(message)
        }

        fn file(&self) -> io::Result<Option<File>> {
            match open(self.dir.as_raw_fd(), &self.name, 0) {
                Ok(file) if file.metadata()?.is_file() => Ok(Some(file)),
                Ok(_) => Err(io::Error::other("expected a regular file")),
                Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
                Err(err) => Err(err),
            }
        }

        pub(crate) fn image(&self) -> io::Result<Option<FileImage>> {
            self.file()?.map(read).transpose()
        }

        pub(crate) fn replace(
            &self,
            restore: Option<(&[u8], Option<u32>)>,
            expected: Option<&FileRollbackImage>,
            preserve: impl FnMut(FileImage) -> io::Result<()>,
        ) -> io::Result<Replacement> {
            self.replace_with(restore, expected, preserve, |_| {})
        }

        fn replace_with(
            &self,
            restore: Option<(&[u8], Option<u32>)>,
            expected: Option<&FileRollbackImage>,
            mut preserve: impl FnMut(FileImage) -> io::Result<()>,
            mut on_rename: impl FnMut(RenamePhase),
        ) -> io::Result<Replacement> {
            let matches = match (self.image()?, expected) {
                (Some(image), Some(expected)) => matches_image(&image, expected),
                (None, None) => true,
                _ => false,
            };
            if !matches || restore.is_none() && expected.is_none() {
                return Ok(Replacement::Stale);
            }

            let fd = self.dir.as_raw_fd();
            let tmp = CString::new(format!(".vf-rollback-{}", uuid::Uuid::new_v4().simple()))?;
            let staged = restore.map(|(bytes, mode)| (bytes, mode.unwrap_or(0o600) & 0o777));
            if let Some((bytes, mode)) = staged {
                let mut file = open(fd, &tmp, CREATE_EXCLUSIVE_WRITE)?;
                if let Err(err) = (|| {
                    file.write_all(bytes)?;
                    file.set_permissions(Permissions::from_mode(mode))?;
                    file.sync_all()
                })() {
                    let _ = unlink(fd, &tmp);
                    return Err(err);
                }
            }

            let (from, to, mode) = match (staged, expected) {
                (Some(_), None) => (&tmp, &self.name, Rename::Exclusive),
                (Some(_), Some(_)) => (&tmp, &self.name, Rename::Exchange),
                (None, _) => (&self.name, &tmp, Rename::Exclusive),
            };
            let moved = match self.checked_rename(from, to, mode, &mut on_rename) {
                Ok(moved) => moved,
                Err(change) => {
                    let retained = if change.renamed {
                        expected.is_some()
                    } else {
                        staged.is_some() && unlink(fd, &tmp).is_err()
                    };
                    return Ok(self.parent_conflict(
                        change.error,
                        change.renamed,
                        retained.then_some(&tmp),
                    ));
                }
            };
            if let Err(err) = moved {
                if staged.is_some() {
                    unlink(fd, &tmp)?;
                }
                return match err.kind() {
                    io::ErrorKind::AlreadyExists => Ok(Replacement::Conflict(
                        "file appeared during rollback".to_owned(),
                    )),
                    io::ErrorKind::NotFound => Ok(Replacement::Conflict(
                        "file disappeared during rollback".to_owned(),
                    )),
                    _ if atomic_rename_unsupported(&err) => Ok(Replacement::Conflict(
                        "atomic rename is unavailable on this filesystem".to_owned(),
                    )),
                    _ => Err(err),
                };
            }
            let Some(expected) = expected else {
                return Ok(Replacement::Applied);
            };

            let settled = (|| {
                let displaced = read_retained(fd, &tmp)?;
                if matches_image(&displaced, expected) {
                    if let Err(error) = self.verify_parent() {
                        return Ok(self.parent_conflict(error, true, Some(&tmp)));
                    }
                    unlink(fd, &tmp).map_err(|err| retained_error(&tmp, err))?;
                    return Ok(match self.verify_parent() {
                        Ok(()) => Replacement::Applied,
                        Err(error) => self.parent_conflict(error, true, None),
                    });
                }
                preserve(displaced).map_err(|err| retained_error(&tmp, err))?;

                let changed_again = if let Some((bytes, mode)) = staged {
                    if self
                        .image()
                        .is_ok_and(|image| matches_restore(image.as_ref(), bytes, mode))
                    {
                        match self.checked_rename(
                            &tmp,
                            &self.name,
                            Rename::Exchange,
                            &mut on_rename,
                        ) {
                            Ok(moved) => moved.map_err(|err| retained_error(&tmp, err))?,
                            Err(change) => {
                                return Ok(self.parent_conflict(change.error, true, Some(&tmp)));
                            }
                        }
                        // Check what the second exchange actually displaced.
                        let swapped_back = read_retained(fd, &tmp)?;
                        let changed = !matches_restore(Some(&swapped_back), bytes, mode);
                        if changed {
                            preserve(swapped_back).map_err(|err| retained_error(&tmp, err))?;
                        }
                        changed
                    } else {
                        true
                    }
                } else {
                    let moved = match self.checked_rename(
                        &tmp,
                        &self.name,
                        Rename::Exclusive,
                        &mut on_rename,
                    ) {
                        Ok(moved) => moved,
                        Err(change) => {
                            return Ok(self.parent_conflict(
                                change.error,
                                true,
                                (!change.renamed).then_some(&tmp),
                            ));
                        }
                    };
                    match moved {
                        Ok(()) => {
                            return Ok(Replacement::Conflict(
                                "file changed during rollback".to_owned(),
                            ));
                        }
                        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => true,
                        Err(err) => return Err(retained_error(&tmp, err)),
                    }
                };
                unlink(fd, &tmp).map_err(|err| retained_error(&tmp, err))?;
                let message = if changed_again {
                    "file changed again during rollback"
                } else {
                    "file changed during rollback"
                };
                Ok(Replacement::Conflict(message.to_owned()))
            })();
            Ok(settled.unwrap_or_else(|err: io::Error| Replacement::Conflict(err.to_string())))
        }
    }

    fn matches_image(image: &FileImage, expected: &FileRollbackImage) -> bool {
        expected.mode.is_none_or(|mode| image.mode == Some(mode))
            && assetpack::Hash32::sha3_256(&image.bytes).to_hex() == expected.hash
    }

    fn matches_restore(image: Option<&FileImage>, bytes: &[u8], mode: u32) -> bool {
        image.is_some_and(|image| image.bytes == bytes && image.mode == Some(mode))
    }

    fn retained_error(name: &CStr, err: io::Error) -> io::Error {
        io::Error::other(format!(
            "file retained as {}: {err}",
            name.to_string_lossy()
        ))
    }

    fn read_retained(fd: RawFd, name: &CStr) -> io::Result<FileImage> {
        open(fd, name, 0)
            .and_then(read)
            .map_err(|err| retained_error(name, err))
    }

    enum Rename {
        Exclusive,
        Exchange,
    }

    fn rename(fd: RawFd, from: &CStr, to: &CStr, mode: Rename) -> io::Result<()> {
        #[cfg(target_os = "macos")]
        let flags = match mode {
            Rename::Exclusive => libc::RENAME_EXCL,
            Rename::Exchange => libc::RENAME_SWAP,
        };
        #[cfg(target_os = "linux")]
        let flags = match mode {
            Rename::Exclusive => libc::RENAME_NOREPLACE,
            Rename::Exchange => libc::RENAME_EXCHANGE,
        };

        // SAFETY: Both names are live C strings relative to the same held directory.
        #[cfg(target_os = "macos")]
        let result = unsafe { libc::renameatx_np(fd, from.as_ptr(), fd, to.as_ptr(), flags) };
        // SAFETY: The syscall takes two live directory descriptors, names and the rename flags.
        #[cfg(target_os = "linux")]
        let result = unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                fd,
                from.as_ptr(),
                fd,
                to.as_ptr(),
                flags,
            ) as c_int
        };
        status(result)
    }

    fn atomic_rename_unsupported(err: &io::Error) -> bool {
        matches!(
            err.raw_os_error(),
            Some(libc::ENOTSUP | libc::ENOSYS | libc::EINVAL)
        )
    }

    fn unlink(fd: RawFd, name: &CStr) -> io::Result<()> {
        // SAFETY: The descriptor and name are live. This removes just the directory entry.
        status(unsafe { libc::unlinkat(fd, name.as_ptr(), 0) })
    }

    fn status(code: c_int) -> io::Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(test)]
    mod tests {
        use std::cell::Cell;
        use std::fs;

        use super::*;

        #[test]
        fn rollback_preserves_external_creations_and_replacements() {
            for (initial, restore, second_edit) in [
                (None, Some(&b"rollback"[..]), false),
                (Some(&b"current"[..]), Some(&b"rollback"[..]), false),
                (Some(&b"current"[..]), None, false),
                (Some(&b"current"[..]), Some(&b"rollback"[..]), true),
                (Some(&b"current"[..]), None, true),
            ] {
                let workspace = tempfile::tempdir().unwrap();
                let root = workspace.path().canonicalize().unwrap();
                let path = root.join("file");
                let editor = root.join("editor.tmp");
                if let Some(initial) = initial {
                    fs::write(&path, initial).unwrap();
                }
                let target = Target::open(&root, Path::new("file")).unwrap();
                let expected = target.image().unwrap().map(|image| image.describe());
                let mut preserved = Vec::new();
                let step = Cell::new(0);
                let result = target
                    .replace_with(
                        restore.map(|bytes| (bytes, Some(0o600))),
                        expected.as_ref(),
                        |image| {
                            preserved.push((image.bytes, image.mode));
                            Ok(())
                        },
                        |phase| {
                            if phase != RenamePhase::Before {
                                return;
                            }
                            let edit = match step.get() {
                                0 => Some((&b"editor version"[..], 0o755)),
                                1 if second_edit => Some((&b"newer editor version"[..], 0o640)),
                                _ => None,
                            };
                            step.set(step.get() + 1);
                            if let Some((bytes, mode)) = edit {
                                fs::write(&editor, bytes).unwrap();
                                fs::set_permissions(&editor, Permissions::from_mode(mode)).unwrap();
                                fs::rename(&editor, &path).unwrap();
                            }
                        },
                    )
                    .unwrap();
                if initial.is_none() {
                    assert!(matches!(result, Replacement::Conflict(_)));
                    assert!(preserved.is_empty());
                } else {
                    assert!(matches!(result, Replacement::Conflict(_)));
                    assert_eq!(preserved[0], (b"editor version".to_vec(), Some(0o755)));
                    if second_edit && restore.is_some() {
                        assert_eq!(
                            preserved[1],
                            (b"newer editor version".to_vec(), Some(0o640))
                        );
                    } else {
                        assert_eq!(preserved.len(), 1);
                    }
                }
                let image = target.image().unwrap().unwrap();
                if second_edit && restore.is_none() {
                    assert_eq!(image.bytes, b"newer editor version");
                    assert_eq!(image.mode, Some(0o640));
                } else {
                    assert_eq!(image.bytes, b"editor version");
                    assert_eq!(image.mode, Some(0o755));
                }
                assert_eq!(fs::read_dir(root).unwrap().count(), 1);
            }
        }

        #[test]
        fn rollback_reports_parent_replacement_before_and_after_rename() {
            for phase in [RenamePhase::Before, RenamePhase::After] {
                for (initial, restore) in [
                    (None, Some(&b"rollback"[..])),
                    (Some(&b"current"[..]), Some(&b"rollback"[..])),
                    (Some(&b"current"[..]), None),
                ] {
                    let workspace = tempfile::tempdir().unwrap();
                    let root = workspace.path().canonicalize().unwrap();
                    let parent = root.join("parent");
                    let moved = root.join("moved");
                    fs::create_dir(&parent).unwrap();
                    if let Some(bytes) = initial {
                        fs::write(parent.join("file"), bytes).unwrap();
                    }
                    let target = Target::open(&root, Path::new("parent/file")).unwrap();
                    let expected = target.image().unwrap().map(|image| image.describe());
                    let result = target
                        .replace_with(
                            restore.map(|bytes| (bytes, None)),
                            expected.as_ref(),
                            |_| panic!("parent conflict must leave the displaced entry on disk"),
                            |point| {
                                if point == phase {
                                    fs::rename(&parent, &moved).unwrap();
                                    fs::create_dir(&parent).unwrap();
                                    fs::write(parent.join("file"), b"replacement directory")
                                        .unwrap();
                                }
                            },
                        )
                        .unwrap();
                    let Replacement::Conflict(error) = result else {
                        panic!("parent replacement must report a conflict");
                    };
                    assert!(error.contains("parent directory"));
                    assert_eq!(
                        fs::read(parent.join("file")).unwrap(),
                        b"replacement directory"
                    );
                    let retained: Vec<_> = fs::read_dir(&moved)
                        .unwrap()
                        .map(|entry| entry.unwrap().path())
                        .filter(|path| path.file_name().unwrap() != "file")
                        .collect();
                    match phase {
                        RenamePhase::Before => {
                            assert!(error.contains("did not rename"));
                            assert!(retained.is_empty());
                            assert_eq!(fs::read(moved.join("file")).ok().as_deref(), initial);
                        }
                        RenamePhase::After => {
                            assert!(error.contains("may have changed"));
                            assert_eq!(fs::read(moved.join("file")).ok().as_deref(), restore);
                            if let Some(bytes) = initial {
                                assert_eq!(retained.len(), 1);
                                assert!(
                                    error.contains(
                                        retained[0].file_name().unwrap().to_str().unwrap()
                                    )
                                );
                                assert_eq!(fs::read(&retained[0]).unwrap(), bytes);
                            } else {
                                assert!(retained.is_empty());
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn rollback_leaves_displaced_file_when_preservation_fails() {
            let workspace = tempfile::tempdir().unwrap();
            let root = workspace.path().canonicalize().unwrap();
            let path = root.join("file");
            fs::write(&path, b"current").unwrap();
            let target = Target::open(&root, Path::new("file")).unwrap();
            let expected = target.image().unwrap().unwrap().describe();
            let result = target
                .replace_with(
                    None,
                    Some(&expected),
                    |_| Err(io::Error::other("store failed")),
                    |phase| {
                        if phase != RenamePhase::Before {
                            return;
                        }
                        fs::write(root.join("editor.tmp"), b"editor version").unwrap();
                        fs::rename(root.join("editor.tmp"), &path).unwrap();
                    },
                )
                .unwrap();
            let Replacement::Conflict(error) = result else {
                panic!("expected a conflict with the retained file path");
            };
            let retained = fs::read_dir(root).unwrap().next().unwrap().unwrap();
            assert!(error.contains(retained.file_name().to_str().unwrap()));
            assert_eq!(fs::read(retained.path()).unwrap(), b"editor version");
        }
    }
}

#[cfg(not(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
)))]
mod safe {
    use std::io;
    use std::path::Path;

    use super::{FileImage, FileRollbackImage, Replacement};

    pub(crate) struct Target;

    impl Target {
        pub(crate) fn open(root: &Path, relative: &Path) -> io::Result<Self> {
            Self::open_for_write(root, relative, false)
        }

        pub(crate) fn open_for_write(_: &Path, _: &Path, _: bool) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "descriptor-relative access is unavailable",
            ))
        }

        pub(crate) fn image(&self) -> io::Result<Option<FileImage>> {
            unreachable!("unsupported target cannot be opened")
        }

        pub(crate) fn replace(
            &self,
            _: Option<(&[u8], Option<u32>)>,
            _: Option<&FileRollbackImage>,
            _: impl FnMut(FileImage) -> io::Result<()>,
        ) -> io::Result<Replacement> {
            unreachable!("unsupported target cannot be opened")
        }
    }
}
