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
}

pub(crate) fn describe(bytes: &[u8], modified_ms: Option<i64>) -> FileRollbackImage {
    let lines = std::str::from_utf8(bytes)
        .ok()
        .filter(|text| !text.contains('\0'))
        .map(|text| text.lines().count() as u64);
    FileRollbackImage {
        hash: assetpack::Hash32::sha3_256(bytes).to_hex(),
        bytes: bytes.len() as u64,
        lines,
        modified_ms,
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
    Ok(FileImage { bytes, modified_ms })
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
    if err.raw_os_error() == Some(safe::ELOOP) {
        return "symlink".to_owned();
    }
    err.to_string()
}

pub(crate) use safe::Target;

#[cfg(any(
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod safe {
    use std::ffi::{CStr, CString, OsStr, c_char, c_int};
    use std::fs::{File, OpenOptions, Permissions};
    use std::io::{self, Write};
    use std::os::fd::{AsRawFd, FromRawFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::path::{Component, Path};

    use super::{FileImage, denied, read};

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    const NOFOLLOW_NONBLOCK_CLOEXEC: c_int = 0o400000 | 0o4000 | 0o2000000;
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    const NOFOLLOW_NONBLOCK_CLOEXEC: c_int = 0o100000 | 0o4000 | 0o2000000;
    #[cfg(target_os = "macos")]
    const NOFOLLOW_NONBLOCK_CLOEXEC: c_int = 0x100 | 0x4 | 0x1000000;

    #[cfg(target_os = "linux")]
    const CREATE_EXCLUSIVE_WRITE: c_int = 0o100 | 0o200 | 1;
    #[cfg(target_os = "macos")]
    const CREATE_EXCLUSIVE_WRITE: c_int = 0x200 | 0x800 | 1;

    #[cfg(target_os = "linux")]
    pub(super) const ELOOP: c_int = 40;
    #[cfg(target_os = "macos")]
    pub(super) const ELOOP: c_int = 62;

    #[cfg(target_os = "linux")]
    type Mode = u32;
    #[cfg(target_os = "macos")]
    type Mode = u16;

    unsafe extern "C" {
        fn openat(dir: c_int, name: *const c_char, flags: c_int, ...) -> c_int;
        fn renameat(
            from_dir: c_int,
            from: *const c_char,
            to_dir: c_int,
            to: *const c_char,
        ) -> c_int;
        fn mkdirat(dir: c_int, name: *const c_char, mode: Mode) -> c_int;
        fn unlinkat(dir: c_int, name: *const c_char, flags: c_int) -> c_int;
    }

    fn open(dir: RawFd, name: &CStr, flags: c_int) -> io::Result<File> {
        // SAFETY: The directory and C string are live. The last argument is the creation mode.
        let fd = unsafe {
            openat(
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

    pub(crate) struct Target {
        dir: File,
        name: CString,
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
            let mut dir = OpenOptions::new()
                .read(true)
                .custom_flags(NOFOLLOW_NONBLOCK_CLOEXEC)
                .open(root)?;
            if !dir.metadata()?.is_dir() {
                return Err(io::Error::other("workspace must be a directory"));
            }
            for part in parent.components() {
                let part = name(part.as_os_str())?;
                let fd = dir.as_raw_fd();
                dir = match open(fd, &part, 0) {
                    Err(err) if create_parents && err.kind() == io::ErrorKind::NotFound => {
                        // SAFETY: The directory and checked basename are live.
                        let made = status(unsafe { mkdirat(fd, part.as_ptr(), 0o777) });
                        if let Err(err) = made
                            && err.kind() != io::ErrorKind::AlreadyExists
                        {
                            return Err(err);
                        }
                        open(fd, &part, 0)?
                    }
                    result => result?,
                };
                if !dir.metadata()?.is_dir() {
                    return Err(io::Error::other("expected a directory"));
                }
            }
            Ok(Self {
                dir,
                name: name(file_name)?,
            })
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

        /// Returns the prior existence, or None when the target changed during review.
        pub(crate) fn replace(
            &self,
            bytes: Option<&[u8]>,
            expected: Option<&str>,
        ) -> io::Result<Option<bool>> {
            let fd = self.dir.as_raw_fd();
            let check = || -> io::Result<Option<bool>> {
                let actual = self.image()?;
                let hash = actual
                    .as_ref()
                    .map(|image| assetpack::Hash32::sha3_256(&image.bytes).to_hex());
                Ok((hash.as_deref() == expected).then_some(actual.is_some()))
            };
            let Some(bytes) = bytes else {
                if check()? != Some(true) {
                    return Ok(None);
                }
                return Ok(self.unlink()?.then_some(true));
            };
            let tmp = CString::new(format!(".vf-rollback-{}", uuid::Uuid::new_v4().simple()))?;
            let mut file = open(fd, &tmp, CREATE_EXCLUSIVE_WRITE)?;
            let result = (|| {
                file.write_all(bytes)?;
                let mode = match self.file()? {
                    Some(current) => current.metadata()?.permissions().mode() & 0o777,
                    None => 0o644,
                };
                file.set_permissions(Permissions::from_mode(mode))?;
                file.sync_all()?;
                let Some(existed) = check()? else {
                    return Ok(None);
                };
                // SAFETY: Both basenames are live and relative to the same held directory.
                status(unsafe { renameat(fd, tmp.as_ptr(), fd, self.name.as_ptr()) })?;
                Ok(Some(existed))
            })();
            if !matches!(result, Ok(Some(_))) {
                // SAFETY: Only this call's exclusive temporary file is removed.
                unsafe { unlinkat(fd, tmp.as_ptr(), 0) };
            }
            result
        }

        fn unlink(&self) -> io::Result<bool> {
            // SAFETY: The directory and basename are live. unlinkat does not follow symlinks.
            match status(unsafe { unlinkat(self.dir.as_raw_fd(), self.name.as_ptr(), 0) }) {
                Ok(()) => Ok(true),
                Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
                Err(err) => Err(err),
            }
        }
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
        use super::Target;
        use std::{fs, path::Path};

        #[test]
        fn unlink_reports_a_target_removed_since_the_file_check() {
            let workspace = tempfile::tempdir().unwrap();
            let root = workspace.path().canonicalize().unwrap();
            let relative = Path::new("added.txt");
            fs::write(root.join(relative), b"before removal").unwrap();
            let target = Target::open(&root, relative).unwrap();
            assert!(target.image().unwrap().is_some());
            fs::remove_file(root.join(relative)).unwrap();
            assert!(!target.unlink().unwrap());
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

    use super::FileImage;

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
            _: Option<&[u8]>,
            _: Option<&str>,
        ) -> io::Result<Option<bool>> {
            unreachable!("unsupported target cannot be opened")
        }
    }
}
