use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};

/// An exclusive OS file lock on `proc-<owner>.lock`.
///
/// Each harness process holds the lock named after its own instance id for its whole life. A run
/// row names its owner, so a process that can take the owner's lock knows that owner is gone and
/// may recover its runs. A lock held by a live process is never taken.
pub struct ProcLock {
    path: PathBuf,
    /// `None` when a dead owner left no lock file at all.
    _file: Option<File>,
}

impl ProcLock {
    /// Takes the lock for this process. Fails if another holder has it.
    pub fn acquire(locks_dir: &Path, owner: &str) -> io::Result<Self> {
        match Self::try_take(locks_dir, owner, true)? {
            Some(lock) => Ok(lock),
            None => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("instance lock for {owner} is held by another process"),
            )),
        }
    }

    /// Takes the lock of `owner` when its process is gone. Returns `None` while the owner lives.
    ///
    /// It never creates the file. A process takes its own lock before it writes any run, so a
    /// missing file means the owner is gone. Creating it here could race with a concurrent
    /// `retire` and lock a second inode while the first is still held.
    pub fn claim_dead(locks_dir: &Path, owner: &str) -> io::Result<Option<Self>> {
        Self::try_take(locks_dir, owner, false)
    }

    /// Deletes the lock file of a recovered owner and releases it.
    pub fn retire(self) -> io::Result<()> {
        match fs::remove_file(&self.path) {
            Err(err) if err.kind() != io::ErrorKind::NotFound => Err(err),
            _ => Ok(()),
        }
    }

    fn try_take(locks_dir: &Path, owner: &str, create: bool) -> io::Result<Option<Self>> {
        if owner.is_empty()
            || !owner
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid owner id {owner:?}"),
            ));
        }
        let path = locks_dir.join(format!("proc-{owner}.lock"));
        if create {
            fs::create_dir_all(locks_dir)?;
        }
        let opened = OpenOptions::new()
            .create(create)
            .truncate(false)
            .write(true)
            .open(&path);
        let file = match opened {
            Ok(file) => file,
            Err(err) if !create && err.kind() == io::ErrorKind::NotFound => {
                return Ok(Some(Self { path, _file: None }));
            }
            Err(err) => return Err(err),
        };
        match file.try_lock() {
            Ok(()) => Ok(Some(Self {
                path,
                _file: Some(file),
            })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(err)) => Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ProcLock;

    #[test]
    fn live_lock_is_never_claimed_and_dead_lock_is() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(err) => panic!("tempdir: {err}"),
        };
        let live = match ProcLock::acquire(dir.path(), "live-1") {
            Ok(lock) => lock,
            Err(err) => panic!("acquire: {err}"),
        };
        assert!(matches!(
            ProcLock::claim_dead(dir.path(), "live-1"),
            Ok(None)
        ));
        assert!(ProcLock::acquire(dir.path(), "live-1").is_err());
        drop(live);
        assert!(matches!(
            ProcLock::claim_dead(dir.path(), "live-1"),
            Ok(Some(_))
        ));
        assert!(matches!(
            ProcLock::claim_dead(dir.path(), "never-started"),
            Ok(Some(_))
        ));
        assert!(
            !dir.path().join("proc-never-started.lock").exists(),
            "claiming a dead owner never creates its lock file"
        );
        match ProcLock::claim_dead(dir.path(), "never-started") {
            Ok(Some(lock)) => assert!(lock.retire().is_ok()),
            _ => panic!("missing lock file must count as a dead owner"),
        }
        assert!(ProcLock::claim_dead(dir.path(), "../escape").is_err());
    }
}
