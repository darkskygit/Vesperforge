use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

const HANDOFF: &str = "protocol-handoff.lock";

/// First bytes of the lock file of a process that speaks the current write protocol
/// (`db::WRITE_LOCK_PROTOCOL`). The first build leaves its lock file empty. A later build that
/// marks its lock with another protocol treats every other mark as an older build, so a process
/// on either side refuses to start while the other lives.
fn protocol_mark() -> Vec<u8> {
    format!("v{}\n", super::db::WRITE_LOCK_PROTOCOL).into_bytes()
}

/// An exclusive OS file lock on `proc-<owner>.lock`.
///
/// Each harness process holds the lock named after its own instance id for its whole life. A run
/// row names its owner, so a process that can take the owner's lock knows that owner is gone and
/// may recover its runs. A lock held by a live process is never taken.
pub struct ProcLock {
    path: PathBuf,
    /// `None` when a dead owner left no lock file at all.
    file: Option<File>,
}

/// Releases the lock explicitly. A child that another thread forks keeps a copy of the open file
/// until it execs, and closing this handle alone would leave the lock held through that copy.
impl Drop for ProcLock {
    fn drop(&mut self) {
        if let Some(file) = &self.file {
            let _ = file.unlock();
        }
    }
}

impl ProcLock {
    /// Takes the lock for this process. Fails if another holder has it, or if a live process of
    /// an older build holds a lock in `locks_dir`.
    ///
    /// An older build takes file write locks under other keys and does not know the member rules,
    /// so the two cannot share a data directory. The protocol mark is written and the other
    /// holders are checked under the handoff lock, so two current processes that start together
    /// always see each other's mark.
    pub fn acquire(locks_dir: &Path, owner: &str) -> io::Result<Self> {
        let _handoff = handoff(locks_dir)?;
        let Some(mut lock) = Self::try_take(locks_dir, owner, true)? else {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("instance lock for {owner} is held by another process"),
            ));
        };
        let checked = lock
            .mark()
            .and_then(|()| reject_legacy_holders(locks_dir, &lock.path));
        if let Err(err) = checked {
            let _ = fs::remove_file(&lock.path);
            return Err(err);
        }
        Ok(lock)
    }

    /// Takes the lock of `owner` when its process is gone. Returns `None` while the owner lives.
    ///
    /// It never creates the file. A process takes its own lock before it writes any run, so a
    /// missing file means the owner is gone. Creating it here could race with a concurrent
    /// `retire` and lock a second inode while the first is still held.
    ///
    /// A claimed lock carries the protocol mark while it is held, so a starting process never
    /// mistakes a recovery in progress for a live process of an older build.
    pub fn claim_dead(locks_dir: &Path, owner: &str) -> io::Result<Option<Self>> {
        let _handoff = handoff(locks_dir)?;
        let mut claimed = Self::try_take(locks_dir, owner, false)?;
        if let Some(lock) = &mut claimed {
            lock.mark()?;
        }
        Ok(claimed)
    }

    fn mark(&mut self) -> io::Result<()> {
        let Some(file) = &mut self.file else {
            return Ok(());
        };
        file.set_len(0)?;
        file.write_all(&protocol_mark())?;
        file.flush()
    }

    /// Checks again, under the handoff lock, that no live process of an older build holds a lock
    /// beside this one. An older build never takes the handoff lock, so it can start after
    /// `acquire` returns. The schema calls this inside the transaction that installs the
    /// protocol triggers, so such a process either shows up here or meets the triggers.
    pub fn reject_legacy_peers(&self) -> io::Result<()> {
        let locks_dir = self
            .path
            .parent()
            .ok_or_else(|| io::Error::other("instance lock has no directory"))?;
        let _handoff = handoff(locks_dir)?;
        reject_legacy_holders(locks_dir, &self.path)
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
                return Ok(Some(Self { path, file: None }));
            }
            Err(err) => return Err(err),
        };
        match file.try_lock() {
            Ok(()) => Ok(Some(Self {
                path,
                file: Some(file),
            })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(err)) => Err(err),
        }
    }
}

/// Waits for a shared or exclusive OS lock. Dropping the future abandons the result.
/// A blocking lock already in progress is released as soon as it can be acquired.
pub(crate) async fn wait_for_lock(path: PathBuf, shared: bool) -> io::Result<FileLock> {
    let file = tokio::task::spawn_blocking(move || open_lock_file(&path))
        .await
        .map_err(io::Error::other)??;
    if take_lock(&file, shared)? {
        return Ok(FileLock(file));
    }

    // The holder may need Tokio's blocking pool for file I/O before it can unlock.
    let (send, receive) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("vf-file-lock".to_owned())
        .spawn(move || {
            if send.is_closed() {
                return;
            }
            let result = loop {
                let acquired = if shared { file.lock_shared() } else { file.lock() };
                match acquired {
                    Ok(()) => break Ok(FileLock(file)),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    Err(err) => break Err(err),
                }
            };
            let _ = send.send(result);
        })?;
    receive.await.map_err(io::Error::other)?
}

/// Takes an OS lock on `path` without waiting. Returns `None` while another holder keeps it.
pub(crate) fn try_lock_file(path: &Path, shared: bool) -> io::Result<Option<FileLock>> {
    let file = open_lock_file(path)?;
    Ok(take_lock(&file, shared)?.then(|| FileLock(file)))
}

fn open_lock_file(path: &Path) -> io::Result<File> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
}

/// Tries to lock `file` without waiting. Returns `false` while another holder keeps it.
fn take_lock(file: &File, shared: bool) -> io::Result<bool> {
    loop {
        let taken = if shared { file.try_lock_shared() } else { file.try_lock() };
        match taken {
            Ok(()) => return Ok(true),
            Err(TryLockError::WouldBlock) => return Ok(false),
            Err(TryLockError::Error(err)) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(TryLockError::Error(err)) => return Err(err),
        }
    }
}

/// An OS file lock, held until it is dropped. Dropping releases it explicitly, since a child that
/// another thread forks keeps a copy of the open file until it execs, and closing this handle
/// alone would leave the lock held through that copy.
pub(crate) struct FileLock(File);

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

fn handoff(locks_dir: &Path) -> io::Result<FileLock> {
    fs::create_dir_all(locks_dir)?;
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(locks_dir.join(HANDOFF))?;
    file.lock()?;
    Ok(FileLock(file))
}

/// Fails when a live process holds a `proc-*.lock` without the current protocol mark.
fn reject_legacy_holders(locks_dir: &Path, own: &Path) -> io::Result<()> {
    let mark = protocol_mark();
    for entry in fs::read_dir(locks_dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if path == own || !name.starts_with("proc-") || !name.ends_with(".lock") {
            continue;
        }
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        match file.try_lock_shared() {
            // Nobody holds it.
            Ok(()) => {
                let _ = file.unlock();
                continue;
            }
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(err)) => return Err(err),
        }
        let mut head = Vec::with_capacity(mark.len());
        file.take(mark.len() as u64).read_to_end(&mut head)?;
        if head != mark {
            return Err(io::Error::other(format!(
                "a running process of an older build holds {name}. Stop it before starting this build on the same data directory"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ProcLock;

    #[tokio::test]
    async fn blocking_lock_waits_and_drop_unlocks_inherited_handles() {
        use std::future::{Future, poll_fn};
        use std::task::Poll;

        use super::{try_lock_file, wait_for_lock};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("write.lock");
        let guard = try_lock_file(&path, false).unwrap().unwrap();
        let inherited_handle = guard.0.try_clone().unwrap();
        let mut next = std::pin::pin!(wait_for_lock(path.clone(), true));
        poll_fn(|cx| {
            assert!(next.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        }).await;
        drop(guard);
        let shared = next.await.unwrap();
        assert!(try_lock_file(&path, true).unwrap().is_some());
        assert!(try_lock_file(&path, false).unwrap().is_none());
        drop(shared);
        assert!(try_lock_file(&path, false).unwrap().is_some());
        drop(inherited_handle);
    }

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

    #[test]
    fn live_older_lock_blocks_start_and_current_marks_coexist() {
        let dir = tempfile::tempdir().unwrap_or_else(|err| panic!("tempdir: {err}"));
        let legacy_path = dir.path().join("proc-legacy.lock");
        for older in [&b""[..], b"v2\n", b"v3\n"] {
            std::fs::write(&legacy_path, older).unwrap_or_else(|err| panic!("write: {err}"));
            let legacy =
                std::fs::File::open(&legacy_path).unwrap_or_else(|err| panic!("open: {err}"));
            legacy.lock().unwrap_or_else(|err| panic!("lock: {err}"));
            let refused = ProcLock::acquire(dir.path(), "current-1").err();
            assert!(refused.is_some_and(|err| err.to_string().contains("older build")));
            assert!(!dir.path().join("proc-current-1.lock").exists());
            // The older process exits. A child forked meanwhile keeps the open file, so only an
            // explicit unlock stands for that exit here.
            legacy
                .unlock()
                .unwrap_or_else(|err| panic!("unlock: {err}"));
        }
        let first =
            ProcLock::acquire(dir.path(), "current-1").unwrap_or_else(|err| panic!("{err}"));
        let second =
            ProcLock::acquire(dir.path(), "current-2").unwrap_or_else(|err| panic!("{err}"));
        let mark = std::fs::read(dir.path().join("proc-current-2.lock")).unwrap_or_default();
        assert_eq!(mark, format!("v{}\n", crate::kernel::db::WRITE_LOCK_PROTOCOL).into_bytes());
        let claimed =
            ProcLock::claim_dead(dir.path(), "legacy").unwrap_or_else(|err| panic!("{err}"));
        assert!(
            claimed.is_some(),
            "an unheld legacy lock belongs to a dead owner"
        );
        assert!(ProcLock::acquire(dir.path(), "current-3").is_ok());
        drop((first, second, claimed));
    }
}
