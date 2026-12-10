//! Cooperative async-signal-safe SIGINT flag for CLI binaries.

use std::{
    fmt, io,
    sync::atomic::{AtomicBool, Ordering},
};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_sigint(_sig: libc::c_int) {
    INTERRUPTED.store(true, Ordering::Release);
}

/// Install a cooperative SIGINT handler.
///
/// The first SIGINT sets the atomic flag and resets the disposition to
/// `SIG_DFL` via `SA_RESETHAND`, so a second SIGINT terminates immediately.
pub fn install() {
    INTERRUPTED.store(false, Ordering::Release);
    // SAFETY: `handle_sigint` only writes an `AtomicBool`, and `sa` is zeroed before setup.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handle_sigint as *const () as usize;
        sa.sa_flags = libc::SA_RESETHAND;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
    }
}

/// Return true if SIGINT has been observed since [`install`].
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Acquire)
}

/// Return `Err(Interrupted)` if SIGINT has been observed.
pub fn check() -> Result<(), Interrupted> {
    if interrupted() { Err(Interrupted) } else { Ok(()) }
}

/// Error returned when a CLI operation unwinds after SIGINT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interrupted;

impl fmt::Display for Interrupted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("interrupted by SIGINT")
    }
}

impl std::error::Error for Interrupted {}

impl From<Interrupted> for io::Error {
    fn from(_: Interrupted) -> Self {
        io::Error::new(io::ErrorKind::Interrupted, Interrupted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_error_converts_to_io_interrupted() {
        let err: io::Error = Interrupted.into();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        assert_eq!(Interrupted.to_string(), "interrupted by SIGINT");
    }

    #[test]
    fn sigint_handler_sets_flag_and_resets_disposition() {
        let _guard = crate::signal_test_lock().lock().unwrap();
        install();
        assert!(!interrupted());
        // SAFETY: `SIG_DFL` is restored by `SA_RESETHAND` on the first signal.
        unsafe {
            assert_eq!(libc::raise(libc::SIGINT), 0);
        }
        assert!(interrupted());
        assert!(check().is_err());
        INTERRUPTED.store(false, Ordering::Release);
        assert!(!interrupted());
    }
}
