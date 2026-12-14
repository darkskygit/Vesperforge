//! Helpers shared by the integration tests.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// Writes an executable file through a child process. A file that the test process itself opens
/// for writing stays open in every child that another test thread forks before it execs, and
/// running the file meanwhile fails with `ETXTBSY`. The handle of the child never reaches such a
/// fork.
pub fn write_executable(path: &Path, text: &str, mode: u32) {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "cat > \"$1\" && chmod \"$2\" \"$1\"", "sh"])
        .arg(path)
        .arg(format!("{mode:o}"))
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(text.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success(), "write {}", path.display());
}
