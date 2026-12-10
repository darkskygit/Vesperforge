//! Core OS sandbox. A backend confines each command under a core-owned policy.

use std::fmt;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;

use serde::{Deserialize, Serialize};
use tokio::process::Command;

pub use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};

pub mod linux;
pub mod seatbelt;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxKind {
    Seatbelt,
    LandlockSeccomp,
    Unavailable,
}

#[derive(Debug)]
pub enum SandboxError {
    Unavailable(String),
    PolicyInvalid(String),
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(reason) => write!(f, "sandbox unavailable: {reason}"),
            Self::PolicyInvalid(reason) => write!(f, "invalid sandbox policy: {reason}"),
        }
    }
}

impl std::error::Error for SandboxError {}

#[derive(Debug)]
pub struct SandboxedCommand {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub cwd: PathBuf,
    pub env_clear_keys: Vec<String>,
    pub pre_exec_policy: Option<SandboxPolicy>,
    temp_dir: Option<PathBuf>,
    exact_read: Option<PathBuf>,
}

impl SandboxedCommand {
    fn new(program: &Path, args: &[String], cwd: &Path, env_clear_keys: &[&str]) -> Self {
        Self {
            program: program.to_owned(),
            args: args.to_vec(),
            cwd: cwd.to_owned(),
            env_clear_keys: env_clear_keys.iter().map(|key| (*key).to_owned()).collect(),
            pre_exec_policy: None,
            temp_dir: None,
            exact_read: None,
        }
    }

    pub fn into_command(self) -> Result<Command, SandboxError> {
        let mut cmd = Command::new(self.program);
        cmd.args(self.args)
            .current_dir(self.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(dir) = self.temp_dir {
            cmd.env("TMPDIR", dir);
        }
        for key in self.env_clear_keys {
            cmd.env_remove(key);
        }
        #[cfg(unix)]
        cmd.process_group(0);
        if let Some(policy) = self.pre_exec_policy {
            linux::install(&mut cmd, &policy, self.exact_read.as_deref())?;
        }
        Ok(cmd)
    }
}

pub trait SandboxBackend: Send + Sync {
    fn kind(&self) -> SandboxKind;

    fn prepare(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env_clear_keys: &[&str],
        policy: &SandboxPolicy,
    ) -> Result<SandboxedCommand, SandboxError>;
}

/// Confine a fixed read operation while allowing just one file inside a denied path.
pub(crate) fn prepare_exact_read(
    program: &Path,
    args: &[String],
    cwd: &Path,
    credentials: &[&str],
    policy: &SandboxPolicy,
    target: &Path,
) -> Result<SandboxedCommand, SandboxError> {
    if !target.is_file() || target.canonicalize().ok().as_deref() != Some(target) {
        return Err(SandboxError::PolicyInvalid(
            "read exception must name a canonical file".into(),
        ));
    }
    #[cfg(target_os = "macos")]
    return seatbelt::prepare(program, args, cwd, credentials, policy, Some(target));

    #[cfg(not(target_os = "macos"))]
    {
        let mut command = default_backend().prepare(program, args, cwd, credentials, policy)?;
        if command.pre_exec_policy.is_none() {
            return Err(SandboxError::Unavailable(
                "exact file reads require confinement".into(),
            ));
        }
        command.exact_read = Some(target.to_owned());
        Ok(command)
    }
}

pub fn default_backend() -> Box<dyn SandboxBackend> {
    #[cfg(target_os = "macos")]
    return Box::new(seatbelt::SeatbeltBackend);

    #[cfg(target_os = "linux")]
    return Box::new(linux::LandlockBackend);

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    Box::new(UnsupportedBackend)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
struct UnsupportedBackend;

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
impl SandboxBackend for UnsupportedBackend {
    fn kind(&self) -> SandboxKind {
        SandboxKind::Unavailable
    }

    fn prepare(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env_clear_keys: &[&str],
        policy: &SandboxPolicy,
    ) -> Result<SandboxedCommand, SandboxError> {
        if unrestricted(policy)? {
            return Ok(SandboxedCommand::new(program, args, cwd, env_clear_keys));
        }
        Err(SandboxError::Unavailable(
            "this platform has no sandbox backend".into(),
        ))
    }
}

pub(crate) fn unrestricted(policy: &SandboxPolicy) -> Result<bool, SandboxError> {
    if policy.mode != SandboxMode::DangerFullAccess {
        return Ok(false);
    }
    if !policy.allow_network || !policy.denied_read_paths.is_empty() {
        return Err(SandboxError::PolicyInvalid(
            "danger-full-access conflicts with network or read restrictions".into(),
        ));
    }
    Ok(true)
}

fn checked_path(path: &Path) -> Result<&str, SandboxError> {
    let text = path
        .to_str()
        .ok_or_else(|| SandboxError::PolicyInvalid("sandbox paths must be UTF-8".into()))?;
    if !path.is_absolute() || text.contains(['\0', '\n', '\r']) {
        return Err(SandboxError::PolicyInvalid(
            "sandbox paths must be absolute and free of NUL and line breaks".into(),
        ));
    }
    Ok(text)
}

fn canonical_path(raw: &Path) -> Result<PathBuf, SandboxError> {
    checked_path(raw)?;
    let path = raw
        .canonicalize()
        .map_err(|err| SandboxError::PolicyInvalid(format!("resolve {}: {err}", raw.display())))?;
    checked_path(&path)?;
    Ok(path)
}

fn writable_root(raw: &str) -> Result<PathBuf, SandboxError> {
    let path = canonical_path(Path::new(raw))?;
    if !path.is_dir() {
        return Err(SandboxError::PolicyInvalid(format!(
            "writable root {} must be a directory",
            path.display()
        )));
    }
    Ok(path)
}

pub(crate) fn writable_roots(policy: &SandboxPolicy) -> Result<Vec<PathBuf>, SandboxError> {
    policy
        .workspace_root
        .iter()
        .chain(&policy.additional_writable_roots)
        .map(|path| writable_root(path))
        .collect()
}

pub fn default_denied_read_paths() -> Result<Vec<String>, SandboxError> {
    let Some(home) = std::env::var_os("HOME") else {
        return Ok(Vec::new());
    };
    let home = Path::new(&home);
    checked_path(home)?;
    [".ssh", ".aws", ".gnupg"]
        .into_iter()
        .map(|name| {
            let path = home.join(name);
            checked_path(&path).map(str::to_owned)
        })
        .collect()
}

pub(crate) fn with_default_denials(policy: &SandboxPolicy) -> Result<SandboxPolicy, SandboxError> {
    let mut combined = policy.clone();
    if !unrestricted(policy)? {
        for path in default_denied_read_paths()? {
            if !combined.denied_read_paths.contains(&path) {
                combined.denied_read_paths.push(path);
            }
        }
    }
    Ok(combined)
}

/// Returns the normalized spelling and its canonical equivalent, including a missing suffix.
pub(crate) fn resolve_existing_or_lexical(raw: &Path) -> Result<(PathBuf, PathBuf), SandboxError> {
    checked_path(raw)?;
    let mut lexical = PathBuf::new();
    for part in raw.components() {
        match part {
            Component::ParentDir => {
                return Err(SandboxError::PolicyInvalid(
                    "sandbox paths must not contain parent traversal".into(),
                ));
            }
            part => lexical.push(part),
        }
    }
    let mut base = lexical.as_path();
    loop {
        match base.canonicalize() {
            Ok(mut canonical) => {
                let suffix = lexical.strip_prefix(base).expect("base is an ancestor");
                if !suffix.as_os_str().is_empty() {
                    canonical.push(suffix);
                }
                checked_path(&canonical)?;
                return Ok((lexical, canonical));
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                match std::fs::symlink_metadata(base) {
                    Err(err) if err.kind() == ErrorKind::NotFound => {}
                    _ => {
                        return Err(SandboxError::PolicyInvalid(format!(
                            "cannot resolve sandbox path {}",
                            base.display()
                        )));
                    }
                }
                base = base.parent().ok_or_else(|| {
                    SandboxError::PolicyInvalid("cannot resolve sandbox root".into())
                })?;
            }
            Err(err) => {
                return Err(SandboxError::PolicyInvalid(format!(
                    "resolve {}: {err}",
                    base.display()
                )));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    Unavailable,
    PolicyInvalid,
    RunnerCrashed,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ToolSandbox {
    Denied {
        policy: SandboxPolicy,
        evidence: DenialEvidence,
        access: Option<FileAccess>,
    },
    Failed {
        backend: SandboxKind,
        error: FailureKind,
    },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileAccess {
    Read,
    Write,
}

impl SandboxError {
    pub(crate) fn failure_kind(&self) -> FailureKind {
        match self {
            Self::Unavailable(_) => FailureKind::Unavailable,
            Self::PolicyInvalid(_) => FailureKind::PolicyInvalid,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DenialEvidence {
    pub backend: SandboxKind,
    pub mode: SandboxMode,
    pub denied_op: String,
    pub target_hint: Option<String>,
    pub exit_code: Option<i32>,
    pub stderr_excerpt: String,
}

impl DenialEvidence {
    /// Permission diagnostics from the child are advisory evidence.
    pub fn classify(
        backend: SandboxKind,
        mode: SandboxMode,
        exit_code: Option<i32>,
        stderr: &str,
    ) -> Option<Self> {
        if backend == SandboxKind::Unavailable
            || mode == SandboxMode::DangerFullAccess
            || exit_code.is_none_or(|code| code == 0)
        {
            return None;
        }
        let line = stderr.lines().find(|line| {
            let lower = line.to_ascii_lowercase();
            [
                "permission denied",
                "operation not permitted",
                "read-only file system",
                "erofs",
                "eacces",
                "eperm",
                "sandbox violation",
                "deny(",
            ]
            .iter()
            .any(|hint| lower.contains(hint))
        })?;
        let excerpt: String = line.chars().take(512).collect();
        let lower = excerpt.to_ascii_lowercase();
        let target_hint = excerpt
            .split(['\'', '"'])
            .nth(1)
            .filter(|target| target.starts_with('/'))
            .or_else(|| {
                excerpt
                    .split_once(": ")
                    .and_then(|(_, detail)| detail.rsplit_once(": "))
                    .map(|(target, _)| target)
                    .filter(|target| target.starts_with('/'))
            })
            .map(str::to_owned);
        let denied_op = if target_hint.is_some()
            || ["file-write", "file-read", "read-only file system", "erofs"]
                .iter()
                .any(|hint| lower.contains(hint))
        {
            "filesystem"
        } else if ["network", "socket", "connect"]
            .iter()
            .any(|hint| lower.contains(hint))
        {
            "network"
        } else {
            "unknown"
        };
        Some(Self {
            backend,
            mode,
            denied_op: denied_op.into(),
            target_hint,
            exit_code,
            stderr_excerpt: excerpt,
        })
    }
}
