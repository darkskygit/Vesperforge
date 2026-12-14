//! macOS Seatbelt command wrapper and profile builder.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[cfg(target_os = "macos")]
use super::{SandboxBackend, SandboxKind, SandboxedCommand, with_default_denials};
use super::{
    SandboxError, SandboxMode, SandboxPolicy, canonical_path, checked_path,
    resolve_existing_or_lexical, unrestricted, writable_roots,
};

pub fn quote_path(path: &Path) -> Result<String, SandboxError> {
    let text = checked_path(path)?;
    let escaped = text.replace('\\', "\\\\").replace('"', "\\\"");
    Ok(format!("\"{escaped}\""))
}

/// Builds the profile for a confined command. Full access needs no profile.
pub fn profile(policy: &SandboxPolicy) -> Result<Option<String>, SandboxError> {
    Ok(profile_and_temp_dir(policy, None)?.map(|(profile, _)| profile))
}

fn profile_and_temp_dir(
    policy: &SandboxPolicy,
    exact_read: Option<&Path>,
) -> Result<Option<(String, Option<PathBuf>)>, SandboxError> {
    if unrestricted(policy)? {
        return Ok(None);
    }

    let mut profile = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow file-read* file-map-executable process-fork process-exec sysctl-read mach-lookup)\n\
         (deny file-write*)\n",
    );
    let null = canonical_path(Path::new("/dev/null"))?;
    profile.push_str(&format!(
        "(allow file-write* (literal {}))\n",
        quote_path(&null)?
    ));

    let roots = writable_roots(policy)?;
    let mut temp_dir = None;
    if policy.mode == SandboxMode::WorkspaceWrite {
        if policy.workspace_root.is_some() {
            temp_dir = roots.first().cloned();
        }
        for path in &roots {
            profile.push_str(&format!(
                "(allow file-write* (subpath {}))\n",
                quote_path(path)?
            ));
        }
        if let Some(ws) = policy.workspace_root.as_deref()
            && let Ok(canon_ws) = Path::new(ws).canonicalize()
        {
            let dot_git = canon_ws.join(".git");
            if std::fs::symlink_metadata(&dot_git).is_ok_and(|meta| meta.is_dir()) {
                profile.push_str(&format!(
                    "(deny file-write-unlink (literal {}))\n\
                     (deny file-write* (literal {}) (literal {}) (subpath {}) (subpath {}))\n",
                    quote_path(&dot_git)?,
                    quote_path(&dot_git.join("config"))?,
                    quote_path(&dot_git.join("config.lock"))?,
                    quote_path(&dot_git.join("hooks"))?,
                    quote_path(&dot_git.join("info"))?,
                ));
            }
        }
    }

    profile.push_str(if policy.allow_network {
        "(allow network*)\n"
    } else {
        "(deny network*)\n"
    });

    let mut blocked = BTreeSet::new();
    let mut pinned = BTreeSet::new();
    for raw in &policy.denied_read_paths {
        let (lexical, canonical) = resolve_existing_or_lexical(Path::new(raw))?;
        for path in [lexical, canonical] {
            if policy.mode == SandboxMode::WorkspaceWrite {
                for ancestor in path.ancestors().skip(1) {
                    if roots.iter().any(|root| ancestor.starts_with(root)) {
                        pinned.insert(ancestor.to_owned());
                    }
                }
            }
            blocked.insert(path);
        }
    }
    for path in blocked {
        profile.push_str(&format!(
            "(deny file-read* file-write* file-map-executable process-exec (subpath {}))\n",
            quote_path(&path)?
        ));
    }
    if let Some(path) = exact_read {
        profile.push_str(&format!(
            "(allow file-read-data file-read-metadata (literal {}))\n",
            quote_path(path)?
        ));
    }
    for path in pinned {
        profile.push_str(&format!(
            "(deny file-write-unlink (literal {}))\n",
            quote_path(&path)?
        ));
    }
    Ok(Some((profile, temp_dir)))
}

#[cfg(target_os = "macos")]
const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

#[cfg(target_os = "macos")]
pub struct SeatbeltBackend;

#[cfg(target_os = "macos")]
impl SandboxBackend for SeatbeltBackend {
    fn kind(&self) -> SandboxKind {
        SandboxKind::Seatbelt
    }

    fn is_available(&self) -> bool {
        Path::new(SANDBOX_EXEC).is_file()
    }

    fn prepare(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env_clear_keys: &[&str],
        policy: &SandboxPolicy,
    ) -> Result<SandboxedCommand, SandboxError> {
        prepare(program, args, cwd, env_clear_keys, policy, None)
    }
}

#[cfg(target_os = "macos")]
pub(super) fn prepare(
    program: &Path,
    args: &[String],
    cwd: &Path,
    env_clear_keys: &[&str],
    policy: &SandboxPolicy,
    exact_read: Option<&Path>,
) -> Result<SandboxedCommand, SandboxError> {
    let absolute_program = checked_path(program)?;
    let policy = with_default_denials(policy)?;
    let mut command = SandboxedCommand::new(program, args, cwd, env_clear_keys);
    if let Some((profile, temp_dir)) = profile_and_temp_dir(&policy, exact_read)? {
        let runner = Path::new(SANDBOX_EXEC);
        if !runner.is_file() {
            return Err(SandboxError::Unavailable("sandbox-exec is missing".into()));
        }
        let mut wrapped = vec!["-p".into(), profile, "--".into(), absolute_program.into()];
        wrapped.append(&mut command.args);
        command.program = runner.to_owned();
        command.args = wrapped;
        command.temp_dir = temp_dir;
    }
    Ok(command)
}
