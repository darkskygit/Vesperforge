//! Linux Landlock file rules and seccomp socket filtering.

use tokio::process::Command;

use super::{SandboxError, SandboxPolicy};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SeccompArch {
    X86_64,
    Aarch64,
}

impl SeccompArch {
    pub fn audit_arch(self) -> u32 {
        match self {
            Self::X86_64 => 0xc000_003e,
            Self::Aarch64 => 0xc000_00b7,
        }
    }

    fn socket_syscalls(self) -> (u32, u32) {
        match self {
            Self::X86_64 => (41, 53),
            Self::Aarch64 => (198, 199),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SockFilter {
    pub code: u16,
    pub jt: u8,
    pub jf: u8,
    pub k: u32,
}

/// Blocks direct network socket creation and keeps Unix domain IPC available.
pub fn network_filter(arch: SeccompArch) -> Vec<SockFilter> {
    const LOAD_WORD_ABS: u16 = 0x20;
    const JUMP_EQ: u16 = 0x15;
    const JUMP_GE: u16 = 0x35;
    const RET: u16 = 0x06;

    const NR: u32 = 0;
    const ARCH: u32 = 4;
    const ARG0_LOW: u32 = 16;
    const ARG0_HIGH: u32 = 20;
    const X32_SYSCALL_BIT: u32 = 0x4000_0000;
    const IO_URING_SETUP: u32 = 425;
    const AF_UNIX: u32 = 1;

    const KILL_PROCESS: u32 = 0x8000_0000;
    const ALLOW: u32 = 0x7fff_0000;
    const ERRNO_EACCES: u32 = 0x0005_000d;

    let stmt = |code, k| SockFilter {
        code,
        jt: 0,
        jf: 0,
        k,
    };
    let jump = |code, k, jt, jf| SockFilter { code, jt, jf, k };
    let (socket, socketpair) = arch.socket_syscalls();
    vec![
        stmt(LOAD_WORD_ABS, ARCH),
        jump(JUMP_EQ, arch.audit_arch(), 1, 0),
        stmt(RET, KILL_PROCESS),
        stmt(LOAD_WORD_ABS, NR),
        jump(JUMP_GE, X32_SYSCALL_BIT, 0, 1),
        stmt(RET, KILL_PROCESS),
        jump(JUMP_EQ, IO_URING_SETUP, 6, 0),
        jump(JUMP_EQ, socket, 1, 0),
        jump(JUMP_EQ, socketpair, 0, 5),
        stmt(LOAD_WORD_ABS, ARG0_HIGH),
        jump(JUMP_EQ, 0, 0, 2),
        stmt(LOAD_WORD_ABS, ARG0_LOW),
        jump(JUMP_EQ, AF_UNIX, 1, 0),
        stmt(RET, ERRNO_EACCES),
        stmt(RET, ALLOW),
    ]
}

#[cfg(target_os = "linux")]
pub struct LandlockBackend;

#[cfg(target_os = "linux")]
impl super::SandboxBackend for LandlockBackend {
    fn kind(&self) -> super::SandboxKind {
        super::SandboxKind::LandlockSeccomp
    }

    /// Landlock ABI 3 is the first that stops truncation outside writable roots. The kernel
    /// does not change under a running process, so one probe answers for its life.
    fn is_available(&self) -> bool {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAILABLE.get_or_init(|| probe_landlock_abi().is_ok_and(|abi| abi >= 3))
    }

    fn prepare(
        &self,
        program: &std::path::Path,
        args: &[String],
        cwd: &std::path::Path,
        env_clear_keys: &[&str],
        policy: &SandboxPolicy,
    ) -> Result<super::SandboxedCommand, SandboxError> {
        super::checked_path(program)?;
        let policy = super::with_default_denials(policy)?;
        let mut command = super::SandboxedCommand::new(program, args, cwd, env_clear_keys);
        if policy.mode != super::SandboxMode::DangerFullAccess {
            command.pre_exec_policy = Some(policy);
        }
        Ok(command)
    }
}

#[cfg(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod native {
    use std::collections::BTreeSet;
    use std::ffi::{c_int, c_long, c_ulong, c_void};
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::mem::size_of;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::{Path, PathBuf};
    use std::ptr;

    use super::{Command, SandboxError, SandboxPolicy, SeccompArch, SockFilter, network_filter};
    use crate::sandbox::{
        SandboxMode, canonical_path, resolve_existing_or_lexical, writable_roots,
    };

    const SYS_CREATE_RULESET: c_long = 444;
    const SYS_ADD_RULE: c_long = 445;
    const SYS_RESTRICT_SELF: c_long = 446;

    const CREATE_RULESET_VERSION: c_int = 1;
    const RULE_PATH_BENEATH: c_int = 1;
    const PR_SET_NO_NEW_PRIVS: c_int = 38;
    const PR_SET_SECCOMP: c_int = 22;
    const SECCOMP_MODE_FILTER: c_ulong = 2;

    const EXECUTE: u64 = 1 << 0;
    const WRITE_FILE: u64 = 1 << 1;
    const READ_FILE: u64 = 1 << 2;
    const READ_DIR: u64 = 1 << 3;
    const REFER: u64 = 1 << 13;
    const TRUNCATE: u64 = 1 << 14;
    const IOCTL_DEV: u64 = 1 << 15;
    const FS_ABI_V1: u64 = (1 << 13) - 1;

    const O_PATH: c_int = 1 << 21;
    #[cfg(target_arch = "x86_64")]
    const O_NOFOLLOW: c_int = 1 << 17;
    #[cfg(target_arch = "aarch64")]
    const O_NOFOLLOW: c_int = 1 << 15;

    #[repr(C, packed)]
    struct PathBeneathAttr {
        allowed_access: u64,
        parent_fd: c_int,
    }

    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const SockFilter,
    }

    unsafe extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
        fn prctl(option: c_int, ...) -> c_int;
    }

    pub fn probe_landlock_abi() -> Result<u32, SandboxError> {
        // SAFETY: A version query takes a null attribute pointer and a zero size.
        let abi = unsafe {
            syscall(
                SYS_CREATE_RULESET,
                ptr::null::<c_void>(),
                0 as c_ulong,
                CREATE_RULESET_VERSION as c_ulong,
            )
        };
        if abi < 1 {
            return Err(unavailable(
                "probe Landlock ABI",
                io::Error::last_os_error(),
            ));
        }
        Ok(abi as u32)
    }

    fn unavailable(action: &str, err: io::Error) -> SandboxError {
        SandboxError::Unavailable(format!("{action}: {err}"))
    }

    fn open_rule_path(path: &Path) -> io::Result<File> {
        // O_PATH pins the rule to an inode without granting data access. OpenOptions adds CLOEXEC.
        let parent = OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH | O_NOFOLLOW)
            .open(path)?;
        if parent.metadata()?.is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "path changed to a symlink",
            ));
        }
        Ok(parent)
    }

    fn add_rule(
        ruleset: &OwnedFd,
        path: &Path,
        parent: &File,
        access: u64,
    ) -> Result<(), SandboxError> {
        let attr = PathBeneathAttr {
            allowed_access: access,
            parent_fd: parent.as_raw_fd(),
        };
        // SAFETY: Both descriptors are live and attr matches the kernel's packed path rule.
        let result = unsafe {
            syscall(
                SYS_ADD_RULE,
                ruleset.as_raw_fd() as c_long,
                RULE_PATH_BENEATH as c_long,
                &raw const attr,
                0 as c_ulong,
            )
        };
        if result < 0 {
            return Err(unavailable(
                &format!("add Landlock rule for {}", path.display()),
                io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    fn read_exclusions(
        policy: &SandboxPolicy,
        roots: &[PathBuf],
    ) -> Result<BTreeSet<PathBuf>, SandboxError> {
        let mut denied = BTreeSet::new();
        for raw in &policy.denied_read_paths {
            let (lexical, canonical) = resolve_existing_or_lexical(Path::new(raw))?;
            if roots.iter().any(|root| {
                [&lexical, &canonical]
                    .into_iter()
                    .any(|path| root.starts_with(path) || path.starts_with(root))
            }) {
                return Err(SandboxError::PolicyInvalid(format!(
                    "Landlock read exclusion overlaps a writable root: {}",
                    lexical.display()
                )));
            }
            match canonical.try_exists() {
                Ok(true) => {
                    denied.insert(canonical);
                }
                Ok(false) => {}
                Err(err) => {
                    return Err(unavailable(
                        &format!("inspect {}", canonical.display()),
                        err,
                    ));
                }
            }
        }
        Ok(denied)
    }

    fn unavailable_entry(err: &io::Error) -> bool {
        matches!(
            err.kind(),
            io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
        )
    }

    fn allow_read(
        ruleset: &OwnedFd,
        path: &Path,
        is_dir: bool,
        denied: &BTreeSet<PathBuf>,
    ) -> Result<(), SandboxError> {
        if denied.contains(path) {
            return Ok(());
        }
        if is_dir && denied.iter().any(|excluded| excluded.starts_with(path)) {
            // Ancestors of an exclusion get no recursive grant. VFS can still traverse them.
            let entries = match std::fs::read_dir(path) {
                Ok(entries) => entries,
                Err(err) if err.kind() == io::ErrorKind::PermissionDenied => {
                    // Searchable ancestors may not be listable. Follow the exclusions we know.
                    let children: BTreeSet<_> = denied
                        .iter()
                        .filter_map(|excluded| {
                            excluded.strip_prefix(path).ok()?.components().next()
                        })
                        .collect();
                    for child in children {
                        allow_read(ruleset, &path.join(child), true, denied)?;
                    }
                    return Ok(());
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(err) => {
                    return Err(unavailable(
                        &format!("open Landlock directory {}", path.display()),
                        err,
                    ));
                }
            };
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(err) if unavailable_entry(&err) => continue,
                    Err(err) => return Err(unavailable("iterate Landlock directory", err)),
                };
                let ty = match entry.file_type() {
                    Ok(ty) => ty,
                    Err(err) if unavailable_entry(&err) => continue,
                    Err(err) => return Err(unavailable("inspect Landlock entry", err)),
                };
                if !ty.is_symlink() {
                    allow_read(ruleset, &entry.path(), ty.is_dir(), denied)?;
                }
            }
            return Ok(());
        }

        let read = EXECUTE | READ_FILE | if is_dir { READ_DIR } else { 0 };
        // An optional entry can disappear or become inaccessible. Skipping it grants no access.
        let parent = match open_rule_path(path) {
            Ok(parent) => parent,
            Err(err) if unavailable_entry(&err) => return Ok(()),
            Err(err) => {
                return Err(unavailable(
                    &format!("open Landlock path {}", path.display()),
                    err,
                ));
            }
        };
        add_rule(ruleset, path, &parent, read)
    }

    fn add_required_rule(ruleset: &OwnedFd, path: &Path, access: u64) -> Result<(), SandboxError> {
        let parent = open_rule_path(path)
            .map_err(|err| unavailable(&format!("open Landlock path {}", path.display()), err))?;
        add_rule(ruleset, path, &parent, access)
    }

    fn build_ruleset(
        policy: &SandboxPolicy,
        roots: &[PathBuf],
        exact_read: Option<&Path>,
    ) -> Result<OwnedFd, SandboxError> {
        let denied = read_exclusions(policy, roots)?;
        let abi = probe_landlock_abi()?;
        // Earlier versions cannot stop truncation of files outside writable roots.
        if abi < 3 {
            return Err(SandboxError::Unavailable(format!(
                "Landlock ABI {abi} cannot enforce file truncation restrictions (requires ABI 3)"
            )));
        }
        let mut handled = FS_ABI_V1 | REFER | TRUNCATE;
        if abi >= 5 {
            handled |= IOCTL_DEV;
        }
        // SAFETY: The first field of landlock_ruleset_attr is a u64 filesystem rights mask.
        // Its size tells the kernel to leave the later fields zero.
        let fd = unsafe {
            syscall(
                SYS_CREATE_RULESET,
                &raw const handled,
                size_of::<u64>() as c_ulong,
                0 as c_ulong,
            )
        };
        if fd < 0 {
            return Err(unavailable(
                "create Landlock ruleset",
                io::Error::last_os_error(),
            ));
        }
        // SAFETY: The syscall returned a new close-on-exec descriptor.
        let ruleset = unsafe { OwnedFd::from_raw_fd(fd as c_int) };

        allow_read(&ruleset, Path::new("/"), true, &denied)?;
        if let Some(path) = exact_read {
            add_required_rule(&ruleset, path, READ_FILE)?;
        }
        let null = canonical_path(Path::new("/dev/null"))?;
        add_required_rule(&ruleset, &null, WRITE_FILE | TRUNCATE)?;
        if policy.mode == SandboxMode::WorkspaceWrite {
            let writable = handled & !IOCTL_DEV;
            for path in roots {
                add_required_rule(&ruleset, path, writable)?;
            }
        }
        Ok(ruleset)
    }

    pub(crate) fn install(
        cmd: &mut Command,
        policy: &SandboxPolicy,
        exact_read: Option<&Path>,
    ) -> Result<(), SandboxError> {
        let mut roots = writable_roots(policy)?;
        if policy.mode != SandboxMode::WorkspaceWrite {
            roots.clear();
        }
        let ruleset = build_ruleset(policy, &roots, exact_read)?;
        if let Some(root) = roots.first().filter(|_| policy.workspace_root.is_some()) {
            cmd.env("TMPDIR", root);
        }
        let filter = if policy.allow_network {
            Vec::new()
        } else {
            #[cfg(target_arch = "x86_64")]
            let arch = SeccompArch::X86_64;
            #[cfg(target_arch = "aarch64")]
            let arch = SeccompArch::Aarch64;
            network_filter(arch)
        };

        // SAFETY: All allocation and path operations finished in the parent. In the child, the
        // closure uses live inherited data and only makes syscalls or returns a raw OS error.
        unsafe {
            cmd.pre_exec(move || {
                if prctl(
                    PR_SET_NO_NEW_PRIVS,
                    1 as c_ulong,
                    0 as c_ulong,
                    0 as c_ulong,
                    0 as c_ulong,
                ) < 0
                {
                    return Err(io::Error::last_os_error());
                }
                if syscall(
                    SYS_RESTRICT_SELF,
                    ruleset.as_raw_fd() as c_long,
                    0 as c_ulong,
                ) < 0
                {
                    return Err(io::Error::last_os_error());
                }
                if !filter.is_empty() {
                    let prog = SockFprog {
                        len: filter.len() as u16,
                        filter: filter.as_ptr(),
                    };
                    if prctl(
                        PR_SET_SECCOMP,
                        SECCOMP_MODE_FILTER,
                        &raw const prog,
                        0 as c_ulong,
                        0 as c_ulong,
                    ) < 0
                    {
                        return Err(io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
        Ok(())
    }
}

#[cfg(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) use native::install;
#[cfg(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use native::probe_landlock_abi;

#[cfg(not(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
pub fn probe_landlock_abi() -> Result<u32, SandboxError> {
    Err(SandboxError::Unavailable(
        "Landlock requires Linux on x86_64 or little-endian aarch64".into(),
    ))
}

#[cfg(not(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
pub(super) fn install(
    _cmd: &mut Command,
    _policy: &SandboxPolicy,
    _exact_read: Option<&std::path::Path>,
) -> Result<(), SandboxError> {
    probe_landlock_abi().map(|_| ())
}
