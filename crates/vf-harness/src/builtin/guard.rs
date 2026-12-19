use std::path::{Path, PathBuf};

use serde_json::Value;
use vf_harness_proto::events::{SessionRuleKind, SessionRuleView};
use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};
use vf_harness_proto::tree::ExecClass;

use super::job_tools::{JOB_START, JOB_STOP, JOB_WAIT};
use super::session::{SESSION_ARCHIVE, SESSION_SEND};
use crate::ext::{GuardInput, Origin, ToolDecision, ToolGuard, Verdict};
use crate::kernel::memory::MEMORY_WRITE;

/// Approval mode of a fine-grained session. The launch flag sets the default. A person can switch
/// one session through the host API. A model or tool payload never can.
pub use vf_harness_proto::plan::PermissionMode;

/// Core vote on every call. It never relaxes another guard because votes merge strictest first.
///
/// A fine-grained session votes by its own approval mode, or the launch `mode` when a person never
/// switched it. Plan mode allows reads and the core shell, which then runs under a read-only
/// sandbox, and denies every other side effect. Sandbox auto allows the core calls the OS
/// sandbox confines and asks for the rest, and asks for every side effect without a sandbox. A team run votes by its preset instead:
/// the run never waits for a person, so every call its sandbox can confine runs, and a file
/// write in a read-only preset is denied as its sandbox would refuse it.
pub struct CoreGuard {
    pub mode: PermissionMode,
}

impl CoreGuard {
    pub fn new(mode: PermissionMode) -> Self {
        Self { mode }
    }
}

pub(crate) const TEAM_DEVICE_DENIAL: &str = "a team run cannot control devices";

impl ToolGuard for CoreGuard {
    fn verdict(&self, input: &GuardInput<'_>) -> Result<Option<Verdict>, String> {
        let reason = if input.preset.is_some() && input.actuate_reason.is_some() {
            TEAM_DEVICE_DENIAL.to_owned()
        } else {
            String::new()
        };
        self.decide(input).map(|decision| Some(Verdict { decision, reason }))
    }

    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        let mode = input.approval.unwrap_or(self.mode);
        if let Some(reason) = input.actuate_reason {
            return Ok(match (input.preset, mode) {
                (Some(_), _) => ToolDecision::Deny,
                (_, PermissionMode::Plan) => ToolDecision::Deny,
                (_, PermissionMode::FullAccess) if reason.is_none() => ToolDecision::Allow,
                _ => ToolDecision::AskHuman,
            });
        }
        Ok(match (input.class, input.preset, mode) {
            (_, Some(preset), _) if preset.access == SandboxMode::ReadOnly
                && input.origin == Origin::Project && matches!(input.class, ExecClass::Plugin | ExecClass::Shell) => ToolDecision::Deny,
            (ExecClass::Read, ..) => ToolDecision::Allow,
            (ExecClass::FsWrite, Some(_), _)
                if input.origin == Origin::Core && input.tool == MEMORY_WRITE =>
            {
                ToolDecision::Deny
            }
            (ExecClass::FsWrite, Some(preset), _) if preset.access == SandboxMode::ReadOnly => {
                ToolDecision::Deny
            }
            (ExecClass::Plugin, Some(preset), _)
                if preset.access == SandboxMode::ReadOnly
                    && input.origin == Origin::Core
                    && matches!(input.tool, SESSION_SEND | SESSION_ARCHIVE) =>
            {
                ToolDecision::Deny
            }
            (ExecClass::Mcp, Some(preset), _) if preset != crate::sandbox::RunPolicy::HOST => {
                ToolDecision::Deny
            }
            (_, Some(_), _) | (_, None, PermissionMode::FullAccess) => ToolDecision::Allow,
            (ExecClass::Shell, None, PermissionMode::Plan) if input.tool == "bash" => {
                ToolDecision::Allow
            }
            (_, None, PermissionMode::Plan) => ToolDecision::Deny,
            (_, None, PermissionMode::SandboxAuto)
                if input.sandbox_available && sandbox_confines(input) =>
            {
                ToolDecision::Allow
            }
            (ExecClass::Shell, None, PermissionMode::Ask | PermissionMode::SandboxAuto)
                if input.origin == Origin::Core && matches!(input.tool, JOB_WAIT | JOB_STOP) =>
            {
                ToolDecision::Allow
            }
            (_, None, PermissionMode::Ask | PermissionMode::SandboxAuto) => ToolDecision::AskHuman,
        })
    }
}

/// Whether sandbox auto runs `input` without asking: the core shell and its jobs, which the
/// OS sandbox confines, and a core edit or write of a workspace file outside every control
/// directory.
fn sandbox_confines(input: &GuardInput<'_>) -> bool {
    input.origin == Origin::Core
        && match (input.class, input.tool) {
            (ExecClass::Shell, "bash" | JOB_START | JOB_WAIT | JOB_STOP) => true,
            (ExecClass::FsWrite, "edit" | "write") => {
                let path = input.args.get("path").and_then(Value::as_str);
                let root = input.workspace.canonicalize().ok();
                root.zip(path)
                    .is_some_and(|(root, path)| workspace_file(&root, path).is_some())
            }
            _ => false,
        }
}

/// The real path of `raw` when it names a file under `root`, a canonical workspace, outside
/// every control directory both as written and as resolved.
fn workspace_file(root: &Path, raw: &str) -> Option<PathBuf> {
    let lexical = super::tools::resolve(root, raw).ok()?;
    let target = real_path(&lexical)?;
    let rel = target.strip_prefix(root).ok()?;
    (!has_control_path(rel) && !has_control_path(lexical.strip_prefix(root).ok()?))
        .then_some(target)
}

/// Program and subcommand of a plain shell command, the unit a person can allow for the rest of
/// one session.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SafeCommandKey {
    pub program: String,
    pub subcommand: Option<String>,
}

/// Programs whose arguments can name other code to run: shells, interpreters, wrappers that run
/// another program, and tools with an exec or script option. Allowing one by its subcommand
/// would allow any code, so a command that starts with one is never remembered. A version suffix
/// such as `python3.12` and letter case do not matter.
const NEVER_REMEMBERED: &[&str] = &[
    // Shells and evaluators.
    "sh", "bash", "zsh", "dash", "ksh", "mksh", "fish", "csh", "tcsh", "pwsh", "powershell",
    "eval", "exec", "source", "command", "builtin",
    // Wrappers that run the rest of their arguments.
    "env", "xargs", "nohup", "nice", "ionice", "timeout", "time", "stdbuf", "chroot", "sudo",
    "doas", "su", "runuser", "setsid", "watch", "parallel", "script", "unbuffer", "flock",
    "strace", "ltrace", "gdb", "lldb", "valgrind", "sandbox-exec", "open", "osascript",
    "ssh", "busybox",
    // Interpreters that run code from an argument.
    "python", "pypy", "node", "nodejs", "deno", "bun", "perl", "ruby", "irb", "php", "lua",
    "luajit", "tclsh", "wish", "rscript", "julia", "erl", "escript", "elixir", "iex", "ghci",
    "runghc", "jshell", "groovy", "scala", "kotlin", "swift", "dotnet",
    // Tools with an exec, command or script option.
    "find", "fd", "awk", "gawk", "mawk", "nawk", "sed", "gsed", "vim", "vi", "nvim", "emacs",
    "ed", "ex", "less", "more", "man", "tar", "rsync", "zip", "git-shell",
    // Tools whose first argument is a target, not a subcommand, so one approval would cover
    // every target.
    "rm", "rmdir", "unlink", "shred", "mv", "cp", "ln", "chmod", "chown", "chgrp", "dd",
    "truncate", "kill", "pkill", "killall",
    // Package runners, build drivers and terminal multiplexers that run what they are given.
    "npx", "pnpx", "bunx", "uv", "uvx", "pipx", "tsx", "ts-node", "cmake", "ctest", "tmux",
    "screen", "expect", "crontab", "launchctl", "systemctl",
];

/// Subcommands of package managers that fetch or run an arbitrary package.
const NEVER_REMEMBERED_SUBCOMMANDS: &[(&str, &[&str])] = &[
    ("npm", &["exec", "x", "explore"]),
    ("pnpm", &["exec", "dlx"]),
    ("yarn", &["exec", "dlx"]),
    ("bun", &["x"]),
];

/// Characters that make a shell do more than run one program with literal arguments:
/// separators, pipes, substitution, redirection, globbing, expansion, quoting, escapes and
/// comments.
const SHELL_SYNTAX: &[char] = &[
    ';', '|', '&', '$', '`', '(', ')', '<', '>', '*', '?', '[', ']', '{', '}', '~', '\\', '\'',
    '"', '#', '!', '=', '%', '^',
];

/// Long options that load configuration, a manifest, a build file or a helper program from a
/// value, or move the command to another directory, even after a subcommand.
const CONFIG_OPTIONS: &[&str] = &[
    "--config",
    "--exec",
    "--rcfile",
    "--init-file",
    "--manifest-path",
    "--upload-pack",
    "--receive-pack",
    "--file",
    "--makefile",
    "--directory",
];

/// Short options with the same effect: `-f` (a build file), `-u` (an upload helper) and `-C`
/// (another directory). They count alone, with an attached value and inside a cluster.
const CONFIG_FLAGS: &[char] = &['f', 'u', 'C'];

fn config_option(word: &str) -> bool {
    match word.strip_prefix("--") {
        Some(_) => CONFIG_OPTIONS
            .iter()
            .any(|option| word.eq_ignore_ascii_case(option)),
        None => word
            .strip_prefix('-')
            .is_some_and(|flags| flags.chars().any(|flag| CONFIG_FLAGS.contains(&flag))),
    }
}

fn plain_word(word: &str) -> bool {
    let mut chars = word.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '+' | '-'))
}

/// The key of `cmd` when it is one program, named without a path, with literal arguments, and
/// the program can be remembered. `None` means the command can only be allowed once.
///
/// The second word is the subcommand when it is a plain word. A command whose second word is an
/// option is remembered only without arguments, so `git -c x=y log` never matches `git`.
pub fn parse_safe_simple_argv(cmd: &str) -> Option<SafeCommandKey> {
    let cmd = cmd.trim_matches([' ', '\t']);
    if cmd.is_empty()
        || cmd
            .chars()
            .any(|c| !(c.is_ascii_graphic() || c == ' ' || c == '\t') || SHELL_SYNTAX.contains(&c))
    {
        return None;
    }
    let mut words = cmd.split([' ', '\t']).filter(|word| !word.is_empty());
    let program = words.next()?;
    if !plain_word(program) {
        return None;
    }
    let lower = program.to_ascii_lowercase();
    let stem = lower.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    if NEVER_REMEMBERED.contains(&lower.as_str()) || NEVER_REMEMBERED.contains(&stem) {
        return None;
    }
    let rest: Vec<&str> = words.collect();
    if rest.iter().any(|word| config_option(word)) {
        return None;
    }
    let subcommand = match rest.first() {
        None => None,
        Some(word) if plain_word(word) => Some((*word).to_owned()),
        Some(_) => return None,
    };
    if let Some(sub) = &subcommand
        && NEVER_REMEMBERED_SUBCOMMANDS.iter().any(|(name, subs)| {
            *name == stem && subs.iter().any(|never| sub.eq_ignore_ascii_case(never))
        })
    {
        return None;
    }
    Some(SafeCommandKey {
        program: program.to_owned(),
        subcommand,
    })
}

/// Directories that steer tools, hooks, plugins or CI. A write under one always asks.
const CONTROL_DIRS: &[&str] = &[".git", ".vf", ".agents", ".claude", ".github", ".husky", ".vesperforge"];

fn has_control_path(rel: &Path) -> bool {
    rel.components().any(|part| {
        part.as_os_str()
            .to_str()
            .is_none_or(|name| name.eq_ignore_ascii_case(".mcp.json")
                || CONTROL_DIRS.iter().any(|dir| name.eq_ignore_ascii_case(dir)))
    })
}

/// The real path of `path`: its deepest existing ancestor resolved, the rest appended.
fn real_path(path: &Path) -> Option<PathBuf> {
    let mut rest = Vec::new();
    let mut probe = path;
    loop {
        if let Ok(real) = probe.canonicalize() {
            return Some(rest.into_iter().rev().fold(real, |acc, part| acc.join(part)));
        }
        rest.push(probe.file_name()?);
        probe = probe.parent()?;
    }
}

/// What one approval lets the same session do without asking again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionGrant {
    /// A `bash` command with this key.
    Command(SafeCommandKey),
    /// An `edit` or `write` of a file under this real directory below the workspace root.
    Dir(PathBuf),
    /// An `edit` or `write` of this one file directly in the workspace root. A root file never
    /// grants the whole workspace.
    File(PathBuf),
    /// One MCP tool identified by its full `mcp__<server>__<tool>` name.
    McpTool(String),
    Actuate { plugin: String, tool: String, domain: String },
}

fn valid_mcp_part(part: &str) -> bool {
    !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

impl SessionGrant {
    /// The grant a core tool call asks for in `workspace`, or `None` when it cannot be
    /// remembered. A file under a control directory is never remembered.
    pub fn of_call(tool: &str, args: &Value, workspace: &Path) -> Option<Self> {
        match tool {
            "bash" | "job_start" => {
                parse_safe_simple_argv(args.get("command")?.as_str()?).map(Self::Command)
            }
            "edit" | "write" => {
                let root = workspace.canonicalize().ok()?;
                let target = workspace_file(&root, args.get("path")?.as_str()?)?;
                let dir = target.parent()?;
                if dir == root {
                    Some(Self::File(target))
                } else {
                    dir.starts_with(&root).then(|| Self::Dir(dir.to_path_buf()))
                }
            }
            _ => None,
        }
    }

    /// The grant an MCP tool call asks for, or `None` when the call is not a trusted MCP tool.
    pub fn of_mcp_call(origin: Origin, class: ExecClass, plugin_id: Option<&str>, tool: &str) -> Option<Self> {
        if class != ExecClass::Mcp || !matches!(origin, Origin::UserGlobal | Origin::Session) {
            return None;
        }
        let (server, remote) = if let Some(pid) = plugin_id {
            let server = pid.strip_prefix("mcp.")?;
            let remote = tool.strip_prefix("mcp__")?.strip_prefix(server)?.strip_prefix("__")?;
            (server, remote)
        } else {
            tool.strip_prefix("mcp__")?.split_once("__")?
        };
        (valid_mcp_part(server) && valid_mcp_part(remote)).then(|| Self::McpTool(tool.to_owned()))
    }

    fn covers(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Command(a), Self::Command(b)) => a == b,
            (Self::Dir(a), Self::Dir(b)) => b.starts_with(a),
            (Self::File(a), Self::File(b)) => a == b,
            (Self::McpTool(a), Self::McpTool(b)) => a == b,
            (Self::Actuate { .. }, Self::Actuate { .. }) => self == other,
            _ => false,
        }
    }

    /// How a person sees the grant. Paths are relative to `root` and a directory ends in `/`.
    /// The id is the kind and the label, so it names the same grant on every read.
    pub fn view(&self, root: &Path) -> SessionRuleView {
        if let Self::Actuate { plugin, tool, domain } = self {
            return SessionRuleView {
                id: format!("actuate:{plugin}:{tool}:{domain}"),
                kind: SessionRuleKind::Command,
                label: format!("Allow {tool} on {domain}.* in this session"),
            };
        }
        if let Self::McpTool(name) = self {
            return SessionRuleView {
                id: format!("mcp:{name}"),
                kind: SessionRuleKind::Command,
                label: name.clone(),
            };
        }
        let rel = |path: &Path| {
            path.strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/")
        };
        let (kind, label) = match self {
            Self::Command(key) => (
                SessionRuleKind::Command,
                match &key.subcommand {
                    Some(sub) => format!("{} {sub}", key.program),
                    None => key.program.clone(),
                },
            ),
            Self::Dir(dir) => (SessionRuleKind::Dir, format!("{}/", rel(dir))),
            Self::File(file) => (SessionRuleKind::File, rel(file)),
            Self::McpTool(_) | Self::Actuate { .. } => unreachable!(),
        };
        SessionRuleView {
            id: format!("{}:{label}", kind.as_str()),
            kind,
            label,
        }
    }
}

/// The boundary a session's approvals hold in. A change of workspace or sandbox policy starts
/// the session over with no approvals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovalBinding {
    pub workspace: PathBuf,
    pub policy: SandboxPolicy,
}

/// Approvals a person gave for the rest of one session. They live in memory only, so they end
/// with the process and never reach another session. They only skip the question: every guard
/// still votes and the sandbox still confines the call. A revoked grant can be put back once.
#[derive(Debug)]
pub struct SessionApprovals {
    binding: ApprovalBinding,
    grants: Vec<SessionGrant>,
    revoked: Vec<SessionGrant>,
}

impl SessionApprovals {
    pub fn new(binding: ApprovalBinding) -> Self {
        Self {
            binding,
            grants: Vec::new(),
            revoked: Vec::new(),
        }
    }

    pub fn binding(&self) -> &ApprovalBinding {
        &self.binding
    }

    pub fn add(&mut self, grant: SessionGrant) {
        if self.grants.iter().any(|known| known.covers(&grant)) {
            return;
        }
        self.grants.retain(|known| !grant.covers(known));
        self.revoked.retain(|old| *old != grant);
        self.grants.push(grant);
    }

    /// The grant that answers `grant` under `binding`, if one does.
    pub fn covering(&self, binding: &ApprovalBinding, grant: &SessionGrant) -> Option<&SessionGrant> {
        (self.binding == *binding)
            .then(|| self.grants.iter().find(|known| known.covers(grant)))
            .flatten()
    }

    /// Whether `grant` was given under `binding`.
    pub fn covers(&self, binding: &ApprovalBinding, grant: &SessionGrant) -> bool {
        self.covering(binding, grant).is_some()
    }

    /// The grants in force, oldest first.
    pub fn rules(&self) -> Vec<SessionRuleView> {
        self.grants
            .iter()
            .map(|grant| grant.view(&self.binding.workspace))
            .collect()
    }

    /// Whether this session holds a remembered command, MCP, actuation or outside-workspace grant.
    pub fn has_elevated_grant(&self, canonical_workspace: &Path) -> bool {
        self.grants.iter().any(|grant| match grant {
            SessionGrant::Command(_) | SessionGrant::McpTool(_) | SessionGrant::Actuate { .. } => {
                true
            }
            SessionGrant::Dir(path) | SessionGrant::File(path) => {
                !path.starts_with(canonical_workspace)
            }
        })
    }

    /// Takes the grant `id` out of force and keeps it for `restore`.
    pub fn revoke(&mut self, id: &str) -> Option<SessionRuleView> {
        let root = &self.binding.workspace;
        let index = self.grants.iter().position(|grant| grant.view(root).id == id)?;
        let grant = self.grants.remove(index);
        let view = grant.view(root);
        self.revoked.push(grant);
        Some(view)
    }

    /// Puts back the grant `id` that `revoke` took out. Only a revoked grant comes back.
    pub fn restore(&mut self, id: &str) -> Option<SessionRuleView> {
        let root = self.binding.workspace.clone();
        let index = self.revoked.iter().position(|grant| grant.view(&root).id == id)?;
        let grant = self.revoked.remove(index);
        let view = grant.view(&root);
        self.add(grant);
        Some(view)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::ext::Principal;

    fn key(program: &str, subcommand: Option<&str>) -> SafeCommandKey {
        SafeCommandKey {
            program: program.to_owned(),
            subcommand: subcommand.map(str::to_owned),
        }
    }

    #[test]
    fn guard_parse_safe_simple_argv_keeps_plain_commands() {
        let cases = [
            ("cargo test", key("cargo", Some("test"))),
            ("  cargo   test --release -p vf-harness ", key("cargo", Some("test"))),
            ("git status", key("git", Some("status"))),
            ("git\tstatus", key("git", Some("status"))),
            ("ls", key("ls", None)),
            ("npm run build", key("npm", Some("run"))),
            ("make check", key("make", Some("check"))),
        ];
        for (cmd, want) in cases {
            assert_eq!(parse_safe_simple_argv(cmd), Some(want), "{cmd:?}");
        }
    }

    #[test]
    fn guard_parse_safe_simple_argv_refuses_syntax_wrappers_and_paths() {
        let refused = [
            "",
            "   ",
            "cargo test && id",
            "cargo test; id",
            "cargo test | cat",
            "cargo test $(id)",
            "cargo test `id`",
            "cargo test\nid",
            "cargo test\rid",
            "cargo test \\\nid",
            "cargo test > /tmp/out",
            "cargo test < /etc/passwd",
            "cargo test 2>&1",
            "cargo test & id",
            "cargo test *",
            "cargo test ?",
            "cargo test [ab]",
            "cargo test {a,b}",
            "cargo test ~/x",
            "cargo test \"quoted\"",
            "cargo test 'quoted'",
            "cargo test # id",
            "cargo test --features=x",
            "cargo test --config build.rustc-wrapper",
            "cargo test --config /tmp/evil.toml",
            "RUSTC_WRAPPER=/tmp/x cargo test",
            "LD_PRELOAD=/tmp/x.so cargo test",
            "./cargo test",
            "../cargo test",
            "/usr/bin/git status",
            "bin/cargo test",
            "-rf test",
            ".hidden test",
            "git -c core.pager=id log",
            "git -C /tmp status",
            "cargo --version",
            "ls -la",
            "ls src/main.rs",
            "cargo test\u{0}id",
            "cargo t\u{e9}st",
            "cargo\u{a0}test",
            "sh -c id",
            "bash script.sh",
            "Bash -c id",
            "zsh",
            "env cargo test",
            "eval id",
            "exec id",
            "python -c id",
            "python3 -c id",
            "python3.12 script.py",
            "node -e id",
            "perl -e id",
            "ruby -e id",
            "xargs id",
            "find . -exec id",
            "sudo cargo test",
            "timeout 5 id",
            "awk BEGIN",
            "sed -n p",
            "ssh host id",
            "rm scratch.txt -rf src",
            "rm scratch.txt",
            "mv a b",
            "chmod x y",
            "kill 1",
            "cargo test --manifest-path /tmp/evil/Cargo.toml",
            "git fetch --upload-pack /tmp/pwn /tmp/repo",
            "git fetch -u /tmp/pwn",
            "make check -f /tmp/evil.mk",
            "make check -qf /tmp/evil.mk",
            "make check -f/tmp/evil.mk",
            "make check --file /tmp/evil.mk",
            "make check -C /tmp",
            "pnpm dlx evil",
            "pnpm exec evil",
            "npm exec evil",
            "npm x evil",
            "yarn dlx evil",
            "npx evil",
            "uvx evil",
            "tmux new",
            "systemctl start x",
        ];
        for cmd in refused {
            assert_eq!(parse_safe_simple_argv(cmd), None, "{cmd:?}");
        }
    }

    #[test]
    fn guard_session_approval_never_covers_injected_variants() {
        let workspace = tempfile::tempdir().unwrap();
        let binding = ApprovalBinding {
            workspace: workspace.path().to_path_buf(),
            policy: SandboxPolicy::read_only(),
        };
        let mut approvals = SessionApprovals::new(binding.clone());
        let grant = |cmd: &str| {
            SessionGrant::of_call("bash", &json!({ "command": cmd }), workspace.path())
        };
        approvals.add(grant("cargo test").unwrap());
        assert!(approvals.covers(&binding, &grant("cargo test").unwrap()));
        assert!(approvals.covers(&binding, &grant("cargo test -p vf-harness").unwrap()));
        let variants = [
            "cargo test && id",
            "cargo test; id",
            "cargo test | cat",
            "cargo test $(id)",
            "cargo test `id`",
            "cargo test\nid",
            "RUSTC_WRAPPER=/tmp/x cargo test",
            "LD_PRELOAD=/tmp/x.so cargo test",
            "cargo test > /tmp/out",
            "./cargo test",
            "cargo build",
        ];
        for cmd in variants {
            assert!(
                grant(cmd).is_none_or(|grant| !approvals.covers(&binding, &grant)),
                "{cmd:?} must ask again"
            );
        }
        let other = ApprovalBinding {
            policy: SandboxPolicy::workspace_write(workspace.path().to_str().unwrap()),
            ..binding.clone()
        };
        assert!(
            !approvals.covers(&other, &grant("cargo test").unwrap()),
            "another sandbox policy starts over"
        );
        assert_eq!(
            SessionGrant::of_call("read", &json!({ "path": "a" }), workspace.path()),
            None
        );
    }

    #[test]
    fn guard_session_approval_covers_writes_under_a_directory_only() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = workspace.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("src/deep")).unwrap();
        std::fs::create_dir_all(root.join("docs")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.path(), root.join("src/out")).unwrap();
        let binding = ApprovalBinding {
            workspace: root.clone(),
            policy: SandboxPolicy::read_only(),
        };
        let grant = |tool: &str, path: &str| {
            SessionGrant::of_call(tool, &json!({ "path": path }), &root)
        };
        let mut approvals = SessionApprovals::new(binding.clone());
        approvals.add(grant("write", "src/a.rs").unwrap());
        for (tool, path, covered) in [
            ("edit", "src/b.rs", true),
            ("write", "src/deep/c.rs", true),
            ("write", "./src/../src/d.rs", true),
            ("write", "docs/e.md", false),
            ("write", "f.rs", false),
        ] {
            let got = grant(tool, path).is_some_and(|g| approvals.covers(&binding, &g));
            assert_eq!(got, covered, "{tool} {path}");
        }
        for path in ["../x.rs", "/etc/passwd", "src/out/x.rs"] {
            assert_eq!(grant("write", path), None, "{path}");
        }
        // A file in a new directory is remembered by that directory.
        let fresh = grant("write", "src/new_mod/foo.rs").unwrap();
        assert_eq!(fresh, SessionGrant::Dir(root.join("src/new_mod")));
        assert!(approvals.covers(&binding, &fresh), "src/ covers its new subdirectory");
    }

    #[test]
    fn guard_session_approval_of_a_root_file_never_covers_the_workspace() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path().canonicalize().unwrap();
        for dir in [".git", ".vf", "src", "web/.github"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join(".git"), root.join("src/meta")).unwrap();
        let binding = ApprovalBinding {
            workspace: root.clone(),
            policy: SandboxPolicy::read_only(),
        };
        let grant =
            |tool: &str, path: &str| SessionGrant::of_call(tool, &json!({ "path": path }), &root);
        let readme = grant("write", "README.md").unwrap();
        assert_eq!(readme, SessionGrant::File(root.join("README.md")));
        let mut approvals = SessionApprovals::new(binding.clone());
        approvals.add(readme);
        assert!(approvals.covers(&binding, &grant("edit", "README.md").unwrap()));
        for path in ["src/foo.rs", "Cargo.toml", "src/new_mod/foo.rs"] {
            let got = grant("write", path).is_some_and(|g| approvals.covers(&binding, &g));
            assert!(!got, "{path} must ask again");
        }
        for path in [
            ".git/config",
            ".git/hooks/pre-commit",
            ".vf/plugin.toml",
            ".agents/skills/x/SKILL.md",
            ".claude/settings.json",
            ".github/workflows/ci.yml",
            ".husky/pre-commit",
            "web/.github/x.yml",
            ".GIT/config",
            "src/meta/config",
        ] {
            assert_eq!(grant("write", path), None, "{path} is never remembered");
        }
        assert_eq!(
            approvals.rules(),
            [SessionRuleView {
                id: "file:README.md".to_owned(),
                kind: SessionRuleKind::File,
                label: "README.md".to_owned(),
            }]
        );
    }

    #[test]
    fn guard_session_rules_revoke_and_restore_only_what_was_given() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("crates/vf-web")).unwrap();
        let binding = ApprovalBinding {
            workspace: root.clone(),
            policy: SandboxPolicy::read_only(),
        };
        let mut approvals = SessionApprovals::new(binding.clone());
        let test = SessionGrant::of_call("bash", &json!({"command": "cargo test"}), &root).unwrap();
        let web = SessionGrant::of_call("write", &json!({"path": "crates/vf-web/a.rs"}), &root)
            .unwrap();
        approvals.add(test.clone());
        approvals.add(web.clone());
        let ids: Vec<String> = approvals.rules().into_iter().map(|rule| rule.id).collect();
        assert_eq!(ids, ["command:cargo test", "dir:crates/vf-web/"]);
        assert_eq!(approvals.restore("command:cargo test"), None, "only a revoked rule comes back");
        assert_eq!(approvals.revoke("command:cargo build"), None);
        let revoked = approvals.revoke("command:cargo test").unwrap();
        assert_eq!(revoked.label, "cargo test");
        assert!(!approvals.covers(&binding, &test));
        assert!(approvals.covers(&binding, &web));
        assert_eq!(approvals.restore("command:cargo test"), Some(revoked));
        assert!(approvals.covers(&binding, &test));
        assert_eq!(approvals.restore("command:cargo test"), None, "a rule comes back once");
    }

    #[test]
    fn a_session_mode_overrides_the_launch_mode_for_side_effects_only() {
        let principal = Principal::root(1);
        let args = json!({});
        let vote = |launch, approval, class| {
            CoreGuard::new(launch)
                .decide(&GuardInput {
                    actuate_reason: None,
                    principal: &principal,
                    tool: "bash",
                    origin: Origin::Core,
                    class,
                    args: &args,
                    preset: None,
                    approval,
                    workspace: Path::new("/"),
                    sandbox_available: true,
                })
                .unwrap()
        };
        use PermissionMode::{Ask, FullAccess, Plan, SandboxAuto};
        let cases = [
            (Ask, None, ExecClass::Shell, ToolDecision::AskHuman),
            (Ask, Some(FullAccess), ExecClass::Shell, ToolDecision::Allow),
            (FullAccess, None, ExecClass::FsWrite, ToolDecision::Allow),
            (FullAccess, Some(Ask), ExecClass::FsWrite, ToolDecision::AskHuman),
            (Ask, Some(Ask), ExecClass::Read, ToolDecision::Allow),
            (Ask, Some(Plan), ExecClass::Shell, ToolDecision::Allow),
            (FullAccess, Some(Plan), ExecClass::FsWrite, ToolDecision::Deny),
            (FullAccess, Some(Plan), ExecClass::Plugin, ToolDecision::Deny),
            (FullAccess, Some(Plan), ExecClass::Mcp, ToolDecision::Deny),
            (Plan, None, ExecClass::Read, ToolDecision::Allow),
            (Plan, Some(FullAccess), ExecClass::FsWrite, ToolDecision::Allow),
        ];
        for (launch, approval, class, expected) in cases {
            assert_eq!(vote(launch, approval, class), expected, "{launch:?} {approval:?} {class:?}");
        }
        for mode in [Plan, Ask, SandboxAuto, FullAccess] {
            assert_eq!(PermissionMode::parse(mode.as_str()), Some(mode));
        }
        let plan_vote = |tool| {
            CoreGuard::new(Plan)
                .decide(&GuardInput {
                    actuate_reason: None,
                    principal: &principal,
                    tool,
                    origin: Origin::Core,
                    class: ExecClass::Shell,
                    args: &args,
                    preset: None,
                    approval: None,
                    workspace: Path::new("/"),
                    sandbox_available: true,
                })
                .unwrap()
        };
        assert_eq!(plan_vote("bash"), ToolDecision::Allow);
        assert_eq!(plan_vote("shell_helper"), ToolDecision::Deny, "only the core shell runs");
    }

    #[test]
    fn guard_sandbox_auto_allows_only_what_the_sandbox_confines() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = workspace.path().canonicalize().unwrap();
        for dir in [".git", ".github", "src"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join(".git"), root.join("src/meta")).unwrap();
            std::os::unix::fs::symlink(outside.path(), root.join("src/out")).unwrap();
        }
        let principal = Principal::root(1);
        let vote = |sandbox_available, origin, tool: &str, class, args: &Value| {
            CoreGuard::new(PermissionMode::SandboxAuto)
                .decide(&GuardInput {
                    actuate_reason: None,
                    principal: &principal,
                    tool,
                    origin,
                    class,
                    args,
                    preset: None,
                    approval: None,
                    workspace: &root,
                    sandbox_available,
                })
                .unwrap()
        };
        use ExecClass::{FsWrite, Mcp, Plugin, Read, Shell};
        use Origin::{Core, Project, Session, UserGlobal};
        use ToolDecision::{Allow, AskHuman};
        let path = |path: &str| json!({ "path": path, "content": "x" });
        let command = json!({ "command": "cargo test" });
        let cases = [
            (Core, "read", Read, path("../x"), Allow),
            (Core, "write", FsWrite, path("src/a.rs"), Allow),
            (Core, "edit", FsWrite, path("README.md"), Allow),
            (Core, "write", FsWrite, path("src/new_mod/b.rs"), Allow),
            (Core, "bash", Shell, command.clone(), Allow),
            (Core, "job_start", Shell, command.clone(), Allow),
            (Core, "job_wait", Shell, json!({}), Allow),
            (Core, "job_stop", Shell, json!({}), Allow),
            (Core, "write", FsWrite, path(".git/config"), AskHuman),
            (Core, "write", FsWrite, path(".GIT/hooks/pre-commit"), AskHuman),
            (Core, "edit", FsWrite, path(".github/workflows/ci.yml"), AskHuman),
            (Core, "write", FsWrite, path(".vf/plugin.toml"), AskHuman),
            (Core, "write", FsWrite, path("src/meta/config"), AskHuman),
            (Core, "write", FsWrite, path("../x.rs"), AskHuman),
            (Core, "write", FsWrite, path("/etc/passwd"), AskHuman),
            (Core, "write", FsWrite, path("src/out/x.rs"), AskHuman),
            (Core, "write", FsWrite, json!({}), AskHuman),
            (Core, "start_member", Plugin, json!({}), AskHuman),
            (Project, "lint", Plugin, json!({}), AskHuman),
            (UserGlobal, "search", Mcp, json!({}), AskHuman),
            (Session, "client_terminal", Shell, command.clone(), AskHuman),
            (Session, "client_write_text_file", FsWrite, path("src/a.rs"), AskHuman),
            (Project, "bash", Shell, command.clone(), AskHuman),
            (Project, "write", FsWrite, path("src/a.rs"), AskHuman),
            (Project, "job_wait", Shell, json!({}), AskHuman),
        ];
        for (origin, tool, class, args, expected) in &cases {
            assert_eq!(vote(true, *origin, tool, *class, args), *expected, "{origin:?} {tool} {args}");
            // Without an OS sandbox nothing confines the call, so every side effect asks as in
            // ask mode.
            let ask = match (origin, *class, *tool) {
                (_, Read, _) | (Core, Shell, "job_wait" | "job_stop") => Allow,
                _ => AskHuman,
            };
            assert_eq!(vote(false, *origin, tool, *class, args), ask, "{origin:?} {tool} {args}");
        }
    }
}

#[cfg(test)]
#[test]
fn team_worker_denies_device_calls_and_read_only_worker_denies_plugin_writes() {
    let marker = None;
    let principal = crate::ext::Principal::root(1);
    let guard = CoreGuard::new(PermissionMode::FullAccess);
    let mut input = GuardInput {
        principal: &principal, tool: "operate", origin: Origin::Project,
        class: ExecClass::Plugin, args: &Value::Null, actuate_reason: Some(&marker),
        preset: Some(crate::sandbox::RunPolicy { access: SandboxMode::WorkspaceWrite, network: false }),
        approval: None, workspace: Path::new("/"), sandbox_available: true,
    };
    assert_eq!(guard.decide(&input).unwrap(), ToolDecision::Deny);
    input.preset.as_mut().unwrap().access = SandboxMode::ReadOnly;
    input.actuate_reason = None;
    assert_eq!(guard.decide(&input).unwrap(), ToolDecision::Deny);
    input.class = ExecClass::Read;
    assert_eq!(guard.decide(&input).unwrap(), ToolDecision::Allow);
}
