//! Built-in `read`, `edit`, `write` and `bash`.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};
use crate::sandbox::{
    DenialEvidence, FailureKind, FileAccess, SandboxBackend, SandboxError, SandboxKind,
    SandboxMode, SandboxPolicy, ToolSandbox, default_backend, resolve_existing_or_lexical,
    with_default_denials, writable_roots,
};

/// Environment variables that carry harness credentials. `bash` never passes them on.
pub const CREDENTIAL_ENV: [&str; 3] = ["VF_HARNESS_API_KEY", "VF_SERVE_TOKEN", "VF_SERVE_API_KEY"];

pub fn core_tools() -> Vec<Arc<dyn Tool>> {
    core_tools_with_sandbox_policy(None)
}

/// Registers core tools with an optional policy supplied by trusted host configuration.
pub fn core_tools_with_sandbox_policy(policy: Option<SandboxPolicy>) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(Read(
            spec(
                "read",
                "Read a UTF-8 file in the workspace.",
                ExecClass::Read,
                json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }),
            ),
            policy.clone(),
        )),
        Arc::new(Edit(
            spec(
                "edit",
                "Replace one exact unique occurrence of `old` with `new` in a file.",
                ExecClass::FsWrite,
                json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" }, "old": { "type": "string" }, "new": { "type": "string" } },
                    "required": ["path", "old", "new"]
                }),
            ),
            policy.clone(),
        )),
        Arc::new(Write(
            spec(
                "write",
                "Create or overwrite a file in the workspace.",
                ExecClass::FsWrite,
                json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" }, "content": { "type": "string" } },
                    "required": ["path", "content"]
                }),
            ),
            policy.clone(),
        )),
        Arc::new(BashTool {
            spec: spec(
                "bash",
                "Run a shell command in the workspace.",
                ExecClass::Shell,
                json!({
                    "type": "object",
                    "properties": { "command": { "type": "string" }, "timeout_ms": { "type": "integer" } },
                    "required": ["command"]
                }),
            ),
            backend: default_backend(),
            policy,
        }),
    ]
}

fn spec(name: &str, description: &str, class: ExecClass, parameters: Value) -> ToolSpec {
    ToolSpec {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters,
        class,
    }
}

fn arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, ToolOutput> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ToolOutput::error(format!("missing string argument `{key}`")))
}

/// Resolves `raw` inside the workspace. `..` that leaves the workspace is refused. So is any
/// existing ancestor whose real path leaves it through a symlink, and any symlink whose target
/// does not exist yet, because writing through it would create a file outside the workspace.
pub fn resolve(workspace: &Path, raw: &str) -> Result<PathBuf, ToolOutput> {
    let root = workspace
        .canonicalize()
        .map_err(|e| ToolOutput::error(format!("workspace: {e}")))?;
    let joined = root.join(raw);
    let mut clean = PathBuf::new();
    for part in joined.components() {
        match part {
            Component::ParentDir => {
                if !clean.pop() {
                    return Err(ToolOutput::error(format!(
                        "path {raw} leaves the workspace"
                    )));
                }
            }
            Component::CurDir => {}
            other => clean.push(other),
        }
    }
    if !clean.starts_with(&root) {
        return Err(ToolOutput::error(format!(
            "path {raw} leaves the workspace"
        )));
    }
    let mut probe = clean.as_path();
    loop {
        match probe.canonicalize() {
            Ok(real) => {
                if !real.starts_with(&root) {
                    return Err(ToolOutput::error(format!(
                        "path {raw} leaves the workspace through a link"
                    )));
                }
                break;
            }
            Err(_) => {
                let dangling = std::fs::symlink_metadata(probe)
                    .is_ok_and(|meta| meta.file_type().is_symlink());
                if dangling {
                    return Err(ToolOutput::error(format!(
                        "path {raw} goes through a link whose target does not exist"
                    )));
                }
            }
        }
        match probe.parent() {
            Some(parent) => probe = parent,
            None => break,
        }
    }
    Ok(clean)
}

fn effective_policy(
    policy: Option<&SandboxPolicy>,
    ctx: &ToolCtx,
) -> Result<SandboxPolicy, SandboxError> {
    if let Some(policy) = policy {
        return with_default_denials(policy);
    }
    let workspace = std::path::absolute(&ctx.workspace)
        .map_err(|err| SandboxError::PolicyInvalid(format!("workspace: {err}")))?;
    let root = workspace
        .to_str()
        .ok_or_else(|| SandboxError::PolicyInvalid("workspace must be UTF-8".into()))?;
    with_default_denials(&SandboxPolicy::workspace_write(root))
}

fn sandbox_failure(
    backend: SandboxKind,
    error: FailureKind,
    reason: impl Into<String>,
) -> ToolOutput {
    ToolOutput {
        sandbox: Some(Box::new(ToolSandbox::Failed { backend, error })),
        ..ToolOutput::error(reason)
    }
}

fn policy_error(err: SandboxError) -> ToolOutput {
    let error = err.failure_kind();
    let backend = if error == FailureKind::Unavailable {
        SandboxKind::Unavailable
    } else {
        default_backend().kind()
    };
    sandbox_failure(backend, error, err.to_string())
}

fn filesystem_denial(policy: &SandboxPolicy, path: &Path, write: bool, reason: &str) -> ToolOutput {
    let evidence = DenialEvidence {
        backend: default_backend().kind(),
        mode: policy.mode,
        denied_op: "filesystem".into(),
        target_hint: Some(path.to_string_lossy().into_owned()),
        exit_code: None,
        stderr_excerpt: String::new(),
    };
    ToolOutput {
        sandbox: Some(Box::new(ToolSandbox::Denied {
            policy: policy.clone(),
            evidence,
            access: Some(if write {
                FileAccess::Write
            } else {
                FileAccess::Read
            }),
        })),
        ..ToolOutput::error(reason)
    }
}

fn resolve_for_tool(
    ctx: &ToolCtx,
    raw: &str,
    policy: Option<&SandboxPolicy>,
    write: bool,
) -> Result<PathBuf, ToolOutput> {
    let policy = effective_policy(policy, ctx).map_err(policy_error)?;
    let workspace = ctx
        .workspace
        .canonicalize()
        .map_err(|err| ToolOutput::error(format!("workspace: {err}")))?;
    let target = workspace.join(raw);
    if write && policy.mode == SandboxMode::ReadOnly {
        return Err(filesystem_denial(
            &policy,
            &target,
            write,
            "sandbox policy is read-only",
        ));
    }

    let mut roots = if policy.mode == SandboxMode::WorkspaceWrite {
        writable_roots(&policy).map_err(policy_error)?
    } else {
        vec![workspace.clone()]
    };
    if !write && !roots.contains(&workspace) {
        roots.push(workspace);
    }
    let target_str = target
        .to_str()
        .ok_or_else(|| ToolOutput::error("target path must be UTF-8"))?;
    let path = roots
        .iter()
        .find_map(|root| resolve(root, target_str).ok())
        .ok_or_else(|| {
            filesystem_denial(
                &policy,
                &target,
                write,
                "target is outside the permitted roots",
            )
        })?;

    if !policy.denied_read_paths.is_empty() {
        let (lexical, canonical) = resolve_existing_or_lexical(&path).map_err(policy_error)?;
        for denied in &policy.denied_read_paths {
            let (denied_lexical, denied_canonical) =
                resolve_existing_or_lexical(Path::new(denied)).map_err(policy_error)?;
            if [&lexical, &canonical].into_iter().any(|path| {
                path.starts_with(&denied_lexical) || path.starts_with(&denied_canonical)
            }) {
                return Err(filesystem_denial(
                    &policy,
                    &path,
                    write,
                    "target is denied by sandbox policy",
                ));
            }
        }
    }
    Ok(path)
}

fn with_path(mut out: ToolOutput, path: &Path) -> ToolOutput {
    out.file_path = Some(path.to_string_lossy().into_owned());
    out
}

struct Read(ToolSpec, Option<SandboxPolicy>);

impl Tool for Read {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let path = match arg(&args, "path")
                .and_then(|raw| resolve_for_tool(ctx, raw, self.1.as_ref(), false))
            {
                Ok(path) => path,
                Err(out) => return out,
            };
            match tokio::fs::read_to_string(&path).await {
                Ok(text) => ToolOutput::ok(text),
                Err(err) => ToolOutput::error(format!("read {}: {err}", path.display())),
            }
        })
    }
}

struct Write(ToolSpec, Option<SandboxPolicy>);

impl Tool for Write {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let (path, content) = match arg(&args, "path")
                .and_then(|raw| resolve_for_tool(ctx, raw, self.1.as_ref(), true))
                .and_then(|p| Ok((p, arg(&args, "content")?)))
            {
                Ok(pair) => pair,
                Err(out) => return out,
            };
            if let Some(parent) = path.parent()
                && let Err(err) = tokio::fs::create_dir_all(parent).await
            {
                return with_path(
                    ToolOutput::error(format!("create {}: {err}", parent.display())),
                    &path,
                );
            }
            let out = match tokio::fs::write(&path, content).await {
                Ok(()) => ToolOutput::ok(format!("wrote {} bytes", content.len())),
                Err(err) => ToolOutput::error(format!("write {}: {err}", path.display())),
            };
            with_path(out, &path)
        })
    }
}

struct Edit(ToolSpec, Option<SandboxPolicy>);

impl Tool for Edit {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let parsed = arg(&args, "path")
                .and_then(|raw| resolve_for_tool(ctx, raw, self.1.as_ref(), true))
                .and_then(|p| Ok((p, arg(&args, "old")?, arg(&args, "new")?)));
            let (path, old, new) = match parsed {
                Ok(triple) => triple,
                Err(out) => return out,
            };
            if old.is_empty() {
                return ToolOutput::error("`old` is empty");
            }
            let text: String = match tokio::fs::read_to_string(&path).await {
                Ok(text) => text,
                Err(err) => return ToolOutput::error(format!("read {}: {err}", path.display())),
            };
            let out = match text.matches(old).count() {
                1 => match tokio::fs::write(&path, text.replacen(old, new, 1)).await {
                    Ok(()) => ToolOutput::ok("edited 1 occurrence"),
                    Err(err) => ToolOutput::error(format!("write {}: {err}", path.display())),
                },
                0 => ToolOutput::error("`old` was not found"),
                n => ToolOutput::error(format!("`old` occurs {n} times, it must be unique")),
            };
            with_path(out, &path)
        })
    }
}

/// Run only the built-in file operation under a scoped exception.
pub(crate) async fn run_file_once(
    name: &str,
    args: &Value,
    workspace: &Path,
    policy: &SandboxPolicy,
    target: &Path,
    exact_read: bool,
) -> ToolOutput {
    let result = async {
        let payload = match name {
            "read" => return confined_file(workspace, policy, target, None, exact_read).await,
            "write" => arg(args, "content")?.to_owned(),
            "edit" => {
                let old = arg(args, "old")?;
                let new = arg(args, "new")?;
                if old.is_empty() {
                    return Err(ToolOutput::error("`old` is empty"));
                }
                let text = confined_file(workspace, policy, target, None, false).await?;
                let count = text.matches(old).count();
                if count != 1 {
                    return Err(ToolOutput::error(format!(
                        "`old` occurs {count} times, it must be unique"
                    )));
                }
                text.replacen(old, new, 1)
            }
            _ => return Err(ToolOutput::error("tool cannot use a file exception")),
        };
        confined_file(workspace, policy, target, Some(payload.as_bytes()), false).await?;
        Ok(if name == "edit" {
            "edited 1 occurrence".to_owned()
        } else {
            format!("wrote {} bytes", payload.len())
        })
    }
    .await;
    match result {
        Ok(content) if name == "read" => ToolOutput::ok(content),
        Ok(content) => with_path(ToolOutput::ok(content), target),
        Err(out) => out,
    }
}

async fn confined_file(
    workspace: &Path,
    policy: &SandboxPolicy,
    target: &Path,
    input: Option<&[u8]>,
    exact_read: bool,
) -> Result<String, ToolOutput> {
    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;

    let target = target
        .to_str()
        .ok_or_else(|| ToolOutput::error("target path must be UTF-8"))?;
    let command = if input.is_some() {
        r#"exec /bin/cat > "$1""#
    } else {
        r#"exec /bin/cat "$1""#
    };
    let args = [
        "-c".to_owned(),
        command.to_owned(),
        "vf-file".to_owned(),
        target.to_owned(),
    ];
    let program = Path::new("/bin/sh");
    let backend = default_backend();
    let prepared = if exact_read {
        crate::sandbox::prepare_exact_read(
            program,
            &args,
            workspace,
            &CREDENTIAL_ENV,
            policy,
            Path::new(target),
        )
    } else {
        backend.prepare(program, &args, workspace, &CREDENTIAL_ENV, policy)
    };
    let runner_failure =
        |message: String| sandbox_failure(backend.kind(), FailureKind::RunnerCrashed, message);
    let mut command = prepared
        .and_then(|prepared| prepared.into_command())
        .map_err(policy_error)?;
    command.env_clear().env("PATH", "/usr/bin:/bin");
    if input.is_some() {
        command.stdin(Stdio::piped());
    }
    let mut child = command
        .spawn()
        .map_err(|err| runner_failure(format!("start confined file tool: {err}")))?;
    drop(command);
    let stdin = child.stdin.take();
    let send = async move {
        if let (Some(mut stdin), Some(input)) = (stdin, input) {
            stdin.write_all(input).await?;
        }
        Ok::<(), std::io::Error>(())
    };
    let (sent, output) = tokio::join!(send, child.wait_with_output());
    let output =
        output.map_err(|err| runner_failure(format!("wait for confined file tool: {err}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if backend.kind() == SandboxKind::Seatbelt && stderr.starts_with("sandbox-exec:") {
            return Err(runner_failure(stderr.into_owned()));
        }
        return Err(ToolOutput::error(stderr.into_owned()));
    }
    sent.map_err(|err| runner_failure(format!("send confined file tool input: {err}")))?;
    String::from_utf8(output.stdout).map_err(|err| ToolOutput::error(err.to_string()))
}

struct BashTool {
    spec: ToolSpec,
    backend: Box<dyn SandboxBackend>,
    policy: Option<SandboxPolicy>,
}

/// Process group of one `bash` call, killed with `SIGKILL` on drop.
struct ProcessGroup(Option<u32>);

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

impl Drop for ProcessGroup {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(pgid) = self.0.and_then(|id| i32::try_from(id).ok()) {
            const SIGKILL: i32 = 9;
            // SAFETY: `kill` only sends a signal. The group id came from the child we spawned as
            // a group leader. An empty group makes it return ESRCH, which is fine.
            unsafe {
                kill(-pgid, SIGKILL);
            }
        }
    }
}

impl Tool for BashTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let command = match arg(&args, "command") {
                Ok(command) => command,
                Err(out) => return out,
            };
            let policy = match effective_policy(self.policy.as_ref(), ctx) {
                Ok(policy) => policy,
                Err(err) => return policy_error(err),
            };
            let args_for_shell = ["-c".into(), command.into()];
            let mut cmd = match self
                .backend
                .prepare(
                    Path::new("/bin/sh"),
                    &args_for_shell,
                    &ctx.workspace,
                    &CREDENTIAL_ENV,
                    &policy,
                )
                .and_then(|prepared| prepared.into_command())
            {
                Ok(cmd) => cmd,
                Err(err) => return policy_error(err),
            };
            let child = match cmd.spawn() {
                Ok(child) => child,
                Err(err) if policy.mode != SandboxMode::DangerFullAccess => {
                    return sandbox_failure(
                        self.backend.kind(),
                        FailureKind::RunnerCrashed,
                        format!("start confined shell: {err}"),
                    );
                }
                Err(err) => return ToolOutput::error(format!("spawn: {err}")),
            };
            drop(cmd);
            // Kills the whole process group when the call ends, times out or is cancelled, so
            // no background grandchild outlives the call.
            let _group = ProcessGroup(child.id());
            let waited = match args.get("timeout_ms").and_then(Value::as_u64) {
                Some(ms) => {
                    match tokio::time::timeout(Duration::from_millis(ms), child.wait_with_output())
                        .await
                    {
                        Ok(waited) => waited,
                        Err(_) => return ToolOutput::error(format!("timed out after {ms} ms")),
                    }
                }
                None => child.wait_with_output().await,
            };
            match waited {
                Ok(output) => {
                    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    if !stderr.is_empty() {
                        text.push_str("\n[stderr]\n");
                        text.push_str(&stderr);
                    }
                    let exit_code = output.status.code();
                    let kind = self.backend.kind();
                    if !output.status.success()
                        && policy.mode != SandboxMode::DangerFullAccess
                        && kind == SandboxKind::Seatbelt
                        && stderr.starts_with("sandbox-exec:")
                    {
                        let reason = stderr.lines().next().unwrap_or_default();
                        return sandbox_failure(kind, FailureKind::RunnerCrashed, reason);
                    }
                    let sandbox = DenialEvidence::classify(kind, policy.mode, exit_code, &stderr)
                        .map(|evidence| ToolSandbox::Denied {
                            policy,
                            evidence,
                            access: None,
                        })
                        .map(Box::new);
                    let code = exit_code.map_or_else(|| "signal".to_owned(), |c| c.to_string());
                    text.push_str(&format!("\n[exit {code}]"));
                    ToolOutput {
                        content: text,
                        is_error: !output.status.success(),
                        file_path: None,
                        sandbox,
                    }
                }
                Err(err) => sandbox_failure(
                    self.backend.kind(),
                    FailureKind::RunnerCrashed,
                    format!("wait: {err}"),
                ),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str) -> Arc<dyn Tool> {
        match core_tools().into_iter().find(|t| t.spec().name == name) {
            Some(tool) => tool,
            None => panic!("missing tool {name}"),
        }
    }

    #[tokio::test]
    async fn core_tools_write_edit_read_bash_inside_workspace() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(err) => panic!("tempdir: {err}"),
        };
        let ctx = ToolCtx {
            workspace: dir.path().to_path_buf(),
        };
        let out = tool("write")
            .call(json!({ "path": "a/b.txt", "content": "hello world" }), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        let out = tool("edit")
            .call(
                json!({ "path": "a/b.txt", "old": "world", "new": "there" }),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        let out = tool("read").call(json!({ "path": "a/b.txt" }), &ctx).await;
        assert_eq!(out.content, "hello there");
        let out = tool("read")
            .call(json!({ "path": "../outside" }), &ctx)
            .await;
        assert!(out.is_error);
        // SAFETY: the variable is only read by the child spawned below.
        unsafe { std::env::set_var("VF_HARNESS_API_KEY", "sk-fictional") };
        let out = tool("bash").call(json!({ "command": "printf %s \"${VF_HARNESS_API_KEY:-unset}\"; cat; echo err >&2" }), &ctx).await;
        assert!(out.content.starts_with("unset"), "{}", out.content);
        assert!(out.content.contains("[stderr]\nerr"), "{}", out.content);
        assert!(out.content.ends_with("[exit 0]"), "{}", out.content);
        let out = tool("bash")
            .call(json!({ "command": "exit 3" }), &ctx)
            .await;
        assert!(out.is_error);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dangling_symlink_cannot_write_outside_workspace() {
        let outside = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let target = outside.path().join("pwned.txt");
        std::os::unix::fs::symlink(&target, dir.path().join("evil")).unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("out")).unwrap();
        let ctx = ToolCtx {
            workspace: dir.path().to_path_buf(),
        };
        for path in ["evil", "out/new.txt"] {
            let out = tool("write")
                .call(json!({ "path": path, "content": "x" }), &ctx)
                .await;
            assert!(out.is_error, "{path}: {}", out.content);
        }
        assert!(!target.exists());
        assert!(!outside.path().join("new.txt").exists());
        assert!(resolve(dir.path(), "inner/./new.txt").is_ok());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_kills_background_grandchildren_when_the_call_ends() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolCtx {
            workspace: dir.path().to_path_buf(),
        };
        let out = tool("bash")
            .call(
                json!({ "command": "sleep 300 >/dev/null 2>&1 & echo $!" }),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        let pid = out.content.lines().next().unwrap().trim().to_owned();
        // The signal is delivered asynchronously. Wait for the process to leave the run queue.
        let gone = (0..200).any(|_| {
            let state = std::process::Command::new("ps")
                .args(["-o", "stat=", "-p", &pid])
                .output()
                .unwrap();
            let state = String::from_utf8_lossy(&state.stdout).trim().to_owned();
            if state.is_empty() || state.starts_with('Z') {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
            false
        });
        assert!(gone, "background process {pid} survived the call");
    }
}
