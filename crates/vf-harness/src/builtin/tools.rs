//! Built-in `read`, `edit`, `write` and `bash`.

use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::process::Command;
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};

/// Environment variables that carry harness credentials. `bash` never passes them on.
pub const CREDENTIAL_ENV: [&str; 3] = ["VF_HARNESS_API_KEY", "VF_SERVE_TOKEN", "VF_SERVE_API_KEY"];

pub fn core_tools() -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(Read(spec(
            "read",
            "Read a UTF-8 file in the workspace.",
            ExecClass::Read,
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        ))),
        Arc::new(Edit(spec(
            "edit",
            "Replace one exact unique occurrence of `old` with `new` in a file.",
            ExecClass::FsWrite,
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" }, "old": { "type": "string" }, "new": { "type": "string" } },
                "required": ["path", "old", "new"]
            }),
        ))),
        Arc::new(Write(spec(
            "write",
            "Create or overwrite a file in the workspace.",
            ExecClass::FsWrite,
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" }, "content": { "type": "string" } },
                "required": ["path", "content"]
            }),
        ))),
        Arc::new(Bash(spec(
            "bash",
            "Run a shell command in the workspace.",
            ExecClass::Shell,
            json!({
                "type": "object",
                "properties": { "command": { "type": "string" }, "timeout_ms": { "type": "integer" } },
                "required": ["command"]
            }),
        ))),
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

fn with_path(mut out: ToolOutput, path: &Path) -> ToolOutput {
    out.file_path = Some(path.to_string_lossy().into_owned());
    out
}

struct Read(ToolSpec);

impl Tool for Read {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let path = match arg(&args, "path").and_then(|raw| resolve(&ctx.workspace, raw)) {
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

struct Write(ToolSpec);

impl Tool for Write {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let (path, content) = match arg(&args, "path")
                .and_then(|raw| resolve(&ctx.workspace, raw))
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

struct Edit(ToolSpec);

impl Tool for Edit {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let parsed = arg(&args, "path")
                .and_then(|raw| resolve(&ctx.workspace, raw))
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

struct Bash(ToolSpec);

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

impl Tool for Bash {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let command = match arg(&args, "command") {
                Ok(command) => command,
                Err(out) => return out,
            };
            let mut cmd = Command::new("/bin/sh");
            cmd.arg("-c")
                .arg(command)
                .current_dir(&ctx.workspace)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            for key in CREDENTIAL_ENV {
                cmd.env_remove(key);
            }
            #[cfg(unix)]
            cmd.process_group(0);
            let child = match cmd.spawn() {
                Ok(child) => child,
                Err(err) => return ToolOutput::error(format!("spawn: {err}")),
            };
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
                    let code = output
                        .status
                        .code()
                        .map_or_else(|| "signal".to_owned(), |c| c.to_string());
                    text.push_str(&format!("\n[exit {code}]"));
                    ToolOutput {
                        content: text,
                        is_error: !output.status.success(),
                        file_path: None,
                    }
                }
                Err(err) => ToolOutput::error(format!("wait: {err}")),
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
