//! Session tools that run on the client through its `fs/*` and `terminal/*` methods.
//!
//! They are published as `Origin::Session` overlay tools under their own names, so they never
//! shadow a built-in tool, and the guards gate them like any other call of their class. A path
//! must resolve inside the workspace like a built-in file tool path and must not name a
//! default denied path, so the client cannot become a way around the workspace boundary.

use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};
use vf_harness_proto::tree::ExecClass;

use super::protocol::ClientCaps;
use super::transport::Peer;
use crate::builtin::tools::resolve;
use crate::ext::{BoxFuture, Contribution, Item, Origin, Tool, ToolCtx, ToolOutput, ToolSpec};
use crate::sandbox::{default_denied_read_paths, resolve_existing_or_lexical};

/// Longest wait for one short client call. Waiting for a command to exit has no limit: a cancel
/// of the turn stops it.
const CLIENT_CALL_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy)]
enum Op {
    Read,
    Write,
    Terminal,
}

struct ClientTool {
    spec: ToolSpec,
    op: Op,
    peer: Peer,
    /// The ACP session id, set once the kernel created the session.
    session: Arc<OnceLock<String>>,
}

/// Overlay tools for what the client offered in `initialize`.
pub fn client_tools(
    caps: ClientCaps,
    peer: &Peer,
    session: &Arc<OnceLock<String>>,
) -> Vec<Contribution> {
    let mut specs = Vec::new();
    if caps.fs.read_text_file {
        specs.push((
            Op::Read,
            "client_read_text_file",
            "Read a text file through the editor, including unsaved changes.",
            ExecClass::Read,
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "line": { "type": "integer", "description": "first line, 1 based" },
                    "limit": { "type": "integer", "description": "most lines to read" }
                },
                "required": ["path"]
            }),
        ));
    }
    if caps.fs.write_text_file {
        specs.push((
            Op::Write,
            "client_write_text_file",
            "Create or overwrite a text file through the editor.",
            ExecClass::FsWrite,
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" }, "content": { "type": "string" } },
                "required": ["path", "content"]
            }),
        ));
    }
    if caps.terminal {
        specs.push((
            Op::Terminal,
            "client_terminal",
            "Run a command in an editor terminal in the workspace and return its output.",
            ExecClass::Shell,
            json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "args": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["command"]
            }),
        ));
    }
    specs
        .into_iter()
        .map(|(op, name, description, class, parameters)| Contribution {
            origin: Origin::Session,
            plugin_id: "acp.client".to_owned(),
            order: 0,
            item: Item::Tool(Arc::new(ClientTool {
                spec: ToolSpec {
                    name: name.to_owned(),
                    description: description.to_owned(),
                    parameters,
                    class,
                },
                op,
                peer: peer.clone(),
                session: session.clone(),
            })),
        })
        .collect()
}

fn text<'a>(args: &'a Value, key: &str) -> Result<&'a str, ToolOutput> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ToolOutput::error(format!("missing string argument `{key}`")))
}

/// The absolute path a client file call may use: inside the workspace and outside every
/// default denied path. ACP paths are absolute, so a relative path is taken from the workspace.
fn confined(workspace: &Path, raw: &str) -> Result<String, ToolOutput> {
    let denied = default_denied_read_paths()
        .map_err(|err| ToolOutput::error(format!("path {raw} cannot be checked: {err}")))?;
    confined_in(workspace, raw, &denied)
}

/// `confined` against an explicit denied list. The path and each denied path are compared in
/// both their spelled and their real form, so neither a link to a denied file nor a linked
/// prefix such as `/tmp` gets around the list. The real path is what the client receives.
fn confined_in(workspace: &Path, raw: &str, denied: &[String]) -> Result<String, ToolOutput> {
    let forms = |path: &Path| {
        resolve_existing_or_lexical(path)
            .map_err(|err| ToolOutput::error(format!("path {raw} cannot be checked: {err}")))
    };
    let (lexical, canonical) = forms(&resolve(workspace, raw)?)?;
    for entry in denied {
        let (denied_lex, denied_can) = forms(Path::new(entry))?;
        let hit = [&lexical, &canonical]
            .iter()
            .any(|p| p.starts_with(&denied_lex) || p.starts_with(&denied_can));
        if hit {
            return Err(ToolOutput::error(format!("path {raw} is a protected path")));
        }
    }
    canonical
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| ToolOutput::error(format!("path {raw} is not UTF-8")))
}

/// Ends a client terminal when the call ends. A call dropped before the command exited, as by
/// a cancel, kills the command first. Both requests leave at once, so nothing waits on a
/// client that may already be gone.
struct TerminalLease {
    peer: Peer,
    target: Value,
    exited: bool,
}

impl Drop for TerminalLease {
    fn drop(&mut self) {
        if !self.exited {
            self.peer
                .request_detached("terminal/kill", self.target.clone());
        }
        self.peer
            .request_detached("terminal/release", self.target.clone());
    }
}

fn string_list(value: Option<&Value>) -> Result<Vec<String>, ToolOutput> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let items = value
        .as_array()
        .ok_or_else(|| ToolOutput::error("`args` must be an array of strings"))?;
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| ToolOutput::error("`args` must be an array of strings"))
        })
        .collect()
}

impl ClientTool {
    async fn run(&self, args: Value, ctx: &ToolCtx) -> Result<ToolOutput, ToolOutput> {
        let session = self
            .session
            .get()
            .ok_or_else(|| ToolOutput::error("the session is not open yet"))?
            .clone();
        let call = |method: &'static str, params: Value, limit: Option<Duration>| {
            let peer = self.peer.clone();
            async move {
                peer.request(method, params, limit)
                    .await
                    .map_err(|err| ToolOutput::error(format!("{method}: {}", err.message)))
            }
        };
        match self.op {
            Op::Read => {
                let path = confined(&ctx.workspace, text(&args, "path")?)?;
                let mut params = json!({ "sessionId": session, "path": path });
                for key in ["line", "limit"] {
                    if let Some(n) = args.get(key).and_then(Value::as_u64) {
                        params[key] = json!(n);
                    }
                }
                let result = call("fs/read_text_file", params, Some(CLIENT_CALL_TIMEOUT)).await?;
                let content = result
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ToolOutput::error("fs/read_text_file returned no content"))?;
                Ok(ToolOutput::ok(content))
            }
            Op::Write => {
                let path = confined(&ctx.workspace, text(&args, "path")?)?;
                let content = text(&args, "content")?;
                let params = json!({ "sessionId": session, "path": path, "content": content });
                call("fs/write_text_file", params, Some(CLIENT_CALL_TIMEOUT)).await?;
                Ok(ToolOutput {
                    content: format!("wrote {} bytes to {path}", content.len()),
                    is_error: false,
                    file_path: Some(path),
                    sandbox: None,
                })
            }
            Op::Terminal => {
                let command = text(&args, "command")?;
                let argv = string_list(args.get("args"))?;
                let params = json!({
                    "sessionId": session,
                    "command": command,
                    "args": argv,
                    "cwd": ctx.workspace.to_string_lossy(),
                });
                let created = call("terminal/create", params, Some(CLIENT_CALL_TIMEOUT)).await?;
                let id = created
                    .get("terminalId")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ToolOutput::error("terminal/create returned no terminalId"))?
                    .to_owned();
                let target = json!({ "sessionId": session, "terminalId": id });
                let mut lease = TerminalLease {
                    peer: self.peer.clone(),
                    target: target.clone(),
                    exited: false,
                };
                let exit = call("terminal/wait_for_exit", target.clone(), None).await?;
                lease.exited = true;
                let output = call("terminal/output", target, Some(CLIENT_CALL_TIMEOUT)).await?;
                drop(lease);
                let code = exit.get("exitCode").and_then(Value::as_i64);
                let mut body = output
                    .get("output")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                if output.get("truncated").and_then(Value::as_bool) == Some(true) {
                    body.push_str("\n[output truncated by the client]");
                }
                match (code, exit.get("signal").and_then(Value::as_str)) {
                    (Some(code), _) => body.push_str(&format!("\n[exit code {code}]")),
                    (None, Some(signal)) => body.push_str(&format!("\n[killed by {signal}]")),
                    (None, None) => {}
                }
                Ok(ToolOutput {
                    content: body,
                    is_error: code != Some(0),
                    file_path: None,
                    sandbox: None,
                })
            }
        }
    }
}

impl Tool for ClientTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move { self.run(args, ctx).await.unwrap_or_else(|err| err) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn confined_refuses_denied_paths_and_links_to_them() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir(root.join(".ssh")).unwrap();
        std::fs::write(root.join(".ssh/id_rsa"), "synthetic key").unwrap();
        std::fs::write(root.join("ok.txt"), "fine").unwrap();
        std::os::unix::fs::symlink(root.join(".ssh/id_rsa"), root.join("notes.txt")).unwrap();
        let denied = vec![dir.path().join(".ssh").to_str().unwrap().to_owned()];
        for raw in [".ssh/id_rsa", "notes.txt", "../outside"] {
            assert!(confined_in(dir.path(), raw, &denied).is_err(), "{raw}");
        }
        let ok = confined_in(dir.path(), "ok.txt", &denied).unwrap();
        assert_eq!(ok, root.join("ok.txt").to_str().unwrap());
    }
}
