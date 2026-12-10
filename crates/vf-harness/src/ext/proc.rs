//! Run one bounded JSON-RPC exchange in the core OS sandbox.
//!
//! Each invocation starts a fresh worker and closes stdin after its request. The worker
//! writes one response and exits. The `initialize` result lists its capabilities and tool
//! descriptions. A `tool.invoke` result reports content and an optional error flag.
//! A `guard.decide` result reports a decision and an optional reason.

use std::fs;
use std::io;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use uuid::Uuid;
use vf_harness_proto::ext::{PluginCapabilities, RpcId, RpcRequest, RpcResponse, SandboxMode};
use vf_harness_proto::tree::ExecClass;

use crate::sandbox::{SandboxKind, SandboxPolicy, default_backend};

use super::manifest::is_guard_point;
use super::reload::PluginGate;
use super::{
    BoxFuture, GuardInput, Tool, ToolCtx, ToolDecision, ToolGuard, ToolOutput, ToolSpec, Verdict,
};

pub(crate) const MAX_FRAME: usize = 256 * 1024;

pub(crate) enum Launcher<'a> {
    Command(&'a [String]),
    JsWorker(PathBuf),
}

pub(crate) struct Process {
    program: PathBuf,
    args: Vec<String>,
    _staged: StagedEntry,
    gate: Arc<PluginGate>,
    policy: SandboxPolicy,
    probe_policy: SandboxPolicy,
    timeout: Duration,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Handshake {
    pub capabilities: PluginCapabilities,
    pub tools: Vec<AdvertisedTool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AdvertisedTool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl AdvertisedTool {
    pub(crate) fn spec(self) -> ToolSpec {
        ToolSpec {
            name: self.name,
            description: self.description,
            parameters: self.parameters,
            class: ExecClass::Plugin,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolReply {
    content: String,
    #[serde(default)]
    is_error: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GuardReply {
    decision: ToolDecision,
    #[serde(default)]
    reason: String,
}

impl Process {
    pub(crate) fn new(
        entry: &[u8],
        launcher: Launcher<'_>,
        gate: Arc<PluginGate>,
        core_policy: &SandboxPolicy,
        requested_mode: Option<SandboxMode>,
        timeout: Duration,
    ) -> io::Result<Self> {
        let workspace = gate
            .workspace
            .to_str()
            .ok_or_else(|| io::Error::other("workspace path must be UTF-8"))?;
        let ceiling = match (&launcher, requested_mode) {
            (Launcher::Command(_), Some(SandboxMode::WorkspaceWrite)) => {
                SandboxPolicy::workspace_write(workspace)
            }
            _ => SandboxPolicy::read_only(),
        };
        let mut core_policy = core_policy.clone();
        if core_policy.mode == SandboxMode::WorkspaceWrite {
            core_policy.workspace_root = Some(match core_policy.workspace_root {
                Some(root) => std::fs::canonicalize(root)?
                    .into_os_string()
                    .into_string()
                    .map_err(|_| io::Error::other("sandbox workspace path must be UTF-8"))?,
                None => workspace.to_owned(),
            });
        }
        let (staged, program, args) = match launcher {
            Launcher::Command(args) => {
                let staged = StagedEntry::new(entry, "entry", 0o500)?;
                let program = staged.path.clone();
                (staged, program, args.to_vec())
            }
            Launcher::JsWorker(program) => {
                let staged = StagedEntry::new(entry, "entry.js", 0o400)?;
                let args = vec![
                    "js-worker".into(),
                    "--timeout-ms".into(),
                    crate::js_worker::interrupt_budget(timeout)
                        .as_millis()
                        .to_string(),
                    "--".into(),
                    staged
                        .path
                        .to_str()
                        .ok_or_else(|| io::Error::other("staged plugin path must be UTF-8"))?
                        .to_owned(),
                ];
                (staged, program, args)
            }
        };
        Ok(Self {
            program,
            args,
            _staged: staged,
            gate,
            policy: core_policy.tighten(&ceiling),
            probe_policy: core_policy.tighten(&SandboxPolicy::read_only()),
            timeout,
        })
    }

    pub(crate) async fn initialize(&self) -> Result<Handshake, String> {
        let outcome = self
            .rpc("initialize", json!({}), &self.probe_policy)
            .await
            .and_then(|result| {
                serde_json::from_value(result).map_err(|err| RpcFailure::Execution(err.to_string()))
            });
        self.record_failure(&outcome);
        outcome.map_err(|err| err.to_string())
    }

    pub(crate) async fn invoke(
        &self,
        tool: &str,
        input: Value,
        probe: bool,
    ) -> Result<String, String> {
        let policy = if probe {
            &self.probe_policy
        } else {
            &self.policy
        };
        let outcome = self
            .rpc(
                "tool.invoke",
                json!({ "name": tool, "input": input }),
                policy,
            )
            .await
            .and_then(|result| {
                serde_json::from_value::<ToolReply>(result)
                    .map_err(|err| RpcFailure::Execution(err.to_string()))
            })
            .and_then(|reply| {
                if reply.is_error {
                    Err(RpcFailure::Execution(reply.content))
                } else {
                    Ok(reply.content)
                }
            });
        if probe {
            self.record_failure(&outcome);
        } else {
            match &outcome {
                Ok(_) => self.gate.record(true),
                Err(RpcFailure::Execution(_)) => self.gate.record(false),
                _ => {}
            }
        }
        outcome.map_err(|err| err.to_string())
    }

    fn record_failure<T>(&self, outcome: &Result<T, RpcFailure>) {
        if matches!(outcome, Err(RpcFailure::Execution(_))) {
            self.gate.record(false);
        }
    }

    async fn guard(
        &self,
        points: &[String],
        params: Value,
        probe: bool,
    ) -> Result<Verdict, RpcFailure> {
        let policy = if probe {
            &self.probe_policy
        } else {
            &self.policy
        };
        let mut merged = Verdict {
            decision: ToolDecision::Allow,
            reason: String::new(),
        };
        for point in points {
            let mut input = params.clone();
            input["point"] = json!(point);
            let result = self.rpc("guard.decide", input, policy).await?;
            let reply: GuardReply =
                serde_json::from_value(result).map_err(|err| err.to_string())?;
            if reply.decision > merged.decision {
                merged = Verdict {
                    decision: reply.decision,
                    reason: reply.reason,
                };
            }
        }
        Ok(merged)
    }

    pub(crate) async fn probe_guard(&self, points: &[String]) -> Result<(), String> {
        let outcome = self
            .guard(
                points,
                json!({
                    "principal": "root:0",
                    "tool": "plugin.synthetic",
                    "class": "plugin",
                    "args": {},
                }),
                true,
            )
            .await;
        self.record_failure(&outcome);
        outcome.map(|_| ()).map_err(|err| err.to_string())
    }

    async fn rpc(
        &self,
        method: &str,
        params: Value,
        policy: &SandboxPolicy,
    ) -> Result<Value, RpcFailure> {
        // Re-read workspace content before each spawn. Execute the already pinned copy so a
        // concurrent rename of the workspace entry cannot change the loaded executable.
        self.gate.check_source()?;
        let id = RpcId::Num(1.into());
        let mut request = serde_json::to_vec(&RpcRequest::new(id.clone(), method, params))
            .map_err(|err| err.to_string())?;
        if request.len() >= MAX_FRAME {
            return Err(RpcFailure::Unavailable(
                "plugin request exceeds its frame limit".into(),
            ));
        }
        request.push(b'\n');
        let backend = default_backend();
        if backend.kind() == SandboxKind::Unavailable {
            return Err(RpcFailure::Unavailable(
                "plugin sandbox is unavailable".into(),
            ));
        }
        let mut command = backend
            .prepare(&self.program, &self.args, &self.gate.workspace, &[], policy)
            .and_then(|prepared| prepared.into_command())
            .map_err(|err| RpcFailure::Unavailable(err.to_string()))?;

        // Build the environment from the fixed system path and core sandbox policy.
        command
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(root) = policy.workspace_root.as_deref()
            && policy.mode == SandboxMode::WorkspaceWrite
        {
            command.env("TMPDIR", root);
        }
        let mut child = self.gate.spawn(&mut command).await?;
        drop(command);
        let mut group = ProcessGroup(child.id());
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "plugin stdin is unavailable".to_owned())?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "plugin stdout is unavailable".to_owned())?
            .take((MAX_FRAME + 1) as u64);

        let response = tokio::time::timeout(self.timeout, async {
            let read = async {
                let mut frame = Vec::new();
                stdout.read_to_end(&mut frame).await?;
                Ok::<_, io::Error>(frame)
            };
            let write = async {
                stdin.write_all(&request).await?;
                stdin.shutdown().await?;
                drop(stdin);
                Ok::<_, io::Error>(())
            };
            let (frame, ()) = tokio::try_join!(read, write)?;
            if frame.len() > MAX_FRAME {
                return Err(io::Error::other("plugin response exceeds its frame limit"));
            }
            let status = child.wait().await?;
            group.0 = None;
            if !status.success() {
                return Err(io::Error::other("plugin exited unsuccessfully"));
            }
            Ok(frame)
        })
        .await
        .map_err(|_| "plugin request timed out".to_owned())?
        .map_err(|err| err.to_string())?;
        drop(group);
        let line = response
            .strip_suffix(b"\n")
            .ok_or_else(|| "plugin response must end in a newline".to_owned())?;
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.contains(&b'\n') || line.contains(&b'\r') {
            return Err("expected one plugin response frame".to_owned().into());
        }
        let shape: Value = serde_json::from_slice(line).map_err(|err| err.to_string())?;
        if shape.get("result").is_some() == shape.get("error").is_some() {
            return Err("plugin response must contain one result or error"
                .to_owned()
                .into());
        }
        let response: RpcResponse = serde_json::from_slice(line).map_err(|err| err.to_string())?;
        if response.jsonrpc != "2.0" || response.id != Some(id) {
            return Err("plugin response did not match its request"
                .to_owned()
                .into());
        }
        match (response.result, response.error) {
            (Some(result), None) => Ok(result),
            (None, Some(error)) => {
                Err(format!("plugin RPC error {}: {}", error.code, error.message).into())
            }
            _ => Err("plugin response must contain one result or error"
                .to_owned()
                .into()),
        }
    }
}

pub(crate) enum RpcFailure {
    Inactive,
    Unavailable(String),
    Execution(String),
}

impl From<String> for RpcFailure {
    fn from(message: String) -> Self {
        Self::Execution(message)
    }
}

impl std::fmt::Display for RpcFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Inactive => f.write_str("plugin grant or health check failed"),
            Self::Unavailable(msg) | Self::Execution(msg) => f.write_str(msg),
        }
    }
}

pub(crate) struct ProcessTool {
    pub runner: Arc<Process>,
    pub spec: ToolSpec,
}

impl Tool for ProcessTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            if !ctx
                .workspace
                .canonicalize()
                .is_ok_and(|path| path == self.runner.gate.workspace)
            {
                return ToolOutput::error("plugin tool belongs to another workspace");
            }
            match self.runner.invoke(&self.spec.name, args, false).await {
                Ok(content) => ToolOutput::ok(content),
                Err(message) => ToolOutput::error(message),
            }
        })
    }
}

pub(crate) struct ProcessGuard {
    pub runner: Arc<Process>,
    pub points: Vec<String>,
}

impl ToolGuard for ProcessGuard {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(self
            .verdict(input)?
            .map_or(ToolDecision::Allow, |verdict| verdict.decision))
    }

    fn verdict(&self, input: &GuardInput<'_>) -> Result<Option<Verdict>, String> {
        let params = json!({
            "principal": input.principal.label(),
            "tool": input.tool,
            "class": input.class,
            "args": input.args,
        });
        // The existing guard trait is synchronous. Drive subprocess IO on a separate runtime so
        // this also works when the caller is on a single-thread runtime.
        let outcome = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .spawn_scoped(scope, || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|err| err.to_string())?
                        .block_on(self.runner.guard(&self.points, params, true))
                })
                .map_err(|err| err.to_string())?
                .join()
                .map_err(|_| "plugin guard worker stopped".to_owned())?
        });
        match outcome {
            Ok(verdict) => {
                self.runner.gate.record(true);
                Ok(Some(verdict))
            }
            Err(RpcFailure::Execution(message)) => {
                self.runner.gate.record(false);
                Err(message)
            }
            Err(RpcFailure::Unavailable(message)) => Err(message),
            Err(RpcFailure::Inactive) => Ok(None),
        }
    }
}

pub(crate) fn process_points(capabilities: &PluginCapabilities) -> Vec<String> {
    capabilities
        .points
        .iter()
        .filter(|point| is_guard_point(point))
        .cloned()
        .collect()
}

struct StagedEntry {
    directory: PathBuf,
    path: PathBuf,
}

impl StagedEntry {
    #[cfg(unix)]
    fn new(bytes: &[u8], name: &str, mode: u32) -> io::Result<Self> {
        use std::io::Write;
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        let directory = std::env::temp_dir()
            .canonicalize()?
            .join(format!("vf-plugin-{}", Uuid::new_v4()));
        fs::DirBuilder::new().mode(0o700).create(&directory)?;
        let staged = Self {
            path: directory.join(name),
            directory,
        };
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(&staged.path)?
            .write_all(bytes)?;
        Ok(staged)
    }

    #[cfg(not(unix))]
    fn new(_bytes: &[u8], _name: &str, _mode: u32) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "plugin process isolation is unavailable",
        ))
    }
}

impl Drop for StagedEntry {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_dir(&self.directory);
    }
}

struct ProcessGroup(Option<u32>);

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

impl Drop for ProcessGroup {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(id) = self
            .0
            .and_then(|id| i32::try_from(id).ok())
            .filter(|&id| id > 1)
        {
            const SIGKILL: i32 = 9;
            // SAFETY: This group id came from a child spawned as its own group leader.
            unsafe { kill(-id, SIGKILL) };
        }
    }
}
