//! Run one bounded JSON-RPC exchange in the core OS sandbox.
//!
//! Each invocation starts a fresh worker and closes stdin after its request. The worker
//! writes one response and exits. The `initialize` result lists its capabilities and tool
//! descriptions. A `tool.invoke` result reports content and an optional error flag.
//! A `guard.decide` result reports a decision and an optional reason.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Child;
use uuid::Uuid;
use vf_harness_proto::ext::{
    PluginCapabilities, PluginRunner, RpcId, RpcRequest, RpcResponse, SandboxMode,
};

#[cfg(unix)]
use crate::builtin::tools::signal_process_group;
use crate::builtin::tools::{PROCESS_GROUP_GRACE, kill_process_group, terminate_process_group};
#[cfg(unix)]
pub(crate) use crate::builtin::tools::wait_for_group_leader as wait_for_service_exit;

#[cfg(not(unix))]
pub(crate) async fn wait_for_service_exit(_pgid: u32) -> io::Result<()> {
    std::future::pending().await
}
use crate::sandbox::{
    PROVIDER_RUNNER_FAILURE_CODE, SandboxBackend, SandboxKind, SandboxPolicy, prepare_command,
};

use super::decl::Rules;
use super::hooks::{HookFailure, HookPoint, LifecycleHook};
use super::loop_driver::{Directive, DriverInput, LoopDriver};
use super::manifest::{Manifest, is_guard_point};
use super::reload::{PluginGate, SpawnFailure};
use super::state::{StatePatch, StateSnapshot};
use super::{
    BoxFuture, GuardInput, Principal, Tool, ToolCtx, ToolDecision, ToolGuard, ToolOutput, ToolSpec, ToolExtras,
    Verdict,
};

pub(crate) use crate::jsonrpc_stdio::MAX_PLUGIN_RPC_FRAME_BYTES as MAX_FRAME;
use crate::jsonrpc_stdio::{FrameReadError, InboundFrame, OversizePolicy, encode_jsonl, read_jsonl_frame};

pub(crate) enum Launcher<'a> {
    Command(&'a [String]),
    JsWorker {
        program: PathBuf,
        max_interrupt_polls: Option<u64>,
    },
}

pub(crate) struct Process {
    program: PathBuf,
    args: Vec<String>,
    _staged: StagedEntry,
    gate: Arc<PluginGate>,
    policy: SandboxPolicy,
    probe_policy: SandboxPolicy,
    timeout: Duration,
    backend: Arc<dyn SandboxBackend>,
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
    pub(crate) fn spec(self, class: vf_harness_proto::ext::PluginToolClass) -> ToolSpec {
        ToolSpec {
            name: self.name,
            description: self.description,
            parameters: self.parameters,
            class: super::reload::plugin_exec_class(class),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolReply {
    content: String,
    #[serde(default)]
    is_error: bool,
    #[serde(default)]
    state_patch: StatePatch,
    #[serde(default)]
    attachments: Vec<vf_harness_proto::tree::ToolAttachment>,
    #[serde(alias = "task")]
    backend_task: Option<vf_harness_proto::jobs::BackendTaskSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GuardReply {
    decision: ToolDecision,
    #[serde(default)]
    reason: String,
}

/// Resolves the command tool's write ceiling for execution and permission display.
pub(crate) fn process_tool_policy(
    core_policy: &SandboxPolicy,
    workspace: &Path,
    manifest: &Manifest,
) -> io::Result<SandboxPolicy> {
    let absolute_path = |path: &Path| {
        path.canonicalize()?
            .into_os_string()
            .into_string()
            .map_err(|_| io::Error::other("sandbox workspace path must be UTF-8"))
    };
    let mut ceiling = match (&manifest.runner, manifest.capabilities.sandbox) {
        (PluginRunner::Command { .. }, Some(SandboxMode::WorkspaceWrite)) => {
            SandboxPolicy::workspace_write(absolute_path(workspace)?)
        }
        _ => SandboxPolicy::read_only(),
    };
    ceiling.allow_network = manifest.capabilities.network.as_ref().is_some_and(|net| net.raw_sockets);
    let mut core_policy = core_policy.clone();
    if core_policy.mode == SandboxMode::WorkspaceWrite
        && let Some(root) = &core_policy.workspace_root
    {
        core_policy.workspace_root = Some(absolute_path(Path::new(root))?);
    }
    Ok(core_policy.tighten(&ceiling))
}

impl Process {
    pub(crate) fn new(
        entry: &[u8],
        launcher: Launcher<'_>,
        gate: Arc<PluginGate>,
        policy: SandboxPolicy,
        timeout: Duration,
        backend: Arc<dyn SandboxBackend>,
    ) -> io::Result<Self> {
        let (staged, program, args, rpc_timeout) = match launcher {
            Launcher::Command(args) => {
                let staged = StagedEntry::new(entry, "entry", 0o500)?;
                let program = staged.path.clone();
                (staged, program, args.to_vec(), timeout)
            }
            Launcher::JsWorker {
                program,
                max_interrupt_polls,
            } => {
                let staged = StagedEntry::new(entry, "entry.js", 0o400)?;
                let inner = crate::js_worker::interrupt_budget(timeout);
                let mut args = vec![
                    "js-worker".into(),
                    "--timeout-ms".into(),
                    inner.as_millis().to_string(),
                ];
                if let Some(polls) = max_interrupt_polls {
                    args.push("--max-interrupt-polls".into());
                    args.push(polls.to_string());
                }
                args.push("--".into());
                args.push(
                    staged
                        .path
                        .to_str()
                        .ok_or_else(|| io::Error::other("staged plugin path must be UTF-8"))?
                        .to_owned(),
                );
                let outer = crate::js_worker::host_rpc_timeout(inner);
                (staged, program, args, outer)
            }
        };
        Ok(Self {
            program,
            args,
            _staged: staged,
            gate,
            probe_policy: policy.tighten(&SandboxPolicy::read_only()),
            policy,
            timeout: rpc_timeout,
            backend,
        })
    }

    pub(crate) fn cap_timeout(mut self, limit: Duration) -> Self {
        self.timeout = self.timeout.min(limit);
        self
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
        state: Option<&StateSnapshot>,
    ) -> Result<(String, StatePatch), String> {
        let reply = self.invoke_reply(tool, input, probe, state, false).await?;
        Ok((reply.content, reply.state_patch))
    }

    async fn invoke_reply(
        &self, tool: &str, input: Value, probe: bool, state: Option<&StateSnapshot>, ui: bool,
    ) -> Result<ToolReply, String> {
        let policy = if probe {
            &self.probe_policy
        } else {
            &self.policy
        };
        let outcome = self
            .rpc(
                "tool.invoke",
                with_state(json!({ "name": tool, "input": input }), state),
                policy,
            )
            .await
            .and_then(|result| {
                if !ui && state.is_none() && result.get("state_patch").is_some() {
                    return Err(RpcFailure::Execution(
                        "tool does not have writable state".into(),
                    ));
                }
                serde_json::from_value::<ToolReply>(result)
                    .map_err(|err| RpcFailure::Execution(err.to_string()))
            })
            .and_then(|reply| {
                if reply.is_error && !ui {
                    Err(RpcFailure::Execution(reply.content))
                } else {
                    Ok(reply)
                }
            });
        if probe {
            self.record_failure(&outcome);
        } else {
            match &outcome {
                Ok(reply) => self.gate.record(!reply.is_error),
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
        stop_at_deny: bool,
    ) -> Result<Verdict, RpcFailure> {
        let mut merged = Verdict {
            decision: ToolDecision::Allow,
            reason: String::new(),
        };
        for point in points {
            let mut input = params.clone();
            input["point"] = json!(point);
            let result = self.rpc("guard.decide", input, &self.probe_policy).await?;
            let reply: GuardReply =
                serde_json::from_value(result).map_err(|err| err.to_string())?;
            if reply.decision > merged.decision {
                merged = Verdict {
                    decision: reply.decision,
                    reason: reply.reason,
                };
            }
            if stop_at_deny && merged.decision == ToolDecision::Deny {
                break;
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
                false,
            )
            .await;
        self.record_failure(&outcome);
        outcome.map(|_| ()).map_err(|err| err.to_string())
    }

    pub(crate) fn gate(&self) -> &super::reload::PluginGate {
        &self.gate
    }

    pub(crate) async fn spawn(&self, one_shot: Option<&SandboxPolicy>) -> Result<Child, RpcFailure> {
        self.gate.check_source()?;
        let policy = one_shot.unwrap_or(&self.policy);
        let stderr = if one_shot.is_some() { Stdio::null() } else { Stdio::piped() };
        let kind = self.backend.kind();
        if kind == SandboxKind::Unavailable {
            return Err(RpcFailure::Unavailable(
                "plugin sandbox is unavailable".into(),
            ));
        }
        let mut command = prepare_command(
            self.backend.as_ref(),
            &self.program,
            &self.args,
            &self.gate.workspace,
            &[],
            policy,
        )
        .and_then(|prepared| prepared.into_command())
        .map_err(|err| RpcFailure::Unavailable(err.to_string()))?;

        // Build the environment from the fixed system path and core sandbox policy.
        command
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr);
        if let Some(root) = policy.workspace_root.as_deref()
            && policy.mode == SandboxMode::WorkspaceWrite
            && !kind.is_provider()
        {
            command.env("TMPDIR", root);
        }
        let processes = &self.gate.processes;
        tokio::select! {
            biased;
            _ = processes.closed.cancelled() => Err(RpcFailure::Inactive),
            child = self.gate.spawn(&mut command, kind) => child.map_err(Into::into),
        }
    }

    async fn rpc(
        &self,
        method: &str,
        params: Value,
        policy: &SandboxPolicy,
    ) -> Result<Value, RpcFailure> {
        let id = RpcId::Num(1.into());
        let request = encode_jsonl(&RpcRequest::new(id.clone(), method, params))
            .map_err(|err| err.to_string())?;
        if request.len() > MAX_FRAME {
            return Err(RpcFailure::Unavailable(
                "plugin request exceeds its frame limit".into(),
            ));
        }
        let kind = self.backend.kind();
        let processes = &self.gate.processes;
        let tracked = processes.track()?;
        let child = self.spawn(Some(policy)).await?;
        let mut group = ProcessGroup::new(child);
        group.tracked = Some(tracked);
        let child = group.child();
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "plugin stdin is unavailable".to_owned())?;
        let mut stdout = BufReader::new(child.stdout.take()
            .ok_or_else(|| "plugin stdout is unavailable".to_owned())?);

        let exchange = tokio::time::timeout(self.timeout, async {
            let read = async {
                let mut frame = match read_jsonl_frame(&mut stdout, &mut Vec::new(), MAX_FRAME, OversizePolicy::Disconnect).await {
                    Ok(InboundFrame::Line(frame)) => frame,
                    Err(FrameReadError::Eof) => Vec::new(),
                    Err(FrameReadError::Io(err)) => return Err(err),
                    _ => return Err(io::Error::other("plugin response exceeds its frame limit")),
                };
                // A one-shot plugin must produce exactly one reply and then exit.
                let remaining = MAX_FRAME + 1 - frame.len();
                stdout.take(remaining as u64).read_to_end(&mut frame).await?;
                Ok::<_, io::Error>(frame)
            };
            let write = async {
                let result = match stdin.write_all(&request).await {
                    Ok(()) => stdin.shutdown().await,
                    Err(err) => Err(err),
                };
                drop(stdin);
                match result {
                    Ok(()) => Ok(None),
                    Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(Some(err)),
                    Err(err) => Err(err),
                }
            };
            let (frame, broken_pipe) = tokio::try_join!(read, write)?;
            if frame.len() > MAX_FRAME {
                return Err(io::Error::other("plugin response exceeds its frame limit"));
            }
            let status = child.wait().await?;
            Ok((frame, status, broken_pipe))
        });
        let (response, status, broken_pipe) = tokio::select! {
            biased;
            _ = processes.closed.cancelled() => return Err(RpcFailure::Inactive),
            result = exchange => result
                .map_err(|_| "plugin request timed out".to_owned())?
                .map_err(|err| err.to_string())?,
        };
        group.disarm();
        check_rpc_exit(kind, status, broken_pipe)?;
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

fn check_rpc_exit(
    kind: SandboxKind,
    status: ExitStatus,
    broken_pipe: Option<io::Error>,
) -> Result<(), RpcFailure> {
    if kind.is_provider() {
        match status.code() {
            Some(PROVIDER_RUNNER_FAILURE_CODE) => {
                return Err(RpcFailure::Unavailable(
                    "plugin sandbox provider failed".into(),
                ));
            }
            None => {
                return Err(RpcFailure::Unavailable(
                    "plugin sandbox provider terminated without an exit code".into(),
                ));
            }
            _ => {}
        }
    }
    if let Some(err) = broken_pipe {
        return Err(RpcFailure::Execution(err.to_string()));
    }
    if !status.success() {
        return Err(RpcFailure::Execution("plugin exited unsuccessfully".into()));
    }
    Ok(())
}

fn with_state(mut params: Value, state: Option<&StateSnapshot>) -> Value {
    if let Some(state) = state {
        params["state"] = json!(state);
    }
    params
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

impl From<SpawnFailure> for RpcFailure {
    fn from(failure: SpawnFailure) -> Self {
        match failure {
            SpawnFailure::Inactive => Self::Inactive,
            SpawnFailure::Unavailable(message) => Self::Unavailable(message),
            provider @ SpawnFailure::ProviderStart(_) => Self::Unavailable(provider.to_string()),
            SpawnFailure::Execution(message) => Self::Execution(message),
        }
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

impl From<RpcFailure> for HookFailure {
    fn from(failure: RpcFailure) -> Self {
        match failure {
            RpcFailure::Inactive => Self::Inactive,
            RpcFailure::Unavailable(message) => Self::Unavailable(message),
            RpcFailure::Execution(message) => Self::Execution(message),
        }
    }
}

pub(crate) struct ProcessTool {
    pub runner: Arc<Process>,
    pub spec: ToolSpec,
    pub supports_state: bool,
    pub image_tasks: bool,
}

impl Tool for ProcessTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move { self.call_with_state(args, ctx, None).await.0 })
    }

    fn call_ui<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, (ToolOutput, bool)> {
        Box::pin(async move {
            if self.runner.gate.scope_root().is_some_and(|root| ctx.workspace != root) {
                return (ToolOutput::error("plugin tool belongs to another workspace"), false);
            }
            match self.runner.invoke_reply(&self.spec.name, args, false, None, true).await {
                Ok(reply) => (ToolOutput { is_error: reply.is_error, ..ToolOutput::ok(reply.content) }, reply.backend_task.is_some()),
                Err(error) => (ToolOutput::error(error), false),
            }
        })
    }

    fn state_owner(&self) -> Option<&str> {
        self.supports_state
            .then_some(self.runner.gate.plugin_id.as_str())
    }

    fn call_with_state<'a>(
        &'a self, args: Value, ctx: &'a ToolCtx, state: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch)> {
        Box::pin(async move {
            let (out, patch, _) = self.call_with_extras(args, ctx, state).await;
            (out, patch)
        })
    }

    fn call_with_extras<'a>(
        &'a self, args: Value, ctx: &'a ToolCtx, state: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)> {
        Box::pin(async move {
            let error = |message| (ToolOutput::error(message), StatePatch::default(), ToolExtras::default());
            if self.runner.gate.scope_root().is_some_and(|root| !ctx.workspace.canonicalize().is_ok_and(|path| path == root)) {
                return error("plugin tool belongs to another workspace".into());
            }
            let state = state.filter(|_| self.supports_state);
            match self.runner.invoke_reply(&self.spec.name, args, false, state, false).await {
                Ok(reply) if reply.backend_task.as_ref().is_some_and(|task| !self.image_tasks || !task.valid()) => {
                    error("plugin returned an undeclared or invalid backend task".into())
                }
                Ok(reply) => (ToolOutput::ok(reply.content), reply.state_patch,
                    ToolExtras { attachments: reply.attachments, backend_task: reply.backend_task }),
                Err(message) => error(message),
            }
        })
    }
}

pub(crate) struct ProcessHook {
    pub runner: Arc<Process>,
    pub point: HookPoint,
    pub supports_state: bool,
}

impl LifecycleHook for ProcessHook {
    fn point(&self) -> HookPoint {
        self.point
    }

    fn supports_state(&self) -> bool {
        self.supports_state
    }

    fn call<'a>(
        &'a self,
        input: Value,
        state: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, Result<Value, HookFailure>> {
        Box::pin(async move {
            let params = with_state(
                json!({ "point": self.point.as_str(), "input": input }),
                state,
            );
            let outcome = self
                .runner
                .rpc("hook.invoke", params, &self.runner.probe_policy)
                .await;
            self.runner.gate.check_enabled()?;
            outcome.map_err(HookFailure::from)
        })
    }

    fn record(&self, success: bool) {
        self.runner.gate.record(success);
    }
}

pub(crate) struct ProcessDriver {
    pub runner: Arc<Process>,
}

impl LoopDriver for ProcessDriver {
    fn available(&self) -> bool {
        self.runner.gate.check_source().is_ok()
    }

    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            let outcome = self
                .runner
                .rpc("driver.next", json!(input), &self.runner.probe_policy)
                .await
                .and_then(|reply| {
                    let directive: Directive =
                        serde_json::from_value(reply).map_err(|err| err.to_string())?;
                    directive.validate(input).map_err(str::to_owned)?;
                    Ok(directive)
                });
            match &outcome {
                Ok(_) => self.runner.gate.record(true),
                Err(RpcFailure::Execution(_)) => self.runner.gate.record(false),
                _ => {}
            }
            outcome.map_err(|err| err.to_string())
        })
    }
}

/// A plugin's declarative and process guards share one health outcome per tool call.
pub(crate) struct PluginGuard {
    pub gate: Arc<PluginGate>,
    pub rules: Arc<Rules>,
    pub process: Option<(Arc<Process>, Vec<String>)>,
}

impl PluginGuard {
    fn process_votes(
        runner: &Process,
        points: &[String],
        input: &GuardInput<'_>,
        ancestors: &[Principal],
    ) -> Result<Vec<Verdict>, RpcFailure> {
        // The guard entry point is synchronous even on a single-thread runtime.
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .spawn_scoped(scope, || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|err| RpcFailure::Unavailable(err.to_string()))?
                        .block_on(async {
                            let mut votes = Vec::with_capacity(ancestors.len() + 1);
                            for principal in ancestors.iter().chain([input.principal]) {
                                let params = json!({
                                    "principal": principal.label(),
                                    "tool": input.tool,
                                    "class": input.class,
                                    "args": input.args,
                                });
                                let vote =
                                    runner.guard(points, params, !ancestors.is_empty()).await?;
                                let deny = vote.decision == ToolDecision::Deny;
                                votes.push(vote);
                                if deny {
                                    break;
                                }
                            }
                            Ok(votes)
                        })
                })
                .map_err(|err| RpcFailure::Unavailable(err.to_string()))?
                .join()
                .map_err(|_| RpcFailure::Unavailable("plugin guard worker stopped".into()))?
        })
    }
}

impl ToolGuard for PluginGuard {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(self
            .verdict(input)?
            .map_or(ToolDecision::Allow, |verdict| verdict.decision))
    }

    fn verdict(&self, input: &GuardInput<'_>) -> Result<Option<Verdict>, String> {
        let mut verdict = None;
        self.verdict_for_lineage(input, &[], &mut |_, vote| verdict = Some(vote))?;
        Ok(verdict)
    }

    fn verdict_for_lineage(
        &self,
        input: &GuardInput<'_>,
        ancestors: &[Principal],
        visit: &mut dyn FnMut(usize, Verdict),
    ) -> Result<(), String> {
        if !self.gate.enabled().map_err(|err| err.to_string())? {
            return Ok(());
        }
        let (report, rules_failed) = self.rules.evaluate(None, Some(input.tool), input.args);
        let rule_vote = report
            .matches
            .into_iter()
            .find(|rule| rule.decision == report.decision)
            .map(|rule| Verdict {
                decision: rule.decision,
                reason: rule.reason,
            });
        if !ancestors.is_empty()
            && let Some(vote) = &rule_vote
            && vote.decision == ToolDecision::Deny
        {
            self.gate.record(!rules_failed);
            visit(0, vote.clone());
            return Ok(());
        }

        let mut process_votes = Vec::new().into_iter();
        let mut health = rule_vote.as_ref().map(|_| !rules_failed);
        if let Some((runner, points)) = &self.process {
            match Self::process_votes(runner, points, input, ancestors) {
                Ok(votes) => {
                    process_votes = votes.into_iter();
                    health = Some(!rules_failed);
                }
                Err(RpcFailure::Inactive) => {
                    health = rules_failed.then_some(false);
                }
                Err(err) => {
                    if rules_failed || matches!(err, RpcFailure::Execution(_)) {
                        self.gate.record(false);
                    }
                    if let Some(vote) = rule_vote.filter(|vote| vote.decision == ToolDecision::Deny)
                    {
                        visit(0, vote);
                        return Ok(());
                    }
                    return Err(err.to_string());
                }
            }
        }
        if let Some(success) = health {
            self.gate.record(success);
        }
        for index in 0..=ancestors.len() {
            let vote = match (rule_vote.as_ref(), process_votes.next()) {
                (Some(rule), Some(process)) if process.decision > rule.decision => process,
                (Some(rule), _) => rule.clone(),
                (None, Some(process)) => process,
                (None, None) => break,
            };
            let deny = vote.decision == ToolDecision::Deny;
            visit(index, vote);
            if deny {
                break;
            }
        }
        Ok(())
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

pub(crate) struct StagedEntry {
    directory: PathBuf,
    pub(crate) path: PathBuf,
}

impl StagedEntry {
    #[cfg(unix)]
    pub(crate) fn new(bytes: &[u8], name: &str, mode: u32) -> io::Result<Self> {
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
    pub(crate) fn new(_bytes: &[u8], _name: &str, _mode: u32) -> io::Result<Self> {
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

/// Forces termination if the asynchronous reaper is dropped during shutdown.
struct Escalate(Option<u32>);

impl Drop for Escalate {
    fn drop(&mut self) {
        if let Some(pgid) = self.0 {
            kill_process_group(pgid);
        }
    }
}

#[derive(Default)]
pub(crate) struct ProcessScope {
    pub(crate) closed: tokio_util::sync::CancellationToken,
    tasks: tokio_util::task::TaskTracker,
}

impl ProcessScope {
    pub(crate) fn track(&self) -> Result<tokio_util::task::task_tracker::TaskTrackerToken, RpcFailure> {
        let token = self.tasks.token();
        if self.closed.is_cancelled() {
            return Err(RpcFailure::Inactive);
        }
        Ok(token)
    }

    pub(crate) async fn shutdown(&self) {
        self.closed.cancel();
        self.tasks.close();
        self.tasks.wait().await;
    }
}

/// Owns a child launched as its process group leader.
pub(crate) struct ProcessGroup {
    child: Option<tokio::process::Child>,
    tracked: Option<tokio_util::task::task_tracker::TaskTrackerToken>,
    armed: bool,
}

impl ProcessGroup {
    pub(crate) fn new(child: tokio::process::Child) -> Self {
        Self { child: Some(child), tracked: None, armed: true }
    }

    pub(crate) fn child(&mut self) -> &mut tokio::process::Child {
        self.child.as_mut().expect("process group has a child")
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }

    pub(crate) async fn reap_service(mut self) -> io::Result<ExitStatus> {
        if let Some(pgid) = self.child().id() {
            kill_process_group(pgid);
        }
        let status = self.child().wait().await?;
        self.disarm();
        Ok(status)
    }

    pub(crate) async fn stop(mut self) -> io::Result<()> {
        let child = self.child();
        if let Some(pgid) = child.id() {
            terminate_process_group(pgid, PROCESS_GROUP_GRACE).await;
            let _ = child.start_kill();
        }
        child.wait().await?;
        self.disarm();
        Ok(())
    }
}

impl Drop for ProcessGroup {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let Some(mut child) = self.child.take() else { return };
        let Some(pgid) = child.id() else { return };
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let mut escalate = Escalate(Some(pgid));
            let tracked = self.tracked.take();
            runtime.spawn(async move {
                let _tracked = tracked;
                terminate_process_group(pgid, PROCESS_GROUP_GRACE).await;
                escalate.0.take();
                let _ = child.start_kill();
                let _ = child.wait().await;
            });
        } else {
            #[cfg(unix)]
            if signal_process_group(pgid, libc::SIGTERM) {
                std::thread::sleep(PROCESS_GROUP_GRACE);
                kill_process_group(pgid);
            }
            let _ = child.start_kill();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::process::ExitStatusExt;

    use super::*;

    #[test]
    fn provider_exit_without_code_is_unavailable() {
        let status = ExitStatus::from_raw(libc::SIGTERM);
        assert!(matches!(
            check_rpc_exit(SandboxKind::Container, status, None),
            Err(RpcFailure::Unavailable(reason))
                if reason == "plugin sandbox provider terminated without an exit code"
        ));
    }

    #[test]
    fn a_staged_entry_removes_its_own_directory_and_no_other() {
        let staged = [b"first", b"other"].map(|body| StagedEntry::new(body, "entry.js", 0o400).unwrap());
        let [first, other] = staged;
        let (directory, path) = (first.directory.clone(), first.path.clone());
        assert_eq!(fs::read(&path).unwrap(), b"first");
        assert_eq!(path.parent(), Some(directory.as_path()));
        drop(first);
        assert!(!directory.exists());
        assert_eq!(fs::read(&other.path).unwrap(), b"other");
    }
}
