//! Validate and publish complete plugin candidates against one registry revision.

use std::collections::{BTreeSet, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use serde::Serialize;
use serde_json::Value;
use tokio::process::{Child, Command};
use vf_harness_proto::ext::{Origin, PluginRunner, SandboxMode};

use crate::sandbox::{
    RunPolicy, SandboxBackend, SandboxKind, SandboxPolicy, default_backend, effective_run_policy,
};

use super::breaker::{CircuitBreaker, Health};
use super::decl::{CliTemplateTool, Rules, TryReport};
use super::hooks::HookPoint;
use super::manifest::{Diagnostic, Manifest, SelfTest, is_guard_point};
use super::proc::{
    Launcher, PluginGuard, Process, ProcessDriver, ProcessHook, ProcessTool, RpcFailure,
    process_points, process_tool_policy,
};
use super::services::Service;
use super::trust::{PluginContent, TrustStore};
use super::{Contribution, Item, Registry, RegistrySnapshot};

/// Host-owned trust, health and sandbox policy for plugins.
#[derive(Clone)]
pub struct PluginHost {
    trust: Arc<TrustStore>,
    breakers: Arc<Mutex<HashMap<PathBuf, Arc<CircuitBreaker>>>>,
    pub(crate) processes: Arc<super::proc::ProcessScope>,
    policy: Option<SandboxPolicy>,
    timeout: Duration,
    handshake_timeout: Option<Duration>,
    js_worker: Option<PathBuf>,
    js_interrupt_polls: Option<u64>,
    pub(crate) backend: Arc<dyn SandboxBackend>,
}

impl PluginHost {
    pub fn new(trust: Arc<TrustStore>, policy: SandboxPolicy) -> Self {
        Self {
            trust,
            breakers: Arc::default(),
            processes: Arc::default(),
            policy: Some(policy),
            timeout: Duration::from_secs(2),
            handshake_timeout: None,
            js_worker: None,
            js_interrupt_polls: None,
            backend: Arc::from(default_backend()),
        }
    }

    /// Resolve the default writable root from each session workspace.
    pub fn for_workspaces(trust: Arc<TrustStore>) -> Self {
        Self {
            policy: None,
            ..Self::new(trust, SandboxPolicy::read_only())
        }
    }

    pub(crate) fn for_kernel(&self) -> Self {
        Self { processes: Arc::default(), ..self.clone() }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.clamp(Duration::from_millis(1), Duration::from_secs(10));
        self
    }

    pub fn with_handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = Some(timeout.clamp(Duration::from_millis(1), Duration::from_secs(30)));
        self
    }

    /// Use a host-supplied harness binary, for example from an integration test.
    pub fn with_js_worker(mut self, path: impl Into<PathBuf>) -> Self {
        self.js_worker = Some(path.into());
        self
    }

    /// Override the QuickJS interrupt poll budget per call.
    pub fn with_js_interrupt_polls(mut self, polls: u64) -> Self {
        self.js_interrupt_polls = Some(polls.max(1));
        self
    }

    pub fn with_sandbox_backend(mut self, backend: Arc<dyn SandboxBackend>) -> Self {
        self.backend = backend;
        self
    }

    fn js_worker_exe(&self) -> io::Result<PathBuf> {
        let path = match &self.js_worker {
            Some(path) => path.clone(),
            None => resolve_js_worker_exe(&std::env::current_exe()?)?,
        };
        let path = path.canonicalize().map_err(|err| {
            io::Error::other(format!(
                "cannot resolve the JavaScript worker executable: {err}"
            ))
        })?;
        if !path.is_file() {
            return Err(io::Error::other(
                "JavaScript worker executable is not a file",
            ));
        }
        Ok(path)
    }

    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    pub(crate) fn trusted(&self, workspace: &Path, id: &str, hash: &str) -> io::Result<bool> {
        self.trust.is_trusted(workspace, id, hash)
    }

    pub(crate) fn previous_version(
        &self,
        workspace: &Path,
        id: &str,
        hash: &str,
    ) -> io::Result<Option<(String, u64)>> {
        self.trust.previous_version(workspace, id, hash)
    }

    /// The boundary plugin processes of `workspace` run under. It is part of the policy revision.
    pub(crate) fn policy_for(&self, workspace: &Path) -> io::Result<SandboxPolicy> {
        self.run_boundary(workspace, RunPolicy::HOST)
    }

    /// The boundary of a run with preset `run` in `workspace`, under the same host ceiling as
    /// the plugin processes, so the two compare as like for like.
    pub(crate) fn run_boundary(
        &self,
        workspace: &Path,
        run: RunPolicy,
    ) -> io::Result<SandboxPolicy> {
        effective_run_policy(self.policy.as_ref(), run, &workspace.canonicalize()?)
            .map_err(io::Error::other)
    }

    pub fn breaker_for(&self, workspace: &Path) -> io::Result<Arc<CircuitBreaker>> {
        let workspace = workspace.canonicalize()?;
        Ok(self
            .breakers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(workspace)
            .or_default()
            .clone())
    }
}

pub(crate) enum ReloadAuthorization<'a> {
    Stored,
    Workspace,
    Confirmed {
        id: &'a str,
        hash: &'a str,
        cancelled: tokio::sync::watch::Receiver<bool>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReloadStage {
    StaticValidation,
    Handshake,
    SelfTest,
    Publication,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ReloadRollback {
    pub stage: ReloadStage,
    pub retained_revision: u64,
    pub diagnostic: Diagnostic,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Reloaded {
    pub revision: u64,
    pub content_hash: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct PluginDoc {
    pub manifest: Manifest,
    pub content_hash: String,
    pub trusted: bool,
    pub health: Health,
    pub has_surfaces: bool,
}

/// Static declarations from a workspace candidate. Preview has no registration or process access.
pub struct PluginPreview {
    pub manifest: Manifest,
    pub content_hash: String,
    pub(crate) has_surfaces: bool,
    rules: Rules,
}

impl PluginPreview {
    pub fn read(workspace: &Path, directory: &Path) -> Result<Self, Diagnostic> {
        let content = PluginContent::read(workspace, directory)?;
        let manifest = content.validated.manifest;
        let rules = Rules::new(
            manifest.id.clone(),
            manifest.rules.clone(),
            content.validated.predicates,
        );
        Ok(Self {
            manifest,
            content_hash: content.hash,
            has_surfaces: !content.surfaces.is_empty(),
            rules,
        })
    }

    pub fn plugin_try(&self, point: &str, tool: Option<&str>, input: &Value) -> TryReport {
        self.rules.evaluate(Some(point), tool, input).0
    }
}

pub(crate) struct PluginGate {
    pub(crate) processes: Arc<super::proc::ProcessScope>,
    pub workspace: PathBuf,
    pub plugin_id: String,
    pub hash: String,
    /// Sandbox boundary the plugin's tools, services and processes were built under.
    pub boundary: SandboxPolicy,
    directory: PathBuf,
    staging_trust: AtomicBool,
    requires_trust: bool,
    reads_source_at_runtime: bool,
    trust: Arc<TrustStore>,
    breaker: Arc<CircuitBreaker>,
}

pub(crate) enum SpawnFailure {
    Inactive,
    Unavailable(String),
    ProviderStart(io::Error),
    Execution(String),
}

impl std::fmt::Display for SpawnFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Inactive => f.write_str("plugin grant or health check failed"),
            Self::Unavailable(message) | Self::Execution(message) => f.write_str(message),
            Self::ProviderStart(err) => write!(f, "start plugin sandbox provider: {err}"),
        }
    }
}

impl PluginGate {
    pub(crate) fn active(&self) -> bool {
        self.enabled().unwrap_or(false)
    }

    pub(crate) fn enabled(&self) -> io::Result<bool> {
        if self.health() == Health::Quarantined {
            return Ok(false);
        }
        if !self.requires_trust || self.staging_trust.load(Ordering::Acquire) {
            return Ok(true);
        }
        self.trust
            .is_trusted(&self.workspace, &self.plugin_id, &self.hash)
    }

    fn trusted(&self) -> bool {
        !self.requires_trust
            || self
                .trust
                .is_trusted(&self.workspace, &self.plugin_id, &self.hash)
                .unwrap_or(false)
    }

    fn health(&self) -> Health {
        self.breaker.health(&self.plugin_id, &self.hash)
    }

    pub(crate) fn record(&self, success: bool) {
        if success {
            self.breaker.record_success(&self.plugin_id, &self.hash);
        } else {
            self.breaker.record_failure(&self.plugin_id, &self.hash);
        }
    }

    pub(crate) fn check_source(&self) -> Result<(), RpcFailure> {
        self.check_enabled()?;
        let content = PluginContent::read(&self.workspace, &self.directory)
            .map_err(|err| RpcFailure::Unavailable(err.to_string()))?;
        if content.hash != self.hash {
            return Err(RpcFailure::Unavailable(
                "plugin contents changed after approval".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn check_enabled(&self) -> Result<(), RpcFailure> {
        if !self
            .enabled()
            .map_err(|err| RpcFailure::Unavailable(err.to_string()))?
        {
            return Err(RpcFailure::Inactive);
        }
        Ok(())
    }

    pub(crate) async fn spawn(
        &self,
        command: &mut Command,
        backend: SandboxKind,
    ) -> Result<Child, SpawnFailure> {
        let mut retry_delays = [1, 2, 2].into_iter();
        loop {
            let launch = self
                .trust
                .with_grant(&self.workspace, &self.plugin_id, &self.hash, |trusted| {
                    let staged = self.staging_trust.load(Ordering::Acquire);
                    Ok(
                        ((trusted || staged) && self.health() != Health::Quarantined)
                            .then(|| command.spawn()),
                    )
                })
                .map_err(|err| SpawnFailure::Unavailable(err.to_string()))?;
            match launch.ok_or(SpawnFailure::Inactive)? {
                Ok(child) => return Ok(child),
                Err(err) if backend.is_provider() => {
                    return Err(SpawnFailure::ProviderStart(err));
                }
                Err(err)
                    if cfg!(target_os = "linux")
                        && err.kind() == io::ErrorKind::ExecutableFileBusy =>
                {
                    let Some(delay) = retry_delays.next() else {
                        return Err(SpawnFailure::Unavailable(format!(
                            "start confined plugin: {err}"
                        )));
                    };
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                }
                Err(err) => {
                    return Err(SpawnFailure::Execution(format!(
                        "start confined plugin: {err}"
                    )));
                }
            }
        }
    }
}

pub(crate) struct PublishedPlugin {
    pub gate: Arc<PluginGate>,
    pub manifest: Manifest,
    pub items: Vec<Contribution>,
    pub rules: Arc<Rules>,
    #[cfg_attr(not(test), expect(dead_code, reason = "The harness does not expose the service peer to clients"))]
    pub(crate) service: Option<Service>,
    has_surfaces: bool,
}

impl PublishedPlugin {
    pub(crate) fn source_is_current(&self) -> bool {
        !self.gate.reads_source_at_runtime
            || PluginContent::read(&self.gate.workspace, &self.gate.directory)
                .is_ok_and(|source| source.hash == self.gate.hash)
    }

    fn doc(&self) -> PluginDoc {
        PluginDoc {
            manifest: self.manifest.clone(),
            content_hash: self.gate.hash.clone(),
            trusted: self.gate.trusted(),
            health: self.gate.health(),
            has_surfaces: self.has_surfaces,
        }
    }
}

impl Registry {
    pub(crate) fn plugin_id_at(&self, workspace: &Path, relative: &Path) -> Option<String> {
        let layer = self.global_layer();
        let directory = workspace.join(relative);
        layer
            .plugins
            .get(workspace)?
            .iter()
            .find_map(|(id, plugin)| (plugin.gate.directory == directory).then(|| id.clone()))
    }

    /// Stage a plugin against the current global revision and atomically replace its workspace entry.
    pub async fn plugin_reload(
        &self,
        host: &PluginHost,
        workspace: &Path,
        directory: &Path,
    ) -> Result<Reloaded, ReloadRollback> {
        self.reload_candidate(host, workspace, directory, ReloadAuthorization::Stored)
            .await
    }

    pub(crate) async fn reload_candidate(
        &self,
        host: &PluginHost,
        workspace: &Path,
        directory: &Path,
        authorization: ReloadAuthorization<'_>,
    ) -> Result<Reloaded, ReloadRollback> {
        let base = self.global_layer();
        let rollback = |stage, diagnostic| ReloadRollback {
            stage,
            diagnostic,
            retained_revision: self.global_layer().rev,
        };
        let content = PluginContent::read(workspace, directory)
            .map_err(|diagnostic| rollback(ReloadStage::StaticValidation, diagnostic))?;
        let confirmed = matches!(authorization, ReloadAuthorization::Confirmed { .. });
        if let ReloadAuthorization::Confirmed { id, hash, .. } = &authorization
            && (content.validated.manifest.id != *id || content.hash != *hash)
        {
            return Err(rollback(
                ReloadStage::StaticValidation,
                Diagnostic::new("", "plugin contents changed before approval"),
            ));
        }
        let (candidate, process) = tokio::time::timeout(
            host.handshake_timeout.unwrap_or(host.timeout * 3),
            prepare(
                host,
                content,
                confirmed,
                matches!(authorization, ReloadAuthorization::Workspace),
            ),
        )
        .await
        .map_err(|_| {
            rollback(
                ReloadStage::Handshake,
                Diagnostic::new("", "plugin handshake exceeded its budget"),
            )
        })?
        .map_err(|diagnostic| rollback(ReloadStage::Handshake, diagnostic))?;
        tokio::time::timeout(host.timeout * 3, self_test(&candidate, process.as_deref()))
            .await
            .map_err(|_| {
                rollback(
                    ReloadStage::SelfTest,
                    Diagnostic::new("/self_test", "plugin self-test exceeded its budget"),
                )
            })?
            .map_err(|diagnostic| rollback(ReloadStage::SelfTest, diagnostic))?;
        let gate = candidate.gate.clone();
        gate.check_source()
            .map_err(|err| rollback(ReloadStage::Publication, Diagnostic::new("", err)))?;
        gate.staging_trust.store(false, Ordering::Release);
        let revision = self
            .compare_publish_plugin(base.rev, Arc::new(candidate), |publish| {
                if gate.health() == Health::Quarantined {
                    return Err(Diagnostic::new("/capabilities", "plugin is quarantined"));
                }
                if !gate.requires_trust {
                    publish();
                    return Ok(());
                }
                let result = if let ReloadAuthorization::Confirmed { cancelled, .. } =
                    &authorization
                {
                    let cancellation = cancelled.borrow();
                    if *cancellation {
                        return Err(Diagnostic::new("", "plugin reload cancelled"));
                    }
                    gate.trust.grant_and_publish(
                        &gate.workspace,
                        &gate.plugin_id,
                        &gate.hash,
                        publish,
                    )
                } else {
                    gate.trust
                        .with_grant(&gate.workspace, &gate.plugin_id, &gate.hash, |trusted| {
                            if trusted {
                                publish();
                                Ok(())
                            } else {
                                Err(io::Error::other("plugin trust was revoked"))
                            }
                        })
                };
                result.map_err(|err| Diagnostic::new("/capabilities", err))
            })
            .map_err(|diagnostic| rollback(ReloadStage::Publication, diagnostic))?;
        Ok(Reloaded {
            revision,
            content_hash: gate.hash.clone(),
        })
    }

    pub(crate) fn plugin_directory(&self, workspace: &Path, plugin_id: &str) -> Option<PathBuf> {
        let path = workspace.canonicalize().ok()?;
        let layer = self.global_layer();
        Some(
            layer
                .plugins
                .get(&path)?
                .get(plugin_id)?
                .gate
                .directory
                .clone(),
        )
    }

    pub fn plugin_doc(&self, workspace: &Path, plugin_id: &str) -> Option<PluginDoc> {
        let path = workspace.canonicalize().ok()?;
        let layer = self.global_layer();
        Some(layer.plugins.get(&path)?.get(plugin_id)?.doc())
    }

    /// Test declarative predicates at one point in this workspace without running providers.
    pub fn plugin_try(
        &self,
        workspace: &Path,
        point: &str,
        tool: Option<&str>,
        input: &Value,
    ) -> TryReport {
        let mut report = TryReport::empty();
        if let Some(plugins) = workspace
            .canonicalize()
            .ok()
            .and_then(|path| self.global_layer().plugins.get(&path).cloned())
        {
            for plugin in plugins.values().filter(|plugin| plugin.gate.active()) {
                report.extend(plugin.rules.evaluate(Some(point), tool, input).0);
            }
        }
        report
    }
}

impl RegistrySnapshot {
    /// Test the declarative predicates from this pinned revision without changing provider health.
    pub fn plugin_try(&self, point: &str, tool: Option<&str>, input: &Value) -> TryReport {
        let mut report = TryReport::empty();
        for plugin in self.active_plugins() {
            report.extend(plugin.rules.evaluate(Some(point), tool, input).0);
        }
        report
    }
}

async fn prepare(
    host: &PluginHost,
    content: PluginContent,
    staging_trust: bool,
    allow_declarative: bool,
) -> Result<(PublishedPlugin, Option<Arc<Process>>), Diagnostic> {
    let manifest = content.validated.manifest;
    let policy = host
        .policy_for(&content.workspace)
        .map_err(|err| Diagnostic::new("/capabilities/sandbox", err))?;
    let breaker = host
        .breaker_for(&content.workspace)
        .map_err(|err| Diagnostic::new("", err))?;
    let has_surfaces = !content.surfaces.is_empty();
    let executable = manifest.requires_execution_trust();
    let is_service = matches!(&manifest.runner, PluginRunner::ServiceRef { .. });
    let reads_source_at_runtime = has_surfaces || executable || is_service;
    let gate = Arc::new(PluginGate {
        processes: host.processes.clone(),
        workspace: content.workspace,
        plugin_id: manifest.id.clone(),
        hash: content.hash,
        boundary: policy.clone(),
        directory: content.directory,
        staging_trust: AtomicBool::new(staging_trust),
        requires_trust: has_surfaces || executable || (!allow_declarative && !is_service),
        reads_source_at_runtime,
        trust: host.trust.clone(),
        breaker,
    });
    if !gate.active() {
        return Err(Diagnostic::new(
            "/capabilities",
            "plugin is untrusted or quarantined and is limited to static preview",
        ));
    }

    let rules = Arc::new(Rules::new(
        manifest.id.clone(),
        manifest.rules.clone(),
        content.validated.predicates,
    ));
    let mut items = Vec::new();
    let mut process = None;
    let make = |item| Contribution {
        origin: Origin::Project,
        plugin_id: manifest.id.clone(),
        order: 0,
        item,
    };
    for section in &manifest.sections {
        items.push(make(Item::Section {
            key: section.key.clone(),
            text: section.text.clone(),
        }));
    }
    for (index, spec) in manifest.cli_tools.iter().enumerate() {
        let tool = CliTemplateTool::new(
            spec.clone(),
            gate.clone(),
            policy.clone(),
            host.timeout,
            host.backend.clone(),
        )
        .map_err(|err| Diagnostic::new(format!("/cli_tool/{index}/argv/0"), err))?;
        items.push(make(Item::Tool(Arc::new(tool))));
    }
    let service = Service::resolve(
        &manifest,
        &host.trust,
        &policy,
        host.timeout,
        host.backend.clone(),
        &gate,
    )?;

    let process_entry = match &manifest.runner {
        PluginRunner::Command { argv } => Some(("/run/0", Launcher::Command(&argv[1..]))),
        PluginRunner::JsWorker { .. } => Some((
            "/entry",
            Launcher::JsWorker {
                program: host
                    .js_worker_exe()
                    .map_err(|err| Diagnostic::new("/entry", err))?,
                max_interrupt_polls: host.js_interrupt_polls,
            },
        )),
        _ => None,
    };
    if let Some((pointer, launcher)) = process_entry {
        if manifest.capabilities.sandbox == Some(SandboxMode::DangerFullAccess) {
            return Err(Diagnostic::new(
                "/capabilities/sandbox",
                "unsupported process sandbox",
            ));
        }
        let entry = content
            .entry
            .as_deref()
            .ok_or_else(|| Diagnostic::new(pointer, "missing pinned plugin entry"))?;
        let mut tool_policy = process_tool_policy(&policy, &gate.workspace, &manifest)
            .map_err(|err| Diagnostic::new("/capabilities/sandbox", err))?;
        let image_tasks = !manifest.capabilities.tasks.is_empty();
        if image_tasks {
            tool_policy.allow_network = false;
        }
        let created = Process::new(entry, launcher, gate.clone(), tool_policy, host.timeout, host.backend.clone())
            .map_err(|err| Diagnostic::new(pointer, err))?;
        let runner = Arc::new(if image_tasks { created.cap_timeout(Duration::from_secs(2)) } else { created });
        let handshake = runner
            .initialize()
            .await
            .map_err(|err| Diagnostic::new(pointer, err))?;
        let mut advertised = handshake.capabilities;
        let mut declared = manifest.capabilities.clone();
        for capabilities in [&mut advertised, &mut declared] {
            capabilities.commands.sort();
            capabilities.points.sort();
            capabilities.slots.sort();
            capabilities.tools.sort();
            capabilities.tasks.sort();
        }
        if advertised != declared {
            gate.record(false);
            return Err(Diagnostic::new(
                "/capabilities",
                "process capabilities differ from the manifest",
            ));
        }
        let supports_state = manifest.capabilities.state;
        let mut tools = BTreeSet::new();
        for tool in handshake.tools {
            let spec = tool.spec();
            if !declared.tools.contains(&spec.name)
                || !tools.insert(spec.name.clone())
                || spec.parameters.get("type").and_then(Value::as_str) != Some("object")
            {
                gate.record(false);
                return Err(Diagnostic::new(
                    "/capabilities/tools",
                    "invalid advertised tool",
                ));
            }
            items.push(make(Item::Tool(Arc::new(ProcessTool {
                runner: runner.clone(),
                spec,
                supports_state,
                image_tasks,
            }))));
        }
        if tools.len() != declared.tools.len() {
            gate.record(false);
            return Err(Diagnostic::new(
                "/capabilities/tools",
                "process omitted a declared tool",
            ));
        }
        for point in manifest
            .capabilities
            .points
            .iter()
            .filter_map(|point| HookPoint::parse(point))
        {
            items.push(make(Item::Hook(Arc::new(ProcessHook {
                runner: runner.clone(),
                point,
                supports_state,
            }))));
        }
        if manifest
            .capabilities
            .points
            .iter()
            .any(|point| point == "driver")
        {
            items.push(make(Item::Driver(Arc::new(ProcessDriver {
                runner: runner.clone(),
            }))));
        }
        process = Some(runner);
    }
    let guard_points = process_points(&manifest.capabilities);
    if !manifest.rules.is_empty() || !guard_points.is_empty() {
        items.push(make(Item::Guard(Arc::new(PluginGuard {
            gate: gate.clone(),
            rules: rules.clone(),
            process: process
                .as_ref()
                .filter(|_| !guard_points.is_empty())
                .map(|runner| (runner.clone(), guard_points)),
        }))));
    }
    Ok((
        PublishedPlugin {
            gate,
            manifest,
            items,
            rules,
            service,
            has_surfaces,
        },
        process,
    ))
}

async fn self_test(plugin: &PublishedPlugin, process: Option<&Process>) -> Result<(), Diagnostic> {
    if let Some(process) = process {
        process
            .probe_guard(&process_points(&plugin.manifest.capabilities))
            .await
            .map_err(|err| Diagnostic::new("/capabilities/points", err))?;
    }
    for (index, fixture) in plugin.manifest.self_tests.iter().enumerate() {
        let pointer = format!("/self_test/{index}");
        match fixture {
            SelfTest::Rule {
                point,
                input,
                decision,
                tool,
            } => {
                let (report, failed) = plugin.rules.evaluate(Some(point), tool.as_deref(), input);
                if !is_guard_point(point) {
                    return Err(Diagnostic::new(
                        format!("{pointer}/point"),
                        "unknown guard point",
                    ));
                }
                if failed || report.decision != *decision {
                    return Err(Diagnostic::new(
                        format!("{pointer}/decision"),
                        "rule fixture failed",
                    ));
                }
            }
            SelfTest::Tool {
                tool,
                input,
                content,
            } => {
                let process = process
                    .filter(|_| plugin.manifest.capabilities.tools.contains(tool))
                    .ok_or_else(|| {
                        Diagnostic::new(format!("{pointer}/tool"), "unknown process tool")
                    })?;
                let (actual, _) = process
                    .invoke(tool, input.clone(), true, None)
                    .await
                    .map_err(|err| Diagnostic::new(format!("{pointer}/content"), err))?;
                if &actual != content {
                    return Err(Diagnostic::new(
                        format!("{pointer}/content"),
                        "tool fixture failed",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn resolve_js_worker_exe(exe: &Path) -> io::Result<PathBuf> {
    const NAME: &str = "vesperforge-harness";
    if exe.file_name().is_some_and(|file| file == NAME) {
        return Ok(exe.to_path_buf());
    }
    let directory = exe
        .parent()
        .ok_or_else(|| io::Error::other("cannot resolve the JavaScript worker executable"))?;
    let directory = if directory.ends_with("deps") {
        directory.parent().unwrap_or(directory)
    } else if directory.ends_with("out")
        && let Some(profile_dir) = directory
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .filter(|dir| dir.ends_with("build"))
            .and_then(Path::parent)
    {
        profile_dir
    } else {
        directory
    };
    Ok(directory.join(NAME))
}

#[cfg(test)]
mod tests {
    use super::resolve_js_worker_exe;
    use std::path::Path;

    #[test]
    fn resolves_worker_across_cargo_layouts() {
        assert_eq!(
            resolve_js_worker_exe(Path::new("/tmp/bin/vesperforge-harness")).unwrap(),
            Path::new("/tmp/bin/vesperforge-harness")
        );
        assert_eq!(
            resolve_js_worker_exe(Path::new("/tmp/bin/other-bin")).unwrap(),
            Path::new("/tmp/bin/vesperforge-harness")
        );
        assert_eq!(
            resolve_js_worker_exe(Path::new("/tmp/target/debug/deps/hook_lifecycle-1234")).unwrap(),
            Path::new("/tmp/target/debug/vesperforge-harness")
        );
        assert_eq!(
            resolve_js_worker_exe(Path::new(
                "/tmp/target/release/build/vf-harness/7700c738e3ffdd29/out/hook_lifecycle-7700c738e3ffdd29"
            ))
            .unwrap(),
            Path::new("/tmp/target/release/vesperforge-harness")
        );
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod service_tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use vf_harness_proto::tree::SessionAddr;

    const DAEMON: &str = r#"#!/bin/sh
set -eu
[ -z "${HOME-}${VF_HARNESS_TOKEN-}" ] || exit 1
count=0
while IFS= read -r frame; do
    case "$frame" in
        *fictional-host-only*|*fictional-cookie*) exit 1 ;;
    esac
    id=$(printf '%s\n' "$frame" | sed -n 's/.*"id":\([0-9]*\),.*/\1/p')
    case "$frame" in
        *'"method":"data.get"'*'"params":{"path":"series/latest"}'*)
            count=$((count+1))
            printf '{"jsonrpc":"2.0","id":%s,"result":{"count":%s}}\n' "$id" "$count" ;;
        *'"path":"invalid"'*) printf 'malformed\n' ;;
        *'"path":"wrong-id"'*) printf '{"jsonrpc":"2.0","id":0,"result":{}}\n' ;;
        *'"path":"unexpected"'*) printf '{"jsonrpc":"2.0","id":%s,"method":"other","result":{}}\n' "$id" ;;
        *) exit 2 ;;
    esac
done
"#;

    #[tokio::test]
    async fn installed_service_pins_grants_and_gives_each_lease_a_fresh_peer() {
        #[cfg(target_os = "linux")]
        if !crate::sandbox::linux::probe_landlock_abi().is_ok_and(|abi| abi >= 3) {
            assert!(std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_none());
            return;
        }

        let data = tempfile::tempdir().unwrap();
        let project = tempfile::tempdir().unwrap();
        let workspace = project.path().canonicalize().unwrap();
        let directory = Path::new(".vf");
        let project_dir = workspace.join(directory);
        std::fs::create_dir(&project_dir).unwrap();
        std::fs::write(
            project_dir.join("plugin.toml"),
            r#"id = "charts"
version = "1"
[capabilities]
uses_services = ["metrics"]
"#,
        ).unwrap();
        let preview = PluginPreview::read(&workspace, directory).unwrap();
        let installation = data.path().join("services/metrics");
        std::fs::create_dir_all(&installation).unwrap();
        let daemon_path = installation.join("daemon");
        std::fs::write(&daemon_path, DAEMON).unwrap();
        let config = installation.join("service.toml");
        let grant = format!(
            r#"sha256 = "{:x}"
[[grant]]
workspace = {:?}
plugin_id = "charts"
content_hash = "{}"
"#,
            Sha256::digest(DAEMON),
            workspace.to_str().unwrap(),
            preview.content_hash,
        );
        std::fs::write(&config, &grant).unwrap();

        let trust = Arc::new(TrustStore::json_file(data.path().join("plugin-trust.json")).unwrap());
        let host = PluginHost::new(trust.clone(), SandboxPolicy::read_only());
        let registry = Registry::new(Vec::new());
        registry.plugin_reload(&host, &workspace, directory).await.unwrap();

        let addr = SessionAddr { session: "service".into(), branch: "main".into() };
        let snapshot = registry.pin_for_workspace(&addr, &workspace, &BTreeSet::new());
        let authorized = snapshot.service_grant("charts").unwrap();
        assert!(authorized.matches(&snapshot.service_grant("charts").unwrap()));
        let blocked = registry.pin_for_workspace(&addr, &workspace, &BTreeSet::from(["charts".into()]));
        assert!(blocked.service_grant("charts").is_none());

        let mut first = authorized.prepare().unwrap().spawn().unwrap();
        let mut second = authorized.prepare().unwrap().spawn().unwrap();
        assert_eq!(
            first.get("series/latest").await.unwrap(),
            serde_json::json!({"count": 1})
        );
        assert_eq!(
            second.get("series/latest").await.unwrap(),
            serde_json::json!({"count": 1})
        );
        assert_eq!(
            first.get("series/latest").await.unwrap(),
            serde_json::json!({"count": 2})
        );
        assert!(second.get("wrong-id").await.is_err());
        second.stop().await.unwrap();

        trust.grant(&workspace, "charts", &preview.content_hash).unwrap();
        assert!(!authorized.matches(&snapshot.service_grant("charts").unwrap()));
        std::fs::write(&daemon_path, "changed worker").unwrap();
        assert!(snapshot.service_grant("charts").is_none());
        first.stop().await.unwrap();
    }
}
