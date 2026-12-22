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
use vf_harness_proto::ext::{Origin, PluginRunner, PluginToolClass, SandboxMode};
use vf_harness_proto::tree::ExecClass;

use crate::builtin::net_broker::ReqwestWsNetworkConnector;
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
use super::services::{NetworkConnector, Service, ServiceHostCallbacks, ServiceSupervisor, ServiceTool};
use super::trust::{PinnedEntries, PluginContent, TrustStore};
use super::{Contribution, Item, Registry, RegistrySnapshot, ToolSpec};

/// Host-owned trust, health and sandbox policy for plugins.
#[derive(Clone)]
pub struct PluginHost {
    trust: Arc<TrustStore>,
    breakers: Arc<Mutex<HashMap<PathBuf, Arc<CircuitBreaker>>>>,
    pub(crate) processes: Arc<super::proc::ProcessScope>,
    pub(crate) services: Arc<ServiceSupervisor>,
    pub(crate) network: Arc<ReqwestWsNetworkConnector>,
    policy: Option<SandboxPolicy>,
    timeout: Duration,
    handshake_timeout: Option<Duration>,
    js_worker: Option<PathBuf>,
    js_interrupt_polls: Option<u64>,
    pub(crate) backend: Arc<dyn SandboxBackend>,
}

impl PluginHost {
    pub fn new(trust: Arc<TrustStore>, policy: SandboxPolicy) -> Self {
        let network = Arc::new(ReqwestWsNetworkConnector::default());
        Self {
            services: Arc::new(ServiceSupervisor::new(network.clone(), None)),
            network,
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

    pub(crate) fn for_kernel(&self, callbacks: Arc<dyn ServiceHostCallbacks>) -> Self {
        Self {
            processes: Arc::default(),
            services: Arc::new(self.services.empty(callbacks)),
            ..self.clone()
        }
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

    pub fn with_services(mut self, network: Arc<dyn NetworkConnector>, callbacks: Option<Arc<dyn ServiceHostCallbacks>>) -> Self {
        self.services = Arc::new(ServiceSupervisor::new(network, callbacks));
        self
    }

    pub fn services(&self) -> &ServiceSupervisor {
        &self.services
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

    pub(crate) fn trust_stamp(&self) -> (u64, Option<&Path>) {
        self.trust.stamp()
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
    Global { id: &'a str },
    Workspace,
    Reload,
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
        Self::read_observing(workspace, directory, &mut |_, _| {})
    }

    pub(crate) fn read_observing(
        workspace: &Path,
        directory: &Path,
        observe: &mut dyn FnMut(&Path, bool),
    ) -> Result<Self, Diagnostic> {
        let content = PluginContent::read_observing(workspace, directory, observe)?;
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
    pub origin: Origin,
    pub registered: AtomicBool,
    pub plugin_id: String,
    pub hash: String,
    /// Sandbox boundary the plugin's tools, services and processes were built under.
    pub boundary: SandboxPolicy,
    directory: PathBuf,
    pinned_entries: PinnedEntries,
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
        if !self.registered.load(Ordering::Acquire) || self.health() == Health::Quarantined {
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

    pub(crate) fn quarantine(&self) {
        self.breaker.quarantine(&self.plugin_id, &self.hash);
    }

    pub(crate) fn revoked(&self) -> tokio::sync::watch::Receiver<()> {
        self.trust.revoked()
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
        let hash = self
            .source_hash()
            .map_err(|err| RpcFailure::Unavailable(err.to_string()))?;
        if hash != self.hash {
            return Err(RpcFailure::Unavailable(
                "plugin contents changed after approval".into(),
            ));
        }
        Ok(())
    }

    fn source_hash(&self) -> Result<String, Diagnostic> {
        PluginContent::hash_from(&self.workspace, &self.directory, &self.pinned_entries)
    }

    pub(crate) fn scope_root(&self) -> Option<&Path> {
        (self.origin == Origin::Project).then_some(self.workspace.as_path())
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
                        ((trusted || staged || self.origin == Origin::UserGlobal)
                            && self.registered.load(Ordering::Acquire) && self.health() != Health::Quarantined)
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
    pub(crate) service: Option<Arc<Service>>,
    has_surfaces: bool,
    bound_user_docs: Arc<std::collections::BTreeSet<String>>,
    bound_workspace_docs: Arc<std::collections::BTreeSet<String>>,
}

pub(crate) fn referenced_doc_collections(
    manifest: &Manifest,
    user: bool,
) -> std::collections::BTreeSet<String> {
    let prefix = if user { "docs.user." } else { "docs.workspace." };
    manifest
        .views
        .iter()
        .flat_map(|view| view.data.values())
        .filter_map(|source| source.strip_prefix(prefix))
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

impl PublishedPlugin {
    pub(crate) fn source_is_current(&self) -> bool {
        !self.gate.reads_source_at_runtime
            || self
                .gate
                .source_hash()
                .is_ok_and(|hash| hash == self.gate.hash)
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
            .get(&Some(workspace.to_owned()))?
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
        let origin = if matches!(authorization, ReloadAuthorization::Global { .. }) {
            Origin::UserGlobal
        } else {
            Origin::Project
        };
        let content = PluginContent::read_from(workspace, directory, origin, &mut |_, _| {})
            .map_err(|diagnostic| rollback(ReloadStage::StaticValidation, diagnostic))?;
        let id = &content.validated.manifest.id;
        let rejected = match authorization {
            ReloadAuthorization::Global { id: installed } if installed != id => Some("plugin id must match its installation directory"),
            _ if origin == Origin::Project && self.is_global_plugin_id(id) => Some("plugin id conflicts with an installed global plugin"),
            _ => None,
        };
        if let Some(message) = rejected {
            return Err(rollback(ReloadStage::StaticValidation, Diagnostic::new("/id", message)));
        }
        let confirmed = matches!(authorization, ReloadAuthorization::Confirmed { .. });
        if let ReloadAuthorization::Confirmed { id, hash, .. } = &authorization
            && (content.validated.manifest.id != *id || content.hash != *hash)
        {
            return Err(rollback(
                ReloadStage::StaticValidation,
                Diagnostic::new("", "plugin contents changed before approval"),
            ));
        }
        if content.validated.manifest.capabilities.service.is_some()
            && matches!(authorization, ReloadAuthorization::Stored | ReloadAuthorization::Reload | ReloadAuthorization::Global { .. })
        {
            host.breaker_for(&content.workspace)
                .map_err(|err| rollback(ReloadStage::StaticValidation, Diagnostic::new("", err)))?
                .reset(&content.validated.manifest.id, &content.hash);
        }
        let (candidate, process) = tokio::time::timeout(
            host.handshake_timeout.unwrap_or(host.timeout * 3),
            prepare(
                host,
                content,
                origin,
                confirmed,
                matches!(authorization, ReloadAuthorization::Workspace | ReloadAuthorization::Reload),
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
        let service = candidate.service.clone();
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
        let previous = base.plugins.get(&gate.scope_root().map(Path::to_owned)).and_then(|plugins| plugins.get(&gate.plugin_id))
            .and_then(|plugin| plugin.service.clone());
        if let Some(service) = service {
            service.publish(previous, matches!(authorization, ReloadAuthorization::Reload));
        } else if let Some(previous) = previous {
            previous.retire();
            previous.stop().await;
        }
        Ok(Reloaded {
            revision,
            content_hash: gate.hash.clone(),
        })
    }

    pub fn service_health(&self, workspace: &Path, plugin_id: &str)
        -> Option<tokio::sync::watch::Receiver<super::services::ServiceHealth>>
    {
        Some(self.workspace_service(&workspace.canonicalize().ok()?, plugin_id)?.health.subscribe())
    }

    pub(crate) fn workspace_service(&self, workspace: &Path, plugin_id: &str) -> Option<Arc<Service>> {
        self.global_layer().plugins.get(&Some(workspace.to_owned()))?.get(plugin_id)?.service.clone()
    }

    pub(crate) fn scoped_plugin_tool(&self, workspace: Option<&Path>, id: &str, hash: &str, name: &str)
        -> Option<(Arc<dyn super::Tool>, Option<Arc<Service>>)>
    {
        let layer = self.global_layer();
        let plugin = layer.plugins.get(&workspace.map(Path::to_owned))?.get(id)?;
        if plugin.gate.hash != hash { return None; }
        plugin.gate.check_source().ok()?;
        plugin.items.iter().find_map(|entry| match &entry.item {
            Item::Tool(tool) if tool.spec().name == name => Some((tool.clone(), plugin.service.clone())),
            _ => None,
        })
    }

    /// Lists the installed global plugins that published registry contributions.
    pub fn published_global_plugin_ids(&self) -> Vec<String> {
        self.global_layer().plugins.get(&None).into_iter().flat_map(|plugins| plugins.keys().cloned()).collect()
    }

    pub(crate) fn global_plugin_matches(&self, id: &str, content: &PluginContent) -> bool {
        self.global_layer().plugins.get(&None).and_then(|plugins| plugins.get(id))
            .is_some_and(|plugin| plugin.gate.hash == content.hash && plugin.gate.directory == content.directory)
    }

    pub(crate) fn global_plugin_health(&self, id: &str) -> Option<Health> {
        Some(self.global_layer().plugins.get(&None)?.get(id)?.gate.health())
    }

    /// Watches the supervised process of an installed global plugin.
    pub fn global_service_health(&self, id: &str) -> Option<tokio::sync::watch::Receiver<super::services::ServiceHealth>> {
        Some(self.global_plugin_service(id)?.health.subscribe())
    }

    pub(crate) fn global_plugin_service(&self, id: &str) -> Option<Arc<Service>> {
        self.global_layer().plugins.get(&None)?.get(id)?.service.clone()
    }

    pub(crate) fn global_plugin_doc(&self, id: &str) -> Option<PluginDoc> {
        self.global_layer().plugins.get(&None)?.get(id).filter(|p| p.gate.active() && p.source_is_current()).map(|p| p.doc())
    }

    pub(crate) fn bound_doc_collections(
        &self,
        workspace: Option<&Path>,
        plugin_id: &str,
    ) -> Option<Arc<std::collections::BTreeSet<String>>> {
        let key = match workspace {
            Some(path) => Some(path.canonicalize().ok()?),
            None => None,
        };
        let layer = self.global_layer();
        let entry = layer.plugins.get(&key)?.get(plugin_id)?;
        if !entry.gate.active() {
            return None;
        }
        Some(if workspace.is_none() {
            entry.bound_user_docs.clone()
        } else {
            entry.bound_workspace_docs.clone()
        })
    }

    pub(crate) fn plugin_directory(&self, workspace: &Path, plugin_id: &str) -> Option<PathBuf> {
        let path = workspace.canonicalize().ok()?;
        let layer = self.global_layer();
        Some(
            layer
                .plugins
                .get(&Some(path))?
                .get(plugin_id)?
                .gate
                .directory
                .clone(),
        )
    }

    pub fn plugin_doc(&self, workspace: &Path, plugin_id: &str) -> Option<PluginDoc> {
        let path = workspace.canonicalize().ok()?;
        let layer = self.global_layer();
        Some(layer.plugins.get(&Some(path))?.get(plugin_id)?.doc())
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
            .and_then(|path| self.global_layer().plugins.get(&Some(path)).cloned())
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
    origin: Origin,
    staging_trust: bool,
    allow_declarative: bool,
) -> Result<(PublishedPlugin, Option<Arc<Process>>), Diagnostic> {
    let manifest = content.validated.manifest;
    let mut policy = host
        .policy_for(&content.workspace)
        .map_err(|err| Diagnostic::new("/capabilities/sandbox", err))?;
    let breaker = host
        .breaker_for(&content.workspace)
        .map_err(|err| Diagnostic::new("", err))?;
    let has_surfaces = !content.surfaces.is_empty();
    let executable = manifest.requires_execution_trust();
    let raw = manifest.capabilities.network.as_ref().is_some_and(|net| net.raw_sockets);
    if raw && host.policy.is_none() {
        policy.allow_network = true;
    }
    let reads_source_at_runtime = has_surfaces || executable;
    let gate = Arc::new(PluginGate {
        processes: host.processes.clone(),
        workspace: content.workspace,
        origin,
        registered: AtomicBool::new(true),
        plugin_id: manifest.id.clone(),
        hash: content.hash,
        boundary: policy.clone(),
        directory: content.directory,
        pinned_entries: content.pinned_entries,
        staging_trust: AtomicBool::new(staging_trust),
        requires_trust: origin == Origin::Project && (has_surfaces || executable || !allow_declarative),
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
        origin,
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
            manifest.capabilities.tools.iter().find(|tool| tool.name() == spec.name).map(|tool| tool.class()),
        )
        .map_err(|err| Diagnostic::new(format!("/cli_tool/{index}/argv/0"), err))?;
        items.push(make(Item::Tool(Arc::new(tool))));
    }
    let mut service = None;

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
        if manifest.capabilities.service.is_some() {
            let entry = host.services.service(runner, manifest.capabilities.clone());
            for tool in &manifest.capabilities.tools {
                let (description, parameters) = tool.presentation();
                items.push(make(Item::Tool(Arc::new(ServiceTool(entry.clone(), ToolSpec {
                    name: tool.name().into(),
                    description: description.expect("validated service tool description").into(),
                    parameters: super::canonicalize_json_keys(
                        parameters.expect("validated service tool parameters").clone(),
                    ),
                    class: plugin_exec_class(tool.class()),
                })))));
            }
            service = Some(entry);
        } else {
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
                capabilities.tasks.sort();
            }
            let mut advertised_names: Vec<_> = advertised.tools.iter().map(|tool| tool.name()).collect();
            let mut declared_names: Vec<_> = declared.tools.iter().map(|tool| tool.name()).collect();
            advertised_names.sort_unstable();
            declared_names.sort_unstable();
            let names_match = advertised_names == declared_names;
            advertised.tools.clear();
            declared.tools.clear();
            advertised.network = declared.network.clone();
            if !names_match || advertised != declared {
                gate.record(false);
                return Err(Diagnostic::new(
                    "/capabilities",
                    "process capabilities differ from the manifest",
                ));
            }
            let declared = &manifest.capabilities;
            let supports_state = declared.state;
            let mut tools = BTreeSet::new();
            for tool in handshake.tools {
                let declaration = declared.tools.iter().find(|entry| entry.name() == tool.name);
                if declaration.is_none()
                    || !tools.insert(tool.name.clone())
                    || tool.parameters.get("type").and_then(Value::as_str) != Some("object")
                {
                    gate.record(false);
                    return Err(Diagnostic::new(
                        "/capabilities/tools",
                        "invalid advertised tool",
                    ));
                }
                let mut spec = tool.spec(declaration.unwrap().class());
                spec.parameters = super::canonicalize_json_keys(spec.parameters);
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
    let bound_user_docs = Arc::new(referenced_doc_collections(&manifest, true));
    let bound_workspace_docs = Arc::new(referenced_doc_collections(&manifest, false));
    Ok((
        PublishedPlugin {
            gate,
            manifest,
            items,
            rules,
            service,
            has_surfaces,
            bound_user_docs,
            bound_workspace_docs,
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
                    .filter(|_| plugin.manifest.capabilities.tools.iter().any(|entry| entry.name() == tool
                        && entry.class() != PluginToolClass::Actuate))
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
    use super::*;
    use std::fs;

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

    fn make_gate(content: PluginContent) -> PluginGate {
        PluginGate {
            processes: Arc::default(),
            workspace: content.workspace,
            origin: Origin::Project,
            registered: AtomicBool::new(true),
            plugin_id: content.validated.manifest.id,
            hash: content.hash,
            boundary: SandboxPolicy::read_only(),
            directory: content.directory,
            pinned_entries: content.pinned_entries,
            staging_trust: AtomicBool::new(false),
            requires_trust: false,
            reads_source_at_runtime: true,
            trust: Arc::new(TrustStore::default()),
            breaker: Arc::default(),
        }
    }

    #[test]
    fn check_source_rejects_manifest_entry_and_surface_tampering() {
        let root = tempfile::tempdir().unwrap();
        let plugin = root.path().join(".vf/plugins/tamper");
        fs::create_dir_all(plugin.join("src")).unwrap();
        fs::create_dir_all(plugin.join("surfaces")).unwrap();
        let manifest_path = plugin.join("plugin.toml");
        let entry_a = plugin.join("src/a.js");
        let entry_b = plugin.join("src/b.js");
        let surface = plugin.join("surfaces/index.html");
        let manifest = "id = \"demo.tamper\"\nversion = \"1\"\nentries = [\"src/a.js\", \"src/b.js\"]\n";
        fs::write(&manifest_path, manifest).unwrap();
        fs::write(&entry_a, "const A = 1;\n").unwrap();
        fs::write(&entry_b, "const B = 2;\n").unwrap();
        fs::write(&surface, "<html>ok</html>\n").unwrap();

        let gate = make_gate(PluginContent::read(root.path(), &plugin).unwrap());
        assert!(gate.check_source().is_ok());

        // Modified valid manifest
        fs::write(&manifest_path, format!("{manifest}# altered\n")).unwrap();
        assert!(matches!(
            gate.check_source(),
            Err(RpcFailure::Unavailable(ref msg)) if msg == "plugin contents changed after approval"
        ));

        // Broken TOML syntax in manifest
        fs::write(&manifest_path, "id = [broken toml\n").unwrap();
        assert!(matches!(
            gate.check_source(),
            Err(RpcFailure::Unavailable(ref msg)) if msg == "plugin contents changed after approval"
        ));
        fs::write(&manifest_path, manifest).unwrap();
        assert!(gate.check_source().is_ok());

        // Modified entry file
        fs::write(&entry_b, "const B = 999;\n").unwrap();
        assert!(matches!(
            gate.check_source(),
            Err(RpcFailure::Unavailable(ref msg)) if msg == "plugin contents changed after approval"
        ));

        // Deleted entry file
        fs::remove_file(&entry_b).unwrap();
        assert!(matches!(gate.check_source(), Err(RpcFailure::Unavailable(_))));

        // Symlinked entry file
        #[cfg(unix)]
        {
            let outside = root.path().join("outside.js");
            fs::write(&outside, "const B = 2;\n").unwrap();
            std::os::unix::fs::symlink(&outside, &entry_b).unwrap();
            assert!(matches!(gate.check_source(), Err(RpcFailure::Unavailable(_))));
            fs::remove_file(&entry_b).unwrap();
        }
        fs::write(&entry_b, "const B = 2;\n").unwrap();
        assert!(gate.check_source().is_ok());

        // Added surface file
        let extra_surface = plugin.join("surfaces/extra.js");
        fs::write(&extra_surface, "alert(1);\n").unwrap();
        assert!(matches!(
            gate.check_source(),
            Err(RpcFailure::Unavailable(ref msg)) if msg == "plugin contents changed after approval"
        ));
        fs::remove_file(&extra_surface).unwrap();

        // Modified surface file
        fs::write(&surface, "<html>changed</html>\n").unwrap();
        assert!(matches!(
            gate.check_source(),
            Err(RpcFailure::Unavailable(ref msg)) if msg == "plugin contents changed after approval"
        ));

        // Deleted surface file
        fs::remove_file(&surface).unwrap();
        assert!(matches!(
            gate.check_source(),
            Err(RpcFailure::Unavailable(ref msg)) if msg == "plugin contents changed after approval"
        ));
        fs::write(&surface, "<html>ok</html>\n").unwrap();
        assert!(gate.check_source().is_ok());

        // Workspace root replaced with a symlink after approval
        #[cfg(unix)]
        {
            let parent = tempfile::tempdir().unwrap();
            let ws_real = parent.path().join("ws_real");
            let ws_alt = parent.path().join("ws_alt");
            let plugin_real = ws_real.join(".vf/plugins/ws");
            fs::create_dir_all(&plugin_real).unwrap();
            fs::create_dir_all(ws_alt.join(".vf/plugins/ws")).unwrap();
            fs::write(plugin_real.join("plugin.toml"), "id = \"demo.ws\"\nversion = \"1\"\nentry = \"a.js\"\n").unwrap();
            fs::write(plugin_real.join("a.js"), "const X = 1;\n").unwrap();
            fs::write(ws_alt.join(".vf/plugins/ws/plugin.toml"), "id = \"demo.ws\"\nversion = \"1\"\nentry = \"a.js\"\n").unwrap();
            fs::write(ws_alt.join(".vf/plugins/ws/a.js"), "const X = 1;\n").unwrap();
            let ws_gate = make_gate(PluginContent::read(&ws_real, &plugin_real).unwrap());
            assert!(ws_gate.check_source().is_ok());
            fs::remove_dir_all(&ws_real).unwrap();
            std::os::unix::fs::symlink(&ws_alt, &ws_real).unwrap();
            assert!(matches!(
                ws_gate.check_source(),
                Err(RpcFailure::Unavailable(ref msg)) if msg.contains("workspace path changed after approval")
            ));
        }
    }
}

pub(crate) fn plugin_exec_class(class: PluginToolClass) -> ExecClass {
    match class {
        PluginToolClass::Read => ExecClass::Read,
        PluginToolClass::Write | PluginToolClass::Actuate => ExecClass::Plugin,
    }
}
