//! Extension kernel: registry snapshots, the session overlay, tools and the tool guard.
//!
//! Built-in providers register here as `Origin::Core` through the same contribution table that
//! every other origin uses. This module knows nothing about any transport.

pub mod breaker;
pub(crate) mod actuate;
pub mod decl;
pub mod hooks;
pub mod loop_driver;
pub mod manifest;
pub mod reload;
pub mod services;
pub mod state;
pub mod trust;

pub(crate) mod proc;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use serde_json::Value;
use tokio::sync::watch;
use vf_harness_proto::tree::{ExecClass, SessionAddr};
use vf_harness_proto::view::PluginView;

use vf_harness_proto::ext::SandboxPolicy;
pub use vf_harness_proto::ext::{Origin, ToolDecision};

use crate::sandbox::{RunPolicy, within};

use hooks::{HookBinding, HookPoint, LifecycleHook};
use loop_driver::LoopDriver;
use manifest::{CommandSpec, Diagnostic};
use reload::PublishedPlugin;
use state::{StatePatch, StateSnapshot};

/// Boxed future returned by tool providers.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Model facing description of a tool.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub class: ExecClass,
}

/// Result of one tool call.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolOutput {
    pub content: String,
    pub is_error: bool,
    pub file_path: Option<String>,
    pub sandbox: Option<Box<crate::sandbox::ToolSandbox>>,
}

impl ToolOutput {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            file_path: None,
            sandbox: None,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            file_path: None,
            sandbox: None,
        }
    }
}

#[derive(Default)]
pub struct ToolExtras {
    pub attachments: Vec<vf_harness_proto::tree::ToolAttachment>,
    pub backend_task: Option<vf_harness_proto::jobs::BackendTaskSpec>,
}

/// What a tool may see of its call site.
#[derive(Clone, Debug)]
pub struct ToolCtx {
    pub caller_env: Option<Arc<BTreeMap<String, String>>>,
    pub workspace: PathBuf,
    /// Preset of the run that made the call. A tool narrows its own sandbox boundary with it.
    /// A fine-grained session runs under `RunPolicy::HOST`.
    pub run: RunPolicy,
    /// Session of the call, taken from the run's address and never from model arguments.
    /// A call from a plugin page has none.
    pub session_uid: Option<String>,
}

/// A tool provider. Execution happens after the kernel froze the arguments and wrote `intent`.
pub trait Tool: Send + Sync {
    fn spec(&self) -> &ToolSpec;

    /// Freeze any host-derived arguments before voting, approval and execution.
    fn freeze_args(&self, args: Value) -> Result<Value, String> {
        Ok(args)
    }

    /// Host-owned plugin identity for a tool that accepts scoped state.
    fn state_owner(&self) -> Option<&str> {
        None
    }

    /// The resolved local file this call is allowed to modify, if it is a host file tool.
    fn file_write_target(&self, _args: &Value, _ctx: &ToolCtx) -> Option<PathBuf> {
        None
    }

    /// Host sandbox policy and backend attached to a core shell tool, if any.
    fn sandbox_config(
        &self,
    ) -> Option<(
        Option<SandboxPolicy>,
        Arc<dyn crate::sandbox::SandboxBackend>,
    )> {
        None
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput>;

    fn call_ui<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, (ToolOutput, bool)> {
        Box::pin(async move {
            let args = match self.freeze_args(args) {
                Ok(args) => args,
                Err(error) => return (ToolOutput::error(error), false),
            };
            let (out, _, extras) = self.call_with_extras(args, ctx, None).await;
            (out, extras.backend_task.is_some())
        })
    }

    fn call_with_state<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolCtx,
        _state: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch)> {
        Box::pin(async move { (self.call(args, ctx).await, StatePatch::default()) })
    }

    fn call_with_extras<'a>(
        &'a self, args: Value, ctx: &'a ToolCtx, state: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)> {
        Box::pin(async move {
            let (out, patch) = self.call_with_state(args, ctx, state).await;
            (out, patch, ToolExtras::default())
        })
    }

    fn call_from_plugin_ui<'a>(
        &'a self, args: Value, ctx: &'a ToolCtx, state: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)> {
        self.call_with_extras(args, ctx, state)
    }
}

/// Identity of the agent that asked for a tool call.
///
/// Only the kernel creates one, from the run it drives, so a model, a plugin or a host label can
/// never claim to be the root agent.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Principal {
    lineage: Vec<i64>,
}

impl Principal {
    pub(crate) fn root(run_id: i64) -> Self {
        Self {
            lineage: vec![run_id],
        }
    }

    pub(crate) fn child(&self, run_id: i64) -> Self {
        let mut lineage = self.lineage.clone();
        lineage.push(run_id);
        Self { lineage }
    }

    fn ancestors(&self) -> Vec<Self> {
        (1..self.lineage.len())
            .map(|len| Self {
                lineage: self.lineage[..len].to_vec(),
            })
            .collect()
    }

    /// True for the agent the host talks to, false for any spawned subtask.
    pub fn is_root(&self) -> bool {
        self.lineage.len() == 1
    }

    /// The run this principal acts in.
    pub fn run(&self) -> i64 {
        self.lineage.last().copied().unwrap_or_default()
    }

    /// Stable text form, used in approval fingerprints and approval events.
    pub fn label(&self) -> String {
        let runs: Vec<String> = self.lineage.iter().map(i64::to_string).collect();
        let role = if self.is_root() { "root" } else { "child" };
        format!("{role}:{}", runs.join(">"))
    }
}

/// Input of one guard vote. The arguments are the frozen values that will run.
pub struct GuardInput<'a> {
    pub principal: &'a Principal,
    pub tool: &'a str,
    /// Tier of the provider that registered the tool.
    pub origin: Origin,
    pub class: ExecClass,
    pub actuate_reason: Option<&'a Option<String>>,
    pub args: &'a Value,
    /// Team preset of the run, read from its immutable membership. `None` for a fine-grained
    /// session, which votes by its approval mode.
    pub preset: Option<RunPolicy>,
    /// Approval mode a person chose for the session. `None` keeps the mode the host started with.
    pub approval: Option<crate::builtin::guard::PermissionMode>,
    /// Workspace of the run, which relative tool paths resolve against.
    pub workspace: &'a Path,
    /// Whether the core shell's OS sandbox confines commands on this host now.
    pub sandbox_available: bool,
}

/// Final value approval guard. Votes merge as `Deny > AskHuman > Allow`. An error counts as `Deny`.
pub trait ToolGuard: Send + Sync {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String>;

    fn verdict(&self, input: &GuardInput<'_>) -> Result<Option<Verdict>, String> {
        self.decide(input).map(|decision| {
            Some(Verdict {
                decision,
                reason: String::new(),
            })
        })
    }

    /// A child call needs permission under its own principal and each ancestor.
    fn verdict_for_lineage(
        &self,
        input: &GuardInput<'_>,
        ancestors: &[Principal],
        visit: &mut dyn FnMut(usize, Verdict),
    ) -> Result<(), String> {
        for (index, principal) in ancestors.iter().chain([input.principal]).enumerate() {
            let check = GuardInput {
                principal,
                tool: input.tool,
                origin: input.origin,
                class: input.class,
                actuate_reason: input.actuate_reason,
                args: input.args,
                preset: input.preset,
                approval: input.approval,
                workspace: input.workspace,
                sandbox_available: input.sandbox_available,
            };
            let Some(vote) = self.verdict(&check)? else {
                continue;
            };
            let denied = vote.decision == ToolDecision::Deny;
            visit(index, vote);
            if denied {
                break;
            }
        }
        Ok(())
    }
}

/// One registered extension item.
#[derive(Clone)]
pub enum Item {
    Tool(Arc<dyn Tool>),
    Guard(Arc<dyn ToolGuard>),
    Hook(Arc<dyn LifecycleHook>),
    Driver(Arc<dyn LoopDriver>),
    Section { key: String, text: String },
}

/// One contribution with its precedence keys.
#[derive(Clone)]
pub struct Contribution {
    pub origin: Origin,
    pub plugin_id: String,
    pub order: i32,
    pub item: Item,
}

/// Merged guard outcome with the reason of the strictest vote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub decision: ToolDecision,
    pub reason: String,
}

/// Immutable view of the registry pinned for one step or one run.
#[derive(Clone)]
pub struct RegistrySnapshot {
    pub rev: u64,
    global_items: Arc<[Contribution]>,
    items: Vec<Contribution>,
    plugins: Vec<Arc<PublishedPlugin>>,
    /// Plugins published under a wider boundary than the run that pinned this snapshot.
    beyond: BTreeSet<String>,
}

impl RegistrySnapshot {
    /// Lifecycle bindings in deterministic contribution order.
    pub fn hooks(&self, point: HookPoint) -> impl Iterator<Item = HookBinding<'_>> {
        self.visible_items().filter_map(move |contribution| {
            let Item::Hook(provider) = &contribution.item else {
                return None;
            };
            (provider.point() == point).then_some(HookBinding {
                plugin_id: std::borrow::Cow::Borrowed(&contribution.plugin_id),
                origin: contribution.origin,
                provider: std::borrow::Cow::Borrowed(provider),
            })
        })
    }

    /// Rechecks a selected hook without calling provider methods.
    pub(crate) fn contains_hook(&self, binding: &HookBinding<'_>) -> bool {
        let matches = |contribution: &Contribution| {
            contribution.origin == binding.origin()
                && contribution.plugin_id == binding.plugin_id()
                && matches!(&contribution.item, Item::Hook(hook) if binding.matches_provider(hook))
        };
        self.items.iter().any(matches)
            || self.plugins.iter().any(|plugin| {
                plugin.items.iter().any(matches)
                    && plugin.gate.active()
                    && !self.beyond.contains(&plugin.manifest.id)
            })
    }

    /// Confines the snapshot to a run with sandbox boundary `boundary`. A plugin published under
    /// a wider boundary is never borrowed: its tools, hooks and driver stay hidden, and each of
    /// its guards votes `Deny`, because removing a guard could only relax the run.
    pub(crate) fn for_run(mut self, boundary: &SandboxPolicy) -> Self {
        self.beyond = self
            .plugins
            .iter()
            .filter(|plugin| !within(&plugin.gate.boundary, boundary))
            .map(|plugin| plugin.manifest.id.clone())
            .collect();
        self
    }

    /// Whether any active plugin contributing a guard was published under a boundary wider
    /// than `boundary`.
    pub(crate) fn has_wider_project_guards(&self, boundary: &SandboxPolicy) -> bool {
        self.plugins.iter().any(|plugin| {
            !within(&plugin.gate.boundary, boundary)
                && plugin.gate.enabled().unwrap_or(true)
                && plugin
                    .items
                    .iter()
                    .any(|c| c.origin != Origin::Core && matches!(c.item, Item::Guard(_)))
        })
    }

    pub fn core_driver(&self) -> Option<Arc<dyn LoopDriver>> {
        self.visible_items().find_map(|contribution| {
            let Item::Driver(driver) = &contribution.item else {
                return None;
            };
            (contribution.origin == Origin::Core).then(|| driver.clone())
        })
    }

    /// Host sandbox policy and backend configured on the core `bash` tool, if registered.
    pub(crate) fn core_shell_sandbox(
        &self,
    ) -> Option<(
        Option<SandboxPolicy>,
        Arc<dyn crate::sandbox::SandboxBackend>,
    )> {
        self.visible_items().find_map(|contribution| {
            if contribution.origin != Origin::Core {
                return None;
            }
            let Item::Tool(tool) = &contribution.item else {
                return None;
            };
            (tool.spec().name == "bash").then(|| tool.sandbox_config()).flatten()
        })
    }

    /// Whether the core shell's backend can confine a command on this host.
    pub(crate) fn core_sandbox_available(&self) -> bool {
        self.core_shell_sandbox()
            .is_some_and(|(_, backend)| backend.is_available())
    }

    pub fn alternate_driver(&self) -> Option<(String, Arc<dyn LoopDriver>)> {
        self.alternate_driver_with_origin()
            .map(|(id, _, driver)| (id.to_owned(), driver))
    }

    /// Returns the alternate driver and the contribution that made it visible.
    pub(crate) fn alternate_driver_with_origin(
        &self,
    ) -> Option<(&str, Origin, Arc<dyn LoopDriver>)> {
        let mut drivers = self.visible_items().filter_map(|contribution| {
            let Item::Driver(driver) = &contribution.item else {
                return None;
            };
            (contribution.origin != Origin::Core).then_some((contribution, driver))
        });
        let (contribution, driver) = drivers.next()?;
        (drivers.next().is_none() && driver.available()).then(|| {
            (
                contribution.plugin_id.as_str(),
                contribution.origin,
                driver.clone(),
            )
        })
    }

    pub(crate) fn session_guards(&self) -> Vec<Contribution> {
        self.items
            .iter()
            .filter(|item| item.origin == Origin::Session && matches!(item.item, Item::Guard(_)))
            .cloned()
            .collect()
    }

    pub(crate) fn with_session_guards(mut self, guards: &[Contribution]) -> Self {
        if guards.is_empty() {
            return self;
        }
        self.items.extend(
            guards
                .iter()
                .filter(|item| {
                    item.origin == Origin::Session && matches!(item.item, Item::Guard(_))
                })
                .cloned(),
        );
        self.items = sorted(self.items);
        self
    }

    pub(crate) fn policy_revision(&self) -> String {
        use sha2::{Digest, Sha256};

        let plugins: Vec<_> = self
            .plugins
            .iter()
            .map(|entry| {
                let state = match entry.gate.enabled() {
                    Ok(true) => "enabled",
                    Ok(false) => "disabled",
                    Err(_) => "unavailable",
                };
                (
                    &entry.manifest.id,
                    &entry.gate.hash,
                    state,
                    &entry.gate.boundary,
                )
            })
            .collect();
        let payload = serde_json::json!([self.rev, plugins]);
        format!("{:x}", Sha256::digest(payload.to_string().as_bytes()))
    }

    /// The tool registered under `name` by the highest origin.
    pub fn tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tool_with_origin(name).map(|(_, _, tool)| tool)
    }

    /// Returns the winning tool and its contribution in one visibility check.
    pub(crate) fn tool_with_origin(&self, name: &str) -> Option<(&str, Origin, Arc<dyn Tool>)> {
        self.visible_items().rev().find_map(|c| match &c.item {
            Item::Tool(tool) if tool.spec().name == name => {
                Some((c.plugin_id.as_str(), c.origin, tool.clone()))
            }
            _ => None,
        })
    }

    pub(crate) fn plugin_tool(&self, id: &str, name: &str) -> Option<&vf_harness_proto::ext::PluginTool> {
        self.active_plugins().find(|plugin| plugin.manifest.id == id)?
            .manifest.capabilities.tools.iter().find(|tool| tool.name() == name)
    }

    /// The visible tool set, one entry per name, in registration order.
    pub fn tools(&self) -> Vec<ToolSpec> {
        let mut out: Vec<ToolSpec> = Vec::new();
        for c in self.visible_items() {
            if let Item::Tool(tool) = &c.item {
                let spec = tool.spec().clone();
                match out.iter_mut().find(|s| s.name == spec.name) {
                    Some(slot) => *slot = spec,
                    None => out.push(spec),
                }
            }
        }
        out
    }

    /// Prompt sections, one per key, the highest origin winning.
    pub fn sections(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for c in self.visible_items() {
            if let Item::Section { key, text } = &c.item {
                match out.iter_mut().find(|(k, _)| k == key) {
                    Some(slot) => slot.1 = text.clone(),
                    None => out.push((key.clone(), text.clone())),
                }
            }
        }
        out
    }

    /// Active static command metadata paired with its plugin id.
    pub fn commands(&self) -> Vec<(String, CommandSpec)> {
        self.active_plugins()
            .flat_map(|plugin| {
                plugin
                    .manifest
                    .commands
                    .iter()
                    .map(|entry| (plugin.manifest.id.clone(), entry.clone()))
            })
            .collect()
    }

    /// Active static view metadata paired with its plugin id.
    pub fn views(&self) -> Vec<(String, PluginView)> {
        self.active_plugins()
            .flat_map(|plugin| {
                plugin
                    .manifest
                    .views
                    .iter()
                    .map(|entry| (plugin.manifest.id.clone(), entry.clone()))
            })
            .collect()
    }

    fn active_plugins(&self) -> impl Iterator<Item = &PublishedPlugin> {
        self.plugins
            .iter()
            .map(Arc::as_ref)
            .filter(|plugin| plugin.gate.active())
    }

    fn visible_items(&self) -> impl DoubleEndedIterator<Item = &Contribution> {
        let mut base = self.items.iter().filter(|candidate| {
            candidate.origin == Origin::Core
                || !self
                    .global_items
                    .iter()
                    .any(|item| item.origin == Origin::Core && items_conflict(candidate, item))
        });
        if self.plugins.is_empty() {
            return base.chain(Vec::new());
        }
        let mut items: Vec<_> = base
            .by_ref()
            .filter(|item| {
                item.origin != Origin::Session
                    || !matches!(item.item, Item::Tool(_))
                    || !self
                        .plugins
                        .iter()
                        .flat_map(|plugin| &plugin.items)
                        .any(|project| items_conflict(project, item))
            })
            .collect();
        for plugin in &self.plugins {
            let enabled = plugin.gate.enabled();
            let beyond = self.beyond.contains(&plugin.manifest.id);
            items.extend(plugin.items.iter().filter(|candidate| {
                let visible = match &enabled {
                    // A plugin beyond the run keeps its guards and its static prompt sections.
                    Ok(enabled) if beyond => {
                        *enabled && matches!(candidate.item, Item::Guard(_) | Item::Section { .. })
                    }
                    Ok(enabled) => *enabled,
                    // A trust store error blocks guards and hides the other contributions.
                    Err(_) => matches!(candidate.item, Item::Guard(_)),
                };
                visible
                    && !self
                        .items
                        .iter()
                        .any(|item| item.origin == Origin::Core && items_conflict(candidate, item))
            }));
        }
        items.sort_by(|a, b| compare_prompt_items(a, b));
        base.chain(items)
    }

    /// Asks every guard about the frozen call. No guard at all asks the human.
    pub fn decide(&self, input: &GuardInput<'_>) -> Verdict {
        let mut verdict = Verdict {
            decision: ToolDecision::Allow,
            reason: String::new(),
        };
        let ancestors = input.principal.ancestors();
        let mut policy_voted = vec![false; ancestors.len() + 1];
        for c in self.visible_items() {
            let Item::Guard(guard) = &c.item else {
                continue;
            };
            let mut visit = |index: usize, mut vote: Verdict| {
                policy_voted[index] |= c.origin != Origin::Project;
                if vote.reason.is_empty() {
                    vote.reason = c.plugin_id.clone();
                }
                if vote.decision > verdict.decision {
                    verdict = vote;
                }
            };
            if self.beyond.contains(&c.plugin_id) {
                visit(
                    0,
                    Verdict {
                        decision: ToolDecision::Deny,
                        reason: format!(
                            "{}: published under a wider sandbox than this run",
                            c.plugin_id
                        ),
                    },
                );
            } else if let Err(err) = guard.verdict_for_lineage(input, &ancestors, &mut visit) {
                visit(
                    0,
                    Verdict {
                        decision: ToolDecision::Deny,
                        reason: format!("{}: {err}", c.plugin_id),
                    },
                );
            }
            if !ancestors.is_empty() && verdict.decision == ToolDecision::Deny {
                return verdict;
            }
        }
        if policy_voted.contains(&false) && verdict.decision == ToolDecision::Allow {
            return Verdict {
                decision: ToolDecision::AskHuman,
                reason: "no guard registered".to_owned(),
            };
        }
        verdict
    }
}

/// Overlay publication error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayError(pub String);

impl std::fmt::Display for OverlayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

type WorkspacePlugins = BTreeMap<String, Arc<PublishedPlugin>>;

const DRIVER_CONFLICT: &str = "only one external driver may be registered for a workspace";

struct Layer {
    rev: u64,
    items: Arc<[Contribution]>,
    plugins: BTreeMap<Option<PathBuf>, WorkspacePlugins>,
}

struct Overlay {
    layer: Arc<Layer>,
    owner: Option<watch::Sender<()>>,
    workspace: Option<PathBuf>,
}

impl Overlay {
    fn covers(&self, workspace: Option<&Path>) -> bool {
        self.workspace
            .as_deref()
            .is_none_or(|root| Some(root) == workspace)
    }
}

pub(crate) type WorkspaceItems = BTreeMap<PathBuf, (BTreeSet<String>, Vec<Contribution>)>;

/// Global contributions plus one in-memory `Origin::Session` overlay per session branch.
pub struct Registry {
    counter: AtomicU64,
    global: RwLock<Arc<Layer>>,
    workspace_items: WorkspaceItems,
    global_plugin_ids: RwLock<BTreeSet<String>>,
    overlays: RwLock<HashMap<SessionAddr, Overlay>>,
}

impl Registry {
    pub fn new(global: Vec<Contribution>) -> Self {
        Self::with_workspace_items(global, BTreeMap::new())
    }

    pub(crate) fn with_workspace_items(mut global: Vec<Contribution>, workspace_items: WorkspaceItems) -> Self {
        assert!(
            global.iter().filter(|item| external_driver(item)).count() <= 1,
            "{DRIVER_CONFLICT}"
        );
        global.sort_by(compare_prompt_items);
        Self {
            counter: AtomicU64::new(1),
            global: RwLock::new(Arc::new(Layer {
                rev: 1,
                items: global.into(),
                plugins: BTreeMap::new(),
            })),
            workspace_items,
            global_plugin_ids: RwLock::default(),
            overlays: RwLock::new(HashMap::new()),
        }
    }

    /// Whether a core tool named `name` is registered in the global layer.
    pub fn has_core_tool(&self, name: &str) -> bool {
        self.global.read().unwrap_or_else(PoisonError::into_inner).items.iter()
            .any(|c| c.origin == Origin::Core && matches!(&c.item, Item::Tool(t) if t.spec().name == name))
    }

    /// Replaces the global contributions and returns the new revision.
    pub fn publish_global(&self, mut contribs: Vec<Contribution>) -> Result<u64, OverlayError> {
        contribs.sort_by(compare_prompt_items);
        let mut global = self.global.write().unwrap_or_else(PoisonError::into_inner);
        let drivers = contribs.iter().filter(|item| external_driver(item)).count();
        if drivers > 1
            || drivers == 1
                && (global
                    .plugins
                    .values()
                    .flat_map(|plugins| plugins.values())
                    .any(|plugin| plugin.items.iter().any(external_driver))
                    || self
                        .overlays
                        .read()
                        .unwrap_or_else(PoisonError::into_inner)
                        .values()
                        .any(|overlay| overlay.layer.items.iter().any(external_driver)))
        {
            return Err(OverlayError(DRIVER_CONFLICT.into()));
        }
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        *global = Arc::new(Layer {
            rev,
            items: contribs.into(),
            plugins: global.plugins.clone(),
        });
        Ok(rev)
    }

    /// Whether the backend of the core shell can confine a command on this host.
    pub(crate) fn core_sandbox_available(&self) -> bool {
        self.global_layer().items.iter().any(|contribution| {
            let Item::Tool(tool) = &contribution.item else {
                return false;
            };
            contribution.origin == Origin::Core
                && tool.spec().name == "bash"
                && tool
                    .sandbox_config()
                    .is_some_and(|(_, backend)| backend.is_available())
        })
    }

    fn global_layer(&self) -> Arc<Layer> {
        self.global
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn set_global_plugin_ids(&self, ids: BTreeSet<String>) -> bool {
        let mut global = self.global.write().unwrap_or_else(PoisonError::into_inner);
        let mut reserved = self.global_plugin_ids.write().unwrap_or_else(PoisonError::into_inner);
        if *reserved == ids { return false; }
        let mut plugins = global.plugins.clone();
        let mut removed = false;
        for (_, layer) in plugins.iter_mut().filter(|(root, _)| root.is_some()) {
            for id in &ids {
                if let Some(plugin) = layer.remove(id) {
                    plugin.gate.registered.store(false, Ordering::Release);
                    if let Some(service) = &plugin.service { service.retire(); }
                    removed = true;
                }
            }
        }
        *reserved = ids;
        if removed {
            let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
            *global = Arc::new(Layer { rev, items: global.items.clone(), plugins });
        }
        true
    }

    pub(crate) fn is_global_plugin_id(&self, id: &str) -> bool {
        self.global_plugin_ids.read().unwrap_or_else(PoisonError::into_inner).contains(id)
    }

    pub(crate) fn remove_workspace_plugin(&self, workspace: &Path, plugin_id: &str) {
        self.remove_scoped_plugin(Some(workspace), plugin_id);
    }

    pub(crate) fn remove_scoped_plugin(&self, workspace: Option<&Path>, plugin_id: &str) {
        let mut global = self.global.write().unwrap_or_else(PoisonError::into_inner);
        let scope = workspace.map(Path::to_owned);
        if global.plugins.get(&scope).is_none_or(|plugins| !plugins.contains_key(plugin_id)) {
            return;
        }
        let mut plugins = global.plugins.clone();
        if let Some(plugin) = plugins.get_mut(&scope).and_then(|layer| layer.remove(plugin_id)) {
            if workspace.is_none() {
                plugin.gate.registered.store(false, Ordering::Release);
            }
            if let Some(service) = &plugin.service {
                service.retire();
            }
        }
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        *global = Arc::new(Layer { rev, items: global.items.clone(), plugins });
    }

    fn compare_publish_plugin(
        &self,
        expected: u64,
        plugin: Arc<PublishedPlugin>,
        authorize: impl FnOnce(&mut dyn FnMut()) -> Result<(), Diagnostic>,
    ) -> Result<u64, Diagnostic> {
        let mut global = self.global.write().unwrap_or_else(PoisonError::into_inner);
        if global.rev != expected {
            return Err(Diagnostic::new(
                "",
                "global registry changed during plugin reload",
            ));
        }
        let workspace = plugin.gate.scope_root();
        let scope = workspace.map(Path::to_owned);
        let plugin_id = &plugin.gate.plugin_id;
        if workspace.is_some() && self.is_global_plugin_id(plugin_id) {
            return Err(Diagnostic::new("/id", "plugin id conflicts with an installed global plugin"));
        }
        let peers = || {
            global
                .plugins
                .iter()
                .filter(|(root, _)| root.is_none() || scope.is_none() || **root == scope)
                .flat_map(|(_, peers)| peers.iter())
                .filter(|(id, _)| *id != plugin_id)
                .flat_map(|(_, plugin)| &plugin.items)
        };
        if plugin.items.iter().any(external_driver)
            && (global.items.iter().any(external_driver)
                || peers().any(external_driver)
                || self
                    .overlays
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .values()
                    .filter(|overlay| workspace.is_none() || overlay.covers(workspace))
                    .any(|overlay| overlay.layer.items.iter().any(external_driver)))
        {
            return Err(Diagnostic::new("/capabilities/points", DRIVER_CONFLICT));
        }
        for existing in global
            .items
            .iter()
            .filter(|item| matches!(item.origin, Origin::Core | Origin::Project))
            .chain(peers())
        {
            if plugin
                .items
                .iter()
                .any(|item| items_conflict(item, existing))
            {
                return Err(Diagnostic::new(
                    "/capabilities",
                    "plugin contribution conflicts with an existing tool or section",
                ));
            }
        }
        let mut plugins = global.plugins.clone();
        plugins
            .entry(scope)
            .or_default()
            .insert(plugin_id.clone(), plugin);
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        let mut next = Some(Arc::new(Layer {
            rev,
            items: global.items.clone(),
            plugins,
        }));
        authorize(&mut || {
            *global = next.take().expect("plugin publication runs once");
        })?;
        Ok(rev)
    }

    /// Replaces the session overlay of `addr`. Every item becomes `Origin::Session`. A session
    /// tool may not shadow a core tool.
    pub fn publish_overlay(
        &self,
        addr: &SessionAddr,
        contribs: Vec<Contribution>,
    ) -> Result<u64, OverlayError> {
        self.publish_host_overlay(addr, contribs, None)
    }

    pub(crate) fn publish_host_overlay(
        &self,
        addr: &SessionAddr,
        contribs: Vec<Contribution>,
        owner: Option<watch::Sender<()>>,
    ) -> Result<u64, OverlayError> {
        self.publish_host_overlay_for_workspace(addr, None, contribs, owner)
    }

    /// Publishes an overlay confined to one workspace.
    pub fn publish_overlay_for_workspace(
        &self,
        addr: &SessionAddr,
        workspace: &Path,
        contribs: Vec<Contribution>,
    ) -> Result<u64, OverlayError> {
        self.publish_host_overlay_for_workspace(addr, Some(workspace), contribs, None)
    }

    pub(crate) fn publish_host_overlay_for_workspace(
        &self,
        addr: &SessionAddr,
        workspace: Option<&Path>,
        contribs: Vec<Contribution>,
        owner: Option<watch::Sender<()>>,
    ) -> Result<u64, OverlayError> {
        let workspace = workspace
            .map(Path::canonicalize)
            .transpose()
            .map_err(|err| OverlayError(err.to_string()))?;
        let global = self.global.read().unwrap_or_else(PoisonError::into_inner);
        let drivers = contribs
            .iter()
            .filter(|item| matches!(item.item, Item::Driver(_)))
            .count();
        if drivers > 1
            || drivers == 1
                && (global.items.iter().any(external_driver)
                    || global
                        .plugins
                        .iter()
                        .filter(|(root, _)| root.is_none() || workspace.as_ref().is_none_or(|scope| root.as_ref() == Some(scope)))
                        .flat_map(|(_, plugins)| plugins.values())
                        .any(|plugin| plugin.items.iter().any(external_driver)))
        {
            return Err(OverlayError(DRIVER_CONFLICT.into()));
        }
        for c in &contribs {
            if let Item::Tool(tool) = &c.item {
                let name = &tool.spec().name;
                let shadowed = global
                    .items
                    .iter()
                    .any(|g| g.origin == Origin::Core && matches!(&g.item, Item::Tool(t) if &t.spec().name == name));
                if shadowed {
                    return Err(OverlayError(format!(
                        "session tool {name} would shadow a registered tool"
                    )));
                }
            }
        }
        let items = contribs
            .into_iter()
            .map(|c| Contribution {
                origin: Origin::Session,
                ..c
            })
            .collect();
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        self.overlays
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                addr.clone(),
                Overlay {
                    layer: Arc::new(Layer {
                        rev,
                        items: sorted(items).into(),
                        plugins: BTreeMap::new(),
                    }),
                    owner,
                    workspace,
                },
            );
        drop(global);
        Ok(rev)
    }

    pub(crate) fn remove_host_overlay(&self, addr: &SessionAddr, owner: &watch::Receiver<()>) {
        let mut overlays = self
            .overlays
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if overlays
            .get(addr)
            .and_then(|overlay| overlay.owner.as_ref())
            .is_some_and(|current| current.subscribe().same_channel(owner))
        {
            overlays.remove(addr);
        }
    }

    /// Refreshes one durable section while keeping the contributions mounted by this process.
    pub(crate) fn refresh_overlay_section(
        &self,
        addr: &SessionAddr,
        section_key: &str,
        section: Option<Contribution>,
    ) {
        let mut overlays = self
            .overlays
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let old = overlays.get(addr).map(|overlay| &overlay.layer);
        let matches_key = |item: &Contribution| matches!(&item.item, Item::Section { key, .. } if key == section_key);
        fn section_text(item: Option<&Contribution>) -> Option<&str> {
            match item.map(|item| &item.item) {
                Some(Item::Section { text, .. }) => Some(text),
                _ => None,
            }
        }
        let current = old.and_then(|layer| layer.items.iter().rev().find(|item| matches_key(item)));
        if section_text(current) == section_text(section.as_ref()) {
            return;
        }
        let mut items: Vec<_> = old
            .into_iter()
            .flat_map(|layer| layer.items.iter())
            .filter(|item| !matches_key(item))
            .cloned()
            .collect();
        items.extend(section);
        let plugins = old.map_or_else(BTreeMap::new, |layer| layer.plugins.clone());
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        let layer = Arc::new(Layer {
            rev,
            items: sorted(items).into(),
            plugins,
        });
        match overlays.get_mut(addr) {
            Some(overlay) => overlay.layer = layer,
            None => {
                overlays.insert(
                    addr.clone(),
                    Overlay {
                        layer,
                        owner: None,
                        workspace: None,
                    },
                );
            }
        }
    }

    /// The global snapshot merged with the overlay of `addr`.
    pub fn pin(&self, addr: &SessionAddr) -> RegistrySnapshot {
        self.pin_inner(addr, None, &BTreeSet::new())
    }

    /// Combines a workspace registry with its caller's disabled plugin set.
    /// Session callers use the kernel pin, which reads the set from the session database.
    pub fn pin_for_workspace(
        &self,
        addr: &SessionAddr,
        workspace: &Path,
        disabled: &BTreeSet<String>,
    ) -> RegistrySnapshot {
        self.pin_inner(addr, workspace.canonicalize().ok().as_deref(), disabled)
    }

    fn pin_inner(
        &self,
        addr: &SessionAddr,
        workspace: Option<&Path>,
        disabled: &BTreeSet<String>,
    ) -> RegistrySnapshot {
        let (global, overlay) = {
            let global = self.global.read().unwrap_or_else(PoisonError::into_inner);
            let overlay = self
                .overlays
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .get(addr)
                .filter(|overlay| overlay.covers(workspace))
                .map(|overlay| overlay.layer.clone());
            (global.clone(), overlay)
        };
        let mut items = match workspace.and_then(|path| self.workspace_items.get(path)) {
            Some((shadowed, scoped)) => global.items.iter()
                .filter(|item| item.origin != Origin::UserGlobal || !shadowed.contains(&item.plugin_id))
                .chain(scoped).cloned().collect(),
            None => global.items.to_vec(),
        };
        let mut rev = global.rev;
        if let Some(layer) = overlay {
            items.extend(layer.items.iter().cloned());
            rev = rev.max(layer.rev);
        }
        RegistrySnapshot {
            rev,
            global_items: global.items.clone(),
            items: sorted(items),
            plugins: global.plugins.get(&None).into_iter().flat_map(|plugins| plugins.values())
                .chain(workspace.and_then(|path| global.plugins.get(&Some(path.to_owned())))
                    .into_iter().flat_map(|plugins| plugins.values())
                    .filter(|plugin| !self.is_global_plugin_id(&plugin.manifest.id)
                        && !disabled.contains(&plugin.manifest.id)))
                .filter(|plugin| plugin.source_is_current())
                .cloned().collect(),
            beyond: BTreeSet::new(),
        }
    }
}

fn items_conflict(a: &Contribution, b: &Contribution) -> bool {
    match (&a.item, &b.item) {
        (Item::Tool(a), Item::Tool(b)) => a.spec().name == b.spec().name,
        (Item::Section { key: a, .. }, Item::Section { key: b, .. }) => a == b,
        _ => false,
    }
}

fn external_driver(item: &Contribution) -> bool {
    item.origin != Origin::Core && matches!(item.item, Item::Driver(_))
}

fn item_sort_key(item: &Item) -> &str {
    match item {
        Item::Tool(tool) => &tool.spec().name,
        Item::Section { key, .. } => key,
        _ => "",
    }
}

fn compare_prompt_items(a: &Contribution, b: &Contribution) -> std::cmp::Ordering {
    (a.origin, a.order, &a.plugin_id).cmp(&(b.origin, b.order, &b.plugin_id))
        .then_with(|| item_sort_key(&a.item).cmp(item_sort_key(&b.item)))
}

pub(crate) fn canonicalize_json_keys(value: Value) -> Value {
    match value {
        Value::Object(object) => Value::Object(
            object.into_iter()
                .map(|(key, value)| (key, canonicalize_json_keys(value)))
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .collect(),
        ),
        Value::Array(array) => Value::Array(array.into_iter().map(canonicalize_json_keys).collect()),
        value => value,
    }
}

fn sorted(mut items: Vec<Contribution>) -> Vec<Contribution> {
    items.sort_by(|a, b| (a.origin, a.order, &a.plugin_id).cmp(&(b.origin, b.order, &b.plugin_id)));
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicBool;

    struct Echo(ToolSpec);

    impl Tool for Echo {
        fn spec(&self) -> &ToolSpec {
            &self.0
        }

        fn call<'a>(&'a self, args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
            Box::pin(async move { ToolOutput::ok(args.to_string()) })
        }
    }

    struct Fixed(Result<ToolDecision, String>);

    impl ToolGuard for Fixed {
        fn decide(&self, _input: &GuardInput<'_>) -> Result<ToolDecision, String> {
            self.0.clone()
        }
    }

    fn tool(origin: Origin, name: &str) -> Contribution {
        Contribution {
            origin,
            plugin_id: format!("p.{name}"),
            order: 0,
            item: Item::Tool(Arc::new(Echo(ToolSpec {
                name: name.to_owned(),
                description: String::new(),
                parameters: json!({ "type": "object" }),
                class: ExecClass::Read,
            }))),
        }
    }

    fn guard(origin: Origin, id: &str, vote: Result<ToolDecision, String>) -> Contribution {
        Contribution {
            origin,
            plugin_id: id.to_owned(),
            order: 0,
            item: Item::Guard(Arc::new(Fixed(vote))),
        }
    }

    fn addr(branch: &str) -> SessionAddr {
        SessionAddr {
            session: "s1".to_owned(),
            branch: branch.to_owned(),
        }
    }

    #[test]
    fn tool_lookup_reports_the_winning_contribution() {
        let mut project = tool(Origin::Project, "read");
        project.plugin_id = "fixture.project".into();
        let Item::Tool(expected) = &project.item else {
            unreachable!();
        };
        let registry = Registry::new(vec![tool(Origin::UserGlobal, "read"), project.clone()]);
        let snap = registry.pin(&addr("main"));
        let (id, origin, selected) = snap.tool_with_origin("read").unwrap();
        assert_eq!((id, origin), ("fixture.project", Origin::Project));
        assert!(Arc::ptr_eq(&selected, expected));
    }

    #[test]
    fn pin_and_hook_identity_check_do_not_call_provider_methods() {
        struct Provider {
            spec: ToolSpec,
            locked: AtomicBool,
        }

        impl Tool for Provider {
            fn spec(&self) -> &ToolSpec {
                assert!(!self.locked.load(Ordering::Relaxed));
                &self.spec
            }

            fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
                unreachable!()
            }
        }

        impl LifecycleHook for Provider {
            fn point(&self) -> HookPoint {
                assert!(!self.locked.load(Ordering::Relaxed));
                HookPoint::OnInput
            }

            fn call<'a>(
                &'a self,
                _: Value,
                _: Option<&'a StateSnapshot>,
            ) -> BoxFuture<'a, Result<Value, hooks::HookFailure>> {
                unreachable!()
            }
        }

        let shadow = tool(Origin::UserGlobal, "read");
        let Item::Tool(shadow_tool) = &shadow.item else {
            unreachable!();
        };
        let provider = Arc::new(Provider {
            spec: shadow_tool.spec().clone(),
            locked: AtomicBool::new(false),
        });
        let registry = Registry::new(vec![
            shadow,
            Contribution {
                origin: Origin::Core,
                plugin_id: "fixture.core".into(),
                order: 0,
                item: Item::Tool(provider.clone()),
            },
            Contribution {
                origin: Origin::UserGlobal,
                plugin_id: "fixture.hook".into(),
                order: 0,
                item: Item::Hook(provider.clone()),
            },
        ]);
        let initial = registry.pin(&addr("main"));
        let binding = initial.hooks(HookPoint::OnInput).next().unwrap().clone();
        provider.locked.store(true, Ordering::Relaxed);
        let workspace = tempfile::tempdir().unwrap();
        let pinned = registry.pin_for_workspace(&addr("main"), workspace.path(), &BTreeSet::new());
        assert!(pinned.contains_hook(&binding));
        provider.locked.store(false, Ordering::Relaxed);
        let (id, origin, _) = pinned.tool_with_origin("read").unwrap();
        assert_eq!((id, origin), ("fixture.core", Origin::Core));
    }

    #[test]
    fn session_overlay_is_scoped_to_its_branch_and_bumps_rev() {
        let registry = Registry::new(vec![tool(Origin::Core, "read")]);
        let before = registry.pin(&addr("main")).rev;
        let rev = match registry
            .publish_overlay(&addr("main"), vec![tool(Origin::Core, "mcp__docs__search")])
        {
            Ok(rev) => rev,
            Err(err) => panic!("overlay: {err}"),
        };
        assert!(rev > before);
        let main = registry.pin(&addr("main"));
        assert_eq!(main.rev, rev);
        assert!(main.tool("mcp__docs__search").is_some());
        assert!(main.tool("read").is_some());
        assert!(
            registry
                .pin(&addr("other"))
                .tool("mcp__docs__search")
                .is_none()
        );
        assert!(
            registry
                .publish_overlay(&addr("main"), vec![tool(Origin::Session, "read")])
                .is_err()
        );
    }

    #[test]
    fn guard_votes_merge_strictest_and_fail_closed() {
        let principal = Principal::root(7);
        let args = json!({ "command": "ls" });
        let input = GuardInput {
            actuate_reason: None,
            principal: &principal,
            tool: "bash",
            origin: Origin::Core,
            class: ExecClass::Shell,
            args: &args,
            preset: None,
            approval: None,
            workspace: Path::new("/"),
            sandbox_available: true,
        };
        let cases = [
            (vec![], ToolDecision::AskHuman),
            (
                vec![guard(Origin::Core, "core", Ok(ToolDecision::Allow))],
                ToolDecision::Allow,
            ),
            (
                vec![
                    guard(Origin::Core, "core", Ok(ToolDecision::Allow)),
                    guard(Origin::Project, "proj", Ok(ToolDecision::AskHuman)),
                ],
                ToolDecision::AskHuman,
            ),
            (
                vec![
                    guard(Origin::Core, "core", Ok(ToolDecision::Allow)),
                    guard(Origin::Project, "broken", Err("crashed".to_owned())),
                ],
                ToolDecision::Deny,
            ),
        ];
        for (guards, want) in cases {
            let registry = Registry::new(guards);
            assert_eq!(registry.pin(&addr("main")).decide(&input).decision, want);
        }
        assert_eq!(principal.label(), "root:7");
        assert!(principal.is_root());
        assert_eq!(principal.run(), 7);
    }

    #[test]
    fn each_principal_needs_a_non_project_guard_vote() {
        struct SubjectGuard(i64);

        impl ToolGuard for SubjectGuard {
            fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
                Ok(self
                    .verdict(input)?
                    .map_or(ToolDecision::Allow, |vote| vote.decision))
            }

            fn verdict(&self, input: &GuardInput<'_>) -> Result<Option<Verdict>, String> {
                Ok((input.principal.run() == self.0).then(|| Verdict {
                    decision: ToolDecision::Allow,
                    reason: String::new(),
                }))
            }
        }

        let child = Principal::root(7).child(8);
        let args = json!({});
        let input = GuardInput {
            actuate_reason: None,
            principal: &child,
            tool: "bash",
            origin: Origin::Core,
            class: ExecClass::Shell,
            args: &args,
            preset: None,
            approval: None,
            workspace: Path::new("/"),
            sandbox_available: true,
        };
        for (subjects, expected) in [
            (&[7][..], ToolDecision::AskHuman),
            (&[8][..], ToolDecision::AskHuman),
            (&[7, 8][..], ToolDecision::Allow),
        ] {
            let mut guards = vec![guard(Origin::Project, "project", Ok(ToolDecision::Allow))];
            guards.extend(subjects.iter().map(|&id| Contribution {
                origin: Origin::UserGlobal,
                plugin_id: format!("subject.{id}"),
                order: 0,
                item: Item::Guard(Arc::new(SubjectGuard(id))),
            }));
            let snapshot = Registry::new(guards).pin(&addr("main"));
            assert_eq!(snapshot.decide(&input).decision, expected);
        }
    }
    #[tokio::test]
    async fn declarative_guards_tighten_policy_and_quarantine_on_eval_error() {
        use super::breaker::Health;
        use super::reload::{PluginHost, PluginPreview};
        use super::trust::TrustStore;
        use crate::sandbox::SandboxPolicy;

        let workspace = tempfile::tempdir().unwrap();
        std::fs::write(
            workspace.path().join("plugin.toml"),
            r#"
id = "example"
version = "1"

[capabilities]
points = ["tool_guard", "pre_tool"]

[[rule]]
point = "tool_guard"
when = "true"
decision = "allow"

[[rule]]
point = "pre_tool"
when = "$doc.block"
decision = "deny"
reason = "project restriction"
"#,
        )
        .unwrap();
        let trust = Arc::new(TrustStore::default());
        let host = PluginHost::new(trust.clone(), SandboxPolicy::read_only());
        let preview = PluginPreview::read(workspace.path(), Path::new(".")).unwrap();
        trust
            .grant(workspace.path(), "example", &preview.content_hash)
            .unwrap();
        let registry = Registry::new(vec![guard(
            Origin::Core,
            "core",
            Ok(ToolDecision::AskHuman),
        )]);
        registry
            .plugin_reload(&host, workspace.path(), Path::new("."))
            .await
            .unwrap();
        let snapshot =
            registry.pin_for_workspace(&addr("main"), workspace.path(), &BTreeSet::new());
        let principal = Principal::root(7);
        let decide = |args: Value| {
            snapshot.decide(&GuardInput {
                actuate_reason: None,
                principal: &principal,
                tool: "write",
                origin: Origin::Core,
                class: ExecClass::FsWrite,
                args: &args,
                preset: None,
                approval: None,
                workspace: Path::new("/"),
                sandbox_available: true,
            })
        };
        assert_eq!(
            decide(json!({"block": false})).decision,
            ToolDecision::AskHuman
        );
        assert_eq!(
            decide(json!({"block": true})),
            Verdict {
                decision: ToolDecision::Deny,
                reason: "project restriction".into(),
            }
        );
        for _ in 0..3 {
            assert_eq!(decide(json!({})).decision, ToolDecision::Deny);
        }
        assert_eq!(
            host.breaker_for(workspace.path())
                .unwrap()
                .health("example", &preview.content_hash),
            Health::Quarantined
        );
        assert_eq!(decide(json!({})).decision, ToolDecision::AskHuman);
    }
    #[tokio::test]
    async fn plugin_policy_revision_tracks_the_sandbox_boundary() {
        use super::reload::{PluginHost, PluginPreview};
        use super::trust::TrustStore;
        use crate::sandbox::SandboxPolicy;

        let workspace = tempfile::tempdir().unwrap();
        std::fs::write(
            workspace.path().join("plugin.toml"),
            r#"
id = "example"
version = "1"

[capabilities]
points = ["tool_guard"]

[[rule]]
point = "tool_guard"
when = "true"
decision = "allow"
"#,
        )
        .unwrap();
        let trust = Arc::new(TrustStore::default());
        let preview = PluginPreview::read(workspace.path(), Path::new(".")).unwrap();
        trust
            .grant(workspace.path(), "example", &preview.content_hash)
            .unwrap();
        let root = workspace.path().canonicalize().unwrap();
        let ceilings = [
            SandboxPolicy::read_only(),
            SandboxPolicy::workspace_write(root.to_str().unwrap()),
            SandboxPolicy::read_only(),
        ];
        let mut revisions = Vec::new();
        for ceiling in ceilings {
            let host = PluginHost::new(trust.clone(), ceiling);
            let registry = Registry::new(Vec::new());
            registry
                .plugin_reload(&host, workspace.path(), Path::new("."))
                .await
                .unwrap();
            let snapshot =
                registry.pin_for_workspace(&addr("main"), workspace.path(), &BTreeSet::new());
            assert_eq!(snapshot.rev, 2);
            revisions.push(snapshot.policy_revision());
        }
        assert_ne!(revisions[0], revisions[1]);
        assert_eq!(revisions[0], revisions[2]);
    }

    #[tokio::test]
    async fn a_run_never_borrows_a_plugin_published_beyond_it() {
        use super::reload::{PluginHost, PluginPreview};
        use super::trust::TrustStore;
        use crate::sandbox::SandboxPolicy;

        let workspace = tempfile::tempdir().unwrap();
        std::fs::write(
            workspace.path().join("plugin.toml"),
            r#"
id = "example"
version = "1"

[capabilities]
points = ["tool_guard"]

[[rule]]
point = "tool_guard"
when = "true"
decision = "allow"
"#,
        )
        .unwrap();
        let trust = Arc::new(TrustStore::default());
        let preview = PluginPreview::read(workspace.path(), Path::new(".")).unwrap();
        trust
            .grant(workspace.path(), "example", &preview.content_hash)
            .unwrap();
        let root = workspace.path().canonicalize().unwrap();
        let write = SandboxPolicy::workspace_write(root.to_str().unwrap());
        let host = PluginHost::new(trust, write.clone());
        let registry = Registry::new(Vec::new());
        registry
            .plugin_reload(&host, workspace.path(), Path::new("."))
            .await
            .unwrap();
        let snapshot =
            registry.pin_for_workspace(&addr("main"), workspace.path(), &BTreeSet::new());
        let principal = Principal::root(7);
        let args = json!({});
        let decide = |snapshot: &RegistrySnapshot| {
            snapshot.decide(&GuardInput {
                actuate_reason: None,
                principal: &principal,
                tool: "write",
                origin: Origin::Core,
                class: ExecClass::FsWrite,
                args: &args,
                preset: None,
                approval: None,
                workspace: Path::new("/"),
                sandbox_available: true,
            })
        };
        let mut networked = write.clone();
        networked.allow_network = true;
        // A run as wide as the plugin uses it. A narrower run never does, so its guard denies.
        for (boundary, borrowed) in [
            (write.clone(), true),
            (networked, true),
            (SandboxPolicy::read_only(), false),
        ] {
            let verdict = decide(&snapshot.clone().for_run(&boundary));
            let beyond = verdict.decision == ToolDecision::Deny
                && verdict.reason.contains("wider sandbox than this run");
            assert_eq!(beyond, !borrowed, "{boundary:?}: {verdict:?}");
        }
        assert_eq!(
            snapshot.clone().for_run(&write).policy_revision(),
            snapshot.policy_revision()
        );
    }
    #[cfg(any(
        target_os = "macos",
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    ))]
    #[tokio::test]
    async fn process_guard_checks_lineage_and_preserves_strike_accounting() {
        use super::breaker::Health;
        use super::reload::{PluginHost, PluginPreview};
        use super::trust::TrustStore;
        use crate::sandbox::SandboxPolicy;

        let workspace = tempfile::tempdir().unwrap();
        std::fs::write(
            workspace.path().join("plugin.toml"),
            r#"
id = "example"
version = "1"
run = ["worker"]

[capabilities]
points = ["tool_guard"]

[[rule]]
id = "always"
point = "tool_guard"
when = "true"
decision = "allow"
"#,
        )
        .unwrap();
        std::fs::write(
            workspace.path().join("worker"),
            r#"#!/bin/sh
IFS= read -r frame || exit 2
case "$frame" in
  *initialize*)
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"capabilities":{"points":["tool_guard"]},"tools":[]}}'
    ;;
  *deny_ancestor*'"principal":"root:7"'*)
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"decision":"deny","reason":"ancestor restriction"}}'
    ;;
  *ask_ancestor*'"principal":"root:7"'*)
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"decision":"ask_human"}}'
    ;;
  *broken_child*'"principal":"child:7>8"'*|*deny_ancestor*'"principal":"child:7>8"'*)
    printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"decision":"allow"}}'
    ;;
  *broken_root*'"principal":"root:7"'*)
    printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"decision":"allow"}}'
    ;;
  *)
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"decision":"allow"}}'
    ;;
esac
"#,
        ).unwrap();
        let host_dir = tempfile::tempdir().unwrap();
        let trust_path = host_dir.path().join("trust.json");
        let trust = Arc::new(TrustStore::json_file(&trust_path).unwrap());
        let host = PluginHost::new(trust.clone(), SandboxPolicy::read_only());
        let preview = PluginPreview::read(workspace.path(), Path::new(".")).unwrap();
        trust
            .grant(workspace.path(), "example", &preview.content_hash)
            .unwrap();
        let registry = Registry::new(vec![guard(Origin::Core, "core", Ok(ToolDecision::Allow))]);
        registry
            .plugin_reload(&host, workspace.path(), Path::new("."))
            .await
            .unwrap();
        let snapshot =
            registry.pin_for_workspace(&addr("main"), workspace.path(), &BTreeSet::new());
        let principal = Principal::root(7);
        let decide = |args: Value| {
            snapshot.decide(&GuardInput {
                actuate_reason: None,
                principal: &principal,
                tool: "write",
                origin: Origin::Core,
                class: ExecClass::FsWrite,
                args: &args,
                preset: None,
                approval: None,
                workspace: Path::new("/"),
                sandbox_available: true,
            })
        };
        assert_eq!(decide(json!({})).decision, ToolDecision::Allow);
        let verdict = decide(json!({"text": "x".repeat(vf_harness_proto::limits::MAX_PLUGIN_RPC_FRAME_BYTES)}));
        assert_eq!(verdict.decision, ToolDecision::Deny);
        assert!(verdict.reason.contains("frame limit"), "{}", verdict.reason);
        assert_eq!(
            host.breaker_for(workspace.path())
                .unwrap()
                .health("example", &preview.content_hash),
            Health::Healthy {
                consecutive_failures: 0
            }
        );
        let child = principal.child(8);
        assert_eq!(child.label(), "child:7>8");
        assert_eq!(child.run(), 8);
        assert!(!child.is_root());
        let child_vote = |args: Value| {
            snapshot.decide(&GuardInput {
                actuate_reason: None,
                principal: &child,
                tool: "write",
                origin: Origin::Core,
                class: ExecClass::FsWrite,
                args: &args,
                preset: None,
                approval: None,
                workspace: Path::new("/"),
                sandbox_available: true,
            })
        };
        assert_eq!(
            child_vote(json!({"mode": "deny_ancestor"})),
            Verdict {
                decision: ToolDecision::Deny,
                reason: "ancestor restriction".into(),
            }
        );
        assert_eq!(
            child_vote(json!({"mode": "ask_ancestor"})).decision,
            ToolDecision::AskHuman
        );
        let breaker = host.breaker_for(workspace.path()).unwrap();
        for strikes in 1..=3 {
            assert_eq!(
                child_vote(json!({"mode": "broken_child"})).decision,
                ToolDecision::Deny
            );
            let expected = if strikes == 3 {
                Health::Quarantined
            } else {
                Health::Healthy {
                    consecutive_failures: strikes,
                }
            };
            assert_eq!(breaker.health("example", &preview.content_hash), expected);
        }
        breaker.reset("example", &preview.content_hash);
        for _ in 0..3 {
            assert_eq!(
                decide(json!({"mode": "broken_root"})).decision,
                ToolDecision::Deny
            );
        }
        assert_eq!(
            breaker.health("example", &preview.content_hash),
            Health::Quarantined
        );
        breaker.reset("example", &preview.content_hash);
        std::fs::write(&trust_path, "invalid trust JSON").unwrap();
        assert_eq!(decide(json!({})).decision, ToolDecision::Deny);
    }
}
