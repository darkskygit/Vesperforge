//! Extension kernel: registry snapshots, the session overlay, tools and the tool guard.
//!
//! Built-in providers register here as `Origin::Core` through the same contribution table that
//! every other origin uses. This module knows nothing about any transport.

pub mod breaker;
pub mod decl;
pub mod manifest;
pub mod reload;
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

pub use vf_harness_proto::ext::{Origin, ToolDecision};

use manifest::{CommandSpec, Diagnostic};
use reload::PublishedPlugin;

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

/// What a tool may see of its call site.
#[derive(Clone, Debug)]
pub struct ToolCtx {
    pub workspace: PathBuf,
}

/// A tool provider. Execution happens after the kernel froze the arguments and wrote `intent`.
pub trait Tool: Send + Sync {
    fn spec(&self) -> &ToolSpec;

    /// The resolved local file this call is allowed to modify, if it is a host file tool.
    fn file_write_target(&self, _args: &Value, _ctx: &ToolCtx) -> Option<PathBuf> {
        None
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput>;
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
    pub class: ExecClass,
    pub args: &'a Value,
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
}

/// One registered extension item.
#[derive(Clone)]
pub enum Item {
    Tool(Arc<dyn Tool>),
    Guard(Arc<dyn ToolGuard>),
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
    items: Vec<Contribution>,
    plugins: Vec<Arc<PublishedPlugin>>,
}

impl RegistrySnapshot {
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
                (&entry.manifest.id, &entry.gate.hash, state)
            })
            .collect();
        let payload = serde_json::json!([self.rev, plugins]);
        format!("{:x}", Sha256::digest(payload.to_string().as_bytes()))
    }

    /// The tool registered under `name` by the highest origin.
    pub fn tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.visible_items().rev().find_map(|c| match &c.item {
            Item::Tool(tool) if tool.spec().name == name => Some(tool.clone()),
            _ => None,
        })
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
        if self.plugins.is_empty() {
            return self.items.iter().chain(Vec::new());
        }
        let mut items: Vec<_> = self
            .items
            .iter()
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
            items.extend(plugin.items.iter().filter(|candidate| {
                let visible = match &enabled {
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
        items.sort_by(|a, b| {
            (a.origin, a.order, &a.plugin_id).cmp(&(b.origin, b.order, &b.plugin_id))
        });
        self.items[..0].iter().chain(items)
    }

    /// Asks every guard about the frozen call. No guard at all asks the human.
    pub fn decide(&self, input: &GuardInput<'_>) -> Verdict {
        let mut verdict = Verdict {
            decision: ToolDecision::Allow,
            reason: String::new(),
        };
        let mut policy_voted = false;
        for c in self.visible_items() {
            let Item::Guard(guard) = &c.item else {
                continue;
            };
            let mut vote = match guard.verdict(input) {
                Ok(Some(vote)) => vote,
                Ok(None) => continue,
                Err(err) => Verdict {
                    decision: ToolDecision::Deny,
                    reason: format!("{}: {err}", c.plugin_id),
                },
            };
            policy_voted |= c.origin != Origin::Project;
            if vote.reason.is_empty() {
                vote.reason = c.plugin_id.clone();
            }
            if vote.decision > verdict.decision {
                verdict = vote;
            }
        }
        if !policy_voted && verdict.decision == ToolDecision::Allow {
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

struct Layer {
    rev: u64,
    items: Vec<Contribution>,
    plugins: BTreeMap<PathBuf, WorkspacePlugins>,
}

struct Overlay {
    layer: Arc<Layer>,
    owner: Option<watch::Sender<()>>,
}

/// Global contributions plus one in-memory `Origin::Session` overlay per session branch.
pub struct Registry {
    counter: AtomicU64,
    global: RwLock<Arc<Layer>>,
    overlays: RwLock<HashMap<SessionAddr, Overlay>>,
}

impl Registry {
    pub fn new(global: Vec<Contribution>) -> Self {
        Self {
            counter: AtomicU64::new(1),
            global: RwLock::new(Arc::new(Layer {
                rev: 1,
                items: sorted(global),
                plugins: BTreeMap::new(),
            })),
            overlays: RwLock::new(HashMap::new()),
        }
    }

    /// Replaces the global contributions and returns the new revision.
    pub fn publish_global(&self, contribs: Vec<Contribution>) -> u64 {
        let mut global = self.global.write().unwrap_or_else(PoisonError::into_inner);
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        *global = Arc::new(Layer {
            rev,
            items: sorted(contribs),
            plugins: global.plugins.clone(),
        });
        rev
    }

    fn global_layer(&self) -> Arc<Layer> {
        self.global
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn remove_workspace_plugin(&self, workspace: &Path, plugin_id: &str) {
        let mut global = self.global.write().unwrap_or_else(PoisonError::into_inner);
        if global
            .plugins
            .get(workspace)
            .is_none_or(|plugins| !plugins.contains_key(plugin_id))
        {
            return;
        }
        let mut plugins = global.plugins.clone();
        if let Some(layers) = plugins.get_mut(workspace) {
            layers.remove(plugin_id);
        }
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        *global = Arc::new(Layer {
            rev,
            items: global.items.clone(),
            plugins,
        });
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
        let workspace = &plugin.gate.workspace;
        let plugin_id = &plugin.gate.plugin_id;
        let peers = global
            .plugins
            .get(workspace)
            .into_iter()
            .flat_map(|peers| peers.iter())
            .filter(|(id, _)| *id != plugin_id)
            .flat_map(|(_, plugin)| &plugin.items);
        for existing in global
            .items
            .iter()
            .filter(|item| matches!(item.origin, Origin::Core | Origin::Project))
            .chain(peers)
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
            .entry(workspace.clone())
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
    /// tool may not shadow a tool of a lower origin.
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
        let global = self
            .global
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        for c in &contribs {
            if let Item::Tool(tool) = &c.item {
                let name = &tool.spec().name;
                let shadowed = global
                    .items
                    .iter()
                    .any(|g| matches!(&g.item, Item::Tool(t) if &t.spec().name == name));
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
                        items: sorted(items),
                        plugins: BTreeMap::new(),
                    }),
                    owner,
                },
            );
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
        let matches_key = |item: &Contribution| {
            matches!(&item.item, Item::Section { key, .. } if key == section_key)
        };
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
            .flat_map(|layer| &layer.items)
            .filter(|item| !matches_key(item))
            .cloned()
            .collect();
        items.extend(section);
        let plugins = old.map_or_else(BTreeMap::new, |layer| layer.plugins.clone());
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        let layer = Arc::new(Layer {
            rev,
            items: sorted(items),
            plugins,
        });
        match overlays.get_mut(addr) {
            Some(overlay) => overlay.layer = layer,
            None => {
                overlays.insert(addr.clone(), Overlay { layer, owner: None });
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
        let global = self.global_layer();
        let overlay = self
            .overlays
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(addr)
            .map(|overlay| overlay.layer.clone());
        let mut items = global.items.clone();
        let mut rev = global.rev;
        if let Some(layer) = overlay {
            items.extend(layer.items.iter().cloned());
            rev = rev.max(layer.rev);
        }
        items.retain(|candidate| {
            candidate.origin == Origin::Core
                || !global
                    .items
                    .iter()
                    .any(|item| item.origin == Origin::Core && items_conflict(candidate, item))
        });
        RegistrySnapshot {
            rev,
            items: sorted(items),
            plugins: workspace
                .and_then(|path| global.plugins.get(path))
                .map(|plugins| {
                    plugins
                        .values()
                        .filter(|plugin| {
                            !disabled.contains(&plugin.manifest.id) && plugin.source_is_current()
                        })
                        .cloned()
                        .collect()
                })
                .unwrap_or_default(),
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

fn sorted(mut items: Vec<Contribution>) -> Vec<Contribution> {
    items.sort_by(|a, b| (a.origin, a.order, &a.plugin_id).cmp(&(b.origin, b.order, &b.plugin_id)));
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
            principal: &principal,
            tool: "bash",
            class: ExecClass::Shell,
            args: &args,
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
                principal: &principal,
                tool: "write",
                class: ExecClass::FsWrite,
                args: &args,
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
    #[cfg(any(
        target_os = "macos",
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    ))]
    #[tokio::test]
    async fn process_guard_denies_oversized_requests_without_counting_a_strike() {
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
levels = ["L1"]
points = ["tool_guard"]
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
                principal: &principal,
                tool: "write",
                class: ExecClass::FsWrite,
                args: &args,
            })
        };
        assert_eq!(decide(json!({})).decision, ToolDecision::Allow);
        let verdict = decide(json!({"text": "x".repeat(256 * 1024)}));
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
        std::fs::write(&trust_path, "invalid trust JSON").unwrap();
        assert_eq!(decide(json!({})).decision, ToolDecision::Deny);
    }
}
