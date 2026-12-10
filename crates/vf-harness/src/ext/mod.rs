//! Extension kernel: registry snapshots, the session overlay, tools and the tool guard.
//!
//! Built-in providers register here as `Origin::Core` through the same contribution table that
//! every other origin uses. This module knows nothing about any transport.

use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use serde_json::Value;
use vf_harness_proto::tree::{ExecClass, SessionAddr};

pub use vf_harness_proto::ext::{Origin, ToolDecision};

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
}

impl ToolOutput {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            file_path: None,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            file_path: None,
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
}

impl RegistrySnapshot {
    /// The tool registered under `name` by the highest origin.
    pub fn tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.items.iter().rev().find_map(|c| match &c.item {
            Item::Tool(tool) if tool.spec().name == name => Some(tool.clone()),
            _ => None,
        })
    }

    /// The visible tool set, one entry per name, in registration order.
    pub fn tools(&self) -> Vec<ToolSpec> {
        let mut out: Vec<ToolSpec> = Vec::new();
        for c in &self.items {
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
        for c in &self.items {
            if let Item::Section { key, text } = &c.item {
                match out.iter_mut().find(|(k, _)| k == key) {
                    Some(slot) => slot.1 = text.clone(),
                    None => out.push((key.clone(), text.clone())),
                }
            }
        }
        out
    }

    /// Asks every guard about the frozen call. No guard at all asks the human.
    pub fn decide(&self, input: &GuardInput<'_>) -> Verdict {
        let mut verdict = Verdict {
            decision: ToolDecision::Allow,
            reason: String::new(),
        };
        let mut voted = false;
        for c in &self.items {
            let Item::Guard(guard) = &c.item else {
                continue;
            };
            voted = true;
            let (decision, reason) = match guard.decide(input) {
                Ok(decision) => (decision, c.plugin_id.clone()),
                Err(err) => (ToolDecision::Deny, format!("{}: {err}", c.plugin_id)),
            };
            if decision > verdict.decision {
                verdict = Verdict { decision, reason };
            }
        }
        if !voted {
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

struct Layer {
    rev: u64,
    items: Vec<Contribution>,
}

/// Global contributions plus one in-memory `Origin::Session` overlay per session branch.
pub struct Registry {
    counter: AtomicU64,
    global: RwLock<Arc<Layer>>,
    overlays: RwLock<HashMap<SessionAddr, Arc<Layer>>>,
}

impl Registry {
    pub fn new(global: Vec<Contribution>) -> Self {
        Self {
            counter: AtomicU64::new(1),
            global: RwLock::new(Arc::new(Layer {
                rev: 1,
                items: sorted(global),
            })),
            overlays: RwLock::new(HashMap::new()),
        }
    }

    /// Replaces the global contributions and returns the new revision.
    pub fn publish_global(&self, contribs: Vec<Contribution>) -> u64 {
        let rev = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        *self.global.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(Layer {
            rev,
            items: sorted(contribs),
        });
        rev
    }

    /// Replaces the session overlay of `addr`. Every item becomes `Origin::Session`. A session
    /// tool may not shadow a tool of a lower origin.
    pub fn publish_overlay(
        &self,
        addr: &SessionAddr,
        contribs: Vec<Contribution>,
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
                Arc::new(Layer {
                    rev,
                    items: sorted(items),
                }),
            );
        Ok(rev)
    }

    /// The global snapshot merged with the overlay of `addr`.
    pub fn pin(&self, addr: &SessionAddr) -> RegistrySnapshot {
        let global = self
            .global
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let overlay = self
            .overlays
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(addr)
            .cloned();
        let mut items = global.items.clone();
        let mut rev = global.rev;
        if let Some(layer) = overlay {
            items.extend(layer.items.iter().cloned());
            rev = rev.max(layer.rev);
        }
        RegistrySnapshot {
            rev,
            items: sorted(items),
        }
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
}
