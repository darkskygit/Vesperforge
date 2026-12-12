//! Dispatch only at commit boundaries. Providers never run under the database lock.

use std::sync::Arc;

use rusqlite::{Connection, Transaction};
use serde_json::{Value, json};
use vf_harness_proto::events::Envelope;
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

use super::driver::{RunStart, append_chain, owns_head};
use super::plugin_state::{self, AppendBoundary};
use super::{
    Ack, KernelError, SessionKernel, active_run, branch_moved, duplicate_ack, op_fingerprint, tree,
};
use crate::ext::hooks::{HookBinding, HookPoint, LifecycleHook};
use crate::ext::loop_driver::Directive;
use crate::ext::state::{StatePatch, StateSnapshot};
use crate::ext::{Origin, RegistrySnapshot};

const TEXT_LIMIT: usize = 32 * 1024;

struct Reply<'a> {
    binding: Option<HookBinding<'a>>,
    // Project grants are positive log sequences. Local providers use zero.
    grant: u64,
    plugin: String,
    state: Option<(StateSnapshot, StatePatch)>,
    fields: Value,
}

#[derive(Default)]
pub(super) struct Effects<'a>(Vec<Reply<'a>>);

/// The next driver decision can await another provider and refresh the step.
/// Keep the exact provider so a namesake cannot authorize an old flow.
pub(super) struct Flow {
    pub directive: Directive,
    origin: Origin,
    plugin: String,
    point: HookPoint,
    provider: Arc<dyn LifecycleHook>,
    grant: u64,
}

impl Flow {
    pub fn current(&self, kernel: &SessionKernel, addr: &SessionAddr) -> bool {
        kernel.pin_workspace(addr).is_ok_and(|snap| {
            snap.hooks(self.point).any(|binding| {
                binding.plugin_id() == self.plugin
                    && binding.origin() == self.origin
                    && binding.matches_provider(&self.provider)
                    && (self.origin != Origin::Project
                        || kernel.plugin_grant_revision(addr, &self.plugin).ok()
                            == Some(self.grant))
            })
        })
    }
}

#[derive(Default)]
pub(super) struct Accepted<'a> {
    text: Vec<(String, String)>,
    flow: Option<(Directive, HookBinding<'a>, u64)>,
    pub details: serde_json::Map<String, Value>,
}

impl Reply<'_> {
    fn current_in(&self, kernel: &SessionKernel, conn: &Connection, addr: &SessionAddr) -> bool {
        match &self.binding {
            Some(binding) => kernel.hook_grant_in(conn, addr, binding).ok() == Some(self.grant),
            None => {
                self.grant == 0
                    || kernel
                        .plugin_grant_revision_in(conn, addr, &self.plugin)
                        .ok()
                        == Some(self.grant)
            }
        }
    }

    fn commit_state(
        &self,
        tx: &Transaction<'_>,
        addr: &SessionAddr,
        start: &RunStart,
        envs: &mut Vec<Envelope>,
    ) -> Result<(), KernelError> {
        let Some((seen, writes)) = &self.state else {
            return Ok(());
        };
        let parent = tree::branch(tx, start.session_id, addr)?.head;
        let prepared =
            AppendBoundary::prepare(tx, start.session_id, parent, &self.plugin, seen, writes)?;
        let node = (
            NodeKind::PluginStatePatch,
            None,
            None,
            None,
            String::new(),
            Some(json!({"plugin_id":self.plugin})),
        );
        let (ids, fenced) = append_chain(tx, addr, start, vec![node], &[], envs)?;
        if fenced {
            return Err(KernelError::Stale("plugin state lost its branch".into()));
        }
        prepared.apply(ids[0])
    }
}

impl<'a> Effects<'a> {
    // Do not present a retired rewrite for approval. Admission checks again
    // under the write lock, even if there was no approval wait.
    pub fn current(&self, hooks: &Hooks<'_>) -> bool {
        self.0.is_empty()
            || hooks
                .kernel
                .with_db(|conn| {
                    Ok(self
                        .0
                        .iter()
                        .all(|reply| reply.current_in(hooks.kernel, conn, hooks.addr)))
                })
                .unwrap_or(false)
    }

    pub fn require_grant(&mut self, plugin: &str, grant: u64) {
        self.0.push(Reply {
            binding: None,
            grant,
            plugin: plugin.into(),
            state: None,
            fields: Value::Null,
        });
    }

    // A sandbox retry reuses the frozen arguments but must not replay state patches.
    pub fn grants_only(&self) -> Self {
        Self(
            self.0
                .iter()
                .map(|reply| Reply {
                    plugin: reply.plugin.clone(),
                    binding: reply.binding.clone(),
                    grant: reply.grant,
                    state: None,
                    fields: Value::Null,
                })
                .collect(),
        )
    }

    pub fn patch(&mut self, plugin: &str, grant: u64, seen: StateSnapshot, writes: StatePatch) {
        if !writes.is_empty() {
            self.0.push(Reply {
                binding: None,
                grant,
                plugin: plugin.into(),
                state: Some((seen, writes)),
                fields: Value::Null,
            });
        }
    }

    /// Accept each reply as a unit. Later rewrites depend on the previous output.
    /// A rejected argument chain must roll back the entire launch transaction.
    pub fn apply(
        self,
        kernel: &SessionKernel,
        tx: &Transaction<'_>,
        addr: &SessionAddr,
        start: &RunStart,
        point: HookPoint,
        envs: &mut Vec<Envelope>,
    ) -> Result<Accepted<'a>, KernelError> {
        let mut accepted = Accepted::default();
        for reply in self.0 {
            // BEGIN IMMEDIATE may have waited behind a revocation. Check on
            // this connection before accepting any part of the reply.
            if !reply.current_in(kernel, tx, addr) {
                if point == HookPoint::PrepareToolArgs {
                    return Err(KernelError::Rejected {
                        code: "plugin_grant_changed",
                        message: "plugin grant changed before tool execution",
                    });
                }
                if point == HookPoint::OnInput && reply.fields.get("text").is_some() {
                    break;
                }
                continue;
            }
            match reply.commit_state(tx, addr, start, envs) {
                Ok(()) => {}
                Err(err @ KernelError::Rejected { .. }) if point != HookPoint::PrepareToolArgs => {
                    envs.push(tree::log(
                        tx,
                        start.session_id,
                        None,
                        addr,
                        Some(start.run_id),
                        vf_harness_proto::events::ServerEvent::Error {
                            code: err.code().into(),
                            message: err.to_string(),
                            pointer: None,
                        },
                    )?);
                    if point == HookPoint::OnInput && reply.fields.get("text").is_some() {
                        break;
                    }
                    continue;
                }
                Err(err) => return Err(err),
            }
            let Reply {
                plugin,
                mut fields,
                grant,
                binding,
                ..
            } = reply;
            if let Some(text) = fields
                .get("text")
                .or_else(|| fields.get("inject"))
                .and_then(Value::as_str)
            {
                accepted.text.push((plugin.clone(), text.into()));
            }
            if let Some(details) = fields.get_mut("ui_details") {
                accepted.details.insert(plugin, details.take());
            }
            if accepted.flow.is_none() {
                let directive = match fields["flow"].as_str() {
                    Some("continue") => Some(Directive::CallModel {}),
                    Some("finish") => Some(Directive::Finish {}),
                    Some("park") if start.interactive => Some(Directive::Park {}),
                    _ => None,
                };
                accepted.flow = directive
                    .zip(binding)
                    .map(|(directive, binding)| (directive, binding, grant));
            }
        }
        Ok(accepted)
    }
}

fn parse(mut value: Value, point: HookPoint, schema: Option<&Value>) -> Result<Value, String> {
    let fields = value
        .as_object_mut()
        .ok_or("hook reply must be an object")?;
    for (key, val) in fields {
        let valid = match (point, key.as_str()) {
            (HookPoint::PrepareToolArgs, "args") => {
                schema.is_some_and(|s| val.is_object() && matches_schema(s, val))
            }
            (HookPoint::PostTool, "ui_details") => val.is_object(),
            (HookPoint::OnInput, "text")
            | (HookPoint::PreRequest | HookPoint::OnYield | HookPoint::AfterTools, "inject")
            | (HookPoint::Compact, "summary") => val
                .as_str()
                .is_some_and(|s| !s.trim().is_empty() && s.len() <= TEXT_LIMIT),
            (HookPoint::OnYield | HookPoint::AfterTools, "flow") => {
                matches!(val.as_str(), Some("continue" | "finish" | "park"))
            }
            _ => false,
        };
        if !valid {
            return Err("invalid hook reply field".into());
        }
    }
    Ok(value)
}

// A rewrite may use only schema constraints the kernel can enforce. In
// particular a reference or an unknown assertion never degrades to approval.
fn matches_schema(schema: &Value, value: &Value) -> bool {
    let Some(fields) = schema.as_object() else {
        return schema == true;
    };
    fields.iter().all(|(key, rule)| match key.as_str() {
        "title" | "description" | "default" | "examples" | "$schema" => true,
        "type" => match rule.as_str() {
            Some("object") => value.is_object(),
            Some("array") => value.is_array(),
            Some("string") => value.is_string(),
            Some("number") => value.is_number(),
            Some("integer") => value.is_i64() || value.is_u64(),
            Some("boolean") => value.is_boolean(),
            Some("null") => value.is_null(),
            _ => false,
        },
        "enum" => rule
            .as_array()
            .is_some_and(|choices| choices.contains(value)),
        "const" => value == rule,
        "required" => rule.as_array().is_some_and(|keys| {
            keys.iter()
                .all(|k| k.as_str().is_some_and(|key| value.get(key).is_some()))
        }),
        "properties" => rule.as_object().is_some_and(|props| {
            props
                .iter()
                .all(|(k, prop)| value.get(k).is_none_or(|v| matches_schema(prop, v)))
        }),
        "additionalProperties" => value.as_object().is_some_and(|map| {
            map.iter()
                .all(|(key, v)| schema["properties"].get(key).is_some() || matches_schema(rule, v))
        }),
        "items" => value
            .as_array()
            .is_some_and(|items| items.iter().all(|v| matches_schema(rule, v))),
        "minLength" | "maxLength" | "minItems" | "maxItems" => {
            let len = if key.ends_with("Length") {
                value.as_str().map(|s| s.chars().count())
            } else {
                value.as_array().map(Vec::len)
            };
            len.zip(rule.as_u64()).is_some_and(|(n, limit)| {
                if key.starts_with("min") {
                    n as u64 >= limit
                } else {
                    n as u64 <= limit
                }
            })
        }
        _ => false,
    })
}

pub(super) struct Hooks<'a> {
    pub kernel: &'a SessionKernel,
    pub addr: &'a SessionAddr,
    pub start: &'a RunStart,
    pub snap: &'a RegistrySnapshot,
}

impl<'a> Hooks<'a> {
    pub fn state(&self, plugin: &str) -> Result<StateSnapshot, KernelError> {
        self.kernel.with_db(|conn| {
            let tx = conn.transaction()?;
            let tail = tx.query_row(
                "SELECT tail_node_id FROM run WHERE id = ?1",
                [self.start.run_id],
                |r| r.get(0),
            )?;
            plugin_state::snapshot(&tx, self.start.session_id, tail, plugin)
        })
    }

    pub async fn invoke(
        &self,
        point: HookPoint,
        input: &mut Value,
        schema: Option<&Value>,
        effects: &mut Effects<'a>,
    ) -> Result<(), KernelError> {
        input["run_id"] = json!(self.start.run_id);
        let snap = self.snap;
        for binding in snap.hooks(point) {
            let id = binding.plugin_id();
            let reject = || KernelError::Invalid("tool argument rewrite failed".into());
            let Some(grant) = self.kernel.hook_grant(self.addr, &binding) else {
                if point == HookPoint::PrepareToolArgs {
                    return Err(reject());
                }
                continue;
            };
            let seen = binding
                .supports_state()
                .then(|| self.state(id))
                .transpose()?;
            let result = binding
                .invoke_with_state(input.clone(), seen.as_ref(), |v| parse(v, point, schema))
                .await;
            let Some((mut reply, patch)) = result
                .ok()
                .filter(|_| self.kernel.hook_grant(self.addr, &binding) == Some(grant))
            else {
                if point == HookPoint::PrepareToolArgs {
                    return Err(reject());
                }
                continue;
            };
            if let Some(text) = reply.get("text") {
                input["text"] = text.clone();
            }
            if let Some(args) = reply.get_mut("args") {
                input["args"] = args.take();
            }
            let state = seen.filter(|_| !patch.is_empty()).map(|seen| (seen, patch));
            if point == HookPoint::PrepareToolArgs
                || state.is_some()
                || reply.as_object().is_some_and(|m| !m.is_empty())
            {
                effects.0.push(Reply {
                    plugin: id.into(),
                    binding: Some(binding),
                    grant,
                    state,
                    fields: reply,
                });
            }
        }
        Ok(())
    }

    pub async fn boundary(
        &self,
        point: HookPoint,
        mut input: Value,
        target: Option<i64>,
    ) -> Result<Option<Flow>, KernelError> {
        let mut effects = Effects::default();
        self.invoke(point, &mut input, None, &mut effects).await?;
        if effects.0.is_empty() {
            return Ok(None);
        }
        let (flow, envs) = self.kernel.write(|tx| {
            if !owns_head(tx, self.kernel.owner(), self.addr, self.start)? {
                return Ok((None, Vec::new()));
            }
            let mut envs = Vec::new();
            let accepted =
                effects.apply(self.kernel, tx, self.addr, self.start, point, &mut envs)?;
            let nodes = accepted
                .text
                .into_iter()
                .map(|(plugin, body)| {
                    let mut meta = json!({"plugin_id":plugin});
                    let kind = if let Some(id) = target {
                        meta["target"] = json!(id);
                        NodeKind::Override
                    } else {
                        NodeKind::Inject
                    };
                    (kind, None, None, None, body, Some(meta))
                })
                .collect();
            append_chain(tx, self.addr, self.start, nodes, &[], &mut envs)?;
            Ok((accepted.flow, envs))
        })?;
        self.kernel.emit(envs);
        Ok(flow.map(|(directive, binding, grant)| Flow {
            directive,
            origin: binding.origin(),
            plugin: binding.plugin_id().to_owned(),
            point,
            provider: binding.provider(),
            grant,
        }))
    }
}

impl SessionKernel {
    // Pin with the caller's connection so a queued writer sees changes made
    // while it waited. Checking identity must not invoke the provider.
    fn hook_grant_in(
        &self,
        conn: &Connection,
        addr: &SessionAddr,
        binding: &HookBinding<'_>,
    ) -> Result<u64, KernelError> {
        let live = self.pin_workspace_in(conn, addr)?;
        if !live.contains_hook(binding) {
            return Err(KernelError::Stale("hook provider changed".into()));
        }
        if binding.origin() == Origin::Project {
            self.plugin_grant_revision_in(conn, addr, binding.plugin_id())
        } else {
            Ok(0)
        }
    }

    fn hook_grant(&self, addr: &SessionAddr, binding: &HookBinding<'_>) -> Option<u64> {
        self.with_db(|conn| self.hook_grant_in(conn, addr, binding))
            .ok()
    }

    pub(super) async fn compact(&self, addr: &SessionAddr, op: &OpId) -> Result<Ack, KernelError> {
        let fingerprint = op_fingerprint("compact", json!(addr));
        let (session, branch, duplicate, mut messages) = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let session = tree::session(&tx, &addr.session)?.id;
            let branch = tree::branch(&tx, session, addr)?;
            if let Some(env) = tree::find_op(&tx, session, &op.0, &fingerprint)? {
                return Ok((session, branch, Some(duplicate_ack(&env)), Vec::new()));
            }
            if active_run(&tx, session, &addr.branch)?.is_some() {
                return Err(KernelError::Busy("cannot compact an active branch".into()));
            }
            let path = tree::model_path(&tx, addr, branch.head)?;
            if !tree::dangling_calls(&tx, &path)?.is_empty() {
                return Err(KernelError::Conflict(
                    "settle pending calls before compaction".into(),
                ));
            }
            let mut budget = TEXT_LIMIT;
            let mut messages = Vec::new();
            for node in path.iter().rev().filter(|node| {
                matches!(
                    node.kind,
                    NodeKind::User
                        | NodeKind::Assistant
                        | NodeKind::Inject
                        | NodeKind::Compaction
                        | NodeKind::Summary
                )
            }) {
                let from = node
                    .body
                    .ceil_char_boundary(node.body.len().saturating_sub(budget));
                let text = &node.body[from..];
                if !text.is_empty() {
                    messages.push(json!({"kind":node.kind.as_str(), "text":text}));
                    budget -= text.len();
                }
                if budget == 0 || messages.len() >= 256 {
                    break;
                }
            }
            Ok((session, branch, None, messages))
        })?;
        if let Some(ack) = duplicate {
            return Ok(ack);
        }
        messages.reverse();
        self.refresh_workspace_plugins(addr).await?;
        let snap = self.pin_workspace(addr)?;
        let input = json!({"messages":messages});
        let mut providers: Vec<_> = snap.hooks(HookPoint::Compact).collect();
        providers.sort_by_key(|binding| binding.origin() == Origin::Core);
        let mut selected = None;
        for binding in providers {
            let Some(grant) = self.hook_grant(addr, &binding) else {
                continue;
            };
            if let Ok(value) = binding
                .invoke(input.clone(), |v| parse(v, HookPoint::Compact, None))
                .await
                && let Some(summary) = value["summary"].as_str()
                && self.hook_grant(addr, &binding) == Some(grant)
            {
                selected = Some((binding, grant, summary.to_owned()));
                break;
            }
        }
        let (provider, grant, body) = selected
            .ok_or_else(|| KernelError::Unsupported("no compactor returned a summary".into()))?;
        let (ack, envs) = self.write(|tx| {
            if let Some(env) = tree::claim_op(tx, session, &op.0, &fingerprint)? {
                return Ok((duplicate_ack(&env), Vec::new()));
            }
            if self.hook_grant_in(tx, addr, &provider).ok() != Some(grant) {
                return Err(KernelError::Stale(
                    "compaction provider grant changed".into(),
                ));
            }
            if branch.head.is_none()
                || tree::branch(tx, session, addr)?.rev != branch.rev
                || active_run(tx, session, &addr.branch)?.is_some()
            {
                return Err(KernelError::Stale(
                    "compaction needs an unchanged idle branch".into(),
                ));
            }
            let id = tree::insert_node(
                tx,
                session,
                tree::NewNode {
                    parent: branch.head,
                    gen_id: None,
                    kind: NodeKind::Compaction,
                    call_node_id: None,
                    call_id: None,
                    body: &body,
                    meta: Some(
                        json!({"plugin_id":provider.plugin_id(), "covered_through":branch.head}),
                    ),
                },
            )?;
            if !tree::cas_head(tx, session, &addr.branch, branch.head, id)? {
                return Err(KernelError::Stale("branch moved during compaction".into()));
            }
            let event = tree::log(
                tx,
                session,
                Some(&op.0),
                addr,
                None,
                tree::node_event(addr, tree::node(tx, &addr.session, id)?),
            )?;
            let moved = tree::log(
                tx,
                session,
                None,
                addr,
                None,
                branch_moved(addr, Some(id), branch.rev + 1),
            )?;
            Ok((
                Ack {
                    seq: event.seq,
                    node: Some(id),
                    branch: Some(addr.branch.clone()),
                    ..Ack::default()
                },
                vec![event, moved],
            ))
        })?;
        self.emit(envs);
        Ok(ack)
    }
}
