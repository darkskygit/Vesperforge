//! Dispatch only at commit boundaries. Providers never run under the database lock.

use std::sync::Arc;

use rusqlite::{Connection, OptionalExtension, Transaction};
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

struct Reply {
    binding: Option<HookBinding<'static>>,
    // Project grants are positive log sequences. Local providers use zero.
    grant: u64,
    plugin: String,
    state: Option<(StateSnapshot, StatePatch)>,
    fields: Value,
}

#[derive(Default)]
pub(super) struct Effects(Vec<Reply>);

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
pub(super) struct Accepted {
    text: Vec<(String, String)>,
    flow: Option<(Directive, HookBinding<'static>, u64)>,
    pub details: serde_json::Map<String, Value>,
}

impl Reply {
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

impl Effects {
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
    ) -> Result<Accepted, KernelError> {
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
                    Some("park") if start.capabilities.interactive_questions => Some(Directive::Park {}),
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
        effects: &mut Effects,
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
                    binding: Some(binding.into_owned()),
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

/// What a handoff starts from, read in one transaction: an idle branch, or a run at a safe step.
struct HandoffBase {
    session: i64,
    head: Option<i64>,
    rev: u64,
    /// The newest conversation text, as a project compactor receives it.
    messages: Vec<Value>,
    selection: Option<super::model::ModelSelection>,
    /// The latest user instruction the note replaces.
    last_user: Option<i64>,
    /// The input of the last reported model call, before the history gets shorter.
    before: Option<u64>,
    /// The wait a member recorded, which the history after the checkpoint no longer shows.
    wait_for: Option<Value>,
}

/// A note and who wrote it: a project compactor with its grant, or the current model.
struct HandoffNote<'a> {
    author: Value,
    body: String,
    provider: Option<(HookBinding<'a>, u64)>,
    /// The generation that records the model's request.
    gen_id: Option<i64>,
}

/// The newest user, assistant and checkpoint text of `path` within the compactor budget.
fn compactor_input(path: &[vf_harness_proto::tree::Node]) -> Vec<Value> {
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
    messages.reverse();
    messages
}

/// The meta of a checkpoint: its author, the last node it covers, the input before and after it
/// and the records the history after it no longer shows. The checkpoint opens the model path
/// after it, so the input after it is the estimate of its own text.
fn checkpoint_meta(base: &HandoffBase, note: &HandoffNote<'_>) -> Value {
    let mut meta = note.author.clone();
    meta["covered_through"] = json!(base.head);
    meta["before"] = json!(base.before);
    meta["after"] = json!(super::context::measure(&[(note.body.len() as u64, None)], true).0);
    meta["refs"] = json!({ "last_user": base.last_user });
    if let Some(wait) = &base.wait_for {
        meta["refs"]["wait_for"] = wait.clone();
    }
    meta
}

fn has_pending_team_mail(conn: &Connection, session: i64) -> Result<bool, KernelError> {
    Ok(conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM delivery WHERE recipient = ?1 AND status = 'delivered')",
        [session],
        |row| row.get(0),
    )?)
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

    /// Writes a handoff checkpoint on an idle branch whose calls have settled. A trusted
    /// compactor writes it when one answers. Otherwise the current model writes a note in
    /// its own context with the same tools, tool calls disabled, and ephemeral storage. A note
    /// that fails its check, or a branch that changed meanwhile, leaves the branch as it was.
    pub(super) async fn compact(&self, addr: &SessionAddr, op: &OpId) -> Result<Ack, KernelError> {
        let fingerprint = op_fingerprint("compact", json!(addr));
        let prepared = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let session = tree::session(&tx, &addr.session)?.id;
            let team_id = super::team::admit_member_context_write(&tx, session, &addr.branch)?;
            let branch = tree::branch(&tx, session, addr)?;
            if let Some(env) = tree::find_op(&tx, session, &op.0, &fingerprint)? {
                return Ok(Err(duplicate_ack(&env)));
            }
            if active_run(&tx, session, &addr.branch)?.is_some() {
                return Err(KernelError::Busy("cannot compact an active branch".into()));
            }
            if team_id.is_some() && has_pending_team_mail(&tx, session)? {
                return Err(KernelError::Busy(
                    "cannot compact while team mail is waiting".into(),
                ));
            }
            let path = tree::model_path(&tx, addr, branch.head)?;
            if !tree::dangling_calls(&tx, &path)?.is_empty() {
                return Err(KernelError::Conflict(
                    "settle pending calls before compaction".into(),
                ));
            }
            let full = tree::path(&tx, &addr.session, branch.head)?;
            let wait_for: Option<Option<String>> = tx
                .query_row(
                    "SELECT wait_for FROM member WHERE session_id = ?1",
                    [session],
                    |row| row.get(0),
                )
                .optional()?;
            Ok(Ok(HandoffBase {
                session,
                head: branch.head,
                rev: branch.rev,
                messages: compactor_input(&path),
                selection: self.model_selection(&full)?,
                last_user: full
                    .iter()
                    .rev()
                    .find(|node| node.kind == NodeKind::User)
                    .map(|node| node.id),
                before: tree::latest_usage(&tx, session, &addr.branch)?
                    .map(|usage| usage.used)
                    .or(super::path_input(&tx, addr, branch.head)?.0),
                wait_for: wait_for
                    .flatten()
                    .and_then(|raw| serde_json::from_str(&raw).ok()),
            }))
        })?;
        let base = match prepared {
            Ok(base) => base,
            Err(ack) => return Ok(ack),
        };
        self.refresh_workspace_plugins(addr).await?;
        let snap = self.pin_workspace(addr)?;
        let note = self
            .generate_handoff(addr, &snap, &[], &base, None, None)
            .await?;
        let (ack, envs) = self.write(|tx| {
            if let Some(env) = tree::claim_op(tx, base.session, &op.0, &fingerprint)? {
                return Ok((duplicate_ack(&env), Vec::new()));
            }
            let commit_team =
                super::team::admit_member_context_write(tx, base.session, &addr.branch)?;
            if let Some((provider, grant)) = &note.provider
                && self.hook_grant_in(tx, addr, provider).ok() != Some(*grant)
            {
                return Err(KernelError::Stale(
                    "compaction provider grant changed".into(),
                ));
            }
            if base.head.is_none()
                || tree::branch(tx, base.session, addr)?.rev != base.rev
                || active_run(tx, base.session, &addr.branch)?.is_some()
            {
                return Err(KernelError::Stale(
                    "compaction needs an unchanged idle branch".into(),
                ));
            }
            if commit_team.is_some() && has_pending_team_mail(tx, base.session)? {
                return Err(KernelError::Busy(
                    "cannot compact while team mail is waiting".into(),
                ));
            }
            let (ack, mut envs) = Self::commit_handoff(tx, addr, Some(op), &base, &note)?;
            if let Some(team_id) = commit_team {
                envs.push(super::team::mail::member_event(
                    tx,
                    team_id,
                    base.session,
                    addr,
                    "team_handoff",
                    json!({ "node": ack.node }),
                    None,
                )?);
            }
            Ok((ack, envs))
        })?;
        self.emit(envs);
        Ok(ack)
    }

    /// Writes a handoff checkpoint in the run `start` at a safe step: its calls have settled and
    /// it has not adopted new input yet. `used` is the input estimate that called for it. The note
    /// comes as in `compact`, under the run's own registry, and in a team it uses the stream
    /// `held` the run took for its next step. The checkpoint moves the run tail with the head, and
    /// only when the run still owns an unchanged branch. A member hands off this way only.
    pub(super) async fn hand_off_in_run(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        snap: &RegistrySnapshot,
        used: u64,
        held: Option<&super::team::budget::StreamPermit>,
    ) -> Result<(), KernelError> {
        let base = self.with_db(|conn| {
            let tx = conn.transaction()?;
            if !owns_head(&tx, self.owner(), addr, start)? {
                return Err(KernelError::Stale("the run lost its branch".into()));
            }
            let branch = tree::branch(&tx, start.session_id, addr)?;
            let path = tree::model_path(&tx, addr, branch.head)?;
            if !tree::dangling_calls(&tx, &path)?.is_empty() {
                return Err(KernelError::Conflict(
                    "a handoff waits for pending calls".into(),
                ));
            }
            let full = tree::path(&tx, &addr.session, branch.head)?;
            let wait_for: Option<Option<String>> = tx
                .query_row(
                    "SELECT wait_for FROM member WHERE session_id = ?1",
                    [start.session_id],
                    |row| row.get(0),
                )
                .optional()?;
            Ok(HandoffBase {
                session: start.session_id,
                head: branch.head,
                rev: branch.rev,
                messages: compactor_input(&path),
                selection: start.selection.clone(),
                last_user: full
                    .iter()
                    .rev()
                    .find(|node| node.kind == NodeKind::User)
                    .map(|node| node.id),
                before: Some(used),
                wait_for: wait_for
                    .flatten()
                    .and_then(|raw| serde_json::from_str(&raw).ok()),
            })
        })?;
        let note = self
            .generate_handoff(addr, snap, &start.inherited_guards, &base, held, Some((start.run_id, start.epoch)))
            .await?;
        let envs = self.write(|tx| {
            if let Some((provider, grant)) = &note.provider
                && self.hook_grant_in(tx, addr, provider).ok() != Some(*grant)
            {
                return Err(KernelError::Stale(
                    "compaction provider grant changed".into(),
                ));
            }
            if !owns_head(tx, self.owner(), addr, start)?
                || tree::branch(tx, base.session, addr)?.rev != base.rev
            {
                return Err(KernelError::Stale(
                    "the branch changed during the handoff".into(),
                ));
            }
            let mut envs = Vec::new();
            let checkpoint = (
                NodeKind::Compaction,
                note.gen_id,
                None,
                None,
                note.body.clone(),
                Some(checkpoint_meta(&base, &note)),
            );
            let (ids, fenced) = append_chain(tx, addr, start, vec![checkpoint], &[], &mut envs)?;
            if fenced || ids.is_empty() {
                return Err(KernelError::Stale(
                    "the run lost its branch during the handoff".into(),
                ));
            }
            if let Some(team_id) = super::team::member_for(tx, base.session)? {
                envs.push(super::team::mail::member_event(
                    tx,
                    team_id,
                    base.session,
                    addr,
                    "team_handoff",
                    json!({ "node": ids[0] }),
                    None,
                )?);
            }
            Ok(envs)
        })?;
        self.emit(envs);
        Ok(())
    }

    /// Asks a trusted compactor, then the current model, for the note of `base`. A failed note
    /// fails the handoff, nothing stands in for it. A team request uses the stream `held` when
    /// the caller holds one.
    async fn generate_handoff<'a>(
        &self,
        addr: &SessionAddr,
        hook_snap: &'a RegistrySnapshot,
        guards: &[crate::ext::Contribution],
        base: &HandoffBase,
        held: Option<&super::team::budget::StreamPermit>,
        progress_run: Option<(i64, i64)>,
    ) -> Result<HandoffNote<'a>, KernelError> {
        let input = json!({ "messages": base.messages });
        for binding in hook_snap.hooks(HookPoint::Compact) {
            let Some(grant) = self.hook_grant(addr, &binding) else {
                continue;
            };
            if let Ok(value) = binding
                .invoke(input.clone(), |v| parse(v, HookPoint::Compact, None))
                .await
                && let Some(summary) = value["summary"].as_str()
                && self.hook_grant(addr, &binding) == Some(grant)
            {
                return Ok(HandoffNote {
                    author: json!({ "plugin_id": binding.plugin_id() }),
                    body: summary.to_owned(),
                    provider: Some((binding, grant)),
                    gen_id: None,
                });
            }
        }
        let selection = base.selection.clone();
        let family = self.inner.model.family().to_owned();
        let identity = self.inner.model.identity(selection.as_ref());
        let memory_enabled = self.inner.registry.has_core_tool(super::memory::MEMORY_READ);
        let (messages, prompt, bound) = self.with_db(|conn| {
            let prompt = self.prompt_snapshot_in(conn, addr, base.session, guards)?;
            let messages = self.project_path(
                conn,
                addr,
                base.session,
                base.head,
                (&family, identity),
                &prompt.sections,
                memory_enabled,
            )?;
            let bound = self.handoff_bounds_results(conn, addr, base.head, selection.as_ref())?;
            Ok((messages, prompt, bound))
        })?;
        let request = super::model::ModelRequest {
            selection: selection.clone(),
            messages,
            tools: prompt.tools,
            cache_key: Some(addr.session.clone()),
            disable_tool_calls: false,
            max_tokens: None,
            disable_reasoning: false,
            ephemeral_store: false,
        };
        let request = super::handoff::build_handoff(request, bound);
        let side_sink = progress_run.map(|(r, e)| self.side_progress_sink(addr, r, e));
        let noop = |_: super::model::Delta| {};
        let sink: &(dyn Fn(super::model::Delta) + Send + Sync) =
            side_sink.as_ref().map_or(&noop, |s| s);
        let (turn, gen_id) = self
            .side_request(
                base.session,
                prompt.rev,
                base.before.unwrap_or_default(),
                held,
                self.inner.model.complete(request, sink),
            )
            .await?;
        // A model that cannot write a usable note fails the handoff instead of an excerpt.
        let body = super::handoff::normalize_note(&turn.text).map_err(|reason| KernelError::Model {
            kind: "handoff".to_owned(),
            message: reason,
        })?;
        Ok(HandoffNote {
            author: json!({
                "model": selection.as_ref().map(|selection| &selection.model),
                "effort": selection.as_ref().map(|selection| selection.effort),
            }),
            body,
            provider: None,
            gen_id: Some(gen_id),
        })
    }

    /// Runs `call`, a model request outside a run's model step such as a handoff or a title, and
    /// records it as a generation of `session`. `registry_rev` is the registry revision the
    /// request saw, or 0 when it used none. The generation counts toward usage and toward the
    /// tokens of a team. No usage update goes out, since that reports the context of the run's
    /// own steps. In a team the request holds its tokens first and fails when the team spent
    /// them. It waits for a stream when the host bounds them, unless the caller passes the one it
    /// holds. It never takes a run lane.
    pub(super) async fn side_request(
        &self,
        session: i64,
        registry_rev: u64,
        estimate: u64,
        held: Option<&super::team::budget::StreamPermit>,
        call: crate::ext::BoxFuture<'_, Result<super::model::ModelTurn, super::model::ModelError>>,
    ) -> Result<(super::model::ModelTurn, i64), KernelError> {
        let budget = self.team_budget(session)?;
        let hold = budget
            .as_ref()
            .map(|budget| self.hold_tokens(budget, estimate))
            .transpose()?;
        let _stream = match &budget {
            Some(budget) if held.is_none() => self.teams().stream_turn(budget.team).await,
            _ => None,
        };
        let started = std::time::Instant::now();
        let turn = call.await.map_err(|err| KernelError::Model {
            kind: err.kind,
            message: err.message,
        })?;
        let duration_ms = u64::try_from(started.elapsed().as_millis()).ok();
        let usage = &turn.usage;
        let gen_id = self.write(|tx| {
            tx.execute(
                "INSERT INTO generation (session_id, registry_rev, provider, protocol, model,
                     response_id, tokens_in, tokens_out, cache_read, cache_write,
                     prefill_tokens, prefill_ms, decode_ms, duration_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                rusqlite::params![
                    session,
                    i64::try_from(registry_rev).unwrap_or(i64::MAX),
                    turn.provider,
                    turn.protocol,
                    turn.model,
                    turn.response_id,
                    usage.input.and_then(|v| i64::try_from(v).ok()),
                    usage.output.and_then(|v| i64::try_from(v).ok()),
                    usage.cache_read.and_then(|v| i64::try_from(v).ok()),
                    usage.cache_write.and_then(|v| i64::try_from(v).ok()),
                    usage.prefill_tokens.and_then(|v| i64::try_from(v).ok()),
                    usage.prefill_ms.and_then(|v| i64::try_from(v).ok()),
                    usage.decode_ms.and_then(|v| i64::try_from(v).ok()),
                    duration_ms.and_then(|v| i64::try_from(v).ok()),
                ],
            )?;
            Ok(tx.last_insert_rowid())
        })?;
        if let Some(hold) = hold {
            hold.settle(super::team::budget::spent_tokens(usage));
        }
        Ok((turn, gen_id))
    }

    /// Appends the checkpoint of `note` after the head `base` read and moves the head to it. The
    /// caller has checked that the branch did not change.
    fn commit_handoff(
        tx: &Transaction<'_>,
        addr: &SessionAddr,
        op: Option<&OpId>,
        base: &HandoffBase,
        note: &HandoffNote<'_>,
    ) -> Result<(Ack, Vec<Envelope>), KernelError> {
        let meta = checkpoint_meta(base, note);
        let id = tree::insert_node(
            tx,
            base.session,
            tree::NewNode {
                parent: base.head,
                gen_id: note.gen_id,
                kind: NodeKind::Compaction,
                call_node_id: None,
                call_id: None,
                body: &note.body,
                meta: Some(meta),
            },
        )?;
        if !tree::cas_head(tx, base.session, &addr.branch, base.head, id)? {
            return Err(KernelError::Stale("branch moved during compaction".into()));
        }
        let event = tree::log(
            tx,
            base.session,
            op.map(|op| op.0.as_str()),
            addr,
            None,
            tree::node_event(addr, tree::node(tx, &addr.session, id)?),
        )?;
        let moved = tree::log(
            tx,
            base.session,
            None,
            addr,
            None,
            branch_moved(addr, Some(id), base.rev + 1),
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
    }
}
