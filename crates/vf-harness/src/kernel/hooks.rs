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
pub(super) struct HandoffBase {
    pub(super) session: i64,
    pub(super) head: Option<i64>,
    pub(super) rev: u64,
    /// The newest conversation text, as a project compactor receives it.
    pub(super) messages: Vec<Value>,
    pub(super) selection: Option<super::model::ModelSelection>,
    /// The latest user instruction the note replaces.
    pub(super) last_user: Option<i64>,
    /// The input of the last reported model call, before the history gets shorter.
    pub(super) before: Option<u64>,
    /// The wait a member recorded, which the history after the checkpoint no longer shows.
    pub(super) wait_for: Option<Value>,
    /// The team id if this session is a team member (lead or worker).
    pub(super) team_id: Option<i64>,
    /// True when this session is a subordinate team member (not the lead).
    pub(super) is_team_member: bool,
}

/// A note and who wrote it: a project compactor with its grant, the current model, or a
/// deterministic fallback.
pub(super) struct HandoffNote<'a> {
    pub(super) author: Value,
    pub(super) body: String,
    pub(super) provider: Option<(HookBinding<'a>, u64)>,
    /// The generation that records the model's request.
    pub(super) gen_id: Option<i64>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FallbackPolicy {
    Never,
    OverflowOnly,
    OverflowOrFormat,
}

pub(super) fn has_pending_team_mail(conn: &Connection, session: i64) -> Result<bool, KernelError> {
    Ok(conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM delivery WHERE recipient = ?1 AND status = 'delivered')",
        [session],
        |row| row.get(0),
    )?)
}

/// Returns message ids directed to `session` that still expect a reply. Any reply from `session`
/// with `reply_to = m.id` (including a system stop notice) closes `m.id` because the waiter's
/// `wait_for` has already been released and the member should answer the lead's next message.
fn pending_member_messages(conn: &Connection, session: i64) -> Result<Vec<i64>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT m.id FROM message m
         JOIN delivery d ON d.message_id = m.id
         WHERE d.recipient = ?1
           AND d.status <> 'refused'
           AND (m.needs_reply = 1 OR m.sender_scope = 'brief')
           AND NOT EXISTS (
               SELECT 1 FROM message r
               JOIN node rn ON rn.id = r.source_node
               WHERE r.reply_to = m.id AND rn.session_id = ?1
           )
         ORDER BY m.id",
    )?;
    let rows = stmt
        .query_map([session], |row| row.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

fn format_wait_for(raw: Option<&str>) -> Option<String> {
    let parsed: Value = serde_json::from_str(raw?).ok()?;
    let id = parsed.get("request_id").and_then(Value::as_i64)?;
    Some(format!("#{id}"))
}

impl SessionKernel {
    /// Collects workspace copy modified file counts for active workers of `team_id` outside a lock.
    pub(super) async fn lead_copy_counts(&self, base: &HandoffBase) -> std::collections::HashMap<String, usize> {
        if base.is_team_member { return std::collections::HashMap::new(); }
        let Some(tid) = base.team_id else { return std::collections::HashMap::new(); };
        let k = self.clone();
        tokio::task::spawn_blocking(move || {
            let mut counts = std::collections::HashMap::new();
            let uids: Vec<String> = k.with_db(|conn| {
                let mut stmt = conn.prepare_cached(
                    "SELECT s.uid FROM member m JOIN session s ON s.id = m.session_id
                     WHERE m.team_id = ?1 AND m.started_by IS NOT NULL AND m.status = 'active'",
                )?;
                Ok(stmt.query_map([tid], |r| r.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?)
            }).unwrap_or_default();
            for uid in uids {
                if let Ok(Some(diff)) = k.member_copy_diff(&uid) { counts.insert(uid, diff.files.len()); }
            }
            counts
        }).await.unwrap_or_default()
    }

    /// Builds a read-only `Team state` fact block for a team checkpoint.
    pub(super) fn team_state_section(
        conn: &Connection,
        team_id: i64,
        session_id: i64,
        copy_counts: &std::collections::HashMap<String, usize>,
    ) -> Result<String, KernelError> {
        let info: Option<(bool, String, Option<String>, Option<String>)> = conn.query_row(
            "SELECT m.started_by IS NULL, s.title, p.role, m.wait_for
             FROM member m JOIN session s ON s.id = m.session_id
             LEFT JOIN team_member_profile p ON p.session_id = m.session_id
             WHERE m.session_id = ?1",
            [session_id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        ).optional()?;
        let Some((is_lead, name, role, wait_raw)) = info else { return Ok(String::new()); };
        let mut lines = Vec::new();
        if !is_lead {
            lines.push(format!("Member: {name} (role: {})", role.as_deref().unwrap_or("worker")));
            let open = pending_member_messages(conn, session_id)?;
            if !open.is_empty() {
                let list = open.iter().map(|id| format!("#{id}")).collect::<Vec<_>>().join(", ");
                lines.push(format!("Messages that still need your reply: {list}. Set reply_to when you answer."));
            }
            if let Some(wait) = format_wait_for(wait_raw.as_deref()) {
                lines.push(format!("Waiting for reply to: {wait}"));
            }
            return Ok(lines.join("\n"));
        }
        lines.push("Role: lead".to_owned());
        let lead_wait = wait_raw.as_deref().and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            .and_then(|v| v.get("request_id").and_then(Value::as_i64));
        if let Some(req_id) = lead_wait { lines.push(format!("Waiting for reply to: #{req_id}")); }
        let mut stmt = conn.prepare_cached(
            "SELECT m.session_id, s.uid, s.title, m.status, r.status, r.reason
             FROM member m JOIN session s ON s.id = m.session_id
             LEFT JOIN run r ON r.id = (SELECT x.id FROM run x WHERE x.session_id = m.session_id ORDER BY x.id DESC LIMIT 1)
             WHERE m.team_id = ?1 AND m.started_by IS NOT NULL ORDER BY m.session_id",
        )?;
        let rows: Vec<(i64, String, String, String, Option<String>, Option<String>)> = stmt
            .query_map([team_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let (active, retired): (Vec<_>, Vec<_>) = rows.into_iter().partition(|r| r.3 == "active");
        if active.is_empty() {
            lines.push("Active members: none".to_owned());
        } else {
            lines.push("Active members:".to_owned());
            for (mid, muid, mname, _, rstatus, rreason) in active {
                let run_desc = match rstatus.as_deref() {
                    Some(st) => super::run_status_label(st, rreason.as_deref()),
                    None => "idle",
                };
                let open = pending_member_messages(conn, mid)?;
                let open_desc = if open.is_empty() { String::new() } else {
                    let refs = open.iter().map(|id| {
                        if lead_wait == Some(*id) { format!("#{id}, you are waiting on it") } else { format!("#{id}") }
                    }).collect::<Vec<_>>().join(", ");
                    format!(", open messages: {refs}")
                };
                let files = copy_counts.get(&muid).copied().map(|n| n as u64)
                    .unwrap_or_else(|| super::team::feed::recorded_stats(conn, mid).map(|s| s.files).unwrap_or(0));
                let ws_desc = if files > 0 {
                    let noun = if files == 1 { "file" } else { "files" };
                    format!(", unapplied workspace edits: {files} {noun}")
                } else { String::new() };
                lines.push(format!("- {mname} ({muid}): last_run={run_desc}{open_desc}{ws_desc}"));
            }
        }
        if !retired.is_empty() {
            let names = retired.into_iter().map(|r| r.2).collect::<Vec<_>>().join(", ");
            lines.push(format!("Retired members: {names}"));
        }
        Ok(lines.join("\n"))
    }

    pub(super) fn build_handoff_base_in(
        &self,
        conn: &Connection,
        addr: &SessionAddr,
        session: i64,
        before_override: Option<u64>,
        selection_override: Option<Option<super::model::ModelSelection>>,
    ) -> Result<HandoffBase, KernelError> {
        let branch = tree::branch(conn, session, addr)?;
        let path = tree::model_path(conn, addr, branch.head)?;
        let full = tree::path(conn, &addr.session, branch.head)?;
        let member_row: Option<(i64, bool, Option<String>)> = conn.query_row(
            "SELECT team_id, started_by IS NOT NULL, wait_for FROM member WHERE session_id = ?1",
            [session], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        ).optional()?;
        let (team_id, is_team_member, wait_for) = match member_row {
            Some((tid, is_sub, wait)) => (Some(tid), is_sub, wait.and_then(|raw| serde_json::from_str(&raw).ok())),
            None => (None, false, None),
        };
        let selection = match selection_override { Some(sel) => sel, None => self.model_selection(&full)? };
        let before = match before_override {
            Some(used) => Some(used),
            None => tree::latest_usage(conn, session, &addr.branch)?.map(|u| u.used)
                .or(super::path_input(conn, addr, branch.head)?.0),
        };
        Ok(HandoffBase {
            session, head: branch.head, rev: branch.rev, messages: compactor_input(&path), selection,
            last_user: full.iter().rev().find(|n| n.kind == NodeKind::User).map(|n| n.id),
            before, wait_for, team_id, is_team_member,
        })
    }

    fn collect_fallback_input(
        &self,
        addr: &SessionAddr,
        base: &HandoffBase,
        lead_note: Option<&str>,
        next_prompt: Option<&str>,
        fallback_reason: String,
    ) -> super::handoff::FallbackCheckpointInput {
        let mut modified_files: Vec<String> = self.member_copy_diff(&addr.session).ok().flatten()
            .map(|d| d.files.into_iter().map(|f| format!("{} (+{} -{})", f.path, f.added, f.removed)).collect())
            .unwrap_or_default();
        let (goal, role, last_error, open_messages, recent_actions, db_files) = self.with_db(|conn| {
            let goal: Option<String> = conn.query_row(
                "SELECT m.body FROM message m JOIN delivery d ON d.message_id = m.id
                 WHERE d.recipient = ?1 AND m.sender_scope = 'brief' ORDER BY m.id ASC LIMIT 1",
                [base.session], |r| r.get(0),
            ).optional()?;
            let role: Option<String> = conn.query_row(
                "SELECT role FROM team_member_profile WHERE session_id = ?1", [base.session], |r| r.get(0),
            ).optional()?.flatten();
            let last_error: Option<String> = conn.query_row(
                "SELECT NULLIF(error_text, '') FROM run WHERE session_id = ?1 AND error_text <> '' ORDER BY id DESC LIMIT 1",
                [base.session], |r| r.get::<_, Option<String>>(0),
            ).optional()?.flatten().and_then(|raw| super::sanitize_run_error(&raw));
            let open_messages = if base.team_id.is_some() { pending_member_messages(conn, base.session)? } else { Vec::new() };
            let path = tree::model_path(conn, addr, base.head)?;
            let goal = goal.or_else(|| path.iter().find(|n| matches!(n.kind, NodeKind::User | NodeKind::Inject)).map(|n| n.body.clone()));
            let mut recent_actions = Vec::new();
            for node in path.iter().rev() {
                if node.kind == NodeKind::ToolCall && let Some(meta) = &node.meta
                    && let Some(tool) = meta.get("tool").and_then(Value::as_str)
                {
                    let detail = meta.get("args").and_then(|a| {
                        a.get("path").or_else(|| a.get("file_path")).or_else(|| a.get("command")).and_then(Value::as_str)
                    }).unwrap_or("");
                    recent_actions.push(if detail.is_empty() { tool.to_owned() } else { format!("{tool}: {detail}") });
                    if recent_actions.len() >= 8 { break; }
                }
            }
            recent_actions.reverse();
            let mut db_files = Vec::new();
            if modified_files.is_empty() {
                let mut stmt = conn.prepare_cached(
                    "SELECT DISTINCT f.file_path FROM fs_write_file f
                     JOIN exec e ON e.call_node_id = f.call_node_id AND e.state = 'done'
                     JOIN node n ON n.id = f.call_node_id WHERE n.session_id = ?1 ORDER BY f.file_path LIMIT 64",
                )?;
                db_files = stmt.query_map([base.session], |r| r.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?;
            }
            Ok((goal, role, last_error, open_messages, recent_actions, db_files))
        }).unwrap_or_default();
        if modified_files.is_empty() { modified_files = db_files; }
        super::handoff::FallbackCheckpointInput {
            goal, role, model: base.selection.as_ref().map(|s| s.model.clone()),
            lead_note: lead_note.map(str::to_owned), next_prompt: next_prompt.map(str::to_owned),
            modified_files, recent_actions, last_error, open_messages, fallback_reason,
        }
    }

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

    /// Writes a handoff checkpoint on an idle branch. Pending dangling tool calls from an earlier
    /// failed or cancelled run are settled as skipped before generating the note. Pending team
    /// mail remains queued and is adopted after the checkpoint.
    pub(super) async fn compact(&self, addr: &SessionAddr, op: &OpId) -> Result<Ack, KernelError> {
        let fingerprint = op_fingerprint("compact", json!(addr));
        let needs_settle = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let session = tree::session(&tx, &addr.session)?.id;
            super::team::admit_member_context_write(&tx, session, &addr.branch)?;
            let branch = tree::branch(&tx, session, addr)?;
            if let Some(env) = tree::find_op(&tx, session, &op.0, &fingerprint)? { return Ok(Err(duplicate_ack(&env))); }
            if active_run(&tx, session, &addr.branch)?.is_some() { return Err(KernelError::Busy("cannot compact an active branch".into())); }
            let path = tree::model_path(&tx, addr, branch.head)?;
            Ok(Ok((session, !tree::dangling_calls(&tx, &path)?.is_empty())))
        })?;
        let (session, settle) = match needs_settle { Ok(pair) => pair, Err(ack) => return Ok(ack) };
        if settle {
            let envs = self.write(|tx| {
                super::team::admit_member_context_write(tx, session, &addr.branch)?;
                if active_run(tx, session, &addr.branch)?.is_some() { return Err(KernelError::Busy("cannot compact an active branch".into())); }
                let mut envs = Vec::new();
                super::settle_dangling_calls_and_cas(tx, session, addr, &mut envs)?;
                Ok(envs)
            })?;
            self.emit(envs);
        }
        let prepared = self.with_db(|conn| {
            let tx = conn.transaction()?;
            if let Some(env) = tree::find_op(&tx, session, &op.0, &fingerprint)? { return Ok(Err(duplicate_ack(&env))); }
            if active_run(&tx, session, &addr.branch)?.is_some() { return Err(KernelError::Busy("cannot compact an active branch".into())); }
            Ok(Ok(self.build_handoff_base_in(&tx, addr, session, None, None)?))
        })?;
        let base = match prepared { Ok(base) => base, Err(ack) => return Ok(ack) };
        self.refresh_workspace_plugins(addr).await?;
        let snap = self.pin_workspace(addr)?;
        let policy = if base.team_id.is_some() { FallbackPolicy::OverflowOnly } else { FallbackPolicy::Never };
        let mut note = self.generate_handoff_with_options(
            addr, &snap, &[], &base, None, None, policy, false, None, None,
        ).await?;
        let copy_counts = self.lead_copy_counts(&base).await;
        let (ack, wake, envs) = self.write(|tx| {
            if let Some(env) = tree::claim_op(tx, base.session, &op.0, &fingerprint)? { return Ok((duplicate_ack(&env), false, Vec::new())); }
            let commit_team = super::team::admit_member_context_write(tx, base.session, &addr.branch)?;
            if let Some((provider, grant)) = &note.provider && self.hook_grant_in(tx, addr, provider).ok() != Some(*grant) {
                return Err(KernelError::Stale("compaction provider grant changed".into()));
            }
            if base.head.is_none() || tree::branch(tx, base.session, addr)?.rev != base.rev
                || active_run(tx, base.session, &addr.branch)?.is_some()
            {
                return Err(KernelError::Stale("compaction needs an unchanged idle branch".into()));
            }
            if let Some(team_id) = commit_team {
                let team_state = Self::team_state_section(tx, team_id, base.session, &copy_counts)?;
                note.body = super::handoff::append_team_state(&note.body, &team_state);
            }
            let (ack, mut envs) = Self::commit_handoff(tx, addr, Some(op), &base, &note)?;
            let wake = if let Some(team_id) = commit_team {
                envs.push(super::team::mail::member_event(tx, team_id, base.session, addr, "team_handoff", json!({ "node": ack.node }), None)?);
                has_pending_team_mail(tx, base.session)?
            } else { false };
            Ok((ack, wake, envs))
        })?;
        self.emit(envs);
        if wake { self.wake_team(base.session); }
        Ok(ack)
    }

    /// Writes a handoff checkpoint in the run `start` at a safe step: its calls have settled and
    /// it has not adopted new input yet. `used` is the input estimate that called for it.
    pub(super) async fn hand_off_in_run(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        snap: &RegistrySnapshot,
        used: u64,
        held: Option<&super::team::budget::StreamPermit>,
    ) -> Result<(), KernelError> {
        self.hand_off_in_run_with_options(addr, start, snap, used, held, false, false).await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn hand_off_in_run_with_options(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        snap: &RegistrySnapshot,
        used: u64,
        held: Option<&super::team::budget::StreamPermit>,
        force_bound_results: bool,
        force_fallback: bool,
    ) -> Result<(), KernelError> {
        let base = self.with_db(|conn| {
            let tx = conn.transaction()?;
            if !owns_head(&tx, self.owner(), addr, start)? { return Err(KernelError::Stale("the run lost its branch".into())); }
            let branch = tree::branch(&tx, start.session_id, addr)?;
            let path = tree::model_path(&tx, addr, branch.head)?;
            if !tree::dangling_calls(&tx, &path)?.is_empty() { return Err(KernelError::Conflict("a handoff waits for pending calls".into())); }
            self.build_handoff_base_in(&tx, addr, start.session_id, Some(used), Some(start.selection.clone()))
        })?;
        let policy = if force_fallback { FallbackPolicy::OverflowOnly } else { FallbackPolicy::Never };
        let mut note = self.generate_handoff_with_options(
            addr, snap, &start.inherited_guards, &base, held, Some((start.run_id, start.epoch)),
            policy, force_bound_results, None, None,
        ).await?;
        let copy_counts = self.lead_copy_counts(&base).await;
        let envs = self.write(|tx| {
            if let Some((provider, grant)) = &note.provider && self.hook_grant_in(tx, addr, provider).ok() != Some(*grant) {
                return Err(KernelError::Stale("compaction provider grant changed".into()));
            }
            if !owns_head(tx, self.owner(), addr, start)? || tree::branch(tx, base.session, addr)?.rev != base.rev {
                return Err(KernelError::Stale("the branch changed during the handoff".into()));
            }
            let team_id = super::team::member_for(tx, base.session)?;
            if let Some(tid) = team_id {
                let team_state = Self::team_state_section(tx, tid, base.session, &copy_counts)?;
                note.body = super::handoff::append_team_state(&note.body, &team_state);
            }
            let mut envs = Vec::new();
            let checkpoint = (NodeKind::Compaction, note.gen_id, None, None, note.body.clone(), Some(checkpoint_meta(&base, &note)));
            let (ids, fenced) = append_chain(tx, addr, start, vec![checkpoint], &[], &mut envs)?;
            if fenced || ids.is_empty() { return Err(KernelError::Stale("the run lost its branch during the handoff".into())); }
            if let Some(team_id) = team_id {
                envs.push(super::team::mail::member_event(tx, team_id, base.session, addr, "team_handoff", json!({ "node": ids[0] }), None)?);
            }
            Ok(envs)
        })?;
        self.emit(envs);
        Ok(())
    }

    /// Asks a trusted compactor, then the current model, for the note of `base`. When
    /// `allow_fallback` is true, a backend outage, overflow, or invalid format falls back to a
    /// deterministic seven-section checkpoint built from local session and workspace facts.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn generate_handoff_with_options<'a>(
        &self,
        addr: &SessionAddr,
        hook_snap: &'a RegistrySnapshot,
        guards: &[crate::ext::Contribution],
        base: &HandoffBase,
        held: Option<&super::team::budget::StreamPermit>,
        progress_run: Option<(i64, i64)>,
        fallback_policy: FallbackPolicy,
        force_bound_results: bool,
        lead_note: Option<&str>,
        next_prompt: Option<&str>,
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
            let bound = force_bound_results
                || self.handoff_bounds_results(conn, addr, base.head, selection.as_ref())?;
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
        let request = super::handoff::build_handoff_with_options(
            request,
            bound,
            base.is_team_member,
            lead_note,
        );
        let side_sink = progress_run.map(|(r, e)| self.side_progress_sink(addr, r, e));
        let noop = |_: super::model::Delta| {};
        let sink: &(dyn Fn(super::model::Delta) + Send + Sync) =
            side_sink.as_ref().map_or(&noop, |s| s);
        let side_result = self
            .side_request(
                base.session,
                prompt.rev,
                base.before.unwrap_or_default(),
                held,
                self.inner.model.complete(request, sink),
            )
            .await;
        let err = match side_result {
            Ok((turn, gen_id)) => match super::handoff::normalize_note(&turn.text) {
                Ok(body) => return Ok(HandoffNote {
                    author: json!({
                        "model": selection.as_ref().map(|s| &s.model),
                        "effort": selection.as_ref().map(|s| s.effort),
                    }),
                    body, provider: None, gen_id: Some(gen_id),
                }),
                Err(reason) => KernelError::Model { kind: "handoff".to_owned(), message: reason },
            },
            Err(err) => err,
        };
        let should_fallback = match (fallback_policy, &err) {
            (FallbackPolicy::Never, _) => false,
            (FallbackPolicy::OverflowOnly, KernelError::Model { kind, message }) => {
                super::handoff::is_context_overflow_parts(kind, message)
            }
            (FallbackPolicy::OverflowOrFormat, KernelError::Model { kind, message }) => {
                kind == "handoff" || super::handoff::is_context_overflow_parts(kind, message)
            }
            _ => false,
        };
        if !should_fallback { return Err(err); }
        let fallback_kind = match &err { KernelError::Model { kind, .. } => kind.clone(), other => other.code().to_owned() };
        let fallback_input = self.collect_fallback_input(addr, base, lead_note, next_prompt, format!("{fallback_kind}: {err}"));
        let body = super::handoff::build_fallback_note(&fallback_input)
            .map_err(|reason| KernelError::Model { kind: "handoff".to_owned(), message: reason })?;
        Ok(HandoffNote { author: json!({ "fallback": fallback_kind }), body, provider: None, gen_id: None })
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
    pub(super) fn commit_handoff(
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
