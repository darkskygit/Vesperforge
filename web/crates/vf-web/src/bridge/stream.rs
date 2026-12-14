use std::collections::{BTreeMap, BTreeSet};

use vf_harness_proto::events::RunPhase;
use vf_harness_proto::plan::{AskUserQuestion, PlanSnapshot};
use vf_harness_proto::tree::NodeKind;

use crate::pause_card::{AskCardData, AskRowData, PlanCardData};
use crate::plan_row::PlanRowData;
use crate::state::ClientState;
use crate::stream::{
    ChangedFile, StreamAttachment, StreamCard, StreamTurn, ToolStatus, ToolStep, TurnBlock,
};

use super::changes::edit_counts;
use super::{exec_changed_path, exec_command_str};

/// Projects `ClientState` active branch nodes into 2026 `StreamTurn`s. Each turn keeps its
/// reasoning, text and tool calls in path order, so a reply reads the way the run went.
pub fn build_stream_turns(state: &ClientState, now_ms: u64) -> Vec<StreamTurn> {
    let nodes = state.active_branch_path();
    let active_bid = state.active_branch_id().unwrap_or("main");
    let active_run = state.active_runs.get(active_bid);
    let is_running = active_run.is_some_and(|r| r.phase == RunPhase::Running);
    let plan_pending = state.plan_is_pending();
    let pending_plan_node = plan_pending
        .then(|| state.plan.as_ref().map(|p| p.updated_node_id))
        .flatten();
    // Map call_node_id -> ToolResult/SkippedToolResult node for settled `ask_user` calls.
    let mut results_by_call: BTreeMap<i64, &vf_harness_proto::tree::Node> = BTreeMap::new();
    for node in &nodes {
        if matches!(node.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult)
            && let Some(cid) = node.call_node_id
        {
            results_by_call.insert(cid, node);
        }
    }

    let mut turns: Vec<StreamTurn> = Vec::new();
    let mut current: Option<StreamTurn> = None;
    let mut timing = TurnTiming::default();
    let mut last_plan: Option<PlanSnapshot> = None;

    for node in &nodes {
        match node.kind {
            NodeKind::User => {
                if let Some(prev) = current.take() {
                    turns.push(prev);
                }
                let hide_prompt = node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("plan_action"))
                    .and_then(serde_json::Value::as_str)
                    == Some("implement");
                let (sib_idx, sibs) = state
                    .inline_fork_info(node.id)
                    .map_or((1, 1), |(pos, total, _)| (pos.max(1), total.max(1)));
                let attachments = node
                    .blobs
                    .iter()
                    .map(|b| StreamAttachment {
                        // The kernel names slots by position, which says nothing a person needs.
                        name: if b.slot.starts_with("attachment:") { String::new() } else { b.slot.clone() },
                        content_hash: b.content_hash.clone(),
                        mime: b.mime.clone(),
                        size: b.image_size,
                        byte_len: b.byte_len,
                    })
                    .collect();
                let mut blocks = Vec::new();
                if hide_prompt && let Some(plan) = &last_plan {
                    // The implement turn's proxy Plan row becomes the single record for this plan;
                    // drop the superseded row from the planning turn to avoid duplicate Plan rows.
                    let plan_nid = plan.updated_node_id;
                    for prev_turn in &mut turns {
                        prev_turn.blocks.retain(|b| {
                            !matches!(
                                b,
                                TurnBlock::Card(StreamCard::PlanRow(r)) if r.node_id == plan_nid
                            )
                        });
                    }
                    blocks.push(TurnBlock::Card(StreamCard::PlanRow(PlanRowData {
                        node_id: plan.updated_node_id,
                        title: plan.title.clone(),
                        summary: plan.summary.clone(),
                        items: plan.items.clone(),
                        dimmed: false,
                        is_live: false,
                        proxy_turn_node: Some(node.id),
                    })));
                }
                current = Some(StreamTurn {
                    node_id: node.id,
                    is_fork: sibs > 1,
                    is_live: false,
                    is_error: false,
                    is_approval: false,
                    hide_prompt,
                    recipient: None,
                    picked_up: false,
                    prompt: node.body.clone(),
                    attachments,
                    sibling_idx: sib_idx,
                    sibling_total: sibs,
                    blocks,
                    start_ms: node.created_ms,
                    ends_ms: Vec::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: None,
                });
            }
            NodeKind::Reasoning => {
                if let Some(turn) = current.as_mut() {
                    let duration = node
                        .meta
                        .as_ref()
                        .and_then(|m| m.get("duration_ms"))
                        .and_then(serde_json::Value::as_u64);
                    push_thought(&mut turn.blocks, node.id, duration, &node.body, false);
                    note_end(turn, node.created_ms);
                }
            }
            NodeKind::ToolCall => {
                if let Some(turn) = current.as_mut() {
                    let tool_name = node
                        .meta
                        .as_ref()
                        .and_then(|m| m.get("tool").or_else(|| m.get("tool_name")))
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    if tool_name == "update_plan" {
                        // Rendered from its committed ToolResult so repeated updates fold into one row.
                        note_end(turn, node.created_ms);
                    } else if tool_name == "ask_user" {
                        if let Some(req) = state.pending_questions.get(&node.id) {
                            turn.is_approval = true;
                            turn.blocks.push(TurnBlock::Card(StreamCard::AskCard(AskCardData {
                                call_node_id: req.call_node_id,
                                fingerprint: req.fingerprint.clone(),
                                question: req.question.question.clone(),
                                options: req.question.options.clone(),
                                multiple: req.question.multiple,
                                allow_custom: req.question.allow_custom,
                                armed: true,
                                focused: false,
                                cursor: 0,
                                selected: BTreeSet::new(),
                                has_draft: false,
                            })));
                        } else if let Some(row) = settled_ask_row(state, node, results_by_call.get(&node.id).copied()) {
                            turn.blocks.push(TurnBlock::Card(StreamCard::AskRow(row)));
                        }
                        note_end(turn, node.created_ms);
                    } else {
                        let block = tool_block(state, node);
                        if matches!(block, TurnBlock::Card(StreamCard::Approval { .. })) {
                            turn.is_approval = true;
                        }
                        turn.blocks.push(block);
                        note_end(turn, node.created_ms);
                    }
                }
            }
            NodeKind::ToolResult => {
                if let Some(turn) = current.as_mut() {
                    if let Some(meta) = node.meta.as_ref()
                        && meta.get("tool").and_then(serde_json::Value::as_str) == Some("update_plan")
                        && meta.get("is_error").and_then(serde_json::Value::as_bool) != Some(true)
                        && let Some(plan_val) = meta.get("plan")
                        && let Ok(plan) = serde_json::from_value::<PlanSnapshot>(plan_val.clone())
                        && (!plan.items.is_empty() || plan.title.is_some() || plan.summary.is_some())
                    {
                        last_plan = Some(plan.clone());
                        let is_pending = pending_plan_node == Some(node.id);
                        let new_block = if is_pending {
                            TurnBlock::Card(StreamCard::PlanCard(PlanCardData {
                                node_id: node.id,
                                title: plan.title,
                                summary: plan.summary,
                                items: plan.items,
                                armed: true,
                                focused: false,
                                implement_tooltip: None,
                                collapse_t: 1.0,
                            }))
                        } else {
                            let existing_proxy = turn.blocks.iter().find_map(|b| match b {
                                TurnBlock::Card(StreamCard::PlanRow(r)) => r.proxy_turn_node,
                                _ => None,
                            });
                            TurnBlock::Card(StreamCard::PlanRow(PlanRowData {
                                node_id: node.id,
                                title: plan.title,
                                summary: plan.summary,
                                items: plan.items,
                                dimmed: plan.ready_to_implement && existing_proxy.is_none(),
                                is_live: false,
                                proxy_turn_node: existing_proxy,
                            }))
                        };
                        if let Some(slot) = turn.blocks.iter_mut().find(|b| {
                            matches!(
                                b,
                                TurnBlock::Card(StreamCard::PlanRow(_) | StreamCard::PlanCard(_))
                            )
                        }) {
                            *slot = new_block;
                        } else {
                            turn.blocks.push(new_block);
                        }
                    }
                    note_end(turn, node.created_ms);
                }
            }
            NodeKind::Assistant => {
                if let Some(turn) = current.as_mut() {
                    timing.note(turn.node_id, node.meta.as_ref());
                    let before = turn.blocks.len();
                    push_prose(&mut turn.blocks, &node.body);
                    if turn.blocks.len() > before || !node.body.trim().is_empty() {
                        note_end(turn, node.created_ms);
                    }
                }
            }
            // Config / PluginStatePatch noise is suppressed from the main timeline per `r2-carbon.md` §3.4.
            _ => {}
        }
    }

    if let Some(mut last) = current.take() {
        if !is_running && let Some((_, message)) = state.run_failures.get(active_bid) {
            let (code, reason) = split_error_code(message);
            last.is_error = true;
            last.blocks.push(TurnBlock::Card(StreamCard::ErrorRecovery {
                reason,
                code,
                has_image: !last.attachments.is_empty(),
            }));
        }
        if is_running && let Some(run) = active_run {
            last.is_live = true;
            for block in &mut last.blocks {
                if let TurnBlock::Card(StreamCard::PlanRow(row)) = block {
                    row.is_live = true;
                }
            }
            if !run.streaming_reasoning.is_empty() && run.streaming_text.is_empty() {
                push_thought(&mut last.blocks, 0, None, &run.streaming_reasoning, true);
            }
            if !run.streaming_text.is_empty() {
                let cap = state
                    .streaming_reveal_bytes
                    .unwrap_or(run.streaming_text.len())
                    .min(run.streaming_text.len());
                let slice = run
                    .streaming_text
                    .get(..cap)
                    .unwrap_or(&run.streaming_text);
                push_prose(&mut last.blocks, slice);
                last.show_caret = true;
                last.caret_alpha = state.streaming_caret_alpha.unwrap_or(0.9);
            }
        }
        let _ = now_ms;
        note_end(&mut last, 0);
        turns.push(last);
    }

    // Cache reuse is known for the latest model call only, so only the last turn shows it.
    let kv = state.usage_detail.as_ref().and_then(|u| {
        let read = u.cache_read_tokens?;
        let prompt = crate::state::prompt_token_total(u.input_tokens, u.cache_read_tokens, u.cache_write_tokens);
        (prompt > 0).then(|| ((read as f64 / prompt as f64) * 100.0).round() as u8)
    });
    let last_id = turns.last().map(|t| t.node_id);
    for turn in &mut turns {
        let kv = if Some(turn.node_id) == last_id && !turn.is_live { kv } else { None };
        turn.receipt = timing.receipt(turn.node_id, kv);
    }
    turns
}

/// The first reply's time to first token and the last reply's output rate of each turn.
#[derive(Default)]
struct TurnTiming {
    turns: std::collections::BTreeMap<i64, (Option<u64>, Option<f64>)>,
}

impl TurnTiming {
    fn note(&mut self, turn: i64, meta: Option<&serde_json::Value>) {
        let Some(meta) = meta else { return };
        let entry = self.turns.entry(turn).or_default();
        if entry.0.is_none() {
            entry.0 = meta.get("ttft_ms").and_then(serde_json::Value::as_u64);
        }
        if let Some(rate) = meta.get("tok_s").and_then(serde_json::Value::as_f64) {
            entry.1 = Some(rate);
        }
    }

    /// `TTFT 0.8 s · 41 tok/s · KV 94%`, leaving out what is unknown.
    fn receipt(&self, turn: i64, kv: Option<u8>) -> Option<String> {
        let (ttft, rate) = self.turns.get(&turn).copied().unwrap_or_default();
        let mut parts = Vec::new();
        if let Some(ms) = ttft {
            parts.push(format!("TTFT {:.1} s", ms as f64 / 1000.0));
        }
        if let Some(rate) = rate {
            parts.push(format!("{rate:.0} tok/s"));
        }
        if let Some(kv) = kv {
            parts.push(format!("KV {kv}%"));
        }
        (!parts.is_empty()).then(|| parts.join(" · "))
    }
}

/// Records when the newest block's last node was stored. A merged node extends its block.
fn note_end(turn: &mut StreamTurn, created_ms: i64) {
    while turn.ends_ms.len() + 1 < turn.blocks.len() {
        turn.ends_ms.push(0);
    }
    if turn.ends_ms.len() < turn.blocks.len() {
        turn.ends_ms.push(created_ms);
    } else if let Some(last) = turn.ends_ms.last_mut() {
        *last = (*last).max(created_ms);
    }
}

/// Adds reasoning to a reply. Reasoning right after reasoning joins it, so one pause of the
/// model is one row.
fn push_thought(
    blocks: &mut Vec<TurnBlock>,
    node_id: i64,
    duration_ms: Option<u64>,
    body: &str,
    live: bool,
) {
    if let Some(TurnBlock::Thought {
        duration_ms: total,
        detail,
        live: was_live,
        ..
    }) = blocks.last_mut()
        && !*was_live
    {
        *total = match (*total, duration_ms) {
            (Some(a), Some(b)) => Some(a + b),
            (a, b) => a.or(b),
        };
        if !body.trim().is_empty() {
            if !detail.is_empty() {
                detail.push_str("\n\n");
            }
            detail.push_str(body.trim());
        }
        *was_live = live;
        return;
    }
    blocks.push(TurnBlock::Thought {
        node_id,
        duration_ms,
        detail: body.trim().to_owned(),
        live,
    });
}

fn push_prose(blocks: &mut Vec<TurnBlock>, body: &str) {
    if body.trim().is_empty() {
        return;
    }
    if let Some(TurnBlock::Prose(text)) = blocks.last_mut() {
        text.push_str("\n\n");
        text.push_str(body);
        return;
    }
    blocks.push(TurnBlock::Prose(body.to_owned()));
}

fn tool_summary(details: &serde_json::Value, args: Option<&serde_json::Value>) -> String {
    let pick = |v: &serde_json::Value| -> Option<String> {
        for key in ["path", "title", "query", "command", "message", "name", "pattern", "url"] {
            if let Some(s) = v
                .get(key)
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty())
            {
                return Some(s.lines().next().unwrap_or(s).to_owned());
            }
        }
        None
    };
    pick(details)
        .or_else(|| args.and_then(pick))
        .or_else(|| {
            args.filter(|a| a.as_object().is_some_and(|o| !o.is_empty()))
                .map(|a| a.to_string())
        })
        .unwrap_or_default()
}

fn tool_block(state: &ClientState, node: &vf_harness_proto::tree::Node) -> TurnBlock {
    use vf_harness_proto::tree::ExecStatus;
    let meta_tool = node
        .meta
        .as_ref()
        .and_then(|m| m.get("tool").or_else(|| m.get("tool_name")))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("tool");
    let meta_args = node.meta.as_ref().and_then(|m| m.get("args"));
    let Some(exec) = state.execs.get(&node.id) else {
        return TurnBlock::Tool(ToolStep {
            node_id: node.id,
            tool: meta_tool.to_owned(),
            summary: tool_summary(&serde_json::Value::Null, meta_args),
            status: ToolStatus::Running,
            duration_ms: None,
            output: String::new(),
            changed: None,
            approved_by_rule: None,
            policy_blocked: false,
        });
    };
    if let Some(approval) = &exec.pending_approval {
        // A call of this branch is the agent's own. Only a call from another branch is a subtask's.
        let active = state.active_branch_id().unwrap_or("main");
        let who = exec
            .approval_source
            .as_ref()
            .filter(|s| s.addr.branch != active)
            .map_or_else(
                || exec.tool_name.clone(),
                |s| format!("subtask {}", s.addr.branch),
            );
        let cmd = exec_command_str(exec).unwrap_or_else(|| {
            exec.record
                .final_args
                .as_ref()
                .map_or_else(|| exec.tool_name.clone(), ToString::to_string)
        });
        return TurnBlock::Card(StreamCard::Approval {
            approval_id: format!("{}:{}", approval.call_node_id, approval.fingerprint),
            who,
            scope_tags: vec![exec.tool_name.clone()],
            command: cmd,
            armed: true,
            session_rule: exec.session_rule.clone(),
        });
    }
    let policy_blocked = exec.policy_blocked.as_deref() == Some("plan");
    let failed = !policy_blocked
        && (exec.is_error
            || exec.sandbox_failure.is_some()
            || exec.denial_reason.is_some()
            || matches!(exec.record.status, ExecStatus::Failed | ExecStatus::Denied));
    let done = policy_blocked
        || failed
        || matches!(exec.record.status, ExecStatus::Done | ExecStatus::Unknown);
    let edits_file = matches!(exec.tool_name.as_str(), "edit" | "write");
    let changed = (edits_file && !failed && !policy_blocked)
        .then(|| exec_changed_path(exec))
        .flatten()
        .map(|path| {
            let (added, removed) = edit_counts(exec);
            ChangedFile {
                path,
                added,
                removed,
            }
        });
    let output = exec
        .denial_reason
        .clone()
        .or_else(|| exec.sandbox_failure.clone())
        .unwrap_or_else(|| exec.raw_output.clone());
    let summary = if exec.tool_name == "bash" && let Some(cmd) = exec_command_str(exec) {
        cmd
    } else {
        tool_summary(&exec.ui_details, exec.record.final_args.as_ref().or(meta_args))
    };
    TurnBlock::Tool(ToolStep {
        node_id: node.id,
        tool: exec.tool_name.clone(),
        summary,
        status: if failed {
            ToolStatus::Failed
        } else if done {
            ToolStatus::Done
        } else {
            ToolStatus::Running
        },
        duration_ms: exec.duration_ms,
        output,
        changed,
        approved_by_rule: exec.approved_by_rule.clone(),
        policy_blocked,
    })
}

fn settled_ask_row(
    state: &ClientState,
    call_node: &vf_harness_proto::tree::Node,
    result_node: Option<&vf_harness_proto::tree::Node>,
) -> Option<AskRowData> {
    let args = state
        .execs
        .get(&call_node.id)
        .and_then(|e| e.record.final_args.as_ref())
        .or_else(|| call_node.meta.as_ref().and_then(|m| m.get("args")));
    let question = args
        .and_then(|v| serde_json::from_value::<AskUserQuestion>(v.clone()).ok())
        .or_else(|| serde_json::from_str::<AskUserQuestion>(&call_node.body).ok())?;
    let mut selected = Vec::new();
    let mut custom_text = None;
    let mut skipped = true;
    if let Some(res) = result_node {
        if res.kind == NodeKind::SkippedToolResult {
            skipped = true;
        } else if let Ok(v) = serde_json::from_str::<serde_json::Value>(&res.body) {
            skipped = v
                .get("skipped")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            if let Some(arr) = v.get("selected").and_then(serde_json::Value::as_array) {
                selected = arr
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect();
            }
            custom_text = v
                .get("custom_text")
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned);
        }
    }
    Some(AskRowData {
        call_node_id: call_node.id,
        question: question.question,
        options: question.options,
        selected,
        custom_text,
        skipped,
    })
}

/// Splits `model: HTTP 501: reason` into the status code shown at the card's right and the
/// reason shown in full.
fn split_error_code(message: &str) -> (String, String) {
    let rest = message.strip_prefix("model: ").unwrap_or(message);
    if let Some(after) = rest.strip_prefix("HTTP ")
        && let Some((status, reason)) = after.split_once(": ")
        && status.chars().all(|c| c.is_ascii_digit())
    {
        return (format!("HTTP {status}"), reason.to_owned());
    }
    (String::new(), rest.to_owned())
}
