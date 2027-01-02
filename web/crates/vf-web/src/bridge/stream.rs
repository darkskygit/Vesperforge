use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use vf_harness_proto::events::RunPhase;
use vf_harness_proto::plan::{AskUserQuestion, PlanSnapshot};
use vf_harness_proto::tree::{AttachmentAudience, BlobRef, NodeKind};

use crate::pause_card::{AskCardData, AskRowData, PlanCardData};
use crate::plan_row::PlanRowData;
use crate::state::{
    ClientState, SandboxDecisionState, SandboxFailureKind, SandboxUiDetails, abbreviate_home,
    grant_allows_elevation, is_unknown_skip,
};
use crate::stream::{
    ChangedFile, CommandJob, SandboxRow, SessionMessageMeta, StreamAttachment, StreamCard, StreamTurn,
    TeamMessageMeta, ThoughtText, ToolImageBlock, ToolStatus, ToolStep, TurnBlock,
    session_message_one_line,
};

use super::changes::edit_counts;
use super::{build_approval_preview, exec_changed_path, exec_command_str, show_step_request_preview};

/// The `Implement` turn's prompt node, which the stream draws as the plan row instead.
fn plan_implement(node: &vf_harness_proto::tree::Node) -> bool {
    node.meta.as_ref().and_then(|m| m.get("plan_action")).and_then(serde_json::Value::as_str) == Some("implement")
}

/// Extracts plain text for a solo cross-session `NodeKind::Inject`, stripping any XML envelope.
/// Resolves display metadata for a solo `session_send` `NodeKind::Inject` node.
pub(crate) fn session_message_meta(
    node: &vf_harness_proto::tree::Node,
) -> Option<SessionMessageMeta> {
    if node.kind != NodeKind::Inject {
        return None;
    }
    let meta = node.meta.as_ref()?;
    let from_session = meta.get("from_session")?.as_str()?;
    // Team mail Inject nodes carry an integer message id in `meta.message`.
    if meta.get("message").is_some_and(|v| !v.is_string()) {
        return None;
    }
    let from_title = meta
        .get("from_title")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .unwrap_or("")
        .to_owned();
    let message = meta
        .get("message")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_owned();
    Some(SessionMessageMeta {
        from_session: from_session.to_owned(),
        from_title,
        message,
        team: None,
    })
}

/// Strips a `Message #N from Name (uid)...:\n` envelope header if present.
/// Returns `(optional_header_name, clean_body)`.
fn strip_team_mail_envelope(raw: &str) -> (Option<String>, &str) {
    let trimmed = raw.trim_start();
    if let Some(after_prefix) = trimmed.strip_prefix("Message #")
        && let Some(space_idx) = after_prefix.find(" from ")
        && !after_prefix[..space_idx].is_empty()
        && after_prefix[..space_idx].bytes().all(|b| b.is_ascii_digit())
    {
        let after_from = &after_prefix[space_idx + " from ".len()..];
        if let Some(sep_idx) = after_from.find(":\n") {
            let header = after_from[..sep_idx].trim();
            let body = after_from[sep_idx + 2..].trim();
            let name = header
                .split_once(" (")
                .map_or(header, |(n, _)| n)
                .trim();
            let parsed_name = (!name.is_empty()).then(|| name.to_owned());
            return (parsed_name, body);
        }
    }
    (None, raw.trim())
}

/// Resolves a team member display label and optional `team:peek` session uid.
fn resolve_team_target(
    raw: &str,
    header_name: Option<&str>,
    member_labels: Option<&BTreeMap<String, String>>,
    incoming_fallback_uid: bool,
) -> (String, Option<String>) {
    let id = raw.trim();
    if id.is_empty() {
        return (String::new(), None);
    }
    if let Some(label) = member_labels
        .and_then(|map| map.get(id))
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return (label.to_owned(), Some(id.to_owned()));
    }
    if let Some((uid, label)) = member_labels.and_then(|map| {
        map.iter()
            .find(|(_, val)| val.trim().eq_ignore_ascii_case(id))
    }) {
        return (label.trim().to_owned(), Some(uid.clone()));
    }
    if id.eq_ignore_ascii_case("user") || id.eq_ignore_ascii_case("you") {
        return ("You".to_owned(), None);
    }
    if id.eq_ignore_ascii_case("all") || id.eq_ignore_ascii_case("everyone") || id == "*" {
        return ("everyone".to_owned(), None);
    }
    if id.eq_ignore_ascii_case("lead") {
        return ("Lead".to_owned(), None);
    }
    let label = header_name
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(id)
        .to_owned();
    let peek_uid = (incoming_fallback_uid && member_labels.is_none()).then(|| id.to_owned());
    (label, peek_uid)
}

/// Resolves display metadata for an incoming team mail `NodeKind::Inject` node.
pub(crate) fn team_message_meta(
    node: &vf_harness_proto::tree::Node,
    member_labels: Option<&BTreeMap<String, String>>,
) -> Option<TeamMessageMeta> {
    if node.kind != NodeKind::Inject {
        return None;
    }
    let meta = node.meta.as_ref()?;
    meta.get("message")?.as_i64()?;
    let from = meta.get("from")?.as_str()?.trim();
    let (header_name, unwrapped) = strip_team_mail_envelope(&node.body);
    let (is_system, body) = if let Some(inner) = unwrapped
        .strip_prefix("[System:")
        .and_then(|s| s.strip_suffix(']'))
    {
        (true, inner.trim().to_owned())
    } else if from.eq_ignore_ascii_case("system") {
        (true, unwrapped.to_owned())
    } else {
        (false, unwrapped.to_owned())
    };
    let (from_label, peek_uid) = if is_system {
        ("System".to_owned(), None)
    } else {
        resolve_team_target(from, header_name.as_deref(), member_labels, true)
    };
    Some(TeamMessageMeta {
        from: from.to_owned(),
        from_label,
        peek_uid,
        is_system,
        body,
    })
}

/// Options controlling how `build_stream_turns_with_options` projects branch nodes.
#[derive(Clone, Copy, Debug)]
pub struct StreamBuildOptions<'a> {
    pub open_thought_nodes: &'a BTreeSet<i64>,
    pub member_labels: Option<&'a BTreeMap<String, String>>,
    pub team_member_view: bool,
}

impl<'a> StreamBuildOptions<'a> {
    pub fn solo(open_thought_nodes: &'a BTreeSet<i64>) -> Self {
        Self {
            open_thought_nodes,
            member_labels: None,
            team_member_view: false,
        }
    }

    pub fn team_member(
        open_thought_nodes: &'a BTreeSet<i64>,
        member_labels: Option<&'a BTreeMap<String, String>>,
    ) -> Self {
        Self {
            open_thought_nodes,
            member_labels,
            team_member_view: true,
        }
    }
}

/// A prompt the person typed: no background job wake and no `Implement` turn.
pub(crate) fn typed_prompt(node: &vf_harness_proto::tree::Node) -> bool {
    node.kind == NodeKind::User && !plan_implement(node) && node.meta.as_ref().is_none_or(|m| m.get("job_wake").is_none())
}

pub(crate) fn prompt_attachments(node: &vf_harness_proto::tree::Node) -> Vec<StreamAttachment> {
    node.blobs.iter().map(stream_attachment).collect()
}

pub(crate) fn stream_attachment(b: &BlobRef) -> StreamAttachment {
    StreamAttachment {
        // The kernel names slots by position, which says nothing a person needs.
        name: if b.slot.starts_with("attachment:") { String::new() } else { b.slot.clone() },
        content_hash: b.content_hash.clone(),
        mime: b.mime.clone(),
        size: b.image_size,
        byte_len: b.byte_len,
    }
}

/// A failed result still shows the images it finished, such as the first cells of a batch that stopped.
pub(crate) fn tool_images(result: &vf_harness_proto::tree::Node) -> Vec<StreamAttachment> {
    if result.kind != NodeKind::ToolResult {
        return Vec::new();
    }
    result.blobs.iter().filter(|blob| {
        matches!(blob.audience, None | Some(AttachmentAudience::UserOnly))
            && blob.mime.starts_with("image/") && blob.content_hash.len() == 64
            && blob.content_hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }).map(stream_attachment).collect()
}

/// Projects `ClientState` active branch nodes into 2026 `StreamTurn`s. Each turn keeps its
/// reasoning, text and tool calls in path order, so a reply reads the way the run went.
pub fn build_stream_turns(state: &ClientState, wall_ms: u64) -> Vec<StreamTurn> {
    build_stream_turns_with_open(state, wall_ms, &state.open_thought_nodes)
}

/// Projects `ClientState` active branch nodes into 2026 `StreamTurn`s using an explicit set of
/// expanded reasoning node IDs (for secondary views like `MemberPeek` that keep their own fold).
pub fn build_stream_turns_with_open(
    state: &ClientState,
    wall_ms: u64,
    open_thought_nodes: &BTreeSet<i64>,
) -> Vec<StreamTurn> {
    let opts = if state.is_read_only_member() {
        StreamBuildOptions::team_member(open_thought_nodes, None)
    } else {
        StreamBuildOptions::solo(open_thought_nodes)
    };
    build_stream_turns_with_options(state, wall_ms, &opts)
}

/// Projects `ClientState` active branch nodes into `StreamTurn`s with explicit view options.
pub fn build_stream_turns_with_options(
    state: &ClientState,
    wall_ms: u64,
    opts: &StreamBuildOptions<'_>,
) -> Vec<StreamTurn> {
    let open_thought_nodes = opts.open_thought_nodes;
    let nodes = state.active_branch_path();
    let active_bid = state.active_branch_id().unwrap_or("main");
    let active_run = state.active_runs.get(active_bid);
    // A branch summary run writes no turn, so the last turn stays finished while it runs.
    let is_running = active_run.is_some_and(|r| r.phase == RunPhase::Running) && !state.run_is_summary(active_bid);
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
    let mut empty_finish: Option<(String, bool, i64)> = None;
    let mut turn_ready_plan = false;
    let mut timing = TurnTiming::default();
    let mut last_plan: Option<PlanSnapshot> = None;

    for (idx, node) in nodes.iter().enumerate() {
        match node.kind {
            NodeKind::User | NodeKind::Inject if node.kind == NodeKind::User
                || node.meta.as_ref().is_some_and(|meta| {
                    (meta.get("message").is_some() && meta.get("from").is_some())
                        || meta.get("from_session").is_some()
                }) =>
            {
                let steered = node.kind == NodeKind::User
                    && node.meta.as_ref().is_some_and(|meta| meta.get("steered") == Some(&serde_json::Value::Bool(true)));
                if let Some(mut prev) = current.take() {
                    if !steered && let Some((finish_reason, had_reasoning, created_ms)) = empty_finish.take() {
                        push_empty_reply_notice(&mut prev, &finish_reason, had_reasoning, created_ms);
                    }
                    turns.push(prev);
                }
                empty_finish = None;
                turn_ready_plan = false;
                let session_message = session_message_meta(node).or_else(|| {
                    opts.team_member_view
                        .then(|| team_message_meta(node, opts.member_labels))
                        .flatten()
                        .map(|tm| SessionMessageMeta {
                            from_session: tm.from.clone(),
                            from_title: tm.from_label.clone(),
                            message: tm.body.clone(),
                            team: Some(tm),
                        })
                });
                let hide_prompt =
                    (node.kind == NodeKind::Inject && session_message.is_none()) || plan_implement(node);
                let prompt = match &session_message {
                    Some(msg) if msg.team.is_some() => msg.message.clone(),
                    Some(msg) => session_message_one_line(msg),
                    None => node.body.clone(),
                };
                let (sib_idx, sibs) = super::tree::siblings(state, node.id)
                    .map_or((1, 1), |(pos, siblings)| (pos + 1, siblings.len()));
                let attachments = prompt_attachments(node);
                let mut blocks = Vec::new();
                if plan_implement(node) && let Some(plan) = &last_plan {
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
                    wake: node.meta.as_ref().and_then(|m| m.get("job_wake")).and_then(|wake| {
                        serde_json::from_value(wake.clone()).ok()
                    }),
                    session_message,
                    prompt,
                    attachments,
                    sibling_idx: sib_idx,
                    sibling_total: sibs,
                    blocks,
                    start_ms: node.created_ms,
                    ends_ms: Vec::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: None,
                    allow_exposed: false,
                });
            }
            NodeKind::Reasoning => {
                empty_finish = None;
                if let Some(turn) = current.as_mut() {
                    let duration = node
                        .meta
                        .as_ref()
                        .and_then(|m| m.get("duration_ms"))
                        .and_then(serde_json::Value::as_u64);
                    push_thought(&mut turn.blocks, node.id, duration, &node.body, false, open_thought_nodes);
                    note_end(turn, node.created_ms);
                }
            }
            NodeKind::ToolCall => {
                empty_finish = None;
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
                    } else if opts.team_member_view && tool_name == "send" {
                        let result = results_by_call.get(&node.id).copied();
                        let block = team_send_block(state, node, result, opts.member_labels);
                        turn.blocks.push(block);
                        note_end(turn, node.created_ms);
                    } else {
                        let result = results_by_call.get(&node.id).copied();
                        let block = tool_block(state, node, result, wall_ms, is_running);
                        if matches!(block, TurnBlock::Card(StreamCard::Approval { .. } | StreamCard::SandboxDenial { .. })) {
                            turn.is_approval = true;
                        }
                        turn.blocks.push(block);
                        note_end(turn, node.created_ms);
                        if let Some(result) = result {
                            let images = tool_images(result);
                            if !images.is_empty() {
                                let duration_ms = state.execs.get(&node.id).and_then(|exec| exec.duration_ms)
                                    .or_else(|| result.meta.as_ref()?.get("duration_ms")?.as_u64());
                                turn.blocks.push(TurnBlock::Images(ToolImageBlock { call_node_id: node.id, images, duration_ms }));
                                note_end(turn, result.created_ms);
                            }
                        }
                    }
                }
            }
            NodeKind::ToolResult => {
                empty_finish = None;
                if let Some(turn) = current.as_mut() {
                    if let Some(meta) = node.meta.as_ref()
                        && meta.get("tool").and_then(serde_json::Value::as_str) == Some("update_plan")
                        && meta.get("is_error").and_then(serde_json::Value::as_bool) != Some(true)
                        && let Some(plan_val) = meta.get("plan")
                        && let Ok(plan) = serde_json::from_value::<PlanSnapshot>(plan_val.clone())
                    {
                        let has_plan = !plan.items.is_empty() || plan.title.is_some() || plan.summary.is_some();
                        turn_ready_plan = plan.ready_to_implement && has_plan;
                        if has_plan {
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
                    }
                    note_end(turn, node.created_ms);
                }
            }
            NodeKind::Assistant => {
                if let Some(turn) = current.as_mut() {
                    timing.note(turn.node_id, node.meta.as_ref());
                    let before = turn.blocks.len();
                    push_prose(&mut turn.blocks, &node.body);
                    if !node.body.trim().is_empty() {
                        empty_finish = None;
                    } else if let Some(finish_reason) = node
                        .meta
                        .as_ref()
                        .and_then(|m| m.get("finish_reason"))
                        .and_then(serde_json::Value::as_str)
                    {
                        if turn_ready_plan && finish_reason == "stop" {
                            empty_finish = None;
                        } else {
                            let had_reasoning =
                                matches!(turn.blocks.last(), Some(TurnBlock::Thought { .. }));
                            empty_finish =
                                Some((finish_reason.to_owned(), had_reasoning, node.created_ms));
                        }
                    }
                    if turn.blocks.len() > before || !node.body.trim().is_empty() {
                        note_end(turn, node.created_ms);
                    }
                }
            }
            // A hand off inside a run stays in its turn. Any other summary stands between turns.
            NodeKind::Summary | NodeKind::Compaction => {
                let tokens = node.meta.as_ref().filter(|_| node.kind == NodeKind::Compaction)
                    .and_then(|meta| Some((meta["before"].as_u64()?, meta["after"].as_u64()?)));
                let block = TurnBlock::Summary { node_id: node.id, text: node.body.trim().to_owned(), tokens, handoff: None };
                let rest = &nodes[idx + 1..];
                let next_turn = rest.iter().position(|n| matches!(n.kind, NodeKind::User | NodeKind::Summary | NodeKind::Compaction));
                let in_turn = node.kind == NodeKind::Compaction && rest[..next_turn.unwrap_or(rest.len())].iter().any(|n| matches!(n.kind,
                    NodeKind::Reasoning | NodeKind::ToolCall | NodeKind::ToolResult | NodeKind::SkippedToolResult | NodeKind::Assistant))
                    || node.kind == NodeKind::Compaction && next_turn.is_none() && is_running;
                if let Some(turn) = current.as_mut().filter(|_| in_turn) {
                    empty_finish = None;
                    turn.blocks.push(block);
                    note_end(turn, node.created_ms);
                    continue;
                }
                if let Some(mut prev) = current.take() {
                    if let Some((finish_reason, had_reasoning, created_ms)) = empty_finish.take() {
                        push_empty_reply_notice(&mut prev, &finish_reason, had_reasoning, created_ms);
                    }
                    turns.push(prev);
                }
                empty_finish = None;
                turn_ready_plan = false;
                turns.push(StreamTurn {
                    node_id: node.id, is_fork: false, is_live: false, is_error: false, is_approval: false,
                    hide_prompt: true, wake: None, session_message: None, prompt: String::new(), attachments: Vec::new(),
                    sibling_idx: 1, sibling_total: 1, blocks: vec![block], start_ms: 0, ends_ms: Vec::new(),
                    show_caret: false, caret_alpha: 0.0, receipt: None, allow_exposed: false,
                });
            }
            NodeKind::Inject | NodeKind::System => {
                empty_finish = None;
            }
            // Config / PluginStatePatch noise is suppressed from the main timeline per `r2-carbon.md` §3.4.
            _ => {}
        }
    }

    let suppress_empty_finish = active_run.is_some_and(|r| {
        matches!(r.phase, RunPhase::Running | RunPhase::Parked) && !state.run_is_summary(active_bid)
    });
    if let Some(mut last) = current.take() {
        if !is_running && let Some((_, message)) = state.run_failures.get(active_bid) {
            let (code, reason, model_kind) = split_error_message(message);
            let retryable = is_retryable_error(&code, &reason, model_kind.as_deref());
            last.is_error = true;
            last.blocks.push(TurnBlock::Card(StreamCard::ErrorRecovery {
                reason,
                code,
                has_image: !last.attachments.is_empty(),
                retryable,
            }));
        } else if !suppress_empty_finish
            && let Some((finish_reason, had_reasoning, created_ms)) = empty_finish.take()
        {
            push_empty_reply_notice(&mut last, &finish_reason, had_reasoning, created_ms);
        }
        if is_running && let Some(run) = active_run {
            last.is_live = true;
            for block in &mut last.blocks {
                if let TurnBlock::Card(StreamCard::PlanRow(row)) = block {
                    row.is_live = true;
                }
            }
            if !run.streaming_reasoning.is_empty() && run.streaming_text.is_empty() {
                push_thought(
                    &mut last.blocks,
                    0,
                    None,
                    &run.streaming_reasoning,
                    run.streaming_tools.is_empty(),
                    open_thought_nodes,
                );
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
                last.show_caret = run.streaming_tools.is_empty();
                last.caret_alpha = state.streaming_caret_alpha.unwrap_or(0.9);
            }
            for (idx, draft) in run.streaming_tools.iter().enumerate() {
                let status = if draft.done {
                    ToolStatus::Queued
                } else {
                    ToolStatus::Streaming { arg_bytes: draft.arg_bytes }
                };
                last.blocks.push(TurnBlock::Tool(ToolStep {
                    node_id: -(idx as i64 + 100),
                    tool: draft.tool.clone(),
                    summary: draft.summary.clone(),
                    status,
                    duration_ms: None,
                    output: String::new(),
                    changed: None,
                    approved_by_rule: None,
                    policy_blocked: false,
                    sandbox: None,
                    sandbox_allowed_once: false,
                    request_preview: None,
                    plugin_page: None,
                    live_tail: None,
                    started_ms: 0,
                }));
            }
        }
        note_end(&mut last, 0);
        turns.push(last);
    }
    // The hand off asked for here shows at the end of the stream until its checkpoint lands.
    if let Some(failed) = state.visible_handoff() {
        let handoff = Some(failed.map_or(crate::stream::HandoffRow::Writing, |reason| crate::stream::HandoffRow::Failed(reason.to_owned())));
        turns.push(StreamTurn {
            node_id: crate::stream::HANDOFF_ROW, is_fork: false, is_live: failed.is_none(), is_error: false, is_approval: false,
            hide_prompt: true, wake: None, session_message: None, prompt: String::new(), attachments: Vec::new(), sibling_idx: 1, sibling_total: 1,
            blocks: vec![TurnBlock::Summary { node_id: crate::stream::HANDOFF_ROW, text: String::new(), tokens: None, handoff }],
            start_ms: 0, ends_ms: Vec::new(), show_caret: false, caret_alpha: 0.0, receipt: None, allow_exposed: false,
        });
    }

    // Older snapshots can supply only the latest call's cache usage.
    let usage = state.usage_detail.as_ref();
    let cached = usage.and_then(|u| {
        let read = u.cache_read_tokens?;
        let prompt = crate::state::prompt_token_total(u.input_tokens, u.cache_read_tokens, u.cache_write_tokens);
        (prompt > 0).then(|| ((read as f64 / prompt as f64) * 100.0).round() as u8)
    });
    let standalone = |t: &StreamTurn| t.hide_prompt && matches!(t.blocks.first(), Some(TurnBlock::Summary { .. }));
    let last_id = turns.iter().rev().find(|t| !standalone(t)).map(|t| t.node_id);
    for turn in &mut turns {
        let is_final_turn = Some(turn.node_id) == last_id;
        let active = turn.is_live || turn.is_approval;
        turn.allow_exposed = !active && is_final_turn;
        if turn.is_live || standalone(turn) {
            turn.receipt = None;
            continue;
        }
        let last = is_final_turn;
        let duration_ms = turn_wall_ms(turn.start_ms, turn.ends_ms.iter().copied());
        let summary = state.turn_summaries.get(&turn.node_id);
        let cache = summary.filter(|s| s.prompt_tokens > 0).map(|s| {
            (s.cache_read as f64 * 100.0 / s.prompt_tokens as f64).round() as u8
        }).or(if last { cached } else { None });
        turn.receipt = timing.receipt(turn.node_id, duration_ms, cache, summary);
    }
    turns
}

pub(crate) fn turn_wall_ms(start: i64, ends: impl Iterator<Item = i64>) -> Option<u64> {
    ends.max().filter(|&end| start > 0 && end > start).map(|end| (end - start) as u64)
}

/// Prefill or decode rate of a turn over its model calls, weighted by tokens. A call that
/// reports its rate and tokens counts its tokens at that rate, so one call shows its own rate.
/// A call with tokens and time but no rate counts only when it is long enough to measure. A
/// call with a rate alone sets the fallback rate.
#[derive(Clone, Copy, Debug, Default)]
struct RateSum {
    tokens: f64,
    ms: f64,
    last: Option<f64>,
}

/// The meta keys of one rate and the shortest call it can be measured from.
struct RateKeys {
    tokens: &'static str,
    ms: &'static str,
    rates: &'static [&'static str],
    min_tokens: f64,
    min_ms: f64,
    /// Decode time starts at the first token, so that token is not part of the rate.
    skip_first: bool,
}

const PREFILL_KEYS: RateKeys = RateKeys {
    tokens: "prefill_tokens",
    ms: "prefill_ms",
    rates: &["prefill_tok_s"],
    min_tokens: 1.0,
    min_ms: 20.0,
    skip_first: false,
};

const DECODE_KEYS: RateKeys = RateKeys {
    tokens: "decode_tokens",
    ms: "decode_ms",
    rates: &["decode_tok_s", "tok_s"],
    min_tokens: 2.0,
    min_ms: 50.0,
    skip_first: true,
};

impl RateSum {
    fn note(&mut self, meta: &serde_json::Value, keys: &RateKeys) {
        let num = |k: &str| meta.get(k).and_then(serde_json::Value::as_f64);
        let tokens = num(keys.tokens).filter(|&t| t > 0.0);
        let rate = keys.rates.iter().find_map(|k| num(k)).filter(|&r| r > 0.0);
        match (tokens, rate, num(keys.ms)) {
            (Some(tokens), Some(rate), _) => {
                self.tokens += tokens;
                self.ms += tokens / rate * 1000.0;
            }
            (Some(tokens), None, Some(ms)) if tokens >= keys.min_tokens && ms >= keys.min_ms => {
                self.tokens += if keys.skip_first { tokens - 1.0 } else { tokens };
                self.ms += ms;
            }
            (_, Some(rate), _) => self.last = Some(rate),
            _ => {}
        }
    }

    fn rate(&self) -> Option<f64> {
        if self.ms > 0.0 && self.tokens > 0.0 {
            Some(self.tokens / (self.ms / 1000.0))
        } else {
            self.last
        }
    }
}

/// Rates from node metadata when a snapshot predates per-turn summaries.
#[derive(Default)]
struct TurnTiming {
    turns: std::collections::BTreeMap<i64, TurnRates>,
}

#[derive(Default)]
struct TurnRates {
    prefill: RateSum,
    decode: RateSum,
}

impl TurnTiming {
    fn note(&mut self, turn: i64, meta: Option<&serde_json::Value>) {
        let Some(meta) = meta else { return };
        let entry = self.turns.entry(turn).or_default();
        entry.prefill.note(meta, &PREFILL_KEYS);
        entry.decode.note(meta, &DECODE_KEYS);
    }

    fn receipt(
        &self,
        turn: i64,
        duration_ms: Option<u64>,
        cached_percent: Option<u8>,
        summary: Option<&vf_harness_proto::tree::TurnSummary>,
    ) -> Option<crate::stream::TurnReceipt> {
        let rates = self.turns.get(&turn);
        let receipt = crate::stream::TurnReceipt {
            duration_ms,
            prefill_tok_s: summary.and_then(|s| s.prefill_tok_s).or_else(|| rates?.prefill.rate()),
            decode_tok_s: summary.and_then(|s| s.decode_tok_s).or_else(|| rates?.decode.rate()),
            cached_percent: cached_percent.filter(|&p| p > 0),
        };
        (!receipt.items(false).is_empty()).then_some(receipt)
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
    open_thoughts: &BTreeSet<i64>,
) {
    let trimmed = body.trim();
    if let Some(TurnBlock::Thought {
        node_id: prev_id,
        duration_ms: total,
        detail,
        live: was_live,
    }) = blocks.last_mut()
        && !*was_live
    {
        *total = match (*total, duration_ms) {
            (Some(a), Some(b)) => Some(a + b),
            (a, b) => a.or(b),
        };
        if !trimmed.is_empty() {
            match detail {
                ThoughtText::Collapsed { has_text } => {
                    *has_text = true;
                }
                ThoughtText::Open { text, rev } => {
                    let mut merged = String::with_capacity(text.len() + 2 + trimmed.len());
                    if !text.is_empty() {
                        merged.push_str(text);
                        merged.push_str("\n\n");
                    }
                    merged.push_str(trimmed);
                    let len = merged.len() as u64;
                    let hash = crate::stream::sample_hash(merged.as_bytes());
                    *text = Arc::from(merged);
                    *rev = (*prev_id as u64)
                        .wrapping_mul(31)
                        .wrapping_add(len)
                        .wrapping_mul(31)
                        .wrapping_add(hash)
                        .max(1);
                }
            }
        }
        *was_live = live;
        return;
    }
    let detail = if open_thoughts.contains(&node_id) {
        let hash = crate::stream::sample_hash(trimmed.as_bytes());
        let rev = (node_id as u64)
            .wrapping_mul(31)
            .wrapping_add(trimmed.len() as u64)
            .wrapping_mul(31)
            .wrapping_add(hash)
            .max(1);
        ThoughtText::open_with_rev(Arc::from(trimmed), rev)
    } else {
        ThoughtText::Collapsed {
            has_text: !trimmed.is_empty(),
        }
    };
    blocks.push(TurnBlock::Thought {
        node_id,
        duration_ms,
        detail,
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

pub(crate) fn search_summary(args: &serde_json::Value) -> Option<String> {
    let pattern = args.get("pattern")?.as_str()?.lines().next().filter(|s| !s.is_empty())?;
    let path = args.get("path").and_then(serde_json::Value::as_str).and_then(|s| s.lines().next());
    Some(match path.filter(|p| *p != ".") {
        Some(path) => format!("{pattern} in {path}"),
        None => pattern.to_owned(),
    })
}

fn tool_summary(tool: &str, details: &serde_json::Value, args: Option<&serde_json::Value>) -> String {
    if tool == "start_member"
        && let Some(members) = args.and_then(|args| args.get("members")).and_then(serde_json::Value::as_array)
    {
        let names: Vec<_> = members.iter()
            .filter_map(|member| member.get("name")?.as_str())
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .collect();
        if !names.is_empty() {
            return names.join(", ");
        }
        return members.iter()
            .filter_map(|member| member.get("brief")?.as_str())
            .map(super::plain_preview_line)
            .find(|brief| !brief.is_empty())
            .unwrap_or_else(|| crate::tokens::counted(members.len(), "member"));
    }
    if let Some(summary) = args.and_then(search_summary).or_else(|| search_summary(details)) {
        return summary;
    }
    let pick = |v: &serde_json::Value| -> Option<String> {
        for key in ["path", "file", "title", "query", "command", "message", "name", "pattern", "url"] {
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
            args.filter(|a| tool != "start_member" && a.as_object().is_some_and(|o| !o.is_empty()))
                .map(|a| a.to_string())
        })
        .unwrap_or_default()
}

/// The main argument of a call, as its tool row shows it.
fn exec_summary(state: &ClientState, exec: &crate::state::ExecOverlay, meta_args: Option<&serde_json::Value>) -> String {
    let final_args = exec.record.final_args.as_ref();
    let args = final_args.or(meta_args);
    if matches!(exec.tool_name.as_str(), "bash" | "session_send" | "session_archive")
        && let Some(cmd) = exec_command_str(exec)
    {
        cmd
    } else if exec.tool_name == "job_wait" {
        crate::proc_popover::wait_target(state, args)
    } else {
        let args = if exec.tool_name == "start_member" {
            final_args.filter(|v| !v.is_null()).or(meta_args).or(Some(&exec.ui_details))
        } else {
            args
        };
        tool_summary(&exec.tool_name, &exec.ui_details, args)
    }
}

/// The refused path with `~` for the home directory.
fn sandbox_path(exec: &crate::state::ExecOverlay) -> Option<String> {
    let Some(SandboxUiDetails::PolicyDenied { policy, denials, .. }) = &exec.sandbox_details else {
        return None;
    };
    denials.first().and_then(|denial| denial.target_hint.as_deref())
        .or_else(|| exec.ui_details.get("path")?.as_str())
        .map(|path| abbreviate_home(path, Some(policy)))
}

/// What an open tool row says about a sandbox denial or failure.
fn sandbox_row(exec: &crate::state::ExecOverlay) -> Option<SandboxRow> {
    Some(match exec.sandbox_details.as_ref()? {
        SandboxUiDetails::PolicyDenied { policy, denials, .. } => SandboxRow::PolicyDenied {
            sentence: match denials.first().and_then(|denial| denial.access.as_deref()) {
                Some("read") => "The sandbox blocked this read.",
                Some("write") => "The sandbox blocked this write.",
                _ => "The sandbox may have blocked this command.",
            },
            path: sandbox_path(exec),
            protected: denials.iter().any(|denial| denial.protected),
            policy_line: format!(
                "{}, network {}, {}",
                super::sessions::sandbox_label(policy.mode),
                if policy.allow_network { "on" } else { "off" },
                denials.first().map(|denial| denial.backend).unwrap_or_default().display_name(),
            ),
        },
        SandboxUiDetails::SandboxFailure { error, .. } => SandboxRow::Failure {
            sentence: match error {
                SandboxFailureKind::Unavailable | SandboxFailureKind::PolicyInvalid =>
                    "The sandbox could not start, so the command did not run.",
                SandboxFailureKind::RunnerCrashed =>
                    "The sandbox stopped before it reported a result. The command may have run.",
            },
        },
    })
}

/// The text `Copy details` writes for a sandbox denial or failure.
pub(crate) fn sandbox_copy_text(state: &ClientState, call_id: i64) -> Option<String> {
    let exec = state.execs.get(&call_id)?;
    let meta_args = state.nodes.get(&call_id).and_then(|node| node.meta.as_ref()?.get("args"));
    let mut lines = vec![format!("{} {}", exec.tool_name, exec_summary(state, exec, meta_args)).trim_end().to_owned()];
    match sandbox_row(exec)? {
        SandboxRow::PolicyDenied { sentence, path, protected, policy_line } => {
            lines.push(sentence.to_owned());
            lines.extend(path.map(|path| if protected { format!("{path} (protected)") } else { path }));
            lines.push(policy_line);
        }
        SandboxRow::Failure { sentence } => {
            lines.push(sentence.to_owned());
            if let Some(SandboxUiDetails::SandboxFailure { message, .. }) = &exec.sandbox_details
                && !message.trim().is_empty()
            {
                lines.push(message.trim().to_owned());
            }
        }
    }
    Some(lines.join("\n"))
}

/// How a call without a reported result ended, once its run stopped. The path decides first, because
/// `execs` also holds what other branches did with the same call. Only `execs` knows that a stop cut
/// off the allowed retry of a sandbox denial, because the path still ends in the denial.
pub(super) fn stopped_status(
    state: &ClientState,
    node: &vf_harness_proto::tree::Node,
    result: Option<&vf_harness_proto::tree::Node>,
) -> Option<ToolStatus> {
    use vf_harness_proto::tree::ExecStatus;
    let exec = state.execs.get(&node.id).map(|exec| exec.record.status);
    let unknown = match result {
        Some(result) if result.kind == NodeKind::SkippedToolResult => is_unknown_skip(result),
        Some(_) if exec == Some(ExecStatus::Unknown) => true,
        Some(_) => return None,
        None if state.is_archived_unknown(node.id) || exec == Some(ExecStatus::Unknown) => true,
        None if matches!(exec, Some(ExecStatus::Done | ExecStatus::Failed))
            || state.turn_run_alive(state.active_branch_id().unwrap_or("main")) => return None,
        None => false,
    };
    Some(if unknown { ToolStatus::Unknown } else { ToolStatus::Skipped })
}

fn tool_block(state: &ClientState, node: &vf_harness_proto::tree::Node, result: Option<&vf_harness_proto::tree::Node>, wall_ms: u64, run_active: bool) -> TurnBlock {
    use crate::proc_popover::{elapsed_ms, elapsed_text};
    use vf_harness_proto::jobs::JobStatus;

    if let Some(job) = state.jobs.values().find(|job| job.call_node_id == node.id) {
        let output = state.live_output.get(&node.id);
        let tail = output.map_or_else(
            || job.tail_lines.clone(),
            |tail| tail.lines().map(str::to_owned).collect(),
        );
        return TurnBlock::Card(StreamCard::Command {
            call_node_id: node.id,
            job: Some(CommandJob {
                id: job.job_id.clone(),
                status: job.status,
                tail_base: output.map_or(0, |tail| tail.dropped),
            }),
            cmd: job.command.clone(),
            passed_label: None,
            elapsed: elapsed_text(elapsed_ms(job, wall_ms)),
            running: job.status == JobStatus::Running,
            tail,
        });
    }
    use vf_harness_proto::tree::ExecStatus;
    let meta_tool = node
        .meta
        .as_ref()
        .and_then(|m| m.get("tool").or_else(|| m.get("tool_name")))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("tool");
    let meta_args = node.meta.as_ref().and_then(|m| m.get("args"));
    let started_ms = node.created_ms.max(0) as u64;
    let stopped = stopped_status(state, node, result);
    let Some(exec) = state.execs.get(&node.id) else {
        let live_tail = (meta_tool == "bash" && run_active && stopped.is_none())
            .then(|| state.live_output.get(&node.id))
            .flatten()
            .and_then(|tail| {
                let joined = tail.lines().collect::<Vec<_>>().join("\n");
                (!joined.trim().is_empty()).then(|| Arc::from(joined))
            });
        return TurnBlock::Tool(ToolStep {
            node_id: node.id,
            tool: meta_tool.to_owned(),
            summary: tool_summary(meta_tool, &serde_json::Value::Null, meta_args),
            status: stopped.unwrap_or(ToolStatus::Running),
            duration_ms: None,
            output: String::new(),
            changed: None,
            approved_by_rule: None,
            policy_blocked: false,
            sandbox: None,
            sandbox_allowed_once: false,
            request_preview: None,
            plugin_page: None,
            live_tail,
            started_ms,
        });
    };
    let workspace_root = state.session.as_ref().map(|s| s.workspace_root.as_str());
    let effective_args = exec
        .record
        .final_args
        .as_ref()
        .filter(|v| !v.is_null())
        .or(meta_args)
        .unwrap_or(&exec.ui_details);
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
        let preview = build_approval_preview(&exec.tool_name, effective_args, workspace_root);
        return TurnBlock::Card(StreamCard::Approval {
            reason: exec.approval_reason.clone(),
            approval_id: format!("{}:{}", approval.call_node_id, approval.fingerprint),
            who,
            scope_tags: std::iter::once(exec.tool_name.clone())
                .chain(state.approval_scope_tags.get(&node.id).into_iter().flatten().cloned())
                .collect(),
            preview,
            armed: true,
            session_rule: exec.session_rule.clone(),
        });
    }
    let policy_blocked = exec.policy_blocked.as_deref() == Some("plan");
    let sandbox = exec.sandbox_details.as_ref().filter(|_| !policy_blocked);
    if let Some(SandboxUiDetails::PolicyDenied { policy, denials, grant }) = sandbox
        && state.sandbox_waits(state.active_branch_id().unwrap_or("main"), node.id)
    {
        return TurnBlock::Card(StreamCard::SandboxDenial {
            call_node_id: node.id,
            tool: exec.tool_name.clone(),
            path: sandbox_path(exec),
            protected: denials.iter().any(|denial| denial.protected),
            allow_elevation: grant_allows_elevation(policy, denials, grant.as_ref()),
            busy: exec.sandbox_decision != SandboxDecisionState::None,
        });
    }
    let summary = exec_summary(state, exec, meta_args);
    let request_preview = show_step_request_preview(&exec.tool_name)
        .then(|| build_approval_preview(&exec.tool_name, effective_args, workspace_root));
    if let Some(status) = stopped {
        return TurnBlock::Tool(ToolStep {
            node_id: node.id,
            tool: exec.tool_name.clone(),
            summary,
            status,
            duration_ms: None,
            output: String::new(),
            changed: None,
            approved_by_rule: exec.approved_by_rule.clone(),
            policy_blocked: false,
            sandbox: None,
            sandbox_allowed_once: false,
            request_preview,
            plugin_page: None,
            live_tail: None,
            started_ms,
        });
    }
    let failed = !policy_blocked
        && (exec.is_error
            || exec.sandbox_failure.is_some()
            || exec.denial_reason.is_some()
            || matches!(exec.record.status, ExecStatus::Failed | ExecStatus::Denied));
    let done = policy_blocked
        || failed
        || exec.record.status == ExecStatus::Done;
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
    let live_tail = (exec.tool_name == "bash" && !done && run_active)
        .then(|| state.live_output.get(&node.id))
        .flatten()
        .and_then(|tail| {
            let joined = tail.lines().collect::<Vec<_>>().join("\n");
            (!joined.trim().is_empty()).then(|| Arc::from(joined))
        });
    let duration_ms = if exec.tool_name == "job_wait" && !done && run_active {
        Some(wall_ms.saturating_sub(started_ms))
    } else {
        exec.duration_ms
    };
    let plugin_page = result.and_then(|result| result.meta.as_ref()?.get("plugin_id")?.as_str())
        .and_then(|id| state.plugin_pages().find(|(plugin, view)| plugin.plugin_id == id && view.param.is_none()
            && view.data.values().any(|source| source == "receipts")))
        .map(|(plugin, view)| format!("{}/{}", plugin.plugin_id, view.id));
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
        duration_ms,
        output,
        changed,
        approved_by_rule: exec.approved_by_rule.clone(),
        policy_blocked,
        sandbox: sandbox.and_then(|_| sandbox_row(exec)),
        sandbox_allowed_once: exec.sandbox_allowed_once,
        request_preview,
        plugin_page,
        live_tail,
        started_ms,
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

fn team_send_block(
    state: &ClientState,
    node: &vf_harness_proto::tree::Node,
    result: Option<&vf_harness_proto::tree::Node>,
    member_labels: Option<&BTreeMap<String, String>>,
) -> TurnBlock {
    use vf_harness_proto::tree::ExecStatus;
    let exec = state.execs.get(&node.id);
    let meta_args = node.meta.as_ref().and_then(|m| m.get("args"));
    let body_args: Option<serde_json::Value> = serde_json::from_str(&node.body).ok();
    let args = exec
        .and_then(|e| e.record.final_args.as_ref().filter(|v| !v.is_null()))
        .or(meta_args)
        .or(body_args.as_ref());
    let mut to: Vec<String> = Vec::new();
    if let Some(to_val) = args.and_then(|a| a.get("to")) {
        if let Some(s) = to_val.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                to.push(trimmed.to_owned());
            }
        } else if let Some(arr) = to_val.as_array() {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    to.push(s.to_owned());
                }
            }
        }
    }
    let resolved: Vec<(String, Option<String>)> = to
        .iter()
        .map(|id| resolve_team_target(id, None, member_labels, false))
        .collect();
    let to_label = resolved
        .iter()
        .map(|(label, _)| label.as_str())
        .filter(|label| !label.is_empty())
        .collect::<Vec<_>>()
        .join(", ");
    let to_peek_uid = if resolved.len() == 1 {
        resolved[0].1.clone()
    } else {
        None
    };
    let body = args
        .and_then(|a| a.get("body").and_then(serde_json::Value::as_str))
        .unwrap_or("")
        .trim()
        .to_owned();
    let exec_failed = exec.is_some_and(|e| {
        e.is_error
            || e.denial_reason.is_some()
            || e.sandbox_failure.is_some()
            || matches!(e.record.status, ExecStatus::Failed | ExecStatus::Denied)
    });
    let result_failed = result.is_some_and(|r| {
        r.meta
            .as_ref()
            .and_then(|m| m.get("is_error"))
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    });
    let failed_reason = if exec_failed || result_failed {
        let detail = exec
            .and_then(|e| {
                e.denial_reason
                    .as_deref()
                    .or(e.sandbox_failure.as_deref())
                    .or_else(|| e.raw_output.lines().map(str::trim).find(|l| !l.is_empty()))
            })
            .or_else(|| {
                result.and_then(|r| r.body.lines().map(str::trim).find(|l| !l.is_empty()))
            })
            .unwrap_or("Delivery failed");
        Some(detail.to_owned())
    } else {
        None
    };
    TurnBlock::TeamSend {
        call_node_id: node.id,
        to,
        to_label,
        to_peek_uid,
        body,
        failed_reason,
    }
}

/// Splits `model [<kind>]: HTTP <status>: reason` into status code, clean reason, and model kind.
fn split_error_message(message: &str) -> (String, String, Option<String>) {
    let mut rest = message.trim();
    let mut model_kind: Option<String> = None;
    loop {
        if let Some(stripped) = rest.strip_prefix("model: ") {
            rest = stripped.trim_start();
            continue;
        }
        if let Some(after_model) = rest.strip_prefix("model ")
            && let Some((kind, after_colon)) = after_model.split_once(": ")
            && !kind.is_empty()
            && kind
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            if model_kind.is_none() {
                model_kind = Some(kind.to_ascii_lowercase());
            }
            rest = after_colon.trim_start();
            continue;
        }
        break;
    }
    if let Some(after) = rest.strip_prefix("HTTP ")
        && let Some((status, reason)) = after.split_once(": ")
        && !status.is_empty()
        && status.chars().all(|c| c.is_ascii_digit())
    {
        let code = format!("HTTP {status}");
        let prefix = format!("{code}: ");
        let mut clean = reason.trim_start();
        while let Some(stripped) = clean.strip_prefix(&prefix) {
            clean = stripped.trim_start();
        }
        return (code, clean.to_owned(), model_kind);
    }
    (String::new(), rest.to_owned(), model_kind)
}

/// Returns whether an error recovery card should offer `Retry` as its primary blue action.
fn is_retryable_error(code: &str, reason: &str, model_kind: Option<&str>) -> bool {
    let lower = reason.to_ascii_lowercase();
    if code == "HTTP 503" {
        const NON_RETRYABLE_503: &[&str] = &[
            "insufficient host memory",
            "insufficient idle headroom",
            "cannot fit alongside pinned",
            "could not unload",
            "failed to unload",
            "estimate is unavailable",
            "device coordinator is unavailable",
            "no text model is loaded",
            "failed to inspect checkpoint",
            "disappeared from disk",
            "memory projection",
            "exceeds configured",
            "exceeds the configured",
        ];
        return !NON_RETRYABLE_503.iter().any(|needle| lower.contains(needle));
    }
    if matches!(code, "HTTP 408" | "HTTP 429" | "HTTP 502" | "HTTP 504") {
        return true;
    }
    if code.starts_with("HTTP ") {
        return false;
    }
    if matches!(model_kind, Some("rate_limit" | "network" | "timeout")) {
        return true;
    }
    lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("connection")
        || lower.contains("network")
        || lower.contains("temporarily unavailable")
        || lower.contains("overloaded")
        || lower.contains("try again")
}

fn empty_reply_notice(finish_reason: &str, had_reasoning: bool) -> (String, String) {
    let reason = match finish_reason {
        "length" if had_reasoning => {
            "The model hit the output limit during reasoning and produced no reply."
        }
        "length" => "The model hit the output limit and produced no reply.",
        "content_filter" => "The model stopped due to a content filter and produced no reply.",
        _ if had_reasoning => "The model ended after reasoning without a reply or tool call.",
        _ => "The model ended without a reply or tool call.",
    };
    (finish_reason.to_owned(), reason.to_owned())
}

fn push_empty_reply_notice(
    turn: &mut StreamTurn,
    finish_reason: &str,
    had_reasoning: bool,
    created_ms: i64,
) {
    let (code, reason) = empty_reply_notice(finish_reason, had_reasoning);
    turn.is_error = true;
    turn.blocks.push(TurnBlock::Card(StreamCard::ErrorRecovery {
        reason,
        code,
        has_image: !turn.attachments.is_empty(),
        retryable: false,
    }));
    note_end(turn, created_ms);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_tool_summary_prefers_pattern_and_shows_nondefault_path() {
        let args = serde_json::json!({"pattern": "needle", "path": "src"});
        assert_eq!(tool_summary("search", &serde_json::json!({"path": "generic"}), Some(&args)), "needle in src");
        let args = serde_json::json!({"pattern": "*.rs", "path": "."});
        assert_eq!(tool_summary("search", &serde_json::Value::Null, Some(&args)), "*.rs");
    }

    #[test]
    fn start_member_summarizes_batch_names_or_a_plain_fallback() {
        for (args, expected) in [
            (serde_json::json!({"members": [{"name": " north ", "brief": "One"}, {"name": "south", "brief": "Two"}]}), "north, south"),
            (serde_json::json!({"members": [{"name": " "}, {"brief": "\n# **Check the logs**\nDetails"}]}), "Check the logs"),
            (serde_json::json!({"members": [{}, {"brief": " "}]}), "2 members"),
            (serde_json::json!({"members": [{}]}), "1 member"),
            (serde_json::json!({"name": "north", "brief": "One"}), "north"),
        ] {
            let summary = tool_summary("start_member", &serde_json::Value::Null, Some(&args));
            assert_eq!(summary, expected);
            assert!(!summary.contains('{'));
        }
    }

    #[test]
    fn turn_rates_weight_calls_by_tokens_and_fall_back_to_the_last_rate() {
        let mut timing = TurnTiming::default();
        // Two calls with tokens and time but no rate: 3000 prefill tokens in 2 s, then 1000 in
        // 1 s. Decode skips each call's first token: 99 in 2 s, then 299 in 6 s.
        timing.note(1, Some(&serde_json::json!({
            "ttft_ms": 800, "prefill_tokens": 3000, "prefill_ms": 2000, "decode_tokens": 100, "decode_ms": 2000
        })));
        timing.note(1, Some(&serde_json::json!({
            "prefill_tokens": 1000, "prefill_ms": 1000, "decode_tokens": 300, "decode_ms": 6000
        })));
        // Calls that report rates only keep the last one.
        timing.note(2, Some(&serde_json::json!({"prefill_tok_s": 1500.0, "tok_s": 40.0})));
        timing.note(2, Some(&serde_json::json!({"decode_tok_s": 47.3})));
        // One call with an authoritative rate shows exactly that rate.
        timing.note(3, Some(&serde_json::json!({
            "prefill_tokens": 4096, "prefill_ms": 300, "prefill_tok_s": 12800.0,
            "decode_tokens": 1024, "decode_ms": 9000, "decode_tok_s": 100.0
        })));
        // A one token reply measures no rate.
        timing.note(4, Some(&serde_json::json!({"prefill_tokens": 1, "prefill_ms": 1, "decode_tokens": 1, "decode_ms": 1})));

        let first = timing.receipt(1, Some(12_400), Some(94), None).unwrap_or_default();
        assert_eq!(first.prefill_tok_s.map(|r| r.round()), Some(1333.0));
        assert_eq!(first.decode_tok_s.map(|r| (r * 100.0).round() / 100.0), Some(49.75));
        assert_eq!(
            first.items(false),
            ["12.4s", "prefill 1.3k tok/s", "decode 49.8 tok/s", "cached 94%"].map(str::to_owned)
        );

        let second = timing.receipt(2, None, Some(0), None).unwrap_or_default();
        assert_eq!((second.prefill_tok_s, second.decode_tok_s), (Some(1500.0), Some(47.3)));
        assert_eq!(second.items(false), ["prefill 1.5k tok/s", "decode 47.3 tok/s"].map(str::to_owned));

        let third = timing.receipt(3, None, None, None).unwrap_or_default();
        assert_eq!(third.prefill_tok_s.map(|r| r.round()), Some(12800.0));
        assert_eq!(third.decode_tok_s.map(|r| r.round()), Some(100.0));

        let one = timing.receipt(4, None, None, None);
        assert_eq!(one.as_ref().map(|r| (r.prefill_tok_s, r.decode_tok_s)), None, "{one:?}");

        assert_eq!(timing.receipt(5, None, None, None), None, "a turn without figures has no line");
    }

    #[test]
    fn empty_assistant_with_finish_reason_renders_recovery_card_only_on_empty_terminal_step() {
        use vf_harness_proto::events::{ServerEvent, ServerEventEnvelope};
        use vf_harness_proto::tree::{Branch, Node, SessionMeta};

        let make_node = |id: i64, parent_id: Option<i64>, kind: NodeKind, body: &str, meta: Option<serde_json::Value>| Node {
            id,
            session_uid: "s1".to_owned(),
            parent_id,
            gen_id: Some(1),
            kind,
            call_node_id: None,
            call_id: None,
            body: body.to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta,
            blobs: Vec::new(),
            created_ms: id * 1000,
        };
        let state_with = |nodes: Vec<Node>, phase: RunPhase| {
            let mut state = ClientState::new(false);
            state.session = Some(SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Sample".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            });
            state.branches.insert(
                "main".to_owned(),
                Branch {
                    session_uid: "s1".to_owned(),
                    id: "main".to_owned(),
                    name: "main".to_owned(),
                    head_node_id: None,
                    rev: 0,
                    updated_ms: 1,
                },
            );
            for node in nodes {
                state.apply_server_event(ServerEventEnvelope {
                    seq: state.last_seq + 1,
                    event: ServerEvent::NodeCommitted {
                        session_uid: "s1".to_owned(),
                        branch_id: "main".to_owned(),
                        node,
                    },
                });
            }
            state.apply_server_event(ServerEventEnvelope {
                seq: state.last_seq + 1,
                event: ServerEvent::RunState {
                    session_uid: "s1".to_owned(),
                    branch_id: "main".to_owned(),
                    run_id: 1,
                    epoch: 1,
                    phase,
                    turn_key: None,
                    resume_turn_key: None,
                },
            });
            state
        };

        for (finish_reason, with_reasoning, expected_reason) in [
            ("stop", true, "The model ended after reasoning without a reply or tool call."),
            ("length", true, "The model hit the output limit during reasoning and produced no reply."),
            ("content_filter", true, "The model stopped due to a content filter and produced no reply."),
            ("unknown", true, "The model ended after reasoning without a reply or tool call."),
            ("stop", false, "The model ended without a reply or tool call."),
            ("length", false, "The model hit the output limit and produced no reply."),
        ] {
            let mut nodes = vec![make_node(1, None, NodeKind::User, "Plan this", None)];
            let mut parent = Some(1);
            if with_reasoning {
                nodes.push(make_node(2, parent, NodeKind::Reasoning, "long thought", None));
                parent = Some(2);
            }
            nodes.push(make_node(
                3,
                parent,
                NodeKind::Assistant,
                "",
                Some(serde_json::json!({"finish_reason": finish_reason})),
            ));
            let turns = build_stream_turns(&state_with(nodes, RunPhase::Done), 0);
            assert_eq!(turns.len(), 1);
            assert!(turns[0].is_error, "finish_reason={finish_reason}");
            assert!(matches!(
                turns[0].blocks.last(),
                Some(TurnBlock::Card(StreamCard::ErrorRecovery { reason, code, .. }))
                    if reason == expected_reason && code == finish_reason
            ), "unexpected blocks for {finish_reason}: {:?}", turns[0].blocks);
        }

        // Active non-summary runs suppress the card until settled, while reload and background summary still show it.
        for phase in [RunPhase::Running, RunPhase::Parked] {
            let phase_nodes = vec![
                make_node(1, None, NodeKind::User, "Plan this", None),
                make_node(2, Some(1), NodeKind::Reasoning, "thinking", None),
                make_node(3, Some(2), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
            ];
            let phase_turns = build_stream_turns(&state_with(phase_nodes, phase), 0);
            assert!(!phase_turns[0].is_error, "phase={phase:?}");
            assert!(
                !phase_turns[0].blocks.iter().any(|b| matches!(b, TurnBlock::Card(StreamCard::ErrorRecovery { .. }))),
                "unexpected error card for phase={phase:?}"
            );
        }

        let mut reloaded_state = state_with(
            vec![
                make_node(1, None, NodeKind::User, "Plan this", None),
                make_node(2, Some(1), NodeKind::Reasoning, "thinking", None),
                make_node(3, Some(2), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
            ],
            RunPhase::Done,
        );
        reloaded_state.active_runs.clear();
        let reloaded_turns = build_stream_turns(&reloaded_state, 0);
        assert!(reloaded_turns[0].is_error);

        let mut summary_state = state_with(
            vec![
                make_node(1, None, NodeKind::User, "Plan this", None),
                make_node(2, Some(1), NodeKind::Reasoning, "thinking", None),
                make_node(3, Some(2), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
            ],
            RunPhase::Running,
        );
        summary_state.remember_run_turn_key(1, crate::state::BRANCH_SUMMARY_TURN_KEY.to_owned());
        let summary_turns = build_stream_turns(&summary_state, 0);
        assert!(summary_turns[0].is_error);

        // Ready-to-implement plan followed by silent stop is normal, while length and content_filter still warn.
        let plan_meta = serde_json::json!({
            "tool": "update_plan",
            "plan": {
                "title": "Plan",
                "summary": "Ready",
                "items": [{"id": "1", "title": "Step 1", "status": "pending"}],
                "branch_id": "main",
                "ready_to_implement": true,
                "updated_node_id": 2
            }
        });
        for (finish_reason, expect_error) in [("stop", false), ("length", true), ("content_filter", true)] {
            let plan_nodes = vec![
                make_node(1, None, NodeKind::User, "Make a plan", None),
                make_node(2, Some(1), NodeKind::ToolResult, "ok", Some(plan_meta.clone())),
                make_node(3, Some(2), NodeKind::Reasoning, "done", None),
                make_node(4, Some(3), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": finish_reason}))),
            ];
            let plan_turns = build_stream_turns(&state_with(plan_nodes, RunPhase::Done), 0);
            assert_eq!(plan_turns[0].is_error, expect_error, "plan finish_reason={finish_reason}");
            assert_eq!(
                plan_turns[0].blocks.iter().any(|b| matches!(b, TurnBlock::Card(StreamCard::ErrorRecovery { .. }))),
                expect_error,
                "plan finish_reason={finish_reason}"
            );
        }

        // In-turn compaction and non-turn-start Inject/System clear pending empty_finish.
        let in_turn_compaction_nodes = vec![
            make_node(1, None, NodeKind::User, "Continue", None),
            make_node(2, Some(1), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
            make_node(3, Some(2), NodeKind::Compaction, "summary", Some(serde_json::json!({"before": 100, "after": 20}))),
            make_node(4, Some(3), NodeKind::Reasoning, "after compaction", None),
        ];
        let in_turn_compaction = build_stream_turns(&state_with(in_turn_compaction_nodes, RunPhase::Done), 0);
        assert!(!in_turn_compaction[0].is_error);

        for kind in [NodeKind::Inject, NodeKind::System] {
            let trailing_nodes = vec![
                make_node(1, None, NodeKind::User, "Continue", None),
                make_node(2, Some(1), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
                make_node(3, Some(2), kind, "system note", None),
            ];
            let trailing_turns = build_stream_turns(&state_with(trailing_nodes, RunPhase::Done), 0);
            assert!(!trailing_turns[0].is_error, "kind={kind:?}");
        }

        // Cross-User and standalone Compaction flush empty_finish onto the previous turn, while steered User does not.
        let cross_user_nodes = vec![
            make_node(1, None, NodeKind::User, "First", None),
            make_node(2, Some(1), NodeKind::Reasoning, "thought", None),
            make_node(3, Some(2), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
            make_node(4, Some(3), NodeKind::User, "Second", None),
            make_node(5, Some(4), NodeKind::Assistant, "Answered", Some(serde_json::json!({"finish_reason": "stop"}))),
        ];
        let cross_user = build_stream_turns(&state_with(cross_user_nodes, RunPhase::Done), 0);
        assert_eq!(cross_user.len(), 2);
        assert!(cross_user[0].is_error);
        assert!(!cross_user[1].is_error);

        let steered_user_nodes = vec![
            make_node(1, None, NodeKind::User, "First", None),
            make_node(2, Some(1), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
            make_node(3, Some(2), NodeKind::User, "Steer", Some(serde_json::json!({"steered": true}))),
            make_node(4, Some(3), NodeKind::Assistant, "Answered", Some(serde_json::json!({"finish_reason": "stop"}))),
        ];
        let steered_user = build_stream_turns(&state_with(steered_user_nodes, RunPhase::Done), 0);
        assert_eq!(steered_user.len(), 2);
        assert!(!steered_user[0].is_error);
        assert!(!steered_user[1].is_error);

        // Title/summary-only ready plans without items allow silent stop while length still warns.
        let summary_only_plan_meta = serde_json::json!({
            "tool": "update_plan",
            "plan": {
                "title": "Plan",
                "summary": "Ready without items",
                "items": [],
                "branch_id": "main",
                "ready_to_implement": true,
                "updated_node_id": 2
            }
        });
        for (finish_reason, expect_error) in [("stop", false), ("length", true)] {
            let summary_plan_nodes = vec![
                make_node(1, None, NodeKind::User, "Make a plan", None),
                make_node(2, Some(1), NodeKind::ToolResult, "ok", Some(summary_only_plan_meta.clone())),
                make_node(3, Some(2), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": finish_reason}))),
            ];
            let summary_plan_turns = build_stream_turns(&state_with(summary_plan_nodes, RunPhase::Done), 0);
            assert_eq!(summary_plan_turns[0].is_error, expect_error, "summary-only plan finish_reason={finish_reason}");
        }

        // Empty plans with ready_to_implement true or false do not swallow an empty stop.
        for ready in [false, true] {
            let cleared_plan_meta = serde_json::json!({
                "tool": "update_plan",
                "plan": {
                    "items": [],
                    "branch_id": "main",
                    "ready_to_implement": ready,
                    "updated_node_id": 3
                }
            });
            let cleared_plan_nodes = vec![
                make_node(1, None, NodeKind::User, "Make a plan", None),
                make_node(2, Some(1), NodeKind::ToolResult, "ok", Some(plan_meta.clone())),
                make_node(3, Some(2), NodeKind::ToolResult, "cleared", Some(cleared_plan_meta)),
                make_node(4, Some(3), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
            ];
            let cleared_plan_turns = build_stream_turns(&state_with(cleared_plan_nodes, RunPhase::Done), 0);
            assert!(cleared_plan_turns[0].is_error, "empty plan ready={ready}");
        }

        let standalone_compaction_nodes = vec![
            make_node(1, None, NodeKind::User, "First", None),
            make_node(2, Some(1), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "length"}))),
            make_node(3, Some(2), NodeKind::Compaction, "handoff", Some(serde_json::json!({"before": 100, "after": 20}))),
        ];
        let standalone_compaction = build_stream_turns(&state_with(standalone_compaction_nodes, RunPhase::Done), 0);
        assert_eq!(standalone_compaction.len(), 2);
        assert!(standalone_compaction[0].is_error);

        // run_failures takes precedence over empty_finish without duplicating ErrorRecovery cards.
        let mut failed_state = state_with(
            vec![
                make_node(1, None, NodeKind::User, "First", None),
                make_node(2, Some(1), NodeKind::Assistant, "", Some(serde_json::json!({"finish_reason": "stop"}))),
            ],
            RunPhase::Failed,
        );
        failed_state.run_failures.insert("main".to_owned(), (1, "model: HTTP 500: upstream error".to_owned()));
        let failed_turns = build_stream_turns(&failed_state, 0);
        let cards: Vec<_> = failed_turns[0].blocks.iter().filter(|b| matches!(b, TurnBlock::Card(StreamCard::ErrorRecovery { .. }))).collect();
        assert_eq!(cards.len(), 1);
        assert!(matches!(
            cards[0],
            TurnBlock::Card(StreamCard::ErrorRecovery { code, reason, .. })
                if code == "HTTP 500" && reason == "upstream error"
        ));

        // Normal non-empty reply with finish_reason="length" renders prose without an error card.
        let partial_nodes = vec![
            make_node(1, None, NodeKind::User, "Plan this", None),
            make_node(2, Some(1), NodeKind::Assistant, "Partial answer", Some(serde_json::json!({"finish_reason": "length"}))),
        ];
        let partial_turns = build_stream_turns(&state_with(partial_nodes, RunPhase::Done), 0);
        assert!(!partial_turns[0].is_error);
        assert!(matches!(partial_turns[0].blocks.as_slice(), [TurnBlock::Prose(text)] if text == "Partial answer"));

        // Whitespace-only assistant followed by a tool call must not render an error card.
        let tool_nodes = vec![
            make_node(1, None, NodeKind::User, "Plan this", None),
            make_node(2, Some(1), NodeKind::Assistant, "   ", Some(serde_json::json!({"finish_reason": "tool_calls"}))),
            make_node(3, Some(2), NodeKind::ToolCall, "{}", Some(serde_json::json!({"tool": "read"}))),
        ];
        let tool_turns = build_stream_turns(&state_with(tool_nodes, RunPhase::Done), 0);
        assert!(!tool_turns[0].is_error);
        assert!(!tool_turns[0].blocks.iter().any(|b| matches!(b, TurnBlock::Card(StreamCard::ErrorRecovery { .. }))));
    }

    #[test]
    fn solo_session_send_inject_projects_clean_source_line_without_xml_envelope() {
        let mut state = ClientState::default();
        state.session = Some(vf_harness_proto::tree::SessionMeta {
            uid: "s-target".to_owned(),
            workspace_root: "/tmp/ws".to_owned(),
            title: "Target".to_owned(),
            active_branch: "main".to_owned(),
            archived: false,
            created_ms: 0,
        });
        state.branches.insert(
            "main".to_owned(),
            vf_harness_proto::tree::Branch {
                id: "main".to_owned(),
                session_uid: "s-target".to_owned(),
                name: "main".to_owned(),
                head_node_id: Some(2),
                rev: 1,
                updated_ms: 0,
            },
        );
        state.nodes.insert(
            1,
            vf_harness_proto::tree::Node {
                id: 1,
                session_uid: "s-target".to_owned(),
                parent_id: None,
                gen_id: None,
                kind: NodeKind::Inject,
                call_node_id: None,
                call_id: None,
                body: "<session-message from=\"s-alpha\" title=\"Alpha\" hop=\"1\">\nCheck deploy logs\nLine 2\n</session-message>".to_owned(),
                body_bytes: None,
                body_truncated: false,
                meta: Some(serde_json::json!({
                    "from_session": "s-alpha",
                    "from_title": "Alpha",
                    "hop": 1,
                    "message": "Check deploy logs\nLine 2",
                })),
                blobs: Vec::new(),
                created_ms: 10,
            },
        );
        state.nodes.insert(
            2,
            vf_harness_proto::tree::Node {
                id: 2,
                session_uid: "s-target".to_owned(),
                parent_id: Some(1),
                gen_id: None,
                kind: NodeKind::Assistant,
                call_node_id: None,
                call_id: None,
                body: "Logs are clean.".to_owned(),
                body_bytes: None,
                body_truncated: false,
                meta: None,
                blobs: Vec::new(),
                created_ms: 20,
            },
        );
        let turns = build_stream_turns(&state, 0);
        assert_eq!(turns.len(), 1);
        assert!(!turns[0].hide_prompt);
        let msg = turns[0].session_message.as_ref().expect("session_message meta");
        assert_eq!(msg.from_title, "Alpha");
        assert_eq!(msg.message, "Check deploy logs\nLine 2");
        assert_eq!(turns[0].prompt, "From Alpha  Check deploy logs");
        assert!(!turns[0].prompt.contains("<session-message"));
        assert!(!crate::stream::turn_markdown(&turns[0]).contains("<session-message"));
        assert!(matches!(turns[0].blocks.as_slice(), [TurnBlock::Prose(p)] if p == "Logs are clean."));
    }

    #[test]
    fn split_error_code_deduplicates_prefix_and_classifies_retryable() {
        let (code, reason, kind) = split_error_message("model: HTTP 503: HTTP 503: Request timed out waiting in queue (os 3371 MiB)");
        assert_eq!(code, "HTTP 503");
        assert_eq!(reason, "Request timed out waiting in queue (os 3371 MiB)");
        assert!(is_retryable_error(&code, &reason, kind.as_deref()));
        assert!(is_retryable_error("HTTP 429", "Too many requests", None));
        assert!(is_retryable_error("", "Connection reset by peer", None));
        assert!(!is_retryable_error("HTTP 501", "Model does not support images", None));
        assert!(!is_retryable_error("HTTP 400", "Invalid parameter", None));
    }

    #[test]
    fn team_member_view_projects_incoming_mail_and_outgoing_send_blocks() {
        use vf_harness_proto::tree::{Branch, Node, SessionMeta};
        let mut state = ClientState::new(false);
        state.session = Some(SessionMeta {
            uid: "s-worker".to_owned(),
            workspace_root: "/repo".to_owned(),
            title: "Worker".to_owned(),
            active_branch: "main".to_owned(),
            created_ms: 1,
            archived: false,
        });
        state.branches.insert("main".to_owned(), Branch {
            session_uid: "s-worker".to_owned(),
            id: "main".to_owned(),
            name: "main".to_owned(),
            head_node_id: Some(4),
            rev: 1,
            updated_ms: 40,
        });
        let mk = |id, parent_id, kind, call_node_id, body: &str, meta| Node {
            id,
            session_uid: "s-worker".to_owned(),
            parent_id,
            gen_id: Some(1),
            kind,
            call_node_id,
            call_id: None,
            body: body.to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta,
            blobs: Vec::new(),
            created_ms: id * 10,
        };
        state.nodes.insert(1, mk(1, None, NodeKind::Inject, None,
            "Message #4 from Lead (s-lead):\nCheck the parser tests.",
            Some(serde_json::json!({"message": 4, "from": "s-lead"}))));
        state.nodes.insert(2, mk(2, Some(1), NodeKind::ToolCall, None, "",
            Some(serde_json::json!({"tool": "send", "args": {"to": ["s-lead", "s-rev"], "body": "All tests pass."}}))));
        state.nodes.insert(3, mk(3, Some(2), NodeKind::ToolResult, Some(2), "Mailbox closed",
            Some(serde_json::json!({"tool": "send", "is_error": true}))));
        state.nodes.insert(4, mk(4, Some(3), NodeKind::Inject, None,
            "[System: member reviewer ended run (failed: HTTP 503) without replying to message #4]",
            Some(serde_json::json!({"message": 5, "from": "system"}))));

        let labels = BTreeMap::from([
            ("s-lead".to_owned(), "Lead".to_owned()),
            ("s-rev".to_owned(), "Reviewer".to_owned()),
        ]);
        let open = BTreeSet::new();
        let turns = build_stream_turns_with_options(
            &state,
            0,
            &StreamBuildOptions::team_member(&open, Some(&labels)),
        );
        assert_eq!(turns.len(), 2);
        assert!(!turns[0].hide_prompt);
        let tm0 = turns[0].team_message().expect("incoming team message");
        assert_eq!(tm0.from, "s-lead");
        assert_eq!(tm0.from_label, "Lead");
        assert_eq!(tm0.peek_uid.as_deref(), Some("s-lead"));
        assert!(!tm0.is_system);
        assert_eq!(tm0.body, "Check the parser tests.");
        assert!(matches!(
            turns[0].blocks.as_slice(),
            [TurnBlock::TeamSend { call_node_id: 2, to_label, to_peek_uid: None, body, failed_reason: Some(reason), .. }]
                if to_label == "Lead, Reviewer" && body == "All tests pass." && reason == "Mailbox closed"
        ));
        let tm1 = turns[1].team_message().expect("system team message");
        assert!(tm1.is_system);
        assert_eq!(tm1.from_label, "System");
        assert_eq!(tm1.peek_uid, None);
        assert_eq!(tm1.body, "member reviewer ended run (failed: HTTP 503) without replying to message #4");
    }

    #[test]
    fn error_classification_strips_model_kind_and_distinguishes_503_admission_failures() {
        let (code, reason, kind) = split_error_message("model rate_limit: HTTP 429: Slow down");
        assert_eq!(code, "HTTP 429");
        assert_eq!(reason, "Slow down");
        assert_eq!(kind.as_deref(), Some("rate_limit"));
        assert!(is_retryable_error(&code, &reason, kind.as_deref()));

        let (code, reason, kind) = split_error_message("model network: connection reset");
        assert_eq!(code, "");
        assert_eq!(reason, "connection reset");
        assert_eq!(kind.as_deref(), Some("network"));
        assert!(is_retryable_error(&code, &reason, kind.as_deref()));

        for non_retryable in [
            "HTTP 503: Memory estimate is unavailable for model qwen",
            "HTTP 503: The device coordinator is unavailable",
            "HTTP 503: No text model is loaded",
            "HTTP 503: Checkpoint foo disappeared from disk",
            "HTTP 503: Failed to inspect checkpoint bar",
            "HTTP 503: Insufficient host memory after exhausting admission recovery (short wired 0 MiB)",
            "HTTP 503: Model cannot fit alongside pinned models",
            "HTTP 503: Could not unload resident model",
        ] {
            let (code, reason, kind) = split_error_message(non_retryable);
            assert_eq!(code, "HTTP 503");
            assert!(
                !is_retryable_error(&code, &reason, kind.as_deref()),
                "expected non-retryable 503 for: {non_retryable}"
            );
        }

        for retryable in [
            "HTTP 503: Metadata storage is unavailable",
            "HTTP 503: Request timed out waiting in queue (short wired 0 MiB, peak 0 MiB)",
        ] {
            let (code, reason, kind) = split_error_message(retryable);
            assert_eq!(code, "HTTP 503");
            assert!(
                is_retryable_error(&code, &reason, kind.as_deref()),
                "expected retryable 503 for: {retryable}"
            );
        }
    }

    #[test]
    fn team_target_resolution_maps_names_to_uids_and_never_guesses_missing_fields() {
        let labels = BTreeMap::from([
            ("s-lead".to_owned(), "Lead".to_owned()),
            ("s-scout".to_owned(), "Scout".to_owned()),
        ]);
        assert_eq!(
            resolve_team_target("scout", None, Some(&labels), false),
            ("Scout".to_owned(), Some("s-scout".to_owned()))
        );
        assert_eq!(
            resolve_team_target("lead", None, Some(&labels), false),
            ("Lead".to_owned(), Some("s-lead".to_owned()))
        );
        assert_eq!(
            resolve_team_target("unknown-name", None, Some(&labels), false),
            ("unknown-name".to_owned(), None)
        );
        assert_eq!(
            resolve_team_target("everyone", None, Some(&labels), false),
            ("everyone".to_owned(), None)
        );
        assert_eq!(
            resolve_team_target("user", None, Some(&labels), false),
            ("You".to_owned(), None)
        );
    }
}
