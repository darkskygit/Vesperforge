use std::collections::BTreeSet;

use vf_harness_proto::events::RunPhase;
use vf_harness_proto::tree::NodeKind;

use crate::app::sessions::SessionListView;
use crate::app::team::TeamState;
use crate::composer::{BUILTIN_SLASH_COMMANDS, ProjectSlashCommand};
use crate::inspector::{ChangedFileSummary, DetailSection, DiffPreviewLine, MemberPeekData};
use crate::launchpad::{LaunchpadModelItem, ModelResidency, StarterAction};
use crate::palette::{PaletteGroup, PaletteItem};
use crate::pulse::{PulseState, TelemetryTracker};
use crate::rail::short_session_title;
use crate::state::{CacheProbeStatus, ClientState, ExecOverlay, SessionStatus};
use crate::stream::{
    BentoAgentCard, ChangedFile, StreamAttachment, StreamCard, StreamTurn, ToolStatus, ToolStep,
    TurnBlock,
};
use crate::tokens::format_relative_time;
use crate::topbar::TopbarChanges;

fn exec_command_str(exec: &ExecOverlay) -> Option<String> {
    if let Some(cmd) = exec
        .ui_details
        .get("command")
        .or_else(|| exec.ui_details.get("cmd"))
        .and_then(|v| v.as_str())
    {
        return Some(cmd.to_owned());
    }
    if matches!(exec.tool_name.as_str(), "bash" | "shell" | "run_command") {
        return Some(exec.tool_name.clone());
    }
    None
}

fn exec_changed_path(exec: &ExecOverlay) -> Option<String> {
    exec.ui_details
        .get("path")
        .or_else(|| exec.ui_details.get("file"))
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
}

/// Projects `ClientState` + `TelemetryTracker` into the `PulseState` for the Command Deck.
pub fn build_pulse_state(
    state: &ClientState,
    team: Option<&TeamState>,
    telemetry: &TelemetryTracker,
    now_ms: u64,
) -> PulseState {
    if let Some(t) = team {
        let running = t
            .snapshot
            .members
            .iter()
            .filter(|m| m.run.as_ref().is_some_and(|r| r.status == "running"))
            .count();
        if running > 0 {
            let total_tok: u64 = t
                .snapshot
                .members
                .iter()
                .filter_map(|m| m.context_used)
                .sum();
            let elapsed_s = telemetry
                .run_started_ms
                .map_or(0, |s| (now_ms.saturating_sub(s) / 1000) as u32);
            return PulseState::TeamRunning {
                running_count: running,
                tok_s: telemetry.tok_per_sec(now_ms),
                sparkline: telemetry.sparkline.clone(),
                lanes_active: running,
                lanes_total: t.snapshot.members.len().max(1),
                total_tok_k: (total_tok as f32) / 1000.0,
                elapsed_s,
            };
        }
    }

    let Some(bid) = state.active_branch_id() else {
        return PulseState::Idle;
    };
    let Some(run) = state.active_runs.get(bid) else {
        return PulseState::Idle;
    };

    if run.phase != RunPhase::Running {
        return PulseState::Idle;
    }

    let elapsed_s = ((now_ms.saturating_sub(run.started_ms.max(0) as u64)) as f32 / 1000.0).max(0.1);
    if let Some(prog) = run.progress.as_ref() {
        match prog.stage {
            vf_harness_proto::events::RunProgressStage::LoadingWeights => {
                let pct = prog.percent.unwrap_or_else(|| {
                    match (prog.completed, prog.total) {
                        (Some(c), Some(t)) if t > 0 => ((c as f32 / t as f32) * 100.0).clamp(0.0, 100.0),
                        _ => 0.0,
                    }
                });
                return PulseState::LoadingWeights {
                    percent: pct.clamp(0.0, 100.0),
                    elapsed_s,
                };
            }
            vf_harness_proto::events::RunProgressStage::Prefilling => {
                let completed_k = prog.completed.map_or(0.0, |c| c as f32 / 1000.0);
                let total_k = prog.total.map_or(0.0, |t| t as f32 / 1000.0);
                return PulseState::Prefilling {
                    completed_k,
                    total_k,
                    kv_percent: telemetry.kv_percent,
                    elapsed_s,
                };
            }
            vf_harness_proto::events::RunProgressStage::Decoding => {
                return PulseState::Decoding {
                    tok_s: telemetry.tok_per_sec(now_ms),
                    sparkline: telemetry.sparkline.clone(),
                    kv_percent: telemetry.kv_percent,
                    prefill_k: telemetry.prefill_k,
                    elapsed_s,
                };
            }
            vf_harness_proto::events::RunProgressStage::RunningTool => {
                let cmd = prog.detail.clone().unwrap_or_else(|| {
                    state
                        .execs
                        .values()
                        .rev()
                        .find_map(exec_command_str)
                        .unwrap_or_else(|| "tool".to_owned())
                });
                return PulseState::RunningTool {
                    command: cmd,
                    elapsed_s,
                };
            }
        }
    }

    if run.active_tool_count > 0 {
        let cmd = state
            .execs
            .values()
            .rev()
            .find_map(exec_command_str)
            .unwrap_or_else(|| "tool".to_owned());
        return PulseState::RunningTool {
            command: cmd,
            elapsed_s,
        };
    }

    if !run.streaming_text.is_empty() || !run.streaming_reasoning.is_empty() {
        return PulseState::Decoding {
            tok_s: telemetry.tok_per_sec(now_ms),
            sparkline: telemetry.sparkline.clone(),
            kv_percent: telemetry.kv_percent,
            prefill_k: telemetry.prefill_k,
            elapsed_s,
        };
    }

    PulseState::Prefilling {
        completed_k: 0.0,
        total_k: 0.0,
        kv_percent: telemetry.kv_percent,
        elapsed_s,
    }
}

/// Projects `ClientState` active branch nodes into 2026 `StreamTurn`s. Each turn keeps its
/// reasoning, text and tool calls in path order, so a reply reads the way the run went.
pub fn build_stream_turns(state: &ClientState, now_ms: u64) -> Vec<StreamTurn> {
    let nodes = state.active_branch_path();
    let active_bid = state.active_branch_id().unwrap_or("main");
    let active_run = state.active_runs.get(active_bid);
    let is_running = active_run.is_some_and(|r| r.phase == RunPhase::Running);

    let mut turns: Vec<StreamTurn> = Vec::new();
    let mut current: Option<StreamTurn> = None;

    for node in &nodes {
        match node.kind {
            NodeKind::User => {
                if let Some(prev) = current.take() {
                    turns.push(prev);
                }
                let (sib_idx, sibs) = state
                    .inline_fork_info(node.id)
                    .map_or((1, 1), |(pos, total, _)| (pos.max(1), total.max(1)));
                let attachments = node
                    .blobs
                    .iter()
                    .map(|b| StreamAttachment {
                        name: b.slot.clone(),
                        dims: b
                            .image_size
                            .map_or_else(String::new, |[w, h]| format!("{w}×{h}")),
                    })
                    .collect();
                current = Some(StreamTurn {
                    node_id: node.id,
                    is_fork: sibs > 1,
                    is_live: false,
                    is_error: false,
                    is_approval: false,
                    recipient: None,
                    picked_up: false,
                    prompt: node.body.clone(),
                    attachments,
                    sibling_idx: sib_idx,
                    sibling_total: sibs,
                    blocks: Vec::new(),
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
                    let block = tool_block(state, node);
                    if matches!(block, TurnBlock::Card(StreamCard::Approval { .. })) {
                        turn.is_approval = true;
                    }
                    turn.blocks.push(block);
                    note_end(turn, node.created_ms);
                }
            }
            NodeKind::ToolResult => {
                if let Some(turn) = current.as_mut() {
                    note_end(turn, node.created_ms);
                }
            }
            NodeKind::Assistant => {
                if let Some(turn) = current.as_mut() {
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

    turns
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
fn push_thought(blocks: &mut Vec<TurnBlock>, node_id: i64, duration_ms: Option<u64>, body: &str, live: bool) {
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

/// Lines a file edit removes and adds, from its old and new text.
fn edit_counts(exec: &ExecOverlay) -> (usize, usize) {
    let lines = |key: &str| {
        exec.ui_details
            .get(key)
            .and_then(serde_json::Value::as_str)
            .map_or(0, |text| text.lines().count())
    };
    match exec.tool_name.as_str() {
        "write" => (lines("after").max(lines("content")), 0),
        _ => (lines("after").max(lines("new")), lines("before").max(lines("old"))),
    }
}

fn tool_summary(details: &serde_json::Value, args: Option<&serde_json::Value>) -> String {
    let pick = |v: &serde_json::Value| -> Option<String> {
        for key in ["path", "title", "query", "command", "message", "name", "pattern", "url"] {
            if let Some(s) = v.get(key).and_then(serde_json::Value::as_str).filter(|s| !s.is_empty()) {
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
        });
    };
    if let Some(approval) = &exec.pending_approval {
        // A call of this branch is the agent's own. Only a call from another branch is a subtask's.
        let active = state.active_branch_id().unwrap_or("main");
        let who = exec
            .approval_source
            .as_ref()
            .filter(|s| s.addr.branch != active)
            .map_or_else(|| exec.tool_name.clone(), |s| format!("subtask {}", s.addr.branch));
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
        });
    }
    let failed = exec.is_error
        || exec.sandbox_failure.is_some()
        || exec.denial_reason.is_some()
        || matches!(exec.record.status, ExecStatus::Failed | ExecStatus::Denied);
    let done = failed || matches!(exec.record.status, ExecStatus::Done | ExecStatus::Unknown);
    let edits_file = matches!(exec.tool_name.as_str(), "edit" | "write");
    let changed = (edits_file && !failed)
        .then(|| exec_changed_path(exec))
        .flatten()
        .map(|path| {
            let (added, removed) = edit_counts(exec);
            ChangedFile { path, added, removed }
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

/// Computes `TopbarChanges` and `Vec<ChangedFileSummary>` from `ClientState` exec ledger.
pub fn build_changes(state: &ClientState) -> (TopbarChanges, Vec<ChangedFileSummary>) {
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    // Only calls that wrote a file change it. A read names a path too.
    for exec in state.execs.values().filter(|e| {
        matches!(e.tool_name.as_str(), "edit" | "write")
            && !e.is_error
            && e.denial_reason.is_none()
            && !matches!(e.record.status, vf_harness_proto::tree::ExecStatus::Failed | vf_harness_proto::tree::ExecStatus::Denied)
    }) {
        if let Some(path) = exec_changed_path(exec)
            && seen.insert(path.clone())
        {
            let (added, removed) = edit_counts(exec);
            files.push(ChangedFileSummary {
                path,
                status_char: if exec.tool_name == "write" { 'A' } else { 'M' },
                added,
                removed,
                preview_lines: Vec::new(),
            });
        }
    }
    let summary = TopbarChanges {
        files: files.len(),
        added: files.iter().map(|f| f.added).sum(),
        removed: files.iter().map(|f| f.removed).sum(),
    };
    (summary, files)
}

/// Builds Launchpad model residency items strictly from `ClientState`.
pub fn build_launchpad_models(state: &ClientState) -> Vec<LaunchpadModelItem> {
    let selected_id = state
        .model_selection
        .as_ref()
        .map(|s| s.model.as_str())
        .unwrap_or("");
    let hot_from_probe = state
        .context_probe
        .as_ref()
        .is_some_and(|(_, res)| res.status == CacheProbeStatus::Estimated);
    let ctx_win = state.context.as_ref().and_then(|c| c.window);
    state
        .models
        .iter()
        .take(3)
        .map(|m| {
            let is_sel = m.id == selected_id;
            let residency = if is_sel && hot_from_probe {
                ModelResidency::Hot {
                    context_label: ctx_win.map_or_else(String::new, format_ctx_short),
                }
            } else {
                ModelResidency::Cold
            };
            LaunchpadModelItem {
                id: m.id.clone(),
                name: m.id.clone(),
                residency,
                selected: is_sel,
            }
        })
        .collect()
}

/// Builds Launchpad starter chips strictly from real state (no placeholder chips).
pub fn build_launchpad_starters(
    sessions: &SessionListView,
    project_commands: &[ProjectSlashCommand],
    changes_count: usize,
) -> Vec<StarterAction> {
    let mut out = Vec::new();
    if changes_count > 0 {
        out.push(StarterAction::ReviewModified {
            count: changes_count,
        });
    }
    if let Some(recent) = sessions
        .rows
        .iter()
        .find(|r| !r.archived && r.status != SessionStatus::Idle)
        .or_else(|| sessions.rows.iter().find(|r| !r.archived))
    {
        out.push(StarterAction::ResumeSession {
            uid: recent.uid.clone(),
            title: short_session_title(&recent.title, &recent.uid),
        });
    }
    out.push(StarterAction::StartTeam);
    for cmd in project_commands.iter().take(2) {
        out.push(StarterAction::SlashCommand {
            cmd: cmd.label.clone(),
        });
    }
    out
}

/// Builds `PaletteItem`s for `⌘K` Omni-Palette from real state.
pub fn build_palette_items(
    state: &ClientState,
    sessions: &SessionListView,
    project_commands: &[ProjectSlashCommand],
    now_ms: u64,
) -> Vec<PaletteItem> {
    let mut out = Vec::new();
    let selected_id = state
        .model_selection
        .as_ref()
        .map(|s| s.model.as_str())
        .unwrap_or("");
    let hot_from_probe = state
        .context_probe
        .as_ref()
        .is_some_and(|(_, res)| res.status == CacheProbeStatus::Estimated);
    let ctx_win = state.context.as_ref().and_then(|c| c.window);

    for m in &state.models {
        let residency = if m.id == selected_id && hot_from_probe {
            ModelResidency::Hot {
                context_label: ctx_win.map_or_else(String::new, format_ctx_short),
            }
        } else {
            ModelResidency::Cold
        };
        out.push(PaletteItem {
            group: PaletteGroup::Models,
            title: m.id.clone(),
            tag: None,
            residency: Some(residency),
            right_meta: None,
            action: "composer:select_model".to_owned(),
            payload: m.id.clone(),
        });
    }

    for item in BUILTIN_SLASH_COMMANDS {
        out.push(PaletteItem {
            group: PaletteGroup::Commands,
            title: item.command.to_owned(),
            tag: None,
            residency: None,
            right_meta: None,
            action: "palette:slash".to_owned(),
            payload: item.command.to_owned(),
        });
    }
    for cmd in project_commands {
        out.push(PaletteItem {
            group: PaletteGroup::Commands,
            title: cmd.label.clone(),
            tag: None,
            residency: None,
            right_meta: None,
            action: "palette:slash".to_owned(),
            payload: cmd.label.clone(),
        });
    }

    for row in sessions.rows.iter().take(12) {
        out.push(PaletteItem {
            group: PaletteGroup::Sessions,
            title: short_session_title(&row.title, &row.uid),
            tag: None,
            residency: None,
            right_meta: Some(format_relative_time(row.updated_ms, now_ms)),
            action: "sessions:open".to_owned(),
            payload: row.uid.clone(),
        });
    }

    for (bid, b) in &state.branches {
        out.push(PaletteItem {
            group: PaletteGroup::Branches,
            title: b.name.clone(),
            tag: None,
            residency: None,
            right_meta: None,
            action: "branch:checkout".to_owned(),
            payload: bid.clone(),
        });
    }

    out
}

/// Builds Bento agent cards from `TeamState`.
pub fn build_bento_agents(team: &TeamState, peeked_uid: Option<&str>) -> Vec<BentoAgentCard> {
    team.snapshot
        .members
        .iter()
        .map(|m| {
            let running = m.run.as_ref().is_some_and(|r| r.status == "running");
            let needs_approval = team
                .snapshot
                .wait_for
                .iter()
                .any(|w| w.member == m.session && w.kind == "approval");
            let used = m.context_used.unwrap_or(0);
            let win = m.context_window.unwrap_or(1).max(1);
            let eff = m.context_effective.unwrap_or((win * 60) / 100);
            let action_text = if needs_approval {
                "Needs approval".to_owned()
            } else if running {
                "Running".to_owned()
            } else {
                m.status.clone()
            };
            BentoAgentCard {
                session_uid: m.session.clone(),
                name: m.name.clone(),
                is_lead: m.lead,
                running,
                needs_approval,
                action_text,
                action_mono: false,
                context_fraction: (used as f32 / win as f32).clamp(0.0, 1.0),
                handoff_fraction: (eff as f32 / win as f32).clamp(0.1, 0.95),
                tokens_label: format_ctx_short(used),
                added: 0,
                removed: 0,
                selected: peeked_uid == Some(m.session.as_str()),
            }
        })
        .collect()
}

/// Builds `MemberPeekData` for a team member.
pub fn build_member_peek(team: &TeamState, session_uid: &str) -> Option<MemberPeekData> {
    let member = team
        .snapshot
        .members
        .iter()
        .find(|m| m.session == session_uid)?;
    let files: Vec<ChangedFileSummary> = team
        .snapshot
        .changes
        .iter()
        .filter(|c| c.session.as_deref() == Some(session_uid))
        .map(|c| ChangedFileSummary {
            path: c.path.clone(),
            status_char: 'M',
            added: 0,
            removed: 0,
            preview_lines: Vec::new(),
        })
        .collect();
    Some(MemberPeekData {
        name: member.name.clone(),
        badge: "copy".to_owned(),
        session_uid: member.session.clone(),
        read_summary: None,
        read_elapsed: None,
        diff_card: None,
        bash_cmd: None,
        bash_running: member.run.as_ref().is_some_and(|r| r.status == "running"),
        bash_elapsed: None,
        bash_tail: Vec::new(),
        patch_added: 0,
        patch_removed: 0,
        files,
    })
}

fn format_ctx_short(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        format!("{}M", tokens / 1_000_000)
    } else if tokens >= 1_000 {
        format!("{}k", tokens / 1_000)
    } else {
        format!("{tokens}")
    }
}

/// Unused helper keep-alive for DiffPreviewLine import.
#[allow(dead_code)]
fn _keep_diff_preview(_: DiffPreviewLine) {}

fn tokens_label(n: u64) -> String {
    crate::composer::format_tokens(n)
}

/// Builds the session details drawer from the real session state.
pub fn build_session_details(state: &ClientState, workspace: &str) -> Vec<DetailSection> {
    let row = |label: &str, value: String| (label.to_owned(), value);
    let mut out = Vec::new();

    let mut model = Vec::new();
    if let Some(sel) = &state.model_selection {
        model.push(row("Model", sel.model.clone()));
        if !sel.effort.is_empty() {
            model.push(row("Effort", sel.effort.clone()));
        }
    } else if let Some(ctx) = state.context.as_ref().filter(|c| !c.model.is_empty()) {
        model.push(row("Model", ctx.model.clone()));
    }
    if !state.models.is_empty() {
        model.push(row(
            "Available",
            state.models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", "),
        ));
    }
    if let Some(run) = state.active_branch_id().and_then(|b| state.active_runs.get(b)) {
        model.push(row("Run", format!("{:?}", run.phase).to_lowercase()));
    }
    out.push(DetailSection { title: "Model".to_owned(), rows: model });

    let mut context = Vec::new();
    if let Some(ctx) = &state.context {
        match (ctx.used, ctx.window) {
            (Some(used), Some(win)) if win > 0 => context.push(row(
                "Used",
                format!("{} of {} ({}%)", tokens_label(used), tokens_label(win), used * 100 / win),
            )),
            (Some(used), _) => context.push(row("Used", tokens_label(used))),
            _ => {}
        }
        if let Some(eff) = ctx.effective {
            context.push(row("Hand off at", tokens_label(eff)));
        }
    }
    if let Some(u) = &state.usage_detail {
        for (label, value) in [
            ("Input", u.input_tokens),
            ("Output", u.output_tokens),
            ("Cache read", u.cache_read_tokens),
            ("Cache write", u.cache_write_tokens),
        ] {
            if let Some(v) = value {
                context.push(row(label, tokens_label(v)));
            }
        }
    }
    if !context.is_empty() {
        out.push(DetailSection { title: "Context".to_owned(), rows: context });
    }

    let mut ws = Vec::new();
    if !workspace.is_empty() {
        ws.push(row("Workspace", workspace.to_owned()));
    }
    if let Some(p) = &state.permissions {
        ws.push(row(
            "Approval",
            match p.mode {
                crate::state::PermissionMode::Ask => "Ask".to_owned(),
                crate::state::PermissionMode::FullAccess => "Full access".to_owned(),
            },
        ));
        ws.push(row("Sandbox", sandbox_label(p.sandbox).to_owned()));
        ws.push(row("Network", if p.allow_network { "Allowed" } else { "Blocked" }.to_owned()));
    }
    if state.safe_mode {
        ws.push(row("Mode", "Safe mode".to_owned()));
    }
    out.push(DetailSection { title: "Workspace".to_owned(), rows: ws });

    let mut tools: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for exec in state.execs.values() {
        *tools.entry(exec.tool_name.as_str()).or_default() += 1;
    }
    let mut tool_rows: Vec<(String, String)> = tools
        .into_iter()
        .map(|(name, n)| (name.to_owned(), format!("{n} calls")))
        .collect();
    for plugin in state.plugin_registrations.values() {
        tool_rows.push((
            plugin.plugin_id.clone(),
            if plugin.disabled { "Plugin, off" } else { "Plugin" }.to_owned(),
        ));
    }
    if !tool_rows.is_empty() {
        out.push(DetailSection { title: "Tools and plugins".to_owned(), rows: tool_rows });
    }

    let (_, files) = build_changes(state);
    if !files.is_empty() {
        out.push(DetailSection {
            title: "Files".to_owned(),
            rows: files.into_iter().map(|f| (f.status_char.to_string(), f.path)).collect(),
        });
    }

    let active = state.active_branch_id().unwrap_or("main");
    let nodes = state.active_branch_path().len();
    let branch_rows = state
        .branches
        .iter()
        .map(|(id, b)| {
            (
                if id == active { "Current".to_owned() } else { "Branch".to_owned() },
                if id == active { format!("{} ({nodes} nodes)", b.name) } else { b.name.clone() },
            )
        })
        .collect::<Vec<_>>();
    if !branch_rows.is_empty() {
        out.push(DetailSection { title: "Branches".to_owned(), rows: branch_rows });
    }
    out
}

fn sandbox_label(mode: vf_harness_proto::ext::SandboxMode) -> &'static str {
    match mode {
        vf_harness_proto::ext::SandboxMode::ReadOnly => "Read only",
        vf_harness_proto::ext::SandboxMode::WorkspaceWrite => "Workspace write",
        vf_harness_proto::ext::SandboxMode::DangerFullAccess => "Full access",
    }
}

fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_owned()
}

fn turns_label(turns: u64) -> String {
    if turns == 1 { "1 turn".to_owned() } else { format!("{turns} turns") }
}

/// Builds the branch map popover from the loaded path and the snapshot's `branch_map`: the
/// first prompt, each turn where branches part, every branch with its latest prompt, and the
/// checked-out branch last.
pub fn build_branch_map(state: &ClientState, now_ms: u64) -> Vec<crate::inspector::BranchMapRow> {
    use crate::inspector::BranchMapRow;
    let path = state.active_branch_path();
    let position: std::collections::HashMap<i64, usize> =
        path.iter().enumerate().map(|(i, n)| (n.id, i)).collect();
    let active_id = state.active_branch_id().unwrap_or("main").to_owned();
    let running = state
        .active_runs
        .get(&active_id)
        .is_some_and(|r| r.phase == RunPhase::Running);
    // The turn a path position belongs to: the latest user node at or before it.
    let turn_at = |pos: usize| path[..=pos].iter().rev().find(|n| n.kind == NodeKind::User);
    let root = path.iter().find(|n| n.kind == NodeKind::User);

    let summaries: Vec<crate::state::BranchSummary> = if state.branch_map.is_empty() {
        state
            .branches
            .values()
            .map(|b| crate::state::BranchSummary {
                id: b.id.clone(),
                name: b.name.clone(),
                fork_node_id: None,
                turns: 0,
                ahead: 0,
                latest_prompt: None,
                updated_ms: b.updated_ms,
            })
            .collect()
    } else {
        state.branch_map.clone()
    };
    let branch_row = |b: &crate::state::BranchSummary, head: bool| BranchMapRow::Branch {
        id: b.id.clone(),
        name: b.name.clone(),
        head,
        running: head && running,
        prompt: b.latest_prompt.as_deref().map(first_line).unwrap_or_default(),
        turns: if b.turns > 0 { turns_label(b.turns) } else { String::new() },
        time: format_relative_time(b.updated_ms, now_ms),
    };

    // Other branches grouped by the turn where they leave the loaded path.
    let mut groups: std::collections::BTreeMap<Option<i64>, Vec<&crate::state::BranchSummary>> =
        std::collections::BTreeMap::new();
    for b in summaries.iter().filter(|b| b.id != active_id) {
        let turn = b
            .fork_node_id
            .and_then(|id| position.get(&id).copied())
            .and_then(turn_at)
            .map(|n| n.id);
        groups.entry(turn).or_default().push(b);
    }
    for group in groups.values_mut() {
        group.sort_by(|a, b| b.updated_ms.cmp(&a.updated_ms).then_with(|| a.name.cmp(&b.name)));
    }

    let mut rows = Vec::new();
    if let Some(root) = root {
        let forks_here = groups.contains_key(&Some(root.id));
        rows.push(if forks_here {
            BranchMapRow::Fork {
                text: first_line(&root.body),
                branches: groups[&Some(root.id)].len() + 1,
            }
        } else {
            BranchMapRow::Root {
                text: first_line(&root.body),
                time: format_relative_time(root.created_ms, now_ms),
            }
        });
    }
    if let Some(loose) = groups.remove(&None) {
        rows.extend(loose.into_iter().map(|b| branch_row(b, false)));
    }
    let mut ordered: Vec<(i64, Vec<&crate::state::BranchSummary>)> =
        groups.into_iter().filter_map(|(k, v)| k.map(|k| (k, v))).collect();
    ordered.sort_by_key(|(turn, _)| position.get(turn).copied().unwrap_or(usize::MAX));
    for (turn, group) in ordered {
        if root.is_none_or(|r| r.id != turn) {
            let text = state.nodes.get(&turn).map(|n| first_line(&n.body)).unwrap_or_default();
            rows.push(BranchMapRow::Fork { text, branches: group.len() + 1 });
        }
        rows.extend(group.into_iter().map(|b| branch_row(b, false)));
    }
    let active = summaries
        .iter()
        .find(|b| b.id == active_id)
        .cloned()
        .unwrap_or_else(|| crate::state::BranchSummary {
            id: active_id.clone(),
            name: state.active_branch().map_or_else(|| active_id.clone(), |b| b.name.clone()),
            fork_node_id: None,
            turns: path.iter().filter(|n| n.kind == NodeKind::User).count() as u64,
            ahead: 0,
            latest_prompt: path.iter().rev().find(|n| n.kind == NodeKind::User).map(|n| n.body.clone()),
            updated_ms: state.active_branch().map_or(0, |b| b.updated_ms),
        });
    rows.push(branch_row(&active, true));
    rows
}

/// Builds the Trail tab rows from the known session tree.
pub fn build_trail(state: &ClientState) -> Vec<crate::inspector::TrailRow> {
    let active = state.active_branch_id().unwrap_or("main");
    crate::tree_nav::build_tree_rows(state, crate::tree_nav::TreeFilter::Turns)
        .into_iter()
        .map(|row| crate::inspector::TrailRow {
            turn_node_id: row.node_ids.first().copied().unwrap_or(row.node_id),
            depth: row.depth,
            on_path: row.on_active_path,
            fork: row.branch_point,
            head: row.is_head,
            // A row of steps reads as the reply it ended with.
            summary: row
                .node_ids
                .iter()
                .rev()
                .filter_map(|id| state.nodes.get(id))
                .find(|n| n.kind == NodeKind::User || n.kind == NodeKind::Assistant)
                .map(|n| first_line(&n.body).trim_start_matches('#').trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| row.summary.clone()),
            branches: row
                .branch_labels
                .iter()
                .map(|(id, name)| (id.clone(), name.clone(), id == active))
                .collect(),
            steps: row.steps,
        })
        .collect()
}
