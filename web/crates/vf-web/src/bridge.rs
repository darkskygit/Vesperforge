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
    BentoAgentCard, StreamAttachment, StreamCard, StreamStepRow, StreamTurn,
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

/// Projects `ClientState` active branch nodes into 2026 `StreamTurn`s.
pub fn build_stream_turns(
    state: &ClientState,
    expanded_diffs: &BTreeSet<String>,
    now_ms: u64,
) -> Vec<StreamTurn> {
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
                    steps: Vec::new(),
                    prose: String::new(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: None,
                    cards: Vec::new(),
                });
            }
            NodeKind::Reasoning => {
                if let Some(turn) = current.as_mut() {
                    turn.steps.push(StreamStepRow::ThoughtAndReads {
                        thought_s: Some(1),
                        read_count: 0,
                        node_id: node.id,
                        detail: node.body.clone(),
                    });
                }
            }
            NodeKind::ToolCall => {
                if let Some(turn) = current.as_mut() {
                    if let Some(exec) = state.execs.get(&node.id) {
                        if let Some(approval) = &exec.pending_approval {
                            let who = exec
                                .approval_source
                                .as_ref()
                                .map_or_else(|| exec.tool_name.clone(), |s| format!("subtask {}", s.addr.branch));
                            let cmd = exec_command_str(exec).unwrap_or_else(|| {
                                exec.record
                                    .final_args
                                    .as_ref()
                                    .map_or_else(|| exec.tool_name.clone(), ToString::to_string)
                            });
                            turn.is_approval = true;
                            turn.cards.push(StreamCard::Approval {
                                approval_id: format!("{}:{}", approval.call_node_id, approval.fingerprint),
                                who,
                                scope_tags: vec![exec.tool_name.clone()],
                                command: cmd,
                                armed: true,
                            });
                        } else if let Some(cmd) = exec_command_str(exec) {
                            let tail = exec
                                .raw_output
                                .lines()
                                .rev()
                                .take(5)
                                .map(ToOwned::to_owned)
                                .collect::<Vec<_>>()
                                .into_iter()
                                .rev()
                                .collect();
                            turn.cards.push(StreamCard::Command {
                                cmd,
                                passed_label: None,
                                elapsed: String::new(),
                                running: false,
                                tail,
                            });
                        } else if let Some(path) = exec_changed_path(exec) {
                            turn.cards.push(StreamCard::Diff {
                                file: ChangedFileSummary {
                                    path: path.clone(),
                                    status_char: 'M',
                                    added: 0,
                                    removed: 0,
                                    preview_lines: Vec::new(),
                                },
                                more_lines: 0,
                                expanded: expanded_diffs.contains(&path),
                            });
                        } else if exec.is_error || exec.sandbox_failure.is_some() || exec.denial_reason.is_some() {
                            let reason = exec
                                .denial_reason
                                .clone()
                                .or_else(|| exec.sandbox_failure.clone())
                                .unwrap_or_else(|| format!("{} failed", exec.tool_name));
                            turn.is_error = true;
                            turn.cards.push(StreamCard::ErrorRecovery {
                                reason,
                                code: String::new(),
                                has_image: false,
                            });
                        } else if classify_tool(&exec.tool_name).is_some() {
                            let what = exec_changed_path(exec)
                                .or_else(|| exec_command_str(exec))
                                .unwrap_or_else(|| exec.tool_name.clone());
                            if let Some(StreamStepRow::ThoughtAndReads { read_count, detail, .. }) =
                                turn.steps.last_mut()
                            {
                                *read_count += 1;
                                if !detail.is_empty() {
                                    detail.push('\n');
                                }
                                detail.push_str(&what);
                            } else {
                                turn.steps.push(StreamStepRow::ThoughtAndReads {
                                    thought_s: None,
                                    read_count: 1,
                                    node_id: node.id,
                                    detail: what,
                                });
                            }
                        }
                    } else if classify_tool(&node.body).is_some() {
                        if let Some(StreamStepRow::ThoughtAndReads { read_count, .. }) =
                            turn.steps.last_mut()
                        {
                            *read_count += 1;
                        } else {
                            turn.steps.push(StreamStepRow::ThoughtAndReads {
                                thought_s: None,
                                read_count: 1,
                                node_id: node.id,
                                detail: String::new(),
                            });
                        }
                    }
                }
            }
            NodeKind::Assistant => {
                if let Some(turn) = current.as_mut() {
                    if !turn.prose.is_empty() {
                        turn.prose.push_str("\n\n");
                    }
                    turn.prose.push_str(&node.body);
                }
            }
            // Config / PluginStatePatch noise is suppressed from the main timeline per `r2-carbon.md` §3.4.
            NodeKind::Config | NodeKind::PluginStatePatch => {}
            _ => {}
        }
    }

    if let Some(mut last) = current.take() {
        if !is_running && let Some((_, message)) = state.run_failures.get(active_bid) {
            let (code, reason) = split_error_code(message);
            last.is_error = true;
            last.cards.push(StreamCard::ErrorRecovery {
                reason,
                code,
                has_image: !last.attachments.is_empty(),
            });
        }
        if is_running && let Some(run) = active_run {
            last.is_live = true;
            if !run.streaming_text.is_empty() {
                let cap = state
                    .streaming_reveal_bytes
                    .unwrap_or(run.streaming_text.len())
                    .min(run.streaming_text.len());
                let slice = run
                    .streaming_text
                    .get(..cap)
                    .unwrap_or(&run.streaming_text);
                if !last.prose.is_empty() {
                    last.prose.push_str("\n\n");
                }
                last.prose.push_str(slice);
                last.show_caret = true;
                last.caret_alpha = state.streaming_caret_alpha.unwrap_or(0.9);
            }
        }
        let _ = now_ms;
        turns.push(last);
    }

    turns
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

enum StepMerge {
    Read,
}

fn classify_tool(body: &str) -> Option<StepMerge> {
    if body.contains("read_file") || body.contains("grep") || body.contains("list_dir") {
        Some(StepMerge::Read)
    } else {
        None
    }
}

/// Computes `TopbarChanges` and `Vec<ChangedFileSummary>` from `ClientState` exec ledger.
pub fn build_changes(state: &ClientState) -> (TopbarChanges, Vec<ChangedFileSummary>) {
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    for exec in state.execs.values() {
        if let Some(path) = exec_changed_path(exec)
            && seen.insert(path.clone())
        {
            files.push(ChangedFileSummary {
                path,
                status_char: 'M',
                added: 0,
                removed: 0,
                preview_lines: Vec::new(),
            });
        }
    }
    let summary = TopbarChanges {
        files: files.len(),
        added: 0,
        removed: 0,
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
