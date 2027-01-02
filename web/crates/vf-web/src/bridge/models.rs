use vf_harness_proto::events::RunPhase;

use crate::app::team::TeamState;
use vf_harness_proto::models::ModelState;

use crate::composer::DraftAttachment;
use crate::deck_popovers::{ModelMenu, ModelMenuRow, ModelSlot};
use crate::launchpad::{LaunchpadModelItem, ModelResidency};
use crate::pulse::{PulseState, TelemetryTracker};
use crate::state::{ClientState, PathModelOption};

use super::{exec_command_str, format_ctx_short};

/// Projects `ClientState` + `TelemetryTracker` into the `PulseState` for the Command Deck.
pub fn build_pulse_state(
    state: &ClientState,
    team: Option<&TeamState>,
    telemetry: &TelemetryTracker,
    now_ms: u64,
    wall_ms: u64,
) -> PulseState {
    if let Some(t) = team {
        if let Some((call_node_id, question)) = &t.question_out_of_view {
            return PulseState::QuestionOutOfView { call_node_id: *call_node_id, question: question.clone() };
        }
        let running = t.running_count();
        if running > 0 {
            let member_count = t
                .snapshot
                .members
                .iter()
                .filter(|member| member.status != "exited")
                .count()
                .max(1);
            let elapsed_s = t
                .wave_start_ms()
                .map_or(0, |start| wall_ms.saturating_sub(start.max(0) as u64) / 1000)
                as u32;
            let summary = t.live_telemetry_summary();
            if summary.is_empty() {
                return PulseState::TeamRunning {
                    running_count: running,
                    member_count,
                    elapsed_s,
                };
            }
            return PulseState::TeamLive(crate::pulse::TeamPulse {
                running_count: running,
                member_count,
                elapsed_s,
                prefill_progress: summary.prefill_progress,
                prefill_tok_s: summary.prefill_tok_s,
                decode_tok_s: summary.decode_tok_s,
                decode_sparkline: summary.decode_sparkline,
                queued_count: summary.queued_count,
            });
        }
        return PulseState::Idle;
    }

    let Some(bid) = state.active_branch_id() else {
        return PulseState::Idle;
    };
    let Some(run) = state.active_runs.get(bid) else {
        return PulseState::Idle;
    };

    if run.phase == RunPhase::Parked {
        if let Some((call_node_id, question)) = &state.question_out_of_view
            && state.pending_questions.contains_key(call_node_id)
        {
            return PulseState::QuestionOutOfView {
                question: question.clone(),
                call_node_id: *call_node_id,
            };
        }
        if let Some(hidden) = &state.approval_out_of_view
            && (state.visible_approval(hidden.approval.call_node_id) == Some(&hidden.approval)
                || state.active_sandbox_denials().contains(&hidden.approval.call_node_id))
        {
            return PulseState::ApprovalOutOfView {
                command: hidden.command.clone(),
                approval_id: format!("{}:{}", hidden.approval.call_node_id, hidden.approval.fingerprint),
                allow_inline: hidden.allow_inline,
            };
        }
        return PulseState::Idle;
    }

    if run.phase != RunPhase::Running {
        return PulseState::Idle;
    }

    if let Some((node, exec)) = state.waiting_job() {
        let args = exec.record.final_args.as_ref()
            .or_else(|| node.meta.as_ref().and_then(|meta| meta.get("args")));
        return PulseState::WaitingJob {
            stage: "Waiting",
            target: crate::proc_popover::wait_target(state, args),
            elapsed_ms: wall_ms.saturating_sub(node.created_ms.max(0) as u64),
        };
    }

    let elapsed_ms = state.session.as_ref()
        .and_then(|s| telemetry.run_elapsed_ms((&s.uid, bid, run.run_id), now_ms))
        .unwrap_or_else(|| wall_ms.saturating_sub(run.started_ms.max(0) as u64));
    let elapsed_s = (elapsed_ms as f32 / 1000.0).max(0.1);
    if state.run_is_summary(bid) {
        return PulseState::Summarizing { elapsed_s };
    }
    if let Some(prog) = run.progress.as_ref() {
        match prog.stage {
            vf_harness_proto::events::RunProgressStage::Queued => {
                let label = prog
                    .detail
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Queued")
                    .to_owned();
                return PulseState::Queued { label, elapsed_s };
            }
            vf_harness_proto::events::RunProgressStage::LoadingWeights => {
                let pct = prog.percent.unwrap_or_else(|| {
                    match (prog.completed, prog.total) {
                        (Some(c), Some(t)) if t > 0 => {
                            ((c as f32 / t as f32) * 100.0).clamp(0.0, 100.0)
                        }
                        _ => 0.0,
                    }
                });
                return PulseState::LoadingWeights {
                    percent: pct.clamp(0.0, 100.0),
                    elapsed_s,
                };
            }
            vf_harness_proto::events::RunProgressStage::Prefilling => {
                let progress = prog.completed.zip(prog.total).filter(|&(_, total)| total > 0);
                return PulseState::Prefilling {
                    progress,
                    tok_s: progress.and(telemetry.prefill_tok_s_at(now_ms)),
                    sparkline: telemetry.prefill_sparkline.clone(),
                    cached_percent: telemetry.cached_percent,
                    elapsed_s,
                };
            }
            vf_harness_proto::events::RunProgressStage::Decoding => {
                return PulseState::Decoding {
                    tok_s: telemetry.tok_per_sec_at(now_ms),
                    sparkline: telemetry.sparkline.clone(),
                    cached_percent: telemetry.cached_percent,
                    prefill_tok_s: telemetry.prefill_tok_s,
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
            vf_harness_proto::events::RunProgressStage::WaitingJob { ref job_id, ref pattern, ref backend_stage, queue_position } => {
                let (stage, target) = backend_stage.as_deref().map_or_else(
                    || ("Waiting", pattern.as_ref().map(|pattern| format!("match {pattern:?}"))
                        .unwrap_or_else(|| state.jobs.get(job_id).map_or(job_id.clone(), |job| job.command.clone()))),
                    |stage| crate::pulse::backend_wait(stage, queue_position, prog.completed.zip(prog.total)),
                );
                return PulseState::WaitingJob { stage, target, elapsed_ms };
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

    if !run.streaming_text.is_empty()
        || !run.streaming_reasoning.is_empty()
        || !run.streaming_tools.is_empty()
    {
        return PulseState::Decoding {
            tok_s: telemetry.tok_per_sec_at(now_ms),
            sparkline: telemetry.sparkline.clone(),
            cached_percent: telemetry.cached_percent,
            prefill_tok_s: telemetry.prefill_tok_s,
            elapsed_s,
        };
    }

    PulseState::Prefilling {
        progress: None,
        tok_s: None,
        sparkline: Vec::new(),
        cached_percent: telemetry.cached_percent,
        elapsed_s,
    }
}

/// The residency dot of a model, strictly from what the server reported. `None` when the
/// endpoint reports no model lifecycle, so no dot is drawn.
pub fn model_residency(
    model: &PathModelOption,
    context_label: impl FnOnce() -> String,
) -> Option<ModelResidency> {
    Some(match model.status.state? {
        ModelState::Loaded | ModelState::Draining => ModelResidency::Hot {
            context_label: context_label(),
        },
        ModelState::Loading | ModelState::Evicting => ModelResidency::Loading {
            percent: model.status.load_progress_pct,
        },
        ModelState::Cold | ModelState::Failed => ModelResidency::Cold,
    })
}

/// Why a resident model cannot be unloaded now: the server pins it, or it serves a request.
pub fn unload_blocked(status: &vf_harness_proto::models::ModelStatus) -> Option<&'static str> {
    if status.pinned == Some(true) {
        Some("Pinned")
    } else if status.active_lanes.unwrap_or(0) > 0 {
        Some("In use")
    } else {
        None
    }
}

/// `21.4 GB`, in decimal gigabytes like the server's memory limit.
pub fn format_gb(bytes: u64) -> String {
    let gb = bytes as f64 / 1e9;
    if gb >= 100.0 {
        format!("{gb:.0} GB")
    } else {
        format!("{gb:.1} GB")
    }
}

/// Bytes held by resident models and the server's wired limit, when the server reports one.
pub fn wired_usage(state: &ClientState) -> Option<(u64, u64)> {
    let limit = state.wired_limit_bytes.filter(|&l| l > 0)?;
    let used = state
        .models
        .iter()
        .filter(|m| m.status.state.is_some_and(ModelState::is_resident))
        .filter_map(|m| m.status.resident_wired_bytes)
        .sum();
    Some((used, limit))
}

/// Whether the draft holds an image the selected model cannot read. `false` while the server
/// has not said what the model reads.
pub fn draft_blocked_by_modality(state: &ClientState, attachments: &[DraftAttachment]) -> bool {
    let has_image = attachments.iter().any(|a| a.mime.starts_with("image/"));
    has_image && selected_model(state).and_then(|m| m.status.reads_images()) == Some(false)
}

pub fn selected_model(state: &ClientState) -> Option<&PathModelOption> {
    let id = state.model_selection.as_ref()?.model.as_str();
    state.models.iter().find(|m| m.id == id)
}

/// Builds the model menu: each catalog model with its residency, then the selected model's
/// efforts, then the wired memory line.
pub fn build_model_menu(state: &ClientState, draft_has_image: bool) -> ModelMenu {
    let current = state.model_selection.as_ref().map_or("", |s| s.model.as_str());
    let mut rows: Vec<ModelMenuRow> = state
        .models
        .iter()
        .map(|m| {
            let residency = model_residency(m, String::new);
            let value = match &residency {
                Some(ModelResidency::Hot { .. }) => m.status.resident_wired_bytes.map(format_gb),
                Some(ModelResidency::Loading { percent: Some(p) }) => {
                    Some(format!("{:.0}%", p.clamp(0.0, 100.0)))
                }
                _ => None,
            };
            let slot = match &residency {
                Some(ModelResidency::Hot { .. }) => Some(ModelSlot::Unload {
                    blocked: unload_blocked(&m.status),
                }),
                Some(ModelResidency::Cold) => Some(ModelSlot::Preload),
                _ => None,
            };
            ModelMenuRow {
                id: m.id.clone(),
                checked: m.id == current,
                residency,
                reads_images: draft_has_image && m.status.reads_images() == Some(true),
                value,
                slot,
            }
        })
        .collect();
    if rows.is_empty() && !current.is_empty() {
        rows.push(ModelMenuRow {
            id: current.to_owned(),
            checked: true,
            residency: None,
            reads_images: false,
            value: None,
            slot: None,
        });
    }
    let efforts = state
        .models
        .iter()
        .find(|m| m.id == current)
        .map(|m| {
            // A model with named efforts also takes `auto`, the choice an empty effort means, so
            // the menu checks the same word the chip shows.
            let effort = state.model_selection.as_ref().map_or("", |s| s.effort.as_str());
            let auto = effort.is_empty() || effort == "auto";
            let named = m.efforts.iter().filter(|e| e.as_str() != "auto").map(|e| (e.as_str().to_owned(), e.as_str() == effort));
            (!m.efforts.is_empty())
                .then(|| ("auto".to_owned(), auto))
                .into_iter()
                .chain(named)
                .collect()
        })
        .unwrap_or_default();
    ModelMenu {
        rows,
        efforts,
        wired: wired_usage(state),
    }
}

/// Builds the model menu for a team member: catalog rows with residency and wired memory, no efforts or unload slots.
pub fn build_team_model_menu(state: &ClientState, current: &str) -> ModelMenu {
    if state.models.is_empty() {
        let rows = if current.is_empty() {
            Vec::new()
        } else {
            vec![ModelMenuRow {
                id: current.to_owned(), checked: true, residency: None, reads_images: false, value: None, slot: None,
            }]
        };
        return ModelMenu { rows, efforts: Vec::new(), wired: wired_usage(state) };
    }
    let mut menu = build_model_menu(state, false);
    menu.efforts.clear();
    for row in &mut menu.rows {
        row.checked = row.id == current;
        row.reads_images = false;
        row.slot = None;
    }
    if !current.is_empty() && !menu.rows.iter().any(|r| r.id == current) {
        menu.rows.push(ModelMenuRow {
            id: current.to_owned(), checked: true, residency: None, reads_images: false, value: None, slot: None,
        });
    }
    menu
}

/// Builds Launchpad model residency items strictly from `ClientState`.
pub fn build_launchpad_models(state: &ClientState) -> Vec<LaunchpadModelItem> {
    let selected_id = state
        .model_selection
        .as_ref()
        .map(|s| s.model.as_str())
        .unwrap_or("");
    let ctx_win = state.context.as_ref().and_then(|c| c.window);
    state
        .models
        .iter()
        .take(3)
        .map(|m| {
            let is_sel = m.id == selected_id;
            let residency = model_residency(m, || {
                if is_sel {
                    ctx_win.map_or_else(String::new, format_ctx_short)
                } else {
                    String::new()
                }
            });
            let resident = matches!(residency, Some(ModelResidency::Hot { .. }));
            LaunchpadModelItem {
                id: m.id.clone(),
                name: m.id.clone(),
                residency,
                selected: is_sel,
                resident_gb: m.status.resident_wired_bytes.filter(|_| resident).map(format_gb),
                unload_blocked: unload_blocked(&m.status),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ActiveRunState, RunProgressState};
    use vf_harness_proto::events::RunProgressStage;
    use vf_harness_proto::tree::SessionMeta;

    fn queued_state(detail: Option<&str>) -> ClientState {
        let mut state = ClientState::new(false);
        state.session = Some(
            serde_json::from_value::<SessionMeta>(serde_json::json!({
                "uid": "s1",
                "active_branch": "main",
                "workspace_root": "/tmp",
                "created_ms": 0,
                "updated_ms": 0
            }))
            .unwrap(),
        );
        state.active_runs.insert(
            "main".to_owned(),
            ActiveRunState {
                run_id: 1,
                epoch: 1,
                phase: RunPhase::Running,
                turn_key: None,
                resume_turn_key: None,
                started_ms: 1_000,
                elapsed_s: 0,
                streaming_text: String::new(),
                streaming_reasoning: String::new(),
                streaming_tools: Vec::new(),
                reasoning_collapsed: false,
                active_tool_count: 0,
                progress: Some(RunProgressState {
                    stage: RunProgressStage::Queued,
                    percent: None,
                    completed: None,
                    total: None,
                    detail: detail.map(str::to_owned),
                }),
            },
        );
        state
    }

    #[test]
    fn queued_progress_projects_single_concise_label() {
        let telemetry = TelemetryTracker::default();
        let with_detail = build_pulse_state(&queued_state(Some("Waiting for memory")), None, &telemetry, 0, 4_500);
        assert_eq!(
            with_detail,
            PulseState::Queued {
                label: "Waiting for memory".to_owned(),
                elapsed_s: 3.5,
            }
        );

        let without_detail = build_pulse_state(&queued_state(None), None, &telemetry, 0, 2_000);
        assert_eq!(
            without_detail,
            PulseState::Queued {
                label: "Queued".to_owned(),
                elapsed_s: 1.0,
            }
        );
    }
}
