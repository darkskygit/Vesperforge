use vf_harness_proto::events::RunPhase;

use crate::app::team::TeamState;
use crate::launchpad::{LaunchpadModelItem, ModelResidency};
use crate::pulse::{PulseState, TelemetryTracker};
use crate::state::{CacheProbeStatus, ClientState};

use super::{exec_command_str, format_ctx_short};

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
