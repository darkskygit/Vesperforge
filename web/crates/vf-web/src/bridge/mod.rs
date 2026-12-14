mod changes;
mod models;
mod sessions;
pub(crate) mod tree;
mod stream;
pub(crate) mod team;
pub(crate) mod turn_detail;

pub use changes::{build_changes, format_unified_patch, from_git_diff_view, hunk_revertable_map};
pub use models::{
    build_launchpad_models, build_model_menu, build_pulse_state, draft_blocked_by_modality,
    format_gb, model_residency, selected_model, unload_blocked, wired_usage,
};
pub use sessions::{
    build_launchpad_starters, build_palette_items, build_session_details,
};
pub use stream::build_stream_turns;
pub(crate) use stream::{prompt_attachments, search_summary, turn_wall_ms};
pub(crate) use team::build_bento_agents;
pub use team::build_member_peek;

use crate::state::ExecOverlay;

pub(super) fn exec_command_str(exec: &ExecOverlay) -> Option<String> {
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

pub(super) fn exec_changed_path(exec: &ExecOverlay) -> Option<String> {
    exec.ui_details
        .get("path")
        .or_else(|| exec.ui_details.get("file"))
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
}

pub(super) fn format_ctx_short(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        format!("{}M", tokens / 1_000_000)
    } else if tokens >= 1_000 {
        format!("{}k", tokens / 1_000)
    } else {
        format!("{tokens}")
    }
}

pub(super) fn tokens_label(n: u64) -> String {
    crate::composer::format_tokens(n)
}

pub(super) fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_owned()
}
