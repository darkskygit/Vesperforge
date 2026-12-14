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
pub(crate) use stream::{prompt_attachments, search_summary, turn_wall_ms, typed_prompt};
pub(crate) use team::build_bento_agents;
pub use team::build_member_peek;

use crate::state::ExecOverlay;

pub(crate) fn exec_command_str(exec: &ExecOverlay) -> Option<String> {
    if exec.tool_name == "memory_write" {
        let args = exec.record.final_args.as_ref().filter(|v| v.is_object()).unwrap_or(&exec.ui_details);
        let file = args.get("file").and_then(|v| v.as_str()).unwrap_or("MEMORY.md");
        if args.get("delete").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Some(format!("{file}\tdelete"));
        }
        if let Some(old) = args.get("old_text").and_then(|v| v.as_str()) {
            let new = args.get("new_text").and_then(|v| v.as_str()).unwrap_or("");
            let verb = if new.is_empty() { "remove" } else { "replace" };
            let mut out = format!("{file}\t{verb}");
            for line in old.split('\n') { out.push_str("\n\u{2212}"); out.push_str(line); }
            if !new.is_empty() {
                for line in new.split('\n') { out.push_str("\n+"); out.push_str(line); }
            }
            return Some(out);
        }
        if let Some(text) = args.get("content").and_then(|v| v.as_str()) {
            if text.trim().is_empty() { return Some(format!("{file}\tclear")); }
            let mut out = format!("{file}\trewrite");
            for line in text.split('\n') { out.push_str("\n+"); out.push_str(line); }
            return Some(out);
        }
        return Some(format!("{file}\trewrite"));
    }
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
