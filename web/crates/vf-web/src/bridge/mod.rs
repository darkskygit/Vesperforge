mod changes;
mod models;
mod sessions;
pub mod tree;
mod stream;
pub(crate) mod team;
pub mod turn_detail;

pub use changes::{build_changes, format_unified_patch, from_git_diff_view, hunk_revertable_map};
pub use models::{
    build_launchpad_models, build_model_menu, build_pulse_state, build_team_model_menu,
    draft_blocked_by_modality, format_gb, model_residency, selected_model, unload_blocked,
    wired_usage,
};
pub use sessions::{
    build_launchpad_starters, build_palette_items, build_session_details,
};
pub use stream::{
    StreamBuildOptions, build_stream_turns, build_stream_turns_with_open,
    build_stream_turns_with_options,
};
pub(crate) use stream::{prompt_attachments, sandbox_copy_text, search_summary, stream_attachment, turn_wall_ms, typed_prompt};
pub(crate) use team::build_bento_agents;
pub use team::build_member_peek;

use serde_json::Value;

use crate::state::ExecOverlay;
use crate::stream::{ApprovalPreview, PreviewMark, PreviewRow};

pub(crate) fn plain_preview_line(text: &str) -> String {
    text.lines().find(|line| !line.trim().is_empty()).unwrap_or("")
        .trim().trim_start_matches('#').trim().replace("**", "")
}

pub(crate) fn exec_command_str(exec: &ExecOverlay) -> Option<String> {
    if let Some(cmd) = exec.ui_details.get("command").or_else(|| exec.ui_details.get("cmd")).and_then(Value::as_str) {
        return Some(cmd.to_owned());
    }
    let args = exec.record.final_args.as_ref().filter(|v| !v.is_null()).unwrap_or(&exec.ui_details);
    if exec.tool_name == "session_send" {
        let target = args.get("session").and_then(Value::as_str).unwrap_or("");
        let preview = args.get("message").and_then(Value::as_str).map(first_line).unwrap_or_default();
        return Some(if preview.is_empty() {
            format!("session_send -> {target}")
        } else {
            format!("session_send -> {target}: {preview}")
        });
    }
    if exec.tool_name == "session_archive" {
        let target = args.get("session").and_then(Value::as_str).unwrap_or("");
        return Some(format!("session_archive -> {target}"));
    }
    matches!(exec.tool_name.as_str(), "bash" | "shell" | "run_command").then(|| exec.tool_name.clone())
}

pub(crate) fn format_preview_path(raw: &str, workspace_root: Option<&str>) -> String {
    if raw.is_empty() || raw.starts_with("~/") || raw == "~" {
        return raw.to_owned();
    }
    let ws = workspace_root.map(|w| w.trim_end_matches('/')).filter(|w| !w.is_empty());
    if raw.starts_with('/') {
        if let Some(rel) = ws.and_then(|w| raw.strip_prefix(w)).and_then(|r| r.strip_prefix('/')) {
            return rel.to_owned();
        }
        return crate::state::abbreviate_home(raw, None);
    }
    if raw.starts_with("..") && let Some(ws) = ws.filter(|w| w.starts_with('/')) {
        let mut parts: Vec<&str> = ws.split('/').filter(|p| !p.is_empty()).collect();
        for seg in raw.split('/') {
            match seg {
                "" | "." => {}
                ".." => { parts.pop(); }
                other => parts.push(other),
            }
        }
        return crate::state::abbreviate_home(&format!("/{}", parts.join("/")), None);
    }
    raw.strip_prefix("./").unwrap_or(raw).to_owned()
}

/// The lines of a text. A final newline ends the last line and adds no empty one.
fn text_lines(text: &str) -> std::str::Split<'_, char> {
    text.strip_suffix('\n').unwrap_or(text).split('\n')
}

fn diff_rows(old: &str, new: &str) -> Vec<PreviewRow> {
    let mut rows: Vec<PreviewRow> = text_lines(old)
        .map(|l| PreviewRow::Line { mark: Some(PreviewMark::Remove), text: l.to_owned() })
        .collect();
    if !new.is_empty() {
        rows.extend(text_lines(new).map(|l| PreviewRow::Line { mark: Some(PreviewMark::Add), text: l.to_owned() }));
    }
    rows
}

fn add_rows(text: &str) -> Vec<PreviewRow> {
    text_lines(text).map(|l| PreviewRow::Line { mark: Some(PreviewMark::Add), text: l.to_owned() }).collect()
}

pub(crate) fn build_approval_preview(tool: &str, args: &Value, workspace_root: Option<&str>) -> ApprovalPreview {
    const CAP: usize = 24;
    let get_str = |k1: &str, k2: &str| args.get(k1).or_else(|| args.get(k2)).and_then(Value::as_str);
    match tool {
        "bash" | "job_start" => {
            let rows = match get_str("command", "cmd") {
                Some(cmd) => cmd.split('\n').map(|l| PreviewRow::Line { mark: None, text: l.to_owned() }).collect(),
                None => vec![PreviewRow::Note("no arguments".to_owned())],
            };
            ApprovalPreview { head: None, rows, cap: Some(CAP) }
        }
        "edit" => {
            let path = format_preview_path(get_str("path", "file").unwrap_or(""), workspace_root);
            let old = get_str("old", "old_text").unwrap_or("");
            let new = get_str("new", "new_text").unwrap_or("");
            let verb = if new.is_empty() { "remove" } else { "replace" };
            ApprovalPreview { head: Some((path, verb.to_owned())), rows: diff_rows(old, new), cap: Some(CAP) }
        }
        "write" => {
            let path = format_preview_path(get_str("path", "file").unwrap_or(""), workspace_root);
            let content = args.get("content").and_then(Value::as_str).unwrap_or("");
            let (verb, rows) = if content.is_empty() { ("clear", Vec::new()) } else { ("rewrite", add_rows(content)) };
            ApprovalPreview { head: Some((path, verb.to_owned())), rows, cap: Some(CAP) }
        }
        "memory_write" => {
            let file = args.get("file").and_then(Value::as_str).unwrap_or("MEMORY.md").to_owned();
            if args.get("delete").and_then(Value::as_bool).unwrap_or(false) {
                return ApprovalPreview { head: Some((file, "delete".to_owned())), rows: Vec::new(), cap: None };
            }
            if let Some(old) = args.get("old_text").and_then(Value::as_str) {
                let new = args.get("new_text").and_then(Value::as_str).unwrap_or("");
                let verb = if new.is_empty() { "remove" } else { "replace" };
                return ApprovalPreview { head: Some((file, verb.to_owned())), rows: diff_rows(old, new), cap: None };
            }
            if let Some(text) = args.get("content").and_then(Value::as_str) {
                if text.trim().is_empty() {
                    return ApprovalPreview { head: Some((file, "clear".to_owned())), rows: Vec::new(), cap: None };
                }
                return ApprovalPreview { head: Some((file, "rewrite".to_owned())), rows: add_rows(text), cap: None };
            }
            ApprovalPreview { head: Some((file, "rewrite".to_owned())), rows: Vec::new(), cap: None }
        }
        _ => {
            let rows = match args.as_object() {
                Some(map) if !map.is_empty() => map.iter().map(|(k, v)| PreviewRow::Field {
                    key: k.clone(),
                    value: match v {
                        Value::String(s) if s.is_empty() => "\"\"".to_owned(),
                        Value::String(s) => s.clone(),
                        Value::Null => "null".to_owned(),
                        Value::Bool(b) => b.to_string(),
                        Value::Number(n) => n.to_string(),
                        Value::Array(_) | Value::Object(_) => serde_json::to_string(v).unwrap_or_default(),
                    },
                }).collect(),
                _ => vec![PreviewRow::Note("no arguments".to_owned())],
            };
            ApprovalPreview { head: None, rows, cap: Some(CAP) }
        }
    }
}

pub(crate) fn show_step_request_preview(tool: &str) -> bool {
    tool == "memory_write" || !matches!(
        tool,
        "bash" | "job_start" | "job_wait" | "job_stop" | "job_list" | "edit" | "write" | "read"
            | "glob" | "grep" | "memory_read" | "ask_user" | "update_plan" | "history"
            | "send" | "start_member" | "retire_member" | "member_diff" | "wait_for" | "set_title"
            | "session_list" | "session_read"
    )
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ClientState;
    use vf_harness_proto::tree::{ExecClass, ExecRecord, ExecStatus};

    fn overlay(tool: &str, args: Value) -> ExecOverlay {
        let mut state = ClientState::default();
        state.execs.insert(
            1,
            ExecOverlay {
                record: ExecRecord {
                    call_node_id: 1,
                    run_id: 1,
                    class: ExecClass::Plugin,
                    status: ExecStatus::Done,
                    final_args: Some(args),
                    file_path: None,
                    before_recipe: None,
                    after_recipe: None,
                    receipt_recipe: None,
                },
                tool_name: tool.to_owned(),
                duration_ms: None,
                elapsed_s: None,
                ui_details: Value::Null,
                raw_output: String::new(),
                is_error: false,
                needs_approval: false,
                denial_reason: None,
                sandbox_blocked: None,
                sandbox_failure: None,
                sandbox_details: None,
                sandbox_decision: Default::default(),
                sandbox_allowed_once: false,
                had_approval: false,
                interrupted: false,
                adopted_from_branch: None,
                pending_approval: None,
                approval_reason: None,
                approval_source: None,
                session_rule: None,
                approved_by_rule: None,
                policy_blocked: None,
            },
        );
        state.execs.remove(&1).unwrap()
    }

    #[test]
    fn exec_command_str_formats_session_write_tools() {
        let send = overlay(
            "session_send",
            serde_json::json!({"session": "s-123", "message": "First line\nSecond line"}),
        );
        assert_eq!(
            exec_command_str(&send).as_deref(),
            Some("session_send -> s-123: First line")
        );
        let archive = overlay("session_archive", serde_json::json!({"session": "s-123"}));
        assert_eq!(
            exec_command_str(&archive).as_deref(),
            Some("session_archive -> s-123")
        );
    }
}
