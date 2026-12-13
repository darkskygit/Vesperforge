use std::collections::BTreeSet;

use crate::inspector::{ChangedFileSummary, DiffPreviewLine};
use crate::state::{ClientState, ExecOverlay};
use crate::topbar::TopbarChanges;

use super::exec_changed_path;

/// Lines a file edit removes and adds, from its old and new text.
pub(super) fn edit_counts(exec: &ExecOverlay) -> (usize, usize) {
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

/// Computes `TopbarChanges` and `Vec<ChangedFileSummary>` from `ClientState` exec ledger.
pub fn build_changes(state: &ClientState) -> (TopbarChanges, Vec<ChangedFileSummary>) {
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    // Only calls that wrote a file change it. A read names a path too.
    for exec in state.execs.values().filter(|e| {
        matches!(e.tool_name.as_str(), "edit" | "write")
            && !e.is_error
            && e.denial_reason.is_none()
            && !matches!(
                e.record.status,
                vf_harness_proto::tree::ExecStatus::Failed
                    | vf_harness_proto::tree::ExecStatus::Denied
            )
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

/// Unused helper keep-alive for DiffPreviewLine import.
#[allow(dead_code)]
fn _keep_diff_preview(_: DiffPreviewLine) {}
