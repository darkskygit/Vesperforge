use std::collections::BTreeMap;

use vf_harness_proto::workspace::{GitDiffView, GitFileStatus, GitLineKind};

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

/// Converts a backend `GitDiffView` into `TopbarChanges` and `Vec<ChangedFileSummary>`.
pub fn from_git_diff_view(diff: &GitDiffView) -> (TopbarChanges, Vec<ChangedFileSummary>) {
    let mut files = Vec::with_capacity(diff.files.len());
    for f in &diff.files {
        let status_char = match f.status {
            GitFileStatus::Added | GitFileStatus::Untracked => 'A',
            GitFileStatus::Deleted => 'D',
            GitFileStatus::Modified | GitFileStatus::TypeChanged => 'M',
        };
        let mut preview_lines = Vec::new();
        if !f.binary {
            for (hunk_idx, hunk) in f.hunks.iter().enumerate() {
                if hunk_idx > 0 {
                    preview_lines.push(DiffPreviewLine {
                        line_no: None,
                        sign: ' ',
                        text: String::new(),
                        is_hunk_sep: true,
                    });
                }
                for line in &hunk.lines {
                    let (sign, line_no) = match line.kind {
                        GitLineKind::Context => (' ', line.new_line.or(line.old_line).map(|n| n as usize)),
                        GitLineKind::Added => ('+', line.new_line.map(|n| n as usize)),
                        GitLineKind::Removed => ('-', line.old_line.map(|n| n as usize)),
                    };
                    preview_lines.push(DiffPreviewLine {
                        line_no,
                        sign,
                        text: line.text.clone(),
                        is_hunk_sep: false,
                    });
                }
            }
        }
        files.push(ChangedFileSummary {
            path: f.path.clone(),
            status_char,
            added: f.added as usize,
            removed: f.removed as usize,
            binary: f.binary,
            truncated: f.truncated,
            has_revert: f.can_revert,
            preview_lines,
        });
    }
    let summary = TopbarChanges {
        files: files.len(),
        added: files.iter().map(|f| f.added).sum(),
        removed: files.iter().map(|f| f.removed).sum(),
        ..Default::default()
    };
    (summary, files)
}

/// Formats a `GitDiffView` as a unified diff patch string for clipboard export.
pub fn format_unified_patch(diff: &GitDiffView) -> String {
    let mut out = String::new();
    for f in &diff.files {
        if f.binary {
            continue;
        }
        out.push_str(&format!("diff --git a/{} b/{}\n", f.path, f.path));
        match f.status {
            GitFileStatus::Added | GitFileStatus::Untracked => {
                out.push_str("--- /dev/null\n");
                out.push_str(&format!("+++ b/{}\n", f.path));
            }
            GitFileStatus::Deleted => {
                out.push_str(&format!("--- a/{}\n", f.path));
                out.push_str("+++ /dev/null\n");
            }
            GitFileStatus::Modified | GitFileStatus::TypeChanged => {
                out.push_str(&format!("--- a/{}\n", f.path));
                out.push_str(&format!("+++ b/{}\n", f.path));
            }
        }
        for h in &f.hunks {
            out.push_str(&format!(
                "@@ -{},{} +{},{} @@\n",
                h.old_start, h.old_lines, h.new_start, h.new_lines
            ));
            for l in &h.lines {
                let prefix = match l.kind {
                    GitLineKind::Context => ' ',
                    GitLineKind::Added => '+',
                    GitLineKind::Removed => '-',
                };
                out.push(prefix);
                out.push_str(&l.text);
                out.push('\n');
            }
        }
    }
    out
}

/// Computes `TopbarChanges` and `Vec<ChangedFileSummary>` from real backend `GitDiffView` when
/// available, falling back to `ClientState` exec ledger with per-file accumulation.
pub fn build_changes(state: &ClientState) -> (TopbarChanges, Vec<ChangedFileSummary>) {
    if let Some(diff) = &state.workspace_diff
        && (diff.git || diff.has_baseline)
    {
        return from_git_diff_view(diff);
    }

    let mut fallback: BTreeMap<String, ChangedFileSummary> = BTreeMap::new();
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
        if let Some(path) = exec_changed_path(exec) {
            let (added, removed) = edit_counts(exec);
            let entry = fallback.entry(path.clone()).or_insert_with(|| ChangedFileSummary {
                path,
                status_char: if exec.tool_name == "write" { 'A' } else { 'M' },
                added: 0,
                removed: 0,
                binary: false,
                truncated: false,
                has_revert: true,
                preview_lines: Vec::new(),
            });
            entry.added = entry.added.saturating_add(added);
            entry.removed = entry.removed.saturating_add(removed);
            if let Some(before) = exec.ui_details.get("before").or_else(|| exec.ui_details.get("old")).and_then(serde_json::Value::as_str) {
                for l in before.lines().take(6) {
                    entry.preview_lines.push(DiffPreviewLine {
                        line_no: None,
                        sign: '-',
                        text: l.to_owned(),
                        is_hunk_sep: false,
                    });
                }
            }
            if let Some(after) = exec.ui_details.get("after").or_else(|| exec.ui_details.get("new")).or_else(|| exec.ui_details.get("content")).and_then(serde_json::Value::as_str) {
                for l in after.lines().take(6) {
                    entry.preview_lines.push(DiffPreviewLine {
                        line_no: None,
                        sign: '+',
                        text: l.to_owned(),
                        is_hunk_sep: false,
                    });
                }
            }
        }
    }

    let files: Vec<ChangedFileSummary> = fallback.into_values().collect();
    let summary = TopbarChanges {
        files: files.len(),
        added: files.iter().map(|f| f.added).sum(),
        removed: files.iter().map(|f| f.removed).sum(),
        ..Default::default()
    };
    (summary, files)
}

/// Maps `(file_path, hunk_index)` to the backend's `hunk.can_revert` flag.
pub fn hunk_revertable_map(diff: &GitDiffView) -> BTreeMap<(String, usize), bool> {
    let mut map = BTreeMap::new();
    for f in &diff.files {
        if f.binary {
            continue;
        }
        for (idx, h) in f.hunks.iter().enumerate() {
            map.insert((f.path.clone(), idx), h.can_revert);
        }
    }
    map
}
