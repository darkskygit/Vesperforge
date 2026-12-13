use vf_harness_proto::events::RunPhase;
use vf_harness_proto::tree::NodeKind;

use crate::app::sessions::SessionListView;
use crate::composer::{BUILTIN_SLASH_COMMANDS, ProjectSlashCommand};
use crate::inspector::DetailSection;
use crate::launchpad::{ModelResidency, StarterAction};
use crate::palette::{PaletteGroup, PaletteItem};
use crate::rail::short_session_title;
use crate::state::{CacheProbeStatus, ClientState, SessionStatus};
use crate::tokens::format_relative_time;

use super::changes::build_changes;
use super::{first_line, format_ctx_short, tokens_label};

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

    if state.workspace_diff.as_ref().is_some_and(|d| d.git) {
        out.push(PaletteItem {
            group: PaletteGroup::Commands,
            title: "New session in worktree".to_owned(),
            tag: None,
            residency: None,
            right_meta: None,
            action: "sessions:new_worktree".to_owned(),
            payload: String::new(),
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
    for skill in &state.workspace_skills {
        let label = format!("/{}", skill.name);
        out.push(PaletteItem {
            group: PaletteGroup::Commands,
            title: label.clone(),
            tag: None,
            residency: None,
            right_meta: None,
            action: "mention:select_skill".to_owned(),
            payload: format!("{label} "),
        });
    }
    for file in state.workspace_files.iter().take(16) {
        out.push(PaletteItem {
            group: PaletteGroup::Files,
            title: file.clone(),
            tag: None,
            residency: None,
            right_meta: None,
            action: "composer:insert_mention".to_owned(),
            payload: format!("@{file}"),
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
            state
                .models
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    if let Some(run) = state.active_branch_id().and_then(|b| state.active_runs.get(b)) {
        model.push(row("Run", format!("{:?}", run.phase).to_lowercase()));
    }
    out.push(DetailSection {
        title: "Model".to_owned(),
        rows: model,
    });

    let mut context = Vec::new();
    if let Some(ctx) = &state.context {
        match (ctx.used, ctx.window) {
            (Some(used), Some(win)) if win > 0 => context.push(row(
                "Used",
                format!(
                    "{} of {} ({}%)",
                    tokens_label(used),
                    tokens_label(win),
                    used * 100 / win
                ),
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
        out.push(DetailSection {
            title: "Context".to_owned(),
            rows: context,
        });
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
        ws.push(row(
            "Network",
            if p.allow_network { "Allowed" } else { "Blocked" }.to_owned(),
        ));
    }
    if state.safe_mode {
        ws.push(row("Mode", "Safe mode".to_owned()));
    }
    out.push(DetailSection {
        title: "Workspace".to_owned(),
        rows: ws,
    });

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
            if plugin.disabled {
                "Plugin, off"
            } else {
                "Plugin"
            }
            .to_owned(),
        ));
    }
    if !tool_rows.is_empty() {
        out.push(DetailSection {
            title: "Tools and plugins".to_owned(),
            rows: tool_rows,
        });
    }

    let (_, files) = build_changes(state);
    if !files.is_empty() {
        out.push(DetailSection {
            title: "Files".to_owned(),
            rows: files
                .into_iter()
                .map(|f| (f.status_char.to_string(), f.path))
                .collect(),
        });
    }

    let active = state.active_branch_id().unwrap_or("main");
    let nodes = state.active_branch_path().len();
    let branch_rows = state
        .branches
        .iter()
        .map(|(id, b)| {
            (
                if id == active {
                    "Current".to_owned()
                } else {
                    "Branch".to_owned()
                },
                if id == active {
                    format!("{} ({nodes} nodes)", b.name)
                } else {
                    b.name.clone()
                },
            )
        })
        .collect::<Vec<_>>();
    if !branch_rows.is_empty() {
        out.push(DetailSection {
            title: "Branches".to_owned(),
            rows: branch_rows,
        });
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

fn turns_label(turns: u64) -> String {
    if turns == 1 {
        "1 turn".to_owned()
    } else {
        format!("{turns} turns")
    }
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
        turns: if b.turns > 0 {
            turns_label(b.turns)
        } else {
            String::new()
        },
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
        group.sort_by(|a, b| {
            b.updated_ms
                .cmp(&a.updated_ms)
                .then_with(|| a.name.cmp(&b.name))
        });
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
            let text = state
                .nodes
                .get(&turn)
                .map(|n| first_line(&n.body))
                .unwrap_or_default();
            rows.push(BranchMapRow::Fork {
                text,
                branches: group.len() + 1,
            });
        }
        rows.extend(group.into_iter().map(|b| branch_row(b, false)));
    }
    let active = summaries
        .iter()
        .find(|b| b.id == active_id)
        .cloned()
        .unwrap_or_else(|| crate::state::BranchSummary {
            id: active_id.clone(),
            name: state
                .active_branch()
                .map_or_else(|| active_id.clone(), |b| b.name.clone()),
            fork_node_id: None,
            turns: path.iter().filter(|n| n.kind == NodeKind::User).count() as u64,
            ahead: 0,
            latest_prompt: path
                .iter()
                .rev()
                .find(|n| n.kind == NodeKind::User)
                .map(|n| n.body.clone()),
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
