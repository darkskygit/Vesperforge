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
    if let Some(session) = state.session.as_ref() {
        for (title, action) in [
            ("Copy as Markdown", "sessions:copy_md"),
            ("Export Markdown", "sessions:export_md"),
        ] {
            out.push(PaletteItem {
                group: PaletteGroup::Commands,
                title: title.to_owned(),
                tag: None,
                residency: None,
                right_meta: None,
                action: action.to_owned(),
                payload: session.uid.clone(),
            });
        }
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

/// One turn of the Trail while the tree is walked: the nodes it covers and its markers.
struct TurnWalk {
    node_ids: Vec<i64>,
    depth: usize,
    on_path: bool,
    fork: bool,
    head: bool,
    labels: Vec<(String, String)>,
    steps: usize,
}

/// Builds the Trail tab rows from the known session tree. The active path stays on the first
/// rail and each side branch starts one level deeper at its fork. A turn folds the steps and
/// replies that follow its prompt until the next prompt, fork or branch head.
pub fn build_trail(state: &ClientState) -> Vec<crate::inspector::TrailRow> {
    use std::collections::{BTreeMap, BTreeSet};

    let active_ids: BTreeSet<i64> = state.active_branch_path().iter().map(|n| n.id).collect();
    let active = state.active_branch_id().unwrap_or("main");
    let active_head = state.active_branch().and_then(|b| b.head_node_id);
    let mut children: BTreeMap<Option<i64>, Vec<i64>> = BTreeMap::new();
    for node in state.nodes.values() {
        let parent = node.parent_id.filter(|id| state.nodes.contains_key(id));
        children.entry(parent).or_default().push(node.id);
    }
    let mut heads: BTreeMap<i64, Vec<(String, String)>> = BTreeMap::new();
    for (bid, branch) in &state.branches {
        if let Some(id) = branch.head_node_id {
            heads.entry(id).or_default().push((bid.clone(), branch.name.clone()));
        }
    }

    let mut turns: Vec<TurnWalk> = Vec::new();
    let mut stack: Vec<(i64, usize)> = children
        .get(&None)
        .into_iter()
        .flatten()
        .rev()
        .map(|&id| (id, 0))
        .collect();
    let mut previous_kind: Option<NodeKind> = None;
    let mut visited = BTreeSet::new();
    while let Some((id, depth)) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = state.nodes.get(&id) else { continue };
        let kids = children.get(&Some(id)).map_or(&[][..], Vec::as_slice);
        let fork = kids.len() > 1;
        if let Some(&primary) = kids.iter().find(|kid| active_ids.contains(kid)).or_else(|| kids.first()) {
            stack.push((primary, depth));
            stack.extend(kids.iter().rev().filter(|&&kid| kid != primary).map(|&kid| (kid, depth + 1)));
        }
        let mut labels = heads.get(&id).cloned().unwrap_or_default();
        labels.sort_by_key(|(bid, _)| bid != active);
        let starts_turn = node.kind == NodeKind::User
            && !node.meta.as_ref().is_some_and(|meta| meta["steered"] == true);
        let continues = !starts_turn
            && turns.last().is_some_and(|t| {
                t.node_ids.last().copied() == node.parent_id && !t.fork && t.labels.is_empty()
            });
        if !continues {
            previous_kind = None;
        }
        // Steps count the rows a turn shows: each tool call, and each run of reasoning.
        let new_step = node.kind == NodeKind::ToolCall
            || (node.kind == NodeKind::Reasoning && previous_kind != Some(NodeKind::Reasoning));
        previous_kind = Some(node.kind);
        let turn = if continues {
            turns.last_mut()
        } else {
            turns.push(TurnWalk {
                node_ids: Vec::new(),
                depth,
                on_path: active_ids.contains(&id),
                fork: false,
                head: false,
                labels: Vec::new(),
                steps: 0,
            });
            turns.last_mut()
        };
        if let Some(turn) = turn {
            turn.node_ids.push(id);
            turn.fork = fork;
            turn.head = active_head == Some(id);
            turn.labels = labels;
            turn.steps += usize::from(new_step);
        }
    }
    turns
        .into_iter()
        .filter_map(|t| {
            let first = *t.node_ids.first()?;
            // A row of steps reads as the reply it ended with.
            let summary = t
                .node_ids
                .iter()
                .rev()
                .filter_map(|id| state.nodes.get(id))
                .find(|n| n.kind == NodeKind::User || n.kind == NodeKind::Assistant)
                .map(|n| first_line(&n.body).trim_start_matches('#').trim().to_owned())
                .filter(|s| !s.is_empty())
                .or_else(|| state.nodes.get(&first).map(|n| node_label(n, state)))
                .unwrap_or_default();
            Some(crate::inspector::TrailRow {
                turn_node_id: first,
                depth: t.depth,
                on_path: t.on_path,
                fork: t.fork,
                head: t.head,
                summary,
                branches: t
                    .labels
                    .iter()
                    .map(|(id, name)| (id.clone(), name.clone(), id == active))
                    .collect(),
                steps: t.steps,
            })
        })
        .collect()
}

/// Names a node that has no text of its own to show.
fn node_label(node: &vf_harness_proto::tree::Node, state: &ClientState) -> String {
    let tool = |n: &vf_harness_proto::tree::Node| {
        state
            .execs
            .get(&n.id)
            .map(|exec| exec.tool_name.clone())
            .or_else(|| n.meta.as_ref().and_then(|meta| meta["tool"].as_str()).map(ToOwned::to_owned))
    };
    match node.kind {
        NodeKind::Reasoning => "Thinking".to_owned(),
        NodeKind::ToolCall => tool(node).unwrap_or_else(|| "Tool".to_owned()),
        NodeKind::ToolResult | NodeKind::SkippedToolResult => node
            .call_node_id
            .and_then(|id| state.nodes.get(&id))
            .and_then(tool)
            .unwrap_or_else(|| "Tool result".to_owned()),
        NodeKind::Compaction | NodeKind::Summary => "Compaction".to_owned(),
        NodeKind::PluginStatePatch => "State patch".to_owned(),
        NodeKind::Config => "Settings".to_owned(),
        NodeKind::Inject => "Injected context".to_owned(),
        NodeKind::Override => "Edit".to_owned(),
        NodeKind::FileRollback => "File rollback".to_owned(),
        NodeKind::System => "System".to_owned(),
        NodeKind::User | NodeKind::Assistant => first_line(&node.body).to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use vf_harness_proto::tree::{Branch, Node, NodeKind, SessionMeta};

    use super::build_trail;
    use crate::state::{ClientIntent, ClientState, ParallelCallBranchStatus, SessionSnapshot};

    fn make_node(id: i64, parent_id: Option<i64>, kind: NodeKind, call_node_id: Option<i64>, body: &str) -> Node {
        Node {
            id,
            session_uid: "s1".to_owned(),
            parent_id,
            gen_id: Some(1),
            kind,
            call_node_id,
            call_id: None,
            body: body.to_owned(),
            meta: Some(json!({"tool_name": "read", "is_error": false})),
            blobs: Vec::new(),
            created_ms: id * 100,
        }
    }

    fn branch(id: &str, head: i64) -> Branch {
        Branch {
            session_uid: "s1".to_owned(),
            id: id.to_owned(),
            name: id.to_owned(),
            head_node_id: Some(head),
            rev: 1,
            updated_ms: 1,
        }
    }

    #[test]
    fn trail_folds_turns_counts_steps_and_puts_side_branches_one_level_deeper() {
        use NodeKind::*;

        let mut state = ClientState::new(false);
        state.session = Some(SessionMeta {
            uid: "s1".to_owned(),
            workspace_root: "/repo".to_owned(),
            title: "Review".to_owned(),
            active_branch: "main".to_owned(),
            created_ms: 0,
            archived: false,
        });
        for (id, head) in [("main", 12), ("alternate", 15)] {
            state.branches.insert(id.to_owned(), branch(id, head));
        }
        for (id, parent, kind, call, body) in [
            (1, None, User, None, "Review files"),
            (2, Some(1), ToolCall, None, "{}"),
            (3, Some(2), ToolCall, None, "{}"),
            (4, Some(3), ToolResult, Some(2), "first receipt"),
            (5, Some(4), SkippedToolResult, Some(3), "second receipt"),
            (6, Some(5), Assistant, None, "First report"),
            (7, Some(6), User, None, "Verify the report"),
            (8, Some(7), ToolCall, None, "{}"),
            (9, Some(8), ToolResult, Some(8), "later receipt"),
            (10, Some(9), User, None, "Check dates too"),
            (11, Some(10), Assistant, None, "Report verified"),
            (12, Some(11), Compaction, None, ""),
            (13, Some(6), User, None, "Compare alternatives"),
            (14, Some(13), Assistant, None, "Alternative report"),
            (15, Some(14), Config, None, ""),
        ] {
            let mut node = make_node(id, parent, kind, call, body);
            if id == 10 {
                node.meta = Some(json!({"steered": true}));
            }
            state.nodes.insert(id, node);
        }

        let trail = build_trail(&state);
        assert_eq!(
            trail.iter().map(|r| (r.turn_node_id, r.depth, r.steps)).collect::<Vec<_>>(),
            [(1, 0, 2), (13, 1, 0), (7, 0, 1)],
            "steps count tool calls and runs of reasoning, not replies, and a steer stays in its turn",
        );
        assert_eq!(trail[0].summary, "First report", "a turn reads as the reply it ended with");
        assert!(trail[0].fork && trail[0].on_path);
        assert!(trail[2].head && trail[2].on_path);
        assert!(!trail[1].on_path);
        assert_eq!(trail[1].branches, [("alternate".to_owned(), "alternate".to_owned(), false)]);
        assert_eq!(trail[2].branches, [("main".to_owned(), "main".to_owned(), true)]);
    }

    #[test]
    fn a_receipt_on_another_branch_can_be_adopted_mid_batch() {
        let mut st = ClientState::new(false);
        st.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Parallel fork".to_owned(),
                active_branch: "fork".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![branch("main", 4), branch("fork", 3)],
            nodes: vec![
                make_node(1, None, NodeKind::User, None, "check files"),
                make_node(2, Some(1), NodeKind::ToolCall, None, "a.rs"),
                make_node(3, Some(2), NodeKind::ToolCall, None, "b.rs"),
                make_node(4, Some(3), NodeKind::ToolResult, Some(3), "b done"),
            ],
            execs: Vec::new(),
            last_seq: 4,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });
        assert!(build_trail(&st).iter().any(|r| r.head));
        assert!(matches!(
            st.parallel_call_status(3),
            ParallelCallBranchStatus::ResultReadyOnOther { ref branch_name, .. } if branch_name == "main"
        ));
        assert!(matches!(st.adopt_receipt(3, "main"), Some(ClientIntent::AdoptReceipt { .. })));
    }
}
