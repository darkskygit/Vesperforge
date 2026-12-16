use crate::app::sessions::SessionListView;
use crate::composer::{BUILTIN_SLASH_COMMANDS, ProjectSlashCommand};
use crate::inspector::DetailSection;
use crate::launchpad::StarterAction;
use crate::palette::{PaletteGroup, PaletteItem};
use crate::rail::short_session_title;
use crate::state::{ClientState, SessionStatus};
use crate::tokens::format_relative_time;

use super::changes::build_changes;
use super::{format_ctx_short, tokens_label};

/// Builds Launchpad starter chips strictly from real state (no placeholder chips).
pub fn build_launchpad_starters(
    sessions: &SessionListView,
    project_commands: &[ProjectSlashCommand],
    changes_count: usize,
) -> Vec<StarterAction> {
    // Keep the mode switch in place when the diff and recent sessions arrive.
    let mut out = vec![StarterAction::StartTeam];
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
    let ctx_win = state.context.as_ref().and_then(|c| c.window);

    for m in &state.models {
        let residency = super::models::model_residency(m, || {
            if m.id == selected_id {
                ctx_win.map_or_else(String::new, format_ctx_short)
            } else {
                String::new()
            }
        });
        out.push(PaletteItem {
            group: PaletteGroup::Models,
            title: m.id.clone(),
            tag: None,
            residency,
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
        if matches!(item.command, "/tree" | "/memory") && state.is_read_only_member() { continue; }
        out.push(PaletteItem {
            group: PaletteGroup::Commands,
            title: if item.command == "/tree" { "Session tree".to_owned() } else { item.command.to_owned() },
            tag: None,
            residency: None,
            right_meta: None,
            action: "palette:slash".to_owned(),
            payload: item.command.to_owned(),
        });
    }
    for cmd in project_commands {
        if cmd.action.starts_with("view:") { continue; }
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
    for (title, target) in [("General", "/general"), ("Plugins", "/plugins")] {
        out.push(PaletteItem {
            group: PaletteGroup::Commands, title: title.into(), tag: Some("Settings".into()),
            residency: None, right_meta: None, action: "global:tab".into(), payload: target.into(),
        });
    }
    out.extend(state.global_plugins().filter(|plugin| !state.safe_mode && !plugin.disabled)
        .flat_map(|plugin| plugin.views.iter().filter(|view| view.param.is_none()).map(|view| PaletteItem {
            group: PaletteGroup::Commands, title: view.title.clone(), tag: Some(plugin.title().into()),
            residency: None, right_meta: None, action: "global:tab".into(),
            payload: format!("{}/{}", plugin.plugin_id, view.id),
        })));
    out.extend(state.plugin_pages().filter(|(_, view)| view.param.is_none()).map(|(plugin, view)| PaletteItem {
        group: PaletteGroup::Commands, title: view.title.clone(), tag: Some(plugin.title().into()),
        residency: None, right_meta: None, action: "view:page".into(),
        payload: format!("{}/{}", plugin.plugin_id, view.id),
    }));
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
        if sel.effort != vf_harness_proto::models::Effort::Auto {
            model.push(row("Effort", sel.effort.as_str().to_owned()));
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
    if let Some((branch, run)) = state.active_branch_id().and_then(|b| Some((b, state.active_runs.get(b)?))) {
        use crate::state::RunWait;
        use vf_harness_proto::events::RunPhase;
        let label = match (run.phase, state.run_wait(branch)) {
            (RunPhase::Parked, Some(RunWait::Approval)) => "waiting for approval".to_owned(),
            (RunPhase::Parked, Some(RunWait::User { .. } | RunWait::Question)) => "waiting for your reply".to_owned(),
            (RunPhase::Parked, Some(RunWait::Join { branch })) => format!("waiting for {branch}"),
            (RunPhase::Parked, None) => "waiting".to_owned(),
            (phase, _) => format!("{phase:?}").to_lowercase(),
        };
        model.push(row("Run", label));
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
        ws.push(row("Approval", crate::state::permission_label(p.mode).to_owned()));
        let (sandbox, network) = p.effective_boundary();
        let sandbox = if p.sandbox_available { sandbox_label(sandbox) } else { "Unavailable" };
        ws.push(row("Sandbox", sandbox.to_owned()));
        ws.push(row("Network", if network { "Allowed" } else { "Blocked" }.to_owned()));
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
        .map(|(name, n)| (name.to_owned(), crate::tokens::counted(n, "call")))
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
                    format!("{} ({})", b.name, crate::tokens::counted(nodes, "node"))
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

#[cfg(test)]
mod tests {
    use serde_json::json;
    use vf_harness_proto::tree::{Branch, Node, NodeKind, SessionMeta};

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
            body_bytes: None,
            body_truncated: false,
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
        assert!(matches!(
            st.parallel_call_status(3),
            ParallelCallBranchStatus::ResultReadyOnOther { ref branch_name, .. } if branch_name == "main"
        ));
        assert!(matches!(st.adopt_receipt(3, "main"), Some(ClientIntent::AdoptReceipt { .. })));
    }
}
