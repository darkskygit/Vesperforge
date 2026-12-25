//! Seed visual fixtures with canonical PathSnapshot, TeamSnapshot and GitDiffView data in
//! ClientState and render through the production path. Keep fixture branches out of renderers.

use serde_json::{Value, json};
use vf_harness_proto::{
    events::{ApprovalId, ApprovalSource, RunProgressStage},
    jobs::{JobStatus, JobView},
    models::Effort,
    plan::{AskUserQuestion, AskUserRequest, PlanItem, PlanSnapshot},
    session::{ApprovalView, ModelSelection, RunFailure, RunView, SpeedTotals},
    tree::{BlobRef, Branch, Node, NodeKind, SiblingTurnRef, TurnSummary},
    workspace::{GitDiffHunk, GitDiffLine, GitDiffView, GitFileDiff, GitFileStatus, GitLineKind},
};
use crate::{pulse::TelemetryTracker, state::RunProgressState};
use vf_gpui::{layout::Rect, scene::{FontWeight, SceneBuilder}};
use crate::{deck::{DeckViewModel, render_command_deck}, tokens::{Palette2026, TypeRole}, ui::Keycaps};
use vf_gpui::theme::ThemeMode;

use crate::app::sessions::SessionListView;
use crate::state::{PathContext, PathModelOption, PathUsage};
use crate::inspector::{ChangedFileSummary, DiffPreviewLine, RightStageMode};
use crate::launchpad::{LaunchpadModelItem, ModelResidency, StarterAction};
use crate::palette::{PaletteGroup, PaletteItem};
use crate::pulse::PulseState;
use crate::state::{SessionStatus, SessionSummary};
use crate::composer::{BranchDraft, DraftAttachment, QueuedMessage, SentSteerItem, AttachmentUploadState};
use crate::stream::{
    ChangedFile, CommandJob, StreamAttachment, StreamCard, StreamTurn,
    ToolStatus, ToolStep, TurnBlock, TurnReceipt,
};

pub(crate) const TEAM_STICKY_DRAFT: &str = "Keep the preview in the staging channel.\n\
    Verify the archive checksum.\n\
    Publish the notes after review.\n\
    Smoke-test the installer.\n\
    Record the final results.";

/// Deterministic demo state for 2x screenshot verification of all 7 golden benchmarks.
#[derive(Clone, Debug, Default)]
pub struct DemoOverride {
    pub active: bool,
    pub state_name: String,
    pub workspace_name: String,
    pub workspace_path: String,
    pub session_title: String,
    pub branch_name: String,
    pub branch_count: usize,
    pub empty_state: bool,
    pub pulse: Option<PulseState>,
    pub deck_states_showcase: bool,
    pub team_snapshot: Option<crate::app::team::TeamSnapshot>,
    pub turns: Vec<StreamTurn>,
    pub right_stage: RightStageMode,
    pub starters: Vec<StarterAction>,
    pub models: Vec<LaunchpadModelItem>,
    pub palette_open: bool,
    pub palette_query: String,
    pub palette_items: Vec<PaletteItem>,
    pub changed_files: Vec<ChangedFileSummary>,
    pub permission_full_access: bool,
    pub context_popover_open: bool,
    pub workspace_git: bool,
    pub workspace_worktree: bool,
    /// Composer draft of the demo branch: its text and queue.
    pub draft: Option<BranchDraft>,
    /// Opens the queue tray unfolded.
    pub queue_expanded: bool,
    pub rollback_plan: Option<serde_json::Value>,
    /// Hit ids drawn as hovered beside the pointer's one, so one frame shows several hovers.
    pub hovered: Vec<String>,
    /// A plugin trust dialog is open with its key hint showing.
    pub trust_dialog: bool,
    /// The trust dialog shows a failed reload.
    pub trust_error: bool,
    /// The trust dialog shows a long failed reload message that wraps on narrow viewports.
    pub trust_error_long: bool,
    /// A toast with an action: its text and action label.
    pub undo_toast: Option<(String, String)>,
    /// Work rows that start open.
    pub open_work: Vec<(i64, usize)>,
    /// The session row whose `···` menu is open.
    pub rail_menu: Option<String>,
    /// Draft attachments shown in the tray instead of the composer's.
    pub draft_attachments: Option<Vec<DraftAttachment>>,
    /// A model catalog with server status, the wired limit and the selected model, loaded into
    /// the client state so the real menu and chip draw it.
    pub catalog: Option<(Vec<PathModelOption>, Option<u64>, String)>,
    /// Context lines, the last call's usage and whether a preset waits, loaded into the state.
    pub context: Option<(PathContext, Option<PathUsage>)>,
    pub model_menu_open: bool,
    /// A context cache probe status loaded with the context.
    pub cache_probe: Option<crate::state::CacheProbeStatus>,
    /// Opens the host menu, with `Sign out` when `can_sign_out` is set.
    pub host_menu_open: bool,
    pub can_sign_out: bool,
    /// A connection state other than the fixture's own.
    pub connection: Option<crate::state::ConnectionStatus>,
    /// Plugin records: one isolated after three failures and one degraded.
    pub plugin_failures: bool,
    pub service_health_menu: bool,
    /// Opens the viewer on a prompt image (`node`, `index`, actual pixels, compare).
    pub viewer: Option<(i64, usize, bool, bool)>,
    /// Per-hunk revert eligibility `(path, hunk_idx) -> can_revert`.
    pub hunk_revertable: std::collections::BTreeMap<(String, usize), bool>,
    /// Workspace has an active writer; revert buttons render disabled at 40% opacity.
    pub workspace_busy: bool,
    /// In-flight revert `(path, Some(hunk_idx) | None, started_ms)`.
    pub pending_revert: Option<(String, Option<usize>, u64)>,
    /// Pre-focused diff line `(path, line_idx)` for touch/keyboard fixture shots.
    pub focused_diff_line: Option<(String, usize)>,
    /// Pre-hovered hit id for diff hover fixture shots.
    pub hovered_hit: Option<String>,
    /// Plain or danger toast shown in the top-right slot.
    pub toast: Option<(String, crate::state::ToastTone)>,
    /// Opens the 3-line Ring 0 irreversible revert confirmation dialog.
    pub irreversible_revert_dialog: bool,
    /// The review of the branch and the finding the drawer keys act on.
    pub review: Option<vf_harness_proto::review::ReviewView>,
    pub review_focus: Option<String>,
    /// A right drawer width other than the default.
    pub inspector_w: Option<f32>,
    /// Pre-populated empty or unreachable `/v1/models` page for Launchpad fixtures.
    pub empty_catalog_page: Option<crate::state::ModelCatalogPage>,
    /// Pre-opened inline Launchpad workspace path editor for visual fixtures.
    pub workspace_editor: Option<crate::app::WorkspaceEditorState>,
}

pub(crate) const NOW_MS: u64 = 1_000;
pub(crate) const TEAM_WALL_MS: u64 = 1_781_532_030_000;
impl DemoOverride {
    pub(crate) fn path_snapshot(&self, uid: &str) -> crate::state::PathSnapshot {
        let mut path = FixturePath::new(uid, &self.branch_name, &self.session_title, &self.workspace_path);
        for turn in &self.turns {
            path.add_turn(turn, self.pulse.is_some());
        }
        if self.state_name.starts_with("stream-tool-image") {
            path.add_tool_image_turn(self.state_name.ends_with("-folded"));
        }
        let mut snap = path.snap;
        for index in 1..self.branch_count {
            let id = format!("branch-{index}");
            snap.branches.push(Branch { id: id.clone(), name: id, session_uid: uid.into(),
                head_node_id: snap.head, rev: snap.rev, updated_ms: 0 });
        }
        let (models, wired, selected, effort) = if let Some((models, wired, selected)) = &self.catalog {
            (models.clone(), *wired, selected.clone(), Effort::Auto)
        } else {
            let models = self.models.iter().map(|model| {
                let status = match model.residency {
                    Some(ModelResidency::Hot { .. }) => json!({"state": "loaded", "active_lanes": 0}),
                    Some(ModelResidency::Loading { percent }) => json!({"state": "loading", "load_progress_pct": percent}),
                    Some(ModelResidency::Cold) => json!({"state": "cold"}),
                    None => json!({}),
                };
                demo_model(&model.name, status)
            }).collect::<Vec<_>>();
            let models = if models.is_empty() && self.empty_catalog_page.is_none() {
                vec![demo_model("Qwen3.8-27B", json!({"state": "loaded", "active_lanes": 0}))]
            } else { models };
            let selected = self.models.iter().find(|model| model.selected)
                .map_or("Qwen3.8-27B", |model| model.name.as_str()).to_owned();
            (models, None, selected, Effort::High)
        };
        snap.selection = (self.catalog.is_some() || self.empty_state && !self.models.is_empty())
            .then_some(ModelSelection { model: selected.clone(), effort });
        snap.models = models;
        snap.wired_limit_bytes = wired;
        snap.can_sign_out = Some(self.can_sign_out);
        snap.review = self.review.clone();
        if let Some((context, usage)) = &self.context {
            snap.context = Some(context.clone());
            snap.usage = usage.clone();
        } else if !self.empty_state || !self.models.is_empty() {
            snap.context = Some(serde_json::from_value(json!({
                "model": selected, "window": 1_000_000,
                "used": if self.empty_state { 0 } else { 310_000 },
            })).expect("fixture context"));
        }
        let parked = !snap.questions.is_empty() || !snap.approvals.is_empty();
        let running = self.turns.last().is_some_and(|turn| turn.is_live) && self.pulse.is_some();
        if parked || running {
            snap.run = Some(RunView {
                id: 1, epoch: 1, status: if parked { "parked" } else { "running" }.into(),
                turn_key: (!parked).then(|| "fixture".into()), started_ms: SEARCH_WALL_MS as i64,
                principal: "user".into(), ..Default::default()
            });
        }
        snap
    }

    pub(crate) fn workspace_diff(&self) -> GitDiffView {
        let mut files: Vec<_> = self.changed_files.iter().map(|file| {
            let hunks = file.preview_lines.split(|line| line.is_hunk_sep).enumerate()
                .filter(|(_, lines)| !lines.is_empty() || file.has_revert && !file.binary)
                .map(|(idx, lines)| {
                    let lines: Vec<_> = lines.iter().map(|line| {
                        let kind = match line.sign { '+' => GitLineKind::Added, '-' => GitLineKind::Removed, _ => GitLineKind::Context };
                        let n = line.line_no.map(|n| n as u64);
                        GitDiffLine { kind, old_line: (kind != GitLineKind::Added).then_some(n).flatten(),
                            new_line: (kind != GitLineKind::Removed).then_some(n).flatten(), text: line.text.clone(), no_newline: false }
                    }).collect();
                    GitDiffHunk {
                        old_start: lines.iter().find_map(|line| line.old_line).unwrap_or(0),
                        new_start: lines.iter().find_map(|line| line.new_line).unwrap_or(0),
                        old_lines: lines.iter().filter(|line| line.old_line.is_some()).count() as u64,
                        new_lines: lines.iter().filter(|line| line.new_line.is_some()).count() as u64,
                        can_revert: self.hunk_revertable.get(&(file.path.clone(), idx)).copied().unwrap_or(file.has_revert),
                        lines,
                    }
                }).collect();
            GitFileDiff { path: file.path.clone(), status: match file.status_char {
                'A' => GitFileStatus::Added, 'D' => GitFileStatus::Deleted, _ => GitFileStatus::Modified,
            }, added: file.added as u64, removed: file.removed as u64, binary: file.binary,
                truncated: file.truncated, can_revert: file.has_revert, hunks }
        }).collect();
        if matches!(self.state_name.as_str(), "cmdk-error" | "perm-menu-rules" | "step-rule-marker"
            | "at-empty-query" | "at-files" | "at-folder-drill" | "slash-with-skills") {
            files.extend([("web/boot.js", 18, 4), ("web/crates/vf-web/src/state.rs", 20, 7)]
                .into_iter().map(|(path, added, removed)| GitFileDiff {
                    path: path.into(), status: GitFileStatus::Modified, added, removed,
                    binary: false, truncated: false, can_revert: true, hunks: Vec::new(),
                }));
        }
        if self.starters.iter().any(|action| matches!(action, StarterAction::ReviewModified { .. })) {
            files.extend(["src/net.rs", "tests/net_retry.rs", "README.md"].into_iter().map(|path| GitFileDiff {
                path: path.into(), status: GitFileStatus::Modified, added: 1, removed: 0,
                binary: false, truncated: false, can_revert: true, hunks: Vec::new(),
            }));
        }
        GitDiffView { git: self.workspace_git, has_baseline: true, workspace_busy: self.workspace_busy,
            files, ..Default::default() }
    }

    pub(crate) fn restore_run(&self, state: &mut crate::state::ClientState, telemetry: &mut TelemetryTracker) {
        *telemetry = TelemetryTracker::default();
        for turn in &self.turns {
            for block in &turn.blocks {
                if let TurnBlock::Card(StreamCard::Command {
                    call_node_id,
                    job: None,
                    running: true,
                    tail,
                    ..
                }) = block
                    && *call_node_id > 0
                    && !tail.is_empty()
                {
                    state.live_output.insert(
                        *call_node_id,
                        crate::proc_popover::OutputTail::from_lines(tail, 5),
                    );
                }
            }
        }
        let Some(branch) = state.active_branch_id().map(str::to_owned) else { return };
        let Some(run) = state.active_runs.get_mut(&branch) else { return };
        if let Some(turn) = self.turns.last().filter(|turn| turn.show_caret)
            && let Some(TurnBlock::Prose(text)) = turn.blocks.last() {
            run.streaming_text = text.clone();
        }
        use RunProgressStage::*;
        let (stage, elapsed, counts, detail) = match self.pulse.as_ref() {
            Some(PulseState::Decoding { tok_s, sparkline, cached_percent, prefill_tok_s, elapsed_s }) => {
                if let Some(rate) = tok_s { telemetry.window.extend([(0, 1), (10_000, (rate * 10.0).round() as u64)]); }
                telemetry.sparkline = sparkline.clone();
                telemetry.prefill_tok_s = *prefill_tok_s;
                telemetry.cached_percent = *cached_percent;
                (Decoding, (*elapsed_s * 1000.0).round() as u64, None, None)
            }
            Some(PulseState::Prefilling { progress, tok_s, sparkline, cached_percent, elapsed_s }) => {
                telemetry.prefill_sparkline = sparkline.clone();
                telemetry.prefill_tok_s = *tok_s;
                telemetry.cached_percent = *cached_percent;
                (Prefilling, (*elapsed_s * 1000.0).round() as u64, *progress, None)
            }
            Some(PulseState::RunningTool { command, elapsed_s }) => {
                (RunningTool, (*elapsed_s * 1000.0).round() as u64, None, Some(command.clone()))
            }
            Some(PulseState::WaitingJob { target, elapsed_ms, .. }) => {
                let queued = target.contains("queue");
                let stage = WaitingJob { job_id: "image".into(), pattern: None,
                    backend_stage: Some(if queued { "queued" } else { "denoising" }.into()),
                    queue_position: queued.then_some(3) };
                (stage, *elapsed_ms, (!queued).then_some((12, 50)), None)
            }
            Some(PulseState::QuestionOutOfView { question, call_node_id }) => {
                state.question_out_of_view = Some((*call_node_id, question.clone()));
                return;
            }
            _ => return,
        };
        run.started_ms = SEARCH_WALL_MS.saturating_sub(elapsed) as i64;
        run.progress = Some(RunProgressState { stage, completed: counts.map(|(done, _)| done),
            total: counts.map(|(_, total)| total), percent: None, detail });
    }
}

pub(crate) fn session_uid(name: &str) -> &str {
    match name {
        "active" | "narrow" | "changes" | "map" | "danger" | "context" => "demo-fetch",
        "cmdk-error" => "demo-glass",
        "tree-reply-heading" | "tree-steps" => "demo-tree",
        "perm-menu-rules" | "at-empty-query" | "at-files" | "at-folder-drill" | "slash-with-skills" => "s-demo",
        _ => "demo-session",
    }
}

pub(crate) fn launchpad_commands(demo: &DemoOverride) -> Vec<crate::composer::ProjectSlashCommand> {
    demo.starters.iter().filter_map(|action| {
        let StarterAction::SlashCommand { cmd } = action else { return None };
        Some(crate::composer::ProjectSlashCommand { label: cmd.clone(), action: format!("project:{cmd}"),
            description: String::new(), template: None })
    }).collect()
}

struct FixturePath {
    snap: crate::state::PathSnapshot,
    synthetic_id: i64,
}

impl FixturePath {
    fn new(uid: &str, branch: &str, title: &str, workspace: &str) -> Self {
        let snap = serde_json::from_value(json!({
            "addr": {"session": uid, "branch": "main"}, "title": title, "workspace": workspace, "rev": 1,
            "branches": [{"session_uid": uid, "id": "main", "name": branch, "rev": 1, "updated_ms": 0}],
        })).expect("fixture path");
        Self { snap, synthetic_id: 10_000 }
    }

    fn node(&mut self, id: Option<i64>, kind: NodeKind, body: &str, meta: Value, ms: i64) -> &mut Node {
        let id = id.unwrap_or_else(|| { self.synthetic_id += 1; self.synthetic_id });
        let parent_id = self.snap.head.replace(id);
        self.snap.nodes.push(Node { id, session_uid: self.snap.addr.session.clone(), parent_id,
            gen_id: None, kind, call_node_id: None, call_id: None, body: body.into(),
            body_bytes: None, body_truncated: false, meta: (!meta.is_null()).then_some(meta),
            blobs: Vec::new(), created_ms: ms });
        self.snap.nodes.last_mut().expect("fixture node")
    }

    fn tool(&mut self, id: Option<i64>, name: &str, args: Value, result: Option<(&str, Value)>, ms: i64) -> i64 {
        let id = self.node(id, NodeKind::ToolCall, "", json!({"tool": name, "args": args, "status": "intent"}), ms).id;
        if let Some((body, meta)) = result {
            self.node(None, NodeKind::ToolResult, body, meta, ms).call_node_id = Some(id);
        }
        id
    }

    fn plan(&mut self, id: i64, title: &Option<String>, summary: &Option<String>, items: &[PlanItem], ready: bool, ms: i64) {
        let plan = PlanSnapshot { title: title.clone(), summary: summary.clone(), items: items.to_vec(),
            branch_id: self.snap.addr.branch.clone(), updated_node_id: id, ready_to_implement: ready };
        let call = self.tool(None, "update_plan", json!({}), None, ms);
        self.node(Some(id), NodeKind::ToolResult, "", json!({"tool": "update_plan", "plan": plan}), ms)
            .call_node_id = Some(call);
        self.snap.plan = Some(plan);
    }

    fn add_tool_image_turn(&mut self, folded: bool) {
        self.node(Some(1), NodeKind::User, "Generate a mountain landscape.", Value::Null, 1);
        let mut ms = 2;
        let results: &[_] = if folded { &[&TOOL_DEMO_IMAGES[5..], &TOOL_DEMO_IMAGES[..5]] }
            else { &[&TOOL_DEMO_IMAGES[..1]] };
        for (index, images) in results.iter().enumerate() {
            if folded {
                self.node(None, NodeKind::Reasoning, "Choose the composition.", Value::Null, ms);
            }
            let call = self.tool(Some(3 + index as i64 * 3), "studio.generate",
                json!({"prompt": "Mountain landscape"}), None, ms + 1);
            let result = self.node(None, NodeKind::ToolResult, "Generated.",
                json!({"tool": "studio.generate", "duration_ms": 14_000}), ms + 14_001);
            result.call_node_id = Some(call);
            result.blobs = images.iter().enumerate().map(|(slot, (hash, size))| BlobRef {
                slot: format!("attachment:{slot}"), content_hash: (*hash).into(), recipe_hash: (*hash).into(),
                mime: "image/png".into(), byte_len: 184_000, image_size: Some(*size),
                audience: Some(vf_harness_proto::tree::AttachmentAudience::UserOnly),
            }).collect();
            ms += 14_002;
        }
        self.node(None, NodeKind::Assistant, "The landscape is ready.", Value::Null, ms);
    }

    fn add_turn(&mut self, turn: &StreamTurn, run_active: bool) {
        let receipt = turn.receipt.clone().unwrap_or_default();
        let start = if turn.start_ms != 0 { turn.start_ms }
            else if receipt.duration_ms.is_some() { SEARCH_WALL_MS as i64 - 60_000 }
            else { 0 };
        let end = start + receipt.duration_ms.unwrap_or(0) as i64;
        if turn.hide_prompt && let Some(StreamCard::PlanRow(row)) = turn.cards().next() {
            self.node(None, NodeKind::User, "Prepare the plan.", Value::Null, 0);
            self.plan(row.node_id, &row.title, &row.summary, &row.items, true, 0);
        }
        let prompt = self.node(Some(turn.node_id), NodeKind::User, &turn.prompt,
            if turn.hide_prompt { json!({"plan_action": "implement"}) } else { Value::Null }, start);
        prompt.blobs = turn.attachments.iter().map(|a| BlobRef {
            slot: a.name.clone(), content_hash: a.content_hash.clone(), recipe_hash: a.content_hash.clone(),
            mime: a.mime.clone(), byte_len: a.byte_len, image_size: a.size, audience: None,
        }).collect();
        for (index, block) in turn.blocks.iter().enumerate() {
            let last = index + 1 == turn.blocks.len();
            let ms = turn.ends_ms.get(index).copied().filter(|ms| *ms != 0)
                .unwrap_or(if last { end } else { 0 });
            match block {
                TurnBlock::Prose(text) if !(last && turn.show_caret && turn.is_live && run_active) => {
                    self.node(None, NodeKind::Assistant, text, Value::Null, ms);
                }
                TurnBlock::Prose(_) | TurnBlock::Images(_) | TurnBlock::LiveStage { .. } | TurnBlock::TeamSend { .. } => {}
                TurnBlock::Thought { node_id, duration_ms, detail, .. } => {
                    self.node(Some(*node_id).filter(|id| *id != turn.node_id), NodeKind::Reasoning,
                        detail.as_str(), json!({"duration_ms": duration_ms}), ms);
                }
                TurnBlock::Tool(step) => {
                    let args = step.changed.as_ref().map(|f| file_args(&f.path, f.added, f.removed))
                        .unwrap_or_else(|| json!({"path": step.summary, "command": step.summary}));
                    let settled = !matches!(step.status, ToolStatus::Running | ToolStatus::Unknown | ToolStatus::Skipped);
                    let call = self.tool(Some(step.node_id), &step.tool, args, settled.then(|| (step.output.as_str(), json!({
                        "tool": step.tool, "duration_ms": step.duration_ms, "is_error": step.status == ToolStatus::Failed,
                        "approved_by_rule": step.approved_by_rule, "policy_blocked": step.policy_blocked.then_some("plan"),
                    }))), ms);
                    if matches!(step.status, ToolStatus::Unknown | ToolStatus::Skipped) {
                        let unknown = (step.status == ToolStatus::Unknown).then_some("unknown");
                        let body = if unknown.is_some() {
                            "[Unknown: the process stopped while this tool ran. It was not run again]"
                        } else {
                            "[Skipped: user branched before execution]"
                        };
                        self.node(None, NodeKind::SkippedToolResult, body, json!({"is_error": true, "status": unknown}), ms)
                            .call_node_id = Some(call);
                    }
                }
                TurnBlock::Summary { node_id, text, tokens, .. } => {
                    let meta = tokens.map_or(Value::Null, |(before, after)| json!({"before": before, "after": after}));
                    self.node(Some(*node_id), NodeKind::Compaction, text, meta, ms);
                }
                TurnBlock::Card(card) => self.card(card, turn.hide_prompt, ms),
            }
        }
        let siblings = (0..turn.sibling_total).filter(|_| turn.is_fork).map(|index| {
            let id = if index + 1 == turn.sibling_idx { turn.node_id } else { -((index + 1) as i64) };
            SiblingTurnRef { turn_node_id: id, leaf_node_id: id, branch_id: None }
        }).collect();
        let speed = demo_speed(receipt.prefill_tok_s, receipt.decode_tok_s);
        if let Some(speed) = speed {
            *self.snap.session_speed.get_or_insert(DEMO_EARLIER_SPEED) += speed;
        }
        self.snap.turn_summaries.push(TurnSummary {
            turn_node_id: turn.node_id, tip_node_id: self.snap.head.unwrap_or(turn.node_id),
            prompt_tokens: 100, cache_read: u64::from(receipt.cached_percent.unwrap_or(0)),
            prefill_tok_s: speed.and_then(|s| s.prefill_tok_s()), decode_tok_s: speed.and_then(|s| s.decode_tok_s()),
            speed, siblings,
            ..Default::default()
        });
    }

    fn card(&mut self, card: &StreamCard, proxy: bool, ms: i64) {
        match card {
            StreamCard::Diff { file, .. } => {
                let tool = if file.status_char == 'A' { "write" } else { "edit" };
                self.tool(None, tool, file_args(&file.path, file.added, file.removed),
                    Some(("", json!({"tool": tool}))), ms);
            }
            StreamCard::Command { call_node_id, job, cmd, elapsed, running, tail, .. } => {
                let elapsed_ms = elapsed
                    .strip_suffix('s')
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(|s| (s * 1000.0).round() as u64);
                let explicit_id = (*call_node_id > 0).then_some(*call_node_id);
                if let Some(job) = job {
                    let id = self.tool(explicit_id, "bash", json!({"command": cmd}), None, ms);
                    let started_ms = SEARCH_WALL_MS.saturating_sub(elapsed_ms.unwrap_or(18_000)) as i64;
                    self.snap.jobs.push(JobView {
                        job_id: job.id.clone(),
                        branch_id: self.snap.addr.branch.clone(),
                        call_node_id: id,
                        command: cmd.clone(),
                        status: job.status,
                        started_ms,
                        ended_ms: None,
                        tail_lines: tail.clone(),
                    });
                } else if *running {
                    let started_ms = SEARCH_WALL_MS.saturating_sub(elapsed_ms.unwrap_or(4_000)) as i64;
                    self.tool(explicit_id, "bash", json!({"command": cmd}), None, started_ms);
                } else {
                    self.tool(None, "bash", json!({"command":cmd}),
                        Some((&tail.join("\n"), json!({"tool":"bash", "duration_ms":elapsed_ms}))), ms);
                }
            }
            StreamCard::ErrorRecovery { reason, code, .. } => {
                self.snap.failure = Some(RunFailure { run: 1, message: format!("{code}: {reason}") });
            }
            StreamCard::Approval { who, reason, scope_tags, session_rule, .. } => {
                let args = if who == "bash" { json!({"command": "cargo test -p vf-web"}) }
                    else { json!({"entity_id":"lock.front_door", "service":"lock"}) };
                let id = self.tool(None, who, args.clone(), None, ms);
                self.snap.approvals.push(ApprovalView {
                    approval: ApprovalId { call_node_id: id, fingerprint: "fixture".into() },
                    tool: who.clone(), args, session_rule: session_rule.clone(), reason: reason.clone(),
                    scope_tags: scope_tags.iter().filter(|tag| *tag != who).cloned().collect(),
                    source: ApprovalSource { addr: self.snap.addr.clone(), run_id: 1, principal: "user".into() },
                    class: None,
                });
            }
            StreamCard::PlanCard(card) => self.plan(card.node_id, &card.title, &card.summary, &card.items, true, ms),
            StreamCard::PlanRow(row) if !proxy => self.plan(row.node_id, &row.title, &row.summary, &row.items, row.dimmed, ms),
            // Sandbox scenes load their kernel snapshot instead.
            StreamCard::PlanRow(_) | StreamCard::SandboxDenial { .. } => {}
            StreamCard::AskCard(card) => {
                let question = AskUserQuestion { question: card.question.clone(), options: card.options.clone(),
                    multiple: card.multiple, allow_custom: card.allow_custom, placeholder: None };
                self.tool(Some(card.call_node_id), "ask_user", json!(question), None, ms);
                self.snap.questions.push(AskUserRequest { call_node_id: card.call_node_id,
                    fingerprint: card.fingerprint.clone(), run_id: 1, question });
            }
            StreamCard::AskRow(row) => {
                let args = json!({"question": row.question, "options": row.options});
                let answer = json!({"selected": row.selected, "custom_text": row.custom_text, "skipped": row.skipped});
                self.tool(Some(row.call_node_id), "ask_user", args,
                    Some((&answer.to_string(), json!({"tool": "ask_user"}))), ms);
            }
        }
    }
}

fn file_args(path: &str, added: usize, removed: usize) -> Value {
    json!({"path": path, "old": "old line\n".repeat(removed), "new": "new line\n".repeat(added),
        "content": "new line\n".repeat(added)})
}

/// One finding of the fixture review.
fn demo_finding(
    id: &str,
    severity: vf_harness_proto::review::ReviewSeverity,
    place: Option<(&str, Option<u32>)>,
    body: &str,
) -> vf_harness_proto::review::ReviewFinding {
    vf_harness_proto::review::ReviewFinding {
        id: id.to_owned(),
        severity,
        path: place.map(|(p, _)| p.to_owned()),
        line: place.and_then(|(_, l)| l),
        end_line: None,
        body: body.to_owned(),
        file_diff_hash: None,
        status: vf_harness_proto::review::ReviewFindingStatus::Open,
    }
}

/// Review scenes over the Changes drawer: the key in each state, findings on their lines, on a
/// file and on no file, and what Steer and Dismiss leave.
fn load_review_demo(name: &str, mode: ThemeMode) -> Option<DemoOverride> {
    use vf_harness_proto::review::{ReviewFindingStatus, ReviewSeverity, ReviewStatus, ReviewView};
    if !name.starts_with("review-") {
        return None;
    }
    let mut d = load_demo("changes", mode);
    d.state_name = name.to_owned();
    d.pulse = None;
    d.changed_files[0].preview_lines = vec![
        DiffPreviewLine { line_no: Some(12), sign: ' ', text: "const MAX_RETRIES: usize = 5;".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(13), sign: '-', text: "const BASE_MS: u64 = 100;".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(13), sign: '+', text: "const BASE_MS: u64 = 200;".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: None, sign: ' ', text: String::new(), is_hunk_sep: true },
        DiffPreviewLine { line_no: Some(41), sign: ' ', text: "pub async fn fetch(&self, req: Request) -> Result<Response> {".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(42), sign: '-', text: "    self.send(req).await".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(42), sign: '+', text: "    let mut delay = Duration::from_millis(BASE_MS);".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(43), sign: '+', text: "    for _ in 0..MAX_RETRIES {".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(44), sign: '+', text: "        match self.send(req.clone()).await {".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(45), sign: '+', text: "            Ok(r) => return Ok(r),".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(46), sign: '+', text: "            Err(_) => sleep(delay).await,".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(47), sign: '+', text: "        }".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(48), sign: '+', text: "        delay *= 2;".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(49), sign: '+', text: "    }".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(50), sign: '+', text: "    Err(Error::Timeout)".to_owned(), is_hunk_sep: false },
        DiffPreviewLine { line_no: Some(51), sign: ' ', text: "}".to_owned(), is_hunk_sep: false },
    ];
    let net = "src/net.rs";
    let findings = vec![
        demo_finding("f-general", ReviewSeverity::Suggestion, None,
            "The change has no entry in CHANGELOG.md, which the workspace rules ask for on each behavior change."),
        demo_finding("f-cap", ReviewSeverity::Issue, Some((net, Some(48))),
            "The delay doubles without a cap, so the fifth retry waits 3.2 s and the tenth waits 102 s. Clamp it to MAX_DELAY."),
        demo_finding("f-base", ReviewSeverity::Suggestion, Some((net, Some(13))),
            "BASE_MS doubled from 100 to 200 ms. Say why in the commit, or keep 100 and raise MAX_RETRIES."),
        demo_finding("f-test", ReviewSeverity::Issue, Some(("tests/net_retry.rs", None)),
            "No test covers a server that never answers. The loop gives up after MAX_RETRIES, but nothing checks that it returns Error::Timeout instead of the last send error."),
        demo_finding("f-long", ReviewSeverity::Suggestion, Some((net, Some(46))),
            "sleep(delay) holds the request for the whole delay even when the caller dropped the future.\n\nA select on the cancel token would let a dropped fetch stop at once. Today a cancelled request keeps a socket and a timer alive for up to the full backoff, and under load these pile up until the pool runs out. The pool then refuses new requests with a timeout that looks like a server fault, which makes the real cause hard to find from the logs alone."),
    ];
    let mut review = ReviewView {
        review_id: "r-demo".to_owned(),
        status: ReviewStatus::Completed,
        model: "mock-1".to_owned(),
        base: Some("dc737b5".to_owned()),
        error: None,
        started_ms: 1,
        ended_ms: Some(2),
        findings,
        file_hashes: std::collections::BTreeMap::new(),
        diff_truncated: false,
    };
    let set = |review: &mut ReviewView, id: &str, status: ReviewFindingStatus| {
        if let Some(f) = review.findings.iter_mut().find(|f| f.id == id) {
            f.status = status;
        }
    };
    match name {
        "review-findings" | "review-worktree-420" => {
            if name == "review-worktree-420" {
                d.inspector_w = Some(420.0);
            }
        }
        "review-focused" => {
            d.review_focus = Some("f-cap".to_owned());
        }
        "review-steered" => {
            set(&mut review, "f-cap", ReviewFindingStatus::Steered);
            d.draft = Some(BranchDraft {
                text: "Keep the old timeout as the first delay\n\n@src/net.rs:L48 The delay doubles without a cap, so the fifth retry waits 3.2 s and the tenth waits 102 s. Clamp it to MAX_DELAY.".to_owned(),
                ..BranchDraft::default()
            });
        }
        "review-dismiss-undo" => {
            set(&mut review, "f-base", ReviewFindingStatus::Dismissed);
            d.undo_toast = Some(("Dismissed".to_owned(), "Undo".to_owned()));
        }
        "review-running" | "review-running-hover" | "review-running-closed" => {
            review.status = ReviewStatus::Running;
            review.ended_ms = None;
            review.findings.retain(|f| f.id == "f-cap");
            if name == "review-running-hover" {
                d.hovered_hit = Some("review:cancel".to_owned());
                d.hovered.push("review:cancel".to_owned());
            }
            if name == "review-running-closed" {
                d.right_stage = RightStageMode::Closed;
            }
        }
        "review-clean" | "review-partial" => {
            review.findings.clear();
            review.diff_truncated = name == "review-partial";
            if name == "review-clean" {
                d.toast = Some(("No findings".to_owned(), crate::state::ToastTone::Success));
            } else {
                d.hovered_hit = Some("review:start".to_owned());
                d.hovered.push("review:start".to_owned());
            }
        }
        "review-no-changes" => {
            d.changed_files.clear();
            d.toast = Some(("No changes to review".to_owned(), crate::state::ToastTone::Default));
        }
        _ => return None,
    }
    if name != "review-no-changes" {
        d.review = Some(review);
    }
    Some(d)
}

fn queued(n: usize) -> Vec<QueuedMessage> {
    let texts = [
        "Also cap the retry delay at 5 s",
        "Then run the whole net test suite",
        "Rename MAX_RETRIES to RETRY_LIMIT",
        "Add a doc comment on fetch about timeouts",
        "Log each retry at debug level",
        "Check the CLI still builds",
        "Bench fetch with a cold server",
        "Write the changelog line",
    ];
    (0..n)
        .map(|i| QueuedMessage {
            id: format!("q-{i}"),
            text: texts[i % texts.len()].to_owned(),
            plugin_run: None,
            attachments: if i == 1 {
                vec![DraftAttachment {
                    id: "a-1".to_owned(),
                    name: "timeout-trace.png".to_owned(),
                    mime: "image/png".to_owned(),
                    byte_len: 184_000,
                    state: AttachmentUploadState::Ready {
                        recipe_hash: "demo".to_owned(),
                    },
                    size: Some([1280, 720]),
                    preview: None,
                }]
            } else {
                Vec::new()
            },
        })
        .collect()
}

/// Plugin ids of the plugin health fixture.
pub const DEMO_PLUGINS: [&str; 4] = ["lint-panel", "canvas-view", "display-bridge", "light-bridge"];

/// Records `lint-panel` isolated after three failures and `canvas-view` degraded.
pub fn record_plugin_failures(boundary: &mut vf_gpui::boundary::SlotBoundaryRegistry) {
    let diag = |code: &str, pointer: &str| vf_gpui::boundary::SlotDiagnostic {
        stage: "render".to_owned(),
        code: code.to_owned(),
        message: "view evaluation exceeded its budget".to_owned(),
        pointer: Some(pointer.to_owned()),
    };
    for _ in 0..3 {
        boundary.record_failure(DEMO_PLUGINS[0], "c21f7b0e9a4d", diag("eval_limit", "/root/children/2"));
    }
    boundary.record_degraded(DEMO_PLUGINS[1], "9d40e8a1b2c3", diag("missing_token", "/theme/ink"));
}

pub fn record_service_health(state: &mut crate::state::ClientState) {
    use vf_harness_proto::events::ServiceHealthView;
    let isolated = DEMO_PLUGINS[2];
    let restarting = DEMO_PLUGINS[3];
    state.boundary.register_plugin(isolated, "c21f7b0e9a4d");
    state.boundary.register_plugin(restarting, "9d40e8a1b2c3");
    state.boundary.service_health(isolated, ServiceHealthView::Quarantined {
        crash_count: 5,
        span_s: 23,
        reason: "exited with code 1".into(),
        stderr: "Could not open the display connection.\nConnection closed by the peer.".into(),
    });
    state.boundary.service_health(restarting, ServiceHealthView::Restarting {
        crash_count: 2,
        reason: "stopped answering health checks".into(),
        stderr: String::new(),
    });
    state.popover_expanded_details.insert(isolated.into());
}

/// A workspace plugin waiting for trust.
pub fn trust_request() -> crate::state::TrustRequest {
    use crate::state::{PermissionRisk, PluginPermission, PluginTier, TrustRequest};
    TrustRequest {
        plugin_id: "lint-bot".to_owned(),
        content_hash: "3f9a1c0e7b2d4a6f8e1c3b5d7f9a0c2e4b6d8f0a1c3e5b7d9f1a3c5e7b9d0f2a".to_owned(),
        manifest_path: ".vesperforge/plugins/lint-bot/plugin.toml".to_owned(),
        tier: PluginTier::B,
        capabilities: vec!["tools".to_owned()],
        permissions: vec![
            PluginPermission { verb: "Read".to_owned(), detail: "src/**".to_owned(), risk: PermissionRisk::Plain },
            PluginPermission { verb: "Run".to_owned(), detail: "cargo clippy".to_owned(), risk: PermissionRisk::Elevated },
        ],
        sandbox_summary: "Runs in the workspace sandbox without network.".to_owned(),
        previous_trust: None,
    }
}

pub(crate) fn tree_reply_view() -> vf_harness_proto::tree::SessionTreeView {
    use vf_harness_proto::tree::{NodeKind, SessionTreeView, TreeItemSkeleton, TreeTurnNode};
    SessionTreeView {
        session_uid: "demo-tree".to_owned(),
        active_branch: "main".to_owned(),
        active_head_node_id: Some(2),
        tree_rev: 1,
        branches: Vec::new(),
        nodes: vec![TreeTurnNode {
            kind: NodeKind::User,
            turn_node_id: 1,
            tip_node_id: 2,
            parent_node_id: None,
            user_parent_node_id: None,
            depth: 0,
            branch_ids: Vec::new(),
            is_detached_tip: false,
            on_active_path: true,
            bookmark_label: None,
            prompt_preview: "Check the retry behavior".to_owned(),
            last_reply_node_id: Some(2),
            reply_preview: "## Retry behavior".to_owned(),
            tool_names: Vec::new(),
            changed_files: Vec::new(),
            steps: 1,
            tokens_out: 40,
            duration_ms: 900,
            has_compaction: false,
            has_file_checkpoint: false,
            created_ms: 0,
            items: vec![TreeItemSkeleton {
                node_id: 2,
                kind: NodeKind::Assistant,
                summary: "## Retry behavior".to_owned(),
                bookmark_label: None,
            }],
        }],
        total_nodes: 2,
        truncated: false,
    }
}

/// A turn of sixteen tool calls and a reply, then the hand off that followed it.
pub(crate) fn tree_steps_view() -> vf_harness_proto::tree::SessionTreeView {
    use vf_harness_proto::tree::{NodeKind, TreeItemSkeleton};
    let mut view = tree_reply_view();
    let Some(mut turn) = view.nodes.pop() else { return view };
    turn.prompt_preview = "Analyze the retry module and its tests".to_owned();
    turn.tip_node_id = 18;
    turn.last_reply_node_id = Some(18);
    turn.steps = 16;
    let paths = ["src/net.rs", "src/retry.rs", "tests/net_retry.rs", "Cargo.toml"];
    turn.items = (2..18).map(|id| TreeItemSkeleton {
        node_id: id, kind: NodeKind::ToolCall,
        summary: paths.get(id as usize % paths.len()).map_or_else(String::new, |p| (*p).to_owned()),
        bookmark_label: None,
    }).chain([TreeItemSkeleton { node_id: 18, kind: NodeKind::Assistant, summary: "## Retry behavior".to_owned(), bookmark_label: None }])
        .collect();
    let mut summary = turn.clone();
    summary.kind = NodeKind::Compaction;
    summary.turn_node_id = 19;
    summary.tip_node_id = 19;
    summary.parent_node_id = Some(18);
    summary.user_parent_node_id = Some(1);
    summary.prompt_preview = "## Goal and acceptance".to_owned();
    summary.last_reply_node_id = None;
    summary.steps = 0;
    summary.items = Vec::new();
    view.active_head_node_id = Some(19);
    view.total_nodes = 19;
    view.nodes = vec![turn, summary];
    view
}

/// The tree cache and open panel a tree scene starts with.
pub(crate) fn tree_fixture(name: &str) -> Option<(vf_harness_proto::tree::SessionTreeView, crate::bridge::tree::TreePanel)> {
    use crate::bridge::tree::TreePanel;
    use vf_harness_proto::tree::TreeNavigatePreview;
    let rewind = |restore_files: u64, other_line: bool| TreeNavigatePreview {
        target_node_id: 1, effective_head_node_id: Some(1), lca_node_id: Some(1), leaves_turns: 1,
        leaves_has_reply: false, joins_other_line: false, restore_files, conflicted_files: 0,
        other_line_modified_files: other_line, running_jobs: 0,
    };
    match name {
        "tree-reply-heading" => Some((tree_reply_view(), TreePanel { filter: 1, selected: Some(2), ..Default::default() })),
        "tree-steps" => Some((tree_steps_view(), TreePanel { filter: 1, selected: Some(1), ..Default::default() })),
        "tree-long-title" => {
            let mut view = tree_steps_view();
            for (node, minutes) in view.nodes.iter_mut().zip([42, 7]) {
                node.created_ms = SEARCH_WALL_MS as i64 - minutes * 60_000;
            }
            view.nodes[0].prompt_preview =
                "Trace every retry path through the network client, list each timeout it can hit and say which of them the tests already cover with a fixed clock".to_owned();
            Some((view, TreePanel { filter: 0, selected: Some(1), ..Default::default() }))
        }
        "tree-rewind-plain" | "tree-rewind-other-line" => {
            let preview = if name == "tree-rewind-plain" { rewind(0, false) } else { rewind(2, true) };
            Some((tree_steps_view(), TreePanel {
                filter: 0, selected: Some(1), preview: Some(preview), restore_files: true, ..Default::default()
            }))
        }
        _ => None,
    }
}

/// The failed reload a trust dialog shows in `dialog-trust-error`.
pub(crate) fn trust_error_state() -> crate::dialogs::TrustApplyState {
    crate::dialogs::TrustApplyState::Error {
        stage: "restart".to_owned(),
        message: "the worker exited with code 1".to_owned(),
    }
}

/// The long failed reload a trust dialog shows in `dialog-trust-error-long`.
pub(crate) fn trust_error_long_state() -> crate::dialogs::TrustApplyState {
    crate::dialogs::TrustApplyState::Error {
        stage: "restart".to_owned(),
        message: "could not load /workspace/demo/plugins/local-tools/manifest.toml after trust update: permission denied".to_owned(),
    }
}

fn rewind_plan(untracked: bool) -> serde_json::Value {
    serde_json::json!({
        "kind": "file_rollback_plan",
        "plan_id": "rbp_demo", "plan_fp": "demo",
        "range": {"anchor_node_id": 1, "tip_node_id": 9, "steps": 6, "first_step": 3},
        "files": [
          {"path": "src/net.rs", "change": "modified", "status": "clean", "default_choice": "restore_before",
           "call_node_ids": [5], "binary": false,
           "before": {"hash": "a41d0c9e11", "bytes": 1843, "lines": 61},
           "after": {"hash": "71be04d922", "bytes": 2410, "lines": 79},
           "current": {"hash": "71be04d922", "bytes": 2410, "lines": 79}},
          {"path": "tests/net_retry.rs", "change": "added", "status": "clean", "default_choice": "restore_before",
           "call_node_ids": [6], "binary": false, "before": null,
           "after": {"hash": "0b8e", "bytes": 1520, "lines": 31},
           "current": {"hash": "0b8e", "bytes": 1520, "lines": 31}}
        ],
        "untracked": if untracked {
            serde_json::json!([{"call_node_id": 7, "tool": "bash", "summary": "cargo fmt"},
                               {"call_node_id": 8, "tool": "bash", "summary": "sed -i s/a/b/ Cargo.toml"}])
        } else {
            serde_json::json!([])
        },
        "blocked": null
    })
}

fn tool(node_id: i64, tool: &str, summary: &str, ms: u64, changed: Option<(&str, usize, usize)>) -> TurnBlock {
    TurnBlock::Tool(ToolStep {
        node_id,
        tool: tool.to_owned(),
        summary: summary.to_owned(),
        status: ToolStatus::Done,
        duration_ms: Some(ms),
        approved_by_rule: None,
        policy_blocked: false,
        sandbox: None,
        sandbox_allowed_once: false,
        output: String::new(),
        changed: changed.map(|(path, added, removed)| ChangedFile {
            path: path.to_owned(),
            added,
            removed,
        }),
        request_preview: None,
        plugin_page: None,
        live_tail: None,
        started_ms: 0,
    })
}

fn with_status(block: TurnBlock, status: ToolStatus) -> TurnBlock {
    match block {
        TurnBlock::Tool(step) => TurnBlock::Tool(ToolStep { status, ..step }),
        other => other,
    }
}

/// A finished turn whose steps fold into one work row, then a turn whose steps stand alone.
fn work_turns() -> Vec<StreamTurn> {
    let turn = |node_id: i64, prompt: &str, blocks: Vec<TurnBlock>| StreamTurn {
        node_id,
        is_fork: false,
        is_live: false,
        is_error: false,
        is_approval: false,
        hide_prompt: false,
        wake: None,
        session_message: None,
        prompt: prompt.to_owned(),
        attachments: Vec::new(),
        sibling_idx: 1,
        sibling_total: 1,
        blocks,
        start_ms: 0,
        ends_ms: Vec::new(),
        show_caret: false,
        caret_alpha: 0.0,
        receipt: None,
        allow_exposed: true,
    };
    vec![
        turn(
            1,
            "Add a retry with backoff to fetch() and keep the tests green.",
            vec![
                TurnBlock::Thought { node_id: 2, duration_ms: Some(3_400), detail: crate::stream::ThoughtText::collapsed(false), live: false },
                tool(3, "read", "src/net.rs", 180, None),
                tool(4, "read", "tests/net.rs", 140, None),
                tool(5, "edit", "src/net.rs", 260, Some(("src/net.rs", 8, 1))),
                tool(6, "write", "tests/net_retry.rs", 90, Some(("tests/net_retry.rs", 31, 0))),
                tool(7, "bash", "cargo test -p net", 4_200, None),
                TurnBlock::Prose("All 12 tests pass. The retry backs off from 200 ms and only fires on timeouts.".to_owned()),
            ],
        ),
        turn(
            10,
            "Run clippy on the crate.",
            vec![
                tool(11, "bash", "cargo clippy -p net -- -D warnings", 6_800, None),
                TurnBlock::Prose("Clippy is clean.".to_owned()),
            ],
        ),
    ]
}

/// Wall clock time of the message search fixtures: the anchor of the demo session list.
pub const SEARCH_WALL_MS: u64 = 1_797_422_400_000;

/// What a `/btw` card fixture shows.
#[derive(Clone, Debug, PartialEq)]
pub struct BtwFixture {
    pub question: String,
    pub answer: String,
    pub phase: crate::btw_card::BtwPhase,
    /// The body is scrolled away from its end.
    pub scrolled: bool,
}

/// A `/btw`, `⌘K` message search or jump fixture: the scene it builds on and what it adds.
#[derive(Clone, Debug, PartialEq)]
pub struct BtwSearchFixture {
    pub base: &'static str,
    pub btw: Option<BtwFixture>,
    pub kept_toast: bool,
    /// The palette query and the message search answer.
    pub search: Option<(String, vf_harness_proto::search::SearchResponse)>,
    /// The palette selects its first message row.
    pub select_message: bool,
    /// A jump to the reply of the first turn shows its wash.
    pub locate: bool,
}

/// A message hit of the search fixtures. `words` are highlighted wherever they occur.
#[allow(clippy::too_many_arguments)]
fn search_hit(
    kind: vf_harness_proto::search::SearchHitKind,
    session: &str,
    title: &str,
    branch: &str,
    node: Option<(i64, vf_harness_proto::tree::NodeKind)>,
    snippet: &str,
    preview: &str,
    words: &[&str],
    hours_ago: u64,
    archived: bool,
) -> vf_harness_proto::search::SearchHitView {
    let spans = |text: &str| -> Vec<[u32; 2]> {
        let mut out: Vec<[u32; 2]> = Vec::new();
        for word in words {
            for (at, _) in text.match_indices(word) {
                out.push([at as u32, (at + word.len()) as u32]);
            }
        }
        out.sort_unstable();
        out
    };
    vf_harness_proto::search::SearchHitView {
        kind,
        session_uid: session.to_owned(),
        session_title: title.to_owned(),
        workspace: "~/Source/Vesperforge".to_owned(),
        archived,
        branch_id: if branch == "main" { "main".to_owned() } else { format!("b-{branch}") },
        branch_name: branch.to_owned(),
        node_id: node.map(|n| n.0),
        node_kind: node.map(|n| n.1),
        updated_ms: (SEARCH_WALL_MS - hours_ago * 3_600_000) as i64,
        score: 1.0,
        snippet: snippet.to_owned(),
        highlights: spans(snippet),
        preview: preview.to_owned(),
        preview_highlights: spans(preview),
    }
}

fn search_response(
    status: vf_harness_proto::search::SearchIndexStatus,
    hits: Vec<vf_harness_proto::search::SearchHitView>,
) -> vf_harness_proto::search::SearchResponse {
    vf_harness_proto::search::SearchResponse { status, total: hits.len(), hits }
}

/// Message hits about the fetch retry, in English.
fn retry_hits() -> Vec<vf_harness_proto::search::SearchHitView> {
    use vf_harness_proto::search::SearchHitKind::{Node, SessionTitle};
    use vf_harness_proto::tree::NodeKind::{Assistant, Summary, User};
    vec![
        search_hit(SessionTitle, "demo-fetch", "fetch retry backoff", "main", None, "fetch retry backoff", "", &["retry"], 2, false),
        search_hit(Node, "demo-fetch", "fetch retry backoff", "main", Some((7, Assistant)),
            "…the retry backs off from 200 ms and only fires on timeouts, so other errors…",
            "All 12 tests pass.\nThe retry backs off from 200 ms and only fires on timeouts,\nso other errors still surface immediately.",
            &["retry"], 2, false),
        search_hit(Node, "demo-fetch", "fetch retry backoff", "jitter", Some((3, User)),
            "Add a retry with backoff to fetch() and keep the tests green.",
            "Add a retry with backoff to fetch() and keep the tests green.",
            &["retry"], 26, false),
        search_hit(Node, "demo-cli", "CLI flag cleanup", "main", Some((41, Summary)),
            "…dropped the --retries flag in favour of RETRY_LIMIT in the config file…",
            "Handoff summary.\nDropped the --retries flag in favour of RETRY_LIMIT in the config file.\nThe CLI help still lists the old flag.",
            &["retries", "RETRY"], 50, true),
        search_hit(Node, "demo-index", "index export bench", "main", Some((12, Assistant)),
            "Each failed chunk upload gets one retry before the export stops.",
            "Each failed chunk upload gets one retry before the export stops.\nThe bench counts the retried bytes once.",
            &["retry", "retried"], 180, false),
    ]
}

/// A `/btw`, message search or jump fixture by name.
pub fn btw_search_fixture(name: &str) -> Option<BtwSearchFixture> {
    use crate::btw_card::BtwPhase;
    use vf_harness_proto::search::SearchHitKind::Node;
    use vf_harness_proto::search::SearchIndexStatus::{Indexing, Ready, Unavailable};
    use vf_harness_proto::tree::NodeKind::{Assistant, User};
    let question = "Why does fetch only retry on timeouts?";
    let short = "Because a timeout is the only error that a second try can fix. A refused connection or a `4xx` answer fails the same way again, so `fetch()` returns it at once.";
    let btw = |phase: BtwPhase, answer: &str| BtwFixture {
        question: question.to_owned(),
        answer: answer.to_owned(),
        phase,
        scrolled: false,
    };
    let fixture = |base: &'static str, card: Option<BtwFixture>| BtwSearchFixture {
        base,
        btw: card,
        kept_toast: false,
        search: None,
        select_message: false,
        locate: false,
    };
    let search = |query: &str, resp| BtwSearchFixture {
        search: Some((query.to_owned(), resp)),
        ..fixture("step-durations", None)
    };
    Some(match name {
        "btw-asking" => fixture("step-durations", Some(btw(BtwPhase::Asking, ""))),
        "btw-streaming" => fixture("deck-running-empty", Some(btw(BtwPhase::Streaming, "Because a timeout is the only error that a second try can fix. A refused"))),
        "btw-done" => fixture("step-durations", Some(btw(BtwPhase::Done, short))),
        "btw-long-scroll" => {
            let mut answer = String::from("The retry path in `src/net.rs` reads like this:\n\n```rust\n");
            for i in 0..24 {
                answer.push_str(&format!("let delay_{i} = base.saturating_mul(1 << {i}).min(cap);\n"));
            }
            answer.push_str("```\n\n");
            for i in 1..=40 {
                answer.push_str(&format!("{i}. Attempt {i} waits for its delay, then sends the request again.\n"));
            }
            fixture("step-durations", Some(BtwFixture { scrolled: true, ..btw(BtwPhase::Done, &answer) }))
        }
        "btw-error" => fixture("step-durations", Some(btw(BtwPhase::Failed("The engine is busy with another side question.".to_owned()), ""))),
        "btw-with-queue-attach" => fixture("tray-queue-and-attach", Some(btw(BtwPhase::Streaming, short))),
        "btw-with-approval" => fixture("approval-plain", Some(btw(BtwPhase::Done, short))),
        "btw-over-mention" => fixture("at-files", Some(btw(BtwPhase::Done, short))),
        "btw-kept-toast" => BtwSearchFixture { kept_toast: true, ..fixture("step-durations", None) },
        "cmdk-messages" => search("retry", search_response(Ready, retry_hits())),
        "cmdk-messages-preview" => BtwSearchFixture { select_message: true, ..search("retry", search_response(Ready, retry_hits())) },
        "cmdk-messages-pinyin" => search("chongshi", search_response(Ready, vec![
            search_hit(Node, "demo-fetch", "fetch retry backoff", "main", Some((9, Assistant)),
                "超时之后重试一次，退避从 200 ms 起，最长 5 s。",
                "测试全部通过。\n超时之后重试一次，退避从 200 ms 起，最长 5 s。\n其他错误立即返回，不重试。",
                &["重试"], 3, false),
            search_hit(Node, "demo-cli", "CLI flag cleanup", "main", Some((44, User)),
                "把 --retries 改成配置文件里的重试上限 😀",
                "把 --retries 改成配置文件里的重试上限 😀",
                &["重试"], 30, false),
        ])),
        "cmdk-messages-only" => search("jitter", search_response(Ready, (0..7).map(|i| {
            search_hit(Node, "demo-fetch", "fetch retry backoff", "jitter", Some((20 + i, if i % 2 == 0 { Assistant } else { User })),
                &format!("Add {} ms of jitter to retry {} so parallel clients do not line up.", 10 * (i + 1), i + 1),
                "",
                &["jitter"], (i as u64) * 5 + 1, false)
        }).collect())),
        "cmdk-messages-indexing" => search("timeout", search_response(Indexing, vec![
            search_hit(Node, "demo-fetch", "fetch retry backoff", "main", Some((7, Assistant)),
                "…only fires on timeouts, so other errors still surface immediately.",
                "", &["timeout"], 2, false),
            search_hit(Node, "demo-index", "index export bench", "main", Some((15, User)),
                "Raise the export timeout to 30 s for the cold bench.",
                "", &["timeout"], 190, false),
        ])),
        "cmdk-search-unavailable" => search("zq", search_response(Unavailable, Vec::new())),
        "locate-wash" => BtwSearchFixture { locate: true, ..fixture("step-durations", None) },
        _ => return None,
    })
}

/// The kernel snapshot behind a sandbox scene.
pub(crate) fn sandbox_snapshot(name: &str) -> Option<crate::state::PathSnapshot> {
    let key = match name {
        "sandbox-denied" => "settled",
        "sandbox-failed" => "failed",
        "sandbox-protected" => "protected",
        "sandbox-waiting" => "waiting",
        _ => return None,
    };
    let mut fixture: serde_json::Value = serde_json::from_str(include_str!("../../../fixtures/sandbox-protocol.json")).ok()?;
    serde_json::from_value(fixture[key].take()).ok()
}

/// Every fixture scene by name. A name outside this list loads the active session.
pub const DEMO_SCENES: &[&str] = &[
    "active", "apply-conflict", "apply-preflight", "approval-deny-and-steer", "approval-device", "approval-plain", "approval-split",
    "approval-split-menu", "approval-split-menu-bottom", "archive-dirty-worktree", "archive-running-session",
    "ask-card-focused", "ask-card-long-detail", "ask-card-multi", "ask-card-other", "ask-card-single", "ask-row-answered",
    "ask-row-skipped", "at-empty-query", "at-files", "at-folder-drill", "at-team-members",
    "btw-asking", "btw-done", "btw-error", "btw-kept-toast",
    "btw-long-scroll", "btw-over-mention", "btw-streaming", "btw-with-approval",
    "btw-with-queue-attach", "changes", "changes-3-open", "changes-8-collapsed",
    "changes-apply-header", "changes-bash-file", "changes-binary", "changes-file-key-hover",
    "changes-hunk-hover", "changes-hunk-key-hover", "changes-hunk-pending", "changes-line-hover",
    "changes-long-path", "changes-maximized", "changes-revert-conflict", "changes-revert-running",
    "changes-revert-toast", "cjk-mixed-prose", "cmdk-error", "cmdk-messages", "cmdk-messages-indexing",
    "cmdk-messages-only", "cmdk-messages-pinyin", "cmdk-messages-preview", "cmdk-prefix-at",
    "cmdk-prefix-slash", "cmdk-search-unavailable", "command-running", "context", "ctx-popover-full",
    "ctx-popover-no-kv", "ctx-popover-no-window", "ctx-popover-off", "ctx-popover-pending",
    "ctx-popover-zero", "danger",
    "deck-button-pressed", "deck-narrow-long-model", "deck-plan-idle", "deck-plan-narrow", "deck-running-empty",
    "deck-running-typing", "deck-states", "dialog-host-menu", "dialog-keycap", "dialog-trust-error", "dialog-trust-error-long", "drawer-narrow-apply-row",
    "drawer-narrow-changes", "drawer-narrow-details", "drawer-narrow-line-focused",
    "drawer-narrow-mid", "drawer-narrow-peek", "drawer-narrow-team", "empty", "error-recovery",
    "global-draft-replaced", "global-page-direct", "global-page-return", "global-rail-eight",
    "global-rail-more", "global-rail-one", "global-rail-safe", "global-rail-three",
    "global-settings-empty", "global-settings-general", "global-settings-menu",
    "global-settings-plugins", "global-settings-plugins-direct", "global-workbench",
    "global-workbench-folded", "global-workbench-menu", "global-workbench-multiselect",
    "global-workbench-running", "global-workbench-search", "global-workbench-search-empty",
    "global-workbench-single-select", "handoff-done", "handoff-failed", "handoff-writing",
    "host-menu", "host-menu-plugin-overflow", "host-menu-plugins", "host-menu-reconnecting",
    "host-menu-rollback", "host-menu-services", "host-menu-sign-in", "host-menu-sign-out", "host-menu-switch-on", "hover-four-classes",
    "image-generating", "image-queued", "job-running", "launchpad-empty-config", "launchpad-inplace", "launchpad-resident", "launchpad-unreachable",
    "launchpad-worktree-chip", "launchpad-ws-edit", "launchpad-ws-error", "launchpad-ws-hover",
    "lightbox-compare-2up", "lightbox-compare-4up", "lightbox-compare-zoom", "locate-wash", "map", "markdown-heading-code",
    "model-menu-3-states", "model-menu-evict-busy", "model-menu-no-state", "narrow",
    "pause-out-of-view", "peek-running", "perm-menu-plan", "perm-menu-rules",
    "plan-card-collapse-mid", "plan-card-long", "plan-card-no-steps", "plan-card-pending",
    "plan-card-superseded", "plan-row-done", "plan-row-live", "plan-row-open",
    "plugin-view-empty", "plugin-view-full-form", "plugin-view-full-stage",
    "plugin-view-home-confirm", "plugin-view-home-confirm-long", "plugin-view-home-devices", "plugin-view-home-events",
    "plugin-view-home-isolated", "plugin-view-home-starting", "plugin-view-offline",
    "plugin-view-rows", "plugin-view-split", "plugin-view-studio-adapters-open",
    "plugin-view-studio-blocked", "plugin-view-studio-build",
    "plugin-view-studio-compare", "plugin-view-studio-create", "plugin-view-studio-failure",
    "plugin-view-studio-fixed", "plugin-view-studio-gallery", "plugin-view-studio-gallery-empty",
    "plugin-view-studio-gallery-full", "plugin-view-studio-gallery-selected", "plugin-view-studio-image", "plugin-view-studio-issues",
    "plugin-view-studio-library", "plugin-view-studio-library-adapter", "plugin-view-studio-library-agent",
    "plugin-view-studio-library-profile", "plugin-view-studio-library-recipe", "plugin-view-studio-library-single",
    "plugin-view-studio-library-slot", "plugin-view-studio-multi", "plugin-view-studio-parameters",
    "plugin-view-studio-pinned", "plugin-view-studio-recipe",
    "plugin-view-studio-recipe-confirm", "plugin-view-studio-recipes", "plugin-view-studio-recipes-empty",
    "plugin-view-studio-recipes-offline", "plugin-view-studio-restored",
    "plugin-view-studio-rs-create-adapters", "plugin-view-studio-rs-create-blocked", "plugin-view-studio-rs-create-custom",
    "plugin-view-studio-rs-create-draft", "plugin-view-studio-rs-create-drawer", "plugin-view-studio-rs-create-four", "plugin-view-studio-rs-create-generating",
    "plugin-view-studio-rs-create-narrow", "plugin-view-studio-rs-create-narrow-top", "plugin-view-studio-rs-create-one",
    "plugin-view-studio-rs-create-picker", "plugin-view-studio-rs-create-portrait",
    "plugin-view-studio-rs-create-precision", "plugin-view-studio-rs-create-precision-unsupported", "plugin-view-studio-rs-create-recovery",
    "plugin-view-studio-rs-create-results-four", "plugin-view-studio-rs-create-results-generating",
    "plugin-view-studio-rs-create-results-twice", "plugin-view-studio-rs-create-running",
    "plugin-view-studio-rs-create-save-after", "plugin-view-studio-rs-create-save-before",
    "plugin-view-studio-rs-create-twice", "plugin-view-studio-rs-create-two", "plugin-view-studio-rs-gallery",
    "plugin-view-studio-rs-gallery-models", "plugin-view-studio-rs-gallery-sparse",
    "plugin-view-studio-rs-gallery-twins", "plugin-view-studio-rs-gallery-two", "plugin-view-studio-rs-image-continue",
    "plugin-view-studio-rs-image-create", "plugin-view-studio-rs-image-gallery", "plugin-view-studio-rs-image-precision",
    "plugin-view-studio-rs-library", "plugin-view-studio-rs-library-bottom", "plugin-view-studio-rs-library-files",
    "plugin-view-studio-rs-library-files-page", "plugin-view-studio-rs-library-files-r12", "plugin-view-studio-rs-library-fill",
    "plugin-view-studio-rs-library-pressure",
    "plugin-view-studio-slot-menu",
    "plugin-view-studio-untitled", "plugin-view-tabs-overflow",
    "prefill-unreported", "prompt-with-mentions", "rail-archive-collapsed", "rail-archive-loading",
    "rail-archive-menu", "rail-archive-open", "rail-archive-session", "rail-archive-undo",
    "rail-groups", "rail-groups-collapsed", "rail-menu-export", "rail-worktree-row", "revert-irreversible-dialog",
    "review-clean", "review-dismiss-undo", "review-findings", "review-focused", "review-no-changes",
    "review-partial", "review-running", "review-running-closed", "review-running-hover",
    "review-steered", "review-worktree-420",
    "rewind-no-files-toast", "rollback-button-focused", "rollback-conflict-drawer",
    "sandbox-denied", "sandbox-failed", "sandbox-protected", "sandbox-waiting", "slash-with-skills", "step-blocked-in-plan", "step-durations", "step-live-work-and-tools",
    "step-rule-marker", "step-unsettled", "step-unsettled-details", "sticky-plan-progress", "stream-thumbs", "stream-tool-image",
    "stream-tool-image-folded", "stream-tool-image-viewer", "team",
    "team-activity", "team-archive-confirm", "team-archived", "team-changes", "team-conflict",
    "team-context-lead-running", "team-context-model", "team-context-model-menu", "team-drafting", "team-eight",
    "team-five", "team-launchpad", "team-launchpad-full", "team-launchpad-no-model",
    "team-launchpad-permissions",
    "team-member-pending", "team-member-retired", "team-multiple", "team-permissions",
    "team-question", "team-recipients", "team-recipients-delivery", "team-reply",
    "team-retire-confirm", "team-retired", "team-run-outcomes", "team-sticky", "team-twelve",
    "topbar-narrow-full-access", "topbar-worktree-crumb", "tray-attach-1", "tray-attach-5-scroll",
    "tray-attach-failed", "tray-attach-unsupported", "tray-attach-uploading", "tray-queue-1",
    "tray-queue-3", "tray-queue-6-fold", "tray-queue-6-open", "tray-queue-and-attach",
    "tray-queue-editing", "tray-queue-paused", "tree-long-title", "tree-reply-heading",
    "tree-rewind-other-line", "tree-rewind-plain", "tree-steps", "viewer-100", "viewer-fit", "work-row-open",
];

/// Interactive click substate captured after the base demo scene renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClickSubstate {
    pub scene: &'static str,
    pub action: &'static str,
    pub payload: &'static str,
    pub suffix: &'static str,
}

/// Four click substates captured alongside the 301 static demo scenes.
pub const CLICK_SUBSTATES: &[ClickSubstate] = &[
    ClickSubstate {
        scene: "plugin-view-split",
        action: "view:edit",
        payload: "s0/1",
        suffix: "number-focus",
    },
    ClickSubstate {
        scene: "plugin-view-split",
        action: "view:edit",
        payload: "s0/3",
        suffix: "input-focus",
    },
    ClickSubstate {
        scene: "plugin-view-offline",
        action: "view:menu",
        payload: "s0/0",
        suffix: "choice-open",
    },
    ClickSubstate {
        scene: "plugin-view-studio-recipes-offline",
        action: "global:tab",
        payload: "image-studio/gallery",
        suffix: "gallery-open",
    },
];

/// Answers the request of a scene that opens a turn detail, as the kernel does: a call whose
/// result is an error carries only the text stored for the model.
pub(crate) fn answer_turn_detail(app: &mut crate::app::VfWebApp) {
    let Some(request) = app.take_turn_detail_request() else { return };
    let nodes = crate::bridge::turn_detail::turn_nodes(&app.state, request.turn);
    let body = crate::bridge::turn_detail::preview(&app.state, &nodes, false).and_then(|mut view| {
        for call in view.steps.iter_mut().flat_map(|step| &mut step.tool_calls) {
            call.is_error = nodes.iter().any(|node| Some(node.id) == call.result_node_id
                && node.meta.as_ref().is_some_and(|meta| meta["is_error"] == true));
        }
        serde_json::to_string(&view).ok()
    });
    app.finish_turn_detail_request(request.generation, body.is_some(), body.unwrap_or_default());
}

/// Fixed content handles of the fixture images. The screenshot host registers a picture for
/// each before it draws.
pub const DEMO_IMAGES: [(&str, [u32; 2]); 5] = [
    ("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1", [2880, 1800]),
    ("b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2", [1080, 1920]),
    ("c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3", [1600, 1600]),
    ("d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4", [3840, 1080]),
    ("e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5e5", [1280, 720]),
];

// The first image backs the reference fixture. The square ones back the real-scale library, one per ordinal.
const STUDIO_DEMO_IMAGES: [(&str, [u32; 2]); 20] = [
    ("a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0", [896, 1152]),
    ("f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0", [1024, 1024]),
    ("f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1", [1024, 1024]),
    ("f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2", [1024, 1024]),
    ("f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3f3", [1024, 1024]),
    ("f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4", [1024, 1024]),
    ("f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5", [1024, 1024]),
    ("f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6f6", [1024, 1024]),
    ("f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7", [1024, 1024]),
    ("f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8f8", [1024, 1024]),
    ("f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9f9", [1024, 1024]),
    ("fafafafafafafafafafafafafafafafafafafafafafafafafafafafafafafafa", [1024, 1024]),
    ("fbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfbfb", [1024, 1024]),
    ("fcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfcfc", [1024, 1024]),
    ("fdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfdfd", [1024, 1024]),
    ("fefefefefefefefefefefefefefefefefefefefefefefefefefefefefefefefe", [1024, 1024]),
    ("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff", [1024, 1024]),
    ("e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0e0", [768, 1024]),
    ("d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0", [1024, 1024]),
    ("d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1", [1024, 1024]),
];

const TOOL_DEMO_IMAGES: [(&str, [u32; 2]); 6] = [
    ("1212121212121212121212121212121212121212121212121212121212121212", [1024, 1024]),
    ("3434343434343434343434343434343434343434343434343434343434343434", [1024, 1024]),
    ("5656565656565656565656565656565656565656565656565656565656565656", [1024, 1024]),
    ("7878787878787878787878787878787878787878787878787878787878787878", [1024, 1024]),
    ("9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a9a", [1024, 1024]),
    ("bcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbcbc", [1024, 512]),
];

pub fn all_demo_images() -> impl Iterator<Item = (&'static str, [u32; 2])> {
    DEMO_IMAGES
        .into_iter()
        .chain(STUDIO_DEMO_IMAGES)
        .chain(TOOL_DEMO_IMAGES)
}

const DEMO_NAMES: [&str; 5] = [
    "m5u-session-light.png",
    "phone-table-selection.png",
    "glass-depth-grid.png",
    "截图-宽屏面板-2026-12-14-最终版本.png",
    "pulse-bar.png",
];

fn demo_attachment(i: usize, state: AttachmentUploadState) -> DraftAttachment {
    let (hash, size) = DEMO_IMAGES[i % DEMO_IMAGES.len()];
    DraftAttachment {
        id: format!("demo-att-{i}"),
        name: DEMO_NAMES[i % DEMO_NAMES.len()].to_owned(),
        mime: "image/png".to_owned(),
        byte_len: 184_000 + i as u64 * 91_000,
        state,
        size: Some(size),
        preview: Some(hash.to_owned()),
    }
}

fn ready() -> AttachmentUploadState {
    AttachmentUploadState::Ready { recipe_hash: String::new() }
}

fn stream_attachment(i: usize) -> StreamAttachment {
    let (hash, size) = DEMO_IMAGES[i % DEMO_IMAGES.len()];
    StreamAttachment {
        name: DEMO_NAMES[i % DEMO_NAMES.len()].to_owned(),
        content_hash: hash.to_owned(),
        mime: "image/png".to_owned(),
        size: Some(size),
        byte_len: 184_000 + i as u64 * 91_000,
    }
}

fn demo_model(id: &str, status: serde_json::Value) -> PathModelOption {
    let mut v = status;
    v["id"] = serde_json::Value::String(id.to_owned());
    v["efforts"] = serde_json::json!([]);
    serde_json::from_value(v).unwrap_or(PathModelOption {
        id: id.to_owned(),
        efforts: Vec::new(),
        status: Default::default(),
    })
}

/// Three models in the three states a server reports, one of them reading images.
fn demo_catalog(busy: bool) -> (Vec<PathModelOption>, Option<u64>, String) {
    (
        vec![
            demo_model("Qwen3.8-27B", serde_json::json!({
                "state": "loaded", "resident_wired_bytes": 21_400_000_000u64,
                "active_lanes": u64::from(busy), "input_modalities": ["text"]})),
            demo_model("Qwen3.8-VL-32B", serde_json::json!({
                "state": "loaded", "resident_wired_bytes": 26_800_000_000u64,
                "active_lanes": 0, "input_modalities": ["text", "image"]})),
            demo_model("Qwen4-35B-A3B", serde_json::json!({
                "state": "loading", "load_progress_pct": 37.0, "input_modalities": ["text", "image"]})),
            demo_model("DeepSeek-V4.1-Terminus-Long-Context-Preview", serde_json::json!({
                "state": "cold", "input_modalities": ["text"]})),
        ],
        Some(192_000_000_000),
        "Qwen3.8-27B".to_owned(),
    )
}

fn with_selected(
    (models, wired, _): (Vec<PathModelOption>, Option<u64>, String),
    selected: &str,
) -> (Vec<PathModelOption>, Option<u64>, String) {
    (models, wired, selected.to_owned())
}

/// Context lines and the last call's usage. `cached` is the cache read of that call, `None`
/// when no call ran.
fn demo_context(cached: Option<u64>, window: bool, pending: bool) -> (PathContext, Option<PathUsage>) {
    let ctx = serde_json::json!({
        "model": "Qwen3.8-27B",
        "used": 540_000,
        "window": if window { serde_json::json!(1_048_576) } else { serde_json::Value::Null },
        "effective": if window { serde_json::json!(629_145) } else { serde_json::Value::Null },
        "ratio": 60,
        "reserve": 16_384,
        "source": "default",
        "pending": if pending { serde_json::json!({"ratio": 80}) } else { serde_json::Value::Null },
    });
    let usage = cached.map(|read| PathUsage {
        used: 540_000,
        size: window.then_some(1_048_576),
        window_source: None,
        input_tokens: Some(533_000 - read),
        output_tokens: Some(1_800),
        cache_read_tokens: Some(read),
        cache_write_tokens: Some(7_000),
        ..PathUsage::default()
    });
    (serde_json::from_value(ctx).unwrap_or_else(|_| unreachable_context()), usage)
}

fn unreachable_context() -> PathContext {
    PathContext {
        model: String::new(),
        used: None,
        window: None,
        soft: None,
        hard: None,
        effective: None,
        cap: None,
        ratio: 60,
        reserve: 0,
        source: String::new(),
        pending: None,
        limits_error: None,
    }
}

/// The deterministic scenes of the engine, cache and image slice.
fn load_engine_and_media_demo(name: &str) -> Option<DemoOverride> {
    let active = || load_demo("active", ThemeMode::Light);
    let idle = || DemoOverride {
        pulse: None,
        ..active()
    };
    // The tray scenes pick the model that reads images, except the one that shows it cannot.
    let tray = |atts: Vec<DraftAttachment>| DemoOverride {
        draft_attachments: Some(atts),
        catalog: Some(with_selected(demo_catalog(false), "Qwen3.8-VL-32B")),
        ..idle()
    };
    let mut demo = match name {
        "tray-attach-1" => tray(vec![demo_attachment(0, ready())]),
        "tray-attach-5-scroll" => tray((0..12).map(|i| demo_attachment(i, ready())).collect()),
        "tray-attach-uploading" => tray(vec![
            demo_attachment(0, ready()),
            demo_attachment(1, AttachmentUploadState::Uploading { progress_pct: 42 }),
        ]),
        "tray-attach-failed" => tray(vec![
            demo_attachment(0, ready()),
            demo_attachment(2, AttachmentUploadState::Failed { message: "HTTP 413".to_owned() }),
        ]),
        "tray-attach-unsupported" => DemoOverride {
            catalog: Some(demo_catalog(false)),
            ..tray(vec![demo_attachment(0, ready()), demo_attachment(4, ready())])
        },
        "stream-tool-image" | "stream-tool-image-folded" | "stream-tool-image-viewer" => DemoOverride {
            turns: Vec::new(),
            viewer: (name == "stream-tool-image-viewer").then_some((3, 0, false, false)),
            session_title: "Mountain landscape".into(),
            ..idle()
        },
        "stream-thumbs" | "viewer-fit" | "viewer-100" | "lightbox-compare-2up" | "lightbox-compare-4up" | "lightbox-compare-zoom" => {
            let mut d = idle();
            if let Some(first) = d.turns.first_mut() {
                first.prompt = "Compare the light session against these captures and list what is still off.".to_owned();
                let count = if name == "lightbox-compare-2up" { 2 } else { 4 };
                first.attachments = (0..count).map(stream_attachment).collect();
            }
            d.viewer = match name {
                "viewer-fit" => Some((1, 0, false, false)),
                "viewer-100" => Some((1, 0, true, false)),
                "lightbox-compare-2up" | "lightbox-compare-4up" => Some((1, 0, false, true)),
                "lightbox-compare-zoom" => Some((1, 0, true, true)),
                _ => None,
            };
            d
        }
        "model-menu-3-states" => DemoOverride {
            draft_attachments: Some(vec![demo_attachment(0, ready())]),
            catalog: Some(demo_catalog(false)),
            model_menu_open: true,
            ..idle()
        },
        "model-menu-no-state" => DemoOverride {
            catalog: Some((
                vec![demo_model("gpt-6.2", serde_json::json!({})), demo_model("claude-opus", serde_json::json!({}))],
                None,
                "gpt-6.2".to_owned(),
            )),
            model_menu_open: true,
            ..idle()
        },
        "model-menu-evict-busy" => DemoOverride {
            catalog: Some(demo_catalog(true)),
            model_menu_open: true,
            ..active()
        },
        "launchpad-resident" => {
            let mut d = load_demo("empty", ThemeMode::Light);
            d.catalog = Some(demo_catalog(false));
            d.models = Vec::new();
            d
        }
        "launchpad-ws-hover" => {
            let mut d = load_demo("empty", ThemeMode::Light);
            d.hovered = vec!["launchpad:workspace_edit".to_owned()];
            d
        }
        "launchpad-ws-edit" => {
            let mut d = load_demo("empty", ThemeMode::Light);
            d.workspace_editor = Some(crate::app::WorkspaceEditorState {
                text: "~/Source/v".to_owned(),
                edited: true,
                fetched_dirs: vec![
                    crate::launchpad::WorkspaceCandidate {
                        path: "/Users/lin/.vesperforge".to_owned(),
                        display: "~/.vesperforge".to_owned(),
                        selectable: false,
                    },
                    crate::launchpad::WorkspaceCandidate {
                        path: "/Users/lin/Source/vesperforge".to_owned(),
                        display: "~/Source/vesperforge".to_owned(),
                        selectable: true,
                    },
                    crate::launchpad::WorkspaceCandidate {
                        path: "/Users/lin/Source/vector-bench".to_owned(),
                        display: "~/Source/vector-bench".to_owned(),
                        selectable: true,
                    },
                ],
                next_seq: 1,
                applied_seq: 1,
                selected: 1,
                selection_active: true,
                submitting_since_ms: None,
                error: None,
            });
            d
        }
        "launchpad-ws-error" => {
            let mut d = load_demo("empty", ThemeMode::Light);
            d.workspace_editor = Some(crate::app::WorkspaceEditorState {
                text: "~/Source/missing-dir".to_owned(),
                edited: true,
                fetched_dirs: Vec::new(),
                next_seq: 1,
                applied_seq: 1,
                selected: 0,
                selection_active: false,
                submitting_since_ms: None,
                error: Some("No such directory".to_owned()),
            });
            d
        }
        "launchpad-empty-config" => {
            let mut d = load_demo("empty", ThemeMode::Light);
            d.models = Vec::new();
            d.catalog = None;
            d.empty_catalog_page = Some(crate::state::ModelCatalogPage {
                models: Vec::new(),
                wired_limit_bytes: None,
                reachable: true,
                error: None,
                models_dir: None,
                endpoint: Some("http://127.0.0.1:8080/v1".to_owned()),
                config_path: Some("/Users/lin/.vesperforge/vesperforge.toml".to_owned()),
            });
            d
        }
        "launchpad-unreachable" => {
            let mut d = load_demo("empty", ThemeMode::Light);
            d.models = Vec::new();
            d.catalog = None;
            d.empty_catalog_page = Some(crate::state::ModelCatalogPage {
                models: Vec::new(),
                wired_limit_bytes: None,
                reachable: false,
                error: Some("connection refused".to_owned()),
                models_dir: None,
                endpoint: Some("http://127.0.0.1:8080/v1".to_owned()),
                config_path: None,
            });
            d
        }
        "ctx-popover-full" => DemoOverride {
            context: Some(demo_context(Some(507_000), true, false)),
            context_popover_open: true,
            ..idle()
        },
        "ctx-popover-no-kv" => DemoOverride {
            context: Some(demo_context(None, true, false)),
            context_popover_open: true,
            ..idle()
        },
        "ctx-popover-zero" => DemoOverride {
            context: Some(demo_context(Some(0), true, false)),
            context_popover_open: true,
            ..idle()
        },
        "ctx-popover-off" => DemoOverride {
            context: Some(demo_context(Some(507_000), true, false)),
            cache_probe: Some(crate::state::CacheProbeStatus::Disabled),
            context_popover_open: true,
            ..idle()
        },
        "host-menu" => DemoOverride {
            host_menu_open: true,
            right_stage: RightStageMode::Details,
            ..idle()
        },
        "host-menu-switch-on" => DemoOverride { host_menu_open: true, ..idle() },
        "host-menu-sign-out" => DemoOverride {
            host_menu_open: true,
            can_sign_out: true,
            ..idle()
        },
        "host-menu-reconnecting" => DemoOverride {
            host_menu_open: true,
            connection: Some(crate::state::ConnectionStatus::Reconnecting { retry_in_s: 4 }),
            ..idle()
        },
        "host-menu-sign-in" => DemoOverride {
            host_menu_open: true,
            connection: Some(crate::state::ConnectionStatus::AuthRequired),
            ..idle()
        },
        "host-menu-services" => DemoOverride {
            host_menu_open: true,
            service_health_menu: true,
            ..idle()
        },
        "host-menu-plugins" | "host-menu-plugin-overflow" => DemoOverride {
            host_menu_open: true,
            plugin_failures: true,
            ..idle()
        },
        "ctx-popover-no-window" => DemoOverride {
            context: Some(demo_context(None, false, false)),
            context_popover_open: true,
            ..idle()
        },
        "handoff-done" => {
            let mut d = idle();
            if let Some(turn) = d.turns.last_mut() {
                turn.blocks.push(TurnBlock::Summary {
                    node_id: 900, text: "## Goal and acceptance\nKeep the retry limit in the config file.".to_owned(),
                    tokens: Some((540_000, 2_100)), handoff: None,
                });
            }
            DemoOverride { context: Some(demo_context(Some(507_000), true, false)), ..d }
        }
        "handoff-failed" | "handoff-writing" => DemoOverride {
            context: Some(demo_context(Some(507_000), true, false)),
            ..idle()
        },
        "ctx-popover-pending" => DemoOverride {
            context: Some(demo_context(Some(507_000), true, true)),
            context_popover_open: true,
            ..active()
        },
        _ => return None,
    };
    demo.state_name = name.to_owned();
    if demo.catalog.is_none() && demo.models.is_empty() && demo.empty_catalog_page.is_none() {
        demo.catalog = Some(demo_catalog(false));
    }
    Some(demo)
}

pub fn build_demo_sessions() -> SessionListView {
    let mut view = SessionListView::default();
    // Anchor at 2026-12-16 12:00:00 UTC so relative times match golden shot:
    // 2h, Thu (failed), Fri, Dec 9, Dec 8.
    let anchor: i64 = 1_797_422_400_000;
    let hr: i64 = 3_600_000;
    let day: i64 = 86_400_000;
    let rows = vec![
        SessionSummary {
            uid: "demo-fetch".to_owned(),
            workspace: "vesperforge".to_owned(),
            source_workspace: None,
            title: "fetch retry backoff".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 2,
            preview: String::new(),
            status: SessionStatus::Running,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: anchor,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-cli".to_owned(),
            workspace: "vesperforge".to_owned(),
            source_workspace: None,
            title: "Port CLI flags to derive".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::AsksYou,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: anchor - 60_000,
            team: None,
            isolation: Some(vf_harness_proto::workspace::IsolationKind::Worktree),
        },
        SessionSummary {
            uid: "demo-sched".to_owned(),
            workspace: "vesperforge".to_owned(),
            source_workspace: None,
            title: "Explain scheduler admission".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: anchor - 2 * hr,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-glass".to_owned(),
            workspace: "vesperforge".to_owned(),
            source_workspace: None,
            title: "Glass alignment check".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Failed,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: anchor - 6 * day,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-cold".to_owned(),
            workspace: "vesperforge".to_owned(),
            source_workspace: None,
            title: "Profile cold start".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: anchor - 5 * day,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-mob".to_owned(),
            workspace: "northstar".to_owned(),
            source_workspace: None,
            title: "Mobile table selection".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: anchor - 7 * day,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-index".to_owned(),
            workspace: "northstar".to_owned(),
            source_workspace: None,
            title: "index export bench".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: anchor - 8 * day,
            team: None,
            isolation: None,
        },
    ];
    view.rows = rows;
    view.loaded_at_ms = anchor as u64 + 12_000;
    view.sync_order();
    view.loaded = true;
    view
}

pub struct RailFixture {
    pub drawer: bool,
    pub session: Option<vf_harness_proto::tree::SessionMeta>,
}

pub fn configure_rail_fixture(name: &str, view: &mut SessionListView) -> Option<RailFixture> {
    let source = "/home/lin/Code/app/web";
    let other = "/home/lin/Code/lib/web";
    let mut fixture = RailFixture { drawer: true, session: None };
    match name {
        "rail-groups" | "rail-groups-collapsed" => {
            let updated_ms = view.loaded_at_ms as i64 - 12_000;
            let row = |uid: &str, workspace: &str, title: &str, status| SessionSummary {
                uid: uid.to_owned(),
                workspace: workspace.to_owned(),
                source_workspace: None,
                title: title.to_owned(),
                archived: false,
                meta_rev: 1,
                branch_count: 1,
                preview: String::new(),
                status,
                running_jobs: 0,
                run_started_ms: None,
                updated_ms,
                team: None,
                isolation: None,
            };
            let worktree = |uid, path, title| SessionSummary {
                source_workspace: Some(source.to_owned()),
                isolation: Some(vf_harness_proto::workspace::IsolationKind::Worktree),
                ..row(uid, path, title, SessionStatus::Idle)
            };
            view.rows = vec![
                row("demo-cli", source, "Review migration plan", SessionStatus::AsksYou),
                SessionSummary {
                    run_started_ms: Some(updated_ms),
                    ..row("demo-fetch", source, "Retry failed fetches", SessionStatus::Running)
                },
                row("demo-unknown-run", source, "Build the plugin", SessionStatus::Running),
                row("demo-sched", source, "Explain scheduler admission", SessionStatus::Idle),
                worktree("demo-worktree", "/tmp/admission-check", "Check admission thresholds"),
                worktree("demo-worktree-two", "/tmp/admission-retries", "Tune admission retries"),
                row("demo-glass", other, "Glass alignment check", SessionStatus::Failed),
                row("demo-cold", other, "Profile cold start", SessionStatus::Idle),
                SessionSummary {
                    running_jobs: 2,
                    ..row("demo-index", other, "Index export bench", SessionStatus::Idle)
                },
                row("demo-mob", "/home/lin/Code/tools", "Table selection", SessionStatus::Idle),
            ];
            view.seen.insert("demo-cold".to_owned(), updated_ms - 1);
            if name == "rail-groups-collapsed" {
                view.collapsed.insert(other.to_owned());
            }
            fixture.session = Some(rail_fixture_session("demo-sched", source, false));
            view.sync_order();
        }
        "rail-archive-collapsed" | "rail-archive-loading" | "rail-archive-menu"
        | "rail-archive-open" | "rail-archive-session" | "rail-archive-undo" => {
            let mut archived = view.row("demo-glass")?.clone();
            archived.archived = true;
            view.apply_update(archived.clone());
            view.archived_open = !matches!(name, "rail-archive-collapsed" | "rail-archive-undo");
            view.archived_loading = name == "rail-archive-loading";
            if view.archived_loading {
                view.archived_rows.clear();
            }
            if name == "rail-archive-menu" {
                view.menu = Some(archived.uid.clone());
            }
            if name == "rail-archive-session" {
                fixture.drawer = false;
                fixture.session = Some(rail_fixture_session(&archived.uid, &archived.workspace, true));
            }
        }
        _ => return None,
    }
    Some(fixture)
}

fn rail_fixture_session(uid: &str, workspace_root: &str, archived: bool) -> vf_harness_proto::tree::SessionMeta {
    vf_harness_proto::tree::SessionMeta {
        uid: uid.to_owned(),
        workspace_root: workspace_root.to_owned(),
        title: String::new(),
        active_branch: "main".to_owned(),
        created_ms: 0,
        archived,
    }
}

/// Loads a fixture by name. The queue, rewind, stream and export fixtures build on `active`.
pub fn load_demo(name: &str, mode: ThemeMode) -> DemoOverride {
    if name.starts_with("plugin-view-") {
        let mut demo = load_demo("active", mode);
        demo.state_name = name.to_owned();
        demo.pulse = if name == "plugin-view-studio-gallery-full" {
            load_demo("image-generating", mode).pulse
        } else { None };
        demo.right_stage = RightStageMode::PluginPanel { plugin_id: "studio".into(), view_id: "gallery".into(), param: None };
        return demo;
    }
    let base_scene = match name {
        "deck-button-pressed" => Some("empty"),
        "rollback-button-focused" => Some("hover-four-classes"),
        _ => None,
    };
    if let Some(base_scene) = base_scene {
        let mut demo = load_demo(base_scene, mode);
        demo.state_name = name.to_owned();
        return demo;
    }
    if name == "approval-deny-and-steer" {
        let mut demo = load_demo("approval-plain", mode);
        demo.state_name = name.to_owned();
        demo.draft = Some(BranchDraft { text: "Run only the deck tests first".to_owned(), ..BranchDraft::default() });
        return demo;
    }
    if let Some(demo) = load_plan_and_ask_demo(name) {
        return demo;
    }
    if let Some(demo) = load_engine_and_media_demo(name) {
        return demo;
    }
    if let Some(demo) = load_review_demo(name, mode) {
        return demo;
    }
    if name == "cjk-mixed-prose" {
        let mut demo = base(mode);
        demo.state_name = name.to_owned();
        demo.session_title = "简体中文排版检查".to_owned();
        demo.pulse = None;
        demo.branch_count = 1;
        demo.changed_files.clear();
        demo.turns.truncate(1);
        let turn = &mut demo.turns[0];
        turn.prompt = "怎样使用Qwen3.8模型检查简体中文的字形和标点？".to_owned();
        turn.blocks = vec![TurnBlock::Prose(
            "直、骨、置：Qwen3.8。\n\n\
             先在相同的窗口宽度下使用Qwen3.8模型，再检查多行文字（包括引号和括号）。\n\n\
             | 项目 | 检查内容 |\n| --- | --- |\n| 字形 | 直、骨、置 |\n| 标点 | 「正文」 |\n\n\
             ```text\nmodel = Qwen3.8\nlocale = zh-CN # 简体中文\n```".to_owned(),
        )];
        turn.ends_ms.clear();
        return demo;
    }
    if name == "markdown-heading-code" {
        let mut demo = base(mode);
        demo.state_name = name.to_owned();
        demo.pulse = None;
        demo.turns.truncate(1);
        let turn = &mut demo.turns[0];
        turn.prompt = "Summarize the retry policy.".to_owned();
        turn.blocks = vec![TurnBlock::Prose(
            "# Retry with `fetch()`\n\n\
             | Result | Retry |\n\
             | --- | --- |\n\
             | Timeout | Yes |\n\
             | Invalid request | No |\n\n\
             - Wait 200 ms before the first retry.\n\
             - Stop after three attempts.".to_owned(),
        )];
        turn.ends_ms.clear();
        return demo;
    }
    let typing = || BranchDraft {
        text: "Keep the old timeout as the first delay".to_owned(),
        ..BranchDraft::default()
    };
    let with_queue = |n: usize, paused: bool, editing: bool| BranchDraft {
        queued: queued(n),
        sent_steers: if n == 1 && !paused {
            vec![SentSteerItem {
                op_id: "op-1".to_owned(),
                text: "Prefer jitter over a fixed delay".to_owned(),
                confirmed: true,
            }]
        } else {
            Vec::new()
        },
        queue_paused: paused,
        editing_queue_id: editing.then(|| "q-1".to_owned()),
        text: if editing { queued(2)[1].text.clone() } else { String::new() },
        ..BranchDraft::default()
    };
    let mut demo = match name {
        "tray-queue-1" => DemoOverride { draft: Some(with_queue(1, false, false)), ..base(mode) },
        "tray-queue-3" => DemoOverride { draft: Some(with_queue(3, false, false)), ..base(mode) },
        "tray-queue-6-fold" => DemoOverride { draft: Some(with_queue(6, false, false)), ..base(mode) },
        "tray-queue-6-open" => DemoOverride { draft: Some(with_queue(8, false, false)), queue_expanded: true, ..base(mode) },
        "tray-queue-paused" => DemoOverride { draft: Some(with_queue(2, true, false)), pulse: None, ..base(mode) },
        "tray-queue-editing" => DemoOverride { draft: Some(with_queue(3, false, true)), ..base(mode) },
        "tray-queue-and-attach" => DemoOverride {
            draft: Some(BranchDraft {
                attachments: queued(2)[1].attachments.clone(),
                ..with_queue(3, false, false)
            }),
            ..base(mode)
        },
        "deck-running-typing" => DemoOverride { draft: Some(typing()), ..base(mode) },
        "deck-running-empty" => base(mode),
        "image-generating" | "image-queued" => {
            let (stage, target) = if name == "image-generating" {
                crate::pulse::backend_wait("denoising", None, Some((12, 50)))
            } else {
                crate::pulse::backend_wait("queued", Some(3), None)
            };
            DemoOverride {
                pulse: Some(PulseState::WaitingJob { stage, target, elapsed_ms: 2300 }),
                ..base(mode)
            }
        }
        "prefill-unreported" => DemoOverride {
            pulse: Some(PulseState::Prefilling {
                progress: None,
                tok_s: None,
                sparkline: Vec::new(),
                cached_percent: Some(90),
                elapsed_s: 1.2,
            }),
            ..base(mode)
        },
        "rewind-no-files-toast" => DemoOverride {
            pulse: None,
            draft: Some(BranchDraft {
                text: "Add a retry with backoff to fetch() and keep the tests green.".to_owned(),
                ..BranchDraft::default()
            }),
            undo_toast: Some(("Rewound".to_owned(), "Undo".to_owned())),
            ..base(mode)
        },
        "rollback-conflict-drawer" => {
            let mut plan = rewind_plan(false);
            if let Some(file) = plan["files"].as_array_mut().and_then(|files| files.first_mut()) {
                file["status"] = serde_json::json!("conflict");
            }
            DemoOverride { pulse: None, rollback_plan: Some(plan), ..base(mode) }
        }
        "host-menu-rollback" => DemoOverride {
            pulse: None,
            rollback_plan: Some(rewind_plan(false)),
            host_menu_open: true,
            ..base(mode)
        },
        // One hover of each class: a segment, the outlined and the solid button, and the scrim.
        "hover-four-classes" => DemoOverride {
            pulse: None,
            rollback_plan: Some(rewind_plan(false)),
            hovered: ["rollback:cancel", "rollback:apply", "rollback:noop"]
                .map(str::to_owned)
                .to_vec(),
            ..base(mode)
        },
        "dialog-host-menu" | "dialog-keycap" | "dialog-trust-error" | "dialog-trust-error-long" => DemoOverride {
            pulse: None,
            trust_dialog: true,
            trust_error: name == "dialog-trust-error",
            trust_error_long: name == "dialog-trust-error-long",
            host_menu_open: name == "dialog-host-menu",
            ..base(mode)
        },
        "tree-reply-heading" | "tree-steps" | "tree-long-title" | "tree-rewind-plain" | "tree-rewind-other-line" => {
            DemoOverride { pulse: None, ..base(mode) }
        }
        "work-row-open" => DemoOverride { pulse: None, turns: work_turns(), open_work: vec![(1, 0)], ..base(mode) },
        "step-durations" => DemoOverride { pulse: None, turns: work_turns(), ..base(mode) },
        "rail-archive-undo" => DemoOverride {
            pulse: None,
            undo_toast: Some(("Archived".to_owned(), "Undo".to_owned())),
            ..base(mode)
        },
        "rail-archive-session" => DemoOverride {
            pulse: None,
            session_title: "Glass alignment check".to_owned(),
            ..base(mode)
        },
        "rail-archive-collapsed" | "rail-archive-loading" | "rail-archive-open" | "rail-archive-menu"
        | "rail-groups" | "rail-groups-collapsed" => DemoOverride { pulse: None, ..base(mode) },
        "rail-menu-export" => DemoOverride { pulse: None, rail_menu: Some("demo-fetch".to_owned()), ..base(mode) },
        _ => return load_base_demo(name, mode),
    };
    demo.state_name = name.to_owned();
    demo
}

fn base(mode: ThemeMode) -> DemoOverride {
    load_base_demo("active", mode)
}

fn load_base_demo(name: &str, mode: ThemeMode) -> DemoOverride {
    let base_models = vec![
        LaunchpadModelItem {
            id: "qwen38-27b".to_owned(),
            name: "Qwen3.8-27B".to_owned(),
            residency: Some(ModelResidency::Hot {
                context_label: "1M".to_owned(),
            }),
            selected: true,
            resident_gb: None,
            unload_blocked: None,
        },
        LaunchpadModelItem {
            id: "qwen4-35b".to_owned(),
            name: "Qwen4-35B-A3B".to_owned(),
            residency: Some(ModelResidency::Loading { percent: Some(62.0) }),
            selected: false,
            resident_gb: None,
            unload_blocked: None,
        },
        LaunchpadModelItem {
            id: "deepseek-v4".to_owned(),
            name: "DeepSeek-V4.1".to_owned(),
            residency: Some(ModelResidency::Cold),
            selected: false,
            resident_gb: None,
            unload_blocked: None,
        },
    ];

    match name {
        "empty" => DemoOverride {
            active: true,
            state_name: "empty".to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "New session".to_owned(),
            branch_name: "main".to_owned(),
            branch_count: 1,
            empty_state: true,
            starters: vec![
                StarterAction::ReviewModified { count: 3 },
                StarterAction::ResumeSession {
                    uid: "demo-fetch".to_owned(),
                    title: "fetch retry backoff".to_owned(),
                },
                StarterAction::SlashCommand {
                    cmd: "/bench".to_owned(),
                },
                StarterAction::SlashCommand {
                    cmd: "/release-notes".to_owned(),
                },
            ],
            models: base_models,
            ..Default::default()
        },
        "approval-device" | "approval-plain" | "approval-split" | "approval-split-menu" | "approval-split-menu-bottom" => {
            let device = name == "approval-device";
            let split = !device && name != "approval-plain";
            let mut turns_in = Vec::new();
            if name == "approval-split-menu-bottom" {
                for idx in 0..3_i64 {
                    let base = 100 + idx * 10;
                    turns_in.push(DemoTurn {
                        node_id: base,
                        is_fork: false,
                        is_live: false,
                        is_error: false,
                        is_approval: false,
                        prompt: "Audit the stream layout and scroll metrics.".to_owned(),
                        attachments: Vec::new(),
                        sibling_idx: 1,
                        sibling_total: 1,
                        steps: vec![
                            StreamStepRow {
                                thought_s: Some(3),
                                node_id: base + 1,
                                detail: "Checked stream cards and deck clearance.".to_owned(),
                            },
                        ],
                        prose: "Verified that the stream axis reserves 28px above the Command Deck.\n\nWhen an approval card sits at the bottom of the scroll viewport, the split dropdown flips upward above the button so the Deck never covers it.\n\nNext I will run the web crate unit test suite to verify the hit-test order on the Overlay layer.".to_owned(),
                        trailing_prose: "Ready to run the test command.".to_owned(),
                        show_caret: false,
                        caret_alpha: 0.0,
                        receipt: Some(demo_receipt(4_100, Some(1_700.0), Some(49.2), None)),
                        cards: Vec::new(),
                    });
                }
            }
            turns_in.push(DemoTurn {
                node_id: 1,
                is_fork: false,
                is_live: false,
                is_error: false,
                is_approval: true,
                prompt: if device { "Lock the front door." } else { "Run the web crate unit tests." }.to_owned(),
                attachments: Vec::new(),
                sibling_idx: 1,
                sibling_total: 1,
                steps: Vec::new(),
                prose: String::new(),
                trailing_prose: String::new(),
                show_caret: false,
                caret_alpha: 0.0,
                receipt: None,
                cards: vec![StreamCard::Approval {
                    reason: device.then(|| "lock always asks".into()),
                    approval_id: "appr-1".to_owned(),
                    who: if device { "ha_call_service" } else { "bash" }.to_owned(),
                    scope_tags: if device { Vec::new() } else { vec!["bash".to_owned()] },
                    preview: if device {
                        crate::bridge::build_approval_preview("ha_call_service",
                            &serde_json::json!({"entity_id":"lock.front_door","service":"lock"}), None)
                    } else {
                        crate::stream::ApprovalPreview::command("cargo test -p vf-web")
                    },
                    armed: true,
                    session_rule: split.then(|| vf_harness_proto::events::SessionRuleView {
                        id: "cmd:cargo test".to_owned(),
                        kind: vf_harness_proto::events::SessionRuleKind::Command,
                        label: "cargo test".to_owned(),
                    }),
                }],
            });
            DemoOverride {
                active: true,
                state_name: name.to_owned(),
                workspace_name: "vesperforge".to_owned(),
                workspace_path: "~/Source/Vesperforge".to_owned(),
                session_title: "Scoped approval check".to_owned(),
                branch_name: "main".to_owned(),
                branch_count: 1,
                models: base_models,
                turns: demo_turns(turns_in),
                ..Default::default()
            }
        }
        "perm-menu-rules" | "step-rule-marker" | "at-empty-query" | "at-files" | "at-folder-drill"
        | "slash-with-skills" | "prompt-with-mentions" => {
            let prompt_text = if name == "prompt-with-mentions" {
                "Inspect @crates/vf-web/src/app.rs:L42-47 and run /audit".to_owned()
            } else {
                "Review the web mentions and approval UI.".to_owned()
            };
            let turn = DemoTurn {
                node_id: 1,
                is_fork: false,
                is_live: false,
                is_error: false,
                is_approval: false,
                prompt: prompt_text,
                attachments: Vec::new(),
                sibling_idx: 1,
                sibling_total: 1,
                steps: Vec::new(),
                prose: "Checked the layout and rule markers.".to_owned(),
                trailing_prose: String::new(),
                show_caret: false,
                caret_alpha: 0.0,
                receipt: None,
                cards: Vec::new(),
            };
            let mut turns = demo_turns(vec![turn]);
            if name == "step-rule-marker"
                && let Some(first) = turns.first_mut()
            {
                first.blocks.insert(
                    0,
                    TurnBlock::Tool(crate::stream::ToolStep {
                        node_id: 10,
                        tool: "bash".to_owned(),
                        summary: "cargo test -p vf-web".to_owned(),
                        status: crate::stream::ToolStatus::Done,
                        duration_ms: Some(420),
                        output: "ok".to_owned(),
                        changed: None,
                        approved_by_rule: Some("cargo test".to_owned()),
                        policy_blocked: false,
                        sandbox: None,
                        sandbox_allowed_once: false,
                        request_preview: None,
                        plugin_page: None,
                        live_tail: None,
                        started_ms: 0,
                    }),
                );
            }
            DemoOverride {
                active: true,
                state_name: name.to_owned(),
                workspace_name: "vesperforge".to_owned(),
                workspace_path: "~/Source/Vesperforge".to_owned(),
                session_title: "Mentions and rules".to_owned(),
                branch_name: "main".to_owned(),
                branch_count: 1,
                models: base_models,
                turns,
                ..Default::default()
            }
        }
        "cmdk-prefix-slash" | "cmdk-prefix-at" => DemoOverride {
            active: true,
            state_name: name.to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "Symbol convergence".to_owned(),
            branch_name: "main".to_owned(),
            branch_count: 1,
            models: base_models,
            palette_open: true,
            palette_query: if name == "cmdk-prefix-slash" { "/".to_owned() } else { "@".to_owned() },
            palette_items: vec![
                PaletteItem {
                    group: PaletteGroup::Commands,
                    title: "/rewind".to_owned(),
                    tag: None,
                    residency: None,
                    right_meta: None,
                    action: "palette:slash".to_owned(),
                    payload: "/rewind".to_owned(),
                },
                PaletteItem {
                    group: PaletteGroup::Commands,
                    title: "/audit".to_owned(),
                    tag: None,
                    residency: None,
                    right_meta: None,
                    action: "palette:slash".to_owned(),
                    payload: "/audit".to_owned(),
                },
                PaletteItem {
                    group: PaletteGroup::Files,
                    title: "web/crates/vf-web/src/app.rs".to_owned(),
                    tag: None,
                    residency: None,
                    right_meta: None,
                    action: "composer:insert_mention".to_owned(),
                    payload: "@web/crates/vf-web/src/app.rs".to_owned(),
                },
                PaletteItem {
                    group: PaletteGroup::Members,
                    title: "Lead".to_owned(),
                    tag: None,
                    residency: None,
                    right_meta: None,
                    action: "composer:insert_mention".to_owned(),
                    payload: "@Lead".to_owned(),
                },
            ],
            ..Default::default()
        },
        "command-running" => {
            let cmd = "cargo test --manifest-path web/Cargo.toml -p vf-web --lib";
            DemoOverride {
                active: true,
                state_name: "command-running".to_owned(),
                workspace_name: "vesperforge".to_owned(),
                workspace_path: "~/Source/Vesperforge".to_owned(),
                session_title: "Run web unit tests".to_owned(),
                branch_name: "main".to_owned(),
                branch_count: 1,
                pulse: Some(PulseState::RunningTool {
                    command: cmd.to_owned(),
                    elapsed_s: 4.0,
                }),
                turns: demo_turns(vec![DemoTurn {
                    node_id: 1,
                    is_fork: false,
                    is_live: true,
                    is_error: false,
                    is_approval: false,
                    prompt: "Run the web crate unit tests and check layout assertions.".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 1,
                    sibling_total: 1,
                    steps: Vec::new(),
                    prose: String::new(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: None,
                    cards: vec![StreamCard::Command {
                        call_node_id: 201,
                        job: None,
                        cmd: cmd.to_owned(),
                        passed_label: None,
                        elapsed: "4s".to_owned(),
                        running: true,
                        tail: vec![
                            "   Compiling vf-web v0.20.0".to_owned(),
                            "    Finished `test` profile [unoptimized + debuginfo] target(s) in 2.41s".to_owned(),
                            "     Running unittests src/lib.rs (target/debug/deps/vf_web)".to_owned(),
                            "running 142 tests".to_owned(),
                        ],
                    }],
                }]),
                ..Default::default()
            }
        },
        "job-running" => DemoOverride {
            active: true,
            state_name: "job-running".to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "Background test watcher".to_owned(),
            branch_name: "main".to_owned(),
            branch_count: 1,
            turns: demo_turns(vec![DemoTurn {
                node_id: 1,
                is_fork: false,
                is_live: false,
                is_error: false,
                is_approval: false,
                prompt: "Keep the web unit tests watching in the background while I edit.".to_owned(),
                attachments: Vec::new(),
                sibling_idx: 1,
                sibling_total: 1,
                steps: Vec::new(),
                prose: String::new(),
                trailing_prose: String::new(),
                show_caret: false,
                caret_alpha: 0.0,
                receipt: None,
                cards: vec![StreamCard::Command {
                    call_node_id: 202,
                    job: Some(CommandJob {
                        id: "job-watch-1".to_owned(),
                        status: JobStatus::Running,
                        tail_base: 0,
                    }),
                    cmd: "cargo watch -x 'test --manifest-path web/Cargo.toml -p vf-web --lib'".to_owned(),
                    passed_label: None,
                    elapsed: "18s".to_owned(),
                    running: true,
                    tail: vec![
                        "[Running 'cargo test --manifest-path web/Cargo.toml -p vf-web --lib']".to_owned(),
                        "test stream::tests::stream_card_padding_and_command_header_geometry ... ok".to_owned(),
                        "test result: ok. 142 passed; 0 failed; 0 ignored".to_owned(),
                        "[Finished running. Watching for file changes...]".to_owned(),
                    ],
                }],
            }]),
            ..Default::default()
        },
        "error-recovery" => DemoOverride {
            active: true,
            state_name: "error-recovery".to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "Vision input recovery".to_owned(),
            branch_name: "main".to_owned(),
            branch_count: 1,
            turns: demo_turns(vec![DemoTurn {
                node_id: 1,
                is_fork: false,
                is_live: false,
                is_error: true,
                is_approval: false,
                prompt: "Compare against this screenshot and list what is still off.".to_owned(),
                attachments: vec![stream_attachment(0)],
                sibling_idx: 1,
                sibling_total: 1,
                steps: Vec::new(),
                prose: String::new(),
                trailing_prose: String::new(),
                show_caret: false,
                caret_alpha: 0.0,
                receipt: None,
                cards: vec![StreamCard::ErrorRecovery {
                    reason: "Qwen3.8-27B cannot inspect attached images in this turn. Switch to a vision model or remove the image and retry the request.".to_owned(),
                    code: "HTTP 501".to_owned(),
                    has_image: true,
                    retryable: false,
                }],
            }]),
            ..Default::default()
        },
        "cmdk-error" => DemoOverride {
            active: true,
            state_name: "cmdk-error".to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "Glass alignment check".to_owned(),
            branch_name: "main".to_owned(),
            branch_count: 1,
            turns: demo_turns(vec![
                DemoTurn {
                    node_id: 1,
                    is_fork: false,
                    is_live: false,
                    is_error: false,
                    is_approval: false,
                    prompt: "Check the frontend optical alignment and glass depth.".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 1,
                    sibling_total: 1,
                    steps: vec![StreamStepRow {
                        thought_s: Some(4),
                        node_id: 1,
                        detail: String::new(),
                    }],
                    prose: "Fixed optical centering in `boot.js` and the glass budget check. Context accounting now matches the pill.".to_owned(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: Some(demo_receipt(9_800, Some(2_100.0), Some(50.4), Some(88))),
                    cards: vec![
                        StreamCard::Diff {
                            file: ChangedFileSummary {
                                path: "web/boot.js".to_owned(),
                                status_char: 'M',
                                added: 18,
                                removed: 4,
                                preview_lines: Vec::new(),
                                binary: false,
                                truncated: false,
                                has_revert: true,
                            },
                            more_lines: 0,
                            expanded: false,
                        },
                        StreamCard::Diff {
                            file: ChangedFileSummary {
                                path: "web/crates/vf-web/src/state.rs".to_owned(),
                                status_char: 'M',
                                added: 20,
                                removed: 7,
                                binary: false,
                                truncated: false,
                                has_revert: true,
                                preview_lines: Vec::new(),
                            },
                            more_lines: 0,
                            expanded: false,
                        },
                    ],
                },
                DemoTurn {
                    node_id: 2,
                    is_fork: false,
                    is_live: false,
                    is_error: true,
                    is_approval: false,
                    prompt: "Compare against this screenshot and list what is still off.".to_owned(),
                    attachments: vec![stream_attachment(0)],
                    sibling_idx: 1,
                    sibling_total: 1,
                    steps: Vec::new(),
                    prose: String::new(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: None,
                    cards: vec![StreamCard::ErrorRecovery {
                        reason: "Qwen3.8-27B can't read images".to_owned(),
                        code: "HTTP 501".to_owned(),
                        has_image: true,
                        retryable: false,
                    }],
                },
            ]),
            palette_open: true,
            palette_query: "image".to_owned(),
            palette_items: vec![
                PaletteItem {
                    group: PaletteGroup::Models,
                    title: "Qwen3.8-VL-32B".to_owned(),
                    tag: Some("image".to_owned()),
                    residency: Some(ModelResidency::Hot {
                        context_label: "1M".to_owned(),
                    }),
                    right_meta: None,
                    action: "composer:select_model".to_owned(),
                    payload: "qwen-vl".to_owned(),
                },
                PaletteItem {
                    group: PaletteGroup::Models,
                    title: "Gemma-4-27B".to_owned(),
                    tag: Some("image".to_owned()),
                    residency: Some(ModelResidency::Cold),
                    right_meta: None,
                    action: "composer:select_model".to_owned(),
                    payload: "gemma-4".to_owned(),
                },
                PaletteItem {
                    group: PaletteGroup::Commands,
                    title: "Remove image and retry".to_owned(),
                    tag: None,
                    residency: None,
                    right_meta: None,
                    action: "error:remove_image_retry".to_owned(),
                    payload: String::new(),
                },
                PaletteItem {
                    group: PaletteGroup::Sessions,
                    title: "Image tiling bench".to_owned(),
                    tag: None,
                    residency: None,
                    right_meta: Some("Dec 6".to_owned()),
                    action: "sessions:open".to_owned(),
                    payload: "demo-img".to_owned(),
                },
            ],
            ..Default::default()
        },
        "team-launchpad" | "team-launchpad-permissions" | "team-launchpad-full" | "team-launchpad-no-model" => {
            let base = if name == "team-launchpad-no-model" { "launchpad-empty-config" } else { "empty" };
            let mut demo = load_demo(base, mode);
            demo.state_name = name.to_owned();
            demo.permission_full_access = name != "team-launchpad";
            demo
        },
        "team" | "team-question" | "team-retired" | "team-archived" | "at-team-members" | "team-reply" | "team-drafting" | "team-recipients" | "team-permissions"
        | "team-member-pending" | "team-member-retired" | "team-retire-confirm" | "team-archive-confirm"
        | "team-five" | "team-eight" | "team-twelve" | "team-sticky" | "team-multiple" | "team-conflict"
        | "team-context-lead-running" | "team-context-model" | "team-context-model-menu"
        | "team-activity" | "team-changes" | "team-recipients-delivery" | "team-run-outcomes"
        | "drawer-narrow-team" | "drawer-narrow-peek" | "peek-running" => {
            let raw = match name {
                "team-question" => include_str!("../../../fixtures/team/member-question.json"),
                "team-run-outcomes" => include_str!("../../../fixtures/team/tool-and-run-outcomes.json"),
                "team-recipients-delivery" => include_str!("../../../fixtures/team/recipients-and-applied-retirement.json"),
                "team-five" => include_str!("../../../fixtures/team/five-members.json"),
                "team-eight" | "team-reply" | "team-conflict" => include_str!("../../../fixtures/team/eight-members.json"),
                "team-twelve" | "team-sticky" | "team-multiple" => include_str!("../../../fixtures/team/twelve-members.json"),
                "team-retired" | "team-activity" | "team-changes" | "drawer-narrow-team" | "drawer-narrow-peek" | "team-member-pending" | "team-member-retired" | "team-retire-confirm" =>
                    include_str!("../../../fixtures/team/retired-and-answered.json"),
                "team-archived" => include_str!("../../../fixtures/team/archived.json"),
                _ => include_str!("../../../fixtures/team/running-pulse.json"),
            };
            let mut snapshot: crate::app::team::TeamSnapshot =
                serde_json::from_str(raw).expect("kernel team fixture");
            let mut catalog = None;
            if matches!(name, "team-context-model" | "team-context-model-menu" | "team-context-lead-running") {
                catalog = Some(demo_catalog(false));
                for m in &mut snapshot.members {
                    if m.session == "s-writer" {
                        m.model = Some("Qwen3.8-27B".to_owned());
                        m.context_used = Some(108_000);
                        m.context_window = Some(131_072);
                        m.context_effective = Some(78_643);
                        m.context_ratio = Some(60);
                        m.cache_read_tokens = Some(64_000);
                        m.prompt_tokens = Some(108_000);
                    } else if m.session == "s-lead" {
                        m.model = Some("Qwen4-35B-A3B".to_owned());
                        m.context_used = Some(162_000);
                        m.context_window = Some(262_144);
                        m.context_effective = Some(157_286);
                        m.context_ratio = Some(60);
                        m.cache_read_tokens = Some(98_000);
                        m.prompt_tokens = Some(162_000);
                        if name == "team-context-lead-running" {
                            m.run = Some(vf_harness_proto::team::TeamMemberRun {
                                id: 102,
                                epoch: 1,
                                status: "running".to_owned(),
                            });
                            m.activity = Some(vf_harness_proto::team::TeamMemberActivity {
                                kind: vf_harness_proto::team::TeamActivityKind::Writing,
                                summary: "Reviewing release notes".to_owned(),
                                started_ms: 1_781_532_006_000,
                            });
                        }
                    }
                }
                if name == "team-context-lead-running" {
                    snapshot.wait_for.retain(|w| w.member != "s-lead");
                }
            }
            let right_stage = match name {
                "team-retired" | "team-activity" | "drawer-narrow-team"
                | "team-context-model" | "team-context-model-menu" | "team-context-lead-running" => RightStageMode::Team,
                "team-changes" => RightStageMode::Changes,
                "drawer-narrow-peek" | "peek-running" | "team-member-pending" | "team-member-retired" | "team-conflict" => snapshot.members.iter().find(|m| {
                    match name {
                        "drawer-narrow-peek" | "team-member-pending" =>
                            m.patch_state == vf_harness_proto::team::TeamPatchState::Pending,
                        "team-conflict" => m.patch_state == vf_harness_proto::team::TeamPatchState::Conflict,
                        "team-member-retired" => m.status == "exited",
                        _ => !m.lead,
                    }
                })
                    .map_or(RightStageMode::Team, |m| RightStageMode::MemberPeek {
                        session_uid: m.session.clone(),
                    }),
                _ => RightStageMode::Closed,
            };
            DemoOverride {
                active: true,
                state_name: name.to_owned(),
                team_snapshot: Some(snapshot),
                right_stage,
                catalog,
                ..Default::default()
            }
        },
        "deck-states" => DemoOverride {
            active: true,
            state_name: "deck-states".to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "Command Deck states".to_owned(),
            branch_name: "main".to_owned(),
            branch_count: 1,
            deck_states_showcase: true,
            ..Default::default()
        },
        "launchpad-worktree-chip" | "launchpad-inplace" => {
            let mut d = load_demo("empty", mode);
            d.state_name = name.to_owned();
            d.workspace_git = true;
            d.workspace_worktree = name == "launchpad-worktree-chip";
            d
        }
        "drawer-narrow-changes" | "drawer-narrow-apply-row" | "drawer-narrow-mid"
        | "drawer-narrow-line-focused" | "changes-hunk-hover" | "changes-hunk-key-hover"
        | "changes-file-key-hover" | "changes-hunk-pending" | "changes-revert-toast"
        | "changes-revert-conflict" | "changes-revert-running" | "revert-irreversible-dialog" => {
            let mut d = load_demo("changes", mode);
            d.state_name = name.to_owned();
            // Two distinct hunks in `src/net.rs` so hunk hover, range bar, pending, and focus are clear.
            d.changed_files[0].preview_lines = vec![
                DiffPreviewLine { line_no: Some(12), sign: ' ', text: "const MAX_RETRIES: usize = 3;".to_owned(), is_hunk_sep: false },
                DiffPreviewLine { line_no: Some(13), sign: '-', text: "const BASE_MS: u64 = 100;".to_owned(), is_hunk_sep: false },
                DiffPreviewLine { line_no: Some(13), sign: '+', text: "const BASE_MS: u64 = 200;".to_owned(), is_hunk_sep: false },
                DiffPreviewLine { line_no: None, sign: ' ', text: String::new(), is_hunk_sep: true },
                DiffPreviewLine { line_no: Some(41), sign: ' ', text: "pub async fn fetch(&self, req: Request) -> Result<Response> {".to_owned(), is_hunk_sep: false },
                DiffPreviewLine { line_no: Some(42), sign: '-', text: "    self.send(req).await".to_owned(), is_hunk_sep: false },
                DiffPreviewLine { line_no: Some(42), sign: '+', text: "    let mut delay = Duration::from_millis(BASE_MS);".to_owned(), is_hunk_sep: false },
                DiffPreviewLine { line_no: Some(43), sign: '+', text: "    for _ in 0..MAX_RETRIES {".to_owned(), is_hunk_sep: false },
            ];
            d.hunk_revertable.insert(("src/net.rs".to_owned(), 0), true);
            d.hunk_revertable.insert(("src/net.rs".to_owned(), 1), true);
            // Reverting is only reachable while idle; keep the running pulse only for `changes-revert-running`.
            if matches!(
                name,
                "changes-hunk-hover"
                    | "changes-hunk-key-hover"
                    | "changes-file-key-hover"
                    | "changes-hunk-pending"
                    | "changes-revert-toast"
                    | "changes-revert-conflict"
                    | "revert-irreversible-dialog"
            ) {
                d.pulse = None;
            }
            match name {
                "drawer-narrow-line-focused" => {
                    d.focused_diff_line = Some(("src/net.rs".to_owned(), 1));
                }
                "changes-hunk-hover" => {
                    d.hovered_hit = Some("diff:line:src/net.rs:1".to_owned());
                    d.hovered.push("diff:line:src/net.rs:1".to_owned());
                }
                "changes-hunk-key-hover" => {
                    d.hovered_hit = Some("diff:revert_hunk:src/net.rs:0".to_owned());
                    d.hovered.push("diff:revert_hunk:src/net.rs:0".to_owned());
                }
                "changes-file-key-hover" => {
                    d.hovered_hit = Some("diff:revert_file:src/net.rs".to_owned());
                    d.hovered.push("diff:revert_file:src/net.rs".to_owned());
                }
                "changes-hunk-pending" => {
                    d.pending_revert = Some(("src/net.rs".to_owned(), Some(0), 0));
                }
                "changes-revert-toast" => {
                    d.undo_toast = Some(("Reverted".to_owned(), "Undo".to_owned()));
                }
                "changes-revert-conflict" => {
                    d.toast = Some((
                        "File changed on disk. Nothing reverted.".to_owned(),
                        crate::state::ToastTone::Danger,
                    ));
                }
                "changes-revert-running" => {
                    d.workspace_busy = true;
                    d.hovered_hit = Some("diff:line:src/net.rs:1".to_owned());
                    d.hovered.push("diff:line:src/net.rs:1".to_owned());
                }
                "revert-irreversible-dialog" => {
                    d.irreversible_revert_dialog = true;
                }
                _ => {}
            }
            d
        }
        "drawer-narrow-details" => {
            let mut d = load_demo("active", mode);
            d.state_name = name.to_owned();
            d.right_stage = RightStageMode::Details;
            d
        }
        "step-unsettled-details" => {
            let mut d = load_demo("step-unsettled", mode);
            d.state_name = name.to_owned();
            d.turns[0].prompt = "Add retry to fetch().".to_owned();
            d.right_stage = RightStageMode::TurnDetail { turn: 1, member_session: None };
            d
        }
        "deck-narrow-long-model" => {
            let mut d = load_demo("active", mode);
            d.state_name = name.to_owned();
            d.catalog = Some((
                vec![demo_model(
                    "Qwen3.8-27B-Instruct-256K-Q4_K_M-Speculative",
                    serde_json::json!({"state": "loaded", "resident_wired_bytes": 21_400_000_000u64}),
                )],
                Some(256_000_000_000),
                "Qwen3.8-27B-Instruct-256K-Q4_K_M-Speculative".to_owned(),
            ));
            d
        }
        "topbar-narrow-full-access" => {
            let mut d = load_demo("active", mode);
            d.state_name = name.to_owned();
            d.permission_full_access = true;
            d.branch_count = 3;
            d
        }
        "changes-3-open" | "changes-line-hover" | "changes-maximized" | "changes-apply-header"
        | "apply-preflight" | "apply-conflict" | "archive-dirty-worktree" | "archive-running-session" => {
            let mut d = load_demo("changes", mode);
            d.state_name = name.to_owned();
            d.changed_files.push(ChangedFileSummary {
                path: "crates/vf-harness/src/kernel/team/copies.rs".to_owned(),
                status_char: 'M',
                added: 4,
                removed: 2,
                binary: false,
                truncated: false,
                has_revert: false,
                preview_lines: vec![
                    DiffPreviewLine {
                        line_no: Some(12),
                        sign: ' ',
                        text: "pub fn copy_root(id: &str) -> PathBuf {".to_owned(),
                        is_hunk_sep: false,
                    },
                    DiffPreviewLine {
                        line_no: Some(13),
                        sign: '-',
                        text: "    PathBuf::from(id)".to_owned(),
                        is_hunk_sep: false,
                    },
                    DiffPreviewLine {
                        line_no: Some(13),
                        sign: '+',
                        text: "    worktree_root(id)".to_owned(),
                        is_hunk_sep: false,
                    },
                ],
            });
            d
        }
        "changes-8-collapsed" => {
            let mut d = load_demo("changes", mode);
            d.state_name = name.to_owned();
            d.changed_files = (0..8)
                .map(|i| ChangedFileSummary {
                    path: format!("crates/vf-web/src/mod_{i}.rs"),
                    status_char: if i % 3 == 0 { 'A' } else { 'M' },
                    added: 5 + i,
                    removed: i,
                    binary: false,
                    truncated: false,
                    has_revert: i % 2 == 0,
                    preview_lines: vec![DiffPreviewLine {
                        line_no: Some(1),
                        sign: '+',
                        text: format!("// change {i}"),
                        is_hunk_sep: false,
                    }],
                })
                .collect();
            d
        }
        "changes-long-path" | "changes-binary" | "changes-bash-file" => {
            let mut d = load_demo("changes", mode);
            d.state_name = name.to_owned();
            d.changed_files = vec![
                ChangedFileSummary {
                    path: "crates/vf-harness/src/kernel/workspace/isolation/team/copies.rs".to_owned(),
                    status_char: 'M',
                    added: 12,
                    removed: 3,
                    binary: false,
                    truncated: false,
                    has_revert: false,
                    preview_lines: vec![DiffPreviewLine {
                        line_no: Some(42),
                        sign: '+',
                        text: "let root = worktree_dir();".to_owned(),
                        is_hunk_sep: false,
                    }],
                },
                ChangedFileSummary {
                    path: "assets/logo.png".to_owned(),
                    status_char: 'A',
                    added: 0,
                    removed: 0,
                    binary: true,
                    truncated: false,
                    has_revert: false,
                    preview_lines: Vec::new(),
                },
            ];
            d
        }
        // "active" and "narrow" share the same active session content
        _ => DemoOverride {
            active: true,
            state_name: name.to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "fetch retry backoff".to_owned(),
            branch_name: "fix-timeout".to_owned(),
            branch_count: 2,
            pulse: Some(PulseState::Decoding {
                tok_s: Some(47.3),
                sparkline: vec![38.0, 41.0, 44.0, 40.0, 46.0, 49.0, 47.0, 51.0, 48.0, 45.0, 47.0, 50.0, 46.0, 48.0, 47.0],
                cached_percent: Some(94),
                prefill_tok_s: Some(1_900.0),
                elapsed_s: 12.4,
            }),
            right_stage: match name {
                "changes" => RightStageMode::Changes,
                _ => RightStageMode::Closed,
            },
            permission_full_access: name == "danger",
            context_popover_open: name == "context",
            changed_files: vec![
                ChangedFileSummary {
                    path: "src/net.rs".to_owned(),
                    status_char: 'M',
                    added: 8,
                    removed: 1,
                    binary: false,
                    truncated: false,
                    has_revert: true,
                    preview_lines: vec![
                        DiffPreviewLine { line_no: Some(41), sign: ' ', text: "pub async fn fetch(&self, req: Request) -> Result<Response> {".to_owned(), is_hunk_sep: false },
                        DiffPreviewLine { line_no: Some(42), sign: '-', text: "    self.send(req).await".to_owned(), is_hunk_sep: false },
                        DiffPreviewLine { line_no: Some(42), sign: '+', text: "    let mut delay = Duration::from_millis(200);".to_owned(), is_hunk_sep: false },
                        DiffPreviewLine { line_no: Some(43), sign: '+', text: "    for _ in 0..MAX_RETRIES {".to_owned(), is_hunk_sep: false },
                        DiffPreviewLine { line_no: Some(44), sign: '+', text: "        match self.send(req.clone()).await {".to_owned(), is_hunk_sep: false },
                        DiffPreviewLine { line_no: Some(45), sign: '+', text: "            Ok(r) => return Ok(r),".to_owned(), is_hunk_sep: false },
                        DiffPreviewLine { line_no: Some(46), sign: '+', text: "            Err(e) if !e.is_timeout() => return Err(e),".to_owned(), is_hunk_sep: false },
                        DiffPreviewLine { line_no: Some(47), sign: '+', text: "            Err(_) => sleep(delay).await,".to_owned(), is_hunk_sep: false },
                    ],
                },
                ChangedFileSummary {
                    path: "tests/net_retry.rs".to_owned(),
                    status_char: 'A',
                    added: 31,
                    removed: 0,
                    binary: false,
                    truncated: false,
                    has_revert: true,
                    preview_lines: Vec::new(),
                },
            ],
            turns: demo_turns(vec![
                DemoTurn {
                    node_id: 1,
                    is_fork: false,
                    is_live: false,
                    is_error: false,
                    is_approval: false,
                    prompt: "Why does fetch give up on the first timeout?".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 1,
                    sibling_total: 1,
                    steps: vec![StreamStepRow {
                        thought_s: Some(6),
                        node_id: 1,
                        detail: String::new(),
                    }],
                    prose: "`fetch()` in `src/net.rs` calls `send` once and returns the first error, so a single timeout fails the whole call.".to_owned(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: Some(demo_receipt(12_400, Some(1_900.0), Some(47.3), Some(94))),
                    cards: Vec::new(),
                },
                DemoTurn {
                    node_id: 2,
                    is_fork: true,
                    is_live: true,
                    is_error: false,
                    is_approval: false,
                    prompt: "Add a retry with backoff to fetch() and keep the tests green.".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 2,
                    sibling_total: 2,
                    steps: vec![StreamStepRow {
                        thought_s: Some(8),
                        node_id: 2,
                        detail: String::new(),
                    }],
                    prose: "I'll add the retry in one place so every caller gets it.".to_owned(),
                    trailing_prose: "All 12 tests pass. The retry is exponential from 200 ms, capped at 5 s, and only fires on timeouts, so other errors still surface immediately. `tests/net_retry.rs` covers the cap and the timeout-only path. Callers need no cha".to_owned(),
                    show_caret: true,
                    caret_alpha: 1.0,
                    receipt: None,
                    cards: vec![
                        StreamCard::Diff {
                            file: ChangedFileSummary {
                                path: "src/net.rs".to_owned(),
                                status_char: 'M',
                                added: 8,
                                removed: 1,
                                preview_lines: Vec::new(),
                                binary: false,
                                truncated: false,
                                has_revert: true,
                            },
                            more_lines: 0,
                            expanded: false,
                        },
                        StreamCard::Diff {
                            file: ChangedFileSummary {
                                path: "tests/net_retry.rs".to_owned(),
                                status_char: 'A',
                                added: 31,
                                removed: 0,
                                binary: false,
                                truncated: false,
                                has_revert: true,
                                preview_lines: Vec::new(),
                            },
                            more_lines: 0,
                            expanded: false,
                        },
                        StreamCard::Command {
                            call_node_id: 0,
                            job: None,
                            cmd: "cargo test -p net".to_owned(),
                            passed_label: None,
                            elapsed: "4.2s".to_owned(),
                            running: false,
                            tail: Vec::new(),
                        },
                    ],
                },
            ]),
            ..Default::default()
        },
    }
}

fn load_plan_and_ask_demo(name: &str) -> Option<DemoOverride> {
    use std::collections::BTreeSet;
    use vf_harness_proto::plan::{AskUserOption, PlanItem, PlanStatus};
    use crate::pause_card::{AskCardData, AskRowData, PlanCardData};
    use crate::plan_row::PlanRowData;

    let sample_steps = |statuses: &[PlanStatus]| -> Vec<PlanItem> {
        let titles = [
            "Audit existing permission guard and sandbox policy",
            "Add Plan mode wire type and SQLite migration",
            "Implement update_plan and ask_user kernel tools",
            "Render Plan card, Ask card, and collapsible Plan row",
            "Add visual fixtures and end-to-end verification",
            "Update design system specification",
            "Run full workspace test suite",
        ];
        statuses
            .iter()
            .enumerate()
            .map(|(i, &st)| PlanItem {
                id: format!("s{}", i + 1),
                title: titles.get(i % titles.len()).copied().unwrap_or("Step").to_owned(),
                status: st,
            })
            .collect()
    };

    let sample_opts = || -> Vec<AskUserOption> {
        vec![
            AskUserOption {
                id: "ask".to_owned(),
                label: "Restore previous mode".to_owned(),
                detail: Some("Return to Ask or Full access automatically".to_owned()),
                recommended: true,
            },
            AskUserOption {
                id: "stay".to_owned(),
                label: "Stay in Plan mode".to_owned(),
                detail: Some("Keep read-only confinement until switched manually".to_owned()),
                recommended: false,
            },
            AskUserOption {
                id: "full".to_owned(),
                label: "Switch to Full access".to_owned(),
                detail: None,
                recommended: false,
            },
        ]
    };

    let mk_turn = |node_id: i64, prompt: &str, is_live: bool, is_approval: bool, hide_prompt: bool, blocks: Vec<TurnBlock>| StreamTurn {
        node_id,
        is_fork: false,
        is_live,
        is_error: false,
        is_approval,
        hide_prompt,
        wake: None,
        session_message: None,
        prompt: prompt.to_owned(),
        attachments: Vec::new(),
        sibling_idx: 1,
        sibling_total: 1,
        ends_ms: vec![0; blocks.len()],
        start_ms: 0,
        blocks,
        show_caret: false,
        caret_alpha: 0.0,
        receipt: None,
        allow_exposed: !is_live && !is_approval,
    };

    let base_shell = |turns: Vec<StreamTurn>, pulse: Option<PulseState>| DemoOverride {
        active: true,
        state_name: name.to_owned(),
        workspace_name: "vesperforge".to_owned(),
        workspace_path: "~/Source/Vesperforge".to_owned(),
        session_title: "Plan before editing".to_owned(),
        branch_name: "main".to_owned(),
        branch_count: 1,
        pulse,
        turns,
        ..DemoOverride::default()
    };

    match name {
        "perm-menu-plan" | "deck-plan-idle" | "deck-plan-narrow" => {
            let t = mk_turn(
                1,
                "Inspect the permission guard before making changes.",
                false,
                false,
                false,
                vec![
                    tool(10, "read", "crates/vf-harness/src/builtin/guard.rs", 12, None),
                    TurnBlock::Prose("Ready to outline a read-only plan before editing.".to_owned()),
                ],
            );
            Some(base_shell(vec![t], None))
        }
        "step-unsettled" => {
            // A stop cut off the edit and the queued command never ran. The second turn ends in one.
            let first = mk_turn(1, "Add a retry with backoff to fetch().", false, false, false, vec![
                tool(10, "read", "src/net.rs", 12, None),
                with_status(tool(11, "edit", "src/net.rs", 0, None), ToolStatus::Unknown),
                with_status(tool(12, "bash", "cargo test -p net", 0, None), ToolStatus::Skipped),
                TurnBlock::Prose("The run stopped before the edit reported back.".to_owned()),
            ]);
            let last = mk_turn(20, "Run the tests again.", false, false, false, vec![
                with_status(tool(21, "bash", "cargo test -p net -- retry", 0, None), ToolStatus::Unknown),
            ]);
            let mut d = base_shell(vec![first, last], None);
            d.open_work = vec![(1, 0)];
            Some(d)
        }
        "step-live-work-and-tools" => {
            // A live work row with its running step, a change pill and two failures, opened to
            // show the running tool row with its spinner.
            let t = mk_turn(
                1,
                "Add a retry with backoff to fetch() and keep the tests green.",
                true,
                false,
                false,
                vec![
                    tool(10, "edit", "src/net.rs", 260, Some(("src/net.rs", 3, 1))),
                    with_status(tool(11, "bash", "cargo test -p net", 1_200, None), ToolStatus::Failed),
                    with_status(tool(12, "bash", "cargo test -p net -- retry", 1_200, None), ToolStatus::Failed),
                    TurnBlock::Prose("Checking the retry path.".to_owned()),
                    with_status(tool(13, "read", "src/net.rs", 300, None), ToolStatus::Running),
                ],
            );
            let pulse = PulseState::RunningTool { command: "read src/net.rs".to_owned(), elapsed_s: 0.3 };
            let mut d = base_shell(vec![t], Some(pulse));
            d.open_work = vec![(1, 0)];
            Some(d)
        }
        "step-blocked-in-plan" => {
            let blocked_edit = TurnBlock::Tool(ToolStep {
                node_id: 11,
                tool: "edit".to_owned(),
                summary: "crates/vf-harness/src/builtin/guard.rs".to_owned(),
                status: ToolStatus::Done,
                duration_ms: Some(4),
                output: "Blocked in Plan mode".to_owned(),
                changed: None,
                approved_by_rule: None,
                policy_blocked: true,
                sandbox: None,
                sandbox_allowed_once: false,
                request_preview: None,
                plugin_page: None,
                live_tail: None,
                started_ms: 0,
            });
            let blocked_bash = TurnBlock::Tool(ToolStep {
                node_id: 12,
                tool: "bash".to_owned(),
                summary: "touch /tmp/test-write".to_owned(),
                status: ToolStatus::Done,
                duration_ms: Some(18),
                output: "Read-only file system".to_owned(),
                changed: None,
                approved_by_rule: None,
                policy_blocked: true,
                sandbox: None,
                sandbox_allowed_once: false,
                request_preview: None,
                plugin_page: None,
                live_tail: None,
                started_ms: 0,
            });
            let t = mk_turn(
                1,
                "Check which files need edits and verify the guard.",
                false,
                false,
                false,
                vec![
                    tool(10, "read", "crates/vf-harness/src/builtin/guard.rs", 9, None),
                    blocked_edit,
                    blocked_bash,
                    TurnBlock::Prose("Read-only inspection finished. Writes were held back by Plan mode.".to_owned()),
                ],
            );
            let mut d = base_shell(vec![t], None);
            d.open_work = vec![(1, 0)];
            Some(d)
        }
        "plan-card-pending" => {
            let card = PlanCardData {
                node_id: 20,
                title: Some("Add read-only Plan mode and inline cards".to_owned()),
                summary: Some("Introduce a read-only planning tier before editing files.\n\n- Enforce read-only OS sandbox in `CoreGuard`\n- Surface a single amber-bordered Plan card with `Implement` and `Revise`".to_owned()),
                items: sample_steps(&[
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                ]),
                armed: true,
                focused: false,
                implement_tooltip: Some("Switches to Ask".to_owned()),
                collapse_t: 1.0,
            };
            let t = mk_turn(
                1,
                "Plan how to add Plan mode to the web client.",
                false,
                false,
                false,
                vec![TurnBlock::Card(StreamCard::PlanCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "plan-card-long" => {
            let long_summary = "### Architecture\n\nKeep the plan state branch-local by projecting from the latest `update_plan` receipt on the active path.\n\n```rust\nfn is_pending(plan: &PlanSnapshot) -> bool {\n    plan.ready_to_implement\n}\n```\n\n### Rollout\n\n1. Add `Checklist` vector icon and `PermissionMode::Plan`.\n2. Render pending cards on `bg1` with static `amber_line` border.\n3. Collapse resolved cards into 28 px rows that match work row geometry.";
            let card = PlanCardData {
                node_id: 21,
                title: Some("Full Plan mode rollout across protocol, state, and stream".to_owned()),
                summary: Some(long_summary.to_owned()),
                items: sample_steps(&[
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                ]),
                armed: true,
                focused: false,
                implement_tooltip: Some("Switches to Ask".to_owned()),
                collapse_t: 1.0,
            };
            let t = mk_turn(
                1,
                "Write a detailed implementation plan.",
                false,
                false,
                false,
                vec![TurnBlock::Card(StreamCard::PlanCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "plan-card-no-steps" => {
            let card = PlanCardData {
                node_id: 22,
                title: None,
                summary: Some("Switch the permission pill to `Eye` in `accent` and show `read only` in the sandbox row.".to_owned()),
                items: Vec::new(),
                armed: true,
                focused: false,
                implement_tooltip: Some("Switches to Ask".to_owned()),
                collapse_t: 1.0,
            };
            let t = mk_turn(
                1,
                "Keep the change minimal without a checklist.",
                false,
                false,
                false,
                vec![TurnBlock::Card(StreamCard::PlanCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "plan-card-collapse-mid" => {
            let card = PlanCardData {
                node_id: 23,
                title: Some("Add read-only Plan mode and inline cards".to_owned()),
                summary: Some("Introduce a read-only planning tier before editing files.".to_owned()),
                items: sample_steps(&[PlanStatus::Pending, PlanStatus::Pending, PlanStatus::Pending]),
                armed: false,
                focused: false,
                implement_tooltip: None,
                collapse_t: 0.45,
            };
            let t = mk_turn(
                1,
                "Plan how to add Plan mode to the web client.",
                false,
                false,
                false,
                vec![TurnBlock::Card(StreamCard::PlanCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "plan-row-live" => {
            let row = PlanRowData {
                node_id: 24,
                title: Some("Add read-only Plan mode".to_owned()),
                summary: Some("Four-step implementation plan.".to_owned()),
                items: sample_steps(&[
                    PlanStatus::Completed,
                    PlanStatus::Completed,
                    PlanStatus::InProgress,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                ]),
                dimmed: false,
                is_live: true,
                proxy_turn_node: Some(2),
            };
            let t = mk_turn(
                2,
                "Implement the plan.",
                true,
                false,
                true,
                vec![
                    TurnBlock::Card(StreamCard::PlanRow(row)),
                    tool(30, "edit", "web/crates/vf-web/src/pause_card.rs", 25, None),
                ],
            );
            Some(base_shell(
                vec![t],
                Some(PulseState::RunningTool {
                    command: "cargo test -p vf-web".to_owned(),
                    elapsed_s: 2.4,
                }),
            ))
        }
        "plan-row-open" => {
            let row = PlanRowData {
                node_id: 25,
                title: Some("Add read-only Plan mode".to_owned()),
                summary: Some("Line 1 of the plan summary.\nLine 2 covers sandbox enforcement.\nLine 3 covers visual fixtures.\nLine 4 covers final tests.".to_owned()),
                items: sample_steps(&[
                    PlanStatus::Completed,
                    PlanStatus::Completed,
                    PlanStatus::InProgress,
                    PlanStatus::Pending,
                    PlanStatus::Skipped,
                ]),
                dimmed: false,
                is_live: false,
                proxy_turn_node: Some(2),
            };
            let t = mk_turn(
                2,
                "Implement the plan.",
                false,
                false,
                true,
                vec![
                    TurnBlock::Card(StreamCard::PlanRow(row)),
                    TurnBlock::Prose("Implementing step 3 now.".to_owned()),
                ],
            );
            Some(base_shell(vec![t], None))
        }
        "plan-row-done" => {
            let row = PlanRowData {
                node_id: 26,
                title: Some("Add read-only Plan mode".to_owned()),
                summary: Some("Completed all steps cleanly.".to_owned()),
                items: sample_steps(&[
                    PlanStatus::Completed,
                    PlanStatus::Completed,
                    PlanStatus::Completed,
                    PlanStatus::Skipped,
                    PlanStatus::Completed,
                ]),
                dimmed: false,
                is_live: false,
                proxy_turn_node: Some(2),
            };
            let t = mk_turn(
                2,
                "Implement the plan.",
                false,
                false,
                true,
                vec![
                    TurnBlock::Card(StreamCard::PlanRow(row)),
                    TurnBlock::Prose("All five plan items are settled and verified.".to_owned()),
                ],
            );
            Some(base_shell(vec![t], None))
        }
        "plan-card-superseded" => {
            let old_row = PlanRowData {
                node_id: 27,
                title: Some("Initial draft plan".to_owned()),
                summary: Some("Earlier revision before scope tightening.".to_owned()),
                items: sample_steps(&[PlanStatus::Pending, PlanStatus::Pending]),
                dimmed: true,
                is_live: false,
                proxy_turn_node: None,
            };
            let new_card = PlanCardData {
                node_id: 28,
                title: Some("Revised Plan mode implementation".to_owned()),
                summary: Some("Drop the split button and restore the prior mode automatically.".to_owned()),
                items: sample_steps(&[
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                ]),
                armed: true,
                focused: false,
                implement_tooltip: Some("Switches to Ask".to_owned()),
                collapse_t: 1.0,
            };
            let t1 = mk_turn(
                1,
                "Draft the Plan mode changes.",
                false,
                false,
                false,
                vec![TurnBlock::Card(StreamCard::PlanRow(old_row))],
            );
            let t2 = mk_turn(
                2,
                "Drop the split button and keep it to one Implement action.",
                false,
                false,
                false,
                vec![TurnBlock::Card(StreamCard::PlanCard(new_card))],
            );
            Some(base_shell(vec![t1, t2], None))
        }
        "sticky-plan-progress" => {
            let row = PlanRowData {
                node_id: 29,
                title: Some("Add read-only Plan mode".to_owned()),
                summary: None,
                items: sample_steps(&[
                    PlanStatus::Completed,
                    PlanStatus::Completed,
                    PlanStatus::Completed,
                    PlanStatus::InProgress,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                    PlanStatus::Pending,
                ]),
                dimmed: false,
                is_live: true,
                proxy_turn_node: Some(2),
            };
            let mut blocks = vec![TurnBlock::Card(StreamCard::PlanRow(row))];
            for i in 0..14 {
                blocks.push(TurnBlock::Prose(format!(
                    "Progress update {}: verified step alignment and checked stream layout across viewport widths.",
                    i + 1
                )));
            }
            let t = mk_turn(2, "Implement the plan.", true, false, true, blocks);
            Some(base_shell(
                vec![t],
                Some(PulseState::Decoding {
                    tok_s: Some(44.2),
                    sparkline: vec![39.0, 42.0, 44.0, 43.0, 45.0, 44.2],
                    cached_percent: Some(92),
                    prefill_tok_s: Some(2_300.0),
                    elapsed_s: 8.4,
                }),
            ))
        }
        "ask-card-long-detail" => {
            let card = AskCardData {
                call_node_id: 44,
                fingerprint: "fp-44".to_owned(),
                question: "How should the release workspace update before resuming the turn?".to_owned(),
                options: vec![
                    AskUserOption {
                        id: "keep".to_owned(),
                        label: "Keep current base".to_owned(),
                        detail: Some("Fastest path".to_owned()),
                        recommended: false,
                    },
                    AskUserOption {
                        id: "replay".to_owned(),
                        label: "Replay pending commits onto the refreshed release branch and verify the lockfile".to_owned(),
                        detail: Some("Keeps linear history with no extra merge commit.".to_owned()),
                        recommended: true,
                    },
                    AskUserOption {
                        id: "rebuild".to_owned(),
                        label: "Rebuild the workspace cache and regenerate every snapshot".to_owned(),
                        detail: Some(
                            "Clears all cached build artifacts across the workspace, rewrites the fixture index from the active branch, runs the full browser verification pass from scratch, and records a fresh baseline before resuming the paused turn so stale outputs from earlier builds never mask layout or geometry regressions."
                                .to_owned(),
                        ),
                        recommended: false,
                    },
                ],
                multiple: false,
                allow_custom: false,
                armed: true,
                focused: false,
                cursor: 0,
                selected: BTreeSet::new(),
                has_draft: false,
            };
            let t = mk_turn(
                1,
                "Prepare the release workspace update.",
                false,
                true,
                false,
                vec![TurnBlock::Card(StreamCard::AskCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "ask-card-single" => {
            let card = AskCardData {
                call_node_id: 40,
                fingerprint: "fp-40".to_owned(),
                question: "Which permission mode should Implement restore when leaving Plan?".to_owned(),
                options: sample_opts(),
                multiple: false,
                allow_custom: false,
                armed: true,
                focused: false,
                cursor: 0,
                selected: BTreeSet::new(),
                has_draft: false,
            };
            let t = mk_turn(
                1,
                "Prepare the Plan mode transition behavior.",
                false,
                true,
                false,
                vec![TurnBlock::Card(StreamCard::AskCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "ask-card-multi" => {
            let mut selected = BTreeSet::new();
            selected.insert("ask".to_owned());
            selected.insert("stay".to_owned());
            let card = AskCardData {
                call_node_id: 41,
                fingerprint: "fp-41".to_owned(),
                question: "Which surfaces should render the platform keycap?".to_owned(),
                options: vec![
                    AskUserOption {
                        id: "ask".to_owned(),
                        label: "Plan card primary button".to_owned(),
                        detail: Some("Hidden automatically on narrow screens".to_owned()),
                        recommended: true,
                    },
                    AskUserOption {
                        id: "stay".to_owned(),
                        label: "Approval card".to_owned(),
                        detail: None,
                        recommended: false,
                    },
                    AskUserOption {
                        id: "full".to_owned(),
                        label: "Ring 0 dialogs".to_owned(),
                        detail: None,
                        recommended: false,
                    },
                ],
                multiple: true,
                allow_custom: false,
                armed: true,
                focused: false,
                cursor: 0,
                selected,
                has_draft: false,
            };
            let t = mk_turn(
                1,
                "Audit keycap rendering across cards.",
                false,
                true,
                false,
                vec![TurnBlock::Card(StreamCard::AskCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "ask-card-other" => {
            let card = AskCardData {
                call_node_id: 42,
                fingerprint: "fp-42".to_owned(),
                question: "Where should the Plan checklist icon be placed?".to_owned(),
                options: vec![
                    AskUserOption {
                        id: "left".to_owned(),
                        label: "Left of the plan title".to_owned(),
                        detail: Some("Matches work row and step row alignment".to_owned()),
                        recommended: true,
                    },
                    AskUserOption {
                        id: "right".to_owned(),
                        label: "Right of the progress count".to_owned(),
                        detail: None,
                        recommended: false,
                    },
                    AskUserOption {
                        id: "sticky".to_owned(),
                        label: "Inside the sticky bar only".to_owned(),
                        detail: None,
                        recommended: false,
                    },
                ],
                multiple: false,
                allow_custom: true,
                armed: true,
                focused: false,
                cursor: 0,
                selected: BTreeSet::new(),
                has_draft: false,
            };
            let t = mk_turn(
                1,
                "Decide icon placement for the Plan row.",
                false,
                true,
                false,
                vec![TurnBlock::Card(StreamCard::AskCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "ask-card-focused" => {
            let card = AskCardData {
                call_node_id: 43,
                fingerprint: "fp-43".to_owned(),
                question: "Which permission mode should Implement restore when leaving Plan?".to_owned(),
                options: sample_opts(),
                multiple: false,
                allow_custom: true,
                armed: true,
                focused: true,
                cursor: 1,
                selected: BTreeSet::new(),
                has_draft: false,
            };
            let t = mk_turn(
                1,
                "Prepare the Plan mode transition behavior.",
                false,
                true,
                false,
                vec![TurnBlock::Card(StreamCard::AskCard(card))],
            );
            Some(base_shell(vec![t], None))
        }
        "ask-row-answered" => {
            let row = AskRowData {
                call_node_id: 44,
                question: "Which permission mode should Implement restore?".to_owned(),
                options: sample_opts(),
                selected: vec!["ask".to_owned()],
                custom_text: None,
                skipped: false,
            };
            let t = mk_turn(
                1,
                "Prepare the Plan mode transition behavior.",
                false,
                false,
                false,
                vec![
                    TurnBlock::Card(StreamCard::AskRow(row)),
                    TurnBlock::Prose("Restoring the previous mode on Implement.".to_owned()),
                ],
            );
            Some(base_shell(vec![t], None))
        }
        "ask-row-skipped" => {
            let row = AskRowData {
                call_node_id: 45,
                question: "Should narrow screens keep the keycap label?".to_owned(),
                options: sample_opts(),
                selected: Vec::new(),
                custom_text: None,
                skipped: true,
            };
            let t = mk_turn(
                1,
                "Check narrow layout constraints.",
                false,
                false,
                false,
                vec![
                    TurnBlock::Card(StreamCard::AskRow(row)),
                    TurnBlock::Prose("Proceeding with the default narrow layout without keycaps.".to_owned()),
                ],
            );
            Some(base_shell(vec![t], None))
        }
        "pause-out-of-view" => {
            let mut history_blocks = Vec::new();
            for i in 0..16 {
                history_blocks.push(TurnBlock::Prose(format!(
                    "Progress update {}: verified step alignment and checked stream layout across viewport widths.",
                    i + 1
                )));
            }
            let t1 = mk_turn(
                1,
                "Inspect the layout history before deciding.",
                false,
                false,
                false,
                history_blocks,
            );
            let card = AskCardData {
                call_node_id: 46,
                fingerprint: "fp-46".to_owned(),
                question: "Which permission mode should Implement restore when leaving Plan?".to_owned(),
                options: sample_opts(),
                multiple: false,
                allow_custom: false,
                armed: true,
                focused: false,
                cursor: 0,
                selected: BTreeSet::new(),
                has_draft: false,
            };
            let t2 = mk_turn(
                2,
                "Prepare the Plan mode transition behavior.",
                false,
                true,
                false,
                vec![TurnBlock::Card(StreamCard::AskCard(card))],
            );
            Some(base_shell(
                vec![t1, t2],
                Some(PulseState::QuestionOutOfView {
                    question: "Which permission mode should Implement restore when leaving Plan?".to_owned(),
                    call_node_id: 46,
                }),
            ))
        }
        _ => None,
    }
}

/// Fixture turn written in the order the fixture reads best: steps, text, cards, closing text.
struct DemoTurn {
    node_id: i64,
    is_fork: bool,
    is_live: bool,
    is_error: bool,
    is_approval: bool,
    prompt: String,
    attachments: Vec<StreamAttachment>,
    sibling_idx: usize,
    sibling_total: usize,
    steps: Vec<StreamStepRow>,
    prose: String,
    trailing_prose: String,
    show_caret: bool,
    caret_alpha: f32,
    receipt: Option<TurnReceipt>,
    cards: Vec<StreamCard>,
}

struct StreamStepRow {
    thought_s: Option<u32>,
    node_id: i64,
    detail: String,
}

/// Model calls of the session before the shown turns, such as compacted ones.
const DEMO_EARLIER_SPEED: SpeedTotals =
    SpeedTotals { prefill_tokens: 22_000, prefill_ms: 12_000, decode_tokens: 2_800, decode_ms: 62_000 };

/// Speed sums that reproduce a receipt's rates over ten seconds of prefill and of decode.
fn demo_speed(prefill: Option<f64>, decode: Option<f64>) -> Option<SpeedTotals> {
    let tokens = |rate: Option<f64>| rate.map_or(0, |r| (r * 10.0).round() as u64);
    let (prefill_tokens, decode_tokens) = (tokens(prefill), tokens(decode));
    SpeedTotals {
        prefill_tokens,
        prefill_ms: if prefill_tokens > 0 { 10_000 } else { 0 },
        decode_tokens,
        decode_ms: if decode_tokens > 0 { 10_000 } else { 0 },
    }
    .nonzero()
}

/// A finished turn's receipt with fixed figures.
fn demo_receipt(duration_ms: u64, prefill: Option<f64>, decode: Option<f64>, cached: Option<u8>) -> TurnReceipt {
    TurnReceipt {
        duration_ms: Some(duration_ms),
        prefill_tok_s: prefill,
        decode_tok_s: decode,
        cached_percent: cached,
    }
}

fn demo_turns(turns: Vec<DemoTurn>) -> Vec<StreamTurn> {
    turns
        .into_iter()
        .map(|t| {
            let mut blocks = Vec::new();
            for step in t.steps {
                blocks.push(TurnBlock::Thought {
                    node_id: step.node_id,
                    duration_ms: step.thought_s.map(|s| u64::from(s) * 1000),
                    detail: crate::stream::ThoughtText::open(step.detail),
                    live: false,
                });
            }
            if !t.prose.is_empty() {
                blocks.push(TurnBlock::Prose(t.prose));
            }
            blocks.extend(t.cards.into_iter().map(TurnBlock::Card));
            if !t.trailing_prose.is_empty() {
                blocks.push(TurnBlock::Prose(t.trailing_prose));
            }
            StreamTurn {
                node_id: t.node_id,
                is_fork: t.is_fork,
                is_live: t.is_live,
                is_error: t.is_error,
                is_approval: t.is_approval,
                hide_prompt: false,
                wake: None,
                session_message: None,
                prompt: t.prompt,
                attachments: t.attachments,
                sibling_idx: t.sibling_idx,
                sibling_total: t.sibling_total,
                ends_ms: vec![0; blocks.len()],
                start_ms: 0,
                blocks,
                show_caret: t.show_caret,
                caret_alpha: t.caret_alpha,
                receipt: t.receipt,
                allow_exposed: !t.is_live && !t.is_approval,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::DEMO_SCENES;

    fn quoted(text: &str) -> Vec<&str> {
        text.split('"').skip(1).step_by(2).collect()
    }

    /// Scene names the loaders branch on: string match arms, equality checks on the name,
    /// base scenes loaded by name and `matches!` on the name in the app's loader.
    fn branched_names(source: &str) -> Vec<&str> {
        let mut names = Vec::new();
        for line in source.lines() {
            let t = line.trim_start();
            if t.starts_with('"') && let Some((arm, _)) = t.split_once("=>") {
                names.extend(quoted(arm));
            }
        }
        for marker in ["name == \"", "load_base_demo(\""] {
            for (at, _) in source.match_indices(marker) {
                let rest = &source[at + marker.len()..];
                names.extend(rest.split('"').next());
            }
        }
        for (at, _) in source.match_indices("matches!(") {
            let rest = &source[at + "matches!(".len()..];
            let inner = rest.split(')').next().unwrap_or_default();
            if inner.trim_start().starts_with("name,") {
                names.extend(quoted(inner));
            }
        }
        names
    }

    #[test]
    fn demo_scenes_list_every_scene_the_loaders_branch_on() {
        let app = include_str!("app.rs");
        let start = app.find("pub fn load_demo_state").unwrap_or_else(|| panic!("load_demo_state in app.rs"));
        let end = start + app[start..].find("\n    }\n").unwrap_or_else(|| panic!("end of load_demo_state"));
        let mut names = branched_names(include_str!("demo.rs"));
        names.extend(branched_names(&app[start..end]));
        // `none` clears the fixture and is not a scene.
        let missing: Vec<&str> = names.into_iter().filter(|n| *n != "none" && !DEMO_SCENES.contains(n)).collect();
        assert!(missing.is_empty(), "add these scenes to DEMO_SCENES: {missing:?}");
        let mut sorted = DEMO_SCENES.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, DEMO_SCENES, "DEMO_SCENES stays sorted without duplicates");
    }
}


#[cfg(not(target_arch = "wasm32"))]
mod media;

pub(crate) fn plugin_view_demo(app: &mut crate::app::VfWebApp, name: &str) {
    use crate::state::{ConnectionStatus, PluginRegistration};
    use serde_json::json;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(view) = name.strip_prefix("plugin-view-media-") {
        media::load(app, view);
        return;
    }
    if name.starts_with("plugin-view-home-") || name.starts_with("plugin-view-studio-")
        || name == "plugin-view-tabs-overflow" {
        reference_plugin_demo(app, name);
        return;
    }
    let rows = [
        json!({"title":"Matterhorn", "detail":"Landscape study", "hash":DEMO_IMAGES[0].0}),
        json!({"title":"Evening light", "detail":"Portrait study", "hash":DEMO_IMAGES[1].0, "status":"attention"}),
        json!({"title":"Studio grid", "detail":"Source unavailable", "hash":DEMO_IMAGES[2].0, "status":"inactive"}),
        json!({"title":"Coastline", "detail":"Export failed", "hash":DEMO_IMAGES[3].0, "status":"failed"}),
    ];
    let devices = if name == "plugin-view-empty" { vec![] } else { vec![
        json!({"id":"lamp","room":"Studio","title":"Desk lamp","readout":"62 %","on":true,"status":"busy","progress":0.43,"steps":"12/28"}),
        json!({"id":"sensor","room":"Studio","title":"Ceiling sensor","readout":"21.5 °C","status":"attention"}),
        json!({"id":"strip","room":"Studio","title":"Window light strip with a long device name","readout":"18 W","on":true}),
        json!({"id":"hub","room":"Workshop","title":"Workshop hub","readout":"08:42","status":"failed"}),
        json!({"id":"fan","room":"Workshop","title":"Exhaust fan","readout":"0 rpm","status":"inactive"}),
    ] };
    let mut spec = json!({
        "id":"gallery", "title":"Sampler",
        "data":{"images":"records.images", "devices":"records.devices", "draft":"state.draft"},
        "spec":{"sections":[
            {"kind":"section", "title":"Recipe", "collapsible":true, "actions":[
                {"kind":"button","label":"Generate","primary":true,"action":{"kind":"compose","text":"Generate an image using this recipe."}},
                {"kind":"button","label":"Save","action":{"kind":"invoke","tool":"save_recipe"}}
            ], "children":[
                {"kind":"field","label":"Preset","control":{"kind":"choice","value":"$local.preset","options_source":"$doc.draft.presets", "on_change":{"kind":"set_local","key":"preset"}}},
                {"kind":"field","label":"Guidance","control":{"kind":"number","value":"$local.guidance",
                    "min":1.0,"max":20.0,"step":0.5,"on_change":{"kind":"set_local","key":"guidance"}}},
                {"kind":"field","label":"Restore faces","control":{"kind":"toggle","value":"$doc.draft.faces",
                    "on_change":{"kind":"invoke","tool":"set_faces"}}},
                {"kind":"input","value":"$local.prompt","placeholder":"Prompt","on_submit":{"kind":"set_local","key":"prompt"}},
                {"kind":"field","label":"Use this recipe in chat","control":{"kind":"button","label":"Compose",
                    "action":{"kind":"compose","text":"Use the studio recipe for a landscape."}}}
            ]},
            {"kind":"section", "title":"Recent images", "children":[
                {"kind":"list","source":"$doc.images","layout":"tiles","template":{"kind":"item","title":"{$item.title}",
                    "subtitle":"{$item.detail}","status":"{$item.status}","image":"{$item.hash}"}}
            ]}
        ]}
    });
    if matches!(name, "plugin-view-rows" | "plugin-view-empty") {
        spec["title"] = json!("Device monitor");
        spec["spec"]["sections"] = json!([
            {"kind":"section","title":"Devices","collapsible":true,"children":[
                {"kind":"list","source":"$doc.devices","key":"$item.id","group_by":"$item.room",
                    "empty":"No devices match this filter.","template":{"kind":"item",
                    "title":"{$item.title}","status":"{$item.status}","value":"{$item.readout}",
                    "progress":"$item.progress","progress_text":"{$item.steps}",
                    "action":{"kind":"open","target":{"kind":"url","href":"https://example.com/device/{$item.id}"}},
                    "actions":[{"kind":"toggle","value":"$item.on",
                        "on_change":{"kind":"invoke","tool":"set_device"}}]}}
            ]},
            {"kind":"section","title":"Display","children":[
                {"kind":"field","label":"Show","control":{"kind":"choice","value":"$local.filter","options":[
                    {"value":"all","label":"All"},{"value":"active","label":"Active"},{"value":"offline","label":"Offline"}
                ],"on_change":{"kind":"set_local","key":"filter"}}}
            ]}
        ]);
    } else if name == "plugin-view-full-form" {
        spec["title"] = json!("Studio settings");
        spec["spec"]["sections"] = json!([
            {"kind":"section","title":"Output","collapsible":true,"children":[
                {"kind":"field","label":"Quality","control":{"kind":"choice","value":"$local.quality","options":[
                    {"value":"draft","label":"Draft"},{"value":"standard","label":"Standard"},{"value":"high","label":"High"}
                ],"on_change":{"kind":"set_local","key":"quality"}}},
                {"kind":"field","label":"Seed","control":{"kind":"number","value":"$local.seed","min":1.0,
                    "max":999999.0,"step":1.0,"on_change":{"kind":"set_local","key":"seed"}}},
                {"kind":"field","label":"Scale","control":{"kind":"number","value":"$local.scale","unit":"%",
                    "min":0.0,"max":100.0,"step":1.0,"on_change":{"kind":"set_local","key":"scale"}}},
                {"kind":"field","label":"File prefix","control":{"kind":"input","value":"$local.prefix","mono":true,
                    "on_submit":{"kind":"set_local","key":"prefix"}}}
            ]},
            {"kind":"section","title":"Reference image","children":[
                {"kind":"image","src":DEMO_IMAGES[0].0,"aspect":"3:1"}
            ]},
            {"kind":"section","title":"Advanced","collapsible":true,"children":[
                {"kind":"item","title":"Render on the current device","leading":"chip"}
            ]}
        ]);
    }
    let view = serde_json::from_value(spec).expect("valid plugin page fixture");
    app.state.register_plugin_entry(PluginRegistration {
        plugin_id: "studio".into(), origin: vf_harness_proto::ext::Origin::Project,
        title: Some("Sampler".into()), content_hash: "demo".into(), views: vec![view], ..PluginRegistration::default()
    });
    app.state.plugin_view_data.insert("studio".into(), json!({
        "live_state":{"draft":{"faces":true,"presets":[
            {"value":"film","label":"Film portrait"},{"value":"studio","label":"Studio light"},
            {"value":"landscape","label":"Wide landscape"},{"value":"ink","label":"Ink study"},
            {"value":"draft","label":"Quick draft"}
        ]}},
        "recent_records":{"images":rows,"devices":devices}
    }));
    for (key, value) in [
        ("preset", json!("film")), ("guidance", json!(7.5)), ("prompt", json!("A coastal landscape at dusk")),
        ("filter", json!("all")), ("quality", json!("standard")), ("seed", json!(35821)),
        ("scale", json!(75)), ("prefix", json!("studio_render")),
    ] {
        app.state.set_local_value("studio/gallery/", key, value);
    }
    let offline = name == "plugin-view-offline";
    app.plugin_offline_since_ms = offline.then_some((14 * 60 + 32) * 60_000);
    app.state.connection = if offline { ConnectionStatus::Reconnecting { retry_in_s: 3 } } else { ConnectionStatus::Connected };
}

fn studio_reference_demo(app: &mut crate::app::VfWebApp, scene: &str, fixture: &Value) {
    use crate::global_stage::GlobalRoute;
    use crate::state::ConnectionStatus;
    use vf_harness_proto::events::ServiceHealthView;

    app.apply_global_settings(
        &json!({"host":{"can_sign_out":false}, "global_plugins":fixture["global_plugins"], "mcp_servers":[]})
            .to_string(),
    );
    let (view, param, overlay) = match scene {
        "plugin-view-studio-fixed" => ("create", None, Some("studio_fixed")),
        "plugin-view-studio-blocked" | "plugin-view-studio-failure" => ("create", None, Some("studio_blocked")),
        "plugin-view-studio-compare" => ("create", None, Some("studio_compare")),
        "plugin-view-studio-issues" => ("create", None, Some("studio_blocked")),
        "plugin-view-studio-pinned" => ("create", None, Some("studio_pinned")),
        "plugin-view-studio-restored" => ("create", None, Some("studio_restored")),
        "plugin-view-studio-multi" => ("create", None, Some("studio_multi")),
        "plugin-view-studio-untitled" => ("create", None, Some("gallery_empty")),
        "plugin-view-studio-library-recipe" => ("library", None, Some("studio_library_recipe")),
        "plugin-view-studio-library-slot" => ("library", None, Some("studio_library_slot")),
        "plugin-view-studio-library-profile" => ("library", None, Some("studio_library_adapter")),
        "plugin-view-studio-library-single" => ("library", None, Some("studio_library_recipe")),
        "plugin-view-studio-library-agent" => ("library", None, Some("studio_library_agent")),
        "plugin-view-studio-recipe-confirm" => ("library", None, Some("studio_library_delete")),
        "plugin-view-studio-library" | "plugin-view-studio-library-adapter" |
        "plugin-view-studio-recipes" | "plugin-view-studio-recipes-offline" =>
            ("library", None, Some("studio_library")),
        "plugin-view-studio-recipes-empty" => ("library", None, Some("gallery_empty")),
        "plugin-view-studio-gallery" | "plugin-view-studio-gallery-full" =>
            ("gallery", None, Some("gallery")),
        "plugin-view-studio-gallery-empty" => ("gallery", None, Some("gallery_empty")),
        "plugin-view-studio-gallery-selected" => ("gallery", None, Some("studio_rs")),
        "plugin-view-studio-image" => ("image", Some(STUDIO_DEMO_IMAGES[0].0.to_owned()), Some("studio_image")),
        "plugin-view-studio-rs-create-blocked" => ("create", None, Some("studio_rs_blocked")),
        "plugin-view-studio-rs-create-narrow" | "plugin-view-studio-rs-create-narrow-top" => ("create", None, Some("studio_rs_narrow")),
        "plugin-view-studio-rs-create-recovery" => ("create", None, Some("studio_rs_recovery")),
        "plugin-view-studio-rs-create-draft" => ("create", None, Some("studio_rs_draft")),
        "plugin-view-studio-rs-create-drawer" => ("create", None, Some("studio_rs_drawer")),
        "plugin-view-studio-rs-create-picker" => ("create", None, Some("studio_rs_picker")),
        "plugin-view-studio-rs-create-running" => ("create", None, Some("studio_rs_running")),
        "plugin-view-studio-rs-create-save-before" => ("create", None, Some("studio_rs_save_before")),
        "plugin-view-studio-rs-create-save-after" => ("create", None, Some("studio_rs_save_after")),
        "plugin-view-studio-rs-create-one" => ("create", None, Some("studio_rs_one")),
        "plugin-view-studio-rs-create-two" => ("create", None, Some("studio_rs_two")),
        "plugin-view-studio-rs-create-four" | "plugin-view-studio-rs-create-results-four" =>
            ("create", None, Some("studio_rs_four")),
        "plugin-view-studio-rs-create-twice" | "plugin-view-studio-rs-create-results-twice" =>
            ("create", None, Some("studio_rs_twice")),
        "plugin-view-studio-rs-create-generating" | "plugin-view-studio-rs-create-results-generating" =>
            ("create", None, Some("studio_rs_generating")),
        "plugin-view-studio-rs-create-portrait" => ("create", None, Some("studio_rs_portrait")),
        "plugin-view-studio-rs-create-custom" => ("create", None, Some("studio_rs_custom")),
        "plugin-view-studio-rs-create-adapters" => ("create", None, Some("studio_rs")),
        "plugin-view-studio-rs-create-precision" => ("create", None, Some("studio_rs_precision_fast")),
        "plugin-view-studio-rs-create-precision-unsupported" => ("create", None, Some("studio_rs_precision_unsupported")),
        "plugin-view-studio-rs-image-precision" =>
            ("image", Some(STUDIO_DEMO_IMAGES[4].0.to_owned()), Some("studio_rs_precision_image")),
        "plugin-view-studio-rs-gallery" => ("gallery", None, Some("studio_rs")),
        "plugin-view-studio-rs-gallery-two" => ("gallery", None, Some("studio_rs_two")),
        "plugin-view-studio-rs-gallery-sparse" => ("gallery", None, Some("studio_rs_sparse")),
        "plugin-view-studio-rs-gallery-twins" => ("gallery", None, Some("studio_rs_twins")),
        "plugin-view-studio-rs-gallery-models" => ("gallery", None, Some("studio_rs_models")),
        // The fifth real-scale image is the first of the latest R12 Harbor batch.
        "plugin-view-studio-rs-image-continue" | "plugin-view-studio-rs-image-create" | "plugin-view-studio-rs-image-gallery" =>
            ("image", Some(STUDIO_DEMO_IMAGES[5].0.to_owned()), Some("studio_rs_image")),
        "plugin-view-studio-rs-library" => ("library", None, Some("studio_rs")),
        "plugin-view-studio-rs-library-fill" => ("library", None, Some("studio_rs_fill")),
        "plugin-view-studio-rs-library-pressure" | "plugin-view-studio-rs-library-bottom" =>
            ("library", None, Some("studio_rs_library_pressure")),
        "plugin-view-studio-rs-library-files" | "plugin-view-studio-rs-library-files-r12" | "plugin-view-studio-rs-library-files-page" =>
            ("library", None, Some("studio_rs_files")),
        _ => ("create", None, None),
    };
    let mut state = fixture["view_state"]["image-studio"].clone();
    let base = (scene.starts_with("plugin-view-studio-rs-") || overlay == Some("studio_rs")).then_some("studio_rs");
    for key in base.into_iter().chain(overlay.filter(|key| *key != "studio_rs")) {
        for (field, value) in fixture["overlays"][key].as_object().expect("studio fixture overlay") {
            if field == "live_state" {
                state[field].as_object_mut().unwrap().extend(value.as_object().unwrap().clone());
            } else {
                state[field] = value.clone();
            }
        }
    }
    app.state.boundary.service_health("image-studio", ServiceHealthView::Running);
    app.state.plugin_view_data.insert("image-studio".into(), state);
    app.global.route = Some(GlobalRoute::Page { plugin: "image-studio".into(), view: view.into(), param });
    app.global.origin = app.active_rail_uid().map(str::to_owned);
    app.global.parent_view = if scene == "plugin-view-studio-rs-image-create" { Some("create".into()) } else {
        (view == "image").then(|| "gallery".into())
    };
    let instance = crate::view_renderer::instance("image-studio", view, None);
    if scene.starts_with("plugin-view-studio-rs-create-narrow") {
        app.page_interaction.inspector_width = Some(360.0);
    } else if scene == "plugin-view-studio-rs-create-blocked" {
        app.state.set_local_value(&instance, "side2", json!(true));
    } else if scene == "plugin-view-studio-rs-create-adapters" {
        app.state.set_local_value(&instance, "side6", json!(true));
        app.state.set_local_value(&instance, "add_adapter", json!(true));
    } else if scene == "plugin-view-studio-rs-create-precision" {
        app.state.set_local_value(&instance, "side9", json!(true));
    } else if scene.starts_with("plugin-view-studio-rs-library-files") {
        app.state.set_local_value(&instance, "category", json!("adapters"));
    } else if matches!(scene, "plugin-view-studio-rs-library-pressure" | "plugin-view-studio-rs-library-bottom") {
        app.state.set_local_value(&instance, "category", json!("parts"));
        app.state.set_local_value(&instance, "library_query", json!("Harbor part"));
    } else if scene == "plugin-view-studio-rs-gallery-sparse" {
        app.state.set_local_value(&instance, "gallery_query", json!("#1,031"));
    } else if scene == "plugin-view-studio-rs-gallery-twins" {
        app.state.set_local_value(&instance, "gallery_query", json!("twinned pixels"));
    } else if scene == "plugin-view-studio-build" {
        app.state.set_local_value(&instance, "side4", json!(true));
    } else if scene == "plugin-view-studio-adapters-open" {
        app.state.set_local_value(&instance, "side6", json!(true));
    } else if scene == "plugin-view-studio-slot-menu" {
        app.page_interaction.menu = Some(r#"side3/0/key:"character""#.into());
    }
    let scroll = match scene {
        "plugin-view-studio-rs-create-narrow" => 195.0,
        "plugin-view-studio-build" => 350.0,
        "plugin-view-studio-parameters" => 620.0,
        "plugin-view-studio-fixed" => 620.0,
        _ => 0.0,
    };
    app.page_interaction.sidebar_scroll = scroll;
    app.global.scroll = if scene == "plugin-view-studio-library-adapter" {
        let instance = crate::view_renderer::instance("image-studio", "library", None);
        app.state.set_local_value(&instance, "attached", json!("fixture.safetensors"));
        1100.0
    } else if scene.starts_with("plugin-view-studio-rs-create-results-") {
        // A phone page scrolls past the controls to the images.
        640.0
    } else { scroll };
    app.state.connection = if scene == "plugin-view-studio-recipes-offline" {
        ConnectionStatus::Reconnecting { retry_in_s: 3 }
    } else {
        ConnectionStatus::Connected
    };
}

/// Replay collection replies captured by the live worker for the offscreen demo.
#[cfg(feature = "visual-fixture")]
pub fn settle_studio_demo_queries(app: &mut crate::app::VfWebApp, frame: &crate::app::RenderedAppFrame, scene: &str) {
    use crate::app::{UiEvent, plugin_pages::PluginRequest};
    use crate::state::ClientIntent;
    if scene.starts_with("plugin-view-studio-rs-create-narrow") {
        app.page_interaction.inspector_width = Some(360.0);
    }
    if scene == "plugin-view-studio-rs-create-narrow" {
        app.page_interaction.sidebar_scroll = 250.0;
        if frame.scene.width < 760.0 {
            app.global.scroll = 730.0;
        }
    }
    if scene == "plugin-view-studio-rs-create-picker" && app.page_interaction.picker.is_none()
        && let Some(hit) = frame.scene.hit_regions.iter().find(|hit| hit.action == "view:picker" && hit.payload == "head0/lead")
    {
        let x = hit.rect.x + hit.rect.w * 0.5;
        let y = hit.rect.y + hit.rect.h * 0.5;
        app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 1, shift: false, mod_primary: false, button: 0, touch: false });
        app.dispatch_ui_event(UiEvent::PointerUp { x, y });
    }
    if scene == "plugin-view-studio-rs-create-running"
        && let Some(hit) = frame.scene.hit_regions.iter().find(|hit| hit.action == "view:media_cell" && hit.payload.ends_with(":slot-01"))
    {
        app.dispatch_ui_event(UiEvent::PointerMove { x: hit.rect.x + hit.rect.w * 0.5, y: hit.rect.y + hit.rect.h * 0.5 });
    }
    for intent in &frame.intents {
        let ClientIntent::PluginQuery { plugin_id, request, args, .. } = intent else { continue };
        if plugin_id != "image-studio" { continue; }
        let Some(data) = app.state.plugin_view_data.get(plugin_id) else { continue; };
        let key = match args["op"].as_str() {
            Some("strip") => "demo_strip",
            Some("picker") => "demo_picker",
            Some("gallery") if args["kept"] == true => "demo_kept",
            Some("gallery") => "demo_gallery",
            Some("collection") => "demo_collection",
            _ => continue,
        };
        let cursor = args["cursor"].as_str();
        let pages = data.get(format!("{key}_pages")).and_then(Value::as_array);
        let reply = match (pages, cursor) {
            (Some(pages), Some(cursor)) => pages.windows(2)
                .find(|pair| pair[0]["next_cursor"] == cursor).map(|pair| &pair[1]),
            (Some(pages), None) => pages.first(),
            (None, None) => data.get(key),
            (None, Some(_)) => None,
        };
        let Some(reply) = reply else { continue; };
        app.dispatch_ui_event(UiEvent::PluginReply {
            kind: PluginRequest::Query, plugin_id: plugin_id.clone(), request: request.clone(),
            status: 200, payload: reply.to_string(),
        });
    }
    if scene == "plugin-view-studio-gallery-selected"
        && let Some((id, page)) = app.plugin_views.queries.iter().find(|(_, page)| page.selection_id() == Some("gallery"))
        && page.selected.is_empty()
    {
        let hits: Vec<_> = page.entries.iter().filter(|row| row.item.is_some())
            .take(2).map(|row| format!("{id}/row/{}", row.key)).collect();
        for hit in hits {
            app.toggle_query_selection(&hit);
        }
    }
    if scene == "plugin-view-studio-rs-library-bottom" && let Some(page) = app.plugin_views.queries.values().next()
    {
        if page.cursor.is_none() {
            app.global.scroll = app.scroll_router_regions.iter().find(|region| region.id.as_str() == "global_stage")
                .map_or(0.0, |region| region.max_y);
        } else if let Some(row) = page.entries.last() {
            app.global.scroll = row.top;
        }
    }
    if matches!(scene, "plugin-view-studio-rs-create-precision" | "plugin-view-studio-rs-image-continue")
        && let Some((_, max)) = app.page_frame.sidebar_scroll
    {
        app.page_interaction.sidebar_scroll = max;
    }
    if matches!(scene, "plugin-view-studio-rs-create-precision" | "plugin-view-studio-rs-image-precision") && frame.scene.width < 760.0 {
        app.global.scroll = app.scroll_router_regions.iter().find(|region| region.id.as_str() == "global_stage")
            .map_or(0.0, |region| region.max_y);
    }
}

fn reference_plugin_demo(app: &mut crate::app::VfWebApp, scene: &str) {
    use crate::app::{UiEvent, plugin_pages::PluginRequest};
    use crate::state::{ClientIntent, ConnectionStatus};
    use serde_json::{Value, json};

    let fixture: Value = serde_json::from_str(include_str!("../../../fixtures/plugins/reference-plugins.json"))
        .expect("reference plugins");
    if !scene.starts_with("plugin-view-home-") {
        studio_reference_demo(app, scene, &fixture);
        return;
    }
    let plugin = "home-assistant";
    let registration = fixture["plugins"].as_array().unwrap().iter()
        .find(|entry| entry["plugin_id"] == plugin).expect("reference plugin");
    app.state.register_plugin_entry(serde_json::from_value(registration.clone()).expect("reference plugin registration"));
    let (view, param, overlay) = match scene {
        "plugin-view-home-confirm" | "plugin-view-home-confirm-long" => ("device", Some("lock.front_door"), None),
        "plugin-view-home-events" => ("events", None, None),
        "plugin-view-home-starting" => ("devices", None, Some("offline")),
        "plugin-view-home-isolated" => ("devices", None, Some("isolated")),
        _ => ("devices", None, None),
    };
    let stage = |view: &str, param: Option<&str>| RightStageMode::PluginPanel {
        plugin_id: plugin.into(), view_id: view.into(), param: param.map(str::to_owned),
    };
    app.right_stage = stage(view, param);
    app.state.connection = ConnectionStatus::Connected;
    if param.is_some() {
        app.plugin_views.parents.push(stage("devices", None));
    }
    app.prepare_plugin_frame();
    let request = std::mem::take(&mut app.frame_intents).into_iter().find_map(|intent| match intent {
        ClientIntent::PluginViewState { request, .. } => Some(request),
        _ => None,
    }).expect("reference plugin view request");
    let mut payload = fixture["view_state"][plugin].clone();
    if let Some(overlay) = overlay {
        payload.as_object_mut().unwrap().extend(fixture["overlays"][overlay].as_object().unwrap().clone());
    }
    app.dispatch_ui_event(UiEvent::PluginReply {
        kind: PluginRequest::ViewState, plugin_id: plugin.into(), request, status: 200, payload: payload.to_string(),
    });
    app.prepare_plugin_frame();
    app.diff_scroll_y = if scene == "plugin-view-home-events" { 2800.0 } else { 0.0 };
    let (action, status, payload) = match scene {
        "plugin-view-home-confirm" => ("s0/a0", 409, json!({"code":"confirm_required", "reason":"lock always asks"})),
        "plugin-view-home-confirm-long" => ("s0/a0", 409, json!({"code":"confirm_required",
            "reason":"The front door lock always asks while the house is in away mode, because a remote unlock leaves the door open until someone locks it again by hand."})),
        _ => return,
    };
    let (_, view) = app.state.plugin_pages()
        .find(|(entry, spec)| entry.plugin_id == plugin && spec.id == view)
        .expect("reference plugin page");
    // Build the action without warming the workbench text before its first browser frame.
    let page = crate::view_renderer::Page {
        global: false, invokes_available: true, compose_new_session: false,
        state: &app.state, interaction: &app.page_interaction, plugin, view, param,
        offline: false, offline_since_ms: None, local_ms: app.local_clock_ms, service: None,
        stage: app.plugin_views.full_stage, anchor: None, busy_action: None, run_action: None, stop_target: None,
        obscured: false, coarse: false, now_ms: app.now_ms,
    };
    let body = Rect::new(0.0, 0.0, 680.0, 800.0);
    let mut scratch = SceneBuilder::new(body.w, body.h, 2.0);
    page.render(&mut scratch, &Palette2026::for_mode(app.mode), &app.measurer, body, 0.0,
        &mut crate::ui::surface::Plates::default(), &mut app.page_frame);
    let mut intents = Vec::new();
    app.handle_hit_action("view:button", action, &mut intents);
    let request = intents.into_iter().find_map(|intent| match intent {
        ClientIntent::PluginUiCall { op_id, .. } => Some(op_id),
        _ => None,
    }).expect("reference plugin action request");
    app.dispatch_ui_event(UiEvent::PluginReply {
        kind: PluginRequest::UiCall, plugin_id: plugin.into(), request, status, payload: payload.to_string(),
    });
}

pub(crate) fn render_deck_showcase_frame(
    app: &mut crate::app::VfWebApp, width: f32, height: f32, dpr: f32,
) -> crate::app::RenderedAppFrame {
    use crate::tokens::NARROW_BREAKPOINT;
    app.rail_open_override = Some(false);
    let mut frame = crate::workbench::render_workbench_frame(app, width, height, dpr);
    let (width, height) = (frame.scene.width, frame.scene.height);
    let narrow = width < NARROW_BREAKPOINT;
    let top = crate::topbar::height(width, app.modality.coarse_pointer);
    let stage = Rect::new(0.0, top, width, height - top);
    let mut scene = SceneBuilder::new(width, height, dpr);
    let pal = Palette2026::for_mode(app.mode);
    crate::workbench::paint_stage_background(app, &mut scene, &pal, stage);
    render_deck_states_showcase(&mut scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer),
        stage, app.now_ms, narrow, Keycaps::new(app.key_router.control_is_mod()));
    frame.scene.commands.extend(scene.finish().commands);
    frame.scene.hit_regions.retain(|hit| hit.rect.y + hit.rect.h <= top);
    frame.scene.dom_anchors.clear();
    frame.content_unchanged = false;
    frame.content_damage = None;
    frame
}

fn render_deck_states_showcase(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn vf_gpui::text::TextMeasurer,
    stage: Rect,
    now_ms: u64,
    narrow: bool,
    keys: Keycaps,
) {
    let (_axis_x, axis_w) = crate::tokens::single_axis_bounds(stage.x, stage.w, narrow);
    let states: [(&str, PulseState); 6] = [
        (
            "Prefill, no progress",
            PulseState::Prefilling {
                progress: None,
                tok_s: None,
                sparkline: Vec::new(),
                cached_percent: Some(54),
                elapsed_s: 1.2,
            },
        ),
        (
            "Loading weights, determinate",
            PulseState::LoadingWeights {
                percent: 74.0,
                elapsed_s: 6.1,
            },
        ),
        (
            "Prefill, determinate",
            PulseState::Prefilling {
                progress: Some((64_000, 140_000)),
                tok_s: Some(1_900.0),
                sparkline: vec![1_620.0, 1_780.0, 1_850.0, 1_910.0, 1_880.0, 1_900.0],
                cached_percent: Some(54),
                elapsed_s: 3.2,
            },
        ),
        (
            "Decoding",
            PulseState::Decoding {
                tok_s: Some(47.3),
                sparkline: vec![38.0, 41.0, 44.0, 40.0, 46.0, 49.0, 47.0, 51.0, 48.0, 45.0, 47.0, 50.0, 46.0, 48.0, 47.0],
                cached_percent: Some(94),
                prefill_tok_s: Some(1_900.0),
                elapsed_s: 12.4,
            },
        ),
        (
            "Tool running",
            PulseState::RunningTool {
                command: "cargo test -p net".to_owned(),
                elapsed_s: 3.1,
            },
        ),
        (
            "Approval out of view",
            PulseState::ApprovalOutOfView {
                command: "node scripts/glass_shots.mjs --update".to_owned(),
                approval_id: "appr-1".to_owned(),
                allow_inline: true,
            },
        ),
    ];

    let mut y = stage.y + 9.0;
    let meta_tm = TypeRole::Meta.metrics();
    let deck_x = stage.x + (stage.w - axis_w) * 0.5;
    for (lbl, pulse) in states {
        let is_loading = matches!(pulse, PulseState::LoadingWeights { .. });
        scene.text(
            deck_x + 2.0,
            y,
            lbl,
            pal.fg3,
            meta_tm.size,
            meta_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
        y += 20.0;
        let deck_h = pulse.height() + 82.0;
        let deck_rect = Rect::new(deck_x, y, axis_w, deck_h);
        let vm = DeckViewModel {
            pulse,
            keys,
            input_text: String::new(),
            placeholder: "Steer or queue".to_owned(),
            running: true,
            is_team: false,
            team_launchpad: false,
            reply_bound: false,
            wider_project_guards: false,
            recipient_label: None,
            recipient_flash: 0.0,
            model_name: "Qwen3.8-27B".to_owned(),
            model_effort: Some("High".to_owned()),
            model_residency: Some(if is_loading {
                ModelResidency::Loading { percent: Some(74.0) }
            } else {
                ModelResidency::Hot {
                    context_label: "1M".to_owned(),
                }
            }),
            show_model_controls: true,
            permission_label: "Ask".to_owned(),
            permission_mode: Some(crate::state::PermissionMode::Ask),
            has_session_rules: false,
            context_fraction: if is_loading { 0.0 } else { 0.31 },
            handoff_fraction: 0.60,
            handing_off: false,
            context_popover_open: false,
            context_popover: crate::deck_popovers::ContextPopover::default(),
            menu: None,
            model_menu: None,
            send: crate::deck::SendState::Ready,
            focused: false,
            drop_target: false,
            disabled: true,
            is_launchpad: false,
            workspace_git: false,
            workspace_worktree: false,
            border_pulse: 0.0,
            queue_editing: false,
            queue_only: false,
            run_send: None,
            approval: crate::deck::DeckApproval::None,
            input_extra_h: 0.0,
            attachable: true,
        };
        let _ = render_command_deck(scene, pal, measurer, stage, deck_rect, 0.0, &vm, false, now_ms);
        y += deck_h + 9.0;
    }
}

#[cfg(test)]
mod workbench_tests {
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::ThemeMode;

    use crate::app::{UiEvent, VfWebApp};

    #[test]
    fn renders_all_seven_2026_golden_demo_states_cleanly() {
        for (name, mode, vw, vh) in [
            ("empty", ThemeMode::Light, 1440.0, 900.0),
            ("active", ThemeMode::Light, 1440.0, 900.0),
            ("active", ThemeMode::Dark, 1440.0, 900.0),
            ("cmdk-error", ThemeMode::Light, 1440.0, 900.0),
            ("team", ThemeMode::Light, 1440.0, 900.0),
            ("narrow", ThemeMode::Light, 390.0, 844.0),
            ("deck-states", ThemeMode::Light, 1440.0, 900.0),
        ] {
            let mut app = VfWebApp::new(mode, false);
            app.load_demo_state(name);
            let frame = app.render_frame(vw, vh, 2.0);
            assert!(
                !frame.scene.commands.is_empty(),
                "demo state {name} produced empty scene"
            );
            let texts: Vec<&str> = frame
                .scene
                .commands
                .iter()
                .filter_map(|c| match c {
                    DrawCommand::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            match name {
                "empty" => assert!(texts.contains(&"vesperforge")),
                "active" => assert!(texts.contains(&"Decoding")),
                "cmdk-error" => assert!(texts.contains(&"Remove image and retry")),
                "team" => assert!(texts.contains(&"tester") && texts.contains(&"Coordinate the release")),
                "narrow" => assert!(!texts.contains(&"New session")),
                "deck-states" => assert!(texts.contains(&"Loading weights")),
                _ => {}
            }
        }
    }

    #[test]
    fn command_job_and_error_recovery_fixtures_render_through_production_stream() {
        for (name, expected) in [
            ("command-running", "running 142 tests"),
            ("job-running", "[Finished running. Watching for file changes...]"),
            ("error-recovery", "HTTP 501"),
        ] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.load_demo_state(name);
            let frame = app.render_frame(1440.0, 900.0, 2.0);
            let texts: Vec<&str> = frame
                .scene
                .commands
                .iter()
                .filter_map(|c| match c {
                    DrawCommand::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert!(
                texts.iter().any(|t| t.contains(expected)),
                "fixture {name} missing expected text {expected:?}; got {texts:?}"
            );
        }
    }

    #[test]
    fn team_changes_fixture_opens_changes_tab_and_command_running_matches_pulse() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_demo_state("team-changes");
        assert_eq!(app.right_stage, crate::inspector::RightStageMode::Changes);
        let frame = app.render_frame(1440.0, 900.0, 2.0);
        let texts: Vec<&str> = frame
            .scene
            .commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        for expected in ["tester", "writer", "check.txt", "notes.txt", "+2"] {
            assert!(
                texts.iter().any(|t| t.contains(expected)),
                "team-changes missing {expected:?}; got {texts:?}"
            );
        }

        let demo = crate::demo::load_demo("command-running", ThemeMode::Light);
        let pulse_cmd = match demo.pulse {
            Some(crate::pulse::PulseState::RunningTool { command, .. }) => command,
            other => panic!("expected RunningTool pulse, got {other:?}"),
        };
        let card_cmd = demo.turns[0]
            .blocks
            .iter()
            .find_map(|b| match b {
                crate::stream::TurnBlock::Card(crate::stream::StreamCard::Command { cmd, .. }) => {
                    Some(cmd.as_str())
                }
                _ => None,
            })
            .expect("command card");
        assert_eq!(pulse_cmd, card_cmd);
    }

    #[test]
    fn cmd_k_fuzzy_filters_and_cmd_b_toggles_rail() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_demo_state("active");
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        // Toggle rail off with topbar:sidebar
        app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "b".to_owned(),
            repeat: false,
        });
        assert_eq!(app.rail_open_override, Some(false));
    }

    #[test]
    fn queue_and_deck_fixtures_keep_to_their_words() {
        let queued = ["Also cap the retry delay at 5 s", "Then run the whole net test suite", "Rename MAX_RETRIES to RETRY_LIMIT",
            "Add a doc comment on fetch about timeouts", "Log each retry at debug level", "Check the CLI still builds",
            "Bench fetch with a cold server", "Write the changelog line", "Prefer jitter over a fixed delay"];
        for (name, vw, vh) in [("tray-queue-3", 1440.0, 900.0), ("tray-queue-paused", 1440.0, 900.0), ("tray-queue-editing", 1440.0, 900.0),
            ("tray-queue-6-fold", 390.0, 844.0), ("tray-queue-6-open", 1440.0, 900.0), ("tray-queue-and-attach", 1440.0, 900.0)] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.set_reduced_motion(true);
            app.load_demo_state(name);
            let _ = app.render_frame(vw, vh, 1.0);
            let frame = app.render_frame(vw, vh, 1.0);
            let Some(tray) = app.queue_tray.rect else { panic!("{name}: tray drawn") };
            crate::ui::assert_chrome_copy_whitelist(&frame.scene, Some(tray), &queued, &[]);
        }
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_demo_state("deck-running-typing");
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let Some(deck) = frame.scene.hit_regions.iter().rev().find(|h| h.action == "deck:bg").map(|h| h.rect) else { panic!("deck") };
        let ctl = vf_gpui::layout::Rect::new(deck.x, deck.y + deck.h - 40.0, deck.w, 40.0);
        crate::ui::assert_chrome_copy_whitelist(&frame.scene, Some(ctl), &["Qwen3.8-27B", "High", "Ask"], &["Steer", "queue"]);

    }

    /// Every scene of the engine, cache and image slice renders in both themes and at phone
    /// width, keeps its standing copy within the budget and stops asking for frames once still.
    #[test]
    fn engine_cache_and_image_scenes_keep_the_copy_budget_and_settle() {
        use crate::ui::assert_chrome_copy_whitelist;
        use vf_gpui::layout::Rect;
        // (scene, hit region whose rect bounds the checked copy, allowed labels, settles)
        let scenes: [(&str, &str, &[&str], bool); 18] = [
            ("tray-attach-1", "tray:attachments", &[], true),
            ("tray-attach-5-scroll", "tray:attachments", &[], true),
            ("tray-attach-uploading", "tray:attachments", &[], false),
            ("tray-attach-failed", "tray:attachments", &[], true),
            ("tray-attach-unsupported", "tray:attachments", &[], true),
            ("stream-thumbs", "viewer:open", &[], true),
            ("viewer-fit", "viewer:scrim", &["Single", "Compare"], true),
            ("viewer-100", "viewer:scrim", &["Single", "Compare"], true),
            ("model-menu-3-states", "composer:menu_bg", &[], true),
            ("model-menu-no-state", "composer:menu_bg", &[], true),
            ("model-menu-evict-busy", "composer:menu_bg", &[], false),
            ("launchpad-resident", "composer:select_model", &["Warm"], true),
            ("ctx-popover-full", "composer:usage_popover", &["Context", "Cached", "Hand off at", "Hand off now"], true),
            ("ctx-popover-no-kv", "composer:usage_popover", &["Context", "Hand off at", "Hand off now"], true),
            ("ctx-popover-zero", "composer:usage_popover", &["Context", "Cached", "Hand off at", "Hand off now"], true),
            ("ctx-popover-off", "composer:usage_popover", &["Context", "Cached", "Hand off at", "Hand off now"], true),
            ("ctx-popover-no-window", "composer:usage_popover", &["Context"], true),
            ("ctx-popover-pending", "composer:usage_popover", &["Context", "Cached", "Hand off at", "Hand off now"], false),
        ];
        let long = "DeepSeek-V4.1-Terminus-Long-Context-Preview";
        // A long model name is data in any of its shortened forms.
        let shortened: Vec<String> = (1..long.len()).map(|n| format!("{}…", &long[..n])).collect();
        let mut data = vec![
            "Qwen3.8-27B", "Qwen3.8-VL-32B", "Qwen4-35B-A3B", "gpt-6.2", "claude-opus", long,
            "Compare the light session against these captures and list what is still off.",
        ];
        data.extend(shortened.iter().map(String::as_str));
        let texts_of = |frame: &vf_gpui::scene::SceneFrame| -> Vec<String> {
            frame.commands.iter().chain(frame.overlay.iter()).filter_map(|c| match c {
                DrawCommand::Text { text, .. } | DrawCommand::TextRun { text, .. } => Some(text.trim().to_owned()),
                _ => None,
            }).collect()
        };
        for (name, anchor, allowed, settles) in scenes {
            for (mode, vw, vh) in [(ThemeMode::Light, 1440.0, 900.0), (ThemeMode::Dark, 1440.0, 900.0), (ThemeMode::Light, 390.0, 844.0)] {
                // What the page draws under a popover is the scene's content, not its chrome.
                let mut under = Vec::new();
                for base in ["active", "empty"] {
                    let mut b = VfWebApp::new(mode, false);
                    b.load_demo_state(base);
                    under.extend(texts_of(&b.render_frame(vw, vh, 2.0).scene));
                }
                let mut data = data.clone();
                data.extend(under.iter().map(String::as_str));
                let mut app = VfWebApp::new(mode, false);
                app.set_now_ms(1_000);
                app.load_demo_state(name);
                let _ = app.render_frame(vw, vh, 2.0);
                app.set_now_ms(5_000);
                let frame = app.render_frame(vw, vh, 2.0);
                let region = frame
                    .scene
                    .hit_regions
                    .iter()
                    .filter(|r| r.action == anchor)
                    .map(|r| r.rect)
                    .reduce(|a, b| {
                        let x = a.x.min(b.x);
                        let y = a.y.min(b.y);
                        Rect::new(x, y, (a.x + a.w).max(b.x + b.w) - x, (a.y + a.h).max(b.y + b.h) - y)
                    });
                let Some(region) = region else {
                    panic!("{name} at {vw}: no {anchor} region");
                };
                // A viewer's copy is its own overlay.
                let mut checked = frame.scene.clone();
                if anchor == "viewer:scrim" {
                    checked.commands.clear();
                }
                // The context popover always ends with its `Speed` group.
                let speed = ["Speed", "Session", "Last turn", "Prefill", "Decode", "Tokens"];
                let allowed: Vec<&str> = allowed.iter().copied()
                    .chain(speed.into_iter().filter(|_| anchor == "composer:usage_popover")).collect();
                assert_chrome_copy_whitelist(&checked, Some(region), &data, &allowed);
                // The copy this slice removed stays gone anywhere on the page.
                let all = texts_of(&frame.scene);
                for cut in ["Handoff line", "Handoff threshold", "Uploading", "ready", "Drop to attach",
                    "cold", "warm", "wired", "Pin", "Queued for next safe step", "Cache read", "Cache write", "KV"] {
                    assert!(!all.iter().any(|t| t == cut), "{name} at {vw} draws removed copy {cut:?}");
                }
                if settles {
                    app.set_now_ms(9_000);
                    let _ = app.render_frame(vw, vh, 2.0);
                    assert_eq!(app.compute_next_timer_ms(), None, "{name} at {vw} keeps animating");
                }
            }
        }
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn studio_replays_worker_collection_and_image_replies() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let library = "plugin-view-studio-rs-library-pressure";
        app.load_demo_state(library);
        let initial = app.render_frame(1440.0, 900.0, 2.0);
        super::settle_studio_demo_queries(&mut app, &initial, library);
        for expected in (50..2000).step_by(50) {
            let page = app.plugin_views.queries.values().next().unwrap();
            assert_eq!(page.indices.len(), expected);
            app.global.scroll = page.entries.last().unwrap().top;
            let frame = app.render_frame(1440.0, 900.0, 2.0);
            assert!(frame.intents.iter().any(|intent| matches!(intent,
                crate::state::ClientIntent::PluginQuery { args, .. } if args["cursor"].is_string())));
            super::settle_studio_demo_queries(&mut app, &frame, library);
        }
        let page = app.plugin_views.queries.values().next().unwrap();
        assert_eq!((page.indices.len(), page.total), (2000, Some(2000)));
        assert!(page.indices.contains_key("harbor-part-1999"));

        let render = |app: &mut crate::app::VfWebApp, name: &str| {
            app.load_demo_state(name);
            let mut frame = app.render_frame(1440.0, 900.0, 2.0);
            for _ in 0..9 {
                super::settle_studio_demo_queries(app, &frame, name);
                frame = app.render_frame(1440.0, 900.0, 2.0);
            }
            frame
        };
        let sparse_scene = "plugin-view-studio-rs-gallery-sparse";
        let mut sparse = render(&mut app, sparse_scene);
        let more = sparse.scene.hit_regions.iter().find(|hit| hit.action == "view:query_retry").expect("sparse search pauses");
        app.handle_hit_action(&more.action, &more.payload, &mut Vec::new());
        sparse = app.render_frame(1440.0, 900.0, 2.0);
        super::settle_studio_demo_queries(&mut app, &sparse, sparse_scene);
        let sparse = app.render_frame(1440.0, 900.0, 2.0);
        let cell = |frame: &crate::app::RenderedAppFrame, key: &str| {
            frame.scene.hit_regions.iter().any(|hit| hit.action == "view:media_cell" && hit.payload.ends_with(key))
        };
        assert!(cell(&sparse, "/row/#1031"));
        let twins = render(&mut app, "plugin-view-studio-rs-gallery-twins");
        assert!(cell(&twins, "/row/#3031") && cell(&twins, "/row/#3030"));
        let selected = render(&mut app, "plugin-view-studio-gallery-selected");
        assert!(selected.scene.hit_regions.iter().any(|hit| hit.action == "view:selection_bar"));
        for action in ["Compare", "Upscale", "Discuss in chat", "Delete"] {
            assert!(selected.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == action)));
        }
        let draft = render(&mut app, "plugin-view-studio-rs-create-draft");
        let texts: Vec<_> = draft.scene.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::Text { text, .. } | DrawCommand::TextRun { text, .. } => Some(text.as_str()), _ => None }).collect();
        assert!(texts.iter().any(|text| text.contains("r12-style.safetensors 0.8")), "the footer names the draft adapter");
        assert_eq!(texts.iter().filter(|text| **text == "Draft").count(), 3, "the tier choice and a mark on each draft");
        assert!(cell(&draft, "/row/#1") && cell(&draft, "/row/#2") && cell(&draft, "/row/#3"));
        app.load_demo_state(library);
        let narrow = app.render_frame(390.0, 844.0, 2.0);
        assert!(narrow.scene.all_commands().any(|cmd| matches!(cmd,
            DrawCommand::Text { text, .. } if text == "Parts · 2002")));

        app.load_demo_state("plugin-view-studio-compare");
        let samples = app.render_frame(1440.0, 900.0, 2.0);
        let second = samples.scene.hit_regions.iter().find(|hit|
            hit.action == "view:button" && hit.payload.ends_with("/image/1")).expect("second sample");
        let mut intents = Vec::new();
        app.handle_hit_action(&second.action, &second.payload, &mut intents);
        assert!(intents.iter().any(|intent| matches!(intent, crate::state::ClientIntent::PluginUiCall { tool, args, .. }
            if tool == "studio.workbench" && args["op"] == "focus_image" && args["image"] == "#5")));

        let image = render(&mut app, "plugin-view-studio-rs-image-gallery");
        let shown = |expected: &str| image.scene.commands.iter().chain(&image.scene.overlay).any(|command| {
            match command {
                DrawCommand::Text { text, .. } | DrawCommand::TextRun { text, .. } => text.contains(expected),
                _ => false,
            }
        });
        assert!(image.scene.hit_regions.iter().any(|hit| hit.action == "view:stage_image" && hit.rect.h >= 650.0));
        assert!(app.render_frame(390.0, 900.0, 2.0).scene.hit_regions.iter()
            .any(|hit| hit.action == "view:stage_image" && hit.rect.h >= 250.0));
        for text in ["Changed since", "harbor at dusk", "harbor after sunrise", "Raincoat fabric", "Harbor Style"] { assert!(shown(text)); }

        let prompt = render(&mut app, "plugin-view-studio-rs-image-continue");
        let text: String = prompt.scene.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::Text { text, .. } | DrawCommand::TextRun { text, .. } => Some(text.as_str()),
            _ => None,
        }).collect();
        assert!(text.contains("雪 [cut] , 山"), "{text}");
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn strip_keeps_a_pending_batch_in_place_when_its_images_land() {
        use vf_gpui::layout::Rect;
        use serde_json::Value;
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../fixtures/plugins/reference-plugins.json"
        )).unwrap();
        let overlays = &fixture["overlays"];
        let done = &overlays["studio_rs_four"];
        let pending = &overlays["studio_rs_generating"]["demo_strip"];
        let pending_rows = pending["items"].as_array().unwrap();
        let done_rows = done["demo_strip"]["items"].as_array().unwrap();
        assert_eq!((pending_rows.len(), done_rows.len()), (8, 8));
        assert!(pending_rows[..4].iter().all(|row| row["pending"] == true));
        let cell = |scene: &vf_gpui::scene::SceneFrame, row: &Value| -> Option<Rect> {
            let suffix = format!("/row/{}", row["id"].as_str().unwrap());
            scene.hit_regions.iter().find(|hit| hit.action == "view:media_cell" && hit.payload.ends_with(&suffix))
                .map(|hit| hit.rect)
        };
        let name = "plugin-view-studio-rs-create-generating";
        for (vw, vh) in [(1440.0, 1200.0), (1024.0, 1200.0), (390.0, 2000.0)] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.set_now_ms(1_000);
            app.load_demo_state(name);
            let first = app.render_frame(vw, vh, 2.0);
            super::settle_studio_demo_queries(&mut app, &first, name);
            let before = app.render_frame(vw, vh, 2.0);
            let state = app.state.plugin_view_data.get_mut("image-studio").unwrap();
            state["recent_media_receipts"] = done["recent_media_receipts"].clone();
            state["demo_strip"] = done["demo_strip"].clone();
            state["active_tasks"] = serde_json::json!([]);
            let refresh = app.render_frame(vw, vh, 2.0);
            super::settle_studio_demo_queries(&mut app, &refresh, name);
            let after = app.render_frame(vw, vh, 2.0);
            assert!(cell(&before.scene, &pending_rows[0]).is_some(), "{vw}: pending strip did not load");
            for (old, new) in pending_rows.iter().zip(done_rows) {
                assert_eq!(cell(&before.scene, old), cell(&after.scene, new), "{vw}: strip cell moved");
            }
        }
    }

    #[test]
    fn tray_attach_failed_at_390x844_draws_two_visible_thumbnails_and_retry_badge() {
        use crate::tokens::RectExt;
        use vf_gpui::scene::IconId;
        let expected_hashes = [crate::demo::DEMO_IMAGES[0].0, crate::demo::DEMO_IMAGES[2].0];
        for (mode, vw, vh) in [
            (ThemeMode::Dark, 390.0, 844.0),
            (ThemeMode::Light, 390.0, 844.0),
            (ThemeMode::Dark, 1440.0, 900.0),
        ] {
            let mut app = VfWebApp::new(mode, false);
            app.set_now_ms(1_000);
            app.load_demo_state("tray-attach-failed");
            let _ = app.render_frame(vw, vh, 2.0);
            app.set_now_ms(5_000);
            let frame = app.render_frame(vw, vh, 2.0);
            assert!(
                !app.deck_tray.is_animating(app.now_ms)
                    && !app.tray_attachments.borrow().is_animating(app.now_ms),
                "tray-attach-failed at {vw}x{vh} should settle tray and thumbnails in one entrance cycle"
            );
            let Some(tray_rect) = frame
                .scene
                .hit_regions
                .iter()
                .find(|r| r.action == "tray:attachments")
                .map(|r| r.rect)
            else {
                panic!("missing tray:attachments hit region at {vw}x{vh}");
            };
            assert!(tray_rect.w > 100.0 && tray_rect.h >= 48.0, "bad tray rect {tray_rect:?}");

            let mut alpha_stack = vec![1.0_f32];
            let mut thumbs = Vec::new();
            let mut retry_icons = Vec::new();
            for cmd in &frame.scene.commands {
                match cmd {
                    DrawCommand::PushLayer { alpha, .. } => {
                        let cur = *alpha_stack.last().unwrap_or(&1.0);
                        alpha_stack.push(cur * alpha);
                    }
                    DrawCommand::PopLayer => {
                        if alpha_stack.len() > 1 {
                            alpha_stack.pop();
                        }
                    }
                    DrawCommand::Image { hash, rect, .. } => {
                        let cur_alpha = *alpha_stack.last().unwrap_or(&1.0);
                        if rect.y >= tray_rect.y - 1.0 && rect.bottom() <= tray_rect.bottom() + 1.0 {
                            thumbs.push((hash.clone(), *rect, cur_alpha));
                        }
                    }
                    DrawCommand::Icon { id: IconId::Retry, rect, .. } => {
                        let cur_alpha = *alpha_stack.last().unwrap_or(&1.0);
                        if rect.y >= tray_rect.y - 1.0 && rect.bottom() <= tray_rect.bottom() + 1.0 {
                            retry_icons.push((*rect, cur_alpha));
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(
                thumbs.len(),
                2,
                "expected 2 attachment thumbnail images at {vw}x{vh}, got {thumbs:?}"
            );
            for (idx, (hash, rect, alpha)) in thumbs.iter().enumerate() {
                assert_eq!(Some(hash.as_str()), expected_hashes.get(idx).copied(), "thumb {idx} hash mismatch");
                assert_eq!(rect.w, crate::tray_attachments::THUMB);
                assert_eq!(rect.h, crate::tray_attachments::THUMB);
                assert!(
                    rect.x >= 0.0 && rect.right() <= vw && rect.y >= 0.0 && rect.bottom() <= vh,
                    "thumb {idx} outside viewport {vw}x{vh}: {rect:?}"
                );
                assert!(
                    *alpha >= 0.99,
                    "thumb {idx} at {vw}x{vh} rendered with alpha={alpha}"
                );
            }
            let Some((_, failed_rect, _)) = thumbs.get(1) else {
                panic!("missing second thumb at {vw}x{vh}");
            };
            assert!(
                retry_icons.iter().any(|(r, alpha)| {
                    *alpha >= 0.99
                        && r.x >= failed_rect.x
                        && r.right() <= failed_rect.right()
                        && r.y >= failed_rect.y
                        && r.bottom() <= failed_rect.bottom()
                }),
                "missing visible Retry icon inside failed thumb {failed_rect:?} at {vw}x{vh}: {retry_icons:?}"
            );
        }
    }
}


/// Populates the shell from the same wire records as a session snapshot.
pub(crate) fn global_demo(app: &mut crate::app::VfWebApp, name: &str) {
    use crate::global_stage::{GlobalRoute, SettingsTab};
    use crate::state::PluginRegistration;
    use vf_harness_proto::ext::{PluginCapabilities, PluginTool, ServiceSpec};

    if name.starts_with("global-workbench") {
        let fixture: Value = serde_json::from_str(include_str!("../../../fixtures/plugins/workbench.json"))
            .expect("workbench fixture");
        let mut plugin: PluginRegistration = serde_json::from_value(fixture["plugin"].clone())
            .expect("workbench registration");
        plugin.origin = vf_harness_proto::ext::Origin::UserGlobal;
        let id = plugin.plugin_id.clone();
        let mut state = fixture["view_state"].clone();
        state["user_docs"] = std::mem::take(&mut state["workspace_docs"]);
        for view in &mut plugin.views {
            for source in view.data.values_mut() {
                if let Some(name) = source.strip_prefix("docs.workspace.") {
                    *source = format!("docs.user.{name}");
                }
            }
        }
        let view = plugin.views.first().expect("workbench view").clone();
        let plugin_title = plugin.title().to_owned();
        app.state.register_plugin_entry(plugin);
        app.state.plugin_view_data.insert(id.clone(), state);
        app.global.catalog_loaded = true;
        app.global.origin = app.active_rail_uid().map(str::to_owned);
        app.global.route = Some(GlobalRoute::Page { plugin: id.clone(), view: view.id.clone(), param: None });
        let instance = crate::view_renderer::instance(&id, &view.id, None);
        match name {
            "global-workbench-folded" => app.state.set_local_value(&instance, "side0", json!(false)),
            "global-workbench-menu" | "global-workbench-search" | "global-workbench-search-empty" => {
                app.page_interaction.menu = Some("side0/0".into());
                app.page_interaction.menu_query = match name {
                    "global-workbench-search" => "room".into(),
                    "global-workbench-search-empty" => "vinyl".into(),
                    _ => String::new(),
                };
            }
            "global-workbench-multiselect" => app.page_interaction.menu = Some(r#"side0/1/key:"channels""#.into()),
            "global-workbench-single-select" => app.page_interaction.menu = Some(r#"side0/1/key:"mode""#.into()),
            "global-workbench-running" => {
                let Some(vf_harness_proto::view::ViewNode::Button { action: Some(action), .. }) =
                    view.spec.as_ref().and_then(|spec| spec.footer.as_ref()).map(|footer| footer.primary.as_ref())
                else { panic!("workbench footer run"); };
                app.state.connection = crate::state::ConnectionStatus::Connected;
                app.state.active_runs.clear();
                let doc = std::sync::Arc::new(crate::view_renderer::document(&app.state, &id, &view, None));
                app.activate_view_action(crate::view_renderer::ViewButtonAction {
                    id: "footer/primary".into(), plugin_id: id, instance_id: instance,
                    action: action.clone(), doc, item: None, value: Value::Null,
                    input: None, on_change: None, keep_menu_open: false,
                    plugin_title, target_title: view.title.clone(), button_label: None, disabled: None,
                }, &mut Vec::new());
            }
            _ => {}
        }
        return;
    }

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../fixtures/plugins/reference-plugins.json"
    ))
    .expect("reference plugins");
    let registrations = fixture["plugins"]
        .as_array()
        .expect("reference plugin registrations");
    let reference = |id: &str| -> PluginRegistration {
        let entry = registrations
            .iter()
            .find(|entry| entry["plugin_id"] == id)
            .unwrap();
        serde_json::from_value(entry.clone()).unwrap()
    };
    let installed = |id: &str,
                     title: &str,
                     version: &str,
                     hash: &str,
                     views: &[vf_harness_proto::view::PluginView],
                     capabilities: &PluginCapabilities,
                     service_health: Value| {
        json!({
            "plugin_id": id, "origin": "user_global", "content_hash": hash,
            "manifest": { "title": title, "version": version, "views": views, "capabilities": capabilities },
            "enabled": true,
            "health": { "healthy": { "consecutive_failures": 0 } },
            "service_health": service_health, "diagnostic": null,
        })
    };

    let size: usize = match name {
        "global-settings-empty" => 0,
        "global-rail-eight" | "global-rail-more" => 8,
        "global-rail-safe"
        | "global-rail-three"
        | "global-settings-plugins"
        | "global-settings-menu" => 3,
        _ => 1,
    };
    let mut global_plugins = Vec::new();
    if size > 0 {
        let mut studio = fixture["global_plugins"][0].clone();
        if name == "global-page-return" {
            // Compose is a host capability. Use a separate fixture action to keep
            // the new-session target covered when this plugin uses direct runs.
            studio["manifest"]["views"][0]["spec"]["sidebar"] = json!([]);
            studio["manifest"]["views"][0]["spec"]["footer"] = Value::Null;
            studio["manifest"]["views"][0]["spec"]["sections"] = json!([{
                "kind":"section", "actions":[{"kind":"button","label":"Open draft",
                    "primary":true,"action":{"kind":"compose","text":"A study of window light"}}]
            }]);
        }
        global_plugins.push(studio);
        app.state.plugin_view_data.insert("image-studio".into(), fixture["view_state"]["image-studio"].clone());
    }

    let home = reference("home-assistant");
    let titles = [
        ("devices", "Devices"),
        ("notes", "Notes"),
        ("artifacts", "Artifacts"),
        ("reader", "Reader"),
        ("reports", "Reports"),
        ("search", "Search"),
        ("tasks", "Tasks"),
    ];
    for (i, (id, title)) in titles.into_iter().take(size.saturating_sub(1)).enumerate() {
        let title = if name == "global-rail-safe" && id == "notes" {
            "Project planning notes"
        } else {
            title
        };
        let service_health = if i == 0 {
            json!({"state": "restarting", "crash_count": 2, "reason": "Service restarting"})
        } else {
            Value::Null
        };
        global_plugins.push(installed(
            id,
            title,
            "0.4.1",
            &format!("{:07x}", 0xe02d228 + i),
            &home.views,
            &PluginCapabilities {
                tools: vec![PluginTool::Name("home.list_devices".into())],
                slots: vec!["page".into()],
                state: true,
                service: Some(ServiceSpec::default()),
                ..Default::default()
            },
            service_health,
        ));
    }
    app.apply_global_settings(
        &json!({
            "host": { "can_sign_out": false },
            "global_plugins": global_plugins,
            "mcp_servers": [],
            "mcp_config_path": null,
        })
        .to_string(),
    );
    if matches!(name, "global-settings-plugins" | "global-settings-menu") {
        let mut plugin = home;
        plugin.plugin_id = "workspace-devices".into();
        plugin.title = Some("Workspace devices".into());
        plugin.version = Some("0.8.2".into());
        plugin.service_health = Some(vf_harness_proto::events::ServiceHealthView::Quarantined {
            crash_count: 5,
            span_s: 20,
            reason: "Service exited".into(),
            stderr: String::new(),
        });
        app.state.register_plugin_entry(plugin);
    }

    let page = |plugin: &str, view: &str, param: Option<&str>| GlobalRoute::Page {
        plugin: plugin.into(),
        view: view.into(),
        param: param.map(str::to_owned),
    };
    app.global.route = Some(match name {
        "global-draft-replaced" | "global-page-direct" | "global-page-return" => {
            page("image-studio", "create", None)
        }
        "global-rail-eight" | "global-rail-more" => page("tasks", "devices", None),
        "global-settings-empty"
        | "global-settings-plugins"
        | "global-settings-plugins-direct"
        | "global-settings-menu" => GlobalRoute::Settings {
            tab: SettingsTab::Plugins,
        },
        _ => GlobalRoute::Settings {
            tab: SettingsTab::General,
        },
    });
    if !matches!(
        name,
        "global-page-direct" | "global-settings-plugins-direct"
    ) {
        app.global.origin = app.active_rail_uid().map(str::to_owned);
    }
    app.rail_open_override = Some(true);
    app.panels.drawer_left_open =
        name.starts_with("global-rail-") || name == "global-settings-empty";
    app.global.more = name == "global-rail-more";
    app.host_menu_open = name == "global-settings-menu";
    if name == "global-rail-safe" {
        app.state.safe_mode = true;
    }
}
