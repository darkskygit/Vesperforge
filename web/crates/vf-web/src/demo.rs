use vf_gpui::theme::ThemeMode;

use crate::app::sessions::SessionListView;
use crate::inspector::{ChangedFileSummary, DiffPreviewLine, MemberPeekData, RightStageMode};
use crate::launchpad::{LaunchpadModelItem, ModelResidency, StarterAction};
use crate::palette::{PaletteGroup, PaletteItem};
use crate::pulse::PulseState;
use crate::state::{SessionStatus, SessionSummary, TeamListing};
use crate::composer::{BranchDraft, DraftAttachment, QueuedMessage, SentSteerItem, AttachmentUploadState};
use crate::stream::{
    BentoAgentCard, ChangedFile, StreamAttachment, StreamCard, StreamMilestone, StreamTurn,
    ToolStatus, ToolStep, TurnBlock,
};
use crate::topbar::TopbarChanges;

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
    pub changes: TopbarChanges,
    pub empty_state: bool,
    pub pulse: Option<PulseState>,
    pub deck_states_showcase: bool,
    pub bento: Vec<BentoAgentCard>,
    pub turns: Vec<StreamTurn>,
    pub peek: Option<MemberPeekData>,
    pub right_stage: RightStageMode,
    pub starters: Vec<StarterAction>,
    pub models: Vec<LaunchpadModelItem>,
    pub palette_open: bool,
    pub palette_query: String,
    pub palette_items: Vec<PaletteItem>,
    pub is_team: bool,
    pub changed_files: Vec<ChangedFileSummary>,
    pub permission_full_access: bool,
    pub context_popover_open: bool,
    pub workspace_git: bool,
    pub workspace_worktree: bool,
    /// Composer draft of the demo branch: its text and queue.
    pub draft: Option<BranchDraft>,
    /// Opens the queue tray unfolded.
    pub queue_expanded: bool,
    /// A rewind review: the plan, whether `Files only` is picked.
    pub rewind: Option<(serde_json::Value, bool)>,
    /// A toast with an action: its text and action label.
    pub undo_toast: Option<(String, String)>,
    /// Work rows that start open.
    pub open_work: Vec<(i64, usize)>,
    /// The session row whose `···` menu is open.
    pub rail_menu: Option<String>,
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
            attachments: if i == 1 {
                vec![DraftAttachment {
                    id: "a-1".to_owned(),
                    name: "timeout-trace.png".to_owned(),
                    mime: "image/png".to_owned(),
                    byte_len: 184_000,
                    state: AttachmentUploadState::Ready {
                        recipe_hash: "demo".to_owned(),
                    },
                }]
            } else {
                Vec::new()
            },
        })
        .collect()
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
        output: String::new(),
        changed: changed.map(|(path, added, removed)| ChangedFile {
            path: path.to_owned(),
            added,
            removed,
        }),
    })
}

/// A finished turn whose steps fold into one work row, then a turn whose steps stand alone.
fn work_turns() -> Vec<StreamTurn> {
    let turn = |node_id: i64, prompt: &str, blocks: Vec<TurnBlock>| StreamTurn {
        node_id,
        is_fork: false,
        is_live: false,
        is_error: false,
        is_approval: false,
        recipient: None,
        picked_up: false,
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
    };
    vec![
        turn(
            1,
            "Add a retry with backoff to fetch() and keep the tests green.",
            vec![
                TurnBlock::Thought { node_id: 2, duration_ms: Some(3_400), detail: String::new(), live: false },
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
            title: "fetch retry backoff".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 2,
            preview: String::new(),
            status: SessionStatus::Running,
            updated_ms: anchor,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-cli".to_owned(),
            workspace: "vesperforge".to_owned(),
            title: "Port CLI flags to derive".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::AsksYou,
            updated_ms: anchor - 60_000,
            team: None,
            isolation: Some(vf_harness_proto::workspace::IsolationKind::Worktree),
        },
        SessionSummary {
            uid: "demo-team".to_owned(),
            workspace: "vesperforge".to_owned(),
            title: "Release 0.9 checklist".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::AsksYou,
            updated_ms: anchor - 120_000,
            team: Some(TeamListing {
                id: 1,
                members: 4,
                last_from: None,
            }),
            isolation: None,
        },
        SessionSummary {
            uid: "demo-sched".to_owned(),
            workspace: "vesperforge".to_owned(),
            title: "Explain scheduler admission".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            updated_ms: anchor - 2 * hr,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-glass".to_owned(),
            workspace: "vesperforge".to_owned(),
            title: "Glass alignment check".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Failed,
            updated_ms: anchor - 6 * day,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-cold".to_owned(),
            workspace: "vesperforge".to_owned(),
            title: "Profile cold start".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            updated_ms: anchor - 5 * day,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-mob".to_owned(),
            workspace: "affine-native".to_owned(),
            title: "Mobile table selection".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            updated_ms: anchor - 7 * day,
            team: None,
            isolation: None,
        },
        SessionSummary {
            uid: "demo-yocto".to_owned(),
            workspace: "affine-native".to_owned(),
            title: "y-octo export bench".to_owned(),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            updated_ms: anchor - 8 * day,
            team: None,
            isolation: None,
        },
    ];
    view.rows = rows;
    view.sync_order();
    view.loaded = true;
    view
}

/// Loads a fixture by name. The queue, rewind, stream and export fixtures build on `active`.
pub fn load_demo(name: &str, mode: ThemeMode) -> DemoOverride {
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
        "rewind-no-files-toast" => DemoOverride {
            pulse: None,
            draft: Some(BranchDraft {
                text: "Add a retry with backoff to fetch() and keep the tests green.".to_owned(),
                ..BranchDraft::default()
            }),
            undo_toast: Some(("Rewound".to_owned(), "Undo".to_owned())),
            ..base(mode)
        },
        "rewind-dialog-default" => DemoOverride { pulse: None, rewind: Some((rewind_plan(false), false)), ..base(mode) },
        "rewind-dialog-files-only" => DemoOverride { pulse: None, rewind: Some((rewind_plan(false), true)), ..base(mode) },
        "rewind-dialog-untracked" => DemoOverride { pulse: None, rewind: Some((rewind_plan(true), false)), ..base(mode) },
        "work-row-open" => DemoOverride { pulse: None, turns: work_turns(), open_work: vec![(1, 0)], ..base(mode) },
        "step-durations" => DemoOverride { pulse: None, turns: work_turns(), ..base(mode) },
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
            residency: ModelResidency::Hot {
                context_label: "1M".to_owned(),
            },
            selected: true,
        },
        LaunchpadModelItem {
            id: "qwen4-35b".to_owned(),
            name: "Qwen4-35B-A3B".to_owned(),
            residency: ModelResidency::Loading { percent: 62.0 },
            selected: false,
        },
        LaunchpadModelItem {
            id: "deepseek-v4".to_owned(),
            name: "DeepSeek-V4.1".to_owned(),
            residency: ModelResidency::Cold,
            selected: false,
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
                StarterAction::StartTeam,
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
        "approval-plain" | "approval-split" | "approval-split-menu" | "approval-split-menu-bottom" => {
            let split = name != "approval-plain";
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
                        recipient: None,
                        picked_up: false,
                        prompt: "Audit the stream layout and scroll metrics.".to_owned(),
                        attachments: Vec::new(),
                        sibling_idx: 1,
                        sibling_total: 1,
                        steps: vec![
                            StreamStepRow::ThoughtAndReads {
                                thought_s: Some(3),
                                read_count: 4,
                                node_id: base + 1,
                                detail: "Checked stream cards and deck clearance.".to_owned(),
                            },
                        ],
                        prose: "Verified that the stream axis reserves 28px above the Command Deck.\n\nWhen an approval card sits at the bottom of the scroll viewport, the split dropdown flips upward above the button so the Deck never covers it.\n\nNext I will run the web crate unit test suite to verify the hit-test order on the Overlay layer.".to_owned(),
                        trailing_prose: "Ready to run the test command.".to_owned(),
                        show_caret: false,
                        caret_alpha: 0.0,
                        receipt: Some("3 steps · 4.1s".to_owned()),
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
                recipient: None,
                picked_up: false,
                prompt: "Run the web crate unit tests.".to_owned(),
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
                    approval_id: "appr-1".to_owned(),
                    who: "bash".to_owned(),
                    scope_tags: vec!["bash".to_owned()],
                    command: "cargo test -p vf-web".to_owned(),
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
        | "at-team-members" | "slash-with-skills" | "prompt-with-mentions" => {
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
                recipient: None,
                picked_up: false,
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
                changes: TopbarChanges {
                    files: 2,
                    added: 38,
                    removed: 11,
                },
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
        "cmdk-error" => DemoOverride {
            active: true,
            state_name: "cmdk-error".to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "Glass alignment check".to_owned(),
            branch_name: "main".to_owned(),
            branch_count: 1,
            changes: TopbarChanges {
                files: 2,
                added: 38,
                removed: 11,
            },
            turns: demo_turns(vec![
                DemoTurn {
                    node_id: 1,
                    is_fork: false,
                    is_live: false,
                    is_error: false,
                    is_approval: false,
                    recipient: None,
                    picked_up: false,
                    prompt: "Check the frontend optical alignment and glass depth.".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 1,
                    sibling_total: 1,
                    steps: vec![StreamStepRow::ThoughtAndReads {
                        thought_s: Some(4),
                        read_count: 6,
                        node_id: 1,
                        detail: String::new(),
                    }],
                    prose: "Fixed optical centering in `boot.js` and the glass budget check. Context accounting now matches the pill.".to_owned(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: Some("9.8s   49.6 tok/s   KV 88%".to_owned()),
                    cards: vec![
                        StreamCard::Diff {
                            file: ChangedFileSummary {
                                path: "web/boot.js".to_owned(),
                                status_char: 'M',
                                added: 18,
                                removed: 4,
                                preview_lines: vec![
                                    DiffPreviewLine {
                                        line_no: Some(142),
                                        sign: '-',
                                        text: "ctx.textBaseline = \"top\";".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                    DiffPreviewLine {
                                        line_no: Some(142),
                                        sign: '+',
                                        text: "const cap = capHeight(ctx, cmd.font);".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                    DiffPreviewLine {
                                        line_no: Some(143),
                                        sign: '+',
                                        text: "ctx.textBaseline = \"alphabetic\";".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                    DiffPreviewLine {
                                        line_no: Some(144),
                                        sign: '+',
                                        text: "const y = cmd.y + (cmd.line_height + cap) / 2;".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                    DiffPreviewLine {
                                        line_no: Some(145),
                                        sign: ' ',
                                        text: "ctx.fillText(cmd.text, cmd.x, y);".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                ],
                                binary: false,
                                truncated: false,
                                has_revert: true,
                            },
                            more_lines: 12,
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
                    recipient: None,
                    picked_up: false,
                    prompt: "Compare against this screenshot and list what is still off.".to_owned(),
                    attachments: vec![StreamAttachment {
                        name: "m5u-session-light.png".to_owned(),
                        dims: "2880×1800".to_owned(),
                    }],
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
        "team" => DemoOverride {
            active: true,
            state_name: "team".to_owned(),
            workspace_name: "vesperforge".to_owned(),
            workspace_path: "~/Source/Vesperforge".to_owned(),
            session_title: "Release 0.9 checklist".to_owned(),
            branch_name: "main".to_owned(),
            branch_count: 1,
            changes: TopbarChanges {
                files: 5,
                added: 120,
                removed: 31,
            },
            is_team: true,
            pulse: Some(PulseState::TeamRunning {
                running_count: 2,
                tok_s: 61.8,
                sparkline: vec![52.0, 56.0, 58.0, 55.0, 61.0, 64.0, 60.0, 65.0, 62.0, 59.0, 61.0, 64.0, 60.0, 63.0, 61.8],
                lanes_active: 2,
                lanes_total: 4,
                total_tok_k: 184.0,
                elapsed_s: 108,
            }),
            bento: vec![
                BentoAgentCard {
                    session_uid: "lead".to_owned(),
                    name: "Lead".to_owned(),
                    is_lead: true,
                    running: true,
                    needs_approval: false,
                    action_text: "Coordinating 2 tasks".to_owned(),
                    action_mono: false,
                    context_fraction: 0.14,
                    handoff_fraction: 0.60,
                    tokens_label: "42k".to_owned(),
                    added: 0,
                    removed: 0,
                    selected: false,
                },
                BentoAgentCard {
                    session_uid: "w1".to_owned(),
                    name: "worker-1".to_owned(),
                    is_lead: false,
                    running: true,
                    needs_approval: false,
                    action_text: "cargo test -p kernel".to_owned(),
                    action_mono: true,
                    context_fraction: 0.32,
                    handoff_fraction: 0.60,
                    tokens_label: "96k".to_owned(),
                    added: 41,
                    removed: 9,
                    selected: true,
                },
                BentoAgentCard {
                    session_uid: "w2".to_owned(),
                    name: "worker-2".to_owned(),
                    is_lead: false,
                    running: false,
                    needs_approval: true,
                    action_text: "Needs approval".to_owned(),
                    action_mono: false,
                    context_fraction: 0.15,
                    handoff_fraction: 0.60,
                    tokens_label: "46k".to_owned(),
                    added: 0,
                    removed: 0,
                    selected: false,
                },
            ],
            turns: demo_turns(vec![
                DemoTurn {
                    node_id: 1,
                    is_fork: false,
                    is_live: false,
                    is_error: false,
                    is_approval: false,
                    recipient: Some("@Everyone".to_owned()),
                    picked_up: false,
                    prompt: "Freeze main and list what blocks 0.9.".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 1,
                    sibling_total: 1,
                    steps: vec![StreamStepRow::Milestone {
                        who: "worker-2".to_owned(),
                        what: "report ready, 3 findings".to_owned(),
                        spawned: Vec::new(),
                        added: 0,
                        removed: 0,
                        time: "13:51".to_owned(),
                        is_fork: false,
                    }],
                    prose: "Two blockers. Hover and press feedback is missing on some controls, and the glass tiers drift between light and dark.".to_owned(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: None,
                    cards: Vec::new(),
                },
                DemoTurn {
                    node_id: 2,
                    is_fork: false,
                    is_live: false,
                    is_error: false,
                    is_approval: true,
                    recipient: Some("@Lead".to_owned()),
                    picked_up: true,
                    prompt: "Verify liquid glass and hover feedback on every clickable control.".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 1,
                    sibling_total: 1,
                    steps: vec![
                        StreamStepRow::Milestone {
                            who: "Lead".to_owned(),
                            what: "spawned".to_owned(),
                            spawned: vec!["worker-1".to_owned(), "worker-2".to_owned()],
                            added: 0,
                            removed: 0,
                            time: "14:02".to_owned(),
                            is_fork: true,
                        },
                        StreamStepRow::Milestone {
                            who: "worker-1".to_owned(),
                            what: "patch ready, 2 files".to_owned(),
                            spawned: Vec::new(),
                            added: 41,
                            removed: 9,
                            time: "14:06".to_owned(),
                            is_fork: false,
                        },
                    ],
                    prose: "Splitting this in two. worker-1 audits hover and press states in `vf-gpui`. worker-2 refreshes the glass snapshots.".to_owned(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: None,
                    cards: vec![StreamCard::Approval {
                        approval_id: "appr-1".to_owned(),
                        who: "worker-2".to_owned(),
                        scope_tags: vec!["workspace write".to_owned(), "14 files".to_owned()],
                        command: "node scripts/glass_shots.mjs --update".to_owned(),
                        armed: true,
                        session_rule: None,
                    }],
                },
            ]),
            right_stage: RightStageMode::MemberPeek {
                session_uid: "w1".to_owned(),
            },
            peek: Some(MemberPeekData {
                name: "worker-1".to_owned(),
                badge: "copy".to_owned(),
                session_uid: "w1".to_owned(),
                read_summary: Some("Read 4 files".to_owned()),
                read_elapsed: Some("1.1s".to_owned()),
                diff_card: None,
                bash_cmd: Some("cargo test -p kernel".to_owned()),
                bash_running: true,
                bash_elapsed: Some("38s".to_owned()),
                bash_tail: vec![
                    "running 18 tests".to_owned(),
                    "test rollback::preflight_conflict ... ok".to_owned(),
                    "test rollback::restores_three_files ... ok".to_owned(),
                ],
                patch_added: 41,
                patch_removed: 9,
                files: vec![
                    ChangedFileSummary {
                        path: "src/rollback.rs".to_owned(),
                        status_char: 'M',
                        added: 24,
                        removed: 6,
                        binary: false,
                        truncated: false,
                        has_revert: false,
                        preview_lines: vec![
                            DiffPreviewLine {
                                line_no: Some(88),
                                sign: '-',
                                text: "let tip = self.head;".to_owned(),
                                is_hunk_sep: false,
                            },
                            DiffPreviewLine {
                                line_no: Some(88),
                                sign: '+',
                                text: "let tip = self.resolve(anchor)?;".to_owned(),
                                is_hunk_sep: false,
                            },
                            DiffPreviewLine {
                                line_no: Some(89),
                                sign: '+',
                                text: "self.preflight(tip, &paths)?;".to_owned(),
                                is_hunk_sep: false,
                            },
                            DiffPreviewLine {
                                line_no: Some(90),
                                sign: ' ',
                                text: "for p in paths {".to_owned(),
                                is_hunk_sep: false,
                            },
                        ],
                    },
                    ChangedFileSummary {
                        path: "tests/rb.rs".to_owned(),
                        status_char: 'M',
                        added: 17,
                        removed: 3,
                        binary: false,
                        truncated: false,
                        has_revert: false,
                        preview_lines: Vec::new(),
                    },
                ],
            }),
            ..Default::default()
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
        "changes-3-open" | "changes-line-hover" | "changes-maximized" | "changes-apply-header"
        | "apply-preflight" | "apply-conflict" | "archive-dirty-worktree" => {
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
            d.changes.files = d.changed_files.len();
            d.changes.added = d.changed_files.iter().map(|f| f.added).sum();
            d.changes.removed = d.changed_files.iter().map(|f| f.removed).sum();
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
            d.changes.files = 8;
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
            d.changes.files = d.changed_files.len();
            d
        }
        "bento-4" | "bento-6" | "bento-12" => {
            let n = match name {
                "bento-4" => 4,
                "bento-6" => 6,
                _ => 12,
            };
            let mut d = load_demo("team", mode);
            d.state_name = name.to_owned();
            d.right_stage = RightStageMode::Closed;
            d.bento = (0..n)
                .map(|i| BentoAgentCard {
                    session_uid: format!("w{i}"),
                    name: if i == 0 { "Lead".to_owned() } else { format!("worker-{i}") },
                    is_lead: i == 0,
                    running: i % 2 == 1,
                    needs_approval: i == 1,
                    action_text: if i == 1 {
                        "Needs approval".to_owned()
                    } else if i % 2 == 1 {
                        "Running".to_owned()
                    } else {
                        "Idle".to_owned()
                    },
                    action_mono: false,
                    context_fraction: ((i as f32 + 1.0) * 0.07).clamp(0.1, 0.9),
                    handoff_fraction: 0.6,
                    tokens_label: format!("{}k", 20 + i * 10),
                    added: if i < 2 { 12 } else { 0 },
                    removed: if i < 2 { 3 } else { 0 },
                    selected: false,
                })
                .collect();
            d
        }
        "peek-running" => {
            let mut d = load_demo("team", mode);
            d.state_name = name.to_owned();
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
            changes: TopbarChanges {
                files: 2,
                added: 39,
                removed: 1,
            },
            pulse: Some(PulseState::Decoding {
                tok_s: 47.3,
                sparkline: vec![38.0, 41.0, 44.0, 40.0, 46.0, 49.0, 47.0, 51.0, 48.0, 45.0, 47.0, 50.0, 46.0, 48.0, 47.0],
                kv_percent: Some(94),
                prefill_k: Some(18.4),
                elapsed_s: 12.4,
            }),
            right_stage: match name {
                "changes" => RightStageMode::Changes,
                "map" => RightStageMode::Map,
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
                    recipient: None,
                    picked_up: false,
                    prompt: "Why does fetch give up on the first timeout?".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 1,
                    sibling_total: 1,
                    steps: vec![StreamStepRow::ThoughtAndReads {
                        thought_s: Some(6),
                        read_count: 2,
                        node_id: 1,
                        detail: String::new(),
                    }],
                    prose: "`fetch()` in `src/net.rs` calls `send` once and returns the first error, so a single timeout fails the whole call.".to_owned(),
                    trailing_prose: String::new(),
                    show_caret: false,
                    caret_alpha: 0.0,
                    receipt: Some("6.2s   52.1 tok/s   KV 91%".to_owned()),
                    cards: Vec::new(),
                },
                DemoTurn {
                    node_id: 2,
                    is_fork: true,
                    is_live: true,
                    is_error: false,
                    is_approval: false,
                    recipient: None,
                    picked_up: false,
                    prompt: "Add a retry with backoff to fetch() and keep the tests green.".to_owned(),
                    attachments: Vec::new(),
                    sibling_idx: 2,
                    sibling_total: 2,
                    steps: vec![StreamStepRow::ThoughtAndReads {
                        thought_s: Some(8),
                        read_count: 2,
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
                                preview_lines: vec![
                                    DiffPreviewLine {
                                        line_no: Some(41),
                                        sign: ' ',
                                        text: "pub async fn fetch(&self, req: Request) -> Result<Response> {".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                    DiffPreviewLine {
                                        line_no: Some(42),
                                        sign: '-',
                                        text: "    self.send(req).await".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                    DiffPreviewLine {
                                        line_no: Some(42),
                                        sign: '+',
                                        text: "    let mut delay = Duration::from_millis(200);".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                    DiffPreviewLine {
                                        line_no: Some(43),
                                        sign: '+',
                                        text: "    for _ in 0..MAX_RETRIES {".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                    DiffPreviewLine {
                                        line_no: Some(44),
                                        sign: '+',
                                        text: "        match self.send(req.clone()).await {".to_owned(),
                                        is_hunk_sep: false,
                                    },
                                ],
                                binary: false,
                                truncated: false,
                                has_revert: true,
                            },
                            more_lines: 6,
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
                            cmd: "cargo test -p net".to_owned(),
                            passed_label: Some("12 passed".to_owned()),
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

/// Fixture turn written in the order the fixture reads best: steps, text, cards, closing text.
struct DemoTurn {
    node_id: i64,
    is_fork: bool,
    is_live: bool,
    is_error: bool,
    is_approval: bool,
    recipient: Option<String>,
    picked_up: bool,
    prompt: String,
    attachments: Vec<StreamAttachment>,
    sibling_idx: usize,
    sibling_total: usize,
    steps: Vec<StreamStepRow>,
    prose: String,
    trailing_prose: String,
    show_caret: bool,
    caret_alpha: f32,
    receipt: Option<String>,
    cards: Vec<StreamCard>,
}

enum StreamStepRow {
    ThoughtAndReads {
        thought_s: Option<u32>,
        #[allow(dead_code)]
        read_count: usize,
        node_id: i64,
        detail: String,
    },
    Milestone {
        who: String,
        what: String,
        spawned: Vec<String>,
        added: usize,
        removed: usize,
        time: String,
        is_fork: bool,
    },
}

fn demo_turns(turns: Vec<DemoTurn>) -> Vec<StreamTurn> {
    turns
        .into_iter()
        .map(|t| {
            let mut blocks = Vec::new();
            let mut milestones = Vec::new();
            for step in t.steps {
                match step {
                    StreamStepRow::ThoughtAndReads { thought_s, node_id, detail, .. } => blocks.push(TurnBlock::Thought {
                        node_id,
                        duration_ms: thought_s.map(|s| u64::from(s) * 1000),
                        detail,
                        live: false,
                    }),
                    StreamStepRow::Milestone { who, what, spawned, added, removed, time, is_fork } => {
                        milestones.push(TurnBlock::Milestone(StreamMilestone { who, what, spawned, added, removed, time, is_fork }));
                    }
                }
            }
            if !t.prose.is_empty() {
                blocks.push(TurnBlock::Prose(t.prose));
            }
            blocks.extend(milestones);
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
                recipient: t.recipient,
                picked_up: t.picked_up,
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
            }
        })
        .collect()
}
