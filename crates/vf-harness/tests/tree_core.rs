//! Deterministic tests for generation telemetry, PathSnapshot slimming, causal tree navigation,
//! node bookmarks, and on-demand turn details with historical file diffs.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use rusqlite::Connection;
use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::builtin;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::router;
use vf_harness::kernel::db;
use vf_harness::kernel::lock::ProcLock;
use vf_harness::kernel::model::{
    Delta, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq, Usage,
};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, KernelError, SessionKernel};
use vf_harness_proto::events::{
    ContentPart, KernelCommand, RunPhase, RunProgressStage, ServerEvent, TeamPreset,
};
use vf_harness_proto::tree::{
    NodeKind, OpId, SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES, SessionAddr, SessionTreeView,
    ToolApprovalSource, TreeNavigateMode, TreeNavigatePlacement, TreeNavigatePreview,
    TreeNavigateRequest, TurnDetailView,
};
use vf_harness_proto::session::SpeedTotals;
use vf_harness_proto::workspace::GitFileStatus;

type ScriptedReply = Box<dyn FnOnce(ModelRequest) -> Result<ModelTurn, ModelError> + Send>;

#[derive(Default)]
struct ScriptedModel {
    replies: Mutex<VecDeque<ScriptedReply>>,
    seen: Mutex<Vec<ModelRequest>>,
}

impl ScriptedModel {
    fn new(turns: Vec<ModelTurn>) -> Self {
        let model = Self::default();
        for turn in turns {
            model.push_turn(turn);
        }
        model
    }

    fn push_turn(&self, turn: ModelTurn) {
        self.replies
            .lock()
            .unwrap()
            .push_back(Box::new(move |_| Ok(turn)));
    }

    fn push_error(&self, kind: &str, message: &str) {
        let kind = kind.to_owned();
        let message = message.to_owned();
        self.replies.lock().unwrap().push_back(Box::new(move |_| {
            Err(ModelError { kind, message })
        }));
    }
}

impl Model for ScriptedModel {
    fn family(&self) -> &str {
        "scripted"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        self.seen.lock().unwrap().push(req.clone());
        let next = self.replies.lock().unwrap().pop_front();
        Box::pin(async move {
            let Some(reply) = next else {
                return Err(ModelError {
                    kind: "model".to_owned(),
                    message: "no scripted reply remaining".to_owned(),
                });
            };
            let turn = reply(req)?;
            if !turn.reasoning.is_empty() {
                sink(Delta::Reasoning(turn.reasoning.clone()));
            }
            if !turn.text.is_empty() {
                sink(Delta::Text(turn.text.clone()));
            }
            Ok(turn)
        })
    }
}

struct BlockingModel {
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

impl Model for BlockingModel {
    fn family(&self) -> &str {
        "blocking"
    }

    fn complete<'a>(
        &'a self,
        _req: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        let entered = self.entered.clone();
        let release = self.release.clone();
        Box::pin(async move {
            entered.notify_one();
            release.notified().await;
            Ok(ModelTurn {
                provider: "test".to_owned(),
                protocol: "responses".to_owned(),
                model: "test-model".to_owned(),
                text: "done".to_owned(),
                ..ModelTurn::default()
            })
        })
    }
}

/// Waits for the terminal state of one run. It replays from the start of the branch log, so a run
/// that ends before the caller subscribes still counts.
async fn wait_run_done(kernel: &SessionKernel, addr: &SessionAddr, run: i64) {
    let mut stream = kernel.subscribe(addr, Cursor::After(0)).unwrap();
    let done = async {
        while let Some(env) = stream.next().await {
            if matches!(
                env.ev,
                ServerEvent::RunState {
                    run_id,
                    phase: RunPhase::Done | RunPhase::Failed | RunPhase::Aborted,
                    ..
                } if run_id == run
            ) {
                return;
            }
        }
        panic!("event stream closed before run {run} ended");
    };
    tokio::time::timeout(Duration::from_secs(30), done)
        .await
        .unwrap_or_else(|_| panic!("run {run} did not end"));
}

fn core_registry() -> Arc<Registry> {
    Arc::new(Registry::new(builtin::core_contributions(
        builtin::guard::PermissionMode::FullAccess,
    )))
}

#[test]
fn legacy_generation_table_migrates_losslessly() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("harness.sqlite");
    let mut conn = db::open(&db_path).unwrap();
    // Simulate a legacy database before the timing columns existed.
    conn.execute_batch(
        "CREATE TABLE session (
            id INTEGER PRIMARY KEY,
            uid TEXT NOT NULL UNIQUE,
            workspace_root TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            active_branch TEXT NOT NULL DEFAULT 'main',
            created_ms INTEGER NOT NULL,
            archived INTEGER NOT NULL DEFAULT 0
         ) STRICT;
         CREATE TABLE generation (
            id INTEGER PRIMARY KEY,
            session_id INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
            registry_rev INTEGER NOT NULL,
            provider TEXT NOT NULL,
            protocol TEXT NOT NULL,
            model TEXT NOT NULL,
            weights_digest TEXT,
            response_id TEXT,
            prefix_hash BLOB,
            tokens_in INTEGER,
            tokens_out INTEGER,
            cache_read INTEGER,
            cache_write INTEGER
         ) STRICT;
         INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (1, 's-old', '/tmp', 1);
         INSERT INTO generation (id, session_id, registry_rev, provider, protocol, model, tokens_in, tokens_out)
         VALUES (1, 1, 0, 'local', 'responses', 'old-model', 100, 20);",
    )
    .unwrap();

    let lock = ProcLock::acquire(&dir.path().join("locks"), "migrate-test").unwrap();
    db::ensure_schema(&mut conn, &lock).unwrap();

    let (model, tokens_in, ttft_ms, prefill_tokens, prefill_ms, decode_ms, duration_ms): (
        String,
        Option<i64>,
        Option<i64>,
        Option<i64>,
        Option<i64>,
        Option<i64>,
        Option<i64>,
    ) = conn
        .query_row(
            "SELECT model, tokens_in, ttft_ms, prefill_tokens, prefill_ms, decode_ms, duration_ms
             FROM generation WHERE id = 1",
            [],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            },
        )
        .unwrap();
    assert_eq!(model, "old-model");
    assert_eq!(tokens_in, Some(100));
    assert_eq!(
        (ttft_ms, prefill_tokens, prefill_ms, decode_ms, duration_ms),
        (None, None, None, None, None)
    );
}

#[tokio::test]
async fn pure_think_tool_step_persists_telemetry_snapshot_truncates_and_turn_detail_rebuilds_diffs() {
    let store = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let big_file = ws.path().join("big.txt");
    let big_content = format!("{}é{}", "a".repeat(5000), "b".repeat(1000));
    std::fs::write(&big_file, &big_content).unwrap();
    let target_file = ws.path().join("notes.txt");
    std::fs::write(&target_file, "line1\nline2\nline3\n").unwrap();

    let model = Arc::new(ScriptedModel::default());
    // Turn 1, Step 1: pure <think> + tool_call (no assistant text!) reading big.txt and writing notes.txt
    model.push_turn(ModelTurn {
        provider: "local".to_owned(),
        protocol: "responses".to_owned(),
        model: "qwen-test".to_owned(),
        reasoning: "inspecting big.txt and updating notes.txt".to_owned(),
        text: String::new(),
        tool_calls: vec![
            ToolCallReq {
                call_id: "c_read".to_owned(),
                name: "read".to_owned(),
                args: json!({ "path": "big.txt" }),
                thought: None,
            },
            ToolCallReq {
                call_id: "c_write".to_owned(),
                name: "write".to_owned(),
                args: json!({
                    "path": "notes.txt",
                    "content": "line1\nline2-turn1\nline3\nline4-added\n"
                }),
                thought: None,
            },
        ],
        usage: Usage {
            input: Some(120),
            output: Some(45),
            cache_read: Some(80),
            cache_write: Some(10),
            prefill_tokens: Some(120),
            prefill_ms: Some(100),
            prefill_tok_s: Some(1200.0),
            decode_ms: Some(500),
            decode_tok_s: Some(90.0),
            ..Usage::default()
        },
        ..ModelTurn::default()
    });
    // Turn 1, Step 2: final reply
    model.push_turn(ModelTurn {
        provider: "local".to_owned(),
        protocol: "responses".to_owned(),
        model: "qwen-test".to_owned(),
        reasoning: "ready to respond".to_owned(),
        text: "Updated notes.txt in turn 1.".to_owned(),
        usage: Usage {
            input: Some(200),
            output: Some(30),
            cache_read: Some(150),
            cache_write: Some(0),
            prefill_tokens: Some(50),
            prefill_ms: Some(50),
            decode_ms: Some(300),
            ..Usage::default()
        },
        ..ModelTurn::default()
    });
    // Turn 2: overwrite notes.txt again so the live workspace no longer matches turn 1!
    model.push_turn(ModelTurn {
        provider: "local".to_owned(),
        protocol: "responses".to_owned(),
        model: "qwen-test".to_owned(),
        text: String::new(),
        tool_calls: vec![ToolCallReq {
            call_id: "c_write_2".to_owned(),
            name: "write".to_owned(),
            args: json!({
                "path": "notes.txt",
                "content": "completely different turn 2 content\n"
            }),
            thought: None,
        }],
        usage: Usage {
            input: Some(250),
            output: Some(20),
            ..Usage::default()
        },
        ..ModelTurn::default()
    });
    model.push_turn(ModelTurn {
        provider: "local".to_owned(),
        protocol: "responses".to_owned(),
        model: "qwen-test".to_owned(),
        text: "Overwrote notes.txt in turn 2.".to_owned(),
        usage: Usage {
            input: Some(260),
            output: Some(15),
            ..Usage::default()
        },
        ..ModelTurn::default()
    });

    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model: model.clone(),
        registry: core_registry(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(ws.path().to_path_buf(), HostInjection::default())
        .await
        .unwrap();

    // Run Turn 1
    let ack = kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p1".to_owned()),
            content: vec![ContentPart::Text {
                text: "Read big.txt and edit notes.txt".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    wait_run_done(&kernel, &addr, ack.run.unwrap()).await;

    // Run Turn 2 (overwrites notes.txt in the workspace)
    let snap1 = kernel.snapshot(&addr).unwrap();
    let ack = kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p2".to_owned()),
            content: vec![ContentPart::Text {
                text: "Overwrite notes.txt completely".to_owned(),
            }],
            expected_head: snap1.head,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    wait_run_done(&kernel, &addr, ack.run.unwrap()).await;

    // Verify generation table recorded telemetry even on step 1 (pure <think> + tool_call)
    let conn = Connection::open(store.path().join("harness.sqlite")).unwrap();
    let step1_gen: (Option<i64>, Option<i64>, Option<i64>, Option<i64>, Option<i64>) = conn
        .query_row(
            "SELECT ttft_ms, prefill_tokens, prefill_ms, decode_ms, duration_ms
             FROM generation ORDER BY id ASC LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
        )
        .unwrap();
    assert!(step1_gen.0.is_some(), "ttft_ms must be persisted on step 1");
    assert_eq!(step1_gen.1, Some(120));
    assert_eq!(step1_gen.2, Some(100));
    assert_eq!(step1_gen.3, Some(500));
    assert!(step1_gen.4.is_some(), "duration_ms must be persisted on step 1");

    // Verify reasoning node on step 1 retained reply_meta instead of dropping it
    let snap2 = kernel.snapshot(&addr).unwrap();
    let first_reasoning = snap2
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::Reasoning)
        .expect("reasoning node");
    assert!(
        first_reasoning
            .meta
            .as_ref()
            .and_then(|m| m.get("prefill_tokens"))
            .is_some(),
        "pure <think>+tool_call step must preserve reply_meta"
    );

    // Verify PathSnapshot truncated > 4 KiB ToolResult safely and included turn_summaries
    let big_tool_result = snap2
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult && n.body_truncated)
        .expect("large tool result must be truncated in PathSnapshot");
    assert!(big_tool_result.body.len() <= SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES);
    assert!(
        big_tool_result.body_bytes.unwrap_or(0) > SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES as u64
    );

    assert_eq!(snap2.turn_summaries.len(), 2);
    let ts1 = &snap2.turn_summaries[0];
    assert_eq!(ts1.model.as_deref(), Some("qwen-test"));
    assert_eq!(ts1.uncached_in, 320);
    assert_eq!(ts1.prompt_tokens, 320 + 230 + 10);
    assert_eq!(ts1.tokens_out, 75);
    assert_eq!(ts1.cache_read, 230);
    assert_eq!(ts1.cache_write, 10);
    assert_eq!(ts1.tool_count, 2);
    assert_eq!(ts1.changed_files, vec!["notes.txt".to_owned()]);
    // Both steps of turn 1 measured prefill and decode, so their sums pair tokens with time.
    let turn1_speed = SpeedTotals { prefill_tokens: 170, prefill_ms: 150, decode_tokens: 75, decode_ms: 800 };
    assert_eq!(ts1.speed, Some(turn1_speed));
    assert_eq!((ts1.prefill_tok_s, ts1.decode_tok_s), (Some(1133.3), Some(93.8)));
    assert_eq!((ts1.prefill_tok_s, ts1.decode_tok_s), (turn1_speed.prefill_tok_s(), turn1_speed.decode_tok_s()));
    // Turn 2 measured no time, so it adds nothing and shows no rate.
    let ts2 = &snap2.turn_summaries[1];
    assert_eq!((ts2.speed, ts2.prefill_tok_s, ts2.decode_tok_s), (None, None, None));
    assert_eq!(snap2.session_speed, Some(turn1_speed));
    // Each usage event carries the session sums after its own call.
    let mut stmt = conn
        .prepare(
            "SELECT json_extract(payload_json, '$.ev.session_speed') FROM change_log
             WHERE json_extract(payload_json, '$.ev.type') = 'usage_updated' ORDER BY seq",
        )
        .unwrap();
    let live: Vec<Option<SpeedTotals>> = stmt
        .query_map([], |row| row.get::<_, Option<String>>(0))
        .unwrap()
        .map(|raw| raw.unwrap().map(|raw| serde_json::from_str(&raw).unwrap()))
        .collect();
    let step1 = SpeedTotals { prefill_tokens: 120, prefill_ms: 100, decode_tokens: 45, decode_ms: 500 };
    assert_eq!(live, [Some(step1), Some(turn1_speed), Some(turn1_speed), Some(turn1_speed)]);

    // Verify TurnDetailView for Turn 1 returns untruncated output AND exact Turn 1 GitFileDiff
    // even though Turn 2 completely overwrote notes.txt on disk!
    let turn1_detail = kernel
        .turn_detail(&addr, ts1.turn_node_id, Some(ts1.tip_node_id))
        .unwrap();
    assert_eq!(turn1_detail.turn_node_id, ts1.turn_node_id);
    assert_eq!(turn1_detail.tip_node_id, ts1.tip_node_id);
    assert_eq!(turn1_detail.steps.len(), 2);
    assert!(turn1_detail.steps[0].reasoning_node_id.is_some());
    assert!(turn1_detail.steps[1].text_node_id.is_some());
    assert_eq!(
        turn1_detail.steps[0].telemetry.prompt_tokens,
        120 + 80 + 10
    );
    assert_eq!(
        turn1_detail.steps[0].reasoning,
        "inspecting big.txt and updating notes.txt"
    );
    let read_call = turn1_detail.steps[0]
        .tool_calls
        .iter()
        .find(|tc| tc.tool == "read")
        .expect("read tool call");
    assert!(read_call.result_node_id.is_some());
    assert!(!read_call.output_truncated);
    assert!(read_call.output.len() > SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES);
    assert!(read_call.output.contains(&big_content));
    assert_eq!(read_call.approval_source, Some(ToolApprovalSource::Auto));

    let write_call = turn1_detail.steps[0]
        .tool_calls
        .iter()
        .find(|tc| tc.tool == "write")
        .expect("write tool call");
    let step_file = write_call.changed_file.as_ref().expect("changed_file ref");
    assert_eq!(step_file.path, "notes.txt");
    assert_eq!(step_file.status, GitFileStatus::Modified);
    assert_eq!(step_file.added, 2);
    assert_eq!(step_file.removed, 1);

    assert_eq!(turn1_detail.files.len(), 1);
    let file_entry = &turn1_detail.files[0];
    assert_eq!(file_entry.call_node_ids, vec![write_call.call_node_id]);
    assert_eq!(file_entry.diff.path, "notes.txt");
    assert_eq!(file_entry.diff.status, GitFileStatus::Modified);
    assert!(!file_entry.diff.can_revert);
    assert_eq!(file_entry.diff.added, 2);
    assert_eq!(file_entry.diff.removed, 1);
    assert_eq!(file_entry.diff.hunks.len(), 1);
    assert!(!file_entry.diff.hunks[0].can_revert);
    let hunk_text: String = file_entry.diff.hunks[0]
        .lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(hunk_text.contains("line2-turn1"));
    assert!(hunk_text.contains("line4-added"));
    assert!(!hunk_text.contains("completely different turn 2"));

    // Verify raw node body helper matches full untruncated output directly from SQLite.
    let raw_body = kernel
        .node_raw_body(&addr.session, read_call.result_node_id.unwrap())
        .unwrap();
    assert_eq!(raw_body, read_call.output);
}

#[tokio::test]
async fn tree_detached_tips_labels_navigate_summary_and_team_isolation() {
    let store = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let model = Arc::new(ScriptedModel::default());
    // Turn 1
    model.push_turn(ModelTurn {
        provider: "local".to_owned(),
        protocol: "responses".to_owned(),
        model: "m1".to_owned(),
        text: "Answer 1".to_owned(),
        usage: Usage {
            input: Some(10),
            output: Some(5),
            ..Usage::default()
        },
        ..ModelTurn::default()
    });
    // Turn 2
    model.push_turn(ModelTurn {
        provider: "local".to_owned(),
        protocol: "responses".to_owned(),
        model: "m1".to_owned(),
        text: "Answer 2".to_owned(),
        usage: Usage {
            input: Some(20),
            output: Some(8),
            ..Usage::default()
        },
        ..ModelTurn::default()
    });
    // Turn 3
    model.push_turn(ModelTurn {
        provider: "local".to_owned(),
        protocol: "responses".to_owned(),
        model: "m1".to_owned(),
        text: "Answer 3".to_owned(),
        usage: Usage {
            input: Some(30),
            output: Some(12),
            ..Usage::default()
        },
        ..ModelTurn::default()
    });

    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model: model.clone(),
        registry: core_registry(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(ws.path().to_path_buf(), HostInjection::default())
        .await
        .unwrap();

    for (idx, text) in [(1, "Prompt 1"), (2, "Prompt 2"), (3, "Prompt 3")] {
        let snap = kernel.snapshot(&addr).unwrap();
        let ack = kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId(format!("p-{idx}")),
                content: vec![ContentPart::Text {
                    text: text.to_owned(),
                }],
                expected_head: snap.head,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        wait_run_done(&kernel, &addr, ack.run.unwrap()).await;
    }

    let snap_after_3 = kernel.snapshot(&addr).unwrap();
    let user_ids: Vec<i64> = snap_after_3
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::User)
        .map(|n| n.id)
        .collect();
    let turn1_tip = snap_after_3
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::Assistant && n.body == "Answer 1")
        .unwrap()
        .id;
    assert_eq!(user_ids.len(), 3);

    // 1. Bookmark label set and clear (without mutating node row)
    let labeled = kernel
        .label_node(&addr.session, user_ids[0], Some("  baseline  "))
        .unwrap();
    assert_eq!(labeled.label.as_deref(), Some("baseline"));
    let too_long = "x".repeat(65);
    assert!(matches!(
        kernel.label_node(&addr.session, user_ids[0], Some(&too_long)),
        Err(KernelError::Invalid(_))
    ));

    // 2. MoveHead back to turn1_tip leaves turn 3 as a visible detached tip
    kernel
        .dispatch(KernelCommand::MoveHead {
            addr: addr.clone(),
            op: OpId("mh-1".to_owned()),
            to: turn1_tip,
            expected_rev: snap_after_3.rev,
        })
        .await
        .unwrap();

    let tree = kernel.session_tree(&addr.session, None, 500).unwrap();
    assert_eq!(tree.nodes.len(), 3);
    assert_eq!(tree.nodes[0].bookmark_label.as_deref(), Some("baseline"));
    assert!(tree.nodes[0].on_active_path);
    assert!(tree.nodes[0].last_reply_node_id.is_some());
    assert!(!tree.nodes[0].items.is_empty());
    assert_eq!(tree.nodes[0].branch_ids, vec!["main".to_owned()]);
    assert!(!tree.nodes[2].on_active_path);
    assert!(tree.nodes[2].branch_ids.is_empty());
    assert!(tree.nodes[2].is_detached_tip);

    // 3. Clear label via KernelCommand::LabelNode (session-scoped, no branch required)
    kernel
        .dispatch(KernelCommand::LabelNode {
            session_uid: addr.session.clone(),
            op: OpId("lbl-clear".to_owned()),
            node_id: user_ids[0],
            label: Some("".to_owned()),
        })
        .await
        .unwrap();
    let tree_cleared = kernel.session_tree(&addr.session, None, 500).unwrap();
    assert_eq!(tree_cleared.nodes[0].bookmark_label, None);
    assert!(tree_cleared.tree_rev > tree.tree_rev);

    // 4. Move head forward to turn 3 tip, then NavigateTree with summarize_abandoned=true!
    let turn3_tip = tree.nodes[2].tip_node_id;
    let nav_fwd = kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: turn3_tip,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: None,
                restore_files: false,
                summarize_abandoned: true,
                summary_focus: None,
            },
        )
        .await
        .unwrap();
    // Moving forward along same chain has 0 abandoned nodes, so no summary run is started.
    assert_eq!(nav_fwd.nav.summary_run_id, None);
    assert_eq!(nav_fwd.nav.summary_node_id, None);
    assert_eq!(nav_fwd.nav.abandoned_turns, 0);
    assert_eq!(nav_fwd.nav.head_node_id, Some(turn3_tip));

    // 5. Fenced async summary failure leaves the completed navigation at target head intact.
    model.push_error("network", "upstream down");
    let failed_nav = kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: turn1_tip,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: None,
                restore_files: false,
                summarize_abandoned: true,
                summary_focus: Some("errors".to_owned()),
            },
        )
        .await
        .unwrap();
    assert!(failed_nav.nav.summary_run_id.is_some());
    assert_eq!(failed_nav.nav.head_node_id, Some(turn1_tip));
    wait_run_done(&kernel, &addr, failed_nav.nav.summary_run_id.unwrap()).await;
    assert_eq!(kernel.snapshot(&addr).unwrap().head, Some(turn1_tip));

    // Stale expected_rev must be rejected before mutating head.
    let stale_err = kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: turn3_tip,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: Some(999_999),
                restore_files: false,
                summarize_abandoned: false,
                summary_focus: None,
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(stale_err, KernelError::Stale(_)));

    // Move back to turn3_tip so we have 2 abandoned turns for the fork_branch summary test.
    kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: turn3_tip,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: None,
                restore_files: false,
                summarize_abandoned: false,
                summary_focus: None,
            },
        )
        .await
        .unwrap();

    // 6. Successful NavigateTree fork_branch with summarize_abandoned=true starts a fenced run
    //    that appends NodeKind::Summary under turn1_tip and advances the new branch head.
    model.push_turn(ModelTurn {
        provider: "local".to_owned(),
        protocol: "responses".to_owned(),
        model: "m1".to_owned(),
        text: "Tried Prompt 2 and Prompt 3; concluded approach A failed.".to_owned(),
        usage: Usage {
            input: Some(40),
            output: Some(14),
            ..Usage::default()
        },
        ..ModelTurn::default()
    });
    let nav_fork = kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: turn1_tip,
                mode: TreeNavigateMode::ForkBranch,
                placement: TreeNavigatePlacement::After,
                branch_name: Some("alt-route".to_owned()),
                expected_rev: None,
                restore_files: false,
                summarize_abandoned: true,
                summary_focus: Some("key conclusions".to_owned()),
            },
        )
        .await
        .unwrap();
    assert_ne!(nav_fork.nav.branch_id, "main");
    assert_eq!(nav_fork.nav.abandoned_turns, 2);
    assert!(nav_fork.nav.summary_run_id.is_some());
    assert_eq!(nav_fork.nav.head_node_id, Some(turn1_tip));
    let fork_addr = SessionAddr {
        session: addr.session.clone(),
        branch: nav_fork.nav.branch_id.clone(),
    };
    wait_run_done(&kernel, &fork_addr, nav_fork.nav.summary_run_id.unwrap()).await;
    let fork_snap = kernel.snapshot(&fork_addr).unwrap();
    let summary_node = fork_snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::Summary)
        .expect("fenced summary run appended NodeKind::Summary");
    assert_eq!(summary_node.parent_id, Some(turn1_tip));
    assert!(summary_node.body.contains("approach A failed"));
    assert_eq!(fork_snap.head, Some(summary_node.id));

    // 7. HTTP routes + Team session 409 member_session isolation
    let team_ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("team-1".to_owned()),
            workspace: ws.path().to_string_lossy().into_owned(),
            preset: TeamPreset::ReadOnly,
            brief: "team brief".to_owned(),
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap();
    let team_lead_session = team_ack
        .result
        .as_ref()
        .and_then(|v| v.get("lead"))
        .and_then(Value::as_str)
        .unwrap()
        .to_owned();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bind_addr = listener.local_addr().unwrap();
    let app = router(kernel.clone());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();

    // Team session GET /tree -> 409 member_session
    let team_tree = client
        .get(format!("http://{bind_addr}/v1/sessions/{team_lead_session}/tree"))
        .send()
        .await
        .unwrap();
    assert_eq!(team_tree.status(), StatusCode::CONFLICT);
    let team_err: Value =
        serde_json::from_slice(&team_tree.bytes().await.unwrap()).unwrap();
    assert_eq!(team_err["code"], "member_session");

    // Team session POST /tree/navigate -> 409 member_session
    let team_nav = client
        .post(format!(
            "http://{bind_addr}/v1/sessions/{team_lead_session}/tree/navigate"
        ))
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(
            json!({
                "target_node_id": 1,
                "mode": "rewind_in_place",
                "summarize_abandoned": false
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(team_nav.status(), StatusCode::CONFLICT);
    let team_nav_err: Value =
        serde_json::from_slice(&team_nav.bytes().await.unwrap()).unwrap();
    assert_eq!(team_nav_err["code"], "member_session");

    // Team session GET /tree/preview -> 409 member_session
    let team_preview = client
        .get(format!(
            "http://{bind_addr}/v1/sessions/{team_lead_session}/tree/preview?target=1"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(team_preview.status(), StatusCode::CONFLICT);
    let team_preview_err: Value =
        serde_json::from_slice(&team_preview.bytes().await.unwrap()).unwrap();
    assert_eq!(team_preview_err["code"], "member_session");

    // Team session PUT /nodes/{id}/label -> 409 member_session
    let team_label = client
        .put(format!(
            "http://{bind_addr}/v1/sessions/{team_lead_session}/nodes/1/label"
        ))
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(json!({ "label": "nope" }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(team_label.status(), StatusCode::CONFLICT);
    let team_label_err: Value =
        serde_json::from_slice(&team_label.bytes().await.unwrap()).unwrap();
    assert_eq!(team_label_err["code"], "member_session");

    // Team session read-only GET /turns/{turn}?tip= and GET /nodes/{id}/raw -> 200 OK
    let team_snap = kernel
        .snapshot(&SessionAddr {
            session: team_lead_session.clone(),
            branch: "main".to_owned(),
        })
        .unwrap();
    if let Some(team_user) = team_snap.nodes.iter().find(|n| n.kind == NodeKind::User) {
        let team_raw = client
            .get(format!(
                "http://{bind_addr}/v1/sessions/{team_lead_session}/nodes/{}/raw",
                team_user.id
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(team_raw.status(), StatusCode::OK);
        let team_turn = client
            .get(format!(
                "http://{bind_addr}/v1/sessions/{team_lead_session}/turns/{}?tip={}",
                team_user.id,
                team_snap.head.unwrap()
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(team_turn.status(), StatusCode::OK);
    }

    // Solo session HTTP GET /tree, GET /tree/preflight, PUT /nodes/{id}/label, GET /nodes/{id}/raw, GET /turns/{id}?tip=
    let solo_tree_resp = client
        .get(format!("http://{bind_addr}/v1/sessions/{}/tree", addr.session))
        .send()
        .await
        .unwrap();
    assert_eq!(solo_tree_resp.status(), StatusCode::OK);
    let solo_tree: SessionTreeView =
        serde_json::from_slice(&solo_tree_resp.bytes().await.unwrap()).unwrap();
    assert!(solo_tree.branches.len() >= 2);

    let preview_resp = client
        .get(format!(
            "http://{bind_addr}/v1/sessions/{}/tree/preview?target={}&placement=before",
            addr.session, user_ids[1]
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(preview_resp.status(), StatusCode::OK);
    let preview: TreeNavigatePreview =
        serde_json::from_slice(&preview_resp.bytes().await.unwrap()).unwrap();
    assert_eq!(preview.target_node_id, user_ids[1]);
    assert_eq!(preview.effective_head_node_id, Some(turn1_tip));
    assert!(preview.joins_other_line);

    let label_resp = client
        .put(format!(
            "http://{bind_addr}/v1/sessions/{}/nodes/{}/label",
            addr.session, user_ids[0]
        ))
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(json!({ "label": "http-bookmark" }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(label_resp.status(), StatusCode::OK);
    let label_body: Value =
        serde_json::from_slice(&label_resp.bytes().await.unwrap()).unwrap();
    assert_eq!(label_body["label"], "http-bookmark");

    let raw_resp = client
        .get(format!(
            "http://{bind_addr}/v1/sessions/{}/nodes/{}/raw",
            addr.session, user_ids[0]
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(raw_resp.status(), StatusCode::OK);
    assert_eq!(raw_resp.text().await.unwrap(), "Prompt 1");

    let turn_resp = client
        .get(format!(
            "http://{bind_addr}/v1/sessions/{}/branches/main/turns/{}",
            addr.session, user_ids[0]
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(turn_resp.status(), StatusCode::OK);
    let detail: TurnDetailView =
        serde_json::from_slice(&turn_resp.bytes().await.unwrap()).unwrap();
    assert_eq!(detail.bookmark_label.as_deref(), Some("http-bookmark"));
    assert_eq!(detail.prompt, "Prompt 1");

    // Off-branch turn detail via GET /v1/sessions/{s}/turns/{turn}?tip={tip}
    let off_branch_resp = client
        .get(format!(
            "http://{bind_addr}/v1/sessions/{}/turns/{}?tip={}",
            addr.session, user_ids[2], turn3_tip
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(off_branch_resp.status(), StatusCode::OK);
    let off_branch_detail: TurnDetailView =
        serde_json::from_slice(&off_branch_resp.bytes().await.unwrap()).unwrap();
    assert_eq!(off_branch_detail.prompt, "Prompt 3");
    assert_eq!(off_branch_detail.tip_node_id, turn3_tip);

    server.abort();
}

#[tokio::test]
async fn navigate_tree_rejects_active_run_with_run_active() {
    let store = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let model = Arc::new(BlockingModel {
        entered: entered.clone(),
        release: release.clone(),
    });
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model,
        registry: core_registry(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(ws.path().to_path_buf(), HostInjection::default())
        .await
        .unwrap();

    let notified = entered.notified();
    let ack = kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("run-1".to_owned()),
            content: vec![ContentPart::Text {
                text: "working".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    notified.await;

    let head = kernel.snapshot(&addr).unwrap().head.unwrap();
    let err = kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: head,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: None,
                restore_files: false,
                summarize_abandoned: false,
                summary_focus: None,
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code(), "run_active");

    release.notify_one();
    wait_run_done(&kernel, &addr, ack.run.unwrap()).await;
}

#[tokio::test]
async fn navigate_restore_files_rejects_symlink_escape_and_preserves_unavailable_image() {
    let store = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let outside_secret = outside.path().join("secret.txt");
    std::fs::write(&outside_secret, "DO-NOT-TOUCH").unwrap();

    let model = Arc::new(ScriptedModel::new(vec![
        ModelTurn {
            provider: "local".to_owned(),
            protocol: "responses".to_owned(),
            model: "m1".to_owned(),
            text: "Ready".to_owned(),
            ..ModelTurn::default()
        },
        ModelTurn {
            provider: "local".to_owned(),
            protocol: "responses".to_owned(),
            model: "m1".to_owned(),
            tool_calls: vec![
                ToolCallReq {
                    call_id: "c-safe".to_owned(),
                    name: "write".to_owned(),
                    args: json!({ "path": "normal.txt", "content": "modified-v2\n" }),
                    thought: None,
                },
                ToolCallReq {
                    call_id: "c-sym".to_owned(),
                    name: "write".to_owned(),
                    args: json!({ "path": "escape.txt", "content": "temp\n" }),
                    thought: None,
                },
                ToolCallReq {
                    call_id: "c-unavail".to_owned(),
                    name: "write".to_owned(),
                    args: json!({ "path": "huge.bin", "content": "small-v2\n" }),
                    thought: None,
                },
            ],
            ..ModelTurn::default()
        },
        ModelTurn {
            provider: "local".to_owned(),
            protocol: "responses".to_owned(),
            model: "m1".to_owned(),
            text: "Wrote files".to_owned(),
            ..ModelTurn::default()
        },
    ]));
    std::fs::write(ws.path().join("normal.txt"), "original-v1\n").unwrap();
    std::fs::write(ws.path().join("huge.bin"), "keep-me-even-when-unavailable\n").unwrap();

    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model,
        registry: core_registry(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(ws.path().to_path_buf(), HostInjection::default())
        .await
        .unwrap();

    // Turn 1 (clean anchor)
    let ack = kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("t1".to_owned()),
            content: vec![ContentPart::Text {
                text: "Turn 1".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    wait_run_done(&kernel, &addr, ack.run.unwrap()).await;
    let anchor_head = kernel.snapshot(&addr).unwrap().head.unwrap();

    // Turn 2 writes normal.txt, escape.txt, huge.bin
    let snap1 = kernel.snapshot(&addr).unwrap();
    let ack = kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("t2".to_owned()),
            content: vec![ContentPart::Text {
                text: "Turn 2 write".to_owned(),
            }],
            expected_head: snap1.head,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    wait_run_done(&kernel, &addr, ack.run.unwrap()).await;

    // Tamper 1: replace escape.txt with a symlink pointing outside the workspace.
    #[cfg(unix)]
    {
        let escape_path = ws.path().join("escape.txt");
        let _ = std::fs::remove_file(&escape_path);
        std::os::unix::fs::symlink(&outside_secret, &escape_path).unwrap();
    }

    // Tamper 2: simulate >16 MiB uncaptured before-image (`Image::Unavailable`) for huge.bin.
    {
        let conn = rusqlite::Connection::open(store.path().join("harness.sqlite")).unwrap();
        let updated = conn
            .execute(
                "UPDATE fs_write_file SET before_json = '\"Unavailable\"', before_blob_hash = NULL WHERE file_path = 'huge.bin'",
                [],
            )
            .unwrap();
        assert_eq!(updated, 1);
    }

    let nav = kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: anchor_head,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: None,
                restore_files: true,
                summarize_abandoned: false,
                summary_focus: None,
            },
        )
        .await
        .unwrap();
    assert!(
        nav.nav.rollback_node_id.is_some(),
        "navigate_tree(restore_files=true) must record an auditable FileRollback node"
    );

    // 1. normal.txt was safely restored to original-v1
    assert_eq!(
        std::fs::read_to_string(ws.path().join("normal.txt")).unwrap(),
        "original-v1\n"
    );
    // 2. outside secret was NEVER deleted or overwritten through the symlink!
    assert_eq!(
        std::fs::read_to_string(&outside_secret).unwrap(),
        "DO-NOT-TOUCH"
    );
    // 3. huge.bin (before = Unavailable) was NOT deleted as Missing!
    assert!(
        ws.path().join("huge.bin").exists(),
        "Image::Unavailable must never be misclassified as Missing and deleted"
    );
}

#[tokio::test]
async fn branch_summary_rejects_steer_and_yields_to_new_prompt() {
    let store = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let summary_entered = Arc::new(Notify::new());
    let summary_release = Arc::new(Notify::new());

    struct SummaryBlockingModel {
        scripted: ScriptedModel,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }
    impl Model for SummaryBlockingModel {
        fn family(&self) -> &str {
            "summary-blocking"
        }
        fn complete<'a>(
            &'a self,
            req: ModelRequest,
            sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let is_summary = req.disable_tool_calls && req.ephemeral_store;
            if is_summary {
                let entered = self.entered.clone();
                let release = self.release.clone();
                return Box::pin(async move {
                    entered.notify_one();
                    release.notified().await;
                    Ok(ModelTurn {
                        provider: "local".to_owned(),
                        protocol: "responses".to_owned(),
                        model: "m1".to_owned(),
                        text: "late summary that must be fenced".to_owned(),
                        ..ModelTurn::default()
                    })
                });
            }
            self.scripted.complete(req, sink)
        }
    }

    let model = Arc::new(SummaryBlockingModel {
        scripted: ScriptedModel::new(vec![
            ModelTurn {
                provider: "local".to_owned(),
                protocol: "responses".to_owned(),
                model: "m1".to_owned(),
                text: "Answer 1".to_owned(),
                ..ModelTurn::default()
            },
            ModelTurn {
                provider: "local".to_owned(),
                protocol: "responses".to_owned(),
                model: "m1".to_owned(),
                text: "Answer 2".to_owned(),
                ..ModelTurn::default()
            },
            ModelTurn {
                provider: "local".to_owned(),
                protocol: "responses".to_owned(),
                model: "m1".to_owned(),
                text: "New prompt answer".to_owned(),
                ..ModelTurn::default()
            },
        ]),
        entered: summary_entered.clone(),
        release: summary_release.clone(),
    });
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model,
        registry: core_registry(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(ws.path().to_path_buf(), HostInjection::default())
        .await
        .unwrap();

    for (op, text) in [("p1", "Prompt 1"), ("p2", "Prompt 2")] {
        let snap = kernel.snapshot(&addr).unwrap();
        let ack = kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId(op.to_owned()),
                content: vec![ContentPart::Text {
                    text: text.to_owned(),
                }],
                expected_head: snap.head,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        wait_run_done(&kernel, &addr, ack.run.unwrap()).await;
    }
    let snap = kernel.snapshot(&addr).unwrap();
    let turn1_tip = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::Assistant && n.body == "Answer 1")
        .unwrap()
        .id;

    let entered_wait = summary_entered.notified();
    let nav = kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: turn1_tip,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: None,
                restore_files: false,
                summarize_abandoned: true,
                summary_focus: None,
            },
        )
        .await
        .unwrap();
    assert!(nav.nav.summary_run_id.is_some());
    entered_wait.await;

    // 1. Steer on an active branch_summary run MUST fail with Conflict (never vanish in steer_queue).
    let steer_err = kernel
        .dispatch(KernelCommand::Steer {
            addr: addr.clone(),
            op: OpId("steer-sum".to_owned()),
            turn_key: "branch_summary".to_owned(),
            content: vec![ContentPart::Text {
                text: "do not swallow".to_owned(),
            }],
        })
        .await
        .unwrap_err();
    assert!(matches!(steer_err, KernelError::Conflict(_)));

    let mut database = db::open(&store.path().join("harness.sqlite")).unwrap();
    let summary_run = nav.nav.summary_run_id.unwrap();
    let prompt = |op: &str| KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId(op.to_owned()),
        content: vec![ContentPart::Text {
            text: "Prompt 3 interrupts summary".to_owned(),
        }],
        expected_head: kernel.snapshot(&addr).unwrap().head,
        turn_key: None,
        plan_implement: false,
    };
    // Even the reserved key cannot fence a run with an outstanding execution.
    db::write_tx(&mut database, |tx| {
        tx.execute(
            "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (?1, ?2, 'read', 'intent', ?3)",
            rusqlite::params![turn1_tip, summary_run, db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok(())
    }).unwrap();
    assert!(matches!(kernel.dispatch(prompt("busy")).await, Err(KernelError::Busy(_))));
    db::write_tx(&mut database, |tx| {
        tx.execute("DELETE FROM exec WHERE run_id = ?1", [summary_run])?;
        Ok(())
    }).unwrap();
    let prompt_ack = kernel.dispatch(prompt("p3")).await.unwrap();
    assert!(prompt_ack.run.is_some());
    summary_release.notify_one();
    wait_run_done(&kernel, &addr, prompt_ack.run.unwrap()).await;

    let final_snap = kernel.snapshot(&addr).unwrap();
    assert!(
        final_snap.nodes.iter().all(|n| n.kind != NodeKind::Summary),
        "fenced branch_summary must not append a late Summary node"
    );
    assert!(
        final_snap
            .nodes
            .iter()
            .any(|n| n.kind == NodeKind::Assistant && n.body == "New prompt answer")
    );
}

#[tokio::test]
async fn branch_summary_emits_progress_without_deltas_and_exposes_started_ms() {
    let store = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let summary_entered = Arc::new(Notify::new());
    let summary_release = Arc::new(Notify::new());

    struct SummaryStreamingModel {
        scripted: ScriptedModel,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }
    impl Model for SummaryStreamingModel {
        fn family(&self) -> &str {
            "summary-streaming"
        }
        fn complete<'a>(
            &'a self,
            req: ModelRequest,
            sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            if req.disable_tool_calls && req.ephemeral_store {
                let entered = self.entered.clone();
                let release = self.release.clone();
                return Box::pin(async move {
                    entered.notify_one();
                    release.notified().await;
                    sink(Delta::Reasoning("thinking".to_owned()));
                    sink(Delta::Text("Abandoned branch summary".to_owned()));
                    Ok(ModelTurn {
                        provider: "local".to_owned(),
                        protocol: "responses".to_owned(),
                        model: "m1".to_owned(),
                        text: "Abandoned branch summary".to_owned(),
                        usage: Usage {
                            input: Some(91), output: Some(17), cache_read: Some(38),
                            ..Usage::default()
                        },
                        ..ModelTurn::default()
                    })
                });
            }
            self.scripted.complete(req, sink)
        }
    }

    let model = Arc::new(SummaryStreamingModel {
        scripted: ScriptedModel::new(vec![
            ModelTurn {
                provider: "local".to_owned(),
                protocol: "responses".to_owned(),
                model: "m1".to_owned(),
                text: "Answer 1".to_owned(),
                ..ModelTurn::default()
            },
            ModelTurn {
                provider: "local".to_owned(),
                protocol: "responses".to_owned(),
                model: "m1".to_owned(),
                text: "Answer 2".to_owned(),
                ..ModelTurn::default()
            },
        ]),
        entered: summary_entered.clone(),
        release: summary_release.clone(),
    });
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model,
        registry: core_registry(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(ws.path().to_path_buf(), HostInjection::default())
        .await
        .unwrap();

    for (op, text) in [("p1", "Prompt 1"), ("p2", "Prompt 2")] {
        let snap = kernel.snapshot(&addr).unwrap();
        let ack = kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId(op.to_owned()),
                content: vec![ContentPart::Text {
                    text: text.to_owned(),
                }],
                expected_head: snap.head,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        wait_run_done(&kernel, &addr, ack.run.unwrap()).await;
    }
    let snap = kernel.snapshot(&addr).unwrap();
    let turn1_tip = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::Assistant && n.body == "Answer 1")
        .unwrap()
        .id;
    let before = snap.turn_summaries[0].clone();
    let detail_before = kernel.turn_detail(&addr, before.turn_node_id, None).unwrap();

    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let entered_wait = summary_entered.notified();
    let nav = kernel
        .navigate_tree(
            &addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: turn1_tip,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: None,
                restore_files: false,
                summarize_abandoned: true,
                summary_focus: None,
            },
        )
        .await
        .unwrap();
    let summary_run_id = nav.nav.summary_run_id.unwrap();
    entered_wait.await;

    let active_run = kernel.snapshot(&addr).unwrap().run.unwrap();
    assert_eq!(active_run.id, summary_run_id);
    assert!(active_run.started_ms > 0);
    summary_release.notify_one();

    let mut stages = Vec::new();
    let mut saw_summary_node = false;
    loop {
        let env = events.next().await.unwrap();
        match env.ev {
            ServerEvent::RunProgress { run_id, stage, .. } if run_id == summary_run_id => {
                stages.push(stage);
            }
            ServerEvent::TokenDelta { run_id, .. }
            | ServerEvent::ReasoningDelta { run_id, .. }
                if run_id == summary_run_id =>
            {
                panic!("branch summary must not emit token/reasoning events: {:?}", env.ev);
            }
            ServerEvent::UsageUpdated { .. } => {
                panic!("branch summary must not emit usage events: {:?}", env.ev);
            }
            ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::Summary => {
                saw_summary_node = true;
            }
            ServerEvent::RunState {
                run_id,
                phase: RunPhase::Done,
                ..
            } if run_id == summary_run_id => break,
            _ => {}
        }
    }
    assert_eq!(
        stages,
        vec![RunProgressStage::Prefilling, RunProgressStage::Decoding]
    );
    assert!(saw_summary_node);
    let after = kernel.snapshot(&addr).unwrap();
    let summary = after.nodes.last().unwrap();
    assert_eq!(summary.kind, NodeKind::Summary);
    set_generation_duration(store.path(), summary.gen_id.unwrap());
    assert_eq!(kernel.snapshot(&addr).unwrap().turn_summaries, [before]);
    for tip in [None, Some(summary.id)] {
        assert_eq!(kernel.turn_detail(&addr, detail_before.turn_node_id, tip).unwrap(), detail_before);
    }
}

fn set_generation_duration(store: &std::path::Path, gen_id: i64) {
    let conn = db::open(&store.join("harness.sqlite")).unwrap();
    assert_eq!(conn.execute("UPDATE generation SET duration_ms = 1000 WHERE id = ?1", [gen_id]).unwrap(), 1);
}

#[tokio::test]
async fn nested_branches_pair_siblings_and_truncation_keeps_active_path() {
    let store = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let model = Arc::new(ScriptedModel::new(
        (1..=6)
            .map(|i| ModelTurn {
                provider: "local".to_owned(),
                protocol: "responses".to_owned(),
                model: "m1".to_owned(),
                text: format!("Reply {i}"),
                ..ModelTurn::default()
            })
            .collect(),
    ));
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model,
        registry: core_registry(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let main_addr = kernel
        .open(ws.path().to_path_buf(), HostInjection::default())
        .await
        .unwrap();

    // Turn 1 on main
    let run_prompt = |addr: SessionAddr, op: &str, text: &str| {
        let kernel = kernel.clone();
        let op = op.to_owned();
        let text = text.to_owned();
        async move {
            let snap = kernel.snapshot(&addr).unwrap();
            let ack = kernel
                .dispatch(KernelCommand::Prompt {
                    addr: addr.clone(),
                    op: OpId(op),
                    content: vec![ContentPart::Text { text }],
                    expected_head: snap.head,
                    turn_key: None,
                    plan_implement: false,
                })
                .await
                .unwrap();
            wait_run_done(&kernel, &addr, ack.run.unwrap()).await;
            ack.node.unwrap()
        }
    };

    let _u1 = run_prompt(main_addr.clone(), "p1", "Root turn").await;
    let t1_tip = kernel.snapshot(&main_addr).unwrap().head.unwrap();

    // Branch A (main): Turn 2A
    let u2a = run_prompt(main_addr.clone(), "p2a", "Branch A turn 2").await;
    let main_after_2a = kernel.snapshot(&main_addr).unwrap().head.unwrap();

    // Fork named branch B from t1_tip, add Turn 2B, then fork nested branch B2 from 2B and add Turn 3B2
    let fork_b = kernel
        .dispatch(KernelCommand::Fork {
            addr: main_addr.clone(),
            op: OpId("fork-b".to_owned()),
            at: t1_tip,
            name: "branch-b".to_owned(),
        })
        .await
        .unwrap();
    let b_addr = SessionAddr {
        session: main_addr.session.clone(),
        branch: fork_b.branch.unwrap(),
    };
    let u2b = run_prompt(b_addr.clone(), "p2b", "Branch B turn 2").await;
    let b_head = kernel.snapshot(&b_addr).unwrap().head.unwrap();

    let fork_b2 = kernel
        .dispatch(KernelCommand::Fork {
            addr: b_addr.clone(),
            op: OpId("fork-b2".to_owned()),
            at: b_head,
            name: "branch-b2".to_owned(),
        })
        .await
        .unwrap();
    let b2_addr = SessionAddr {
        session: main_addr.session.clone(),
        branch: fork_b2.branch.unwrap(),
    };
    let _u3b2 = run_prompt(b2_addr.clone(), "p3b2", "Nested B2 turn 3").await;
    let b2_head = kernel.snapshot(&b2_addr).unwrap().head.unwrap();

    // Check siblings on main: u2a pairs with (main_after_2a, Some("main")),
    // u2b subtree contains both b_head and b2_head -> must pair (b2_head, Some(b2_addr.branch))!
    let main_snap = kernel.snapshot(&main_addr).unwrap();
    let sibs = &main_snap
        .turn_summaries
        .iter()
        .find(|s| s.turn_node_id == u2a)
        .unwrap()
        .siblings;
    assert_eq!(sibs.len(), 2);
    let ref_a = sibs.iter().find(|s| s.turn_node_id == u2a).unwrap();
    assert_eq!(ref_a.leaf_node_id, main_after_2a);
    assert_eq!(ref_a.branch_id.as_deref(), Some("main"));
    let ref_b = sibs.iter().find(|s| s.turn_node_id == u2b).unwrap();
    assert_eq!(ref_b.leaf_node_id, b2_head);
    assert_eq!(ref_b.branch_id.as_deref(), Some(b2_addr.branch.as_str()));

    // Verify truncation with limit=2 preserves ALL on_active_path turns (Root + 2A) and leaves zero
    // dangling user_parent_node_id references.
    let truncated = kernel.session_tree(&main_addr.session, Some("main"), 2).unwrap();
    assert!(truncated.truncated);
    assert_eq!(truncated.nodes.len(), 2);
    assert!(truncated.nodes.iter().all(|n| n.on_active_path));
    let kept: std::collections::HashSet<i64> =
        truncated.nodes.iter().map(|n| n.turn_node_id).collect();
    for node in &truncated.nodes {
        if let Some(pid) = node.user_parent_node_id {
            assert!(
                kept.contains(&pid),
                "dangling user_parent_node_id {pid} after truncation"
            );
        }
    }

    // Both runs have ended. The committed cursor bounds each replay.
    let branches = [
        (&main_addr, main_snap.last_seq, false),
        (&b2_addr, kernel.snapshot(&b2_addr).unwrap().last_seq, true),
    ];
    for (addr, last_seq, expect_siblings) in branches {
        let mut stream = kernel.subscribe(addr, Cursor::After(0)).unwrap();
        let mut saw_summary = false;
        let mut saw_siblings = false;
        loop {
            let env = stream.next().await.expect("branch replay ended before its cursor");
            if let ServerEvent::TreeUpdated {
                updated_siblings,
                turn_summary,
                ..
            } = env.ev
            {
                saw_summary |= turn_summary.is_some();
                saw_siblings |= !updated_siblings.is_empty();
            }
            if env.seq.is_some_and(|seq| seq >= last_seq) {
                assert_eq!(env.seq, Some(last_seq), "branch replay skipped its cursor");
                break;
            }
        }
        assert!(saw_summary, "{} did not emit a completed turn summary", addr.branch);
        if expect_siblings {
            assert!(saw_siblings, "{} did not emit sibling updates", addr.branch);
        }
    }
}

#[tokio::test]
async fn oversized_tool_result_is_capped_in_detail_and_complete_on_the_raw_route() {
    use vf_harness::ext::{Contribution, Item, Origin, Tool, ToolCtx, ToolOutput, ToolSpec};
    use vf_harness_proto::tree::{ExecClass, TURN_DETAIL_RAW_OUTPUT_LIMIT_BYTES};

    struct LargeOutput(ToolSpec, String);

    impl Tool for LargeOutput {
        fn spec(&self) -> &ToolSpec {
            &self.0
        }

        fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
            Box::pin(async { ToolOutput::ok(self.1.clone()) })
        }
    }

    let output = format!("{}é\nEnd of tool output.\n", "x".repeat(2_200_000));
    let mut contributions = builtin::core_contributions(builtin::guard::PermissionMode::FullAccess);
    contributions.push(Contribution {
        origin: Origin::Core,
        plugin_id: "test-output".to_owned(),
        order: 0,
        item: Item::Tool(Arc::new(LargeOutput(
            ToolSpec {
                name: "large_output".to_owned(),
                description: "Generate a large test result.".to_owned(),
                parameters: json!({"type": "object"}),
                class: ExecClass::Read,
            },
            output.clone(),
        ))),
    });
    let model = ScriptedModel::new(vec![
        ModelTurn {
            tool_calls: vec![ToolCallReq {
                call_id: "large-output".to_owned(),
                name: "large_output".to_owned(),
                args: json!({}),
                thought: None,
            }],
            ..Default::default()
        },
        ModelTurn { text: "Finished.".to_owned(), ..Default::default() },
    ]);
    let store = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model: Arc::new(model),
        registry: Arc::new(Registry::new(contributions)),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel.open(workspace.path().to_path_buf(), HostInjection::default()).await.unwrap();
    let ack = kernel.dispatch(KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId("large-output-prompt".to_owned()),
        content: vec![ContentPart::Text { text: "Read the large result".to_owned() }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }).await.unwrap();
    wait_run_done(&kernel, &addr, ack.run.unwrap()).await;

    let snap = kernel.snapshot(&addr).unwrap();
    let summary = snap.turn_summaries.first().unwrap();
    let node = snap.nodes.iter().find(|node| node.kind == NodeKind::ToolResult).unwrap();
    assert!(node.body_truncated);
    assert_eq!(node.body_bytes, Some(output.len() as u64));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1/sessions/{}", listener.local_addr().unwrap(), addr.session);
    let server = tokio::spawn(async move { axum::serve(listener, router(kernel)).await.unwrap() });
    let client = reqwest::Client::new();
    let detail = client.get(format!("{base}/turns/{}?tip={}", summary.turn_node_id, summary.tip_node_id))
        .send().await.unwrap().error_for_status().unwrap().text().await.unwrap();
    let detail: TurnDetailView = serde_json::from_str(&detail).unwrap();
    let tool = detail.steps.iter().flat_map(|step| &step.tool_calls).next().unwrap();
    assert_eq!(tool.result_node_id, Some(node.id));
    assert!(tool.output_truncated);
    assert_eq!(tool.output_total_bytes, output.len() as u64);
    assert_eq!(tool.output, output[..TURN_DETAIL_RAW_OUTPUT_LIMIT_BYTES]);
    let raw = client.get(format!("{base}/nodes/{}/raw", node.id)).send().await.unwrap().error_for_status().unwrap();
    assert_eq!(raw.headers()["content-type"], "text/plain; charset=utf-8");
    assert_eq!(raw.text().await.unwrap(), output);
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
}

#[tokio::test]
async fn concurrent_results_commit_by_completion_and_replay_by_call() {
    use tokio::sync::Barrier;
    use vf_harness::ext::{Contribution, Item, Origin, Tool, ToolCtx, ToolOutput, ToolSpec};
    use vf_harness::kernel::model::Message;
    use vf_harness_proto::tree::ExecClass;

    struct ReadPair {
        spec: ToolSpec,
        both_entered: Barrier,
        allow_first: Notify,
    }

    impl Tool for ReadPair {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }

        fn call<'a>(&'a self, args: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
            Box::pin(async move {
                self.both_entered.wait().await;
                if args["first"] == true {
                    self.allow_first.notified().await;
                    ToolOutput::ok("first")
                } else {
                    ToolOutput::ok("second")
                }
            })
        }
    }

    let store = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let tool = Arc::new(ReadPair {
        spec: ToolSpec {
            name: "read_pair".into(),
            description: "Read a test value".into(),
            parameters: json!({"type": "object", "properties": {"first": {"type": "boolean"}}}),
            class: ExecClass::Read,
        },
        both_entered: Barrier::new(2),
        allow_first: Notify::new(),
    });
    let call = |call_id: &str, first| ToolCallReq {
        name: "read_pair".into(),
        call_id: call_id.into(),
        args: json!({"first": first}),
        thought: None,
    };
    let model = Arc::new(ScriptedModel::new(vec![
        ModelTurn {
            tool_calls: vec![call("call_1", true), call("call_2", false)],
            ..ModelTurn::default()
        },
        ModelTurn {
            text: "done".into(),
            ..ModelTurn::default()
        },
    ]));
    let mut contributions = builtin::core_contributions(builtin::guard::PermissionMode::Ask);
    contributions.push(Contribution {
        origin: Origin::Core,
        plugin_id: "fixture.read".into(),
        order: 0,
        item: Item::Tool(tool.clone()),
    });
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model: model.clone(),
        registry: Arc::new(Registry::new(contributions)),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(workspace.path().to_path_buf(), HostInjection::default())
        .await
        .unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("read-pair".into()),
            content: vec![ContentPart::Text {
                text: "read both".into(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    let mut committed = Vec::new();
    loop {
        match events.next().await.expect("event stream").ev {
            ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::ToolResult => {
                if committed.is_empty() {
                    assert_eq!(node.call_id.as_deref(), Some("call_2"));
                    tool.allow_first.notify_one();
                }
                committed.push(node.call_id.unwrap());
            }
            ServerEvent::RunState { phase, .. } if phase != RunPhase::Running => {
                assert_eq!(phase, RunPhase::Done);
                break;
            }
            ServerEvent::ApprovalRequested { .. } => panic!("reads require no approval"),
            _ => {}
        }
    }
    assert_eq!(committed, ["call_2", "call_1"]);
    let seen = model.seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    let results: Vec<_> = seen[1]
        .messages
        .iter()
        .filter_map(|message| match message {
            Message::ToolResult {
                call_id, content, ..
            } => Some((call_id.as_str(), content.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(results, [("call_1", "first"), ("call_2", "second")]);
}

#[tokio::test]
async fn tree_keeps_a_handoff_checkpoint_separate_between_turns() {
    let store = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let reply = |text: String| ModelTurn {
        text,
        usage: Usage { input: Some(42), output: Some(7), cache_read: Some(16), ..Usage::default() },
        ..ModelTurn::default()
    };
    let note = vf_harness::kernel::handoff::SECTIONS
        .map(|title| format!("## {title}\nKeep the parser fix.\n"))
        .join("\n");
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model: Arc::new(ScriptedModel::new(vec![
            reply("First reply".into()), reply("Second reply".into()), reply(note),
        ])),
        registry: core_registry(),
        streams: None,
        log_poll: None,
    }).unwrap();
    let addr = kernel.open(workspace.path().to_owned(), HostInjection::default()).await.unwrap();
    for prompt in ["First prompt", "Second prompt"] {
        let ack = kernel.dispatch(KernelCommand::Prompt {
            addr: addr.clone(), op: OpId(prompt.into()),
            content: vec![ContentPart::Text { text: prompt.into() }],
            expected_head: kernel.snapshot(&addr).unwrap().head,
            turn_key: None, plan_implement: false,
        }).await.unwrap();
        wait_run_done(&kernel, &addr, ack.run.unwrap()).await;
    }
    let before = kernel.snapshot(&addr).unwrap();
    let assistant = before.head.unwrap();
    let turn = before.turn_summaries[1].turn_node_id;
    let detail_before = kernel.turn_detail(&addr, turn, None).unwrap();
    kernel.dispatch(KernelCommand::Compact {
        addr: addr.clone(), op: OpId("handoff".into()),
    }).await.unwrap();
    let snap = kernel.snapshot(&addr).unwrap();
    let checkpoint = snap.nodes.last().unwrap();
    assert_eq!(checkpoint.kind, NodeKind::Compaction);
    assert_eq!(snap.head, Some(checkpoint.id));

    let tree = kernel.session_tree(&addr.session, None, 500).unwrap();
    assert_eq!(tree.nodes.len(), 3);
    let rows = serde_json::to_value(&tree.nodes).unwrap();
    assert_eq!(rows[1]["kind"], "user");
    assert_eq!(tree.nodes[1].tip_node_id, assistant);
    assert_eq!(rows[2]["kind"], "compaction");
    assert_eq!(tree.nodes[2].tip_node_id, checkpoint.id);
    assert!(tree.nodes[2].prompt_preview.contains("Goal and acceptance"));
    let rewind = kernel.tree_preview(&addr.session, None, assistant, TreeNavigatePlacement::After).unwrap();
    assert_eq!(rewind.effective_head_node_id, Some(assistant));
    assert_eq!((rewind.leaves_turns, rewind.leaves_has_reply), (0, false));
    set_generation_duration(store.path(), checkpoint.gen_id.unwrap());
    assert_eq!(kernel.snapshot(&addr).unwrap().turn_summaries, before.turn_summaries);
    let detail = kernel.turn_detail(&addr, turn, None).unwrap();
    assert_eq!(detail, detail_before);
    let detail = kernel.turn_detail(&addr, turn, Some(checkpoint.id)).unwrap();
    assert_eq!(detail, detail_before);
    kernel.navigate_tree(&addr.session, None, TreeNavigateRequest {
        target_node_id: turn,
        mode: TreeNavigateMode::RewindInPlace,
        placement: TreeNavigatePlacement::Before,
        branch_name: None,
        expected_rev: None,
        restore_files: false,
        summarize_abandoned: false,
        summary_focus: None,
    }).await.unwrap();
    let detached = kernel.turn_detail(&addr, turn, None).unwrap();
    assert_eq!(detached.branch_id, None);
    assert_eq!(detached.summary, detail_before.summary);
    assert_eq!(detached.steps, detail_before.steps);
}

#[tokio::test]
async fn tree_folds_a_handoff_followed_by_more_steps_into_the_turn() {
    let store = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model: Arc::new(ScriptedModel::default()),
        registry: core_registry(),
        streams: None,
        log_poll: None,
    }).unwrap();
    let addr = kernel.open(workspace.path().to_owned(), HostInjection::default()).await.unwrap();
    let conn = db::open(&store.path().join("harness.sqlite")).unwrap();
    let gen_id: i64 = conn.query_row(
        "INSERT INTO generation (session_id, registry_rev, provider, protocol, model, tokens_in, tokens_out, cache_read, duration_ms)
         VALUES ((SELECT id FROM session WHERE uid = ?1), 0, 'local', 'responses', 'm1', 42, 7, 16, 1000)
         RETURNING id",
        [&addr.session], |row| row.get(0),
    ).unwrap();
    // Seed the durable chain an in-run handoff leaves, including metadata before the reply.
    let mut parent = None;
    for kind in ["user", "compaction", "config", "assistant"] {
        parent = Some(conn.query_row(
            "INSERT INTO node (session_id, parent_id, kind, gen_id, body, created_ms)
             VALUES ((SELECT id FROM session WHERE uid = ?1), ?2, ?3, ?4, 'fixture', 1)
             RETURNING id",
            rusqlite::params![addr.session, parent, kind, (kind == "compaction").then_some(gen_id)], |row| row.get::<_, i64>(0),
        ).unwrap());
    }
    conn.execute("UPDATE branch SET head_node_id = ?1", [parent]).unwrap();
    let tree = kernel.session_tree(&addr.session, None, 500).unwrap();
    assert_eq!(tree.nodes.len(), 1);
    assert!(tree.nodes[0].has_compaction);
    assert_eq!(Some(tree.nodes[0].tip_node_id), parent);
    assert_eq!(serde_json::to_value(&tree.nodes[0]).unwrap()["kind"], "user");
    let snap = kernel.snapshot(&addr).unwrap();
    let receipt = &snap.turn_summaries[0];
    assert_eq!(Some(receipt.tip_node_id), parent);
    assert_eq!((receipt.duration_ms, receipt.uncached_in, receipt.tokens_out, receipt.cache_read), (1000, 42, 7, 16));
    let detail = kernel.turn_detail(&addr, receipt.turn_node_id, None).unwrap();
    assert_eq!(detail.summary, *receipt);
    assert_eq!(detail.steps.last().unwrap().text_node_id, parent);
}

#[tokio::test]
async fn team_mail_inject_starts_turn_for_turn_detail_and_summaries() {
    let store = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: store.path().to_path_buf(),
        model: Arc::new(ScriptedModel::default()),
        registry: core_registry(),
        streams: None,
        log_poll: None,
    }).unwrap();
    let addr = kernel.open(workspace.path().to_owned(), HostInjection::default()).await.unwrap();
    let conn = db::open(&store.path().join("harness.sqlite")).unwrap();
    let gen_id: i64 = conn.query_row(
        "INSERT INTO generation (session_id, registry_rev, provider, protocol, model, tokens_in, tokens_out, cache_read, prefill_tokens, prefill_ms, decode_ms, duration_ms)
         VALUES ((SELECT id FROM session WHERE uid = ?1), 0, 'local', 'responses', 'm1', 120, 30, 80, 120, 50, 300, 350)
         RETURNING id",
        [&addr.session], |row| row.get(0),
    ).unwrap();
    let inject_id: i64 = conn.query_row(
        "INSERT INTO node (session_id, parent_id, kind, body, meta_json, created_ms)
         VALUES ((SELECT id FROM session WHERE uid = ?1), NULL, 'inject', 'Check parser', '{\"message\":42,\"from\":\"lead\"}', 1)
         RETURNING id",
        [&addr.session], |row| row.get(0),
    ).unwrap();
    let reply_id: i64 = conn.query_row(
        "INSERT INTO node (session_id, parent_id, kind, gen_id, body, created_ms)
         VALUES ((SELECT id FROM session WHERE uid = ?1), ?2, 'assistant', ?3, 'Parser clean', 2)
         RETURNING id",
        rusqlite::params![addr.session, inject_id, gen_id], |row| row.get(0),
    ).unwrap();
    conn.execute("UPDATE branch SET head_node_id = ?1, rev = 1 WHERE session_id = (SELECT id FROM session WHERE uid = ?2)", rusqlite::params![reply_id, addr.session]).unwrap();

    let snap = kernel.snapshot(&addr).unwrap();
    assert_eq!(snap.turn_summaries.len(), 1);
    assert_eq!(snap.turn_summaries[0].turn_node_id, inject_id);
    assert_eq!(snap.turn_summaries[0].tip_node_id, reply_id);
    assert_eq!(snap.turn_summaries[0].cache_read, 80);

    let detail = kernel.turn_detail(&addr, inject_id, None).unwrap();
    assert_eq!(detail.summary.turn_node_id, inject_id);
    assert_eq!(detail.steps.len(), 1);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = vf_harness::front::web::router(kernel.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let resp = reqwest::Client::new()
        .get(format!("{base}/v1/sessions/{}/turns/{inject_id}", addr.session))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
}
