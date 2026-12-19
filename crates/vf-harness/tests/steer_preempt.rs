//! Deterministic tests for streaming steer preemption, automatic turn_key generation,
//! and approval-parked steer deadlock resolution.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::json;
use tokio::sync::Notify;
use vf_harness::builtin;
use vf_harness::builtin::guard::PermissionMode;
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{
    Delta, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Cursor, HostInjection, db};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent, TeamPreset};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

struct DropFlag {
    dropped: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
        self.notify.notify_one();
    }
}

#[tokio::test]
async fn solo_steer_preempts_streaming_model_and_preserves_kv_prefix() {
    struct PreemptModel {
        calls: AtomicUsize,
        first_started: Arc<Notify>,
        first_dropped: Arc<AtomicBool>,
        first_dropped_notify: Arc<Notify>,
        seen_requests: Mutex<Vec<ModelRequest>>,
    }

    impl Model for PreemptModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            req: ModelRequest,
            sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            self.seen_requests.lock().unwrap().push(req);
            if idx == 0 {
                let started = self.first_started.clone();
                let dropped = self.first_dropped.clone();
                let dropped_notify = self.first_dropped_notify.clone();
                Box::pin(async move {
                    let _guard = DropFlag {
                        dropped,
                        notify: dropped_notify,
                    };
                    sink(Delta::Text("partial draft that should be discarded".to_owned()));
                    started.notify_one();
                    std::future::pending::<Result<ModelTurn, ModelError>>().await
                })
            } else {
                Box::pin(async move {
                    Ok(ModelTurn {
                        text: "handled steer".to_owned(),
                        ..ModelTurn::default()
                    })
                })
            }
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir(&workspace).unwrap();
    let first_started = Arc::new(Notify::new());
    let first_dropped = Arc::new(AtomicBool::new(false));
    let first_dropped_notify = Arc::new(Notify::new());
    let model = Arc::new(PreemptModel {
        calls: AtomicUsize::new(0),
        first_started: first_started.clone(),
        first_dropped: first_dropped.clone(),
        first_dropped_notify: first_dropped_notify.clone(),
        seen_requests: Mutex::new(Vec::new()),
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model.clone(),
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();
    let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();

    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p1".to_owned()),
            content: vec![ContentPart::Text {
                text: "initial prompt".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();

    // First RunState(Running) must carry an auto-generated run-* turn_key.
    let turn_key = loop {
        let ev = events.next().await.unwrap().ev;
        if let ServerEvent::RunState {
            phase: RunPhase::Running,
            turn_key,
            ..
        } = ev
        {
            let key = turn_key.expect("auto-generated turn_key must be present");
            assert!(key.starts_with("run-"), "unexpected turn_key: {key}");
            break key;
        }
    };

    first_started.notified().await;
    kernel
        .dispatch(KernelCommand::Steer {
            addr: addr.clone(),
            op: OpId("s1".to_owned()),
            turn_key: turn_key.clone(),
            content: vec![ContentPart::Text {
                text: "change course now".to_owned(),
            }],
        })
        .await
        .unwrap();

    if !first_dropped.load(Ordering::SeqCst) {
        first_dropped_notify.notified().await;
    }
    assert!(first_dropped.load(Ordering::SeqCst));

    let mut saw_epoch_bump = false;
    loop {
        let ev = events.next().await.unwrap().ev;
        match ev {
            ServerEvent::RunState {
                phase: RunPhase::Running,
                epoch,
                turn_key: Some(key),
                ..
            } if epoch >= 2 && key == turn_key => {
                saw_epoch_bump = true;
            }
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            } => break,
            ServerEvent::RunState {
                phase: RunPhase::Failed | RunPhase::Aborted,
                ..
            } => panic!("run ended unexpectedly: {ev:?}"),
            _ => {}
        }
    }
    assert!(saw_epoch_bump, "steer preemption must emit bumped Running epoch");
    assert_eq!(model.calls.load(Ordering::SeqCst), 2);
    let requests = model.seen_requests.lock().unwrap();
    let second_users: Vec<String> = requests[1]
        .messages
        .iter()
        .filter_map(|m| match m {
            vf_harness::kernel::model::Message::User { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert!(second_users.iter().any(|t| t.contains("initial prompt")));
    assert!(second_users.iter().any(|t| t.contains("change course now")));
    // Partial draft must never appear in committed nodes.
    let snap = kernel.snapshot(&addr).unwrap();
    assert!(!snap
        .nodes
        .iter()
        .any(|n| n.body.contains("partial draft that should be discarded")));
    kernel.shutdown().await;
}

#[tokio::test]
async fn steer_arriving_before_run_tools_writes_skipped_tool_result() {
    struct RaceModel {
        calls: AtomicUsize,
        before_return: Arc<Notify>,
        allow_return: Arc<Notify>,
    }

    impl Model for RaceModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            _req: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                let before_return = self.before_return.clone();
                let allow_return = self.allow_return.clone();
                Box::pin(async move {
                    before_return.notify_one();
                    allow_return.notified().await;
                    Ok(ModelTurn {
                        tool_calls: vec![ToolCallReq {
                            call_id: "c1".to_owned(),
                            name: "read".to_owned(),
                            args: json!({ "path": "missing.txt" }),
                            thought: None,
                        }],
                        ..ModelTurn::default()
                    })
                })
            } else {
                Box::pin(async move {
                    Ok(ModelTurn {
                        text: "replied after skipping tool".to_owned(),
                        ..ModelTurn::default()
                    })
                })
            }
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir(&workspace).unwrap();
    let before_return = Arc::new(Notify::new());
    let allow_return = Arc::new(Notify::new());
    let model = Arc::new(RaceModel {
        calls: AtomicUsize::new(0),
        before_return: before_return.clone(),
        allow_return: allow_return.clone(),
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model,
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();
    let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();

    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p1".to_owned()),
            content: vec![ContentPart::Text {
                text: "run tool".to_owned(),
            }],
            expected_head: None,
            turn_key: Some("tk-race".to_owned()),
            plan_implement: false,
        })
        .await
        .unwrap();

    before_return.notified().await;
    // Insert steer directly into steer_queue without waking cancel so model.complete returns its tool_calls,
    // exercising the post-commit_turn race guard before RunTools.
    {
        let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
        let run_id: i64 = conn
            .query_row("SELECT id FROM run WHERE turn_key = 'tk-race'", [], |row| row.get(0))
            .unwrap();
        let session_id: i64 = conn
            .query_row("SELECT session_id FROM run WHERE id = ?1", [run_id], |row| row.get(0))
            .unwrap();
        let payload = serde_json::to_string(&vec![ContentPart::Text {
            text: "skip old tool".to_owned(),
        }])
        .unwrap();
        conn.execute(
            "INSERT INTO steer_queue (session_id, run_id, op_id, payload_json, status, created_ms)
             VALUES (?1, ?2, 's-race', ?3, 'queued', 0)",
            rusqlite::params![session_id, run_id, payload],
        )
        .unwrap();
    }
    allow_return.notify_one();

    loop {
        let ev = events.next().await.unwrap().ev;
        if matches!(
            ev,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        ) {
            break;
        }
    }

    let snap = kernel.snapshot(&addr).unwrap();
    assert!(
        snap.nodes.iter().any(|n| n.kind == NodeKind::SkippedToolResult
            && n.body == "Superseded by user steer"),
        "expected SkippedToolResult for superseded tool call: {:?}",
        snap.nodes
    );
    assert!(
        snap.nodes
            .iter()
            .any(|n| n.kind == NodeKind::Assistant && n.body == "replied after skipping tool")
    );
    kernel.shutdown().await;
}

#[tokio::test]
async fn steer_during_approval_park_auto_denies_and_consumes_steer() {
    struct ApprovalModel {
        calls: AtomicUsize,
    }

    impl Model for ApprovalModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            _req: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                Box::pin(async move {
                    Ok(ModelTurn {
                        tool_calls: vec![ToolCallReq {
                            call_id: "w1".to_owned(),
                            name: "write".to_owned(),
                            args: json!({ "path": "note.txt", "content": "hello" }),
                            thought: None,
                        }],
                        ..ModelTurn::default()
                    })
                })
            } else {
                Box::pin(async move {
                    Ok(ModelTurn {
                        text: "recovered after steer".to_owned(),
                        ..ModelTurn::default()
                    })
                })
            }
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir(&workspace).unwrap();
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(ApprovalModel {
            calls: AtomicUsize::new(0),
        }),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let addr = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();

    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p-ask".to_owned()),
            content: vec![ContentPart::Text {
                text: "write a file".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();

    let mut turn_key = None;
    loop {
        let ev = events.next().await.unwrap().ev;
        match ev {
            ServerEvent::RunState {
                phase: RunPhase::Running,
                turn_key: Some(key),
                ..
            } if turn_key.is_none() => {
                turn_key = Some(key);
            }
            ServerEvent::RunState {
                phase: RunPhase::Parked,
                ..
            } => break,
            _ => {}
        }
    }
    let turn_key = turn_key.expect("turn_key must be set");

    kernel
        .dispatch(KernelCommand::Steer {
            addr: addr.clone(),
            op: OpId("s-ask".to_owned()),
            turn_key,
            content: vec![ContentPart::Text {
                text: "nevermind, do not write".to_owned(),
            }],
        })
        .await
        .unwrap();

    loop {
        let ev = events.next().await.unwrap().ev;
        match ev {
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            } => break,
            ServerEvent::RunState {
                phase: RunPhase::Failed | RunPhase::Aborted,
                ..
            } => panic!("run failed: {ev:?}"),
            _ => {}
        }
    }

    assert!(!workspace.join("note.txt").exists(), "write must not execute");
    let snap = kernel.snapshot(&addr).unwrap();
    assert!(snap.nodes.iter().any(|n| n.kind == NodeKind::ToolResult
        && n.body.contains("Denied: superseded by user steer")));
    assert!(snap
        .nodes
        .iter()
        .any(|n| n.kind == NodeKind::Assistant && n.body == "recovered after steer"));
    kernel.shutdown().await;
}

#[tokio::test]
async fn team_human_post_preempts_lead_stream_but_worker_reply_does_not() {
    struct TeamPreemptModel {
        lead_uid: Mutex<String>,
        lead_step: AtomicUsize,
        worker_step: AtomicUsize,
        worker_delivered: Arc<Notify>,
        lead_step1_started: Arc<Notify>,
        lead_step1_finish: Arc<Notify>,
        lead_step2_started: Arc<Notify>,
        lead_step2_dropped: Arc<AtomicBool>,
        lead_step2_dropped_notify: Arc<Notify>,
        lead_step1_dropped: Arc<AtomicBool>,
    }

    impl Model for TeamPreemptModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            req: ModelRequest,
            sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let is_lead = req.cache_key.as_deref() == Some(self.lead_uid.lock().unwrap().as_str());
            if !is_lead {
                let w_step = self.worker_step.fetch_add(1, Ordering::SeqCst);
                let worker_delivered = self.worker_delivered.clone();
                return Box::pin(async move {
                    if w_step == 0 {
                        Ok(ModelTurn {
                            tool_calls: vec![ToolCallReq {
                                call_id: "w-send".to_owned(),
                                name: "send".to_owned(),
                                args: json!({ "to": "lead", "body": "worker report" }),
                                thought: None,
                            }],
                            ..ModelTurn::default()
                        })
                    } else {
                        // Step 1 only runs after the kernel committed the worker's `send` delivery.
                        worker_delivered.notify_one();
                        Ok(ModelTurn {
                            text: "worker done".to_owned(),
                            ..ModelTurn::default()
                        })
                    }
                });
            }
            let step = self.lead_step.fetch_add(1, Ordering::SeqCst);
            match step {
                0 => Box::pin(async move {
                    Ok(ModelTurn {
                        tool_calls: vec![ToolCallReq {
                            call_id: "spawn-w".to_owned(),
                            name: "start_member".to_owned(),
                            args: json!({ "name": "helper", "brief": "report back" }),
                            thought: None,
                        }],
                        ..ModelTurn::default()
                    })
                }),
                1 => {
                    let started = self.lead_step1_started.clone();
                    let finish = self.lead_step1_finish.clone();
                    let dropped = self.lead_step1_dropped.clone();
                    Box::pin(async move {
                        let flag = DropFlag {
                            dropped: dropped.clone(),
                            notify: Arc::new(Notify::new()),
                        };
                        started.notify_one();
                        finish.notified().await;
                        std::mem::forget(flag);
                        Ok(ModelTurn {
                            tool_calls: vec![ToolCallReq {
                                call_id: "noop-list".to_owned(),
                                name: "session_list".to_owned(),
                                args: json!({}),
                                thought: None,
                            }],
                            ..ModelTurn::default()
                        })
                    })
                }
                2 => {
                    let started = self.lead_step2_started.clone();
                    let dropped = self.lead_step2_dropped.clone();
                    let dropped_notify = self.lead_step2_dropped_notify.clone();
                    Box::pin(async move {
                        let _guard = DropFlag {
                            dropped,
                            notify: dropped_notify,
                        };
                        sink(Delta::Text("lead draft".to_owned()));
                        started.notify_one();
                        std::future::pending::<Result<ModelTurn, ModelError>>().await
                    })
                }
                _ => Box::pin(async move {
                    Ok(ModelTurn {
                        text: "lead done after human steer".to_owned(),
                        ..ModelTurn::default()
                    })
                }),
            }
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir(&workspace).unwrap();
    let worker_delivered = Arc::new(Notify::new());
    let lead_step1_started = Arc::new(Notify::new());
    let lead_step1_finish = Arc::new(Notify::new());
    let lead_step2_started = Arc::new(Notify::new());
    let lead_step2_dropped = Arc::new(AtomicBool::new(false));
    let lead_step2_dropped_notify = Arc::new(Notify::new());
    let lead_step1_dropped = Arc::new(AtomicBool::new(false));

    let model = Arc::new(TeamPreemptModel {
        lead_uid: Mutex::new(String::new()),
        lead_step: AtomicUsize::new(0),
        worker_step: AtomicUsize::new(0),
        worker_delivered: worker_delivered.clone(),
        lead_step1_started: lead_step1_started.clone(),
        lead_step1_finish: lead_step1_finish.clone(),
        lead_step2_started: lead_step2_started.clone(),
        lead_step2_dropped: lead_step2_dropped.clone(),
        lead_step2_dropped_notify: lead_step2_dropped_notify.clone(),
        lead_step1_dropped: lead_step1_dropped.clone(),
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model.clone(),
        PermissionMode::FullAccess,
        None,
    )
    .unwrap();

    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("ct-1".to_owned()),
            workspace: workspace.to_string_lossy().into_owned(),
            preset: TeamPreset::WorkspaceWrite,
            brief: "start team".to_owned(),
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap();
    let res = ack.result.unwrap();
    let team_id = res["team"].as_i64().unwrap();
    let lead_uid = res["lead"].as_str().unwrap().to_owned();
    *model.lead_uid.lock().unwrap() = lead_uid.clone();
    let lead_addr = SessionAddr {
        session: lead_uid,
        branch: "main".to_owned(),
    };
    let mut lead_events = kernel.subscribe(&lead_addr, Cursor::Live).unwrap();

    // Wait until lead step 1 is streaming and the worker's internal report is committed.
    lead_step1_started.notified().await;
    worker_delivered.notified().await;
    // Release lead step 1. It must not have been dropped by the worker's internal report.
    assert!(
        !lead_step1_dropped.load(Ordering::SeqCst),
        "worker internal report must NOT preempt lead stream"
    );
    lead_step1_finish.notify_one();

    // Now lead enters step 2 streaming. Send a human post and assert immediate preemption.
    lead_step2_started.notified().await;
    kernel
        .dispatch(KernelCommand::Post {
            op: OpId("human-post-1".to_owned()),
            team: team_id,
            targets: vec!["lead".to_owned()],
            body: "urgent human steer".to_owned(),
            reply_to: None,
            needs_reply: false,
            selected_ids: Vec::new(),
            attachments: Vec::new(),
        })
        .await
        .unwrap();

    if !lead_step2_dropped.load(Ordering::SeqCst) {
        lead_step2_dropped_notify.notified().await;
    }
    assert!(
        lead_step2_dropped.load(Ordering::SeqCst),
        "human team post must preempt lead stream"
    );

    loop {
        let ev = lead_events.next().await.unwrap().ev;
        if matches!(
            ev,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        ) {
            break;
        }
    }
    let snap = kernel.snapshot(&lead_addr).unwrap();
    assert!(snap
        .nodes
        .iter()
        .any(|n| n.kind == NodeKind::User && n.body.contains("urgent human steer")));
    assert!(
        snap.nodes
            .iter()
            .any(|n| n.kind == NodeKind::ToolResult && n.call_id.as_deref() == Some("noop-list")),
        "lead step 1 tool call must complete with a real ToolResult when only a worker replied"
    );
    assert!(
        !snap
            .nodes
            .iter()
            .any(|n| n.kind == NodeKind::SkippedToolResult),
        "worker reply must not cause lead step 1 tool calls to be skipped"
    );
    kernel.shutdown().await;
}

#[tokio::test]
async fn steer_during_non_awaiting_approval_exits_cleanly_on_cancel() {
    struct AskOnceModel;

    impl Model for AskOnceModel {
        fn family(&self) -> &str {
            "ask-cancel-race-test"
        }

        fn complete<'a>(
            &'a self,
            _req: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(async {
                Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "ask-bash".to_owned(),
                        name: "bash".to_owned(),
                        args: json!({ "command": "echo should-not-run" }),
                        thought: None,
                    }],
                    ..ModelTurn::default()
                })
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir(&workspace).unwrap();
    let data_dir = dir.path().join("data");
    let kernel = builtin::start_kernel(
        data_dir.clone(),
        Arc::new(AskOnceModel),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let addr = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();

    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("race-p1".to_owned()),
            expected_head: None,
            content: vec![ContentPart::Text {
                text: "run bash".to_owned(),
            }],
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();

    let mut turn_key = None;
    let mut call_node_id = None;
    loop {
        match events.next().await.unwrap().ev {
            ServerEvent::ApprovalRequested { approval, .. } => {
                call_node_id = Some(approval.call_node_id);
            }
            ServerEvent::RunState {
                phase,
                turn_key: tk,
                ..
            } => {
                if tk.is_some() {
                    turn_key = tk;
                }
                if phase == RunPhase::Parked && call_node_id.is_some() {
                    break;
                }
            }
            _ => {}
        }
    }
    let turn_key = turn_key.expect("expected auto turn_key");
    let call_node_id = call_node_id.expect("expected approval call_node_id");

    // Flip `exec.state` out of `awaiting` without sending on the oneshot channel so
    // `deny_awaiting_approval` returns false when Steer arrives.
    let conn = db::open(&data_dir.join("harness.sqlite")).unwrap();
    let updated = conn
        .execute(
            "UPDATE exec SET state = 'denied' WHERE call_node_id = ?1 AND state = 'awaiting'",
            [call_node_id],
        )
        .unwrap();
    assert_eq!(updated, 1);
    drop(conn);

    kernel
        .dispatch(KernelCommand::Steer {
            addr: addr.clone(),
            op: OpId("race-s1".to_owned()),
            turn_key,
            content: vec![ContentPart::Text {
                text: "steer while exec is no longer awaiting".to_owned(),
            }],
        })
        .await
        .unwrap();

    tokio::task::yield_now().await;

    kernel
        .dispatch(KernelCommand::Cancel { addr: addr.clone() })
        .await
        .unwrap();

    loop {
        let ev = events.next().await.unwrap().ev;
        if matches!(
            ev,
            ServerEvent::RunState {
                phase: RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Done,
                ..
            }
        ) {
            break;
        }
    }
    kernel.shutdown().await;
}

#[tokio::test]
async fn steer_during_sandbox_offer_unparks_and_consumes_steer() {
    if !vf_harness::sandbox::default_backend().is_available() {
        return;
    }

    struct SandboxOfferModel {
        outside_path: std::path::PathBuf,
        step: AtomicUsize,
    }

    impl Model for SandboxOfferModel {
        fn family(&self) -> &str {
            "sandbox-offer-steer-test"
        }

        fn complete<'a>(
            &'a self,
            req: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let step = self.step.fetch_add(1, Ordering::SeqCst);
            let outside_path = self.outside_path.clone();
            Box::pin(async move {
                match step {
                    0 => Ok(ModelTurn {
                        tool_calls: vec![ToolCallReq {
                            call_id: "outside-write".to_owned(),
                            name: "write".to_owned(),
                            args: json!({
                                "path": outside_path,
                                "content": "should not be written"
                            }),
                            thought: None,
                        }],
                        ..ModelTurn::default()
                    }),
                    _ => {
                        let saw_steer = req.messages.iter().any(|m| {
                            matches!(
                                m,
                                vf_harness::kernel::model::Message::User { text, .. }
                                    if text.contains("stay inside workspace")
                            )
                        });
                        Ok(ModelTurn {
                            text: if saw_steer {
                                "consumed steer after sandbox offer"
                            } else {
                                "missing steer"
                            }
                            .to_owned(),
                            ..ModelTurn::default()
                        })
                    }
                }
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir(&workspace).unwrap();
    let outside = tempfile::tempdir().unwrap();
    let outside_target = outside.path().canonicalize().unwrap().join("blocked.txt");

    let model = Arc::new(SandboxOfferModel {
        outside_path: outside_target.clone(),
        step: AtomicUsize::new(0),
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model,
        PermissionMode::SandboxAuto,
        None,
    )
    .unwrap();
    let addr = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();

    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("sb-p1".to_owned()),
            expected_head: None,
            content: vec![ContentPart::Text {
                text: "try writing outside".to_owned(),
            }],
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();

    let mut turn_key = None;
    loop {
        let ev = events.next().await.unwrap().ev;
        if let ServerEvent::RunState {
            phase,
            turn_key: tk,
            ..
        } = ev
        {
            if tk.is_some() {
                turn_key = tk;
            }
            if phase == RunPhase::Parked {
                break;
            }
        }
    }
    let turn_key = turn_key.expect("expected auto turn_key on parked sandbox offer");
    assert!(!outside_target.exists());

    kernel
        .dispatch(KernelCommand::Steer {
            addr: addr.clone(),
            op: OpId("sb-s1".to_owned()),
            turn_key,
            content: vec![ContentPart::Text {
                text: "stay inside workspace".to_owned(),
            }],
        })
        .await
        .unwrap();

    let mut saw_running_after_park = false;
    loop {
        let ev = events.next().await.unwrap().ev;
        if let ServerEvent::RunState { phase, .. } = ev {
            if phase == RunPhase::Running {
                saw_running_after_park = true;
            } else if phase == RunPhase::Done {
                break;
            }
        }
    }
    assert!(
        saw_running_after_park,
        "run must unpark back to Running after Steer dismisses sandbox offer"
    );
    assert!(
        !outside_target.exists(),
        "outside file must not be written when Steer dismisses sandbox offer"
    );
    let snap = kernel.snapshot(&addr).unwrap();
    assert!(
        snap.nodes
            .iter()
            .any(|n| n.kind == NodeKind::Assistant
                && n.body.contains("consumed steer after sandbox offer")),
        "expected model to consume steer after unparking from sandbox offer"
    );
    kernel.shutdown().await;
}
