//! Contracts for team terminal error propagation, zero-fetch member context fields and live telemetry pulses.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::json;
use tokio::sync::Notify;
use vf_harness::builtin;
use vf_harness::builtin::guard::PermissionMode;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn, Progress, ToolCallReq, Usage};
use vf_harness::kernel::{KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{KernelCommand, RunProgressStage, TeamPreset};
use vf_harness_proto::team::{TeamEvent, TeamFeedEntry, TeamLiveStage};
use vf_harness_proto::tree::OpId;

struct FailWorkerModel {
    lead_key: std::sync::Mutex<Option<String>>,
    lead_sent: AtomicBool,
}

impl Model for FailWorkerModel {
    fn family(&self) -> &str {
        "fail-worker"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        let is_worker = {
            let mut guard = self.lead_key.lock().unwrap();
            match guard.as_deref() {
                None => {
                    *guard = req.cache_key.clone();
                    false
                }
                Some(lead) => req.cache_key.as_deref() != Some(lead),
            }
        };
        let lead_first = !is_worker && !self.lead_sent.swap(true, Ordering::SeqCst);
        Box::pin(async move {
            if is_worker {
                let fail_now = req.messages.iter().any(|m| {
                    matches!(m, vf_harness::kernel::model::Message::User { text, .. } if text.contains("do task"))
                });
                if fail_now {
                    return Err(ModelError {
                        kind: "model".to_owned(),
                        message: "HTTP 503: memory_pressure; bearer sk-secret1234567890 \u{2014} queue full".to_owned(),
                    });
                }
                return Ok(ModelTurn {
                    text: "ready".into(),
                    ..ModelTurn::default()
                });
            }
            let lead_usage = || Usage {
                input: Some(100),
                cache_read: Some(40),
                output: Some(20),
                prefill_tokens: Some(100),
                prefill_ms: Some(50),
                decode_ms: Some(200),
                ..Usage::default()
            };
            if lead_first {
                Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "c1".into(),
                        name: "start_member".into(),
                        args: json!({"name": "worker", "brief": "stand by"}),
                        thought: None,
                    }],
                    usage: lead_usage(),
                    ..ModelTurn::default()
                })
            } else if !req.messages.iter().any(|m| matches!(
                m,
                vf_harness::kernel::model::Message::ToolResult { call_id, .. } if call_id == "c2"
            )) {
                Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "c2".into(),
                        name: "send".into(),
                        args: json!({"to": "worker", "body": "do task", "needs_reply": true}),
                        thought: None,
                    }],
                    usage: lead_usage(),
                    ..ModelTurn::default()
                })
            } else if let Some(msg_id) = req.messages.iter().rev().find_map(|m| match m {
                vf_harness::kernel::model::Message::ToolResult { call_id, content, .. }
                    if call_id == "c2" =>
                {
                    serde_json::from_str::<serde_json::Value>(content).ok()?.get("message")?.as_i64()
                }
                _ => None,
            }) && !req.messages.iter().any(|m| matches!(
                m,
                vf_harness::kernel::model::Message::ToolResult { call_id, .. } if call_id == "c3"
            )) {
                Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "c3".into(),
                        name: "wait_for".into(),
                        args: json!({"message": msg_id}),
                        thought: None,
                    }],
                    usage: lead_usage(),
                    ..ModelTurn::default()
                })
            } else {
                Ok(ModelTurn {
                    text: "done".into(),
                    usage: lead_usage(),
                    ..ModelTurn::default()
                })
            }
        })
    }
}

#[tokio::test]
async fn failed_worker_run_persists_sanitized_error_to_lead_and_main_feed() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(FailWorkerModel {
            lead_key: std::sync::Mutex::new(None),
            lead_sent: AtomicBool::new(false),
        }),
        registry: Arc::new(Registry::new(builtin::core_contributions(
            PermissionMode::FullAccess,
        ))),
        streams: None,
        log_poll: None,
    }).unwrap();
    let ack = kernel.dispatch(KernelCommand::CreateTeam {
        op: OpId("create".into()),
        workspace: ws.to_string_lossy().into_owned(),
        preset: TeamPreset::WorkspaceWrite,
        brief: "run worker".into(),
        selection: None,
        session_uid: None,
        attachments: Vec::new(),
    }).await.unwrap();
    let team = ack.result.unwrap()["team"].as_i64().unwrap();
    let mut stream = kernel.subscribe_team(team, 0).unwrap();

    // Wait for both worker run_closed error and Lead's system receipt post.
    let mut saw_run_closed_error = None;
    let mut saw_system_notice = None;
    let mut seen_kinds = Vec::new();
    while let Some(ev) = stream.next().await {
        if let TeamEvent::Journal(j) = ev {
            seen_kinds.push((j.kind.clone(), j.subject.clone()));
            if j.kind == "run_closed" && j.subject["status"].as_str() == Some("failed") {
                saw_run_closed_error = j.subject["error"].as_str().map(str::to_owned);
            }
            if j.kind == "post"
                && let Some(body) = j.subject["post"]["body"].as_str()
                && body.starts_with("[System: member worker ended run (failed:")
            {
                assert_eq!(j.subject["post"]["kind"].as_str(), Some("system"), "{body}");
                saw_system_notice = Some(body.to_owned());
            }
            if saw_run_closed_error.is_some() && saw_system_notice.is_some() {
                break;
            }
        }
    }
    let err_text = saw_run_closed_error.unwrap_or_else(|| {
        panic!("run_closed event must carry sanitized error, seen={seen_kinds:?}");
    });
    let notice = saw_system_notice.unwrap_or_else(|| {
        panic!("Lead must receive system receipt containing failed error summary, seen={seen_kinds:?}");
    });
    assert!(err_text.contains("HTTP 503"), "{err_text}");
    assert!(err_text.contains("(redacted)"), "{err_text}");
    assert!(!err_text.contains("sk-secret1234567890"), "{err_text}");
    assert!(!err_text.contains(';'), "{err_text}");
    assert!(!err_text.contains('\u{2014}'), "{err_text}");
    assert!(err_text.chars().count() <= 240);

    // TeamSnapshot.main has MainEntry::Run with error, and Lead has zero-fetch member fields.
    let snap = kernel.team_snapshot(team).unwrap();
    let failed_entry = snap.main.iter().find_map(|entry| match entry {
        TeamFeedEntry::Run { status, error, .. } if status == "failed" => error.clone(),
        _ => None,
    });
    assert_eq!(failed_entry.as_deref(), Some(err_text.as_str()));

    let lead_view = snap.members.iter().find(|m| m.lead).unwrap();
    assert_eq!(lead_view.cache_read_tokens, Some(40));
    assert_eq!(lead_view.prompt_tokens, Some(140));
    assert!(lead_view.last_turn_speed.is_some());

    // Verify run table persisted sanitized error_text and Lead received system receipt.
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let text: Option<String> = conn.query_row(
        "SELECT error_text FROM run WHERE status = 'failed' ORDER BY id DESC LIMIT 1",
        [],
        |r| r.get(0),
    ).unwrap();
    assert_eq!(text.as_deref(), Some(err_text.as_str()));

    assert!(notice.contains(&err_text), "{notice}");
    assert!(notice.contains("without replying to message #"), "{notice}");
}

struct TelemetryModel {
    started: Arc<Notify>,
    step_decode: Arc<Notify>,
    finish: Arc<Notify>,
}

impl Model for TelemetryModel {
    fn family(&self) -> &str {
        "telemetry"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        let started = self.started.clone();
        let step_decode = self.step_decode.clone();
        let finish = self.finish.clone();
        Box::pin(async move {
            sink(Delta::Progress(Progress {
                completed: Some(100),
                total: Some(1000),
                ..Progress::stage(RunProgressStage::Prefilling)
            }));
            started.notify_one();
            step_decode.notified().await;
            sink(Delta::Progress(Progress {
                completed: Some(600),
                total: Some(1000),
                ..Progress::stage(RunProgressStage::Prefilling)
            }));
            sink(Delta::Text("a".into()));
            finish.notified().await;
            sink(Delta::Text("b".into()));
            Ok(ModelTurn { text: "ab".into(), ..ModelTurn::default() })
        })
    }
}

#[tokio::test(start_paused = true)]
async fn live_team_telemetry_pulses_without_db_writes_and_clears_on_idle() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let started = Arc::new(Notify::new());
    let step_decode = Arc::new(Notify::new());
    let finish = Arc::new(Notify::new());
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(TelemetryModel {
            started: started.clone(),
            step_decode: step_decode.clone(),
            finish: finish.clone(),
        }),
        registry: Arc::new(Registry::new(builtin::core_contributions(
            PermissionMode::FullAccess,
        ))),
        streams: None,
        log_poll: None,
    }).unwrap();
    let ack = kernel.dispatch(KernelCommand::CreateTeam {
        op: OpId("create".into()),
        workspace: ws.to_string_lossy().into_owned(),
        preset: TeamPreset::WorkspaceWrite,
        brief: "measure".into(),
        selection: None,
        session_uid: None,
        attachments: Vec::new(),
    }).await.unwrap();
    let team = ack.result.unwrap()["team"].as_i64().unwrap();
    let mut stream = kernel.subscribe_team(team, 0).unwrap();

    started.notified().await;
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let log_before: i64 = conn.query_row("SELECT COUNT(*) FROM change_log", [], |r| r.get(0)).unwrap();

    // Advance virtual clock by 500ms so Prefilling + Decoding samples produce positive pp/tg rates.
    tokio::time::advance(Duration::from_millis(500)).await;
    step_decode.notify_one();
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_millis(500)).await;

    let mut saw_decoding_pulse = false;
    while let Some(ev) = stream.next().await {
        if let TeamEvent::MemberActivity(pulse) = ev
            && let Some(t) = pulse.subject.telemetry
            && t.stage == Some(TeamLiveStage::Decoding)
        {
            assert!(t.pp_tok_s.is_some_and(|r| r > 0.0), "{t:?}");
            saw_decoding_pulse = true;
            break;
        }
    }
    assert!(saw_decoding_pulse);

    // Zero SQLite change_log writes during live telemetry deltas.
    let log_during: i64 = conn.query_row("SELECT COUNT(*) FROM change_log", [], |r| r.get(0)).unwrap();
    assert_eq!(log_during, log_before);

    // Finish the run and advance 250ms to verify telemetry clears to None on idle.
    finish.notify_one();
    tokio::time::advance(Duration::from_millis(300)).await;
    let mut cleared = false;
    while let Some(ev) = stream.next().await {
        if let TeamEvent::MemberActivity(pulse) = ev
            && pulse.subject.telemetry.is_none()
            && pulse.subject.activity.is_none()
        {
            cleared = true;
            break;
        }
    }
    assert!(cleared);
}

#[tokio::test]
async fn member_context_and_team_handoff_stream_events_carry_ratios() {
    struct GatedHandoffModel {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        first: AtomicBool,
    }

    impl Model for GatedHandoffModel {
        fn family(&self) -> &str {
            "gated-handoff"
        }

        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let entered = self.entered.clone();
            let release = self.release.clone();
            let first = !self.first.swap(true, Ordering::SeqCst);
            Box::pin(async move {
                if first {
                    entered.notify_one();
                    release.notified().await;
                    Ok(ModelTurn {
                        text: "ready".into(),
                        ..ModelTurn::default()
                    })
                } else {
                    Ok(ModelTurn {
                        text: "## Goal\nContinue.\n## Corrections in force\nNone.\n## Done and evidence\nDone.\n## Files and side effects\nNone.\n## Open items and waits\nNone.\n## Next step\nShip.\n## Do not redo\nNone.".into(),
                        ..ModelTurn::default()
                    })
                }
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(GatedHandoffModel {
            entered: entered.clone(),
            release: release.clone(),
            first: AtomicBool::new(false),
        }),
        registry: Arc::new(Registry::new(builtin::core_contributions(
            PermissionMode::FullAccess,
        ))),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("ctx-stream-create".into()),
            workspace: ws.to_string_lossy().into_owned(),
            preset: TeamPreset::WorkspaceWrite,
            brief: "check context events".into(),
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap();
    let res = ack.result.unwrap();
    let team = res["team"].as_i64().unwrap();
    let lead_uid = res["lead"].as_str().unwrap().to_owned();
    let lead_addr = vf_harness_proto::tree::SessionAddr {
        session: lead_uid,
        branch: "main".to_owned(),
    };
    let mut stream = kernel.subscribe_team(team, 0).unwrap();

    entered.notified().await;
    let pending_ack = kernel
        .dispatch(KernelCommand::SetConfig {
            addr: lead_addr.clone(),
            op: OpId("ctx-pending".into()),
            key: "context".into(),
            value: json!({ "ratio": 72 }),
        })
        .await
        .unwrap();
    assert_eq!(pending_ack.status.as_deref(), Some("pending"));

    let mut saw_pending = false;
    while let Some(ev) = stream.next().await {
        if let TeamEvent::Journal(j) = ev
            && j.kind == "member_context"
            && j.subject["pending"] == json!(true)
        {
            assert_eq!(j.subject["context_pending_ratio"], json!(72));
            saw_pending = true;
            break;
        }
    }
    assert!(saw_pending);

    release.notify_one();
    let mut saw_applied_before_close = false;
    let mut saw_run_closed = false;
    while let Some(ev) = stream.next().await {
        if let TeamEvent::Journal(j) = ev {
            if j.kind == "member_context" && j.subject["pending"] == json!(false) {
                assert!(!saw_run_closed, "member_context must emit before run_closed");
                assert_eq!(j.subject["context_ratio"], json!(72));
                assert!(j.subject["context_pending_ratio"].is_null());
                saw_applied_before_close = true;
            }
            if j.kind == "run_closed" {
                saw_run_closed = true;
                if saw_applied_before_close {
                    break;
                }
            }
        }
    }
    assert!(saw_applied_before_close && saw_run_closed);

    kernel
        .dispatch(KernelCommand::Compact {
            addr: lead_addr,
            op: OpId("ctx-handoff".into()),
        })
        .await
        .unwrap();
    let mut saw_handoff = false;
    while let Some(ev) = stream.next().await {
        if let TeamEvent::Journal(j) = ev && j.kind == "team_handoff" {
            assert!(j.subject["node"].is_i64());
            saw_handoff = true;
            break;
        }
    }
    assert!(saw_handoff);
}
