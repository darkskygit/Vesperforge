//! Verifies live `member_pulse` updates for `context_used`, cache/prompt metrics and
//! monotonic `context_used` growth across consecutive `read` tool results.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::json;
use tokio::sync::Notify;
use vf_harness::builtin;
use vf_harness::builtin::guard::PermissionMode;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq, Usage};
use vf_harness::kernel::{KernelConfig, SessionKernel};
use vf_harness_proto::events::{KernelCommand, TeamPreset};
use vf_harness_proto::team::TeamEvent;
use vf_harness_proto::tree::OpId;

struct MultiReadModel {
    step: AtomicUsize,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

impl Model for MultiReadModel {
    fn family(&self) -> &str {
        "multi-read"
    }

    fn complete<'a>(
        &'a self,
        _req: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        let step = self.step.fetch_add(1, Ordering::SeqCst);
        let entered = self.entered.clone();
        let release = self.release.clone();
        Box::pin(async move {
            entered.notify_one();
            release.notified().await;
            let input = match step {
                0 => 120,
                1 => 750,
                _ => 1500,
            };
            let usage = Usage {
                input: Some(input),
                cache_read: Some(80),
                output: Some(30),
                prefill_tokens: Some(input),
                prefill_ms: Some(40),
                decode_ms: Some(150),
                ..Usage::default()
            };
            match step {
                0 => Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "r1".into(),
                        name: "read".into(),
                        args: json!({"path": "a.txt"}),
                        thought: None,
                    }],
                    usage,
                    ..ModelTurn::default()
                }),
                1 => Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "r2".into(),
                        name: "read".into(),
                        args: json!({"path": "b.txt"}),
                        thought: None,
                    }],
                    usage,
                    ..ModelTurn::default()
                }),
                _ => Ok(ModelTurn {
                    text: "done reading both files".into(),
                    usage,
                    ..ModelTurn::default()
                }),
            }
        })
    }
}

#[tokio::test(start_paused = true)]
async fn member_pulse_updates_context_used_monotonically_after_each_read_tool_result() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::write(ws.join("a.txt"), "alpha ".repeat(400)).unwrap();
    std::fs::write(ws.join("b.txt"), "beta ".repeat(600)).unwrap();

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(MultiReadModel {
            step: AtomicUsize::new(0),
            entered: entered.clone(),
            release: release.clone(),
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
            op: OpId("create".into()),
            workspace: ws.to_string_lossy().into_owned(),
            preset: TeamPreset::WorkspaceWrite,
            brief: "read a.txt then b.txt".into(),
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap();
    let res = ack.result.unwrap();
    let team = res["team"].as_i64().unwrap();
    let lead_uid = res["lead"].as_str().unwrap().to_owned();
    let mut stream = kernel.subscribe_team(team, 0).unwrap();

    let mut seen_contexts: Vec<u64> = Vec::new();
    let mut saw_metrics = false;

    // Step 0 -> read a.txt -> Step 1 -> read b.txt -> Step 2 -> idle.
    for step in 0..4 {
        if step < 3 {
            entered.notified().await;
        }
        tokio::time::advance(Duration::from_millis(300)).await;
        while let Ok(Some(ev)) =
            tokio::time::timeout(Duration::from_millis(50), stream.next()).await
        {
            if let TeamEvent::MemberActivity(pulse) = ev
                && pulse.subject.session_uid == lead_uid
            {
                if let Some(used) = pulse.subject.context_used
                    && seen_contexts.last().copied() != Some(used)
                {
                    seen_contexts.push(used);
                }
                if pulse.subject.cache_read_tokens == Some(80)
                    && pulse.subject.prompt_tokens == Some(200)
                    && pulse.subject.last_turn_speed.is_some()
                {
                    saw_metrics = true;
                }
            }
        }
        if step < 3 {
            release.notify_one();
        }
    }

    assert!(
        saw_metrics,
        "member_pulse must carry cache_read_tokens, prompt_tokens and last_turn_speed"
    );
    assert!(
        seen_contexts.len() >= 3,
        "expected >=3 distinct context_used updates across generation + two read tool results, got {seen_contexts:?}"
    );
    for pair in seen_contexts.windows(2) {
        assert!(
            pair[1] > pair[0],
            "context_used must grow monotonically across tool results: {seen_contexts:?}"
        );
    }
}
