use std::collections::HashMap;
use std::sync::Arc;

use serde_json::json;
use tokio::sync::mpsc;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{
    Delta, FinishReason, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, db, sessions::SessionQuery};
use vf_harness_proto::events::{KernelCommand, RunPhase, ServerEvent, StopTarget};
use vf_harness_proto::tree::{NodeKind, OpId};

#[derive(Debug)]
struct Lane {
    uid: String,
    send: mpsc::Sender<Delta>,
}

struct Streams(mpsc::UnboundedSender<Lane>);

impl Model for Streams {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            if request.disable_tool_calls {
                return Ok(ModelTurn {
                    text: "Notes".into(),
                    ..ModelTurn::default()
                });
            }
            if !request
                .messages
                .iter()
                .any(|msg| matches!(msg, Message::ToolResult { .. }))
            {
                return Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "history-call".into(),
                        name: "history".into(),
                        args: json!({ "limit": 1 }),
                        thought: None,
                    }],
                    finish_reason: FinishReason::ToolCalls,
                    ..ModelTurn::default()
                });
            }
            let (send, mut frames) = mpsc::channel(1);
            self.0
                .send(Lane {
                    uid: request.cache_key.unwrap(),
                    send,
                })
                .unwrap();
            let mut output = ModelTurn {
                finish_reason: FinishReason::Stop,
                ..ModelTurn::default()
            };
            while let Some(frame) = frames.recv().await {
                match &frame {
                    Delta::Reasoning(text) => output.reasoning.push_str(text),
                    Delta::Text(text) => output.text.push_str(text),
                    Delta::Progress(_) | Delta::ToolCall(_) => unreachable!(),
                }
                sink(frame);
            }
            Ok(output)
        })
    }
}

async fn next_delta(stream: &mut EventStream) -> Delta {
    loop {
        match stream.next().await.expect("live member stream").ev {
            ServerEvent::ReasoningDelta { delta, .. } => return Delta::Reasoning(delta),
            ServerEvent::TokenDelta { delta, .. } => return Delta::Text(delta),
            ServerEvent::RunState { phase, .. } => assert_eq!(phase, RunPhase::Running),
            event @ ServerEvent::Error { .. } => panic!("member stream failed: {event:?}"),
            _ => {}
        }
    }
}

async fn expect_terminal(stream: &mut EventStream, expected: RunPhase) {
    loop {
        match stream.next().await.expect("live member stream").ev {
            ServerEvent::RunState { phase, .. } if phase != RunPhase::Running => {
                assert_eq!(phase, expected);
                return;
            }
            event @ ServerEvent::Error { .. } => panic!("member stream failed: {event:?}"),
            _ => {}
        }
    }
}

// The synchronous snapshot reads exercise the read pool's block_in_place path
// while the Tokio workers also drive the live member streams.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn twelve_concurrent_member_streams_never_block_tokio_workers() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let (entered, mut lanes) = mpsc::unbounded_channel();
    let kernel = builtin::start_kernel(
        data.clone(),
        Arc::new(Streams(entered)),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let mut members = Vec::new();
    let mut streams = HashMap::new();
    for index in 0..12 {
        let workspace = dir.path().join(format!("member{index}"));
        std::fs::create_dir(&workspace).unwrap();
        let addr = kernel
            .open(workspace, HostInjection::default())
            .await
            .unwrap();
        streams.insert(
            addr.session.clone(),
            kernel.subscribe(&addr, Cursor::Live).unwrap(),
        );
        members.push(addr);
    }
    let mut lock = db::open(&data.join("harness.sqlite")).unwrap();
    db::write_tx(&mut lock, |tx| {
        tx.execute(
            "INSERT INTO team (id,lead_session_id,preset,budget)
                    SELECT 1,id,'workspace_write','{}' FROM session WHERE uid=?1",
            [&members[0].session],
        )?;
        for addr in &members {
            tx.execute(
                "INSERT INTO member (session_id,team_id)
                        SELECT id,1 FROM session WHERE uid=?1",
                [&addr.session],
            )?;
        }
        Ok(())
    })
    .unwrap();
    kernel
        .dispatch(KernelCommand::Post {
            op: OpId("start-members".into()),
            team: 1,
            targets: vec!["everyone".into()],
            body: "Read the history and report.".into(),
            reply_to: None,
            needs_reply: false,
            selected_ids: Vec::new(),
            attachments: Vec::new(),
        })
        .await
        .unwrap();

    let mut senders = Vec::new();
    for _ in 0..12 {
        senders.push(
            lanes
                .recv()
                .await
                .expect("member reached its second model step"),
        );
    }
    lock.execute_batch("BEGIN IMMEDIATE").unwrap();
    let mut reads = tokio::task::JoinSet::new();
    for addr in members.iter().take(4) {
        let (kernel, addr) = (kernel.clone(), addr.clone());
        reads.spawn(async move {
            assert!(kernel.snapshot(&addr).unwrap().run.is_some());
            assert_eq!(
                kernel
                    .list_sessions(&SessionQuery::default())
                    .unwrap()
                    .sessions
                    .len(),
                1
            );
            assert_eq!(kernel.team_snapshot(1).unwrap().members.len(), 12);
        });
    }

    for frame in 0..64 {
        let delta = if frame < 32 {
            Delta::Reasoning("思".into())
        } else {
            Delta::Text("文".into())
        };
        for lane in &senders {
            lane.send.send(delta.clone()).await.unwrap();
        }
        for stream in streams.values_mut() {
            assert_eq!(next_delta(stream).await, delta);
        }
    }
    while let Some(read) = reads.join_next().await {
        read.unwrap();
    }

    let addr = &members[0];
    let mut reconnected = kernel.subscribe(addr, Cursor::After(0)).unwrap();
    let mut tool_receipt = false;
    loop {
        let event = reconnected.next().await.unwrap();
        if event.seq.is_some() {
            if let ServerEvent::NodeCommitted { node, .. } = event.ev {
                tool_receipt |= node.kind == NodeKind::ToolResult;
            }
            continue;
        }
        assert!(tool_receipt);
        assert!(
            matches!(event.ev, ServerEvent::ReasoningDelta { delta, .. } if delta == "思".repeat(32))
        );
        break;
    }
    assert_eq!(
        next_delta(&mut reconnected).await,
        Delta::Text("文".repeat(32))
    );
    let position = senders
        .iter()
        .position(|lane| lane.uid == addr.session)
        .unwrap();
    senders[position]
        .send
        .send(Delta::Text("末".into()))
        .await
        .unwrap();
    assert_eq!(next_delta(&mut reconnected).await, Delta::Text("末".into()));

    lock.execute_batch("ROLLBACK").unwrap();
    let run = kernel.snapshot(addr).unwrap().run.unwrap();
    kernel
        .dispatch(KernelCommand::StopMembers {
            team: 1,
            targets: vec![StopTarget {
                session: addr.session.clone(),
                run: run.id,
                epoch: run.epoch,
            }],
        })
        .await
        .unwrap();
    expect_terminal(&mut reconnected, RunPhase::Aborted).await;
    let final_path = kernel.snapshot(addr).unwrap();
    assert!(
        final_path
            .nodes
            .iter()
            .any(|node| node.kind == NodeKind::Assistant && node.body == "文".repeat(32) + "末")
    );

    senders.swap_remove(position);
    drop(senders);
    for other in &members[1..] {
        let stream = streams.get_mut(&other.session).unwrap();
        expect_terminal(stream, RunPhase::Done).await;
    }
    kernel.shutdown().await;
}
