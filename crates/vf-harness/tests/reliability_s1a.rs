use std::path::Path;
use std::sync::Arc;

use rusqlite::params;
use serde_json::json;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{HostInjection, SessionKernel, db};

struct Reply;

impl Model for Reply {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async {
            Ok(ModelTurn {
                text: "Lead resumed".into(),
                ..ModelTurn::default()
            })
        })
    }
}

fn start(data: &Path) -> SessionKernel {
    builtin::start_kernel(
        data.to_path_buf(),
        Arc::new(Reply),
        PermissionMode::SandboxAuto,
        None,
    )
    .unwrap()
}

#[tokio::test]
async fn recovering_an_interrupted_recipient_wakes_its_waiting_lead_once() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    let data = dir.path().join("data");
    let kernel = start(&data);
    let lead = kernel
        .open(workspace.clone(), HostInjection::default())
        .await
        .unwrap();
    let recipient = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    let mut conn = db::open(&data.join("harness.sqlite")).unwrap();
    let (lead_id, recipient_id, request) = db::write_tx(&mut conn, |tx| {
        let session = |uid: &str| tx.query_row(
            "SELECT id FROM session WHERE uid = ?1", [uid], |row| row.get::<_, i64>(0),
        );
        let (lead_id, recipient_id) = (session(&lead.session)?, session(&recipient.session)?);
        let make_node = |session| {
            tx.execute(
                "INSERT INTO node (session_id, kind, body, created_ms) VALUES (?1, 'inject', 'brief', 1)",
                [session],
            )?;
            Ok::<_, rusqlite::Error>(tx.last_insert_rowid())
        };
        let source = make_node(lead_id)?;
        let adopted = make_node(recipient_id)?;
        for (session, node) in [(lead_id, source), (recipient_id, adopted)] {
            tx.execute(
                "UPDATE branch SET head_node_id = ?1, rev = 1 WHERE session_id = ?2 AND id = 'main'",
                params![node, session],
            )?;
        }
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead_id])?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![recipient_id, lead_id, source],
        )?;
        tx.execute(
            "INSERT INTO message (sender_scope, op, body, target, needs_reply, source_node, created_ms)
             VALUES ('brief', 'request', 'brief', ?1, 1, ?2, 1)",
            params![recipient.session, source],
        )?;
        let request = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO delivery (message_id, recipient, status, adopted_node) VALUES (?1, ?2, 'picked_up', ?3)",
            params![request, recipient_id, adopted],
        )?;
        tx.execute(
            "UPDATE member SET wait_for = ?1 WHERE session_id = ?2",
            params![json!({"kind":"inbox","target":recipient.session,"request_id":request}).to_string(), lead_id],
        )?;
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
             VALUES (?1, 'main', 'deadbeef01', 1, ?2, 'running', 1, ?3)",
            params![recipient_id, adopted, db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok((lead_id, recipient_id, request))
    }).unwrap();

    assert_eq!(kernel.recover_dead_runs().unwrap(), 1);
    assert_eq!(kernel.recover_dead_runs().unwrap(), 0);
    let status: String = conn
        .query_row(
            "SELECT status FROM run WHERE session_id = ?1",
            [recipient_id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(status, "interrupted");

    // Recovery delivers the system reply, and waking the Lead adopts it and clears the wait
    // in the same transaction that opens the Lead's new run.
    let (replies, delivered, wait_cleared, runs): (i64, i64, bool, i64) = conn
        .query_row(
            "SELECT (SELECT count(*) FROM message WHERE reply_to = ?1 AND sender_scope = 'system'),
                (SELECT count(*) FROM message JOIN delivery ON message.id = delivery.message_id
                 WHERE reply_to = ?1 AND recipient = ?2 AND delivery.status = 'picked_up'
                   AND body LIKE '%interrupted%'),
                (SELECT wait_for IS NULL FROM member WHERE session_id = ?2),
                (SELECT count(*) FROM run WHERE session_id = ?2)",
            params![request, lead_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    assert_eq!((replies, delivered, wait_cleared, runs), (1, 1, true, 1));
}

#[tokio::test]
async fn configured_call_budgets_settle_the_turn_with_a_tool_free_handoff() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use vf_harness::kernel::Cursor;
    use vf_harness::kernel::model::{Message, ToolCallReq};
    use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
    use vf_harness_proto::tree::OpId;

    struct Calls {
        batch: usize,
        regular: AtomicUsize,
        summaries: AtomicUsize,
    }

    impl Model for Calls {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            request: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(async move {
                if request.disable_tool_calls {
                    self.summaries.fetch_add(1, Ordering::Relaxed);
                    assert!(matches!(
                        request.messages.last(),
                        Some(Message::User { text, .. }) if text.contains("write a handoff note")
                    ));
                    return Ok(ModelTurn {
                        text: "Handoff".into(),
                        ..ModelTurn::default()
                    });
                }
                let step = self.regular.fetch_add(1, Ordering::Relaxed);
                let tool_calls = (0..self.batch)
                    .map(|call| ToolCallReq {
                        call_id: format!("read-{step}-{call}"),
                        name: "read".into(),
                        args: json!({"path":"notes.txt"}),
                        thought: None,
                    })
                    .collect();
                Ok(ModelTurn {
                    tool_calls,
                    ..ModelTurn::default()
                })
            })
        }
    }

    SessionKernel::configure_process_loop_budget(Some(65), Some(65)).unwrap();
    for (batch, expected_calls, denied) in [(1, 65, 0), (66, 1, 66)] {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::write(workspace.join("notes.txt"), "Synthetic test notes").unwrap();
        let data = dir.path().join("data");
        let model = Arc::new(Calls {
            batch,
            regular: AtomicUsize::new(0),
            summaries: AtomicUsize::new(0),
        });
        let kernel = builtin::start_kernel(
            data.clone(),
            model.clone(),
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
                op: OpId("budget".into()),
                content: vec![ContentPart::Text {
                    text: "Read the notes".into(),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        let phase = tokio::time::timeout(std::time::Duration::from_secs(15), async {
            loop {
                let event = events.next().await.unwrap();
                if let ServerEvent::RunState { phase, .. } = event.ev
                    && phase != RunPhase::Running
                {
                    break phase;
                }
            }
        })
        .await
        .expect("the budget must close the run");
        assert_eq!(phase, RunPhase::Done);
        assert_eq!(model.regular.load(Ordering::Relaxed), expected_calls);
        assert_eq!(model.summaries.load(Ordering::Relaxed), 1);

        let conn = db::open(&data.join("harness.sqlite")).unwrap();
        let (notes, denials): (i64, i64) = conn.query_row(
            "SELECT count(*) FILTER (WHERE kind = 'assistant' AND body = 'Handoff'),
                    count(*) FILTER (WHERE kind = 'tool_result' AND body = 'tool call budget exhausted'
                        AND json_extract(meta_json, '$.status') = 'denied')
             FROM node",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        ).unwrap();
        assert_eq!((notes, denials), (1, denied));
    }
}

#[tokio::test]
async fn acp_shutdown_flushes_the_search_checkpoint_with_stdin_open() {
    use tokio::io::{BufReader, duplex, sink};
    use vf_harness::front::acp;

    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    let kernel = start(&data);
    kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    let (open_stdin, reader) = duplex(64);
    acp::serve_with_shutdown(kernel, BufReader::new(reader), sink(), async { 143 })
        .await
        .unwrap();
    assert!(data.join("search.idx").is_file());
    drop(open_stdin);
}
