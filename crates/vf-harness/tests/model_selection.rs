//! Model and effort selection from the web command, shared with the ACP host.

use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::router;
use vf_harness::kernel::model::{
    Delta, Effort, Message, Model, ModelCatalog, ModelError, ModelRequest, ModelSelection,
    ModelTurn,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

/// A catalog of `fixture-a`, which encodes `low` and `high`, and `fixture-b`, which encodes none.
struct Catalog {
    catalog: ModelCatalog,
    seen: Mutex<Vec<Option<ModelSelection>>>,
    hold: Notify,
}

impl Model for Catalog {
    fn family(&self) -> &str {
        "fixture"
    }

    fn catalog(&self) -> Option<&ModelCatalog> {
        Some(&self.catalog)
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            if matches!(request.messages.last(), Some(Message::User { text, .. }) if text == "hold")
            {
                self.hold.notified().await;
            }
            // A handoff request asks for a note with every section. It is no turn of the task.
            if matches!(request.messages.last(), Some(Message::User { text, .. }) if text.contains("## Do not redo"))
            {
                return Ok(ModelTurn {
                    text: vf_harness::kernel::handoff::SECTIONS
                        .iter()
                        .map(|title| format!("## {title}\nNone\n"))
                        .collect(),
                    ..ModelTurn::default()
                });
            }
            self.seen.lock().unwrap().push(request.selection);
            Ok(ModelTurn {
                text: "answer".into(),
                ..ModelTurn::default()
            })
        })
    }
}

struct Fixture {
    data: tempfile::TempDir,
    model: Arc<Catalog>,
    kernel: SessionKernel,
    addr: SessionAddr,
    events: EventStream,
    ops: usize,
}

fn selection(model: &str, effort: Effort) -> ModelSelection {
    ModelSelection {
        model: model.into(),
        effort,
    }
}

impl Fixture {
    async fn new() -> Self {
        let data = tempfile::tempdir().unwrap();
        let catalog = ModelCatalog::new(vec!["fixture-a".into(), "fixture-b".into()], |id| {
            if id == "fixture-a" {
                vec![Effort::Low, Effort::High]
            } else {
                Vec::new()
            }
        })
        .unwrap();
        let model = Arc::new(Catalog {
            catalog,
            seen: Mutex::default(),
            hold: Notify::new(),
        });
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().join("data"),
            model: model.clone(),
            registry: Arc::new(Registry::new(builtin::core_contributions(
                PermissionMode::Ask,
            ))),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let root = data.path().join("workspace");
        std::fs::create_dir_all(&root).unwrap();
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        Self {
            data,
            model,
            kernel,
            addr,
            events,
            ops: 0,
        }
    }

    fn op(&mut self) -> OpId {
        self.ops += 1;
        OpId(format!("op-{}", self.ops))
    }

    fn head(&self, addr: &SessionAddr) -> Option<i64> {
        self.kernel.snapshot(addr).unwrap().head
    }

    fn select(
        &mut self,
        addr: &SessionAddr,
        expected_head: Option<i64>,
        model: &str,
        effort: Option<&str>,
    ) -> KernelCommand {
        KernelCommand::SelectModel {
            addr: addr.clone(),
            op: self.op(),
            expected_head,
            model: model.into(),
            effort: effort.map(str::to_owned),
        }
    }

    async fn refused(&mut self, command: KernelCommand) -> &'static str {
        self.kernel.dispatch(command).await.unwrap_err().code()
    }

    async fn prompt(&mut self, text: &str) {
        let command = KernelCommand::Prompt {
            addr: self.addr.clone(),
            op: self.op(),
            content: vec![ContentPart::Text { text: text.into() }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        };
        self.kernel.dispatch(command).await.unwrap();
    }

    async fn finish_run(&mut self) {
        loop {
            let event = self.events.next().await.expect("event stream closed");
            match event.ev {
                ServerEvent::RunState { phase, .. } if phase != RunPhase::Running => {
                    assert_eq!(phase, RunPhase::Done);
                    return;
                }
                ServerEvent::Error { .. } => panic!("model run failed: {:?}", event.ev),
                _ => {}
            }
        }
    }

    fn selected(&self, addr: &SessionAddr) -> Option<ModelSelection> {
        self.kernel.snapshot(addr).unwrap().selection
    }
}

#[tokio::test]
async fn web_selection_survives_fork_and_compact() {
    let mut f = Fixture::new().await;
    let addr = f.addr.clone();
    let snapshot = f.kernel.snapshot(&addr).unwrap();
    let models: Vec<_> = snapshot
        .models
        .iter()
        .map(|option| (option.id.as_str(), option.efforts.clone()))
        .collect();
    assert_eq!(
        models,
        [
            ("fixture-a", vec![Effort::Low, Effort::High]),
            ("fixture-b", Vec::new())
        ]
    );
    assert_eq!(
        snapshot.selection,
        Some(selection("fixture-a", Effort::Auto))
    );

    // The web command reaches the kernel through the HTTP front end like any other command.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = router(f.kernel.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let command = f.select(&addr, None, "fixture-a", Some("high"));
    let response = reqwest::Client::new()
        .post(format!("{base}/v1/commands"))
        .header("content-type", "application/json")
        .body(serde_json::to_string(&command).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let ack: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    let chosen = f.head(&addr);
    assert_eq!(ack["node"], json!(chosen));
    assert_eq!(
        f.selected(&addr),
        Some(selection("fixture-a", Effort::High))
    );
    let snapshot: Value = serde_json::to_value(f.kernel.snapshot(&addr).unwrap()).unwrap();
    assert_eq!(
        snapshot["selection"],
        json!({"model": "fixture-a", "effort": "high"})
    );
    assert_eq!(
        snapshot["models"][0],
        json!({"id": "fixture-a", "efforts": ["low", "high"]})
    );
    // A retry of the same operation adds nothing.
    let retry = f.kernel.dispatch(command).await.unwrap();
    assert!(retry.duplicate);
    assert_eq!(f.head(&addr), chosen);

    // A view that read the branch before the change cannot change it.
    let stale = f.select(&addr, None, "fixture-b", None);
    assert_eq!(f.refused(stale).await, "stale");
    for (model, effort) in [
        ("missing", None),
        ("fixture-a", Some("max")),
        ("fixture-a", Some("loud")),
    ] {
        let command = f.select(&addr, chosen, model, effort);
        assert_eq!(f.refused(command).await, "invalid", "{model} {effort:?}");
    }
    assert_eq!(f.head(&addr), chosen);

    f.prompt("first question").await;
    f.finish_run().await;
    let answered = f.head(&addr);

    // A model change without an effort resets it, and that model encodes no named effort.
    let command = f.select(&addr, answered, "fixture-b", None);
    f.kernel.dispatch(command).await.unwrap();
    assert_eq!(
        f.selected(&addr),
        Some(selection("fixture-b", Effort::Auto))
    );
    let head = f.head(&addr);
    let command = f.select(&addr, head, "fixture-b", Some("high"));
    assert_eq!(f.refused(command).await, "invalid");
    // The current selection adds no history.
    let command = f.select(&addr, head, "fixture-b", None);
    f.kernel.dispatch(command).await.unwrap();
    assert_eq!(f.head(&addr), head);

    // A fork before the change keeps the earlier selection.
    let fork = KernelCommand::Fork {
        addr: addr.clone(),
        op: f.op(),
        at: answered.unwrap(),
        name: "earlier".into(),
    };
    let forked = SessionAddr {
        session: addr.session.clone(),
        branch: f.kernel.dispatch(fork).await.unwrap().branch.unwrap(),
    };
    assert_eq!(
        f.selected(&forked),
        Some(selection("fixture-a", Effort::High))
    );

    // A compaction leaves the selection on the path, and the next run uses it.
    let compact = KernelCommand::Compact {
        addr: addr.clone(),
        op: f.op(),
    };
    f.kernel.dispatch(compact).await.unwrap();
    let nodes = f.kernel.snapshot(&addr).unwrap().nodes;
    assert!(nodes.iter().any(|node| node.kind == NodeKind::Compaction));
    assert_eq!(
        f.selected(&addr),
        Some(selection("fixture-b", Effort::Auto))
    );
    f.prompt("after compaction").await;
    f.finish_run().await;
    let seen = f.model.seen.lock().unwrap().clone();
    assert_eq!(
        seen,
        [
            Some(selection("fixture-a", Effort::High)),
            Some(selection("fixture-b", Effort::Auto))
        ]
    );
}

#[tokio::test]
async fn selection_waits_for_an_idle_branch_and_skips_team_members() {
    let mut f = Fixture::new().await;
    let addr = f.addr.clone();
    f.prompt("hold").await;
    let head = f.head(&addr);
    let command = f.select(&addr, head, "fixture-b", None);
    assert_eq!(f.refused(command).await, "busy");
    f.model.hold.notify_one();
    f.finish_run().await;
    assert_eq!(
        f.selected(&addr),
        Some(selection("fixture-a", Effort::Auto))
    );

    // An idle active team member can switch models on main and emits member_model,
    // while an exited member still rejects SelectModel with member_session.
    let mut conn = db::open(&f.data.path().join("data/harness.sqlite")).unwrap();
    let session: i64 = conn
        .query_row(
            "SELECT id FROM session WHERE uid = ?1",
            [&addr.session],
            |row| row.get(0),
        )
        .unwrap();
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [session],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1)",
            [session],
        )?;
        Ok(())
    })
    .unwrap();
    let head = f.head(&addr);
    let command = f.select(&addr, head, "fixture-b", None);
    f.kernel.dispatch(command).await.unwrap();
    assert_eq!(f.selected(&addr), Some(selection("fixture-b", Effort::Auto)));
    let model_logged: bool = conn
        .query_row(
            "SELECT EXISTS (SELECT 1 FROM change_log WHERE session_id = ?1 AND json_extract(payload_json, '$.ev.value.status') = 'member_model')",
            [session],
            |row| row.get(0),
        )
        .unwrap();
    assert!(model_logged);

    db::write_tx(&mut conn, |tx| {
        tx.execute("UPDATE member SET status = 'exited' WHERE session_id = ?1", [session])?;
        Ok(())
    })
    .unwrap();
    let head = f.head(&addr);
    let command = f.select(&addr, head, "fixture-a", None);
    assert_eq!(f.refused(command).await, "member_session");
    assert_eq!(f.head(&addr), head);
}
