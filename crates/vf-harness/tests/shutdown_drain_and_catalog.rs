use std::{
    future::pending,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use axum::{
    Json, Router, ServiceExt,
    body::Body,
    http::Request,
    routing::{get, post},
};
use futures_util::{FutureExt, StreamExt};
use rusqlite::params;
use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::{
    builtin::{self, guard::PermissionMode, llm::AdapterModel},
    ext::{
        BoxFuture, Contribution, Item, Origin, Registry, Tool, ToolCtx, ToolExtras, ToolOutput,
        ToolSpec,
        state::{StatePatch, StateSnapshot},
    },
    front::web::router,
    kernel::{
        Cursor, HostInjection, KernelConfig, Secret, SessionKernel, db,
        jobs::{BackendError, BackendImage, BackendJob, ImageAction, ImageBackend},
        model::{Delta, FinishReason, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq},
    },
};
use vf_harness_proto::{
    events::{ContentPart, KernelCommand, RunPhase, ServerEvent, TeamPreset},
    jobs::{BackendTaskSpec, IMAGE_JOBS_PATH},
    tree::{ExecClass, NodeKind, OpId, ReceiptQuery, SessionAddr},
};

const IMAGE_TOOL: &str = "generate_image";
const IMAGE_BYTES: &[u8] = b"fixture image";

#[derive(Clone, Default)]
struct FixtureModel {
    model_entered: Arc<Notify>,
    image_checked: Arc<Notify>,
    image_cancelled: Arc<Notify>,
    harvest: bool,
    image_finished: Arc<AtomicBool>,
    allow_asset: Arc<Notify>,
}

impl Model for FixtureModel {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            if self.harvest {
                return Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "image-call".into(),
                        name: IMAGE_TOOL.into(),
                        args: json!({}),
                        thought: None,
                    }],
                    ..ModelTurn::default()
                });
            }
            self.model_entered.notify_one();
            pending().await
        })
    }

    fn image_backend(&self) -> Option<Box<dyn ImageBackend + '_>> {
        Some(Box::new(self.clone()))
    }
}

impl ImageBackend for FixtureModel {
    fn endpoint(&self) -> &str {
        "image-fixture"
    }

    fn job<'a>(
        &'a self,
        action: ImageAction<'a>,
    ) -> BoxFuture<'a, Result<BackendJob, BackendError>> {
        Box::pin(async move {
            let status = match action {
                ImageAction::Submit(_) if self.harvest => "queued",
                ImageAction::Check("job-fixture")
                    if self.image_finished.load(Ordering::Relaxed) =>
                {
                    "completed"
                }
                ImageAction::Check("job-fixture") => {
                    self.image_checked.notify_one();
                    return pending().await;
                }
                ImageAction::Cancel("job-fixture") => {
                    self.image_cancelled.notify_one();
                    if self.harvest {
                        self.image_finished.store(true, Ordering::Relaxed);
                        "completed"
                    } else {
                        "cancelled"
                    }
                }
                _ => panic!("unexpected image action"),
            };
            Ok(BackendJob {
                id: "job-fixture".into(),
                status: status.into(),
                progress: None,
                asset_id: (status == "completed").then(|| "asset-fixture".into()),
                result: (status == "completed").then(|| json!({"seed": 7})),
                error: None,
            })
        })
    }

    fn asset<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<BackendImage, BackendError>> {
        assert!(self.harvest);
        assert_eq!(id, "asset-fixture");
        Box::pin(async {
            self.allow_asset.notified().await;
            Ok(BackendImage {
                mime: "image/png".into(),
                bytes: IMAGE_BYTES.to_vec(),
            })
        })
    }
}

struct FixtureImageTool(ToolSpec);

impl Tool for FixtureImageTool {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::ok("image requested") })
    }

    fn call_with_extras<'a>(
        &'a self,
        _: Value,
        _: &'a ToolCtx,
        _: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)> {
        Box::pin(async {
            let extra = ToolExtras {
                backend_task: Some(BackendTaskSpec::VfImage {
                    idempotency_key: "fixture-image".into(),
                    endpoint_path: IMAGE_JOBS_PATH.into(),
                    items: vec![vf_harness_proto::jobs::VfImageItem {
                        label: None, request: json!({"prompt": "image fixture"}), input_blob: None, provenance: Value::Null, display: None,
                    }],
                    summary_header: None,
                }),
                ..ToolExtras::default()
            };
            (
                ToolOutput::ok("image requested"),
                StatePatch::default(),
                extra,
            )
        })
    }
}

struct Fixture {
    root: tempfile::TempDir,
    workspace: std::path::PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        Self { root, workspace }
    }

    fn start(&self, model: Arc<dyn Model>) -> SessionKernel {
        self.start_with_tools(model, Vec::new())
    }

    fn start_with_tools(&self, model: Arc<dyn Model>, tools: Vec<Contribution>) -> SessionKernel {
        SessionKernel::start(KernelConfig {
            data_dir: self.root.path().join("data"),
            registry: Arc::new(Registry::new(tools)),
            model,
            streams: None,
            log_poll: None,
        })
        .unwrap()
    }

    async fn open(&self, kernel: &SessionKernel) -> SessionAddr {
        kernel
            .open(self.workspace.clone(), HostInjection::default())
            .await
            .unwrap()
    }

    fn db(&self) -> rusqlite::Connection {
        db::open(&self.root.path().join("data/harness.sqlite")).unwrap()
    }
}

fn prompt(addr: &SessionAddr) -> KernelCommand {
    KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId("fixture-prompt".into()),
        content: vec![ContentPart::Text {
            text: "Hello".into(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }
}

async fn request<S>(mut app: S, method: &str, path: &str, body: Body) -> axum::response::Response
where
    S: ServiceExt<
            Request<Body>,
            Response = axum::response::Response,
            Error = std::convert::Infallible,
        >,
{
    app.call(
        Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json")
            .body(body)
            .unwrap(),
    )
    .await
    .unwrap()
}

#[tokio::test(start_paused = true)]
async fn shutdown_ends_each_open_sse_body_on_its_next_poll() {
    let fixture = Fixture::new();
    let kernel = fixture.start(Arc::new(FixtureModel::default()));
    let addr = fixture.open(&kernel).await;
    let team = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("fixture-team".into()),
            workspace: fixture.workspace.display().to_string(),
            preset: TeamPreset::ReadOnly,
            brief: "Check the fixtures".into(),
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap()
        .result
        .unwrap()["team"]
        .as_i64()
        .unwrap();
    let branch = format!("/v1/sessions/{}/branches/{}", addr.session, addr.branch);
    let app = router(kernel.clone());
    let mut bodies = Vec::new();
    for (method, path, body) in [
        ("GET", format!("{branch}/events"), Body::empty()),
        ("GET", format!("/v1/teams/{team}/events"), Body::empty()),
        (
            "POST",
            format!("{branch}/btw"),
            Body::from(r#"{"question":"Can you clarify?"}"#),
        ),
    ] {
        let response = request(app.clone(), method, &path, body).await;
        assert_eq!(response.status(), 200, "{path}");
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        bodies.push(response.into_body().into_data_stream());
    }
    assert!(
        bodies[2]
            .next()
            .await
            .unwrap()
            .unwrap()
            .starts_with(b"data:")
    );
    assert!(bodies[2].next().now_or_never().is_none());
    tokio::join!(kernel.shutdown(), async {
        for stream in &mut bodies {
            assert!(matches!(stream.next().now_or_never(), Some(None)));
        }
    });
}

fn seed_image_task(conn: &mut rusqlite::Connection, addr: &SessionAddr) {
    db::write_tx(conn, |tx| {
        let session: i64 =
            tx.query_row("SELECT id FROM session WHERE uid = ?1", [&addr.session], |row| row.get(0))?;
        tx.execute(
            "INSERT INTO node(session_id,kind,call_id,meta_json,created_ms)
             VALUES (?1,'tool_call','image-call','{\"tool\":\"generate_image\"}',1)",
            [session],
        )?;
        let call = tx.last_insert_rowid();
        tx.execute(
            "UPDATE branch SET head_node_id = ?3 WHERE session_id = ?1 AND id = ?2",
            params![session, addr.branch, call],
        )?;
        tx.execute(
            "INSERT INTO run(session_id,branch_id,owner,epoch,tail_node_id,status,updated_ms,lock_protocol)
             VALUES (?1,?2,'previous-owner',1,?3,'interrupted',1,?4)",
            params![session, addr.branch, call, db::WRITE_LOCK_PROTOCOL],
        )?;
        let run = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO exec(call_node_id,run_id,class,state,lock_protocol)
             VALUES (?1,?2,'plugin','unknown',?3)",
            params![call, run, db::WRITE_LOCK_PROTOCOL],
        )?;
        tx.execute(
            "INSERT INTO backend_task VALUES (?1,?2,'previous-owner','image','image-fixture','{}','job-fixture',0,1)",
            params![call, run],
        )?;
        Ok(())
    })
    .unwrap();
}

#[tokio::test(start_paused = true)]
async fn shutdown_interrupts_owned_runs_and_drains_an_in_flight_image_task() {
    let fixture = Fixture::new();
    let model = FixtureModel::default();
    let initial = fixture.start(Arc::new(model.clone()));
    let image = fixture.open(&initial).await;
    let addr = fixture.open(&initial).await;
    drop(initial);
    seed_image_task(&mut fixture.db(), &image);

    let kernel = fixture.start(Arc::new(model.clone()));
    let run = kernel.dispatch(prompt(&addr)).await.unwrap().run.unwrap();
    let peer_model = FixtureModel::default();
    let peer = fixture.start(Arc::new(peer_model.clone()));
    let peer_addr = fixture.open(&peer).await;
    let peer_run = peer
        .dispatch(prompt(&peer_addr))
        .await
        .unwrap()
        .run
        .unwrap();
    tokio::join!(
        model.model_entered.notified(),
        model.image_checked.notified(),
        peer_model.model_entered.notified(),
    );
    let clone = kernel.clone();
    tokio::join!(kernel.shutdown(), clone.shutdown());

    // Shutdown waits for the image worker to acknowledge cancellation and record the receipt.
    assert!(model.image_cancelled.notified().now_or_never().is_some());
    let conn = fixture.db();
    let (status, image_tasks): (String, i64) = conn
        .query_row(
            "SELECT status, (SELECT count(*) FROM backend_task) FROM run WHERE id = ?1",
            [run],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!((status.as_str(), image_tasks), ("interrupted", 0));
    let cancel_receipt: String = conn
        .query_row(
            "SELECT body FROM node WHERE kind = 'tool_result'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(cancel_receipt, "image task cancelled");
    let peer_status: String = conn
        .query_row("SELECT status FROM run WHERE id = ?1", [peer_run], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(peer_status, "running");
    peer.shutdown().await;
    let error = kernel.dispatch(prompt(&addr)).await.unwrap_err();
    assert_eq!(error.code(), "shutting_down");
}

#[tokio::test(start_paused = true)]
async fn shutdown_commits_a_completed_image_from_an_active_run() {
    let fixture = Fixture::new();
    let model = FixtureModel {
        harvest: true,
        ..FixtureModel::default()
    };
    let mut tools = builtin::core_contributions_with_memory(PermissionMode::FullAccess, false);
    tools.push(Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "image".into(),
        order: 0,
        item: Item::Tool(Arc::new(FixtureImageTool(ToolSpec {
            name: IMAGE_TOOL.into(),
            description: "Generate a fixture image".into(),
            parameters: json!({"type": "object"}),
            class: ExecClass::Plugin,
        }))),
    });
    let kernel = fixture.start_with_tools(Arc::new(model.clone()), tools);
    let addr = fixture.open(&kernel).await;
    // The shutting down kernel closes its streams before the interruption commits.
    let observer = fixture.start(Arc::new(FixtureModel::default()));
    let mut events = observer.subscribe(&addr, Cursor::Live).unwrap();
    let run = kernel.dispatch(prompt(&addr)).await.unwrap().run.unwrap();
    model.image_checked.notified().await;
    tokio::join!(kernel.shutdown(), async {
        loop {
            let event = events.next().await.expect("run event stream closed");
            if matches!(event.ev, ServerEvent::RunState { run_id, phase: RunPhase::Interrupted, .. } if run_id == run)
            {
                model.allow_asset.notify_one();
                break;
            }
        }
    });

    observer.shutdown().await;
    assert!(model.image_cancelled.notified().now_or_never().is_some());
    let (status, tasks): (String, i64) = fixture
        .db()
        .query_row(
            "SELECT status, (SELECT count(*) FROM backend_task) FROM run WHERE id = ?1",
            [run],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!((status.as_str(), tasks), ("interrupted", 0));

    let receipts = kernel
        .plugin_receipts(
            "image",
            &ReceiptQuery {
                before_ms: None, before_task_id: None, include_global: false,
                before_node_id: None,
                tool_name: Some(IMAGE_TOOL.into()),
                status: None,
                pinned_only: false, with_attachments: false,
                limit: 10,
                session_uid: None,
            },
        )
        .unwrap();
    let [receipt] = receipts.as_slice() else {
        panic!("expected one image receipt: {receipts:?}")
    };
    assert_eq!(receipt.status, "done");
    let [image] = receipt.attachments.as_slice() else {
        panic!("expected one image attachment")
    };
    assert_eq!(image.meta, Some(json!({"ordinal":1,"result":{"seed":7},"provenance":null})));
    assert_eq!(
        kernel.blobs().get(&image.blob_hash).unwrap().unwrap().0,
        IMAGE_BYTES
    );

    let snapshot = kernel.snapshot(&addr).unwrap();
    let head = snapshot.nodes.last().unwrap();
    assert_eq!(snapshot.head, Some(head.id));
    assert_eq!(head.kind, NodeKind::ToolResult);
    assert_eq!(head.call_node_id, Some(receipt.call_node_id));
    assert_eq!(head.blobs[0].content_hash, image.blob_hash);
}

#[cfg(unix)]
#[tokio::test(start_paused = true)]
async fn orphan_recovery_leaves_a_live_group_with_a_different_start_identity_alone() {
    use std::process::Stdio;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let fixture = Fixture::new();
    let mut child = tokio::process::Command::new("/bin/sh")
        .env("VESPERFORGE_HOME", fixture.root.path())
        .args([
            "-c",
            "printf 'ready\\n'; read -r line; printf '%s\\n' \"$line\"",
        ])
        .process_group(0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let pgid = child.id().unwrap();
    assert!(pgid > 1);
    let mut output = BufReader::new(child.stdout.take().unwrap()).lines();
    assert_eq!(output.next_line().await.unwrap().as_deref(), Some("ready"));

    let model = Arc::new(FixtureModel::default());
    let initial = fixture.start(model.clone());
    let addr = fixture.open(&initial).await;
    drop(initial);
    let conn = fixture.db();
    conn.execute(
        "INSERT INTO background_job(job_id,session_id,branch_id,call_node_id,owner,command,status,started_ms,pgid,proc_start_id)
         SELECT 'job-fixture',id,'main',0,'previous-owner','fixture','running',1,?2,'earlier-process' FROM session WHERE uid=?1",
        params![addr.session, pgid],
    )
    .unwrap();
    let restarted = fixture.start(model);
    let status: String = conn
        .query_row("SELECT status FROM background_job", [], |row| row.get(0))
        .unwrap();
    assert_eq!(status, "lost");
    let mut input = child.stdin.take().unwrap();
    input.write_all(b"alive\n").await.unwrap();
    assert_eq!(output.next_line().await.unwrap().as_deref(), Some("alive"));
    assert!(child.wait().await.unwrap().success());
    restarted.shutdown().await;
}

async fn spawn(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    (
        base,
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() }),
    )
}

const LENGTH_REPLY: &str = concat!(
    "data: {\"id\":\"fixture\",\"model\":\"chat-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Partial answer\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"fixture\",\"model\":\"chat-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
    "data: [DONE]\n\n",
);

// Real loopback HTTP with no timer of its own. On the paused clock an idle wait for a socket jumps
// straight to the model list read timeout, so this test keeps the real clock.
#[tokio::test]
async fn dynamic_catalog_excludes_non_chat_models_and_persists_length_from_the_provider() {
    let (base, upstream) = spawn(
        Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({"data":[
                        {"id":"metadata-only","capabilities":{"chat":false}},
                        {"id":"image-model","kind":"image","capabilities":{"chat":true}},
                        {"id":"upscale-model","kind":"upscale"},
                        {"id":"chat-model","capabilities":{"chat":true}},
                        {"id":"legacy-model"},
                    ]}))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|Json(body): Json<Value>| async move {
                    assert_eq!(body["model"], "chat-model");
                    ([("content-type", "text/event-stream")], LENGTH_REPLY)
                }),
            ),
    )
    .await;
    let fixture = Fixture::new();
    let adapter = AdapterModel::new(
        AdapterModel::protocol("chat").unwrap(),
        base,
        Vec::new(),
        Secret::new(String::new()),
        reqwest::Client::new(),
    )
    .unwrap();
    let kernel = fixture.start(Arc::new(adapter));
    let addr = fixture.open(&kernel).await;
    let response = request(router(kernel.clone()), "GET", "/v1/models", Body::empty()).await;
    assert_eq!(response.status(), 200);
    let models: Value = serde_json::from_slice(
        &axum::body::to_bytes(response.into_body(), 8_192)
            .await
            .unwrap(),
    )
    .unwrap();
    let ids: Vec<_> = models["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["chat-model", "legacy-model"]);

    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let run = kernel.dispatch(prompt(&addr)).await.unwrap().run.unwrap();
    loop {
        let env = events.next().await.expect("run event stream closed");
        if let ServerEvent::RunState { run_id, phase, .. } = env.ev
            && run_id == run
            && phase != RunPhase::Running
        {
            assert_eq!(phase, RunPhase::Done, "{:?}", kernel.snapshot(&addr).unwrap().run);
            break;
        }
    }

    let snapshot = kernel.snapshot(&addr).unwrap();
    let assistant = snapshot
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::Assistant)
        .unwrap();
    assert_eq!(assistant.body, "Partial answer");
    assert_eq!(
        assistant.meta.as_ref().unwrap()["finish_reason"],
        json!(FinishReason::Length)
    );
    kernel.shutdown().await;
    upstream.abort();
}

struct ReasoningOnlyModel {
    finish_reason: FinishReason,
}

impl Model for ReasoningOnlyModel {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        let finish_reason = self.finish_reason;
        Box::pin(async move {
            sink(Delta::Reasoning("long plan thought".to_owned()));
            Ok(ModelTurn {
                reasoning: "long plan thought".to_owned(),
                finish_reason,
                ..ModelTurn::default()
            })
        })
    }
}

#[tokio::test(start_paused = true)]
async fn reasoning_only_finish_emits_empty_assistant_with_finish_reason() {
    for finish_reason in [
        FinishReason::Stop,
        FinishReason::Length,
        FinishReason::ContentFilter,
        FinishReason::Unknown,
    ] {
        let fixture = Fixture::new();
        let kernel = fixture.start(Arc::new(ReasoningOnlyModel { finish_reason }));
        let addr = fixture.open(&kernel).await;
        let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        let run = kernel.dispatch(prompt(&addr)).await.unwrap().run.unwrap();
        let mut committed = Vec::new();
        loop {
            let env = events.next().await.expect("run event stream closed");
            match env.ev {
                ServerEvent::NodeCommitted { node, .. } => committed.push(node),
                ServerEvent::RunState { run_id, phase, .. }
                    if run_id == run && phase != RunPhase::Running =>
                {
                    assert_eq!(phase, RunPhase::Done, "{:?}", kernel.snapshot(&addr).unwrap().run);
                    break;
                }
                _ => {}
            }
        }
        let reasoning = committed
            .iter()
            .find(|node| node.kind == NodeKind::Reasoning)
            .expect("reasoning node must be committed");
        let assistant = committed
            .iter()
            .find(|node| node.kind == NodeKind::Assistant)
            .expect("assistant node must be committed for reasoning-only finish");
        assert_eq!(reasoning.body, "long plan thought");
        assert_eq!(assistant.body, "");
        assert_eq!(assistant.gen_id, reasoning.gen_id);
        assert_eq!(
            assistant.meta.as_ref().unwrap()["finish_reason"],
            json!(finish_reason)
        );
        kernel.shutdown().await;
    }
}
