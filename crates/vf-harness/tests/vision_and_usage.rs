//! User images, prompt cache markers, token accounting and host prompt retention, from the
//! blob store through the projector to each wire protocol.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use rusqlite::params;
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};
use vf_harness::builtin::llm::AdapterModel;
use vf_harness::ext::{
    BoxFuture, Contribution, Item, Origin, Registry, Tool, ToolCtx, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, ImagePart, Message, Model, ModelCatalog, ModelError, ModelRequest, ModelTurn,
    ModelWindows, Usage,
};
use vf_harness::kernel::{
    Cursor, EventStream, HostInjection, KernelConfig, Secret, SessionKernel, WindowSource, db,
};
use vf_harness_proto::events::{ContentPart, Envelope, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{ExecClass, OpId, SessionAddr};

/// PNG signature bytes and their base64 form.
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
const PNG_BASE64: &str = "iVBORw0KGgo=";
/// JPEG start of image bytes.
const JPEG: &[u8] = b"\xff\xd8\xff\xe0";

/// Records every request and answers `ok` with fixed token counts.
#[derive(Default)]
struct Recorder {
    seen: Mutex<Vec<ModelRequest>>,
}

impl Model for Recorder {
    fn family(&self) -> &str {
        "recorder"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            self.seen.lock().unwrap().push(req);
            Ok(ModelTurn {
                provider: "recorder".to_owned(),
                protocol: "recorder".to_owned(),
                model: "m".to_owned(),
                text: "ok".to_owned(),
                usage: Usage {
                    input: Some(3),
                    output: Some(7),
                    cache_read: Some(20),
                    cache_write: Some(10),
                    reasoning: Some(2),
                    ..Usage::default()
                },
                ..ModelTurn::default()
            })
        })
    }
}

fn start(dir: &Path) -> (SessionKernel, Arc<Recorder>) {
    let model = Arc::new(Recorder::default());
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.join("data"),
        model: model.clone(),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    (kernel, model)
}

fn prompt(addr: &SessionAddr, op: &str, content: Vec<ContentPart>) -> KernelCommand {
    KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId(op.to_owned()),
        content,
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }
}

fn text(t: &str) -> ContentPart {
    ContentPart::Text { text: t.to_owned() }
}

async fn until(stream: &mut EventStream, pred: impl Fn(&Envelope) -> bool) -> Envelope {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = stream.next().await.expect("event stream closed");
            if pred(&env) {
                return env;
            }
        }
    })
    .await
    .expect("event did not arrive")
}

fn is_done(env: &Envelope) -> bool {
    matches!(&env.ev, ServerEvent::RunState { phase, .. } if *phase == RunPhase::Done)
}

fn image(mime: &str, bytes: &[u8]) -> ImagePart {
    ImagePart {
        mime: mime.to_owned(),
        data: Arc::from(bytes),
    }
}

fn user(text: &str, images: Vec<ImagePart>) -> Message {
    Message::User {
        text: text.to_owned(),
        steered: false,
        images,
    }
}

/// Appends a compaction node to `main` and moves the head onto it.
fn compact(dir: &Path, addr: &SessionAddr) {
    let conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    let (session, head, rev): (i64, i64, i64) = conn
        .query_row(
            "SELECT s.id, b.head_node_id, b.rev FROM session s JOIN branch b ON b.session_id = s.id
             WHERE s.uid = ?1 AND b.id = ?2",
            params![addr.session, addr.branch],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap();
    conn.execute(
        "INSERT INTO node (session_id, parent_id, kind, body, created_ms) VALUES (?1, ?2, 'compaction', 'a summary', 0)",
        params![session, head],
    )
    .unwrap();
    conn.execute(
        "UPDATE branch SET head_node_id = ?1, rev = ?2 WHERE session_id = ?3 AND id = ?4",
        params![conn.last_insert_rowid(), rev + 1, session, addr.branch],
    )
    .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stored_images_reach_the_model_until_a_compaction_and_usage_counts_cache_writes() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, model) = start(dir.path());
    let ws = dir.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let addr = kernel
        .open(ws, HostInjection::default())
        .await
        .unwrap();
    let png = kernel.blobs().put(PNG, "image/png").unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    kernel
        .dispatch(prompt(
            &addr,
            "p1",
            vec![
                text("look"),
                ContentPart::Blob {
                    hash: png.clone(),
                    mime: "image/png".to_owned(),
                },
            ],
        ))
        .await
        .unwrap();
    let usage = until(&mut events, |e| {
        matches!(e.ev, ServerEvent::UsageUpdated { .. })
    })
    .await;
    assert!(matches!(
        usage.ev,
        ServerEvent::UsageUpdated { used: 40, .. }
    ));
    until(&mut events, is_done).await;
    {
        let seen = model.seen.lock().unwrap();
        assert_eq!(seen[0].cache_key.as_deref(), Some(addr.session.as_str()));
        assert_eq!(
            seen[0].messages,
            vec![user("look", vec![image("image/png", PNG)])]
        );
    }
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let stored: (i64, i64, i64, i64) = conn
        .query_row(
            "SELECT tokens_in, tokens_out, cache_read, cache_write FROM generation ORDER BY id DESC LIMIT 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    assert_eq!(stored, (3, 7, 20, 10));

    // The same image again after a compaction: only the new user node carries it.
    compact(dir.path(), &addr);
    let jpeg = kernel.blobs().put(JPEG, "image/jpeg").unwrap();
    kernel
        .dispatch(prompt(
            &addr,
            "p2",
            vec![
                text("again"),
                ContentPart::Blob {
                    hash: png,
                    mime: "image/png".to_owned(),
                },
                ContentPart::Blob {
                    hash: jpeg,
                    mime: "image/jpeg".to_owned(),
                },
            ],
        ))
        .await
        .unwrap();
    until(&mut events, is_done).await;
    let seen = model.seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    let users: Vec<&Message> = seen[1]
        .messages
        .iter()
        .filter(|m| matches!(m, Message::User { .. }))
        .collect();
    assert_eq!(
        users,
        vec![
            &user("look", Vec::new()),
            &user("a summary", Vec::new()),
            &user(
                "again",
                vec![image("image/png", PNG), image("image/jpeg", JPEG)]
            ),
        ],
        "an image before the compaction is not sent again"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn attach_without_a_system_prompt_keeps_the_branch_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, model) = start(dir.path());
    let host = |prompt: Option<&str>| HostInjection {
        caller_env: None,
        system_prompt: prompt.map(str::to_owned),
        contributions: Vec::new(),
    };
    let ws = dir.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let addr = kernel
        .open(ws, host(Some("Be terse.")))
        .await
        .unwrap();
    let configs = || {
        let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
        conn.query_row(
            "SELECT COUNT(*) FROM node WHERE kind = 'config'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap()
    };
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let system = |text: &str| Message::System {
        text: text.to_owned(),
    };

    kernel.attach(&addr, host(None)).await.unwrap();
    assert_eq!(
        configs(),
        1,
        "an unchanged injection records no config node"
    );
    assert_eq!(
        first_message(&kernel, &addr, &mut events, &model, "p1").await,
        system("Be terse.")
    );

    kernel.attach(&addr, host(Some("Be kind."))).await.unwrap();
    assert_eq!(configs(), 2);
    assert_eq!(
        first_message(&kernel, &addr, &mut events, &model, "p2").await,
        system("Be kind.")
    );

    kernel.attach(&addr, host(None)).await.unwrap();
    kernel.attach(&addr, host(Some("Be kind."))).await.unwrap();
    assert_eq!(configs(), 2);
    assert_eq!(
        first_message(&kernel, &addr, &mut events, &model, "p3").await,
        system("Be kind.")
    );

    // A fork keeps the prompt of its fork point without a new attach.
    let head = kernel.snapshot(&addr).unwrap().nodes.last().unwrap().id;
    let ack = kernel
        .dispatch(KernelCommand::Fork {
            addr: addr.clone(),
            op: OpId("f1".to_owned()),
            at: head,
            name: "alt".to_owned(),
        })
        .await
        .unwrap();
    let fork = SessionAddr {
        session: addr.session.clone(),
        branch: ack.branch.unwrap(),
    };
    let mut fork_events = kernel.subscribe(&fork, Cursor::Live).unwrap();
    assert_eq!(
        first_message(&kernel, &fork, &mut fork_events, &model, "p4").await,
        system("Be kind.")
    );

    // A new process has no overlay: the prompt comes back from the config node.
    let (restarted, restarted_model) = start(dir.path());
    restarted.attach(&addr, host(None)).await.unwrap();
    assert_eq!(configs(), 2);
    let mut restarted_events = restarted.subscribe(&addr, Cursor::Live).unwrap();
    assert_eq!(
        first_message(
            &restarted,
            &addr,
            &mut restarted_events,
            &restarted_model,
            "p5"
        )
        .await,
        system("Be kind.")
    );
}

/// A host tool that never runs.
struct HostTool(ToolSpec);

impl Tool for HostTool {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::ok("") })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_live_peer_refreshes_only_the_persisted_host_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let (writer, _) = start(dir.path());
    let (peer, model) = start(dir.path());
    let host = |text: &str| HostInjection {
        system_prompt: Some(text.to_owned()),
        ..HostInjection::default()
    };
    let ws = dir.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let addr = writer
        .open(ws, host("Original prompt."))
        .await
        .unwrap();
    let peer_host = || HostInjection {
        caller_env: None,
        system_prompt: None,
        contributions: vec![
            Contribution {
                origin: Origin::Session,
                plugin_id: "host".to_owned(),
                order: 0,
                item: Item::Tool(Arc::new(HostTool(ToolSpec {
                    name: "mcp__client__peer".to_owned(),
                    description: "Peer tool".to_owned(),
                    parameters: json!({"type": "object"}),
                    class: ExecClass::Mcp,
                }))),
            },
            Contribution {
                origin: Origin::Session,
                plugin_id: "host".to_owned(),
                order: 1,
                item: Item::Section {
                    key: "peer.context".to_owned(),
                    text: "Local context.".to_owned(),
                },
            },
        ],
    };
    peer.attach(&addr, peer_host()).await.unwrap();
    let mut events = peer.subscribe(&addr, Cursor::Live).unwrap();
    let run = |text: &str| Message::System {
        text: text.to_owned(),
    };
    first_message(&peer, &addr, &mut events, &model, "before-update").await;
    writer.attach(&addr, host("New prompt.")).await.unwrap();
    first_message(&peer, &addr, &mut events, &model, "after-update").await;
    writer.attach(&addr, host("Newest prompt.")).await.unwrap();
    peer.attach(&addr, peer_host()).await.unwrap();
    first_message(&peer, &addr, &mut events, &model, "after-attach").await;

    let seen = model.seen.lock().unwrap();
    for (request, prompt) in seen
        .iter()
        .zip(["Original prompt.", "New prompt.", "Newest prompt."])
    {
        let system: Vec<_> = request
            .messages
            .iter()
            .filter(|m| matches!(m, Message::System { .. }))
            .cloned()
            .collect();
        assert_eq!(system.len(), 2);
        assert!(system.contains(&run(prompt)));
        assert!(system.contains(&run("Local context.")));
        assert!(
            request
                .tools
                .iter()
                .any(|tool| tool.name == "mcp__client__peer")
        );
    }
    assert_eq!(seen.len(), 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_empty_reattach_drops_the_tools_of_the_previous_host() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, model) = start(dir.path());
    let tool: Arc<dyn Tool> = Arc::new(HostTool(ToolSpec {
        name: "mcp__client__fs".to_owned(),
        description: "client fs".to_owned(),
        parameters: json!({ "type": "object" }),
        class: ExecClass::Mcp,
    }));
    let ws = dir.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let addr = kernel
        .open(
            ws,
            HostInjection {
                caller_env: None,
                system_prompt: None,
                contributions: vec![Contribution {
                    origin: Origin::Session,
                    plugin_id: "host".to_owned(),
                    order: 0,
                    item: Item::Tool(tool),
                }],
            },
        )
        .await
        .unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    first_message(&kernel, &addr, &mut events, &model, "p1").await;
    kernel
        .attach(&addr, HostInjection::default())
        .await
        .unwrap();
    first_message(&kernel, &addr, &mut events, &model, "p2").await;
    let seen = model.seen.lock().unwrap();
    let has_tool = |req: &ModelRequest| req.tools.iter().any(|t| t.name == "mcp__client__fs");
    assert!(has_tool(&seen[0]));
    assert!(!has_tool(&seen[1]));
}

/// Runs one `hi` prompt to completion and returns the first message the model saw.
async fn first_message(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    events: &mut EventStream,
    model: &Recorder,
    op: &str,
) -> Message {
    kernel
        .dispatch(prompt(addr, op, vec![text("hi")]))
        .await
        .unwrap();
    until(events, is_done).await;
    model.seen.lock().unwrap().last().unwrap().messages[0].clone()
}

/// One canned SSE answer per protocol. Every one reports 33 prompt tokens: 20 read from the
/// cache, 10 written to it where the protocol says so, and 7 output tokens.
fn canned(protocol: &str) -> &'static str {
    match protocol {
        "chat" => concat!(
            "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a dot\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":33,\"completion_tokens\":7,\"total_tokens\":40,\"prompt_tokens_details\":{\"cached_tokens\":20,\"cache_write_tokens\":10},\"completion_tokens_details\":{\"reasoning_tokens\":2}}}\n\n",
            "data: [DONE]\n\n",
        ),
        "responses" => concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"a dot\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":33,\"output_tokens\":7,\"total_tokens\":40,\"input_tokens_details\":{\"cached_tokens\":20},\"output_tokens_details\":{\"reasoning_tokens\":2}}}}\n\n",
        ),
        "anthropic" => concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"m\",\"usage\":{\"input_tokens\":3,\"cache_read_input_tokens\":20,\"cache_creation_input_tokens\":10,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"a dot\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":7}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        ),
        _ => {
            "data: {\"responseId\":\"g1\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"a dot\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":33,\"candidatesTokenCount\":7,\"thoughtsTokenCount\":2,\"cachedContentTokenCount\":20,\"totalTokenCount\":42}}\n\n"
        }
    }
}

#[derive(Clone)]
struct Wire {
    answer: &'static str,
    bodies: Arc<Mutex<Vec<Value>>>,
}

async fn answer(State(wire): State<Wire>, body: Bytes) -> impl IntoResponse {
    wire.bodies
        .lock()
        .unwrap()
        .push(serde_json::from_slice(&body).unwrap());
    ([(CONTENT_TYPE, "text/event-stream")], wire.answer)
}

#[tokio::test]
async fn usage_preserves_cached_input_once() {
    #[derive(Debug, PartialEq, Eq)]
    enum ProbeStage {
        Failed,
        Ready,
        Returning,
    }

    struct GatedWindows {
        adapter: AdapterModel,
        probe: mpsc::UnboundedSender<ProbeStage>,
        release: Notify,
    }

    impl Model for GatedWindows {
        fn family(&self) -> &str {
            self.adapter.family()
        }

        fn catalog(&self) -> Option<&ModelCatalog> {
            self.adapter.catalog()
        }

        fn model_windows(&self) -> BoxFuture<'_, Option<ModelWindows>> {
            Box::pin(async {
                let windows = self.adapter.model_windows().await;
                if windows.is_some() {
                    self.probe.send(ProbeStage::Ready).unwrap();
                    self.release.notified().await;
                    // This test runs on one thread. The worker stores the returned map before yielding.
                    self.probe.send(ProbeStage::Returning).unwrap();
                } else {
                    self.probe.send(ProbeStage::Failed).unwrap();
                }
                windows
            })
        }

        fn complete<'a>(
            &'a self,
            request: ModelRequest,
            sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            self.adapter.complete(request, sink)
        }
    }

    async fn next_probe(probes: &mut mpsc::UnboundedReceiver<ProbeStage>) -> ProbeStage {
        tokio::time::timeout(Duration::from_secs(30), probes.recv())
            .await
            .expect("window lookup did not report progress")
            .expect("window lookup closed")
    }

    const SPLIT_USAGE: &str = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":33}}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens_details\":{\"cached_tokens\":20}}}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens_details\":{\"cache_write_tokens\":10}}}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":7,\"completion_tokens_details\":{\"reasoning_tokens\":2}}}\n\n",
        "data: [DONE]\n\n",
    );
    const NO_CACHE_USAGE: &str = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":33,\"completion_tokens\":7}}\n\n",
        "data: [DONE]\n\n",
    );
    let app = Router::new()
        .route(
            "/v1/models",
            get(|State(first): State<Arc<AtomicBool>>| async move {
                if first.swap(false, Ordering::Relaxed) {
                    return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                }
                axum::Json(json!({"data": [
                    {"id": "fixture-a", "max_position_embeddings": 65_536},
                    {"id": "fixture-b", "max_position_embeddings": 131_072},
                    {"id": "fixture-unknown"},
                ]}))
                .into_response()
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|body: Bytes| async move {
                let request: Value = serde_json::from_slice(&body).unwrap();
                let sse = match request["model"].as_str() {
                    Some("fixture-a") => SPLIT_USAGE,
                    Some("fixture-b") => NO_CACHE_USAGE,
                    other => panic!("unexpected fixture model {other:?}"),
                };
                ([(CONTENT_TYPE, "text/event-stream")], sse)
            }),
        )
        .with_state(Arc::new(AtomicBool::new(true)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let adapter = AdapterModel::new(
        AdapterModel::protocol("chat").unwrap(),
        base_url,
        ["fixture-a", "fixture-b", "fixture-unknown"]
            .map(str::to_owned)
            .into(),
        Secret::new(String::new()),
        reqwest::Client::builder().no_proxy().build().unwrap(),
    )
    .unwrap();
    let (probe, mut probes) = mpsc::unbounded_channel();
    let model = Arc::new(GatedWindows {
        adapter,
        probe,
        release: Notify::new(),
    });
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: model.clone(),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(ws, HostInjection::default())
        .await
        .unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let select = |model: &str| KernelCommand::SelectModel {
        addr: addr.clone(),
        op: OpId(format!("select-{model}")),
        expected_head: kernel.snapshot(&addr).unwrap().head,
        model: model.to_owned(),
        effort: None,
    };

    assert_eq!(next_probe(&mut probes).await, ProbeStage::Failed);
    assert_eq!(next_probe(&mut probes).await, ProbeStage::Ready);
    // The recovered query stays pending until after the live event reaches the subscriber.
    kernel
        .dispatch(prompt(&addr, "no-window-yet", vec![text("count this")]))
        .await
        .unwrap();
    let event = until(&mut events, |env| {
        matches!(env.ev, ServerEvent::UsageUpdated { .. })
    })
    .await;
    assert!(matches!(
        event.ev,
        ServerEvent::UsageUpdated {
            used: 40,
            size: None,
            ..
        }
    ));
    let usage = kernel.snapshot(&addr).unwrap().usage.unwrap();
    assert_eq!(
        (usage.size, usage.window_source),
        (None, Some(WindowSource::Unknown))
    );
    until(&mut events, is_done).await;

    model.release.notify_one();
    assert_eq!(next_probe(&mut probes).await, ProbeStage::Returning);
    let usage = kernel.snapshot(&addr).unwrap().usage.unwrap();
    assert_eq!(
        (usage.size, usage.window_source),
        (Some(65_536), Some(WindowSource::ModelMetadata))
    );

    for (model, size, counts) in [
        ("fixture-a", 65_536, (Some(3), Some(7), Some(20), Some(10))),
        ("fixture-b", 131_072, (Some(33), Some(7), None, None)),
    ] {
        if model == "fixture-b" {
            kernel.dispatch(select(model)).await.unwrap();
            assert_eq!(
                kernel.snapshot(&addr).unwrap().usage.unwrap().size,
                Some(size)
            );
        }
        kernel
            .dispatch(prompt(&addr, model, vec![text("count this")]))
            .await
            .unwrap();
        let event = until(&mut events, |env| {
            matches!(env.ev, ServerEvent::UsageUpdated { .. })
        })
        .await;
        let ServerEvent::UsageUpdated {
            used,
            size: event_size,
            input_tokens,
            output_tokens,
            cache_read_tokens,
            cache_write_tokens,
            ..
        } = event.ev
        else {
            unreachable!()
        };
        assert_eq!(used, 40);
        assert_eq!(event_size, Some(size));
        assert_eq!(
            (
                input_tokens,
                output_tokens,
                cache_read_tokens,
                cache_write_tokens
            ),
            counts
        );
        until(&mut events, is_done).await;

        let usage = kernel.snapshot(&addr).unwrap().usage.unwrap();
        assert_eq!(usage.used, used);
        assert_eq!(usage.size, event_size);
        assert_eq!(
            (
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_read_tokens,
                usage.cache_write_tokens
            ),
            counts
        );
        assert_eq!(usage.window_source, Some(WindowSource::ModelMetadata));
    }

    kernel.dispatch(select("fixture-unknown")).await.unwrap();
    let usage = kernel.snapshot(&addr).unwrap().usage.unwrap();
    assert_eq!(
        (usage.size, usage.window_source),
        (None, Some(WindowSource::Unknown))
    );
    let mut replay = kernel.subscribe(&addr, Cursor::After(0)).unwrap();
    let first = until(&mut replay, |env| {
        matches!(env.ev, ServerEvent::UsageUpdated { .. })
    })
    .await;
    assert!(matches!(
        first.ev,
        ServerEvent::UsageUpdated {
            size: Some(65_536),
            used: 40,
            ..
        }
    ));
    server.abort();
}

/// Every object in `value` that `pred` accepts, depth first.
fn find<'a>(value: &'a Value, pred: &dyn Fn(&Value) -> bool, out: &mut Vec<&'a Value>) {
    if pred(value) {
        out.push(value);
    }
    match value {
        Value::Array(items) => items.iter().for_each(|v| find(v, pred, out)),
        Value::Object(map) => map.values().for_each(|v| find(v, pred, out)),
        _ => {}
    }
}

fn found<'a>(value: &'a Value, pred: &dyn Fn(&Value) -> bool) -> Vec<&'a Value> {
    let mut out = Vec::new();
    find(value, pred, &mut out);
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adapter_model_sends_images_and_cache_markers_and_reads_usage_on_every_protocol() {
    let request = ModelRequest {
        selection: None,
        messages: vec![
            Message::System {
                text: "Describe images.".to_owned(),
            },
            user("What is this?", vec![image("image/png", PNG)]),
        ],
        tools: Vec::new(),
        cache_key: Some("session-1".to_owned()),
        disable_tool_calls: false,
        ephemeral_store: false,
    };
    let data_uri = format!("data:image/png;base64,{PNG_BASE64}");
    for name in ["chat", "responses", "anthropic", "gemini"] {
        let wire = Wire {
            answer: canned(name),
            bodies: Arc::default(),
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let app = Router::new().fallback(answer).with_state(wire.clone());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let model = AdapterModel::new(
            AdapterModel::protocol(name).unwrap(),
            base_url,
            vec!["m".to_owned()],
            Secret::new("k".to_owned()),
            reqwest::Client::new(),
        )
        .unwrap();
        let turn = model.complete(request.clone(), &|_| {}).await.unwrap();
        server.abort();
        assert_eq!(turn.text, "a dot", "{name}");

        let body = wire.bodies.lock().unwrap().pop().unwrap();
        match name {
            "chat" => {
                let parts = found(&body, &|v| v.get("type") == Some(&json!("image_url")));
                assert_eq!(parts.len(), 1, "{body}");
                assert_eq!(parts[0]["image_url"]["url"], json!(data_uri));
                assert_eq!(body["prompt_cache_key"], "session-1");
            }
            "responses" => {
                let parts = found(&body, &|v| v.get("type") == Some(&json!("input_image")));
                assert_eq!(parts.len(), 1, "{body}");
                assert_eq!(parts[0]["image_url"], json!(data_uri));
                assert_eq!(body["prompt_cache_key"], "session-1");
            }
            "anthropic" => {
                let user = &body["messages"][0];
                assert_eq!(user["content"][0]["text"], "What is this?");
                assert_eq!(
                    user["content"][1]["source"],
                    json!({ "type": "base64", "media_type": "image/png", "data": PNG_BASE64 })
                );
                let ephemeral = json!({ "type": "ephemeral" });
                assert_eq!(body["system"][0]["cache_control"], ephemeral);
                assert_eq!(user["content"][1]["cache_control"], ephemeral);
                assert!(body.get("prompt_cache_key").is_none());
            }
            _ => {
                let parts = found(&body, &|v| v.get("inlineData").is_some());
                assert_eq!(parts.len(), 1, "{body}");
                assert_eq!(
                    parts[0]["inlineData"],
                    json!({ "mimeType": "image/png", "data": PNG_BASE64 })
                );
                let raw = body.to_string();
                assert!(!raw.contains("cache_control") && !raw.contains("prompt_cache_key"));
            }
        }

        let expected = match name {
            "chat" => (Some(3), Some(7), Some(20), Some(10), Some(2)),
            "responses" => (Some(13), Some(7), Some(20), None, Some(2)),
            "anthropic" => (Some(3), Some(7), Some(20), Some(10), None),
            _ => (Some(13), Some(7), Some(20), None, Some(2)),
        };
        let u = &turn.usage;
        assert_eq!(
            (u.input, u.output, u.cache_read, u.cache_write, u.reasoning),
            expected,
            "{name}"
        );
    }
}
