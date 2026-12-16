//! Side questions: the request they send, the branch they leave alone, and the branch `KeepBtw`
//! writes.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::State;
use axum::http::header;
use axum::response::IntoResponse;
use axum::routing::post;
use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::builtin::llm::AdapterModel;
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Registry, Tool, ToolCtx, ToolDecision,
    ToolGuard, ToolOutput, ToolSpec,
};
use vf_harness::front::web::router_with_web_dir;
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{
    BTW_REMINDER, Cursor, EventStream, HostInjection, KernelConfig, KernelError, Secret,
    SessionKernel,
};
use vf_harness_proto::events::{
    BtwFrame, BtwRequest, ContentPart, Envelope, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::tree::{ExecClass, Node, NodeKind, OpId, SessionAddr};

/// A tool that blocks until the test releases its `id`.
#[derive(Default)]
struct Gate {
    gates: Mutex<HashMap<String, Arc<Notify>>>,
}

impl Gate {
    fn notify(&self, id: &str) -> Arc<Notify> {
        self.gates
            .lock()
            .unwrap()
            .entry(id.to_owned())
            .or_default()
            .clone()
    }
}

struct GateTool {
    spec: ToolSpec,
    gate: Arc<Gate>,
}

impl Tool for GateTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let id = args["id"].as_str().unwrap_or_default().to_owned();
            self.gate.notify(&id).notified().await;
            ToolOutput::ok(format!("result {id}"))
        })
    }
}

struct Allow;

impl ToolGuard for Allow {
    fn decide(&self, _input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(ToolDecision::Allow)
    }
}

fn registry(gate: Arc<Gate>) -> Registry {
    Registry::new(vec![
        Contribution {
            origin: Origin::Core,
            plugin_id: "test".to_owned(),
            order: 0,
            item: Item::Tool(Arc::new(GateTool {
                spec: ToolSpec {
                    name: "gate".to_owned(),
                    description: "test gate".to_owned(),
                    parameters: json!({ "type": "object" }),
                    class: ExecClass::Shell,
                },
                gate,
            })),
        },
        Contribution {
            origin: Origin::Core,
            plugin_id: "test.guard".to_owned(),
            order: 0,
            item: Item::Guard(Arc::new(Allow)),
        },
    ])
}

fn prompt(addr: &SessionAddr, op: &str, text: &str) -> KernelCommand {
    KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId(op.to_owned()),
        content: vec![ContentPart::Text {
            text: text.to_owned(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }
}

async fn until(stream: &mut EventStream, pred: impl Fn(&Envelope) -> bool) -> Envelope {
    loop {
        let env = stream.next().await.expect("event stream closed");
        if pred(&env) {
            return env;
        }
        match &env.ev {
            ServerEvent::RunState {
                phase: RunPhase::Running,
                ..
            } => {}
            ServerEvent::RunState { .. } | ServerEvent::Error { .. } => {
                panic!("unexpected event while waiting for the run: {:?}", env.ev);
            }
            _ => {}
        }
    }
}

fn is_phase(env: &Envelope, want: RunPhase) -> bool {
    matches!(&env.ev, ServerEvent::RunState { phase, .. } if *phase == want)
}

/// Every tool call on `path` has a result on `path`.
fn closed(path: &[Node]) -> bool {
    path.iter()
        .filter(|node| node.kind == NodeKind::ToolCall)
        .all(|call| {
            path.iter().any(|node| {
                matches!(
                    node.kind,
                    NodeKind::ToolResult | NodeKind::SkippedToolResult
                ) && node.call_node_id == Some(call.id)
            })
        })
}

fn responses_stream(text: &str) -> String {
    format!(
        "data: {}\n\ndata: {}\n\ndata: {}\n\n",
        json!({"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}),
        json!({"type": "response.output_text.delta", "delta": text}),
        json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed",
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 45,
                "input_tokens_details": {"cached_tokens": 40}}}}),
    )
}

#[derive(Clone, Default)]
struct Upstream {
    bodies: Arc<Mutex<Vec<Value>>>,
}

async fn upstream_responses(
    State(upstream): State<Upstream>,
    axum::Json(body): axum::Json<Value>,
) -> impl IntoResponse {
    upstream.bodies.lock().unwrap().push(body);
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        responses_stream("side answer"),
    )
}

/// The frames of a side question stream body.
fn frames(body: &str) -> Vec<BtwFrame> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

#[tokio::test]
async fn btw_route_sends_tools_with_no_tool_choice_and_no_store_and_leaves_the_branch_alone() {
    let upstream = Upstream::default();
    let mock = Router::new()
        .route("/v1/responses", post(upstream_responses))
        .with_state(upstream.clone());
    let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let mock_server = tokio::spawn(async move { axum::serve(mock_listener, mock).await.unwrap() });

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let model = AdapterModel::new(
        AdapterModel::protocol("responses").unwrap(),
        format!("http://{mock_addr}/v1"),
        vec!["org/model".to_owned()],
        Secret::new("upstream-key".to_owned()),
        reqwest::Client::new(),
    )
    .unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        registry: Arc::new(registry(Arc::default())),
        model: Arc::new(model),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(
            workspace,
            HostInjection {
                caller_env: None,
                system_prompt: Some("You are concise.".to_owned()),
                contributions: Vec::new(),
            },
        )
        .await
        .unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    kernel.dispatch(prompt(&addr, "p1", "hello")).await.unwrap();
    until(&mut events, |env| is_phase(env, RunPhase::Done)).await;
    let before = kernel.snapshot(&addr).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let web_addr = listener.local_addr().unwrap();
    let app = router_with_web_dir(kernel.clone(), None);
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();
    let url = format!(
        "http://{web_addr}/v1/sessions/{}/branches/{}/btw",
        addr.session, addr.branch
    );
    let response = client
        .post(&url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(
            serde_json::to_string(&BtwRequest {
                question: "  what did I ask?  ".to_owned(),
                head: None,
            })
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
    assert!(
        response.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let frames = frames(&response.text().await.unwrap());
    assert_eq!(
        frames,
        [
            BtwFrame::Started {
                anchor_node_id: before.head,
                model: "org/model".to_owned(),
            },
            BtwFrame::TokenDelta {
                delta: "side answer".to_owned(),
            },
            BtwFrame::Done {
                anchor_node_id: before.head,
                text: "side answer".to_owned(),
                cached_tokens: Some(40),
                output_tokens: Some(2),
            },
        ]
    );

    let bodies = upstream.bodies.lock().unwrap().clone();
    assert_eq!(bodies.len(), 2);
    let (run, side) = (&bodies[0], &bodies[1]);
    assert!(run.get("tool_choice").is_none() && run.get("store").is_none());
    assert_eq!(side["tool_choice"], "none");
    assert_eq!(side["store"], false);
    assert!(!side["tools"].as_array().unwrap().is_empty());
    assert_eq!(side["tools"], run["tools"]);
    let side_text = side["input"].to_string();
    assert!(
        side_text.contains("Ephemeral side question (/btw)"),
        "{side_text}"
    );
    assert!(side_text.contains("what did I ask?"));
    assert!(
        side["input"]
            .to_string()
            .starts_with(&run["input"].to_string()[..run["input"].to_string().len() - 1])
    );

    let after = kernel.snapshot(&addr).unwrap();
    assert_eq!(
        (
            after.head,
            after.rev,
            after.view_revision,
            after.nodes.len()
        ),
        (
            before.head,
            before.rev,
            before.view_revision,
            before.nodes.len()
        )
    );

    let missing = client
        .post(&url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(json!({"question": "x", "head": 999_999}).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), 404);
    let empty = client
        .post(&url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(json!({"question": "   "}).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(empty.status(), 400);
    let unknown = client
        .post(&url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(json!({"question": "x", "extra": 1}).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(unknown.status(), 400);
    server.abort();
    mock_server.abort();
}

/// Answers by the last message: `parallel` asks for two gated calls, a tool result gets `done`,
/// a side question gets `side answer` and anything else gets `ok`.
#[derive(Default)]
struct ScriptModel {
    seen: Mutex<Vec<ModelRequest>>,
}

impl Model for ScriptModel {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let last = req.messages.last().cloned();
            self.seen.lock().unwrap().push(req);
            let mut turn = ModelTurn {
                provider: "script".to_owned(),
                protocol: "script".to_owned(),
                model: "m".to_owned(),
                ..ModelTurn::default()
            };
            match last {
                Some(Message::User { text, .. }) if text == "parallel" => {
                    turn.reasoning = "plan the calls".to_owned();
                    turn.tool_calls = ["A", "B"]
                        .into_iter()
                        .map(|id| ToolCallReq {
                            call_id: format!("call_{id}"),
                            name: "gate".to_owned(),
                            args: json!({ "id": id }),
                            thought: None,
                        })
                        .collect();
                }
                Some(Message::User { text, .. }) if text.starts_with(BTW_REMINDER) => {
                    sink(Delta::Text("side answer".to_owned()));
                    turn.text = "side answer".to_owned();
                }
                Some(Message::ToolResult { .. }) => turn.text = "done".to_owned(),
                _ => turn.text = "ok".to_owned(),
            }
            Ok(turn)
        })
    }
}

async fn wait_for_result(stream: &mut EventStream, body: &str) {
    until(stream, |env| {
        matches!(&env.ev, ServerEvent::NodeCommitted { node, .. }
            if node.kind == NodeKind::ToolResult && node.body == body)
    })
    .await;
}

fn path(kernel: &SessionKernel, addr: &SessionAddr) -> Vec<Node> {
    kernel.snapshot(addr).unwrap().nodes
}

#[tokio::test]
async fn keep_btw_mid_batch_anchors_before_the_batch_and_leaves_no_open_call() {
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(Gate::default());
    let model = Arc::new(ScriptModel::default());
    let ws = dir.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        registry: Arc::new(registry(gate.clone())),
        model: model.clone(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(ws, HostInjection::default())
        .await
        .unwrap();
    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    kernel.dispatch(prompt(&addr, "p1", "first")).await.unwrap();
    until(&mut events, |env| is_phase(env, RunPhase::Done)).await;
    let boundary = kernel.snapshot(&addr).unwrap().head;

    kernel
        .dispatch(prompt(&addr, "p2", "parallel"))
        .await
        .unwrap();
    gate.notify("A").notify_one();
    wait_for_result(&mut events, "result A").await;
    let running = kernel.snapshot(&addr).unwrap();
    assert!(running.run.is_some(), "the batch still runs");
    let user = running
        .nodes
        .iter()
        .rfind(|node| node.kind == NodeKind::User)
        .unwrap()
        .id;

    // The second call still runs, so the boundary is the prompt before the batch.
    let call = kernel
        .prepare_btw(
            &addr,
            &BtwRequest {
                question: "what runs now?".to_owned(),
                head: running.head,
            },
        )
        .unwrap();
    assert_eq!(call.anchor_node_id, Some(user));
    let turn = kernel.run_btw(call, &|_| {}).await.unwrap();
    assert_eq!(turn.text, "side answer");
    let side = model.seen.lock().unwrap().last().cloned().unwrap();
    assert!(side.disable_tool_calls && side.ephemeral_store);
    assert_eq!(
        side.tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>(),
        ["gate"]
    );
    assert!(
        side.messages
            .iter()
            .all(|message| !matches!(message, Message::ToolResult { .. })),
        "the side question reads no part of the open batch"
    );

    // A head inside the open batch falls back to the same boundary.
    let tool_call = running
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolCall)
        .unwrap()
        .id;
    let inside = kernel
        .prepare_btw(
            &addr,
            &BtwRequest {
                question: "again".to_owned(),
                head: Some(tool_call),
            },
        )
        .unwrap();
    assert_eq!(inside.anchor_node_id, Some(user));

    // A half step is refused and changes nothing.
    let refused = kernel
        .dispatch(KernelCommand::KeepBtw {
            addr: addr.clone(),
            op: OpId("bad".to_owned()),
            anchor_head: Some(tool_call),
            name: None,
            question: "q".to_owned(),
            answer: "a".to_owned(),
        })
        .await
        .unwrap_err();
    assert!(matches!(refused, KernelError::Invalid(_)), "{refused}");

    let keep = KernelCommand::KeepBtw {
        addr: addr.clone(),
        op: OpId("keep".to_owned()),
        anchor_head: Some(user),
        name: Some("aside".to_owned()),
        question: "what runs now?".to_owned(),
        answer: "side answer".to_owned(),
    };
    let ack = kernel.dispatch(keep.clone()).await.unwrap();
    let again = kernel.dispatch(keep).await.unwrap();
    assert!(again.duplicate);
    assert_eq!(
        (again.branch.clone(), again.node),
        (ack.branch.clone(), ack.node)
    );
    let kept = SessionAddr {
        session: addr.session.clone(),
        branch: ack.branch.clone().unwrap(),
    };
    let snapshot = kernel.snapshot(&kept).unwrap();
    assert_eq!(snapshot.rev, 1);
    assert_eq!(snapshot.head, ack.node);
    assert!(
        snapshot
            .branches
            .iter()
            .any(|branch| branch.id == kept.branch && branch.name == "aside")
    );
    let tail: Vec<(NodeKind, &str)> = snapshot
        .nodes
        .iter()
        .rev()
        .take(3)
        .map(|node| (node.kind, node.body.as_str()))
        .collect();
    assert_eq!(
        tail,
        [
            (NodeKind::Assistant, "side answer"),
            (NodeKind::User, "what runs now?"),
            (NodeKind::User, "parallel"),
        ]
    );
    assert!(snapshot.nodes.iter().any(|node| Some(node.id) == boundary));
    assert!(closed(&snapshot.nodes));

    // The main branch kept its run and head while the side branch was written.
    let main = kernel.snapshot(&addr).unwrap();
    assert_eq!((main.head, main.rev), (running.head, running.rev));
    assert!(main.run.is_some());
    gate.notify("B").notify_one();
    until(&mut events, |env| is_phase(env, RunPhase::Done)).await;
    assert!(closed(&path(&kernel, &addr)));
    assert!(closed(&path(&kernel, &kept)));
}
