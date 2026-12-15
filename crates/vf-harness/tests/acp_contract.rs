//! Wire contracts of the ACP front end, run over in-memory pipes against a scripted model.

use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router, routing::post};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};
use tokio::net::TcpListener;
use tokio::sync::{Notify, oneshot};
use tokio::task::JoinHandle;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Registry, Tool, ToolCtx, ToolDecision,
    ToolGuard, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, Effort, Message, Model, ModelCatalog, ModelError, ModelRequest, ModelSelection,
    ModelTurn, ToolCallReq, Usage,
};
use vf_harness::kernel::{KernelConfig, SessionKernel, db};
use vf_harness::sandbox::RunPolicy;
use vf_harness_proto::events::KernelCommand;
use vf_harness_proto::tree::{ExecClass, OpId, SessionAddr};

/// Answers by the last message: `hello` streams a thought and a message, `call <tool> [path]`
/// asks for one call, `hang` streams a thought and never finishes, a tool result gets `done` without
/// streaming.
#[derive(Default)]
struct ScriptModel {
    seen: Mutex<Vec<ModelRequest>>,
    catalog: Option<ModelCatalog>,
}

fn args_for(tool: &str) -> Value {
    match tool {
        "probe" => json!({ "id": "p1" }),
        "client_terminal" => json!({ "command": "echo", "args": ["hi"] }),
        _ => json!({ "path": "notes.txt" }),
    }
}

impl Model for ScriptModel {
    fn family(&self) -> &str {
        "script"
    }

    fn catalog(&self) -> Option<&ModelCatalog> {
        self.catalog.as_ref()
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let last = req.messages.last().cloned();
            let model = req
                .selection
                .as_ref()
                .map(|s| s.model.clone())
                .unwrap_or_else(|| "m".to_owned());
            self.seen.lock().unwrap().push(req);
            let mut turn = ModelTurn {
                provider: "script".to_owned(),
                protocol: "script".to_owned(),
                model,
                ..ModelTurn::default()
            };
            match last {
                // A handoff request asks for a note with every section.
                Some(Message::User { text, .. }) if text.contains("## Do not redo") => {
                    turn.text = vf_harness::kernel::handoff::SECTIONS
                        .iter()
                        .map(|title| format!("## {title}\nNone\n"))
                        .collect();
                }
                Some(Message::User { text, .. }) if text == "hello" => {
                    sink(Delta::Reasoning("think".to_owned()));
                    sink(Delta::Text("hi ".to_owned()));
                    sink(Delta::Text("there".to_owned()));
                    turn.reasoning = "think".to_owned();
                    turn.text = "hi there".to_owned();
                }
                Some(Message::User { text, .. }) if text.starts_with("call ") => {
                    let mut words = text["call ".len()..].splitn(2, ' ');
                    let tool = words.next().unwrap_or_default();
                    let args = match words.next() {
                        Some(path) => json!({ "path": path }),
                        None => args_for(tool),
                    };
                    turn.tool_calls = vec![ToolCallReq {
                        call_id: format!("call_{tool}"),
                        name: tool.to_owned(),
                        args,
                        thought: None,
                    }];
                }
                Some(Message::User { text, .. }) if text == "mcp chain" => {
                    turn.tool_calls.push(mcp_call("echo"));
                    turn.usage = usage(10, 2, 3, 4);
                }
                Some(Message::ToolResult {
                    call_id,
                    content,
                    is_error,
                }) if call_id == "mcp-echo" && content == "echoed\nagain" && !is_error => {
                    turn.tool_calls.push(mcp_call("fail"));
                    turn.usage = usage(20, 5, 6, 7);
                }
                Some(Message::ToolResult {
                    call_id,
                    content,
                    is_error,
                }) if call_id == "mcp-fail"
                    && content == "remote refused [redacted]"
                    && is_error =>
                {
                    turn.text = "saw the MCP failure".to_owned();
                    turn.usage = usage(30, 8, 9, 10);
                }
                Some(Message::User { text, .. }) if text == "inspect sample" => {
                    turn.tool_calls.push(ToolCallReq {
                        call_id: "subtask-lookup".into(),
                        name: "lookup".into(),
                        args: args_for("lookup"),
                        thought: None,
                    });
                    turn.usage = usage(1, 2, 3, 4);
                }
                Some(Message::ToolResult {
                    call_id,
                    content,
                    is_error: false,
                }) if call_id == "subtask-lookup" && content == "lookup result" => {
                    turn.tool_calls.push(ToolCallReq {
                        call_id: "subtask-probe".into(),
                        name: "probe".into(),
                        args: args_for("probe"),
                        thought: None,
                    });
                    turn.usage = usage(5, 6, 7, 8);
                }
                Some(Message::ToolResult { call_id, .. }) if call_id == "subtask-probe" => {
                    turn.text = "inspection complete".into();
                    turn.usage = usage(9, 10, 11, 12);
                }
                Some(Message::User { text, .. }) if text.ends_with("\ninspection complete") => {
                    turn.text = "summary ready".into();
                    turn.usage = usage(13, 14, 15, 16);
                }
                Some(Message::User { text, .. }) if text.ends_with("\nsummary ready") => {
                    turn.text = "report ready".into();
                    turn.usage = usage(17, 18, 19, 20);
                }
                Some(Message::User { text, .. }) if text == "hang" => {
                    sink(Delta::Reasoning("waiting".to_owned()));
                    std::future::pending::<()>().await;
                }
                Some(Message::ToolResult { .. }) => turn.text = "done".to_owned(),
                _ => turn.text = "ok".to_owned(),
            }
            Ok(turn)
        })
    }
}

fn mcp_call(name: &str) -> ToolCallReq {
    ToolCallReq {
        call_id: format!("mcp-{name}"),
        name: format!("mcp__docs__{name}"),
        args: json!({ "query": "sample" }),
        thought: None,
    }
}

fn usage(input: u64, output: u64, cache_read: u64, cache_write: u64) -> Usage {
    Usage {
        input: Some(input),
        output: Some(output),
        cache_read: Some(cache_read),
        cache_write: Some(cache_write),
        reasoning: None,
        ..Usage::default()
    }
}

/// A tool that counts its runs.
struct Counter {
    spec: ToolSpec,
    output: &'static str,
    runs: AtomicUsize,
}

impl Counter {
    fn new(name: &str, class: ExecClass, output: &'static str) -> Arc<Self> {
        Arc::new(Self {
            spec: ToolSpec {
                name: name.to_owned(),
                description: format!("test {name}"),
                parameters: json!({ "type": "object" }),
                class,
            },
            output,
            runs: AtomicUsize::new(0),
        })
    }

    fn runs(&self) -> usize {
        self.runs.load(Ordering::SeqCst)
    }
}

impl Tool for Counter {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            self.runs.fetch_add(1, Ordering::SeqCst);
            ToolOutput::ok(self.output)
        })
    }
}

struct Harness {
    kernel: SessionKernel,
    model: Arc<ScriptModel>,
    probe: Arc<Counter>,
    registry: Arc<Registry>,
}

/// Built-in tools and guard in `ask` mode, plus `lookup` (a read) and `probe` (a shell call that
/// the core guard sends to a human).
fn start(dir: &Path) -> Harness {
    start_with_mode(dir, PermissionMode::Ask)
}

fn start_with_mode(dir: &Path, mode: PermissionMode) -> Harness {
    start_with_contributions(dir, mode, Vec::new())
}

fn start_with_contributions(
    dir: &Path,
    mode: PermissionMode,
    contributions: Vec<Contribution>,
) -> Harness {
    start_with_script(dir, mode, contributions, ScriptModel::default())
}

fn selectable_script() -> ScriptModel {
    ScriptModel {
        catalog: Some(
            ModelCatalog::new(vec!["fixture-A".into(), "fixture-B".into()], |model| {
                if model == "fixture-B" {
                    vec![Effort::High]
                } else {
                    Vec::new()
                }
            })
            .unwrap(),
        ),
        ..Default::default()
    }
}

fn start_with_script(
    dir: &Path,
    mode: PermissionMode,
    contributions: Vec<Contribution>,
    model: ScriptModel,
) -> Harness {
    let model = Arc::new(model);
    let lookup = Counter::new("lookup", ExecClass::Read, "lookup result");
    let probe = Counter::new("probe", ExecClass::Shell, "probed");
    let mut contribs = builtin::core_contributions(mode);
    for tool in [lookup, probe.clone()] {
        contribs.push(Contribution {
            origin: Origin::Core,
            plugin_id: "test".to_owned(),
            order: 0,
            item: Item::Tool(tool),
        });
    }
    contribs.extend(contributions);
    let registry = Arc::new(Registry::new(contribs));
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.join("data"),
        model: model.clone(),
        registry: registry.clone(),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    Harness {
        kernel,
        model,
        probe,
        registry,
    }
}

struct SubtaskDriver(Mutex<[Option<&'static str>; 2]>);

impl LoopDriver for SubtaskDriver {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            Ok(match input.phase {
                DriverPhase::Ready => {
                    let prompt = self
                        .0
                        .lock()
                        .unwrap()
                        .get_mut(usize::from(input.depth))
                        .and_then(Option::take);
                    match prompt {
                        Some(prompt) => Directive::SpawnSubtask {
                            prompt: prompt.into(),
                        },
                        None => Directive::CallModel {},
                    }
                }
                DriverPhase::ToolsPending => Directive::RunTools {},
                DriverPhase::ModelComplete => Directive::Finish {},
            })
        })
    }
}

/// The client end of one connection. Every line it reads must be one JSON-RPC 2.0 object.
struct Client {
    tx: Option<DuplexStream>,
    rx: BufReader<DuplexStream>,
    frames: Vec<Value>,
    next_id: u64,
}

fn connect(kernel: &SessionKernel) -> (Client, JoinHandle<std::io::Result<()>>) {
    let (client_out, agent_in) = tokio::io::duplex(1 << 16);
    let (agent_out, client_in) = tokio::io::duplex(1 << 16);
    let task = tokio::spawn(vf_harness::front::acp::serve(
        kernel.clone(),
        BufReader::new(agent_in),
        agent_out,
    ));
    let client = Client {
        tx: Some(client_out),
        rx: BufReader::new(client_in),
        frames: Vec::new(),
        next_id: 1,
    };
    (client, task)
}

fn is_response(frame: &Value, id: &Value) -> bool {
    frame.get("method").is_none() && &frame["id"] == id
}

fn is_request(frame: &Value, method: &str) -> bool {
    frame["method"] == method && frame.get("id").is_some()
}

impl Client {
    async fn send_line(&mut self, line: &str) {
        let tx = self.tx.as_mut().expect("input already closed");
        tx.write_all(line.as_bytes()).await.unwrap();
        tx.write_all(b"\n").await.unwrap();
    }

    async fn send(&mut self, frame: Value) {
        self.send_line(&frame.to_string()).await;
    }

    async fn call(&mut self, method: &str, params: Value) -> Value {
        let id = json!(self.next_id);
        self.next_id += 1;
        self.send(json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }))
            .await;
        id
    }

    async fn notify(&mut self, method: &str, params: Value) {
        self.send(json!({ "jsonrpc": "2.0", "method": method, "params": params }))
            .await;
    }

    async fn reply(&mut self, id: &Value, result: Value) {
        self.send(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
            .await;
    }

    async fn recv(&mut self) -> Value {
        let mut line = String::new();
        let read = tokio::time::timeout(Duration::from_secs(30), self.rx.read_line(&mut line))
            .await
            .unwrap_or_else(|_| panic!("no frame within 30 s, saw:\n{:#?}", self.frames));
        assert!(read.unwrap() > 0, "the agent closed its output");
        assert!(line.ends_with('\n'), "frame without a line end: {line:?}");
        let frame: Value = serde_json::from_str(line.trim_end())
            .unwrap_or_else(|err| panic!("stdout line is not JSON ({err}): {line:?}"));
        assert_eq!(frame["jsonrpc"], "2.0", "not a JSON-RPC 2.0 frame: {line}");
        self.frames.push(frame.clone());
        frame
    }

    async fn until(&mut self, pred: impl Fn(&Value) -> bool) -> Value {
        loop {
            let frame = self.recv().await;
            if pred(&frame) {
                return frame;
            }
        }
    }

    async fn response(&mut self, id: &Value) -> Value {
        self.until(|f| is_response(f, id)).await
    }

    async fn result(&mut self, method: &str, params: Value) -> Value {
        let id = self.call(method, params).await;
        let resp = self.response(&id).await;
        assert!(resp.get("error").is_none(), "{method} failed: {resp}");
        resp["result"].clone()
    }

    async fn set(&mut self, session: &str, config: &str, value: &str) -> Value {
        let id = self
            .call(
                "session/set_config_option",
                json!({
                    "sessionId": session, "configId": config, "value": value,
                }),
            )
            .await;
        self.response(&id).await
    }

    async fn initialize(&mut self, caps: Value) -> Value {
        self.result(
            "initialize",
            json!({ "protocolVersion": 1, "clientCapabilities": caps }),
        )
        .await
    }

fn ws(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("workspace");
    std::fs::create_dir_all(&path).unwrap();
    path
}

    async fn new_session(&mut self, cwd: &Path) -> String {
        let result = self
            .result("session/new", json!({ "cwd": Client::ws(cwd), "mcpServers": [] }))
            .await;
        result["sessionId"].as_str().unwrap().to_owned()
    }

    fn prompt_params(session: &str, text: &str) -> Value {
        json!({ "sessionId": session, "prompt": [{ "type": "text", "text": text }] })
    }

    /// Sends a prompt and returns its final response and the updates sent before it.
    async fn prompt(&mut self, session: &str, text: &str) -> (Value, Vec<Value>) {
        let mark = self.frames.len();
        let id = self
            .call("session/prompt", Self::prompt_params(session, text))
            .await;
        let resp = self.response(&id).await;
        (resp, updates(&self.frames[mark..]))
    }

    fn close_input(&mut self) {
        self.tx.take();
    }
}

/// The `update` objects of the `session/update` notifications among `frames`.
fn updates(frames: &[Value]) -> Vec<Value> {
    frames
        .iter()
        .filter(|f| f["method"] == "session/update" && f.get("id").is_none())
        .map(|f| f["params"]["update"].clone())
        .collect()
}

fn joined(updates: &[Value], kind: &str) -> String {
    updates
        .iter()
        .filter(|u| u["sessionUpdate"] == kind)
        .map(|u| u["content"]["text"].as_str().unwrap().to_owned())
        .collect()
}

fn of_kind<'a>(updates: &'a [Value], kind: &str) -> Vec<&'a Value> {
    updates
        .iter()
        .filter(|u| u["sessionUpdate"] == kind)
        .collect()
}

fn tool_text(update: &Value) -> &str {
    update["content"][0]["content"]["text"].as_str().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_streams_thoughts_messages_and_tool_calls_then_ends_turn() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);
    let init = c.initialize(json!({})).await;
    assert_eq!(init["protocolVersion"], 1);
    assert_eq!(init["agentCapabilities"]["loadSession"], true);
    assert_eq!(
        init["agentCapabilities"]["promptCapabilities"]["image"],
        true
    );
    let session = c.new_session(dir.path()).await;

    let (resp, ups) = c.prompt(&session, "hello").await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    assert_eq!(joined(&ups, "agent_thought_chunk"), "think");
    // Streamed deltas cover the committed message, so nothing is sent twice.
    assert_eq!(joined(&ups, "agent_message_chunk"), "hi there");
    assert!(ups.iter().all(|u| u.get("sessionUpdate").is_some()));

    let (resp, ups) = c.prompt(&session, "call lookup").await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    let calls = of_kind(&ups, "tool_call");
    assert_eq!(calls.len(), 1, "{ups:#?}");
    let call = calls[0];
    assert_eq!(call["title"], "lookup");
    assert_eq!(call["status"], "pending");
    assert_eq!(call["rawInput"], json!({ "path": "notes.txt" }));
    assert_eq!(call["locations"], json!([{ "path": "notes.txt" }]));
    let id = call["toolCallId"].clone();
    let statuses: Vec<&Value> = of_kind(&ups, "tool_call_update")
        .into_iter()
        .filter(|u| u["toolCallId"] == id)
        .collect();
    let names: Vec<&str> = statuses
        .iter()
        .map(|u| u["status"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["in_progress", "completed"]);
    assert_eq!(tool_text(statuses[1]), "lookup result");
    // A message the model did not stream still reaches the client once, after the tool.
    assert_eq!(joined(&ups, "agent_message_chunk"), "done");
    let call_at = ups
        .iter()
        .position(|u| u["sessionUpdate"] == "tool_call")
        .unwrap();
    let done_at = ups
        .iter()
        .position(|u| u["sessionUpdate"] == "agent_message_chunk")
        .unwrap();
    assert!(call_at < done_at);

    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn approval_goes_to_request_permission_and_allow_or_reject_settles_it() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    let cases = [
        ("allow_once", 1, "completed", "probed"),
        ("reject_once", 1, "failed", "Denied by the user"),
    ];
    for (option, runs, status, output) in cases {
        let mark = c.frames.len();
        let id = c
            .call(
                "session/prompt",
                Client::prompt_params(&session, "call probe"),
            )
            .await;
        let ask = c
            .until(|f| is_request(f, "session/request_permission"))
            .await;
        assert!(ask["id"].is_u64(), "agent request ids are numbers: {ask}");
        let params = &ask["params"];
        assert_eq!(params["sessionId"], session.as_str());
        assert_eq!(params["toolCall"]["title"], "probe");
        assert_eq!(params["toolCall"]["rawInput"], json!({ "id": "p1" }));
        let offered: Vec<&str> = params["options"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["optionId"].as_str().unwrap())
            .collect();
        assert_eq!(offered, ["allow_once", "reject_once"]);
        let call_id = params["toolCall"]["toolCallId"].clone();
        c.reply(
            &ask["id"],
            json!({ "outcome": { "outcome": "selected", "optionId": option } }),
        )
        .await;
        let resp = c.response(&id).await;
        assert_eq!(resp["result"]["stopReason"], "end_turn", "{option}: {resp}");
        assert_eq!(h.probe.runs(), runs, "{option}");
        let ups = updates(&c.frames[mark..]);
        let call = of_kind(&ups, "tool_call");
        assert_eq!(call.len(), 1);
        assert_eq!(call[0]["toolCallId"], call_id);
        let last = of_kind(&ups, "tool_call_update")
            .into_iter()
            .rev()
            .find(|u| u["toolCallId"] == call_id && u.get("content").is_some())
            .unwrap_or_else(|| panic!("{option}: no final tool update in {ups:#?}"));
        assert_eq!(last["status"], status, "{option}");
        assert_eq!(tool_text(last), output, "{option}");
    }
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn policy_denial_reports_one_failed_update_with_the_same_reason_on_load() {
    struct Deny;

    impl ToolGuard for Deny {
        fn decide(&self, _input: &GuardInput<'_>) -> Result<ToolDecision, String> {
            Ok(ToolDecision::Deny)
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let h = start_with_contributions(
        dir.path(),
        PermissionMode::Ask,
        vec![Contribution {
            origin: Origin::UserGlobal,
            plugin_id: "sample-policy".into(),
            order: 0,
            item: Item::Guard(Arc::new(Deny)),
        }],
    );
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    let mark = c.frames.len();
    let id = c
        .call(
            "session/prompt",
            Client::prompt_params(&session, "call probe"),
        )
        .await;
    let response = c
        .until(|f| is_request(f, "session/request_permission") || is_response(f, &id))
        .await;
    assert!(
        is_response(&response, &id),
        "policy denial asked for permission: {response}"
    );
    assert_eq!(response["result"]["stopReason"], "end_turn", "{response}");
    assert_eq!(h.probe.runs(), 0);
    let live = updates(&c.frames[mark..]);
    c.close_input();
    task.await.unwrap().unwrap();

    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let mark = c.frames.len();
    c.result(
        "session/load",
        json!({ "sessionId": session, "cwd": dir.path(), "mcpServers": [] }),
    )
    .await;
    let frames = &c.frames[mark..];
    assert!(
        !frames
            .iter()
            .any(|f| is_request(f, "session/request_permission"))
    );
    let replay = updates(frames);
    for ups in [&live, &replay] {
        let calls: Vec<_> = ups
            .iter()
            .filter(|u| {
                u["sessionUpdate"] == "tool_call" || u["sessionUpdate"] == "tool_call_update"
            })
            .collect();
        assert_eq!(calls.len(), 2, "{ups:#?}");
        assert_eq!(calls[0]["sessionUpdate"], "tool_call");
        assert_eq!(calls[0]["title"], "probe");
        assert_eq!(calls[0]["status"], "pending");
        assert_eq!(calls[1]["sessionUpdate"], "tool_call_update");
        assert_eq!(calls[1]["toolCallId"], calls[0]["toolCallId"]);
        assert_eq!(calls[1]["status"], "failed");
        assert_eq!(tool_text(calls[1]), "Denied by policy (sample-policy)");
    }
    assert_eq!(h.probe.runs(), 0);
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nested_subtasks_report_usage_and_settle_only_announced_approvals() {
    for (action, stop, settlement) in [
        ("allow_once", "end_turn", "completed"),
        ("reject_once", "end_turn", "failed"),
        ("cancel", "cancelled", "failed"),
        ("move_head", "cancelled", "failed"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let h = start_with_script(
            dir.path(),
            PermissionMode::Ask,
            vec![Contribution {
                origin: Origin::UserGlobal,
                plugin_id: "inspection".into(),
                order: 0,
                item: Item::Driver(Arc::new(SubtaskDriver(Mutex::new([
                    Some("prepare inspection"),
                    Some("inspect sample"),
                ])))),
            }],
            selectable_script(),
        );
        let (mut c, task) = connect(&h.kernel);
        c.initialize(json!({})).await;
        let session = c.new_session(dir.path()).await;
        assert!(
            c.set(&session, "model", "fixture-B")
                .await
                .get("error")
                .is_none()
        );
        assert!(
            c.set(&session, "thought_level", "high")
                .await
                .get("error")
                .is_none()
        );
        let mark = c.frames.len();
        let id = c
            .call(
                "session/prompt",
                Client::prompt_params(&session, "delegate"),
            )
            .await;
        let ask = c
            .until(|f| is_request(f, "session/request_permission") || is_response(f, &id))
            .await;
        assert!(is_request(&ask, "session/request_permission"), "{ask}");
        assert_eq!(ask["params"]["sessionId"], session);
        let requested_call = &ask["params"]["toolCall"];
        let call_id = &requested_call["toolCallId"];
        assert_eq!(requested_call["rawInput"], args_for("probe"));
        let before_ask = updates(&c.frames[mark..c.frames.len() - 1]);
        let calls = of_kind(&before_ask, "tool_call");
        assert_eq!(calls.len(), 1, "{before_ask:#?}");
        assert_eq!(&calls[0]["toolCallId"], call_id);
        assert_eq!(calls[0]["title"], "probe");
        assert_eq!(calls[0]["status"], "pending");
        assert_eq!(h.probe.runs(), 0);

        let busy = c.set(&session, "model", "fixture-B").await;
        assert_eq!(busy["error"]["code"], -32000, "{busy}");
        assert_eq!(busy["error"]["data"]["kind"], "busy", "{busy}");

        match action {
            "cancel" => {
                c.notify("session/cancel", json!({ "sessionId": session }))
                    .await
            }
            "move_head" => {
                let addr = main_addr(&session);
                let view = h.kernel.snapshot(&addr).unwrap();
                let to = view.nodes.iter().find(|n| n.body == "delegate").unwrap().id;
                h.kernel
                    .dispatch(KernelCommand::MoveHead {
                        addr,
                        op: OpId("rewind".into()),
                        to,
                        expected_rev: view.rev,
                    })
                    .await
                    .unwrap();
            }
            _ => {
                c.reply(
                    &ask["id"],
                    json!({ "outcome": { "outcome": "selected", "optionId": action } }),
                )
                .await
            }
        }

        let result = c.response(&id).await["result"].clone();
        assert_eq!(result["stopReason"], stop, "{action}: {result}");
        let expected = if stop == "end_turn" {
            assert_eq!(result["_meta"]["vesperforge.dev/usage"]["used"], 74);
            json!({"inputTokens": 45, "outputTokens": 50, "cachedReadTokens": 55,
                   "cachedWriteTokens": 60, "totalTokens": 210})
        } else {
            assert!(result.get("_meta").is_none(), "{result}");
            json!({"inputTokens": 6, "outputTokens": 8, "cachedReadTokens": 10,
                   "cachedWriteTokens": 12, "totalTokens": 36})
        };
        assert_eq!(result["usage"], expected, "{action}");
        assert_eq!(h.probe.runs(), usize::from(action == "allow_once"));
        let frames = &c.frames[mark..];
        let ups = updates(frames);
        assert_eq!(
            frames
                .iter()
                .filter(|f| is_request(f, "session/request_permission"))
                .count(),
            1
        );
        assert_eq!(of_kind(&ups, "tool_call").len(), 1, "{ups:#?}");
        let settlements = of_kind(&ups, "tool_call_update");
        assert_eq!(settlements.len(), 1, "{ups:#?}");
        assert_eq!(&settlements[0]["toolCallId"], call_id);
        assert_eq!(settlements[0]["status"], settlement);
        let text = if stop == "end_turn" {
            "report ready"
        } else {
            ""
        };
        assert_eq!(joined(&ups, "agent_message_chunk"), text);

        assert!(h.model.seen.lock().unwrap().iter().all(|req| req.selection
            == Some(ModelSelection {
                model: "fixture-B".to_owned(),
                effort: Effort::High,
            })));
        let (next, _) = c.prompt(&session, "hello").await;
        assert_eq!(next["result"], json!({ "stopReason": "end_turn" }));
        c.close_input();
        task.await.unwrap().unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_ends_a_running_turn_with_cancelled_and_frees_the_session() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    let id = c
        .call("session/prompt", Client::prompt_params(&session, "hang"))
        .await;
    c.until(|f| f["params"]["update"]["sessionUpdate"] == "agent_thought_chunk")
        .await;

    let second = c
        .call("session/prompt", Client::prompt_params(&session, "hello"))
        .await;
    let busy = c.response(&second).await;
    assert_eq!(busy["error"]["data"]["kind"], "busy", "{busy}");

    c.notify("session/cancel", json!({ "sessionId": session }))
        .await;
    let resp = c.response(&id).await;
    assert_eq!(resp["result"]["stopReason"], "cancelled", "{resp}");

    let (resp, _) = c.prompt(&session, "hello").await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");

    // A cancel sent right behind its prompt, before any update, still stops the turn.
    let id = c
        .call("session/prompt", Client::prompt_params(&session, "hang"))
        .await;
    c.notify("session/cancel", json!({ "sessionId": session }))
        .await;
    let resp = c.response(&id).await;
    assert_eq!(resp["result"]["stopReason"], "cancelled", "{resp}");
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn client_terminal_tool_asks_then_creates_waits_reads_and_releases() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({ "terminal": true })).await;
    let session = c.new_session(dir.path()).await;
    let id = c
        .call(
            "session/prompt",
            Client::prompt_params(&session, "call client_terminal"),
        )
        .await;
    let ask = c
        .until(|f| is_request(f, "session/request_permission"))
        .await;
    assert_eq!(ask["params"]["toolCall"]["kind"], "execute");
    c.reply(
        &ask["id"],
        json!({ "outcome": { "outcome": "selected", "optionId": "allow_once" } }),
    )
    .await;
    let create = c.until(|f| is_request(f, "terminal/create")).await;
    assert_eq!(create["params"]["command"], "echo");
    assert_eq!(create["params"]["args"], json!(["hi"]));
    assert_eq!(create["params"]["cwd"], Client::ws(dir.path()).canonicalize().unwrap().to_str().unwrap());
    c.reply(&create["id"], json!({ "terminalId": "term-1" }))
        .await;
    let wait = c.until(|f| is_request(f, "terminal/wait_for_exit")).await;
    assert_eq!(wait["params"]["terminalId"], "term-1");
    c.reply(&wait["id"], json!({ "exitCode": 0, "signal": null }))
        .await;
    let output = c.until(|f| is_request(f, "terminal/output")).await;
    c.reply(
        &output["id"],
        json!({ "output": "hi\n", "truncated": false }),
    )
    .await;
    // The release runs beside the rest of the turn, so it may come before or after the response.
    let (mut resp, mut released) = (None, false);
    while resp.is_none() || !released {
        let frame = c.recv().await;
        if is_request(&frame, "terminal/release") {
            assert_eq!(frame["params"]["terminalId"], "term-1");
            c.reply(&frame["id"], Value::Null).await;
            released = true;
        } else if is_response(&frame, &id) {
            resp = Some(frame);
        }
    }
    let resp = resp.unwrap();
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    let ups = updates(&c.frames);
    let done = of_kind(&ups, "tool_call_update")
        .into_iter()
        .find(|u| u["status"] == "completed")
        .expect("no completed tool update");
    assert_eq!(tool_text(done), "hi\n\n[exit code 0]");
    let kills = c
        .frames
        .iter()
        .filter(|f| is_request(f, "terminal/kill"))
        .count();
    assert_eq!(kills, 0, "a command that exited was killed");

    // A cancel while the command runs kills it, releases it and closes its call as failed.
    let mark = c.frames.len();
    let id = c
        .call(
            "session/prompt",
            Client::prompt_params(&session, "call client_terminal"),
        )
        .await;
    let ask = c
        .until(|f| is_request(f, "session/request_permission"))
        .await;
    c.reply(
        &ask["id"],
        json!({ "outcome": { "outcome": "selected", "optionId": "allow_once" } }),
    )
    .await;
    let create = c.until(|f| is_request(f, "terminal/create")).await;
    c.reply(&create["id"], json!({ "terminalId": "term-2" }))
        .await;
    c.until(|f| is_request(f, "terminal/wait_for_exit")).await;
    c.notify("session/cancel", json!({ "sessionId": session }))
        .await;
    let (mut resp, mut kill_at, mut release_at) = (None, None, None);
    while resp.is_none() || kill_at.is_none() || release_at.is_none() {
        let frame = c.recv().await;
        let at = c.frames.len();
        if is_request(&frame, "terminal/kill") {
            assert_eq!(frame["params"]["terminalId"], "term-2");
            kill_at = Some(at);
        } else if is_request(&frame, "terminal/release") {
            assert_eq!(frame["params"]["terminalId"], "term-2");
            release_at = Some(at);
        } else if is_response(&frame, &id) {
            resp = Some(frame);
        }
    }
    assert!(kill_at < release_at, "release before kill");
    let resp = resp.unwrap();
    assert_eq!(resp["result"]["stopReason"], "cancelled", "{resp}");
    let ups = updates(&c.frames[mark..]);
    let call_id = of_kind(&ups, "tool_call")[0]["toolCallId"].clone();
    let last = of_kind(&ups, "tool_call_update")
        .into_iter()
        .rev()
        .find(|u| u["toolCallId"] == call_id)
        .unwrap();
    assert_eq!(last["status"], "failed", "{ups:#?}");
    c.close_input();
    task.await.unwrap().unwrap();

    // The cancelled call has no result on the path, so a load shows it failed and interrupted.
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let mark = c.frames.len();
    c.result(
        "session/load",
        json!({ "sessionId": session, "cwd": dir.path(), "mcpServers": [] }),
    )
    .await;
    let replay = updates(&c.frames[mark..]);
    let at = replay
        .iter()
        .position(|u| u["sessionUpdate"] == "tool_call" && u["toolCallId"] == call_id)
        .unwrap();
    let next = &replay[at + 1];
    assert_eq!(next["sessionUpdate"], "tool_call_update");
    assert_eq!(next["toolCallId"], call_id);
    assert_eq!(next["status"], "failed");
    assert_eq!(tool_text(next), "interrupted");
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pipelined_requests_take_effect_in_input_order() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    c.close_input();
    task.await.unwrap().unwrap();

    // One write carries initialize, new, load and prompt. Each sees the effect of the ones before.
    let (mut c, task) = connect(&h.kernel);
    let caps = json!({ "fs": { "readTextFile": true } });
    let batch = [
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": { "protocolVersion": 1, "clientCapabilities": caps } }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new",
                "params": { "cwd": Client::ws(dir.path()), "mcpServers": [] } }),
        json!({ "jsonrpc": "2.0", "id": 3, "method": "session/load",
                "params": { "sessionId": session, "cwd": dir.path(), "mcpServers": [] } }),
        json!({ "jsonrpc": "2.0", "id": 4, "method": "session/prompt",
                "params": Client::prompt_params(&session, "hello") }),
    ];
    let text: String = batch.iter().map(|f| format!("{f}\n")).collect();
    let tx = c.tx.as_mut().unwrap();
    tx.write_all(text.as_bytes()).await.unwrap();
    let mut responses = Vec::new();
    while responses.len() < 4 {
        let frame = c.recv().await;
        if frame.get("method").is_none() {
            assert!(frame.get("error").is_none(), "{frame}");
            responses.push(frame);
        }
    }
    let ids: Vec<&Value> = responses.iter().map(|r| &r["id"]).collect();
    let position = |id| ids.iter().position(|value| **value == json!(id)).unwrap();
    let observed: std::collections::BTreeSet<_> = ids.iter().map(|id| id.as_u64().unwrap()).collect();
    assert_eq!(observed, [1, 2, 3, 4].into_iter().collect());
    assert_eq!(position(1), 0);
    assert!(position(3) < position(4));
    assert_eq!(responses[position(4)]["result"]["stopReason"], "end_turn");
    {
        let seen = h.model.seen.lock().unwrap();
        let names: Vec<&str> = seen
            .last()
            .unwrap()
            .tools
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert!(names.contains(&"client_read_text_file"), "{names:?}");
    }
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pipelined_selection_is_branch_local_and_busy_checks_cover_other_kernels() {
    let dir = tempfile::tempdir().unwrap();
    let h = start_with_script(dir.path(), PermissionMode::Ask, vec![], selectable_script());
    let other = start_with_script(dir.path(), PermissionMode::Ask, vec![], selectable_script());
    let (mut c, task) = connect(&h.kernel);
    let (mut remote, remote_task) = connect(&other.kernel);
    c.initialize(json!({})).await;
    remote.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    let untouched = c.new_session(dir.path()).await;
    let addr = main_addr(&session);
    remote
        .result("session/resume", json!({"sessionId":session}))
        .await;

    let initial = h.kernel.snapshot(&addr).unwrap();
    assert_eq!(initial.rev, 0);
    let frames = [
        json!({"id":"model","method":"session/set_config_option","params":{"sessionId":session,"configId":"model","value":"fixture-B"}}),
        json!({"id":"effort","method":"session/set_config_option","params":{"sessionId":session,"configId":"thought_level","value":"high"}}),
        json!({"id":"prompt","method":"session/prompt","params":Client::prompt_params(&session, "hang")}),
    ];
    let batch: String = frames
        .into_iter()
        .map(|mut frame| {
            frame["jsonrpc"] = json!("2.0");
            format!("{frame}\n")
        })
        .collect();
    c.tx.as_mut()
        .unwrap()
        .write_all(batch.as_bytes())
        .await
        .unwrap();
    let model = c.response(&json!("model")).await;
    assert_eq!(
        model["result"]["configOptions"][0]["currentValue"],
        "fixture-B"
    );
    assert_eq!(model["result"]["configOptions"][1]["currentValue"], "auto");
    let effort = c.response(&json!("effort")).await;
    assert_eq!(effort["result"]["configOptions"][1]["currentValue"], "high");
    c.until(|frame| frame["params"]["update"]["sessionUpdate"] == "agent_thought_chunk")
        .await;
    let running = h.kernel.snapshot(&addr).unwrap();
    assert_eq!(running.rev, 3);
    assert_eq!(
        running.nodes[0].meta,
        Some(json!({"source":"model_selection","model":"fixture-B","effort":"auto"}))
    );
    assert_eq!(
        running.nodes[1].meta,
        Some(json!({"source":"model_selection","model":"fixture-B","effort":"high"}))
    );
    for peer in [&mut c, &mut remote] {
        let busy = peer.set(&session, "model", "fixture-B").await;
        assert_eq!(busy["error"]["code"], -32000, "{busy}");
        assert_eq!(busy["error"]["data"]["kind"], "busy");
    }
    let after_busy = h.kernel.snapshot(&addr).unwrap();
    assert_eq!(after_busy.rev, running.rev);
    assert_eq!(after_busy.last_seq, running.last_seq);
    c.notify("session/cancel", json!({"sessionId":session}))
        .await;
    assert_eq!(
        c.response(&json!("prompt")).await["result"]["stopReason"],
        "cancelled"
    );
    let done = h.kernel.snapshot(&addr).unwrap();
    let unchanged = remote.set(&session, "model", "fixture-B").await;
    assert_eq!(
        unchanged["result"]["configOptions"][1]["currentValue"],
        "high"
    );
    assert_eq!(h.kernel.snapshot(&addr).unwrap().last_seq, done.last_seq);

    assert_eq!(
        c.prompt(&untouched, "hello").await.0["result"]["stopReason"],
        "end_turn"
    );
    {
        let requests = h.model.seen.lock().unwrap();
        assert_eq!(
            requests[0].selection,
            Some(ModelSelection {
                model: "fixture-B".into(),
                effort: Effort::High
            })
        );
        assert_eq!(
            requests[1].selection,
            Some(ModelSelection {
                model: "fixture-A".into(),
                effort: Effort::Auto
            })
        );
    }
    let switch = remote.set(&session, "model", "fixture-A").await;
    assert_eq!(
        switch["result"]["configOptions"].as_array().unwrap().len(),
        1
    );
    let invalid = remote.set(&session, "thought_level", "auto").await;
    assert_eq!(invalid["error"]["code"], -32602);
    c.close_input();
    remote.close_input();
    task.await.unwrap().unwrap();
    remote_task.await.unwrap().unwrap();
}

#[tokio::test]
async fn forks_and_head_moves_restore_selection_across_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let h = start_with_script(dir.path(), PermissionMode::Ask, vec![], selectable_script());
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    let addr = main_addr(&session);
    let (first, _) = c.prompt(&session, "hello").await;
    assert_eq!(first["result"]["stopReason"], "end_turn");
    let baseline = h.kernel.snapshot(&addr).unwrap().head.unwrap();
    assert!(
        c.set(&session, "model", "fixture-B")
            .await
            .get("error")
            .is_none()
    );
    assert!(
        c.set(&session, "thought_level", "high")
            .await
            .get("error")
            .is_none()
    );
    let selected = h.kernel.snapshot(&addr).unwrap().head.unwrap();

    for (at, op, expected) in [
        (baseline, "before", "fixture-A"),
        (selected, "after", "fixture-B"),
    ] {
        let fork = h
            .kernel
            .dispatch(KernelCommand::Fork {
                addr: addr.clone(),
                op: OpId(op.into()),
                at,
                name: op.into(),
            })
            .await
            .unwrap()
            .branch
            .unwrap();
        let fork_id = format!("{session}_{fork}");
        let resumed = c
            .result("session/resume", json!({"sessionId":fork_id}))
            .await;
        assert_eq!(resumed["configOptions"][0]["currentValue"], expected);
        assert_eq!(
            c.prompt(&fork_id, "hello").await.0["result"]["stopReason"],
            "end_turn"
        );
        assert_eq!(
            h.model
                .seen
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .selection
                .as_ref()
                .unwrap()
                .model,
            expected
        );
    }

    let fake = KernelCommand::SetConfig {
        addr: addr.clone(),
        op: OpId("fake-selection".into()),
        key: "model_selection".into(),
        value: json!({"source":"model_selection","model":"fixture-A","effort":"auto"}),
    };
    let ack = h.kernel.dispatch(fake.clone()).await.unwrap();
    let duplicate = h.kernel.dispatch(fake).await.unwrap();
    assert!(duplicate.duplicate);
    assert_eq!(duplicate.node, ack.node);
    let snapshot = h.kernel.snapshot(&addr).unwrap();
    assert_eq!(
        snapshot.nodes.last().unwrap().meta.as_ref().unwrap()["source"],
        "command"
    );
    h.kernel
        .dispatch(KernelCommand::Compact {
            addr: addr.clone(),
            op: OpId("compact".into()),
        })
        .await
        .unwrap();
    assert_eq!(
        c.prompt(&session, "hello").await.0["result"]["stopReason"],
        "end_turn"
    );
    {
        let requests = h.model.seen.lock().unwrap();
        assert_eq!(
            requests.last().unwrap().selection,
            Some(ModelSelection {
                model: "fixture-B".into(),
                effort: Effort::High,
            })
        );
        // Core instructions section + compaction summary + user prompt.
        assert_eq!(requests.last().unwrap().messages.len(), 3);
    }

    let rev = h.kernel.snapshot(&addr).unwrap().rev;
    h.kernel
        .dispatch(KernelCommand::MoveHead {
            addr: addr.clone(),
            op: OpId("restore".into()),
            to: baseline,
            expected_rev: rev,
        })
        .await
        .unwrap();
    let same = c.set(&session, "model", "fixture-A").await;
    assert_eq!(
        same["result"]["configOptions"][0]["currentValue"],
        "fixture-A"
    );
    assert_eq!(h.kernel.snapshot(&addr).unwrap().rev, rev + 1);
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn end_of_input_cancels_the_turn_answers_it_and_returns() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    let id = c
        .call("session/prompt", Client::prompt_params(&session, "hang"))
        .await;
    c.until(|f| f["params"]["update"]["sessionUpdate"] == "agent_thought_chunk")
        .await;
    c.close_input();
    let resp = c.response(&id).await;
    assert_eq!(resp["result"]["stopReason"], "cancelled", "{resp}");
    task.await.unwrap().unwrap();
    let addr = SessionAddr {
        session: session.clone(),
        branch: "main".to_owned(),
    };
    let snap = h.kernel.snapshot(&addr).unwrap();
    assert!(
        snap.run.is_none(),
        "a run outlived its client: {:?}",
        snap.run
    );
    let mut tail = String::new();
    assert_eq!(
        c.rx.read_line(&mut tail).await.unwrap(),
        0,
        "extra output: {tail}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn load_replays_a_persisted_session_before_answering_and_resume_replays_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let first = start(dir.path());
    let (mut c, task) = connect(&first.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    c.prompt(&session, "hello").await;
    c.prompt(&session, "call lookup").await;
    c.close_input();
    task.await.unwrap().unwrap();

    // A second kernel on the same database stands for a new process.
    let second = start(dir.path());
    let (mut c, task) = connect(&second.kernel);
    c.initialize(json!({})).await;
    let mark = c.frames.len();
    let id = c
        .call(
            "session/load",
            json!({ "sessionId": session, "cwd": dir.path(), "mcpServers": [] }),
        )
        .await;
    let resp = c.response(&id).await;
    assert_eq!(resp["result"], json!({ "configOptions": [] }), "{resp}");
    let replay = updates(&c.frames[mark..]);
    let shape: Vec<(String, String)> = replay
        .iter()
        .map(|u| {
            let kind = u["sessionUpdate"].as_str().unwrap().to_owned();
            let detail = match kind.as_str() {
                "tool_call" => u["title"].as_str().unwrap().to_owned(),
                "tool_call_update" => format!("{} {}", u["status"].as_str().unwrap(), tool_text(u)),
                _ => u["content"]["text"].as_str().unwrap().to_owned(),
            };
            (kind, detail)
        })
        .collect();
    let want: Vec<(String, String)> = [
        ("user_message_chunk", "hello"),
        ("agent_thought_chunk", "think"),
        ("agent_message_chunk", "hi there"),
        ("user_message_chunk", "call lookup"),
        ("tool_call", "lookup"),
        ("tool_call_update", "completed lookup result"),
        ("agent_message_chunk", "done"),
    ]
    .iter()
    .map(|(k, d)| ((*k).to_owned(), (*d).to_owned()))
    .collect();
    assert_eq!(shape, want);
    assert!(replay.iter().all(|u| u.get("sessionUpdate").is_some()));
    let replayed_ids: Vec<&Value> = c.frames[mark..]
        .iter()
        .filter(|f| f["method"] == "session/update")
        .map(|f| &f["params"]["sessionId"])
        .collect();
    assert!(replayed_ids.iter().all(|s| **s == json!(session)));

    let calls_before = second.model.seen.lock().unwrap().len();
    let (resp, _) = c.prompt(&session, "hello").await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    assert_eq!(second.model.seen.lock().unwrap().len(), calls_before + 1);
    c.close_input();
    task.await.unwrap().unwrap();

    let (mut c, task) = connect(&second.kernel);
    c.initialize(json!({})).await;
    let mark = c.frames.len();
    let resumed = c
        .result(
            "session/resume",
            json!({ "sessionId": session, "cwd": dir.path(), "mcpServers": [] }),
        )
        .await;
    assert_eq!(resumed, json!({ "configOptions": [] }));
    assert!(
        updates(&c.frames[mark..]).is_empty(),
        "resume replayed history"
    );
    let missing = c
        .call(
            "session/load",
            json!({ "sessionId": "0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b", "cwd": dir.path(), "mcpServers": [] }),
        )
        .await;
    let resp = c.response(&missing).await;
    assert_eq!(resp["error"]["code"], -32002, "{resp}");
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn client_read_text_file_tool_round_trips_through_the_client() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);
    c.initialize(
        json!({ "fs": { "readTextFile": true, "writeTextFile": false }, "terminal": false }),
    )
    .await;
    let session = c.new_session(dir.path()).await;
    let id = c
        .call(
            "session/prompt",
            Client::prompt_params(&session, "call client_read_text_file"),
        )
        .await;
    let read = c.until(|f| is_request(f, "fs/read_text_file")).await;
    assert_eq!(read["params"]["sessionId"], session.as_str());
    let want_path = Client::ws(dir.path()).canonicalize().unwrap().join("notes.txt");
    assert_eq!(read["params"]["path"], want_path.to_str().unwrap());
    c.reply(&read["id"], json!({ "content": "synthetic notes" }))
        .await;
    let resp = c.response(&id).await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    let ups = updates(&c.frames);
    let done = of_kind(&ups, "tool_call_update")
        .into_iter()
        .find(|u| u["status"] == "completed")
        .expect("no completed tool update");
    assert_eq!(tool_text(done), "synthetic notes");
    {
        let seen = h.model.seen.lock().unwrap();
        let names: Vec<&str> = seen[0].tools.iter().map(|t| t.name.as_str()).collect();
        assert!(names.contains(&"client_read_text_file"), "{names:?}");
        assert!(!names.contains(&"client_write_text_file"), "{names:?}");
        assert!(!names.contains(&"client_terminal"), "{names:?}");
        let last = seen.last().unwrap().messages.last().cloned();
        assert!(
            matches!(&last, Some(Message::ToolResult { content, is_error: false, .. }) if content == "synthetic notes"),
            "{last:?}"
        );
    }
    c.close_input();
    task.await.unwrap().unwrap();

    // Paths outside the workspace never reach the client.
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({ "fs": { "readTextFile": true } }))
        .await;
    let session = c.new_session(dir.path()).await;
    for path in ["../outside", "/etc/passwd"] {
        let mark = c.frames.len();
        let (resp, ups) = c
            .prompt(&session, &format!("call client_read_text_file {path}"))
            .await;
        assert_eq!(resp["result"]["stopReason"], "end_turn", "{path}: {resp}");
        assert!(
            !c.frames[mark..]
                .iter()
                .any(|f| is_request(f, "fs/read_text_file")),
            "{path} reached the client"
        );
        let failed = of_kind(&ups, "tool_call_update")
            .into_iter()
            .find(|u| u["status"] == "failed")
            .unwrap_or_else(|| panic!("{path}: no failed update in {ups:#?}"));
        assert!(
            tool_text(failed).contains("leaves the workspace"),
            "{path}: {failed}"
        );
    }
    c.close_input();
    task.await.unwrap().unwrap();

    // A client that offers no file access gets no client tool.
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    c.prompt(&session, "hello").await;
    {
        let seen = h.model.seen.lock().unwrap();
        let names: Vec<&str> = seen
            .last()
            .unwrap()
            .tools
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert!(!names.iter().any(|n| n.starts_with("client_")), "{names:?}");
    }
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bad_frames_get_standard_errors_and_the_connection_keeps_working() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);

    let oversize = format!("{{\"pad\":\"{}\"}}", "x".repeat(16 * 1024 * 1024));
    c.send_line(&oversize).await;
    let framing = c.recv().await;
    assert_eq!(framing["error"]["code"], -32700, "{framing}");
    assert_eq!(framing["id"], Value::Null);

    c.send_line("this is not json").await;
    let parse = c.recv().await;
    assert_eq!(parse["error"]["code"], -32700, "{parse}");
    assert_eq!(parse["id"], Value::Null);

    c.send(json!({ "jsonrpc": "1.0", "id": 8, "method": "initialize", "params": {} }))
        .await;
    let invalid = c.recv().await;
    assert_eq!(invalid["error"]["code"], -32600, "{invalid}");
    assert_eq!(invalid["id"], 8);

    // An unknown notification gets no answer: the next frame belongs to the next request.
    c.notify("nope/notice", json!({})).await;
    c.send(json!({ "jsonrpc": "2.0", "id": "req-a", "method": "nope/missing", "params": {} }))
        .await;
    let missing = c.recv().await;
    assert_eq!(missing["error"]["code"], -32601, "{missing}");
    assert_eq!(missing["id"], "req-a");

    c.send(json!({ "jsonrpc": "2.0", "id": 7, "method": "session/prompt", "params": {} }))
        .await;
    let params = c.recv().await;
    assert_eq!(params["error"]["code"], -32602, "{params}");
    assert_eq!(params["id"], 7);

    c.send(json!({
        "jsonrpc": "2.0",
        "id": "init-1",
        "method": "initialize",
        "params": { "protocolVersion": 1, "clientCapabilities": {} }
    }))
    .await;
    let init = c.recv().await;
    assert_eq!(init["id"], "init-1");
    assert_eq!(init["result"]["protocolVersion"], 1);

    let relative = c
        .call(
            "session/new",
            json!({ "cwd": "relative/dir", "mcpServers": [] }),
        )
        .await;
    assert_eq!(c.response(&relative).await["error"]["code"], -32602);
    let mcp = c
        .call(
            "session/new",
            json!({ "cwd": dir.path(), "mcpServers": [{ "name": "docs", "command": "docs-mcp", "args": [], "env": [] }] }),
        )
        .await;
    let mcp = c.response(&mcp).await;
    assert_eq!(mcp["error"]["code"], -32602, "{mcp}");
    assert_eq!(mcp["error"]["data"]["transport"], "stdio", "{mcp}");
    let session = c.new_session(dir.path()).await;
    for bad in [
        json!({ "type": "image", "data": "not base64", "mimeType": "image/png" }),
        json!({ "type": "image", "data": "AA==", "mimeType": "image/tiff" }),
        json!({ "type": "audio", "data": "AA==", "mimeType": "audio/wav" }),
    ] {
        let refused = c
            .call("session/prompt", json!({ "sessionId": session, "prompt": [bad] }))
            .await;
        assert_eq!(c.response(&refused).await["error"]["code"], -32602);
    }
    let (resp, _) = c.prompt(&session, "hello").await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");

    c.close_input();
    task.await.unwrap().unwrap();
    let mut tail = String::new();
    assert_eq!(
        c.rx.read_line(&mut tail).await.unwrap(),
        0,
        "extra output: {tail}"
    );
    for frame in &c.frames {
        let has = |k: &str| frame.get(k).is_some();
        assert!(
            has("method") || has("result") || has("error"),
            "frame is neither message nor response: {frame}"
        );
    }
}

const MCP_BEARER: &str = "Bearer fictional-mcp-token-91f6";
const MCP_SESSION: &str = "fictional-mcp-session-8c14";

#[derive(Default)]
struct MockMcp {
    calls: Mutex<Vec<Value>>,
    init_started: Notify,
    tool_started: Notify,
    hang_init: bool,
    sse_init: bool,
    second_page: Option<&'static str>,
}

fn open_sse(text: String) -> Response {
    use futures_util::StreamExt;
    let first = futures_util::stream::once(async move { Ok::<_, Infallible>(text) });
    let stream = first.chain(futures_util::stream::pending());
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        Body::from_stream(stream),
    )
        .into_response()
}

async fn mcp_endpoint(
    State(mock): State<Arc<MockMcp>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    assert_eq!(headers[header::AUTHORIZATION], MCP_BEARER);
    assert_eq!(
        headers[header::ACCEPT],
        "application/json, text/event-stream"
    );
    assert_eq!(body["jsonrpc"], "2.0");
    mock.calls.lock().unwrap().push(body.clone());
    let method = body["method"].as_str().unwrap();
    if method == "initialize" {
        assert_eq!(body["params"]["protocolVersion"], "2025-11-25");
        assert!(!headers.contains_key("mcp-session-id"));
        mock.init_started.notify_one();
        if mock.hang_init {
            return open_sse(": waiting\n\n".to_owned());
        }
        let reply = json!({
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "mock", "version": "1" },
            },
        });
        let mut response = if mock.sse_init {
            open_sse(format!(
                "id: 0\r\ndata: \r\n\r\n: waiting\r\n\r\ndata: {{\"jsonrpc\":\"2.0\",\
                 \"method\":\"notifications/message\"}}\r\n\r\nevent: message\r\ndata: {reply}\r\n\r\n"
            ))
        } else {
            Json(reply).into_response()
        };
        response
            .headers_mut()
            .insert("mcp-session-id", MCP_SESSION.parse().unwrap());
        if mock.sse_init {
            response
                .headers_mut()
                .insert("mcp-protocol-version", "2025-06-18".parse().unwrap());
        }
        return response;
    }
    assert_eq!(headers["mcp-session-id"], MCP_SESSION);
    assert_eq!(headers["mcp-protocol-version"], "2025-06-18");
    let spec = |name: &str| {
        json!({
            "name": name,
            "description": format!("mock {name}"),
            "inputSchema": { "type": "object", "properties": { "query": { "type": "string" } } },
        })
    };
    let result = match method {
        "notifications/initialized" => {
            assert!(body.get("id").is_none());
            return StatusCode::ACCEPTED.into_response();
        }
        "tools/list" if body["params"]["cursor"].is_null() => {
            json!({ "tools": [spec("echo")], "nextCursor": "second-page" })
        }
        "tools/list" => {
            assert_eq!(body["params"]["cursor"], "second-page");
            match mock.second_page {
                Some("cycle") => json!({ "tools": [], "nextCursor": "second-page" }),
                Some(name) => json!({ "tools": [spec(name)] }),
                None => json!({ "tools": [spec("fail"), spec("hang")] }),
            }
        }
        "tools/call" => match body["params"]["name"].as_str().unwrap() {
            "echo" => {
                assert_eq!(body["params"]["arguments"], json!({ "query": "sample" }));
                json!({ "content": [
                    { "type": "text", "text": "echoed" },
                    { "type": "text", "text": "again" },
                ] })
            }
            "fail" => json!({
                "content": [{ "type": "text", "text": format!("remote refused {MCP_BEARER}") }],
                "isError": true,
            }),
            "hang" => {
                mock.tool_started.notify_one();
                return open_sse(": waiting\n\n".to_owned());
            }
            _ => panic!("unexpected tool name"),
        },
        _ => panic!("unexpected MCP method {method}"),
    };
    let reply = json!({ "jsonrpc": "2.0", "id": body["id"], "result": result });
    if method == "tools/call" && mock.sse_init {
        open_sse(format!("data: {reply}\n\n"))
    } else {
        Json(reply).into_response()
    }
}

async fn run_mcp(mock: Arc<MockMcp>) -> (String, oneshot::Sender<()>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let app = Router::new()
        .route("/mcp", post(mcp_endpoint))
        .with_state(mock);
    let (stop, stopped) = oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });
    (url, stop, server)
}

fn mcp_servers(url: &str, list: bool) -> Value {
    let headers = if list {
        json!([{ "name": "Authorization", "value": MCP_BEARER }])
    } else {
        json!({ "Authorization": MCP_BEARER })
    };
    json!([{ "type": "http", "name": "docs", "url": url, "headers": headers }])
}

fn main_addr(session: &str) -> SessionAddr {
    SessionAddr {
        session: session.to_owned(),
        branch: "main".to_owned(),
    }
}

fn assert_mcp_credentials_absent(dir: &Path) {
    use rusqlite::types::ValueRef;
    let conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    let mut tables = conn
        .prepare("SELECT name FROM sqlite_schema WHERE type = 'table'")
        .unwrap();
    let names = tables.query_map([], |row| row.get::<_, String>(0)).unwrap();
    for name in names {
        let name = name.unwrap();
        let escaped = name.replace('"', "\"\"");
        let mut table = conn
            .prepare(&format!("SELECT * FROM \"{escaped}\""))
            .unwrap();
        let width = table.column_count();
        let mut rows = table.query([]).unwrap();
        while let Some(row) = rows.next().unwrap() {
            for col in 0..width {
                if let ValueRef::Text(data) | ValueRef::Blob(data) = row.get_ref(col).unwrap() {
                    for secret in ["fictional-mcp-token-91f6", MCP_SESSION] {
                        assert!(
                            !data
                                .windows(secret.len())
                                .any(|part| part == secret.as_bytes()),
                            "MCP credential stored in table {name}, column {col}"
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn http_mcp_tools_page_and_run_through_the_guard_with_turn_usage() {
    for mode in [PermissionMode::Ask, PermissionMode::FullAccess] {
        let dir = tempfile::tempdir().unwrap();
        let h = start_with_mode(dir.path(), mode);
        let is_ask = mode == PermissionMode::Ask;
        let mock = Arc::new(MockMcp {
            sse_init: is_ask,
            ..MockMcp::default()
        });
        let (url, stop, server) = run_mcp(mock.clone()).await;
        let (mut c, task) = connect(&h.kernel);
        let init = c.initialize(json!({})).await;
        assert_eq!(
            init["agentCapabilities"]["mcpCapabilities"],
            json!({ "http": true, "sse": false })
        );
        let opened = c
            .result(
                "session/new",
                json!({
                    "cwd": Client::ws(dir.path()),
                    "mcpServers": mcp_servers(&url, is_ask),
                }),
            )
            .await;
        assert_eq!(opened["configOptions"], json!([]));
        let session = opened["sessionId"].as_str().unwrap();
        let tool = h
            .registry
            .pin(&main_addr(session))
            .tool("mcp__docs__echo")
            .unwrap();
        assert_eq!(tool.spec().class, ExecClass::Mcp);
        assert_eq!(
            tool.spec().parameters["properties"]["query"]["type"],
            "string"
        );
        let id = c
            .call(
                "session/prompt",
                Client::prompt_params(session, "mcp chain"),
            )
            .await;
        let start = c.frames.len();
        if is_ask {
            for (name, calls_before_approval) in [("echo", 4), ("fail", 5)] {
                let ask = c
                    .until(|f| is_request(f, "session/request_permission"))
                    .await;
                assert_eq!(ask["params"]["sessionId"], session);
                assert_eq!(
                    ask["params"]["toolCall"]["title"],
                    format!("mcp__docs__{name}")
                );
                assert_eq!(mock.calls.lock().unwrap().len(), calls_before_approval);
                c.reply(
                    &ask["id"],
                    json!({
                        "outcome": { "outcome": "selected", "optionId": "allow_once" }
                    }),
                )
                .await;
            }
        }
        let resp = c.response(&id).await;
        assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
        assert_eq!(
            resp["result"]["usage"],
            json!({
                "inputTokens": 60,
                "outputTokens": 15,
                "cachedReadTokens": 18,
                "cachedWriteTokens": 21,
                "totalTokens": 114,
            })
        );
        assert_eq!(resp["result"]["_meta"]["vesperforge.dev/usage"]["used"], 57);
        let updates = updates(&c.frames[start..]);
        assert_eq!(
            joined(&updates, "agent_message_chunk"),
            "saw the MCP failure"
        );
        let ended: Vec<_> = of_kind(&updates, "tool_call_update")
            .into_iter()
            .filter(|u| u.get("content").is_some())
            .map(|u| (u["status"].as_str().unwrap(), tool_text(u)))
            .collect();
        assert_eq!(
            ended,
            [
                ("completed", "echoed\nagain"),
                ("failed", "remote refused [redacted]")
            ]
        );
        assert_eq!(
            c.frames[start..]
                .iter()
                .filter(|f| is_request(f, "session/request_permission"))
                .count(),
            if is_ask { 2 } else { 0 },
        );
        assert_eq!(
            mock.calls
                .lock()
                .unwrap()
                .iter()
                .map(|v| v["method"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "initialize",
                "notifications/initialized",
                "tools/list",
                "tools/list",
                "tools/call",
                "tools/call"
            ],
        );
        assert_mcp_credentials_absent(dir.path());
        c.close_input();
        task.await.unwrap().unwrap();
        stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .unwrap()
            .unwrap();
    }
}

#[tokio::test]
async fn http_mcp_reattach_and_disconnect_close_only_their_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let h = start_with_mode(dir.path(), PermissionMode::FullAccess);
    let mock = Arc::new(MockMcp::default());
    let (url, stop, server) = run_mcp(mock.clone()).await;
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let opened = c
        .result(
            "session/new",
            json!({
                "cwd": Client::ws(dir.path()),
                "mcpServers": mcp_servers(&url, true),
            }),
        )
        .await;
    let session = opened["sessionId"].as_str().unwrap();
    let addr = main_addr(session);
    let other = c.new_session(dir.path()).await;
    assert!(
        h.registry
            .pin(&main_addr(&other))
            .tool("mcp__docs__hang")
            .is_none()
    );
    let old = h.registry.pin(&addr).tool("mcp__docs__hang").unwrap();

    let prompt = c
        .call(
            "session/prompt",
            Client::prompt_params(session, "call mcp__docs__hang"),
        )
        .await;
    tokio::time::timeout(Duration::from_secs(10), mock.tool_started.notified())
        .await
        .unwrap();
    let resume = c
        .call("session/resume", json!({ "sessionId": session }))
        .await;
    let mark = c.frames.len();
    let resumed = c.response(&resume).await;
    assert_eq!(resumed["result"]["configOptions"], json!([]), "{resumed}");
    let ended = c.frames[mark..]
        .iter()
        .find(|f| is_response(f, &prompt))
        .unwrap();
    assert_eq!(ended["result"]["stopReason"], "cancelled");
    assert!(h.registry.pin(&addr).tool("mcp__docs__hang").is_none());

    let (mut next, next_task) = connect(&h.kernel);
    next.initialize(json!({})).await;
    next.result(
        "session/load",
        json!({
            "sessionId": session,
            "cwd": dir.path(),
            "mcpServers": mcp_servers(&url, false),
        }),
    )
    .await;
    let current = h.registry.pin(&addr).tool("mcp__docs__hang").unwrap();
    let stale = c
        .call(
            "session/prompt",
            Client::prompt_params(session, "call mcp__docs__hang"),
        )
        .await;
    assert_eq!(c.response(&stale).await["error"]["code"], -32602);
    c.close_input();
    task.await.unwrap().unwrap();
    assert!(h.registry.pin(&addr).tool("mcp__docs__hang").is_some());
    let mark = mock.calls.lock().unwrap().len();
    let ctx = ToolCtx {
        caller_env: None,
        workspace: dir.path().to_owned(),
        run: RunPolicy::HOST,
    };
    assert_eq!(
        old.call(json!({}), &ctx).await,
        ToolOutput::error("MCP session closed")
    );
    assert_eq!(mock.calls.lock().unwrap().len(), mark);

    let prompt = next
        .call(
            "session/prompt",
            Client::prompt_params(session, "call mcp__docs__hang"),
        )
        .await;
    tokio::time::timeout(Duration::from_secs(10), mock.tool_started.notified())
        .await
        .unwrap();
    next.close_input();
    assert_eq!(
        next.response(&prompt).await["result"]["stopReason"],
        "cancelled"
    );
    next_task.await.unwrap().unwrap();
    assert!(h.registry.pin(&addr).tool("mcp__docs__hang").is_none());
    let mark = mock.calls.lock().unwrap().len();
    assert_eq!(
        current.call(json!({}), &ctx).await,
        ToolOutput::error("MCP session closed")
    );
    assert_eq!(mock.calls.lock().unwrap().len(), mark);
    stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn http_mcp_discovery_is_cancelled_on_disconnect() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let mock = Arc::new(MockMcp {
        hang_init: true,
        ..MockMcp::default()
    });
    let (url, stop, server) = run_mcp(mock.clone()).await;
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let open = c
        .call(
            "session/new",
            json!({
                "cwd": Client::ws(dir.path()),
                "mcpServers": mcp_servers(&url, false),
            }),
        )
        .await;
    tokio::time::timeout(Duration::from_secs(10), mock.init_started.notified())
        .await
        .unwrap();
    c.close_input();
    assert_eq!(
        c.response(&open).await["error"]["message"],
        "the client disconnected"
    );
    task.await.unwrap().unwrap();
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    assert_eq!(
        conn.query_row("SELECT count(*) FROM session", [], |row| row
            .get::<_, i64>(0))
            .unwrap(),
        0
    );
    stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn unsupported_mcp_transports_get_invalid_params_on_each_attach_method() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path());
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    for method in ["session/new", "session/load", "session/resume"] {
        for transport in ["sse", "stdio", "unknown"] {
            let req = c
                .call(
                    method,
                    json!({
                        "sessionId": session,
                        "cwd": dir.path(),
                        "mcpServers": [{ "type": transport, "name": "docs" }],
                    }),
                )
                .await;
            let error = c.response(&req).await["error"].clone();
            assert_eq!(error["code"], -32602, "{error}");
            assert_eq!(error["data"]["transport"], transport, "{error}");
        }
    }
    c.close_input();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn invalid_mcp_discovery_never_publishes_a_partial_tool_set() {
    for (second_page, code, message) in [
        ("", -32602, "invalid or duplicate MCP tool name"),
        ("echo", -32602, "invalid or duplicate MCP tool name"),
        ("cycle", -32000, "repeated tool list cursor"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let h = start(dir.path());
        let mock = Arc::new(MockMcp {
            second_page: Some(second_page),
            ..MockMcp::default()
        });
        let (url, stop, server) = run_mcp(mock).await;
        let (mut c, task) = connect(&h.kernel);
        c.initialize(json!({})).await;
        let session = c.new_session(dir.path()).await;
        let resume = c
            .call(
                "session/resume",
                json!({
                    "sessionId": session,
                    "mcpServers": mcp_servers(&url, false),
                }),
            )
            .await;
        let error = c.response(&resume).await["error"].clone();
        assert_eq!(error["code"], code, "{error}");
        assert!(
            error["message"].as_str().unwrap().contains(message),
            "{error}"
        );
        assert!(
            h.registry
                .pin(&main_addr(&session))
                .tool("mcp__docs__echo")
                .is_none()
        );
        assert_eq!(
            c.prompt(&session, "hello").await.0["result"]["stopReason"],
            "end_turn"
        );
        c.close_input();
        task.await.unwrap().unwrap();
        stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .unwrap()
            .unwrap();
    }
}

#[tokio::test]
async fn acp_restores_full_tool_result_body_above_snapshot_preview_limit() {
    struct BigReadTool {
        spec: ToolSpec,
        payload: String,
    }
    impl Tool for BigReadTool {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }
        fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
            let text = self.payload.clone();
            Box::pin(async move { ToolOutput::ok(text) })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let payload = format!("{}TAIL-MARKER-9999\n", "0123456789abcdef".repeat(400));
    assert!(payload.len() > 4 * 1024);
    let h = start_with_contributions(
        dir.path(),
        PermissionMode::Ask,
        vec![Contribution {
            plugin_id: "test.big_read".to_owned(),
            origin: Origin::Core,
            order: 10,
            item: Item::Tool(Arc::new(BigReadTool {
                spec: ToolSpec {
                    name: "big_read".to_owned(),
                    description: "returns >4 KiB output".to_owned(),
                    parameters: json!({ "type": "object", "properties": {} }),
                    class: ExecClass::Read,
                },
                payload: payload.clone(),
            })),
        }],
    );
    let (mut c, task) = connect(&h.kernel);
    c.initialize(json!({})).await;
    let session = c.new_session(dir.path()).await;
    let (resp, updates) = c.prompt(&session, "call big_read").await;
    assert_eq!(resp["result"]["stopReason"], "end_turn");
    let saw_full = updates
        .iter()
        .any(|u| u.to_string().contains("TAIL-MARKER-9999"));
    assert!(
        saw_full,
        "ACP must receive full untruncated tool output beyond 4 KiB preview limit: {updates:#?}"
    );
    c.close_input();
    task.await.unwrap().unwrap();
}
