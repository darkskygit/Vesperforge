//! Wire contracts of the ACP front end, run over in-memory pipes against a scripted model.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};
use tokio::task::JoinHandle;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{
    BoxFuture, Contribution, Item, Origin, Registry, Tool, ToolCtx, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{KernelConfig, SessionKernel};
use vf_harness_proto::tree::{ExecClass, SessionAddr};

/// Answers by the last message: `hello` streams a thought and a message, `call <tool> [path]`
/// asks for one call, `hang` streams a thought and never finishes, a tool result gets `done` without
/// streaming.
#[derive(Default)]
struct ScriptModel {
    seen: Mutex<Vec<ModelRequest>>,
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
}

/// Built-in tools and guard in `ask` mode, plus `lookup` (a read) and `probe` (a shell call that
/// the core guard sends to a human).
fn start(dir: &Path) -> Harness {
    let model = Arc::new(ScriptModel::default());
    let lookup = Counter::new("lookup", ExecClass::Read, "lookup result");
    let probe = Counter::new("probe", ExecClass::Shell, "probed");
    let mut contribs = builtin::core_contributions(PermissionMode::Ask);
    for tool in [lookup, probe.clone()] {
        contribs.push(Contribution {
            origin: Origin::Core,
            plugin_id: "test".to_owned(),
            order: 0,
            item: Item::Tool(tool),
        });
    }
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.to_path_buf(),
        model: model.clone(),
        registry: Arc::new(Registry::new(contribs)),
    })
    .unwrap();
    Harness {
        kernel,
        model,
        probe,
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

    async fn initialize(&mut self, caps: Value) -> Value {
        self.result(
            "initialize",
            json!({ "protocolVersion": 1, "clientCapabilities": caps }),
        )
        .await
    }

    async fn new_session(&mut self, cwd: &Path) -> String {
        let result = self
            .result("session/new", json!({ "cwd": cwd, "mcpServers": [] }))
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
    updates.iter().filter(|u| u["sessionUpdate"] == kind).collect()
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
    assert_eq!(init["agentCapabilities"]["promptCapabilities"]["image"], false);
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
    let names: Vec<&str> = statuses.iter().map(|u| u["status"].as_str().unwrap()).collect();
    assert_eq!(names, ["in_progress", "completed"]);
    assert_eq!(tool_text(statuses[1]), "lookup result");
    // A message the model did not stream still reaches the client once, after the tool.
    assert_eq!(joined(&ups, "agent_message_chunk"), "done");
    let call_at = ups.iter().position(|u| u["sessionUpdate"] == "tool_call").unwrap();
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
    let cases = [("allow_once", 1, "completed", "probed"), ("reject_once", 1, "failed", "Denied by the user")];
    for (option, runs, status, output) in cases {
        let mark = c.frames.len();
        let id = c
            .call("session/prompt", Client::prompt_params(&session, "call probe"))
            .await;
        let ask = c.until(|f| is_request(f, "session/request_permission")).await;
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

    c.notify("session/cancel", json!({ "sessionId": session })).await;
    let resp = c.response(&id).await;
    assert_eq!(resp["result"]["stopReason"], "cancelled", "{resp}");

    let (resp, _) = c.prompt(&session, "hello").await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");

    // A cancel sent right behind its prompt, before any update, still stops the turn.
    let id = c
        .call("session/prompt", Client::prompt_params(&session, "hang"))
        .await;
    c.notify("session/cancel", json!({ "sessionId": session })).await;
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
    let ask = c.until(|f| is_request(f, "session/request_permission")).await;
    assert_eq!(ask["params"]["toolCall"]["kind"], "execute");
    c.reply(
        &ask["id"],
        json!({ "outcome": { "outcome": "selected", "optionId": "allow_once" } }),
    )
    .await;
    let create = c.until(|f| is_request(f, "terminal/create")).await;
    assert_eq!(create["params"]["command"], "echo");
    assert_eq!(create["params"]["args"], json!(["hi"]));
    assert_eq!(create["params"]["cwd"], dir.path().to_str().unwrap());
    c.reply(&create["id"], json!({ "terminalId": "term-1" })).await;
    let wait = c.until(|f| is_request(f, "terminal/wait_for_exit")).await;
    assert_eq!(wait["params"]["terminalId"], "term-1");
    c.reply(&wait["id"], json!({ "exitCode": 0, "signal": null })).await;
    let output = c.until(|f| is_request(f, "terminal/output")).await;
    c.reply(&output["id"], json!({ "output": "hi\n", "truncated": false }))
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
    let kills = c.frames.iter().filter(|f| is_request(f, "terminal/kill")).count();
    assert_eq!(kills, 0, "a command that exited was killed");

    // A cancel while the command runs kills it, releases it and closes its call as failed.
    let mark = c.frames.len();
    let id = c
        .call(
            "session/prompt",
            Client::prompt_params(&session, "call client_terminal"),
        )
        .await;
    let ask = c.until(|f| is_request(f, "session/request_permission")).await;
    c.reply(
        &ask["id"],
        json!({ "outcome": { "outcome": "selected", "optionId": "allow_once" } }),
    )
    .await;
    let create = c.until(|f| is_request(f, "terminal/create")).await;
    c.reply(&create["id"], json!({ "terminalId": "term-2" })).await;
    c.until(|f| is_request(f, "terminal/wait_for_exit")).await;
    c.notify("session/cancel", json!({ "sessionId": session })).await;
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
                "params": { "cwd": dir.path(), "mcpServers": [] } }),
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
    assert_eq!(ids, [&json!(1), &json!(2), &json!(3), &json!(4)]);
    assert_eq!(responses[3]["result"]["stopReason"], "end_turn");
    {
        let seen = h.model.seen.lock().unwrap();
        let names: Vec<&str> = seen.last().unwrap().tools.iter().map(|t| t.name.as_str()).collect();
        assert!(names.contains(&"client_read_text_file"), "{names:?}");
    }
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
    assert!(snap.run.is_none(), "a run outlived its client: {:?}", snap.run);
    let mut tail = String::new();
    assert_eq!(c.rx.read_line(&mut tail).await.unwrap(), 0, "extra output: {tail}");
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
    assert_eq!(resp["result"], json!({}), "{resp}");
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
    assert_eq!(resumed, json!({}));
    assert!(updates(&c.frames[mark..]).is_empty(), "resume replayed history");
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
    c.initialize(json!({ "fs": { "readTextFile": true, "writeTextFile": false }, "terminal": false }))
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
    let want_path = dir.path().canonicalize().unwrap().join("notes.txt");
    assert_eq!(read["params"]["path"], want_path.to_str().unwrap());
    c.reply(&read["id"], json!({ "content": "synthetic notes" })).await;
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
    c.initialize(json!({ "fs": { "readTextFile": true } })).await;
    let session = c.new_session(dir.path()).await;
    for path in ["../outside", "/etc/passwd"] {
        let mark = c.frames.len();
        let (resp, ups) = c
            .prompt(&session, &format!("call client_read_text_file {path}"))
            .await;
        assert_eq!(resp["result"]["stopReason"], "end_turn", "{path}: {resp}");
        assert!(
            !c.frames[mark..].iter().any(|f| is_request(f, "fs/read_text_file")),
            "{path} reached the client"
        );
        let failed = of_kind(&ups, "tool_call_update")
            .into_iter()
            .find(|u| u["status"] == "failed")
            .unwrap_or_else(|| panic!("{path}: no failed update in {ups:#?}"));
        assert!(tool_text(failed).contains("leaves the workspace"), "{path}: {failed}");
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
        let names: Vec<&str> = seen.last().unwrap().tools.iter().map(|t| t.name.as_str()).collect();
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
        .call("session/new", json!({ "cwd": "relative/dir", "mcpServers": [] }))
        .await;
    assert_eq!(c.response(&relative).await["error"]["code"], -32602);
    let mcp = c
        .call(
            "session/new",
            json!({ "cwd": dir.path(), "mcpServers": [{ "name": "docs", "command": "docs-mcp", "args": [], "env": [] }] }),
        )
        .await;
    let mcp = c.response(&mcp).await;
    assert_eq!(mcp["error"]["data"]["lacks"], "tools", "{mcp}");
    let session = c.new_session(dir.path()).await;
    let image = c
        .call(
            "session/prompt",
            json!({ "sessionId": session, "prompt": [{ "type": "image", "data": "AA==", "mimeType": "image/png" }] }),
        )
        .await;
    assert_eq!(c.response(&image).await["error"]["code"], -32602);
    let (resp, _) = c.prompt(&session, "hello").await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");

    c.close_input();
    task.await.unwrap().unwrap();
    let mut tail = String::new();
    assert_eq!(c.rx.read_line(&mut tail).await.unwrap(), 0, "extra output: {tail}");
    for frame in &c.frames {
        let has = |k: &str| frame.get(k).is_some();
        assert!(
            has("method") || has("result") || has("error"),
            "frame is neither message nor response: {frame}"
        );
    }
}
