use std::future::pending;
use std::io;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::{Json, Router, extract::State, response::IntoResponse, routing::post};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader, DuplexStream};
use tokio::sync::Notify;
use vf_harness::builtin::{core_contributions, guard::PermissionMode};
use vf_harness::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use vf_harness::ext::{
    BoxFuture, Contribution, Item, Origin, Registry, Tool, ToolCtx, ToolOutput, ToolSpec,
};
use vf_harness::front::{acp, cli, daemon};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq, Usage,
};
use vf_harness::kernel::{Cursor, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::fold::RunFold;
use vf_harness_proto::tree::{ExecClass, OpId, SessionAddr};

const TOOL_CALLS: usize = 301;

#[derive(Default)]
struct ModelFixture {
    cancelled: Arc<Notify>,
    budget_steps: AtomicUsize,
}

struct Running(Arc<Notify>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

impl Model for ModelFixture {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            if matches!(req.messages.last(), Some(Message::ToolResult { call_id, .. }) if call_id == "broken") {
                let _running = Running(self.cancelled.clone());
                pending::<()>().await;
            }
            let text = match req.messages.last() {
                Some(Message::User { text, .. }) => text.as_str(),
                _ => "",
            };
            let mut turn = ModelTurn {
                text: "finished".into(),
                ..ModelTurn::default()
            };
            if !req.disable_tool_calls && (text == "budget" ||
                matches!(req.messages.last(), Some(Message::ToolResult { call_id, .. }) if call_id.starts_with("budget-")))
            {
                let step = self.budget_steps.fetch_add(1, Ordering::Relaxed);
                if step < 4 {
                    turn.tool_calls.push(ToolCallReq {
                        call_id: format!("budget-{step}"),
                        name: "large_result".into(),
                        args: json!({}),
                        thought: None,
                    });
                }
                return Ok(turn);
            }
            match text {
                "hang" => {
                    let _running = Running(self.cancelled.clone());
                    sink(Delta::Reasoning("parked in model".into()));
                    pending::<()>().await;
                }
                "approve" => {
                    turn.text.clear();
                    turn.tool_calls.push(ToolCallReq {
                        call_id: "outside".into(),
                        name: "probe".into(),
                        args: json!({}),
                        thought: None,
                    });
                }
                "large" | "broken" => {
                    turn.tool_calls.push(ToolCallReq {
                        call_id: text.into(),
                        name: "large_result".into(),
                        args: json!({}),
                        thought: None,
                    });
                }
                "child" => turn.usage = counts(11),
                _ => turn.usage = counts(3),
            }
            Ok(turn)
        })
    }
}

fn counts(base: u64) -> Usage {
    Usage {
        input: Some(base),
        output: Some(base + 1),
        cache_read: Some(base + 2),
        cache_write: Some(base + 3),
        ..Usage::default()
    }
}

struct SpawnOnce(Mutex<bool>);

impl LoopDriver for SpawnOnce {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            Ok(match input.phase {
                DriverPhase::Ready
                    if input.depth == 0
                        && !std::mem::replace(&mut *self.0.lock().unwrap(), true) =>
                {
                    Directive::SpawnSubtask {
                        prompt: "child".into(),
                    }
                }
                DriverPhase::Ready => Directive::CallModel {},
                DriverPhase::ToolsPending => Directive::RunTools {},
                DriverPhase::ModelComplete => Directive::Finish {},
            })
        })
    }
}

struct Probe(ToolSpec);

impl Tool for Probe {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async {
            if self.0.name == "large_result" {
                ToolOutput::ok("x".repeat(5000))
            } else {
                ToolOutput::ok("probe completed")
            }
        })
    }
}

fn workspace(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("workspace");
    std::fs::create_dir_all(&path).unwrap();
    path.canonicalize().unwrap()
}

fn kernel(dir: &Path, nested: bool) -> (SessionKernel, Arc<ModelFixture>) {
    let mut contributions = core_contributions(PermissionMode::Ask);
    contributions.push(Contribution {
        origin: Origin::Core,
        plugin_id: "fixture".into(),
        order: 0,
        item: Item::Tool(Arc::new(Probe(ToolSpec {
            name: "probe".into(),
            description: "test approval".into(),
            parameters: json!({"type":"object"}),
            class: ExecClass::Shell,
        }))),
    });
    contributions.push(Contribution {
        origin: Origin::Core,
        plugin_id: "fixture".into(),
        order: 0,
        item: Item::Tool(Arc::new(Probe(ToolSpec {
            name: "large_result".into(),
            description: "large result fixture".into(),
            parameters: json!({"type":"object"}),
            class: ExecClass::Read,
        }))),
    });
    if nested {
        contributions.push(Contribution {
            origin: Origin::UserGlobal,
            plugin_id: "fixture".into(),
            order: 0,
            item: Item::Driver(Arc::new(SpawnOnce(Mutex::new(false)))),
        });
    }
    let model = Arc::new(ModelFixture::default());
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.join("data"),
        model: model.clone(),
        registry: Arc::new(Registry::new(contributions)),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    (kernel, model)
}

struct ObservedWriter(DuplexStream, Arc<Notify>);

impl AsyncWrite for ObservedWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let result = Pin::new(&mut self.0).poll_write(cx, buf);
        if result.is_pending() {
            self.1.notify_one();
        }
        result
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

struct Client {
    input: DuplexStream,
    output: BufReader<DuplexStream>,
}

impl Client {
    async fn send(&mut self, frame: Value) {
        self.input
            .write_all(format!("{frame}\n").as_bytes())
            .await
            .unwrap();
    }

    async fn call(&mut self, id: u64, method: &str, params: Value) {
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
            .await;
    }

    async fn read(&mut self) -> Value {
        let mut line = String::new();
        assert_ne!(self.output.read_line(&mut line).await.unwrap(), 0);
        serde_json::from_str(&line).unwrap()
    }

    async fn until(&mut self, predicate: impl Fn(&Value) -> bool) -> Value {
        loop {
            let value = self.read().await;
            if predicate(&value) {
                return value;
            }
        }
    }

    async fn result(&mut self, id: u64) -> Value {
        let reply = self
            .until(|value| value["id"] == id && value.get("method").is_none())
            .await;
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"].clone()
    }

    async fn new_session(&mut self, id: u64, workspace: &Path) -> String {
        self.call(id, "session/new", json!({"cwd":workspace,"mcpServers":[]}))
            .await;
        self.result(id).await["sessionId"]
            .as_str()
            .unwrap()
            .to_owned()
    }

    async fn prompt(&mut self, id: u64, session: &str, text: &str) {
        self.call(
            id,
            "session/prompt",
            json!({"sessionId":session,"prompt":[{"type":"text","text":text}]}),
        )
        .await;
    }
}

fn connect(
    kernel: &SessionKernel,
    capacity: usize,
) -> (Client, Arc<Notify>, tokio::task::JoinHandle<io::Result<()>>) {
    let (input, agent_input) = tokio::io::duplex(64 * 1024);
    let (agent_output, output) = tokio::io::duplex(capacity);
    let blocked = Arc::new(Notify::new());
    let task = tokio::spawn(acp::serve(
        kernel.clone(),
        BufReader::new(agent_input),
        ObservedWriter(agent_output, blocked.clone()),
    ));
    (
        Client {
            input,
            output: BufReader::new(output),
        },
        blocked,
        task,
    )
}

fn seed_history(dir: &Path, session: &str) {
    let mut conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    let tx = conn.transaction().unwrap();
    let session_id: i64 = tx
        .query_row("SELECT id FROM session WHERE uid = ?1", [session], |row| {
            row.get(0)
        })
        .unwrap();
    let mut parent = None;
    for i in 0..TOOL_CALLS {
        let call = format!("call-{i}");
        tx.execute(
            "INSERT INTO node (session_id, parent_id, kind, call_id, body, meta_json, created_ms)
             VALUES (?1, ?2, 'tool_call', ?3, '{}', '{\"tool\":\"lookup\",\"args\":{}}', 1)",
            rusqlite::params![session_id, parent, call],
        )
        .unwrap();
        let call_node = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO node (session_id, parent_id, kind, call_id, call_node_id, body, created_ms)
             VALUES (?1, ?2, 'tool_result', ?3, ?2, ?4, 1)",
            rusqlite::params![session_id, call_node, call, format!("result {i}")],
        ).unwrap();
        parent = Some(tx.last_insert_rowid());
    }
    tx.execute(
        "UPDATE branch SET head_node_id = ?2 WHERE session_id = ?1 AND id = 'main'",
        rusqlite::params![session_id, parent],
    )
    .unwrap();
    tx.commit().unwrap();
}

#[tokio::test(start_paused = true)]
async fn slow_client_gets_every_history_frame_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, _) = kernel(dir.path(), false);
    let (mut client, blocked, task) = connect(&kernel, 512);
    let session = client.new_session(1, &workspace(dir.path())).await;
    seed_history(dir.path(), &session);
    client
        .call(
            2,
            "session/load",
            json!({"sessionId":session,"mcpServers":[]}),
        )
        .await;
    blocked.notified().await;
    for i in 0..TOOL_CALLS {
        if i % 10 == 0 {
            tokio::time::advance(Duration::from_secs(20)).await;
        }
        let call = client.read().await;
        let result = client.read().await;
        assert_eq!(call["params"]["update"]["sessionUpdate"], "tool_call");
        assert_eq!(
            result["params"]["update"]["sessionUpdate"],
            "tool_call_update"
        );
        assert_eq!(result["params"]["update"]["status"], "completed");
        assert_eq!(
            result["params"]["update"]["toolCallId"],
            call["params"]["update"]["toolCallId"]
        );
        assert!(
            result.to_string().contains(&format!("result {i}\"")),
            "{result}"
        );
    }
    assert_eq!(client.read().await["id"], 2);
    client.input.shutdown().await.unwrap();
    task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn stalled_client_disconnects_and_cancels_the_other_active_run() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, model) = kernel(dir.path(), false);
    let (mut client, blocked, task) = connect(&kernel, 512);
    let active = client.new_session(1, &workspace(dir.path())).await;
    let history = client.new_session(2, &workspace(dir.path())).await;
    seed_history(dir.path(), &history);
    client.prompt(3, &active, "hang").await;
    client
        .until(|frame| frame.to_string().contains("parked in model"))
        .await;
    client
        .call(
            4,
            "session/load",
            json!({"sessionId":history,"mcpServers":[]}),
        )
        .await;
    blocked.notified().await;
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_secs(29)).await;
    assert!(!task.is_finished());
    tokio::time::advance(Duration::from_secs(2)).await;
    let error = task.await.unwrap().unwrap_err();
    assert!(acp::is_outbox_stalled(&error));
    assert_eq!(
        error.to_string(),
        "the client stopped reading, closing the connection"
    );
    model.cancelled.notified().await;
}

#[tokio::test(start_paused = true)]
async fn stalled_bridge_closes_its_daemon_socket() {
    let (daemon, mut remote) = tokio::net::UnixStream::pair().unwrap();
    let (_input, client_input) = tokio::io::duplex(128);
    let (client_output, _unread) = tokio::io::duplex(128);
    let blocked = Arc::new(Notify::new());
    let bridge = tokio::spawn(daemon::bridge_acp(
        BufReader::new(daemon),
        client_input,
        ObservedWriter(client_output, blocked.clone()),
        pending(),
    ));
    // A partial queue may stay idle indefinitely.
    remote
        .write_all(format!("{}\n", "x".repeat(256)).as_bytes())
        .await
        .unwrap();
    blocked.notified().await;
    tokio::time::advance(Duration::from_secs(31)).await;
    assert!(!bridge.is_finished());
    remote
        .write_all(b"x\n".repeat(514).as_slice())
        .await
        .unwrap();
    // Give the relay's ready socket read a turn to fill its queue.
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_secs(29)).await;
    assert!(!bridge.is_finished());
    tokio::time::advance(Duration::from_secs(2)).await;
    let error = bridge.await.unwrap().unwrap_err();
    assert!(acp::is_outbox_stalled(&error));
    use tokio::io::AsyncReadExt;
    assert_eq!(remote.read(&mut [0]).await.unwrap(), 0);
}

#[derive(Clone, Default)]
struct Discovery {
    started: Arc<Notify>,
    release: Arc<Notify>,
}

async fn mcp_fixture(
    State(discovery): State<Discovery>,
    Json(frame): Json<Value>,
) -> impl IntoResponse {
    let result = match frame["method"].as_str().unwrap() {
        "initialize" => {
            discovery.started.notify_one();
            discovery.release.notified().await;
            json!({"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"test","version":"1"}})
        }
        "tools/list" => json!({"tools":[]}),
        _ => return axum::http::StatusCode::ACCEPTED.into_response(),
    };
    Json(json!({"jsonrpc":"2.0","id":frame["id"],"result":result})).into_response()
}

#[tokio::test(start_paused = true)]
async fn pending_discovery_yields_to_another_sessions_approval_and_cancel() {
    // Pin the virtual clock while the HTTP exchange waits on real socket readiness.
    let (unpin, pinned) = tokio::sync::oneshot::channel::<()>();
    let clock = tokio::task::spawn_blocking(move || pinned.blocking_recv());
    for method in ["session/new", "session/load", "session/resume"] {
        let dir = tempfile::tempdir().unwrap();
        let (kernel, _) = kernel(dir.path(), false);
        let (mut c, _, task) = connect(&kernel, 64 * 1024);
        let a = c.new_session(1, &workspace(dir.path())).await;
        let b = c.new_session(2, &workspace(dir.path())).await;
        let discovery = Discovery::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let router = Router::new()
            .route("/mcp", post(mcp_fixture))
            .with_state(discovery.clone());
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

        c.prompt(3, &a, "approve").await;
        let ask = c
            .until(|frame| frame["method"] == "session/request_permission" || frame["id"] == 3)
            .await;
        assert_eq!(ask["method"], "session/request_permission", "{ask}");
        let mut params = json!({"cwd":workspace(dir.path()),"mcpServers":[{"name":"slow","type":"http","url":url}]});
        if method != "session/new" {
            params["sessionId"] = json!(b);
        }
        c.call(4, method, params).await;
        discovery.started.notified().await;
        if method != "session/new" {
            c.prompt(5, &b, "ok").await;
        }
        c.send(json!({"jsonrpc":"2.0","id":ask["id"],"result":{"outcome":{"outcome":"selected","optionId":"reject_once"}}})).await;
        let a_done = c
            .until(|frame| frame["id"] == 3 || frame["id"] == 4 || frame["id"] == 5)
            .await;
        assert_eq!(a_done["id"], 3, "{a_done}");
        assert_eq!(a_done["result"]["stopReason"], "end_turn");
        c.prompt(6, &a, "hang").await;
        c.until(|frame| frame.to_string().contains("parked in model"))
            .await;
        c.send(json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":a}}))
            .await;
        let a_cancelled = c
            .until(|frame| frame["id"] == 6 || frame["id"] == 4 || frame["id"] == 5)
            .await;
        assert_eq!(a_cancelled["id"], 6, "{a_cancelled}");
        assert_eq!(a_cancelled["result"]["stopReason"], "cancelled");
        discovery.release.notify_one();
        let attach = c.until(|frame| frame["id"] == 4 || frame["id"] == 5).await;
        assert_eq!(attach["id"], 4, "{attach}");
        assert!(attach.get("error").is_none(), "{attach}");
        if method != "session/new" {
            assert_eq!(c.result(5).await["stopReason"], "end_turn");
            c.call(7, "session/load", json!({"sessionId": b,"mcpServers":[]}))
                .await;
            c.prompt(8, &b, "hang").await;
            c.send(json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":b}}))
                .await;
            let load = c.until(|frame| frame["id"] == 7 || frame["id"] == 8).await;
            assert_eq!(load["id"], 7, "{load}");
            assert!(load.get("error").is_none(), "{load}");
            assert_eq!(c.result(8).await["stopReason"], "cancelled");
        }
        if method == "session/load" {
            c.call(
                9,
                method,
                json!({"sessionId":b,"mcpServers":[{"name":"slow","type":"http","url":url}]}),
            )
            .await;
            discovery.started.notified().await;
            c.call(10, "session/cancel", json!({"sessionId":b})).await;
            // This response proves the reader queued cancel while discovery was still waiting.
            c.call(11, "initialize", json!({"protocolVersion":1})).await;
            assert_eq!(c.result(11).await["protocolVersion"], 1);
            discovery.release.notify_one();
            c.result(9).await;
            assert_eq!(c.result(10).await, json!({}));
            c.prompt(12, &b, "ok").await;
            assert_eq!(c.result(12).await["stopReason"], "end_turn");
        }
        c.input.shutdown().await.unwrap();
        task.await.unwrap().unwrap();
        server.abort();
        let _ = server.await;
    }
    unpin.send(()).unwrap();
    clock.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn root_and_subtask_tokens_reach_both_front_ends() {
    let dir = tempfile::tempdir().unwrap();
    let (headless, _) = kernel(dir.path(), true);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = cli::run(
        headless,
        cli::RunArgs {
            workspace: Some(workspace(dir.path())),
            prompt: "parent".into(),
            json: true,
            ..cli::RunArgs::default()
        },
        &mut stdout,
        &mut stderr,
        pending(),
    )
    .await;
    assert_eq!(
        code,
        0,
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&stdout),
        String::from_utf8_lossy(&stderr)
    );
    let output = String::from_utf8(stdout).unwrap();
    let finished: Value = serde_json::from_str(output.lines().last().unwrap()).unwrap();
    assert_eq!(
        finished["usage"],
        json!({"input":14,"output":16,"cache_read":18,"cache_write":20}),
        "{output}"
    );

    let dir = tempfile::tempdir().unwrap();
    let (interactive, _) = kernel(dir.path(), true);
    let (mut c, _, task) = connect(&interactive, 64 * 1024);
    let session = c.new_session(1, &workspace(dir.path())).await;
    c.prompt(2, &session, "parent").await;
    let done = c.result(2).await;
    assert_eq!(
        done["usage"],
        json!({"inputTokens":14,"outputTokens":16,
        "cachedReadTokens":18,"cachedWriteTokens":20,"totalTokens":68})
    );
    assert_eq!(done["_meta"]["vesperforge.dev/usage"]["used"], 18);
    c.input.shutdown().await.unwrap();
    task.await.unwrap().unwrap();
}

#[test]
fn run_fold_maps_terminal_phases_and_counts_each_usage_event_once() {
    for (phase, code, status, error, stop) in [
        (RunPhase::Done, 0, "done", None, Some("end_turn")),
        (
            RunPhase::Aborted,
            5,
            "aborted",
            Some("another client stopped the run"),
            Some("cancelled"),
        ),
        (
            RunPhase::Fenced,
            5,
            "aborted",
            Some("another client moved the branch head"),
            Some("cancelled"),
        ),
        (
            RunPhase::Interrupted,
            1,
            "failed",
            Some("the harness stopped before the run finished"),
            Some("cancelled"),
        ),
        (RunPhase::Failed, 1, "failed", Some("the run failed"), None),
    ] {
        let mut fold = RunFold::default();
        let usage: ServerEvent = serde_json::from_value(json!({"type":"usage_updated","session_uid":"fixture","branch_id":"main","used":3,"input_tokens":3})).unwrap();
        for seq in [1, 2, 1] {
            fold.observe(1, Some(seq), &usage);
        }
        fold.add_subtask_usage([Some(11), None, None, None]);
        fold.add_subtask_usage([Some(11), None, None, None]);
        assert_eq!(fold.usage(), Some([17, 0, 0, 0]));
        let terminal = serde_json::from_value(json!({"type":"run_state","session_uid":"fixture","branch_id":"main","run_id":1,"epoch":1,"phase":phase})).unwrap();
        fold.observe(1, Some(3), &terminal);
        let exit = fold.exit(None);
        assert_eq!(
            (
                exit.code,
                exit.status,
                exit.error.map(|(_, message)| message)
            ),
            (code, status, error)
        );
        assert_eq!(fold.stop_reason().unwrap().ok(), stop);
    }
}

async fn move_head(kernel: &SessionKernel, addr: &SessionAddr, op: &str) {
    let snapshot = kernel.snapshot(addr).unwrap();
    let to = snapshot
        .nodes
        .iter()
        .find(|node| node.body == "first")
        .unwrap()
        .id;
    kernel
        .dispatch(KernelCommand::MoveHead {
            addr: addr.clone(),
            op: OpId(op.into()),
            to,
            expected_rev: snapshot.rev,
        })
        .await
        .unwrap();
}

#[tokio::test(start_paused = true)]
async fn moving_a_live_head_fences_cli_and_cancels_acp() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, _) = kernel(dir.path(), false);
    let ws = workspace(dir.path());
    let (mut client, _, task) = connect(&kernel, 64 * 1024);
    let id = client.new_session(1, &ws).await;
    client.prompt(2, &id, "first").await;
    assert_eq!(client.result(2).await["stopReason"], "end_turn");
    client.input.shutdown().await.unwrap();
    task.await.unwrap().unwrap();

    let addr = SessionAddr {
        session: id.clone(),
        branch: "main".into(),
    };
    let args = cli::RunArgs {
        workspace: Some(ws),
        target: cli::Target::Resume(id.clone()),
        prompt: "hang".into(),
        json: true,
        ..cli::RunArgs::default()
    };
    let (output, input) = tokio::io::duplex(4096);
    let cli = tokio::spawn(cli::run(
        kernel.clone(),
        args,
        output,
        tokio::io::sink(),
        pending(),
    ));
    let mut lines = BufReader::new(input).lines();
    while !lines
        .next_line()
        .await
        .unwrap()
        .unwrap()
        .contains("parked in model")
    {}
    move_head(&kernel, &addr, "fence-cli").await;
    let mut finished = Value::Null;
    while let Some(line) = lines.next_line().await.unwrap() {
        let line: Value = serde_json::from_str(&line).unwrap();
        if line["type"] == "run_finished" {
            finished = line;
        }
    }
    assert_eq!(cli.await.unwrap(), 5);
    assert_eq!(finished["status"], "aborted");
    assert_eq!(finished["exit_code"], 5);
    assert_eq!(
        finished["error"],
        json!({"code":"aborted","message":"another client moved the branch head"})
    );

    let (mut client, _, task) = connect(&kernel, 64 * 1024);
    client
        .call(1, "session/resume", json!({"sessionId":id,"mcpServers":[]}))
        .await;
    client.result(1).await;
    client.prompt(2, &id, "hang").await;
    client
        .until(|frame| frame.to_string().contains("parked in model"))
        .await;
    move_head(&kernel, &addr, "fence-acp").await;
    assert_eq!(client.result(2).await["stopReason"], "cancelled");
    client.input.shutdown().await.unwrap();
    task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn oversized_acp_frame_reports_parse_error_then_resumes_framing() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, _) = kernel(dir.path(), false);
    let (mut client, _, task) = connect(&kernel, 4096);
    let oversized = vec![b'x'; vf_harness_proto::limits::MAX_STDIO_RPC_FRAME_BYTES + 1];
    client.input.write_all(&oversized).await.unwrap();
    client.input.write_all(b"\n").await.unwrap();
    client
        .call(
            1,
            "initialize",
            json!({"protocolVersion":1,"clientCapabilities":{}}),
        )
        .await;
    let frames = [client.read().await, client.read().await];
    let error = frames
        .iter()
        .find(|frame| frame.get("error").is_some())
        .unwrap();
    assert_eq!(error["error"]["code"], -32700);
    assert_eq!(error["error"]["message"], "frame is larger than 16 MiB");
    let init = frames.iter().find(|frame| frame["id"] == 1).unwrap();
    assert_eq!(init["result"]["protocolVersion"], 1);
    client.input.shutdown().await.unwrap();
    task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn full_tool_output_reaches_stdio_and_missing_body_cancels_the_driver() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, _) = kernel(dir.path(), false);
    let db = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let workspace = workspace(dir.path());
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let args = |prompt: &str| cli::RunArgs {
        workspace: Some(workspace.clone()),
        prompt: prompt.into(),
        json: true,
        ..cli::RunArgs::default()
    };
    let code = cli::run(kernel.clone(), args("large"), &mut stdout, &mut stderr, pending()).await;
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&stderr));
    let lines: Vec<Value> = String::from_utf8(stdout).unwrap().lines()
        .map(|line| serde_json::from_str(line).unwrap()).collect();
    let full = lines.iter().find(|v| v["node"]["kind"] == "tool_result").unwrap();
    assert_eq!(full["node"]["body"].as_str().unwrap().len(), 5000);
    let addr = SessionAddr {
        session: lines[0]["session_uid"].as_str().unwrap().into(),
        branch: "main".into(),
    };
    let mut compact = kernel.subscribe(&addr, Cursor::After(0)).unwrap();
    loop {
        let env = compact.next().await.expect("missing compact result");
        if let ServerEvent::NodeCommitted { node, .. } = env.ev
            && node.kind == vf_harness_proto::tree::NodeKind::ToolResult
        {
            assert_eq!(node.body.len(), 4096);
            assert!(node.body_truncated);
            break;
        }
    }
    db.execute_batch(
        "CREATE TRIGGER missing_result AFTER INSERT ON change_log
         WHEN json_extract(NEW.payload_json, '$.ev.node.kind') = 'tool_result'
         BEGIN
             UPDATE change_log SET payload_json = json_set(payload_json, '$.ev.node.id', -1)
             WHERE seq = NEW.seq;
         END;",
    ).unwrap();
    let status = || db.query_row("SELECT status FROM run ORDER BY id DESC LIMIT 1", [], |row| row.get::<_, String>(0)).unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = cli::run(kernel.clone(), args("broken"), &mut stdout, &mut stderr, pending()).await;
    assert_eq!(code, 1);
    let stdout = String::from_utf8(stdout).unwrap();
    let end: Value = serde_json::from_str(stdout.lines().last().unwrap()).unwrap();
    assert_eq!(end["status"], "failed");
    assert_eq!(end["error"]["code"], "node_body_unavailable");
    assert!(end["error"]["message"].as_str().unwrap().starts_with("could not read the full tool output of node -1:"));
    assert_eq!(status(), "aborted");

    let (mut client, _, task) = connect(&kernel, 64 * 1024);
    let session = client.new_session(1, &workspace).await;
    client.prompt(2, &session, "broken").await;
    let reply = client.until(|value| value["id"] == 2 && value.get("method").is_none()).await;
    assert_eq!(reply["error"]["data"]["kind"], "node_body_unavailable");
    assert!(reply["error"]["message"].as_str().unwrap().starts_with("could not read the full tool output of node -1:"));
    assert_eq!(status(), "aborted");
    client.input.shutdown().await.unwrap();
    task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn default_and_limited_kernels_have_separate_loop_budgets() {
    let left = tempfile::tempdir().unwrap();
    let right = tempfile::tempdir().unwrap();
    let (limited, limited_model) = kernel(left.path(), false);
    let limited = limited.with_loop_budget(Some(2), None);
    let (default, default_model) = kernel(right.path(), false);
    let run = |kernel, workspace| async move {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        cli::run(kernel, cli::RunArgs {
            workspace: Some(workspace), prompt: "budget".into(),
            json: true, ..cli::RunArgs::default()
        }, &mut stdout, &mut stderr, pending()).await
    };
    let (limited, default) = tokio::join!(
        run(limited, workspace(left.path())),
        run(default, workspace(right.path())),
    );
    assert_eq!((limited, default), (0, 0));
    assert_eq!(limited_model.budget_steps.load(Ordering::Relaxed), 2);
    assert_eq!(default_model.budget_steps.load(Ordering::Relaxed), 5);
}
