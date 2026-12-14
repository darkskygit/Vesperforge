//! ACP wire and storage contracts for the harness binary.

use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router, extract::State, routing::post};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::TcpListener;
use tokio::process::{Child, ChildStdout, Command};
use tokio::sync::{oneshot, watch};
use vf_harness::kernel::db;
use vf_harness::kernel::model::TITLE_INSTRUCTION;

struct Acp {
    child: Child,
    stdout: Lines<BufReader<ChildStdout>>,
    frames: Vec<Value>,
    id: u64,
}

impl Acp {
    fn start(dir: &Path, model: &str, base_url: &str) -> Self {
        Self::start_models(dir, &[model], base_url, "chat")
    }

    fn command(dir: &Path, models: &[&str], base_url: &str, protocol: &str, mode: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vesperforge-harness"));
        command.arg(mode);
        for model in models {
            command.args(["--model", model]);
        }
        command
            .args([
                "--base-url",
                base_url,
                "--protocol",
                protocol,
                "--permission-mode",
                "full-access",
                "--data-dir",
            ])
            .arg(dir)
            .current_dir(dir)
            .env_remove("VF_HARNESS_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        command
    }

    fn start_models(dir: &Path, models: &[&str], base_url: &str, protocol: &str) -> Self {
        let mut child = Self::command(dir, models, base_url, protocol, "acp")
            .spawn()
            .unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap()).lines();
        Self {
            child,
            stdout,
            frames: Vec::new(),
            id: 0,
        }
    }

    async fn call(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        let frame = json!({ "jsonrpc": "2.0", "id": self.id, "method": method, "params": params });
        let stdin = self.child.stdin.as_mut().unwrap();
        stdin
            .write_all(format!("{frame}\n").as_bytes())
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let line = self
                    .stdout
                    .next_line()
                    .await
                    .unwrap()
                    .expect("early ACP EOF");
                let frame: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(frame["jsonrpc"], "2.0");
                self.frames.push(frame.clone());
                if frame.get("method").is_none() && frame["id"] == self.id {
                    return frame;
                }
            }
        })
        .await
        .expect("no ACP response")
    }

    async fn result(&mut self, method: &str, params: Value) -> Value {
        let frame = self.call(method, params).await;
        assert!(frame.get("error").is_none(), "{frame}");
        frame["result"].clone()
    }

    async fn close(mut self) -> (String, String) {
        drop(self.child.stdin.take());
        let (tail, exit) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(self.stdout.next_line(), self.child.wait_with_output())
        })
        .await
        .expect("ACP did not exit at EOF");
        assert!(tail.unwrap().is_none(), "unexpected frames after EOF");
        let exit = exit.unwrap();
        let stderr = String::from_utf8(exit.stderr).unwrap();
        assert!(exit.status.success(), "{stderr}");
        (json!(self.frames).to_string(), stderr)
    }
}

fn options(model: &str) -> Value {
    json!([{
        "id": "model", "category": "model", "name": "Model", "type": "select",
        "currentValue": model, "options": [{ "value": model, "name": model }],
    }, {
        "id": "thought_level", "category": "thought_level", "name": "Reasoning effort",
        "type": "select", "currentValue": "auto", "options": [
            {"value":"auto","name":"Auto"}, {"value":"none","name":"None"},
            {"value":"off","name":"Off"}, {"value":"minimal","name":"Minimal"},
            {"value":"low","name":"Low"}, {"value":"medium","name":"Medium"},
            {"value":"high","name":"High"}, {"value":"xhigh","name":"Extra high"},
            {"value":"max","name":"Max"},
        ]
    }])
}

#[tokio::test]
async fn batch_session_new_with_empty_mcp_servers_succeeds_at_eof() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let workspace = tempfile::tempdir().unwrap();
    let mut child = Acp::command(dir, &["fixture"], "http://127.0.0.1:1/v1", "chat", "acp")
        .current_dir(workspace.path())
        .env("VESPERFORGE_HOME", dir.join("home"))
        .spawn()
        .unwrap();
    let initialize = json!({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": { "protocolVersion": 1 },
    });
    let session_new = json!({
        "jsonrpc": "2.0", "id": 2, "method": "session/new",
        "params": { "cwd": workspace.path(), "mcpServers": [] },
    });
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(format!("{initialize}\n{session_new}\n").as_bytes())
        .await
        .unwrap();
    drop(stdin);

    let output = tokio::time::timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .expect("ACP did not exit at EOF")
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let replies: Vec<Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), 2, "{stdout}");
    for (reply, id) in replies.iter().zip([1, 2]) {
        assert_eq!(reply["jsonrpc"], "2.0");
        assert_eq!(reply["id"], id);
        assert!(reply.get("result").is_some(), "{reply}");
        assert!(reply.get("error").is_none(), "{reply}");
    }
}

#[tokio::test]
async fn launch_model_is_consistent_read_only_and_absent_for_paths() {
    let dir = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let work = dir.path();
    let url = "http://127.0.0.1:1/v1";
    let bare = "fixture-model:1";
    let mut acp = Acp::start(work, bare, url);
    acp.result("initialize", json!({ "protocolVersion": 1 }))
        .await;
    let new = acp.result("session/new", json!({ "cwd": ws.path() })).await;
    assert_eq!(new["configOptions"], options(bare));
    let id = &new["sessionId"];
    for (key, value) in [
        ("model", json!(bare)),
        ("model", json!(bare)),
        ("fixture", json!(true)),
    ] {
        let result = acp
            .result(
                "session/set_config_option",
                json!({
                    "sessionId": id, "configId": key, "value": value,
                }),
            )
            .await;
        assert_eq!(result["configOptions"], options(bare));
    }
    for value in [json!("other-model"), json!(false)] {
        let reply = acp
            .call(
                "session/set_config_option",
                json!({
                    "sessionId": id, "configId": "model", "value": value,
                }),
            )
            .await;
        assert_eq!(reply["error"]["code"], -32602, "{reply}");
    }
    acp.close().await;

    let namespaced = "fixture-org/remote-model";
    let mut acp = Acp::start(work, namespaced, url);
    acp.result("initialize", json!({ "protocolVersion": 1 }))
        .await;
    for method in ["session/load", "session/resume"] {
        let result = acp.result(method, json!({ "sessionId": id })).await;
        assert_eq!(result["configOptions"], options(namespaced), "{method}");
        // Local files created after launch cannot change the option for this process.
        std::fs::create_dir_all(work.join(namespaced)).unwrap();
    }
    acp.close().await;

    #[cfg(unix)]
    std::os::unix::fs::symlink("absent-fixture-target", work.join("dangling-model")).unwrap();
    let mut private = vec![
        "/private-fixture/checkpoints/synthetic",
        namespaced,
        "./other/model",
        "C:private-model",
    ];
    if cfg!(unix) {
        private.push("dangling-model");
    }
    for path in private {
        let mut acp = Acp::start(work, path, url);
        acp.result("initialize", json!({ "protocolVersion": 1 }))
            .await;
        let result = acp
            .result("session/resume", json!({ "sessionId": id }))
            .await;
        assert_eq!(result["configOptions"], json!([]));
        let reply = acp
            .call(
                "session/set_config_option",
                json!({
                    "sessionId": id, "configId": "model", "value": path,
                }),
            )
            .await;
        assert_eq!(reply["error"]["code"], -32602, "{reply}");
        let (stdout, stderr) = acp.close().await;
        assert!(!stdout.contains(path) && !stderr.contains(path));
    }

    let conn = db::open(&work.join("harness.sqlite")).unwrap();
    let (count, key, value): (i64, String, i64) = conn
        .query_row(
            "SELECT count(*), body, json_extract(meta_json, '$.value') FROM node
         WHERE kind = 'config' AND json_extract(meta_json, '$.source') = 'command'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap();
    assert_eq!((count, key.as_str(), value), (1, "fixture", 1));
}

const A: &str = "fixture-A";
const B: &str = "org/fixture-B";
const PRIVATE: &str = "/private-fixture/model";
const RESPONSE_ID: &str = "synthetic-response-id";
const UPSTREAM_DETAIL: &str = "https://example.invalid/private?key=fixture-secret";
type Recorded = Arc<Mutex<Vec<Value>>>;

/// What an endpoint received: the requests of runs, and apart from them the title requests the
/// harness makes in the background.
#[derive(Clone)]
struct Recorder {
    runs: Recorded,
    titles: Arc<watch::Sender<Vec<Value>>>,
}

async fn selection_endpoint(State(recorder): State<Recorder>, Json(body): Json<Value>) -> Response {
    // A title request answers with plain text, so its own prompt never steers the reply.
    let title = body.to_string().contains(TITLE_INSTRUCTION);
    if title {
        recorder
            .titles
            .send_modify(|titles| titles.push(body.clone()));
    } else {
        recorder.runs.lock().unwrap().push(body.clone());
    }
    let model = body["model"].as_str().unwrap();
    let requests = body.get("messages").or_else(|| body.get("input")).unwrap();
    let last = requests.as_array().unwrap().last().unwrap();
    let prompt = if title {
        String::new()
    } else {
        last["content"].to_string()
    };
    if prompt.contains("http failure") {
        return (StatusCode::UNAUTHORIZED, UPSTREAM_DETAIL).into_response();
    }
    let stream = if prompt.contains("stream failure") {
        format!(
            "data: {}\n\n",
            json!({"type":"error","error":{"code":UPSTREAM_DETAIL,"message":UPSTREAM_DETAIL}})
        )
    } else if body.get("input").is_some() {
        let mut frames =
            vec![json!({"type":"response.created","response":{"id":RESPONSE_ID,"model":model}})];
        if prompt.contains("generate signatures") {
            for index in 1..=2 {
                frames.push(json!({
                    "type":"response.output_item.done",
                    "item":{"type":"reasoning","id":format!("reasoning-{model}-{index}"),
                            "encrypted_content":format!("opaque-{model}-{index}")},
                }));
            }
        }
        frames.push(json!({"type":"response.output_text.delta","delta":"answer"}));
        frames.push(
            json!({"type":"response.completed","response":{"id":RESPONSE_ID,"status":"completed"}}),
        );
        frames
            .iter()
            .map(|frame| format!("data: {frame}\n\n"))
            .collect()
    } else {
        let (delta, stop) = if prompt.contains("generate signatures") && last["role"] == "user" {
            (
                json!({"tool_calls":[{
                    "index":0,"id":format!("call-{model}"),"type":"function","thought":format!("thought-{model}"),
                    "function":{"name":"fixture_missing_tool","arguments":"{}"},
                }]}),
                "tool_calls",
            )
        } else {
            (json!({"content":"answer"}), "stop")
        };
        let chunk = json!({"id":RESPONSE_ID,"model":model,"choices":[{"index":0,"delta":delta}]});
        let terminal = json!({"id":RESPONSE_ID,"model":model,"choices":[{"index":0,"delta":{},"finish_reason":stop}]});
        format!("data: {chunk}\n\ndata: {terminal}\n\ndata: [DONE]\n\n")
    };
    ([(header::CONTENT_TYPE, "text/event-stream")], stream).into_response()
}

async fn record_requests() -> (
    String,
    Recorded,
    watch::Receiver<Vec<Value>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let (titles, seen) = watch::channel(Vec::new());
    let recorder = Recorder {
        runs: Recorded::default(),
        titles: Arc::new(titles),
    };
    let app = Router::new()
        .fallback(selection_endpoint)
        .with_state(recorder.clone());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (base, recorder.runs, seen, server)
}

async fn set(acp: &mut Acp, id: &Value, config: &str, value: Value) -> Value {
    acp.call(
        "session/set_config_option",
        json!({"sessionId":id,"configId":config,"value":value}),
    )
    .await
}

async fn ask(acp: &mut Acp, id: &Value, prompt: &str) -> Value {
    acp.call(
        "session/prompt",
        json!({"sessionId":id,"prompt":[{"type":"text","text":prompt}]}),
    )
    .await
}

#[tokio::test]
async fn repeated_model_arguments_reject_private_lists_in_both_modes() {
    let dir = tempfile::tempdir().unwrap();
    for (mode, models) in [
        ("acp", vec![A, PRIVATE]),
        ("acp", vec![PRIVATE, PRIVATE]),
        ("serve", vec![A, PRIVATE]),
    ] {
        let out = Acp::command(dir.path(), &models, "http://127.0.0.1:1/v1", "chat", mode)
            .output()
            .await
            .unwrap();
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(!stderr.contains(PRIVATE), "{stderr}");
        assert!(
            stderr.contains("multiple models require public model IDs"),
            "{stderr}"
        );
    }
}

#[tokio::test]
async fn real_process_switches_models_and_replays_signatures_only_to_their_identity() {
    for protocol in ["responses", "chat"] {
        let dir = tempfile::tempdir().unwrap();
        let (base, recorded, mut titles, server) = record_requests().await;
        let ws = tempfile::tempdir().unwrap();
        let mut acp = Acp::start_models(dir.path(), &[A, B, A, "fixture-a"], &base, protocol);
        acp.result("initialize", json!({"protocolVersion":1})).await;
        let opened = acp.result("session/new", json!({"cwd":ws.path()})).await;
        let choices = opened["configOptions"][0]["options"].as_array().unwrap();
        assert_eq!(
            choices
                .iter()
                .map(|option| option["value"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [A, B, "fixture-a"]
        );
        let id = &opened["sessionId"];
        for (key, value) in [
            ("model", json!("unlisted-secret")),
            ("thought_level", json!("90")),
            ("thought_level", json!(90)),
            ("thought_level", json!(null)),
            ("thought_level", json!("")),
        ] {
            let error = set(&mut acp, id, key, value).await;
            assert_eq!(error["error"]["code"], -32602, "{error}");
            assert!(!error.to_string().contains("unlisted-secret"));
        }
        assert!(
            recorded.lock().unwrap().is_empty(),
            "discovery made a request"
        );
        let result = ask(&mut acp, id, "generate signatures").await;
        assert_eq!(result["result"]["stopReason"], "end_turn", "{result}");
        assert_eq!(
            set(&mut acp, id, "model", json!(B)).await["result"]["configOptions"][1]["currentValue"],
            "auto"
        );
        assert_eq!(
            set(&mut acp, id, "thought_level", json!("high")).await["result"]["configOptions"][1]["currentValue"],
            "high"
        );
        assert_eq!(
            set(&mut acp, id, "model", json!(B)).await["result"]["configOptions"][1]["currentValue"],
            "high"
        );
        let before_b = recorded.lock().unwrap().len();
        let result = ask(&mut acp, id, "generate signatures").await;
        assert_eq!(result["result"]["stopReason"], "end_turn", "{result}");
        assert_eq!(
            set(&mut acp, id, "model", json!(A)).await["result"]["configOptions"][1]["currentValue"],
            "auto"
        );
        let result = ask(&mut acp, id, "switch back").await;
        assert_eq!(result["result"]["stopReason"], "end_turn", "{result}");
        // The third turn earns the session its one title, a plain request on the current model.
        let title = tokio::time::timeout(
            Duration::from_secs(30),
            titles.wait_for(|titles| !titles.is_empty()),
        )
        .await
        .expect("no title request within 30 s")
        .unwrap()[0]
            .clone();
        assert_eq!(title["model"], A);
        assert!(
            title["tools"].as_array().is_none_or(Vec::is_empty),
            "{title}"
        );
        for field in ["prompt_cache_key", "previous_response_id"] {
            assert!(title.get(field).is_none(), "{title}");
        }
        assert!(!title.to_string().contains("opaque-"), "{title}");
        assert!(!title.to_string().contains("thought-"), "{title}");
        {
            let bodies = recorded.lock().unwrap();
            let b = &bodies[before_b];
            let a = bodies.last().unwrap();
            assert_eq!(b["model"], B);
            assert_eq!(a["model"], A);
            let field = if protocol == "responses" {
                "/reasoning/effort"
            } else {
                "/reasoning_effort"
            };
            assert_eq!(b.pointer(field), Some(&json!("high")));
            assert!(a.pointer(field).is_none());
            assert_ne!(a["prompt_cache_key"], b["prompt_cache_key"]);
            assert_eq!(a["prompt_cache_key"], bodies[0]["prompt_cache_key"]);
            let sigs = if protocol == "responses" {
                vec![format!("opaque-{A}-1"), format!("opaque-{A}-2")]
            } else {
                vec![format!("thought-{A}")]
            };
            for sig in sigs {
                assert!(a.to_string().contains(&sig), "{a}");
                assert!(!b.to_string().contains(&sig), "{b}");
            }
            let b_signature = if protocol == "responses" {
                format!("opaque-{B}-1")
            } else {
                format!("thought-{B}")
            };
            assert!(!a.to_string().contains(&b_signature), "{a}");
            if protocol == "chat" {
                assert!(bodies[before_b + 1].to_string().contains(&b_signature));
            }
            for request in bodies.iter() {
                assert!(request.get("previous_response_id").is_none());
                assert!(!request.to_string().contains(RESPONSE_ID));
            }
        }

        for (prompt, kind) in [("http failure", "auth"), ("stream failure", "model")] {
            let before_failure = recorded.lock().unwrap().len();
            let result = ask(&mut acp, id, prompt).await;
            assert_eq!(result["error"]["data"]["kind"], kind, "{result}");
            assert_eq!(recorded.lock().unwrap().len(), before_failure + 1);
            assert!(!result.to_string().contains(UPSTREAM_DETAIL));
        }
        let (stdout, stderr) = acp.close().await;
        assert!(!stdout.contains(UPSTREAM_DETAIL) && !stderr.contains(UPSTREAM_DETAIL));

        let mut acp = Acp::start_models(dir.path(), &[B, A], &base, protocol);
        let before_attach = recorded.lock().unwrap().len();
        for method in ["session/load", "session/resume"] {
            let options = acp.result(method, json!({"sessionId":id})).await;
            assert_eq!(options["configOptions"][0]["currentValue"], A);
        }
        assert_eq!(recorded.lock().unwrap().len(), before_attach);
        acp.close().await;

        let mut acp = Acp::start_models(dir.path(), &[B], &base, protocol);
        let missing = acp.call("session/resume", json!({"sessionId":id})).await;
        assert_eq!(missing["error"]["code"], -32000);
        assert_eq!(missing["error"]["data"]["kind"], "model_config_unavailable");
        assert!(!missing.to_string().contains(A));
        acp.close().await;

        let (other_base, other_requests, other_titles, other_server) = record_requests().await;
        let mut acp = Acp::start_models(dir.path(), &[A, B], &other_base, protocol);
        acp.result("session/resume", json!({"sessionId":id})).await;
        let result = ask(&mut acp, id, "new endpoint").await;
        assert_eq!(result["result"]["stopReason"], "end_turn", "{result}");
        let other = other_requests.lock().unwrap()[0].to_string();
        assert!(
            !other.contains("opaque-") && !other.contains("thought-"),
            "{other}"
        );
        acp.close().await;
        // Later turns, failures and a restart never ask for a second title.
        assert_eq!(titles.borrow().len(), 1);
        assert!(other_titles.borrow().is_empty());
        other_server.abort();
        server.abort();
        eprintln!(
            "{protocol}: captured A to B to A, verified model/effort, signature isolation, sanitized failures and restart"
        );
    }
}

const MODEL: &str = "example-model";
const TOOL: &str = "mcp__docs__lookup";
const TOKEN: &str = "fixture-auth-token-81c7";
const API_KEY: &str = "fixture-custom-key-cf63";
const ERROR_DATA: &str = "fixture-error-data-63b2";
const QUERY_VALUE: &str = r#"fixture-query"key"#;
const QUERY_WIRE: &str = "fixture-query%22key";
const QUERY_ESCAPED: &str = r#"fixture-query\"key"#;
const DIAGNOSTIC: &str = concat!(
    "MCP JSON-RPC error -32602: Bad checkpoint [redacted], [redacted], [redacted], ",
    "[redacted], [redacted], [redacted]. localhost:5432 supports en",
);

async fn model_endpoint(Json(req): Json<Value>) -> Response {
    assert_eq!(req["model"], MODEL);
    let messages = req["messages"].as_array().unwrap();
    let tool_result = messages.iter().find(|msg| msg["role"] == "tool");
    let (delta, stop) = if let Some(result) = tool_result {
        assert!(result["content"].to_string().contains(DIAGNOSTIC));
        (json!({ "content": "saw the MCP failure" }), "stop")
    } else {
        assert!(
            req["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| tool["function"]["name"] == TOOL)
        );
        (
            json!({ "role": "assistant", "tool_calls": [{
            "index": 0, "id": "call_fixture", "type": "function",
            "function": { "name": TOOL, "arguments": "{}" },
        }] }),
            "tool_calls",
        )
    };
    let chunk = json!({
        "id": "chatcmpl-fixture", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": null }],
    });
    let terminal = json!({
        "id": "chatcmpl-fixture", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
        "choices": [{ "index": 0, "delta": {}, "finish_reason": stop }],
    });
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        format!("data: {chunk}\n\ndata: {terminal}\n\ndata: [DONE]\n\n"),
    )
        .into_response()
}

async fn mcp_endpoint(headers: HeaderMap, Json(req): Json<Value>) -> Response {
    assert_eq!(
        headers[header::AUTHORIZATION],
        format!("Bearer   {TOKEN}").as_str()
    );
    assert_eq!(headers["x-example-key"], API_KEY);
    let id = &req["id"];
    let result = match req["method"].as_str().unwrap() {
        "initialize" => {
            let fake = json!({ "jsonrpc": "2.0", "id": id, "result": {} });
            let body = format!(
                "event: heartbeat\r\ndata: waiting\r\n\r\n\
                 data: {fake}\r\nevent: ignored\r\n\r\n\
                 data: {{\"jsonrpc\":\"2.0\", \"id\":{id},\r\n\
                 data: \"result\":{{\"protocolVersion\":\"2025-11-25\",\"capabilities\":{{\"tools\":{{}}}}}}}}\r\n\r\n"
            );
            return (
                [
                    (header::CONTENT_TYPE.as_str(), "text/event-stream"),
                    ("mcp-session-id", "ck"),
                ],
                body,
            )
                .into_response();
        }
        "notifications/initialized" => return StatusCode::ACCEPTED.into_response(),
        "tools/list" => json!({ "tools": [{
            "name": "lookup", "inputSchema": { "type": "object" },
        }] }),
        "tools/call" => {
            assert_eq!(headers["mcp-session-id"], "ck");
            let body = json!({
                "jsonrpc": "2.0", "id": id,
                "error": {
                    "code": -32602,
                    "message": format!(
                        "Bad checkpoint ck, {TOKEN}, {API_KEY}, {QUERY_VALUE}, {QUERY_WIRE}, {QUERY_ESCAPED}. localhost:5432 supports en"
                    ),
                    "data": { "raw": ERROR_DATA },
                },
            });
            return (
                [(header::CONTENT_TYPE, "text/event-stream")],
                format!("event: message\ndata: {body}\n\n"),
            )
                .into_response();
        }
        method => panic!("unexpected MCP method {method}"),
    };
    Json(json!({ "jsonrpc": "2.0", "id": id, "result": result })).into_response()
}

#[tokio::test]
async fn mcp_sse_diagnostics_reach_the_model_wire_and_store_after_redaction() {
    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = Router::new()
        .route("/mcp", post(mcp_endpoint))
        .fallback(model_endpoint);
    let (stop, stopped) = oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
    });

    let mut acp = Acp::start(dir.path(), MODEL, &format!("{base}/v1"));
    acp.result("initialize", json!({ "protocolVersion": 1 }))
        .await;
    let ws = tempfile::tempdir().unwrap();
    let new = acp.result("session/new", json!({
        "cwd": ws.path(),
        "mcpServers": [{
            "type": "http", "name": "docs", "url": format!("{base}/mcp?api_key={QUERY_WIRE}&lang=en"),
            "headers": { "Authorization": format!("Bearer   {TOKEN}"), "X-Example-Key": API_KEY },
        }],
    })).await;
    let result = acp
        .result(
            "session/prompt",
            json!({
                "sessionId": new["sessionId"],
                "prompt": [{ "type": "text", "text": "Run the lookup tool" }],
            }),
        )
        .await;
    assert_eq!(result["stopReason"], "end_turn");
    let (stdout, stderr) = acp.close().await;
    assert!(stdout.contains(DIAGNOSTIC));
    assert!(stdout.contains("saw the MCP failure"));
    let db_path = dir.path().join("harness.sqlite");
    let conn = db::open(&db_path).unwrap();
    let stored: String = conn
        .query_row(
            "SELECT body FROM node WHERE kind = 'tool_result'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(stored, DIAGNOSTIC);
    drop(conn);
    let database = std::fs::read(db_path).unwrap();
    for sensitive in [
        TOKEN,
        API_KEY,
        ERROR_DATA,
        QUERY_VALUE,
        QUERY_WIRE,
        QUERY_ESCAPED,
        "checkpoint ck",
        &format!("{base}/mcp"),
    ] {
        assert!(!stdout.contains(sensitive) && !stderr.contains(sensitive));
        assert!(
            !database
                .windows(sensitive.len())
                .any(|bytes| bytes == sensitive.as_bytes())
        );
    }
    stop.send(()).unwrap();
    server.await.unwrap();
}
