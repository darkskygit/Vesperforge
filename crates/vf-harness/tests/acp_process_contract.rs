//! ACP wire and storage contracts for the harness binary.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router, routing::post};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::TcpListener;
use tokio::process::{Child, ChildStdout, Command};
use tokio::sync::oneshot;
use vf_harness::kernel::db;

struct Acp {
    child: Child,
    stdout: Lines<BufReader<ChildStdout>>,
    frames: Vec<Value>,
    id: u64,
}

impl Acp {
    fn start(dir: &Path, model: &str, base_url: &str) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vesperforge-harness"))
            .args([
                "acp",
                "--model",
                model,
                "--base-url",
                base_url,
                "--protocol",
                "chat",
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
    }])
}

#[tokio::test]
async fn launch_model_is_consistent_read_only_and_absent_for_paths() {
    let dir = tempfile::tempdir().unwrap();
    let work = dir.path();
    let url = "http://127.0.0.1:1/v1";
    let bare = "fixture-model:1";
    let mut acp = Acp::start(work, bare, url);
    acp.result("initialize", json!({ "protocolVersion": 1 }))
        .await;
    let new = acp.result("session/new", json!({ "cwd": work })).await;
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

    for path in [
        "/private-fixture/checkpoints/synthetic",
        namespaced,
        "./other/model",
    ] {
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
    let new = acp.result("session/new", json!({
        "cwd": dir.path(),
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
