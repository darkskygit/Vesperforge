//! Phase 0 end to end tests over real loopback HTTP, SSE, SQLite and built-in tools.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};
use vf_harness::builtin::tools::core_tools;
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Registry, ToolDecision, ToolGuard,
};
use vf_harness::front::web::{router, router_with_web_dir};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{KernelConfig, SessionKernel};
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, Envelope, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::tree::{ExecClass, ExecStatus, NodeKind, OpId, SessionAddr};

const EXPECTED_CSP: &str = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; frame-src 'self'; object-src 'none'; base-uri 'none'";

#[derive(Default)]
struct ScriptedModel {
    calls: AtomicUsize,
}

impl ScriptedModel {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Model for ScriptedModel {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut turn = ModelTurn {
                provider: "script".to_owned(),
                protocol: "script".to_owned(),
                model: "m".to_owned(),
                ..ModelTurn::default()
            };
            match req.messages.last() {
                Some(Message::User { text, .. }) if text == "write and verify" => {
                    sink(Delta::Reasoning("planning write".to_owned()));
                    turn.reasoning = "planning write".to_owned();
                    turn.tool_calls = vec![ToolCallReq {
                        call_id: "call_write_1".to_owned(),
                        name: "write".to_owned(),
                        args: json!({ "path": "note.txt", "content": "phase0-ok" }),
                        thought: None,
                    }];
                }
                Some(Message::ToolResult {
                    content, is_error, ..
                }) => {
                    let reply = format!("finished: {content} (err={is_error})");
                    sink(Delta::Text(reply.clone()));
                    turn.text = reply;
                }
                _ => {
                    sink(Delta::Text("ack".to_owned()));
                    turn.text = "ack".to_owned();
                }
            }
            Ok(turn)
        })
    }
}

struct WriteAskGuard;

impl ToolGuard for WriteAskGuard {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(match input.class {
            ExecClass::Read => ToolDecision::Allow,
            _ => ToolDecision::AskHuman,
        })
    }
}

struct SseRecord {
    id: Option<String>,
    env: Envelope,
}

struct SseReader {
    resp: reqwest::Response,
    buf: String,
}

impl SseReader {
    fn new(resp: reqwest::Response) -> Self {
        Self {
            resp,
            buf: String::new(),
        }
    }

    async fn next_event(&mut self) -> Option<SseRecord> {
        loop {
            while let Some(pos) = self.buf.find("\n\n") {
                let frame = self.buf[..pos].to_owned();
                self.buf.drain(..pos + 2);
                if let Some(parsed) = parse_sse_frame(&frame) {
                    return Some(parsed);
                }
            }
            let chunk = self.resp.chunk().await.unwrap()?;
            for ch in String::from_utf8_lossy(&chunk).chars() {
                if ch != '\r' {
                    self.buf.push(ch);
                }
            }
        }
    }

    async fn next_matching(
        &mut self,
        seen: &mut Vec<SseRecord>,
        pred: impl Fn(&SseRecord) -> bool,
    ) -> SseRecord {
        loop {
            let rec = self.next_event().await.expect("event stream ended early");
            assert!(
                !matches!(
                    &rec.env.ev,
                    ServerEvent::Error { .. }
                        | ServerEvent::RunState {
                            phase: RunPhase::Aborted
                                | RunPhase::Interrupted
                                | RunPhase::Failed
                                | RunPhase::Fenced,
                            ..
                        }
                ),
                "unexpected SSE event: {:?}",
                rec.env.ev
            );
            let matched = pred(&rec);
            seen.push(SseRecord {
                id: rec.id.clone(),
                env: rec.env.clone(),
            });
            if matched {
                return rec;
            }
        }
    }
}

fn parse_sse_frame(frame: &str) -> Option<SseRecord> {
    let mut id = None;
    let mut data_lines = Vec::new();
    for line in frame.lines() {
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(raw_id) = line.strip_prefix("id:") {
            id = Some(raw_id.trim().to_owned());
        } else if let Some(raw_data) = line.strip_prefix("data:") {
            data_lines.push(raw_data.strip_prefix(' ').unwrap_or(raw_data));
        }
    }
    if data_lines.is_empty() {
        return None;
    }
    let payload = data_lines.join("\n");
    let env: Envelope = serde_json::from_str(&payload)
        .unwrap_or_else(|e| panic!("invalid SSE envelope JSON {payload}: {e}"));
    Some(SseRecord { id, env })
}

fn start_kernel(data_dir: &Path, model: Arc<dyn Model>) -> SessionKernel {
    let mut contribs: Vec<Contribution> = core_tools()
        .into_iter()
        .map(|tool| Contribution {
            origin: Origin::Core,
            plugin_id: "core".to_owned(),
            order: 0,
            item: Item::Tool(tool),
        })
        .collect();
    contribs.push(Contribution {
        origin: Origin::Core,
        plugin_id: "test.guard".to_owned(),
        order: 0,
        item: Item::Guard(Arc::new(WriteAskGuard)),
    });
    SessionKernel::start(KernelConfig {
        data_dir: data_dir.to_path_buf(),
        model,
        registry: Arc::new(Registry::new(contribs)),
        streams: None,
        log_poll: None,
    })
    .unwrap()
}

async fn spawn_server(app: axum::Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

async fn post_json(client: &reqwest::Client, url: String, body: Value) -> reqwest::Response {
    client
        .post(url)
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .unwrap()
}

async fn raw_http_status(addr: SocketAddr, path: &str) -> u16 {
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let bytes = req.as_bytes();
    let mut sent = 0;
    while sent < bytes.len() {
        stream.writable().await.unwrap();
        match stream.try_write(&bytes[sent..]) {
            Ok(n) => sent += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
            Err(e) => panic!("write raw request failed: {e}"),
        }
    }
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        stream.readable().await.unwrap();
        match stream.try_read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(2).any(|w| w == b"\r\n") {
                    break;
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
            Err(e) => panic!("read raw response failed: {e}"),
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let status_line = text.lines().next().unwrap_or_default();
    status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("bad HTTP status line: {status_line:?}"))
}

#[tokio::test]
async fn static_web_shell_serves_whitelisted_assets_and_blocks_traversal() {
    let data_dir = tempfile::tempdir().unwrap();
    let web_dir = tempfile::tempdir().unwrap();
    let outside_dir = tempfile::tempdir().unwrap();

    std::fs::create_dir_all(web_dir.path().join("assets")).unwrap();
    std::fs::create_dir_all(web_dir.path().join("pkg")).unwrap();
    std::fs::write(
        web_dir.path().join("index.html"),
        "<!doctype html><title>Web Shell</title>",
    )
    .unwrap();
    std::fs::write(web_dir.path().join("boot.js"), "export const ok = true;").unwrap();
    std::fs::write(
        web_dir.path().join("assets/recovery-theme.css"),
        ":root { --primary: #2c6192; }",
    )
    .unwrap();
    std::fs::write(
        web_dir.path().join("assets/theme-tokens.json"),
        "{\"name\":\"vf\"}",
    )
    .unwrap();
    std::fs::write(web_dir.path().join("assets/extra.css"), "/* denied */").unwrap();
    std::fs::write(
        web_dir.path().join("pkg/vf_web.js"),
        "export default async function init() {}",
    )
    .unwrap();
    std::fs::write(
        web_dir.path().join("pkg/vf_web_bg.wasm"),
        b"\0asm\x01\0\0\0",
    )
    .unwrap();
    std::fs::write(web_dir.path().join("pkg/extra.wasm"), b"\0asm").unwrap();
    std::fs::write(web_dir.path().join("secret.txt"), "top-secret").unwrap();
    std::fs::write(outside_dir.path().join("escape.txt"), "outside-secret").unwrap();

    let model = Arc::new(ScriptedModel::default());
    let kernel = start_kernel(data_dir.path(), model.clone());
    let addr = spawn_server(router_with_web_dir(
        kernel,
        Some(web_dir.path().to_path_buf()),
    ))
    .await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    for path in ["/", "/index.html"] {
        let resp = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(resp.status(), 200, "{path}");
        assert_eq!(resp.headers()["content-type"], "text/html; charset=utf-8");
        assert_eq!(resp.headers()["x-content-type-options"], "nosniff");
        assert_eq!(resp.headers()["referrer-policy"], "no-referrer");
        assert_eq!(resp.headers()["content-security-policy"], EXPECTED_CSP);
        assert!(resp.text().await.unwrap().contains("Web Shell"));
    }

    let cases: [(&str, &str, &[u8]); 5] = [
        (
            "/boot.js",
            "text/javascript; charset=utf-8",
            b"export const ok = true;",
        ),
        (
            "/assets/recovery-theme.css",
            "text/css; charset=utf-8",
            b":root { --primary: #2c6192; }",
        ),
        (
            "/assets/theme-tokens.json",
            "application/json; charset=utf-8",
            b"{\"name\":\"vf\"}",
        ),
        (
            "/pkg/vf_web.js",
            "text/javascript; charset=utf-8",
            b"export default async function init() {}",
        ),
        (
            "/pkg/vf_web_bg.wasm",
            "application/wasm",
            b"\0asm\x01\0\0\0",
        ),
    ];
    for (path, mime, body) in cases {
        let resp = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(resp.status(), 200, "{path}");
        assert_eq!(resp.headers()["content-type"], mime, "{path}");
        assert_eq!(
            resp.headers()["x-content-type-options"],
            "nosniff",
            "{path}"
        );
        assert_eq!(resp.headers()["referrer-policy"], "no-referrer", "{path}");
        assert!(
            !resp.headers().contains_key("content-security-policy"),
            "{path} must not carry index CSP"
        );
        assert_eq!(resp.bytes().await.unwrap().as_ref(), body, "{path}");
    }

    for blocked in [
        "/secret.txt",
        "/assets/extra.css",
        "/pkg/extra.wasm",
        "/assets/..%2Fsecret.txt",
        "/assets/recovery-theme.css%00",
        "/pkg/..%2Fboot.js",
        "/pkg/vf_web.js%5C..",
        "/assets/",
    ] {
        let resp = client.get(format!("{base}{blocked}")).send().await.unwrap();
        assert_eq!(resp.status(), 404, "{blocked}");
    }

    for raw_path in [
        "/assets/%2e%2e",
        "/pkg/%2e%2e",
        "/assets/..",
        "/pkg/..",
        "/assets/a/b",
        "/pkg/a/b",
    ] {
        assert_eq!(raw_http_status(addr, raw_path).await, 404, "{raw_path}");
    }

    assert_eq!(
        client
            .get(format!("{base}/recovery"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );

    #[cfg(unix)]
    {
        let escape = outside_dir.path().join("escape.txt");
        let tokens = web_dir.path().join("assets/theme-tokens.json");
        std::fs::remove_file(&tokens).unwrap();
        std::os::unix::fs::symlink(&escape, &tokens).unwrap();

        let boot = web_dir.path().join("boot.js");
        std::fs::remove_file(&boot).unwrap();
        std::os::unix::fs::symlink(&escape, &boot).unwrap();

        let index = web_dir.path().join("index.html");
        std::fs::remove_file(&index).unwrap();
        std::os::unix::fs::symlink(outside_dir.path(), &index).unwrap();

        for path in ["/assets/theme-tokens.json", "/boot.js", "/", "/index.html"] {
            let resp = client.get(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(resp.status(), 404, "escaped symlink {path}");
        }
        assert_eq!(
            client
                .get(format!("{base}/recovery"))
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
    }

    let none_dir = tempfile::tempdir().unwrap();
    let none_kernel = start_kernel(none_dir.path(), model.clone());
    let none_addr = spawn_server(router(none_kernel)).await;
    assert_eq!(
        client
            .get(format!("http://{none_addr}/"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    assert_eq!(
        client
            .get(format!("http://{none_addr}/recovery"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );

    let missing_dir = tempfile::tempdir().unwrap();
    let missing_kernel = start_kernel(missing_dir.path(), model);
    let missing_addr = spawn_server(router_with_web_dir(
        missing_kernel,
        Some(missing_dir.path().join("does-not-exist")),
    ))
    .await;
    assert_eq!(
        client
            .get(format!("http://{missing_addr}/"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    for ring0 in ["/recovery", "/recovery/theme.css", "/recovery/diagnostics"] {
        assert_eq!(
            client
                .get(format!("http://{missing_addr}{ring0}"))
                .send()
                .await
                .unwrap()
                .status(),
            200,
            "{ring0}"
        );
    }
}

#[tokio::test]
async fn serve_cli_only_reads_web_files_from_an_explicit_directory() {
    use std::process::Stdio;
    use tokio::io::{AsyncBufReadExt, BufReader};
    use tokio::process::Command;

    const BIN: &str = env!("CARGO_BIN_EXE_vesperforge-harness");
    let root = tempfile::tempdir().unwrap();
    let local_web = root.path().join("web");
    std::fs::create_dir(&local_web).unwrap();
    std::fs::write(local_web.join("index.html"), "local fixture").unwrap();

    let version = Command::new(BIN)
        .arg("--version")
        .current_dir(root.path())
        .env_remove("HOME")
        .output()
        .await
        .unwrap();
    assert!(version.status.success(), "{version:?}");
    assert_eq!(
        version.stdout,
        concat!("vesperforge-harness ", env!("CARGO_PKG_VERSION"), "\n").as_bytes()
    );
    assert!(version.stderr.is_empty());

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for explicit in [false, true] {
        let mut command = Command::new(BIN);
        command
            .args([
                "serve",
                "--listen",
                "127.0.0.1:0",
                "--base-url",
                "http://127.0.0.1:1/v1",
                "--model",
                "fixture",
                "--data-dir",
            ])
            .arg(
                root.path()
                    .join(if explicit { "explicit" } else { "default" }),
            )
            .current_dir(root.path())
            .env_remove("VF_HARNESS_API_KEY")
            .env_remove("VF_HARNESS_TOKEN")
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if explicit {
            command.args(["--web-dir", "web"]);
        }
        let mut child = command.spawn().unwrap();
        let mut stderr = BufReader::new(child.stderr.take().unwrap()).lines();
        let base = loop {
            let line = stderr
                .next_line()
                .await
                .unwrap()
                .expect("serve exited before listening");
            if let Some(base) = line.strip_prefix("vesperforge-harness: listening on ") {
                break base.to_owned();
            }
            eprintln!("{line}");
        };

        let index = client.get(format!("{base}/")).send().await.unwrap();
        if explicit {
            assert_eq!(index.status(), 200);
            assert_eq!(index.text().await.unwrap(), "local fixture");
        } else if cfg!(feature = "embed-web") {
            assert_eq!(index.status(), 200);
            let etag = index.headers()["etag"].to_str().unwrap().to_owned();
            assert_eq!(index.headers()["cache-control"], "no-cache");
            assert_ne!(index.text().await.unwrap(), "local fixture");
            let cached = client
                .get(format!("{base}/index.html"))
                .header("if-none-match", format!("\"unrelated,tag\", W/{etag}"))
                .send()
                .await
                .unwrap();
            assert_eq!(cached.status(), 304);
            assert_eq!(cached.headers()["etag"], etag);
            assert!(cached.bytes().await.unwrap().is_empty());
        } else {
            assert_eq!(index.status(), 404);
        }
        if explicit {
            let missing = client
                .get(format!("{base}/pkg/vf_web_bg.wasm"))
                .send()
                .await
                .unwrap();
            assert_eq!(missing.status(), 404);
        }
        let recovery = client.get(format!("{base}/recovery")).send().await.unwrap();
        assert_eq!(recovery.status(), 200);
        child.kill().await.unwrap();
    }
}

#[tokio::test]
async fn phase0_http_sse_approval_tool_move_head_and_reconnect_e2e() {
    let data_dir = tempfile::tempdir().unwrap();
    let workspace_dir = tempfile::tempdir().unwrap();
    let model = Arc::new(ScriptedModel::default());
    let kernel = start_kernel(data_dir.path(), model.clone());
    let addr = spawn_server(router_with_web_dir(kernel, None)).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    let bad_open = post_json(
        &client,
        format!("{base}/v1/sessions"),
        json!({ "cwd": workspace_dir.path().join("does-not-exist") }),
    )
    .await;
    assert_eq!(bad_open.status(), 400);

    let default_open = post_json(&client, format!("{base}/v1/sessions"), json!({ "cwd": "" })).await;
    assert_eq!(default_open.status(), 200);

    let rel_open = post_json(
        &client,
        format!("{base}/v1/sessions"),
        json!({ "cwd": "." }),
    )
    .await;
    assert_eq!(rel_open.status(), 200);

    let open_resp = post_json(
        &client,
        format!("{base}/v1/sessions"),
        json!({ "cwd": workspace_dir.path() }),
    )
    .await;
    assert_eq!(open_resp.status(), 200);
    let session_addr: SessionAddr = serde_json::from_str(&open_resp.text().await.unwrap()).unwrap();
    assert_eq!(session_addr.branch, "main");

    let initial_snap: Value = serde_json::from_str(
        &client
            .get(format!(
                "{base}/v1/sessions/{}/branches/{}",
                session_addr.session, session_addr.branch
            ))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(initial_snap["addr"]["session"], json!(session_addr.session));
    assert_eq!(initial_snap["addr"]["branch"], json!("main"));
    assert_eq!(initial_snap["rev"], json!(0));
    assert!(initial_snap["head"].is_null());

    let png_bytes = b"\x89PNG\r\n\x1a\nphase0-e2e-image".to_vec();
    let put_png = client
        .post(format!("{base}/blob"))
        .header("content-type", "image/png")
        .body(png_bytes.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(put_png.status(), 200);
    let png_hash = serde_json::from_str::<Value>(&put_png.text().await.unwrap()).unwrap()["hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let got_png = client
        .get(format!("{base}/blob/{png_hash}"))
        .send()
        .await
        .unwrap();
    assert_eq!(got_png.status(), 200);
    assert_eq!(got_png.headers()["content-type"], "image/png");
    assert_eq!(got_png.headers()["content-disposition"], "inline");
    assert_eq!(got_png.headers()["x-content-type-options"], "nosniff");
    assert_eq!(
        got_png.headers()["content-security-policy"],
        "default-src 'none'; sandbox"
    );
    assert_eq!(
        got_png.bytes().await.unwrap().as_ref(),
        png_bytes.as_slice()
    );

    for (mime, payload) in [
        ("text/html", "<html><script>alert(1)</script></html>"),
        ("image/svg+xml", "<svg onload=\"alert(1)\"/>"),
    ] {
        let put = client
            .post(format!("{base}/blob"))
            .header("content-type", mime)
            .body(payload)
            .send()
            .await
            .unwrap();
        assert_eq!(put.status(), 200, "{mime}");
        let hash = serde_json::from_str::<Value>(&put.text().await.unwrap()).unwrap()["hash"]
            .as_str()
            .unwrap()
            .to_owned();
        let got = client
            .get(format!("{base}/blob/{hash}"))
            .send()
            .await
            .unwrap();
        assert_eq!(got.status(), 200, "{mime}");
        assert_eq!(
            got.headers()["content-type"],
            "application/octet-stream",
            "{mime}"
        );
        assert_eq!(got.headers()["content-disposition"], "attachment", "{mime}");
        assert_eq!(got.headers()["x-content-type-options"], "nosniff", "{mime}");
        assert_eq!(
            got.headers()["content-security-policy"],
            "default-src 'none'; sandbox",
            "{mime}"
        );
    }

    let sse_resp = client
        .get(format!(
            "{base}/v1/sessions/{}/branches/{}/events?after=0",
            session_addr.session, session_addr.branch
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), 200);
    assert!(
        sse_resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let mut stream = SseReader::new(sse_resp);
    let mut seen = Vec::new();

    let prompt_cmd = KernelCommand::Prompt {
        addr: session_addr.clone(),
        op: OpId("op-prompt-1".to_owned()),
        content: vec![
            ContentPart::Text {
                text: "write and verify".to_owned(),
            },
            ContentPart::Blob {
                hash: png_hash.clone(),
                mime: "image/png".to_owned(),
            },
        ],
        expected_head: None,
        turn_key: Some("turn-1".to_owned()),
        plan_implement: false,
    };
    let prompt_ack_resp = post_json(
        &client,
        format!("{base}/v1/commands"),
        serde_json::to_value(&prompt_cmd).unwrap(),
    )
    .await;
    assert_eq!(prompt_ack_resp.status(), 200);
    let prompt_ack: Value = serde_json::from_str(&prompt_ack_resp.text().await.unwrap()).unwrap();
    assert_eq!(prompt_ack["status"], json!("running"));
    assert_eq!(prompt_ack["duplicate"], json!(false));

    let approval_rec = stream
        .next_matching(&mut seen, |r| {
            matches!(&r.env.ev, ServerEvent::ApprovalRequested { .. })
        })
        .await;
    let approval: ApprovalId = match &approval_rec.env.ev {
        ServerEvent::ApprovalRequested {
            approval,
            tool,
            args,
            ..
        } => {
            assert_eq!(tool, "write");
            assert_eq!(args["path"], json!("note.txt"));
            approval.clone()
        }
        other => unreachable!("unexpected event {other:?}"),
    };
    stream
        .next_matching(&mut seen, |r| {
            matches!(
                &r.env.ev,
                ServerEvent::RunState {
                    phase: RunPhase::Parked,
                    ..
                }
            )
        })
        .await;

    let parked_snap: Value = serde_json::from_str(
        &client
            .get(format!(
                "{base}/v1/sessions/{}/branches/{}",
                session_addr.session, session_addr.branch
            ))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(parked_snap["run"]["status"], json!("parked"));
    assert_eq!(parked_snap["approvals"].as_array().unwrap().len(), 1);
    assert!(!workspace_dir.path().join("note.txt").exists());

    let resolve_cmd = KernelCommand::Resolve {
        approval: approval.clone(),
        decision: ApprovalDecision::Allow,
    };
    let resolve_resp = post_json(
        &client,
        format!("{base}/v1/commands"),
        serde_json::to_value(&resolve_cmd).unwrap(),
    )
    .await;
    assert_eq!(resolve_resp.status(), 200);
    let resolve_ack: Value = serde_json::from_str(&resolve_resp.text().await.unwrap()).unwrap();
    assert_eq!(resolve_ack["status"], json!("approved"));

    stream
        .next_matching(&mut seen, |r| {
            matches!(
                &r.env.ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            )
        })
        .await;

    assert!(seen.iter().any(|r| matches!(
        &r.env.ev,
        ServerEvent::ToolCallUpdated {
            tool,
            status: ExecStatus::Intent,
            ..
        } if tool == "write"
    )));
    assert!(seen.iter().any(|r| matches!(
        &r.env.ev,
        ServerEvent::ToolCallUpdated {
            tool,
            status: ExecStatus::Done,
            ..
        } if tool == "write"
    )));
    assert_eq!(
        std::fs::read_to_string(workspace_dir.path().join("note.txt")).unwrap(),
        "phase0-ok"
    );

    let done_snap: Value = serde_json::from_str(
        &client
            .get(format!(
                "{base}/v1/sessions/{}/branches/{}",
                session_addr.session, session_addr.branch
            ))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(done_snap["run"].is_null());
    assert_eq!(done_snap["approvals"], json!([]));
    let nodes = done_snap["nodes"].as_array().unwrap();
    assert_eq!(nodes[0]["blobs"][0]["content_hash"], json!(png_hash));
    assert!(
        nodes.last().unwrap()["body"]
            .as_str()
            .unwrap()
            .contains("finished: wrote 9 bytes")
    );
    let user_node_id = nodes.iter().find(|n| n["kind"] == json!("user")).unwrap()["id"]
        .as_i64()
        .unwrap();
    let assistant_node_id = done_snap["head"].as_i64().unwrap();
    let rev_after_turn = done_snap["rev"].as_u64().unwrap();
    let calls_before_nav = model.calls();
    let node_count_before_nav = nodes.len();

    let move_cmd = KernelCommand::MoveHead {
        addr: session_addr.clone(),
        op: OpId("op-move-1".to_owned()),
        to: user_node_id,
        expected_rev: rev_after_turn,
    };
    let move_resp = post_json(
        &client,
        format!("{base}/v1/commands"),
        serde_json::to_value(&move_cmd).unwrap(),
    )
    .await;
    assert_eq!(move_resp.status(), 200);
    stream
        .next_matching(&mut seen, |r| {
            matches!(
                &r.env.ev,
                ServerEvent::BranchMoved {
                    head_node_id: Some(id),
                    rev,
                    ..
                } if *id == user_node_id && *rev == rev_after_turn + 1
            )
        })
        .await;

    let moved_snap: Value = serde_json::from_str(
        &client
            .get(format!(
                "{base}/v1/sessions/{}/branches/{}",
                session_addr.session, session_addr.branch
            ))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(moved_snap["head"], json!(user_node_id));
    assert_eq!(moved_snap["rev"], json!(rev_after_turn + 1));
    assert_eq!(moved_snap["nodes"].as_array().unwrap().len(), 1);
    assert_eq!(model.calls(), calls_before_nav);

    let fork_cmd = KernelCommand::Fork {
        addr: session_addr.clone(),
        op: OpId("op-fork-1".to_owned()),
        at: assistant_node_id,
        name: "saved".to_owned(),
    };
    let fork_resp = post_json(
        &client,
        format!("{base}/v1/commands"),
        serde_json::to_value(&fork_cmd).unwrap(),
    )
    .await;
    assert_eq!(fork_resp.status(), 200);
    let fork_ack: Value = serde_json::from_str(&fork_resp.text().await.unwrap()).unwrap();
    let fork_branch = fork_ack["branch"].as_str().unwrap().to_owned();
    let fork_snap: Value = serde_json::from_str(
        &client
            .get(format!(
                "{base}/v1/sessions/{}/branches/{fork_branch}",
                session_addr.session
            ))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(fork_snap["head"], json!(assistant_node_id));
    assert_eq!(
        fork_snap["nodes"].as_array().unwrap().len(),
        node_count_before_nav
    );
    assert_eq!(model.calls(), calls_before_nav);

    let durable_seqs: Vec<u64> = seen.iter().filter_map(|r| r.env.seq).collect();
    assert!(durable_seqs.len() >= 6);
    for rec in seen.iter().filter(|r| r.env.seq.is_some()) {
        let expected = rec.env.seq.unwrap().to_string();
        assert_eq!(rec.id.as_deref(), Some(expected.as_str()));
    }
    let resume_seq = durable_seqs[durable_seqs.len() / 2];
    let expected_tail: Vec<u64> = durable_seqs
        .iter()
        .copied()
        .filter(|&seq| seq > resume_seq)
        .collect();

    let reconnect_resp = client
        .get(format!(
            "{base}/v1/sessions/{}/branches/{}/events?after=0",
            session_addr.session, session_addr.branch
        ))
        .header("Last-Event-ID", resume_seq.to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(reconnect_resp.status(), 200);
    let mut stream2 = SseReader::new(reconnect_resp);
    let mut seen2 = Vec::new();

    let cfg_cmd = KernelCommand::SetConfig {
        addr: session_addr.clone(),
        op: OpId("op-cfg-1".to_owned()),
        key: "mode".to_owned(),
        value: json!("strict"),
    };
    let cfg_resp = post_json(
        &client,
        format!("{base}/v1/commands"),
        serde_json::to_value(&cfg_cmd).unwrap(),
    )
    .await;
    assert_eq!(cfg_resp.status(), 200);

    stream2
        .next_matching(&mut seen2, |r| {
            matches!(
                &r.env.ev,
                ServerEvent::NodeCommitted { node, .. }
                    if node.kind == NodeKind::Config && node.body == "mode"
            )
        })
        .await;
    stream2
        .next_matching(&mut seen2, |r| {
            matches!(&r.env.ev, ServerEvent::BranchMoved { .. })
        })
        .await;

    let replayed_seqs: Vec<u64> = seen2.iter().filter_map(|r| r.env.seq).collect();
    for rec in seen2.iter().filter(|r| r.env.seq.is_some()) {
        let seq = rec.env.seq.unwrap();
        assert!(
            seq > resume_seq,
            "received stale event {seq} <= {resume_seq}"
        );
        assert_eq!(rec.id.as_deref(), Some(seq.to_string().as_str()));
    }
    for pair in replayed_seqs.windows(2) {
        assert!(
            pair[0] < pair[1],
            "non-monotonic or duplicate seq: {pair:?}"
        );
    }
    assert_eq!(replayed_seqs.len(), expected_tail.len() + 2);
    assert_eq!(
        &replayed_seqs[..expected_tail.len()],
        expected_tail.as_slice()
    );
}
