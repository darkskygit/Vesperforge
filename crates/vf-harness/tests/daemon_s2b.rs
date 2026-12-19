#![cfg(unix)]

use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::State,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use futures_util::{FutureExt, StreamExt, stream};
use rusqlite::params;
use serde_json::{Value, json};
use std::os::unix::fs::MetadataExt;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::{TcpListener, UnixListener, UnixStream};
use tokio::process::{Child, Command};
use vf_harness::{
    builtin::{self, guard::PermissionMode},
    ext::{BoxFuture, Registry},
    kernel::{
        Cursor, HostInjection, KernelConfig, SessionKernel, db,
        lock::ProcLock,
        model::{Delta, Model, ModelError, ModelRequest, ModelTurn},
    },
};
use vf_harness_proto::{
    events::{ContentPart, KernelCommand, RunPhase, ServerEvent, TeamPreset},
    team::TeamEvent,
    tree::{
        NodeKind, OpId, SessionAddr, TreeNavigateMode, TreeNavigatePlacement, TreeNavigateRequest,
    },
};

const FIXTURE_MODEL: &str = "fixture-model";
const PARTIAL: &str = "partial draft";
const ENV_COMMAND: &str = r#"printf '%s\n' "$(pwd -P)" "$PATH" "$VIRTUAL_ENV" "$FOO_CUSTOM" "$PYTHONPATH" "${SERVE_ONLY_VAR-unset}" "${VF_HARNESS_TOKEN-unset},${VF_HARNESS_API_KEY-unset},${VF_SERVE_TOKEN-unset},${VF_SERVE_API_KEY-unset},${LD_FIXTURE-unset},${DYLD_FIXTURE-unset}" "$TMPDIR""#;

fn chunk(delta: Value, finish: Value) -> String {
    let value = json!({
        "id":"fixture-chat","object":"chat.completion.chunk","created":1,"model":FIXTURE_MODEL,
        "choices":[{"index":0,"delta":delta,"finish_reason":finish}]
    });
    format!("data: {value}\n\n")
}

async fn model(State(effect_calls): State<Arc<AtomicUsize>>, Json(req): Json<Value>) -> Response {
    let messages = req["messages"].as_array().unwrap();
    let user = messages.iter().rev().find(|m| m["role"] == "user").unwrap();
    let prompt = user["content"]
        .as_str()
        .or_else(|| user["content"][0]["text"].as_str())
        .unwrap_or("");
    let after_tool = messages.last().unwrap()["role"] == "tool";
    let hold = match (prompt, after_tool) {
        ("hold", _) => true,
        ("effect", true) => effect_calls.fetch_add(1, Ordering::SeqCst) == 0,
        _ => false,
    };
    let body = if hold {
        let partial = Bytes::from(chunk(
            json!({"role":"assistant", "content":PARTIAL}),
            Value::Null,
        ));
        Body::from_stream(
            stream::once(async { Ok::<_, std::io::Error>(partial) }).chain(stream::pending()),
        )
    } else {
        let tool = match (prompt, after_tool) {
            ("env", false) => Some(("bash", json!({"command":ENV_COMMAND}))),
            ("effect", false) => Some(("bash", json!({"command":"printf x >> effect.txt"}))),
            ("approval", false) => Some((
                "write",
                json!({"path":"approval.txt","content":"forbidden"}),
            )),
            _ => None,
        };
        let (delta, finish) = match tool {
            Some((name, args)) => (
                json!({"role":"assistant","tool_calls":[{
                    "index":0,"id":"fixture-call","type":"function","function":{"name":name,"arguments":args.to_string()}
                }]}),
                "tool_calls",
            ),
            None => (json!({"role":"assistant","content":"answer"}), "stop"),
        };
        Body::from(format!(
            "{}{}data: [DONE]\n\n",
            chunk(delta, Value::Null),
            chunk(json!({}), json!(finish))
        ))
    };
    ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
}

struct Fixture {
    _root: tempfile::TempDir,
    data: PathBuf,
    workspace: PathBuf,
    home: PathBuf,
    endpoint: String,
    models: tokio::task::JoinHandle<()>,
    effects: Arc<AtomicUsize>,
    http: reqwest::Client,
}

impl Fixture {
    async fn start() -> Self {
        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().join("ws");
        std::fs::create_dir(&workspace).unwrap();
        let home = root.path().join("home");
        std::fs::create_dir(&home).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
        let effects = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route("/v1/chat/completions", post(model))
            .with_state(effects.clone());
        let models = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            data: root.path().join("data"),
            workspace: workspace.canonicalize().unwrap(),
            _root: root,
            home,
            endpoint,
            models,
            effects,
            http: reqwest::Client::new(),
        }
    }

    fn command(&self, mode: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_vesperforge-harness"));
        cmd.arg(mode)
            .arg("--data-dir")
            .arg(&self.data)
            .current_dir(&self.workspace)
            .env("VESPERFORGE_HOME", &self.home)
            .env_remove("VF_HARNESS_TOKEN")
            .env_remove("VF_HARNESS_API_KEY")
            .env_remove("SERVE_ONLY_VAR")
            .kill_on_drop(true)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    fn serve_command(&self) -> Command {
        let mut cmd = self.command("serve");
        cmd.args([
            "--listen",
            "127.0.0.1:0",
            "--base-url",
            &self.endpoint,
            "--protocol",
            "chat",
            "--model",
            FIXTURE_MODEL,
            "--permission-mode",
            "full-access",
            "--no-memory",
        ])
        .env("SERVE_ONLY_VAR", "1")
        .env("VF_HARNESS_API_KEY", "fixture");
        cmd
    }

    async fn serve(&self) -> (Child, String) {
        let mut serve = self.serve_command().spawn().unwrap();
        let mut stderr = BufReader::new(serve.stderr.take().unwrap()).lines();
        let url = loop {
            let line = stderr
                .next_line()
                .await
                .unwrap()
                .expect("serve exited before listening");
            if let Some(url) = line.strip_prefix("vesperforge-harness: listening on ") {
                break url.to_owned();
            }
        };
        tokio::spawn(
            async move { while stderr.next_line().await.is_ok_and(|line| line.is_some()) {} },
        );
        (serve, url)
    }

    fn latest(&self) -> (i64, SessionAddr) {
        self.db().query_row(
            "SELECT r.id, s.uid, r.branch_id FROM run r JOIN session s ON s.id=r.session_id ORDER BY r.id DESC LIMIT 1",
            [], |row| Ok((row.get(0)?, SessionAddr {session:row.get(1)?,branch:row.get(2)?})),
        ).unwrap()
    }

    fn db(&self) -> rusqlite::Connection {
        db::open(&self.data.join("harness.sqlite")).unwrap()
    }

    async fn stop(&self, url: &str, addr: &SessionAddr) -> Value {
        let result = self
            .http
            .post(format!("{url}/v1/commands"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(json!({"type":"cancel", "addr":addr}).to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(result.status(), StatusCode::OK);
        serde_json::from_slice(&result.bytes().await.unwrap()).unwrap()
    }

    fn status(&self, run: i64) -> String {
        self.db()
            .query_row("SELECT status FROM run WHERE id=?1", [run], |row| {
                row.get(0)
            })
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.models.abort();
    }
}

async fn web_event(mut response: reqwest::Response, matches: impl Fn(&Value) -> bool) -> Value {
    let mut pending = Vec::new();
    while let Some(chunk) = response.chunk().await.unwrap() {
        pending.extend_from_slice(&chunk);
        while let Some(end) = pending.iter().position(|&byte| byte == b'\n') {
            let line = pending.drain(..=end).collect::<Vec<_>>();
            if let Some(data) = line.strip_prefix(b"data:") {
                let event = serde_json::from_slice(data).unwrap();
                if matches(&event) {
                    return event;
                }
            }
        }
    }
    panic!("SSE closed before the expected event")
}

async fn web_stream(f: &Fixture, url: &str, addr: &SessionAddr) -> reqwest::Response {
    f.http
        .get(format!(
            "{url}/v1/sessions/{}/branches/{}/events?after=0",
            addr.session, addr.branch
        ))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
}

async fn prompt_web(f: &Fixture, url: &str, addr: &SessionAddr, prompt: &str) {
    f.http.post(format!("{url}/v1/commands"))
        .header(header::CONTENT_TYPE, "application/json").body(json!({
            "type":"prompt","addr":addr,"op":"web-next","content":[{"type":"text","text":prompt}],
        }).to_string()).send().await.unwrap().error_for_status().unwrap();
}

fn signal(child: &Child, value: libc::c_int) {
    let pid = i32::try_from(child.id().unwrap()).unwrap();
    assert!(pid > 1);
    // The positive PID belongs to a child still owned by this fixture.
    assert_eq!(unsafe { libc::kill(pid, value) }, 0);
}

fn frames(output: &Output) -> Vec<Value> {
    std::str::from_utf8(&output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|err| panic!("{err}: {line}")))
        .collect()
}

async fn frame_until(
    lines: &mut Lines<impl AsyncBufRead + Unpin>,
    matches: impl Fn(&Value) -> bool,
) -> Value {
    loop {
        let line = lines
            .next_line()
            .await
            .unwrap()
            .expect("client stdout closed before the expected frame");
        let frame = serde_json::from_str(&line).unwrap();
        if matches(&frame) {
            return frame;
        }
    }
}

fn verify_exit(output: &Output, code: i32, state: &str, error: &str) -> Vec<Value> {
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    let frames = frames(output);
    let last = frames.last().unwrap();
    assert_eq!(last["type"], "run_finished");
    assert_eq!(last["status"], state);
    if !error.is_empty() {
        assert_eq!(last["error"]["code"], error);
    }
    frames
}

async fn acp_send(child: &mut Child, method: &str, id: Option<u32>, params: Value) {
    let mut frame = json!({"jsonrpc":"2.0","method":method,"params":params});
    if let Some(id) = id {
        frame["id"] = json!(id);
    }
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(format!("{frame}\n").as_bytes())
        .await
        .unwrap();
}

async fn acp_cancel_both_ways(f: &Fixture, url: &str) {
    let mut acp = f.command("acp").stdin(Stdio::piped()).spawn().unwrap();
    let mut lines = BufReader::new(acp.stdout.take().unwrap()).lines();
    acp_send(
        &mut acp,
        "initialize",
        Some(1),
        json!({"protocolVersion":1}),
    )
    .await;
    assert_eq!(
        frame_until(&mut lines, |v| v["id"] == 1).await["result"]["protocolVersion"],
        1
    );
    acp_send(
        &mut acp,
        "session/new",
        Some(2),
        json!({"cwd":f.workspace,"mcpServers":[]}),
    )
    .await;
    let session = frame_until(&mut lines, |v| v["id"] == 2).await["result"]["sessionId"].clone();
    assert!(session.is_string());
    for web in [true, false] {
        acp_send(
            &mut acp,
            "session/prompt",
            Some(3),
            json!({"sessionId":session,"prompt":[{"type":"text","text":"hold"}]}),
        )
        .await;
        frame_until(&mut lines, |v| {
            v["params"]["update"]["content"]["text"] == PARTIAL
        })
        .await;
        let (run, addr) = f.latest();
        if web {
            f.stop(url, &addr).await;
        } else {
            acp_send(
                &mut acp,
                "session/cancel",
                None,
                json!({"sessionId":session}),
            )
            .await;
        }
        assert_eq!(
            frame_until(&mut lines, |v| v["id"] == 3).await["result"]["stopReason"],
            "cancelled"
        );
        assert_eq!(f.status(run), "aborted");
    }
    drop(acp.stdin.take());
    assert!(acp.wait().await.unwrap().success());
}

#[tokio::test]
async fn cross_process_cancel_and_forwarding_contracts_hold_for_run_and_acp() {
    let f = Fixture::start().await;
    let (mut serve, url) = f.serve().await;
    let socket = f.data.join("locks/daemon.sock");
    assert_eq!(
        std::fs::metadata(&socket).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let peer = UnixStream::connect(&socket).await.unwrap();
    assert_eq!(peer.peer_cred().unwrap().uid(), unsafe { libc::geteuid() });
    drop(peer);

    let inode = std::fs::metadata(&socket).unwrap().ino();
    let duplicate = f.serve_command().output().await.unwrap();
    assert!(!duplicate.status.success());
    assert!(
        String::from_utf8_lossy(&duplicate.stderr)
            .contains("a serve daemon already uses this data directory")
    );
    assert_eq!(std::fs::metadata(&socket).unwrap().ino(), inode);
    assert!(UnixStream::connect(&socket).await.is_ok());

    for format in ["text", "json"] {
        let mut child = f
            .command("run")
            .args(["--format", format, "hold"])
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        if format == "json" {
            frame_until(&mut BufReader::new(&mut stdout).lines(), |v| {
                v["type"] == "token_delta" && v["delta"] == PARTIAL
            })
            .await;
        } else {
            let mut bytes = [0; PARTIAL.len()];
            stdout.read_exact(&mut bytes).await.unwrap();
            assert_eq!(bytes, PARTIAL.as_bytes());
        }
        let (run, addr) = f.latest();
        assert_eq!(f.status(run), "running");
        f.stop(&url, &addr).await;
        child.stdout = Some(stdout);
        let output = child.wait_with_output().await.unwrap();
        let message = "another client stopped the run";
        if format == "json" {
            let events = verify_exit(&output, 5, "aborted", "aborted");
            assert_eq!(events.last().unwrap()["error"]["message"], message);
        } else {
            assert_eq!(output.status.code(), Some(5), "{output:?}");
            assert!(String::from_utf8_lossy(&output.stderr).contains(message));
        }
        assert_eq!(f.status(run), "aborted");
        let (body, meta): (String, String) = f.db().query_row(
            "SELECT n.body, n.meta_json FROM node n JOIN branch b ON b.head_node_id=n.id ORDER BY n.id DESC LIMIT 1",
            [], |row| Ok((row.get(0)?, row.get(1)?)),
        ).unwrap();
        assert_eq!(body, PARTIAL);
        assert_eq!(
            serde_json::from_str::<Value>(&meta).unwrap(),
            json!({"interrupted":true,"reason":"cancelled"})
        );
    }

    let mut child = f
        .command("run")
        .args(["--format", "json", "hold"])
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    frame_until(&mut lines, |v| v["type"] == "token_delta").await;
    let (run, _) = f.latest();
    signal(&child, libc::SIGTERM);
    let finished = frame_until(&mut lines, |v| v["type"] == "run_finished").await;
    assert_eq!(finished["exit_code"], 143);
    assert_eq!(child.wait().await.unwrap().code(), Some(143));
    assert_eq!(f.status(run), "aborted");
    let mut gone = f
        .command("run")
        .args(["--format", "json", "hold"])
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(gone.stdout.take().unwrap()).lines();
    frame_until(&mut lines, |v| v["type"] == "token_delta").await;
    let (run, addr) = f.latest();
    let web = web_stream(&f, &url, &addr).await;
    gone.kill().await.unwrap();
    web_event(web, |v| {
        v["run"] == run && v["ev"]["type"] == "run_state" && v["ev"]["phase"] == "aborted"
    })
    .await;
    assert_eq!(f.status(run), "aborted");
    acp_cancel_both_ways(&f, &url).await;

    let first = f
        .command("run")
        .args(["--format", "json", "--permission-mode", "ask", "hello"])
        .output()
        .await
        .unwrap();
    let first = verify_exit(&first, 0, "done", "");
    let uid = first[0]["session_uid"].as_str().unwrap();
    let addr = SessionAddr {
        session: uid.to_owned(),
        branch: "main".to_owned(),
    };
    let approval_web = web_stream(&f, &url, &addr).await;
    let mut approval = f
        .command("run")
        .args(["--format", "json", "--resume", uid, "approval"])
        .spawn()
        .unwrap();
    let mut events = BufReader::new(approval.stdout.take().unwrap()).lines();
    let asked = frame_until(&mut events, |v| v["type"] == "approval_requested").await;
    let observed = web_event(approval_web, |v| v["ev"]["type"] == "approval_requested").await;
    assert_eq!(observed["ev"]["approval"], asked["approval"]);
    let resolve = f
        .http
        .post(format!("{url}/v1/commands"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(
            json!({
                "type":"resolve", "approval":asked["approval"], "decision":"allow"
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resolve.status(), StatusCode::CONFLICT);
    let last = frame_until(&mut events, |v| v["type"] == "run_finished").await;
    assert_eq!(last["status"], "approval_required");
    assert_eq!(approval.wait().await.unwrap().code(), Some(3));
    assert!(!f.workspace.join("approval.txt").exists());
    let state: String = f
        .db()
        .query_row(
            "SELECT state FROM exec ORDER BY call_node_id DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(state, "denied");

    let other_endpoint = f.endpoint.replace("127.0.0.1", "localhost");
    for forwarded in [true, false] {
        let mut cmd = f.command("run");
        if !forwarded {
            cmd.args([
                "--base-url",
                &other_endpoint,
                "--protocol",
                "chat",
                "--model",
                FIXTURE_MODEL,
            ]);
        }
        cmd.args([
            "--format",
            "json",
            "--permission-mode",
            "full-access",
            "env",
        ])
        .env("PATH", "/fixture/bin:/usr/bin:/bin")
        .env("VIRTUAL_ENV", "/fixture/venv")
        .env("FOO_CUSTOM", "bar")
        .env("PYTHONPATH", "/custom")
        .env("TMPDIR", "/caller-tmp")
        .env("VF_HARNESS_TOKEN", "fixture")
        .env("VF_HARNESS_API_KEY", "fixture")
        .env("VF_SERVE_TOKEN", "fixture")
        .env("VF_SERVE_API_KEY", "fixture")
        .env("LD_FIXTURE", "fixture")
        .env("DYLD_FIXTURE", "fixture");
        let result = cmd.output().await.unwrap();
        let events = verify_exit(&result, 0, "done", "");
        let receipt = events
            .iter()
            .find(|ev| ev["node"]["kind"] == "tool_result")
            .unwrap();
        let body = receipt["node"]["body"].as_str().unwrap();
        assert!(body.contains(&format!("{}\n/fixture/bin:/usr/bin:/bin\n/fixture/venv\nbar\n/custom\nunset\nunset,unset,unset,unset,unset,unset", f.workspace.display())), "{body}");
        assert!(
            body.lines()
                .any(|line| line == f.workspace.to_str().unwrap()),
            "{body}"
        );
        if forwarded {
            let uid = events[0]["session_uid"].as_str().unwrap();
            let addr = SessionAddr {
                session: uid.to_owned(),
                branch: "main".into(),
            };
            prompt_web(&f, &url, &addr, "env").await;
            let (run, _) = f.latest();
            let receipt = web_event(web_stream(&f, &url, &addr).await, |v| {
                v["run"] == run && v["ev"]["node"]["kind"] == "tool_result"
            })
            .await;
            let body = receipt["ev"]["node"]["body"].as_str().unwrap();
            assert!(body.lines().any(|line| line == "1"), "{body}");
            assert!(
                !body.contains("/fixture/venv") && !body.contains("/custom"),
                "{body}"
            );
        }
        if !forwarded {
            assert_eq!(
                String::from_utf8_lossy(&result.stderr)
                    .lines()
                    .filter(|line| line.contains("--base-url differs"))
                    .count(),
                1
            );
        }
    }

    signal(&serve, libc::SIGTERM);
    assert!(serve.wait().await.unwrap().success());
    assert!(!socket.exists());
    let local = f
        .command("run")
        .args([
            "--base-url",
            &f.endpoint,
            "--protocol",
            "chat",
            "--model",
            FIXTURE_MODEL,
            "--format",
            "json",
            "hello",
        ])
        .output()
        .await
        .unwrap();
    verify_exit(&local, 0, "done", "");
    assert!(local.stderr.is_empty(), "{local:?}");

    let (mut serve, _) = f.serve().await;
    let mut client = f
        .command("run")
        .args([
            "--base-url",
            &f.endpoint,
            "--protocol",
            "chat",
            "--model",
            FIXTURE_MODEL,
            "--format",
            "json",
            "effect",
        ])
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(client.stdout.take().unwrap()).lines();
    frame_until(&mut lines, |v| v["type"] == "token_delta").await;
    serve.kill().await.unwrap();
    let failure = frame_until(&mut lines, |v| v["type"] == "run_finished").await;
    assert_eq!(failure["error"]["code"], "daemon_disconnected");
    assert_eq!(client.wait().await.unwrap().code(), Some(1));
    assert_eq!(std::fs::read(f.workspace.join("effect.txt")).unwrap(), b"x");
    assert_eq!(f.effects.load(Ordering::SeqCst), 1);
}

struct RecoveryModel;

impl Model for RecoveryModel {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async {
            Ok(ModelTurn {
                text: "recovered".to_owned(),
                ..ModelTurn::default()
            })
        })
    }
}

fn dead_run(conn: &mut rusqlite::Connection, addr: &SessionAddr, owner: &str) -> i64 {
    db::write_tx(conn, |tx| {
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, turn_key, tail_node_id, epoch, status, draft_json, updated_ms, lock_protocol)
             SELECT b.session_id, b.id, ?3, 'old-turn', b.head_node_id, 1, 'running', ?4, 0, ?5
             FROM branch b JOIN session s ON s.id=b.session_id WHERE s.uid=?1 AND b.id=?2",
            params![addr.session, addr.branch, owner, json!({"text":PARTIAL}).to_string(), db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok(tx.last_insert_rowid())
    }).unwrap()
}

async fn job_group() -> Child {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "printf 'ready\n'; read -r line"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    assert_eq!(lines.next_line().await.unwrap().as_deref(), Some("ready"));
    assert!(child.id().unwrap() > 1);
    child
}

#[cfg(target_os = "linux")]
fn start_identity(pid: u32) -> String {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
    let fields: Vec<_> = stat
        .rsplit_once(')')
        .unwrap()
        .1
        .split_whitespace()
        .collect();
    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap();
    format!("{}:{}", boot.trim(), fields[19])
}

#[cfg(target_os = "macos")]
fn start_identity(pid: u32) -> String {
    let mut info = std::mem::MaybeUninit::<libc::proc_bsdinfo>::uninit();
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    assert_eq!(
        unsafe {
            libc::proc_pidinfo(
                pid as i32,
                libc::PROC_PIDTBSDINFO,
                0,
                info.as_mut_ptr().cast(),
                size,
            )
        },
        size
    );
    let info = unsafe { info.assume_init() };
    format!("{}:{}", info.pbi_start_tvsec, info.pbi_start_tvusec)
}

async fn configured(kernel: &SessionKernel, workspace: &Path) -> SessionAddr {
    let addr = kernel
        .open(workspace.to_path_buf(), HostInjection::default())
        .await
        .unwrap();
    kernel
        .dispatch(KernelCommand::SetConfig {
            addr: addr.clone(),
            op: OpId("config".into()),
            key: "fixture".into(),
            value: json!(1),
        })
        .await
        .unwrap();
    addr
}

fn crashed_node(nodes: &[vf_harness_proto::tree::Node]) {
    let node = nodes
        .iter()
        .find(|node| node.kind == NodeKind::Assistant && node.body == PARTIAL)
        .unwrap();
    assert_eq!(
        node.meta,
        Some(json!({"interrupted":true,"reason":"crashed"}))
    );
}

#[tokio::test(start_paused = true)]
async fn dead_peer_recovers_on_passive_stream_and_next_request_without_false_kill() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    let data_dir = dir.path().join("data");
    let locks = data_dir.join("locks");
    std::fs::create_dir(&workspace).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: data_dir.clone(),
        model: Arc::new(RecoveryModel),
        registry: Arc::new(Registry::new(builtin::core_contributions(
            PermissionMode::SandboxAuto,
        ))),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let mut db = db::open(&data_dir.join("harness.sqlite")).unwrap();
    let addr = configured(&kernel, &workspace).await;
    let owner = "dead-passive";
    let lock = ProcLock::acquire(&locks, owner).unwrap();
    let dead = dead_run(&mut db, &addr, owner);

    let (mut orphan, mut innocent) = (job_group().await, job_group().await);
    let orphan_pid = orphan.id().unwrap();
    let innocent_pid = innocent.id().unwrap();
    for (job, pid, identity) in [
        ("orphan", orphan_pid, start_identity(orphan_pid)),
        ("innocent", innocent_pid, "0:reused-pid".to_owned()),
    ] {
        db.execute(
            "INSERT INTO background_job(job_id,session_id,branch_id,call_node_id,owner,command,status,started_ms,pgid,proc_start_id)
             SELECT ?1,id,'main',0,?2,'fixture','running',1,?3,?4 FROM session WHERE uid=?5",
            params![job, owner, pid, identity, addr.session],
        ).unwrap();
    }

    let seq = kernel.snapshot(&addr).unwrap().last_seq;
    let mut stream = kernel.subscribe(&addr, Cursor::After(0)).unwrap();
    while stream.next().await.unwrap().seq.unwrap() < seq {}
    // Replay established the poll while the peer was live.
    assert!(!kernel.reap_dead_owner(owner).unwrap());
    drop(lock); // The OS releases its flock on process death and leaves the inode behind.
    let started = tokio::time::Instant::now();
    assert!(stream.next().now_or_never().is_none());
    tokio::time::advance(Duration::from_millis(500)).await;
    let (node, phase) = async {
        let mut node = None;
        loop {
            let event = stream.next().await.unwrap();
            match event.ev {
                ServerEvent::NodeCommitted { node: value, .. } if event.run == Some(dead) => {
                    node = Some(value)
                }
                ServerEvent::RunState { phase, .. } if event.run == Some(dead) => {
                    break (node.unwrap(), phase);
                }
                _ => (),
            }
        }
    }
    .await;
    assert!(started.elapsed() <= Duration::from_millis(500));
    assert_eq!(phase, RunPhase::Interrupted);
    crashed_node(&[node]);
    let _ = kernel.snapshot(&addr).unwrap();
    assert!(!locks.join(format!("proc-{owner}.lock")).exists());
    assert!(!orphan.wait().await.unwrap().success());
    // A positive PID and an open stdin keep this unrelated leader alive.
    assert_eq!(
        unsafe { libc::kill(i32::try_from(innocent_pid).unwrap(), 0) },
        0
    );
    innocent
        .stdin
        .take()
        .unwrap()
        .write_all(b"alive\n")
        .await
        .unwrap();
    assert!(innocent.wait().await.unwrap().success());
    let lost: i64 = db
        .query_row(
            "SELECT COUNT(*) FROM background_job WHERE status='lost'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(lost, 2);

    for entry in [
        "snapshot", "prompt", "cancel", "tree", "move", "navigate", "list", "steer",
    ] {
        let addr = configured(&kernel, &workspace).await;
        let before = kernel.snapshot(&addr).unwrap();
        let owner = format!("dead-{entry}");
        let lock = ProcLock::acquire(&locks, &owner).unwrap();
        let old = dead_run(&mut db, &addr, &owner);
        drop(lock);
        match entry {
            "snapshot" => crashed_node(&kernel.snapshot(&addr).unwrap().nodes),
            "prompt" => {
                let ack = kernel
                    .dispatch(KernelCommand::Prompt {
                        addr: addr.clone(),
                        op: OpId("next".into()),
                        content: vec![ContentPart::Text {
                            text: "next".into(),
                        }],
                        expected_head: before.head,
                        turn_key: None,
                        plan_implement: false,
                    })
                    .await
                    .unwrap();
                assert!(ack.run.unwrap() > old);
            }
            "cancel" => {
                for _ in 0..2 {
                    let ack = kernel
                        .dispatch(KernelCommand::Cancel { addr: addr.clone() })
                        .await
                        .unwrap();
                    assert_eq!(
                        (ack.run, ack.status.as_deref()),
                        (Some(old), Some("interrupted"))
                    );
                }
            }
            "tree" => {
                kernel.session_tree(&addr.session, None, 64).unwrap();
            }
            "move" => {
                kernel
                    .dispatch(KernelCommand::MoveHead {
                        addr: addr.clone(),
                        op: OpId("move".into()),
                        to: before.head.unwrap(),
                        expected_rev: before.rev,
                    })
                    .await
                    .unwrap();
                assert_eq!(kernel.snapshot(&addr).unwrap().head, before.head);
                let stale = kernel
                    .dispatch(KernelCommand::MoveHead {
                        addr: addr.clone(),
                        op: OpId("stale".into()),
                        to: before.head.unwrap(),
                        expected_rev: before.rev,
                    })
                    .await
                    .unwrap_err();
                assert_eq!(stale.code(), "stale");
            }
            "navigate" => {
                let result = kernel
                    .navigate_tree(
                        &addr.session,
                        Some(&addr.branch),
                        TreeNavigateRequest {
                            target_node_id: before.head.unwrap(),
                            mode: TreeNavigateMode::ForkBranch,
                            placement: TreeNavigatePlacement::After,
                            branch_name: None,
                            expected_rev: Some(before.rev),
                            restore_files: true,
                            summarize_abandoned: false,
                            summary_focus: None,
                        },
                    )
                    .await
                    .unwrap();
                assert_ne!(result.nav.branch_id, addr.branch);
            }
            "list" => {
                kernel.list_sessions(&Default::default()).unwrap();
            }
            "steer" => {
                let error = kernel
                    .dispatch(KernelCommand::Steer {
                        addr: addr.clone(),
                        op: OpId("steer".into()),
                        turn_key: "old-turn".into(),
                        content: vec![ContentPart::Text {
                            text: "late".into(),
                        }],
                    })
                    .await
                    .unwrap_err();
                assert_eq!(error.code(), "conflict");
                assert!(
                    error
                        .to_string()
                        .contains("no running turn old-turn on branch main")
                );
            }
            _ => unreachable!(),
        }
        if entry != "move" {
            crashed_node(&kernel.snapshot(&addr).unwrap().nodes);
        }
        let status: String = db
            .query_row("SELECT status FROM run WHERE id=?1", [old], |r| r.get(0))
            .unwrap();
        assert_eq!(status, "interrupted");
    }

    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("team".into()),
            workspace: workspace.to_string_lossy().into(),
            preset: TeamPreset::WorkspaceWrite,
            brief: "team fixture".into(),
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap()
        .result
        .unwrap();
    let team = ack["team"].as_i64().unwrap();
    let lead = SessionAddr {
        session: ack["lead"].as_str().unwrap().into(),
        branch: "main".into(),
    };
    let mut lead_events = kernel.subscribe(&lead, Cursor::After(0)).unwrap();
    loop {
        if matches!(
            lead_events.next().await.unwrap().ev,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        ) {
            break;
        }
    }
    drop(lead_events);
    let waiter = configured(&kernel, &workspace).await;
    let (message, waiter_id) = db::write_tx(&mut db, |tx| {
        let (lead_id, head): (i64, i64) = tx.query_row(
            "SELECT s.id,b.head_node_id FROM session s JOIN branch b ON b.session_id=s.id WHERE s.uid=?1 AND b.id='main'",
            [&lead.session], |r| Ok((r.get(0)?,r.get(1)?)),
        )?;
        let waiter_id: i64 = tx.query_row("SELECT id FROM session WHERE uid=?1", [&waiter.session], |r| r.get(0))?;
        tx.execute("INSERT INTO member (session_id,team_id,started_by,source_node) VALUES (?1,?2,?3,?4)",
            params![waiter_id, team, lead_id, head])?;
        tx.execute("INSERT INTO message (sender_scope,op,body,target,needs_reply,created_ms)
            VALUES (?1,'waiter-post','please reply',?2,1,1)", params![waiter.session, lead.session])?;
        let message = tx.last_insert_rowid();
        tx.execute("INSERT INTO delivery (message_id,recipient,status,adopted_node) VALUES (?1,?2,'picked_up',?3)",
            params![message, lead_id, head])?;
        tx.execute("UPDATE member SET wait_for=?1 WHERE session_id=?2",
            params![json!({"kind":"inbox","target":lead.session,"request_id":message}).to_string(), waiter_id])?;
        Ok((message, waiter_id))
    }).unwrap();
    let mut waiter_events = kernel.subscribe(&waiter, Cursor::Live).unwrap();
    for passive in [false, true] {
        let seq = kernel.team_snapshot(team).unwrap().last_seq;
        let owner = format!("dead-team-{passive}");
        let lock = ProcLock::acquire(&locks, &owner).unwrap();
        let run = dead_run(&mut db, &lead, &owner);
        let mut events = kernel.subscribe_team(team, 0).unwrap();
        if passive {
            while events.next().await.unwrap().seq() < seq {}
        }
        drop(lock);
        if passive {
            let start = tokio::time::Instant::now();
            tokio::time::advance(Duration::from_millis(500)).await;
            loop {
                if let TeamEvent::Journal(event) = events.next().await.unwrap()
                    && event.kind == "run_closed"
                    && event.subject["run"] == run
                {
                    assert_eq!(event.subject["status"], "interrupted");
                    assert!(start.elapsed() <= Duration::from_millis(500));
                    break;
                }
            }
        } else {
            kernel.team_snapshot(team).unwrap();
        }
        let status: String = db
            .query_row("SELECT status FROM run WHERE id=?1", [run], |r| r.get(0))
            .unwrap();
        assert_eq!(status, "interrupted");
    }
    let reply: String = db.query_row(
        "SELECT m.body FROM message m JOIN delivery d ON d.message_id=m.id WHERE m.reply_to=?1 AND d.recipient=?2",
        params![message, waiter_id], |row| row.get(0),
    ).unwrap();
    assert!(reply.contains("ended run (interrupted)"), "{reply}");
    loop {
        if matches!(
            waiter_events.next().await.unwrap().ev,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        ) {
            break;
        }
    }
    let still_waiting: bool = db
        .query_row(
            "SELECT wait_for IS NOT NULL FROM member WHERE session_id=?1",
            [waiter_id],
            |row| row.get(0),
        )
        .unwrap();
    assert!(!still_waiting);
    kernel.shutdown().await;
}

#[tokio::test]
async fn forwarded_hello_strips_host_credentials_and_local_flags_send_no_hello() {
    use sha2::{Digest, Sha256};
    let fixture = Fixture::start().await;
    let data = fixture.data.join("x".repeat(120));
    let locks = data.join("locks");
    std::fs::create_dir_all(&locks).unwrap();
    let socket_root = tempfile::tempdir_in("/tmp").unwrap();
    let socket_dir = socket_root.path().join("private");
    std::fs::DirBuilder::new().mode(0o700).create(&socket_dir).unwrap();
    let socket = socket_dir.join("d.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    std::fs::write(locks.join("daemon.sock.path"), socket.as_os_str().as_encoded_bytes()).unwrap();
    for (mode, flags, local_flag) in [
        ("run", vec![], None),
        ("run", vec!["--streams", "1"], Some("--streams")),
        ("acp", vec!["--permission-mode", "plan"], Some("--permission-mode")),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vesperforge-harness"));
        command.arg(mode).arg("--data-dir").arg(&data)
            .args(["--base-url", &fixture.endpoint, "--protocol", "chat", "--model", FIXTURE_MODEL])
            .args(flags)
            .current_dir(&fixture.workspace)
            .env("VESPERFORGE_HOME", &fixture.home)
            .env("OPENAI_API_KEY", "project-fixture-key")
            .env("ANTHROPIC_API_KEY", "another-project-fixture-key")
            .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        if mode == "run" {
            command.args(["--resume", "missing-fixture-session", "hello"]);
        }
        let credentials = [
            ("VF_HARNESS_API_KEY", "fixture-harness-key"),
            ("VF_HARNESS_TOKEN", "fixture-harness-token"),
            ("VF_SERVE_API_KEY", "fixture-serve-key"),
            ("VF_SERVE_TOKEN", "fixture-serve-token"),
        ];
        command.envs(credentials);
        let child = command.spawn().unwrap();
        let (connection, _) = listener.accept().await.unwrap();
        let mut input = BufReader::new(connection);
        let mut hello = String::new();
        input.read_line(&mut hello).await.unwrap();
        let reason = if let Some(flag) = local_flag {
            assert!(hello.is_empty(), "local-only flags must close before the hello");
            format!("{flag} applies only to this process")
        } else {
            for (_, value) in credentials {
                assert!(!hello.contains(value));
            }
            let hello: Value = serde_json::from_str(&hello).unwrap();
            let digest = format!("{:x}", Sha256::digest(b"vf-api-key-v1:fixture-harness-key"));
            assert_eq!(hello["api_key_fingerprint"], digest);
            assert_eq!(hello["caller_env"]["OPENAI_API_KEY"], "project-fixture-key");
            assert_eq!(hello["caller_env"]["ANTHROPIC_API_KEY"], "another-project-fixture-key");
            input.get_mut().write_all(b"{\"Mismatch\":{\"flag\":\"VF_HARNESS_API_KEY\"}}\n").await.unwrap();
            "VF_HARNESS_API_KEY differs from the active serve daemon".to_owned()
        };
        let result = child.wait_with_output().await.unwrap();
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert_eq!(stderr.lines().filter(|line| line.contains("running in-process because")).collect::<Vec<_>>(),
            [format!("vesperforge-harness: running in-process because {reason}")]);
    }
}
