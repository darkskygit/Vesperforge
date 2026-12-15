//! Contracts of the headless `run` front end: output streams, exit codes, resume targets and the
//! fail closed path of a run that nobody can answer.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use axum::{Router, routing::post};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio::sync::oneshot;
use vf_harness::builtin::{self, guard::PermissionMode, tools::core_tools_with_sandbox_backend};
use vf_harness::ext::{BoxFuture, Item, Registry};
use vf_harness::front::cli::{self, RunArgs, Target};
use vf_harness::kernel::model::{
    Delta, Effort, Message, Model, ModelCatalog, ModelError, ModelRequest, ModelTurn, ToolCallReq,
    Usage,
};
use vf_harness::kernel::{KernelConfig, SessionKernel, db};
use vf_harness_proto::tree::SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES;
use vf_harness::sandbox::{
    SandboxBackend, SandboxError, SandboxKind, SandboxPolicy, SandboxedCommand,
};

const PRIVATE_MODEL: &str = "/private-fixture/checkpoints/synthetic";

/// Answers by the last message. `hello` streams a reply, `steps` streams a segment and reads
/// `notes.txt`, `big` reads `big.txt`, `hang` never answers and `call <tool> <json>` makes that
/// call. A tool result gets `Done`, of which only `Do` streams.
#[derive(Default)]
struct Script {
    calls: AtomicUsize,
    catalog: Option<ModelCatalog>,
}

fn call(name: &str, args: Value) -> Vec<ToolCallReq> {
    vec![ToolCallReq {
        call_id: format!("call_{name}"),
        name: name.to_owned(),
        args,
        thought: None,
    }]
}

impl Model for Script {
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
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut turn = ModelTurn {
                usage: Usage {
                    input: Some(10),
                    output: Some(2),
                    ..Usage::default()
                },
                ..ModelTurn::default()
            };
            match req.messages.last() {
                Some(Message::User { text, .. }) if text == "hello" => {
                    sink(Delta::Text("hi ".to_owned()));
                    sink(Delta::Text("there".to_owned()));
                    turn.text = "hi there".to_owned();
                }
                Some(Message::User { text, .. }) if text == "steps" => {
                    sink(Delta::Text("Reading".to_owned()));
                    turn.text = "Reading".to_owned();
                    turn.tool_calls = call("read", json!({"path": "notes.txt"}));
                }
                Some(Message::User { text, .. }) if text == "big" => {
                    turn.tool_calls = call("read", json!({"path": "big.txt"}));
                }
                Some(Message::User { text, .. }) if text == "hang" => {
                    std::future::pending::<()>().await;
                }
                Some(Message::User { text, .. }) if text.starts_with("call ") => {
                    let (name, args) = text[5..].split_once(' ').unwrap();
                    turn.tool_calls = call(name, serde_json::from_str(args).unwrap());
                }
                Some(Message::ToolResult { .. }) => {
                    sink(Delta::Text("Do".to_owned()));
                    turn.text = "Done".to_owned();
                }
                _ => turn.text = "ok".to_owned(),
            }
            Ok(turn)
        })
    }
}

/// A shell backend with an OS sandbox, so sandbox auto keeps its meaning on every host.
struct Sandboxed;

impl SandboxBackend for Sandboxed {
    fn kind(&self) -> SandboxKind {
        SandboxKind::LandlockSeccomp
    }

    fn is_available(&self) -> bool {
        true
    }

    fn prepare(
        &self,
        _: &Path,
        _: &[String],
        _: &Path,
        _: &[&str],
        _: &SandboxPolicy,
    ) -> Result<SandboxedCommand, SandboxError> {
        Err(SandboxError::Unavailable("fixture".into()))
    }
}

fn kernel(dir: &Path, mode: PermissionMode, model: Arc<Script>) -> SessionKernel {
    let bash = core_tools_with_sandbox_backend(None, Arc::new(Sandboxed))
        .into_iter()
        .find(|tool| tool.spec().name == "bash")
        .unwrap();
    let mut contributions = builtin::core_contributions(mode);
    for contribution in &mut contributions {
        if matches!(&contribution.item, Item::Tool(tool) if tool.spec().name == "bash") {
            contribution.item = Item::Tool(bash.clone());
        }
    }
    SessionKernel::start_with_permission_mode(
        KernelConfig {
            data_dir: dir.join("data"),
            model,
            registry: Arc::new(Registry::new(contributions)),
            streams: None,
            log_poll: None,
        },
        Some(mode),
    )
    .unwrap()
}

fn workspace(dir: &Path, name: &str) -> PathBuf {
    let ws = dir.join(name);
    std::fs::create_dir_all(ws.join(".git")).unwrap();
    std::fs::write(ws.join("notes.txt"), "fixture notes").unwrap();
    ws.canonicalize().unwrap()
}

fn args(ws: &Path, prompt: &str) -> RunArgs {
    RunArgs { workspace: Some(ws.to_path_buf()), prompt: prompt.to_owned(), ..RunArgs::default() }
}

async fn run(kernel: &SessionKernel, args: RunArgs) -> (u8, String, String) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let shutdown = std::future::pending::<u8>();
    let code = cli::run(kernel.clone(), args, &mut out, &mut err, shutdown).await;
    (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

fn lines(out: &str) -> Vec<Value> {
    out.lines().map(|line| serde_json::from_str(line).unwrap()).collect()
}

fn query(dir: &Path, sql: &str) -> String {
    let conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    conn.query_row(sql, [], |row| row.get(0)).unwrap()
}

#[tokio::test]
async fn text_mode_streams_clean_segments_and_names_tools_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), "ws");
    let kernel = kernel(dir.path(), PermissionMode::SandboxAuto, Arc::default());
    assert_eq!(run(&kernel, args(&ws, "hello")).await, (0, "hi there\n".into(), String::new()));
    let (code, out, err) = run(&kernel, args(&ws, "steps")).await;
    assert_eq!((code, out.as_str(), err.as_str()), (0, "Reading\nDone\n", "[tool] read\n"));
}

#[tokio::test]
async fn json_mode_frames_the_run_and_restores_truncated_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), "ws");
    let big: String = (0..400).map(|n| format!("fixture line {n}\n")).collect();
    std::fs::write(ws.join("big.txt"), big).unwrap();
    let catalog = ModelCatalog::new(vec!["fixture-A".into()], |_| vec![Effort::High]).unwrap();
    let script = Arc::new(Script { catalog: Some(catalog), ..Script::default() });
    let kernel = kernel(dir.path(), PermissionMode::SandboxAuto, script);
    let mut json_args = args(&ws, "big");
    (json_args.json, json_args.effort) = (true, Some(Effort::High));
    let (code, out, err) = run(&kernel, json_args).await;
    assert_eq!((code, err.as_str()), (0, ""));
    let events = lines(&out);
    let (first, last) = (&events[0], events.last().unwrap());
    assert_eq!(first["type"], "run_started");
    assert_eq!((&first["model"], &first["effort"]), (&json!("fixture-A"), &json!("high")));
    assert_eq!(first["permission_mode"], "sandbox-auto");
    assert_eq!(first["workspace"], json!(ws));
    assert_eq!(last["type"], "run_finished");
    assert_eq!((&last["status"], &last["exit_code"], &last["text"]), (&json!("done"), &json!(0), &json!("Done")));
    assert_eq!(last["usage"], json!({"input": 20, "output": 4, "cache_read": 0, "cache_write": 0}));
    assert!(last.get("error").is_none());
    let result = events
        .iter()
        .find(|ev| ev["type"] == "node_committed" && ev["node"]["kind"] == "tool_result")
        .unwrap();
    let body = result["node"]["body"].as_str().unwrap();
    assert!(body.len() > SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES && body.contains("fixture line 399"));
    assert_eq!(body, query(dir.path(), "SELECT body FROM node WHERE kind = 'tool_result'"));
    assert!(result["node"].get("body_truncated").is_none());
    assert!(events.iter().all(|ev| ev["run_id"].is_null() || ev["run_id"] == first["run_id"]));
}

fn chat_frames(text: &str) -> String {
    let chunk = json!({"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"content": text}}]});
    let end = json!({"id": "c", "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]});
    format!("data: {chunk}\n\ndata: {end}\n\ndata: [DONE]\n\n")
}

type Barrier = Arc<Mutex<Option<oneshot::Sender<()>>>>;

/// A chat endpoint that answers `answer`, or with a barrier opens it and never answers.
async fn chat(State(barrier): State<Barrier>) -> Response {
    let reached = barrier.lock().unwrap().take();
    if let Some(reached) = reached {
        reached.send(()).unwrap();
        std::future::pending::<()>().await;
    }
    ([(header::CONTENT_TYPE, "text/event-stream")], chat_frames("answer")).into_response()
}

async fn endpoint(barrier: Barrier) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let app = Router::new().route("/v1/chat/completions", post(chat)).with_state(barrier);
    (base, tokio::spawn(async move { axum::serve(listener, app).await.unwrap() }))
}

fn harness(dir: &Path, base: &str, model: &str, extra: &[&str]) -> Command {
    let ws = workspace(dir, "ws");
    let mut command = Command::new(env!("CARGO_BIN_EXE_vesperforge-harness"));
    command
        .args(["run", "--base-url", base, "--protocol", "chat", "--model", model, "--data-dir"])
        .arg(dir.join("data"))
        .arg("-C")
        .arg(ws)
        .args(extra)
        .env("VESPERFORGE_HOME", dir.join("home"))
        .env_remove("VF_HARNESS_API_KEY")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    command
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompts_come_from_the_argument_or_stdin_and_an_open_stdin_never_blocks() {
    let (base, server) = endpoint(Barrier::default()).await;
    let cases: [(&[&str], Option<Vec<u8>>, i32, &str); 6] = [
        (&[], Some(b"  \n".to_vec()), 2, ""),
        (&[], Some(vec![b'a'; cli::MAX_STDIN_PROMPT + 1]), 2, ""),
        (&[], Some(vec![0xff, 0xfe]), 2, ""),
        (&["-"], Some(b"hello".to_vec()), 0, "answer\n"),
        (&[], Some(b"hello".to_vec()), 0, "answer\n"),
        // The prompt is an argument, so stdin stays open and unread for the whole run.
        (&["--", "hello"], None, 0, "answer\n"),
    ];
    for (extra, input, code, stdout) in cases {
        let dir = tempfile::tempdir().unwrap();
        let mut child = harness(dir.path(), &base, "fixture-model", extra).spawn().unwrap();
        let stdin = child.stdin.take().unwrap();
        let held = match input {
            Some(bytes) => {
                let mut stdin = stdin;
                // The harness stops reading at the limit, so a long write may end early.
                tokio::spawn(async move { stdin.write_all(&bytes).await });
                None
            }
            None => Some(stdin),
        };
        let output = child.wait_with_output().await.unwrap();
        drop(held);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(code), "{extra:?} {stderr}");
        assert_eq!(String::from_utf8_lossy(&output.stdout), stdout, "{extra:?}");
    }
    server.abort();
}

#[tokio::test]
async fn resume_and_continue_find_solo_sessions_and_refuse_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let (ws, other) = (workspace(dir.path(), "ws"), workspace(dir.path(), "other"));
    let kernel = kernel(dir.path(), PermissionMode::SandboxAuto, Arc::default());
    let mut first = args(&ws, "hello");
    first.json = true;
    let (code, out, _) = run(&kernel, first).await;
    assert_eq!(code, 0);
    let uid = lines(&out)[0]["session_uid"].as_str().unwrap().to_owned();
    for target in [
        Target::Resume(uid.clone()),
        Target::Resume(format!("{uid}_main")),
        Target::Continue,
    ] {
        let mut next = args(&ws, "hello");
        (next.json, next.target) = (true, target);
        let (code, out, _) = run(&kernel, next).await;
        let started = &lines(&out)[0];
        assert_eq!((code, &started["session_uid"], &started["branch_id"]), (0, &json!(uid), &json!("main")));
    }
    let users = query(dir.path(), "SELECT CAST(COUNT(*) AS TEXT) FROM node WHERE kind = 'user'");
    assert_eq!(users, "4");

    let mut mode = args(&ws, "hello");
    (mode.target, mode.permission) = (Target::Resume(uid.clone()), Some(PermissionMode::Ask));
    assert_eq!(run(&kernel, mode).await.0, 0);
    assert_eq!(query(dir.path(), "SELECT permission_mode FROM session"), "ask");

    let mut empty = args(&other, "hello");
    empty.target = Target::Continue;
    let (code, out, err) = run(&kernel, empty).await;
    assert_eq!((code, out.as_str()), (1, ""));
    assert!(err.contains("no session to continue"), "{err}");

    let mut elsewhere = args(&other, "hello");
    elsewhere.target = Target::Resume(uid.clone());
    assert_eq!(run(&kernel, elsewhere).await.0, 2);
    let mut missing = args(&ws, "hello");
    missing.target = Target::Resume(format!("{uid}_bmissing"));
    assert_eq!(run(&kernel, missing).await.0, 1);

    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    conn.execute_batch(
        "BEGIN;
         INSERT INTO team (id, lead_session_id, preset, budget) VALUES (7, (SELECT id FROM session), 'fixture', '{}');
         INSERT INTO member (session_id, team_id) VALUES ((SELECT id FROM session), 7);
         COMMIT;",
    )
    .unwrap();
    let mut team = args(&ws, "hello");
    team.target = Target::Resume(uid);
    let (code, _, err) = run(&kernel, team).await;
    assert_eq!(code, 2, "{err}");
    let mut team = args(&ws, "hello");
    team.target = Target::Continue;
    assert_eq!(run(&kernel, team).await.0, 1);
}

#[tokio::test]
async fn an_approval_denies_the_call_cancels_the_run_and_exits_3() {
    for mode in [PermissionMode::Ask, PermissionMode::SandboxAuto] {
        let dir = tempfile::tempdir().unwrap();
        let ws = workspace(dir.path(), "ws");
        let script = Arc::new(Script::default());
        let kernel = kernel(dir.path(), mode, script.clone());
        let mut write = args(&ws, r#"call write {"path": ".git/config", "content": "x"}"#);
        write.json = true;
        let (code, out, _) = run(&kernel, write).await;
        assert_eq!(code, 3, "{mode:?} {out}");
        let events = lines(&out);
        let asked = events.iter().position(|ev| ev["type"] == "approval_requested").unwrap();
        let last = events.last().unwrap();
        assert_eq!(asked + 1 < events.len(), true);
        assert_eq!((&last["status"], &last["error"]["code"]), (&json!("approval_required"), &json!("approval_required")));
        assert_eq!(query(dir.path(), "SELECT status FROM run"), "aborted", "{mode:?}");
        assert_eq!(query(dir.path(), "SELECT state FROM exec"), "denied", "{mode:?}");
        assert_eq!(script.calls.load(Ordering::SeqCst), 1, "{mode:?}");
        assert!(!std::fs::read_to_string(ws.join(".git/config")).is_ok_and(|text| text == "x"));
    }
}

#[tokio::test]
async fn ask_user_and_reads_outside_the_workspace_end_without_waiting() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), "ws");
    std::fs::write(dir.path().join("secret.txt"), "fixture-secret").unwrap();
    let kernel = kernel(dir.path(), PermissionMode::SandboxAuto, Arc::default());
    let ask = r#"call ask_user {"question": "Which?", "options": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}]}"#;
    let outside = r#"call read {"path": "../secret.txt"}"#;
    for (prompt, expected) in [(ask, "ask_user is unavailable"), (outside, "")] {
        let (code, out, err) = run(&kernel, args(&ws, prompt)).await;
        assert_eq!((code, out.as_str()), (0, "Done\n"), "{prompt} {err}");
        let body = query(
            dir.path(),
            "SELECT body FROM node WHERE kind IN ('tool_result', 'skipped_tool_result') ORDER BY id DESC LIMIT 1",
        );
        assert!(body.contains(expected) && !body.contains("fixture-secret"), "{body}");
    }
}

#[tokio::test(start_paused = true)]
async fn max_turns_exits_4_and_timeout_exits_124_on_the_paused_clock() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), "ws");
    let script = Arc::new(Script::default());
    let kernel = kernel(dir.path(), PermissionMode::SandboxAuto, script.clone());
    let mut limited = args(&ws, "steps");
    limited.max_turns = std::num::NonZeroUsize::new(1);
    limited.json = true;
    let (code, out, err) = run(&kernel, limited).await;
    assert_eq!(code, 4, "{err}");
    let last = lines(&out).pop().unwrap();
    assert_eq!((&last["status"], &last["exit_code"]), (&json!("max_turns"), &json!(4)));
    assert_eq!(last["error"]["code"], "driver_budget");
    assert_eq!(query(dir.path(), "SELECT status FROM run"), "failed");
    assert_eq!(script.calls.load(Ordering::SeqCst), 1);

    let mut slow = args(&ws, "hang");
    (slow.json, slow.timeout) = (true, Some(std::time::Duration::from_secs(5)));
    let (code, out, _) = run(&kernel, slow).await;
    let last = lines(&out).pop().unwrap();
    assert_eq!((code, &last["status"]), (124, &json!("timed_out")));
    let status = "SELECT status FROM run ORDER BY id DESC LIMIT 1";
    assert_eq!(query(dir.path(), status), "aborted");
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sigterm_interrupts_the_run_with_143_and_keeps_private_models_private() {
    let (reached, barrier) = oneshot::channel();
    let (base, server) = endpoint(Arc::new(Mutex::new(Some(reached)))).await;
    let dir = tempfile::tempdir().unwrap();
    let extra = ["--format", "json", "hello"];
    let child = harness(dir.path(), &base, PRIVATE_MODEL, &extra).spawn().unwrap();
    barrier.await.unwrap();
    let pid = i32::try_from(child.id().unwrap()).unwrap();
    assert!(pid > 1);
    // SAFETY: `pid` is the positive id of the child this test spawned and still holds.
    assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
    let output = child.wait_with_output().await.unwrap();
    let (stdout, stderr) = (String::from_utf8(output.stdout).unwrap(), String::from_utf8(output.stderr).unwrap());
    assert_eq!(output.status.code(), Some(143), "{stderr}");
    let events = lines(&stdout);
    assert!(events[0].get("model").is_none(), "{stdout}");
    let last = events.last().unwrap();
    assert_eq!((&last["status"], &last["exit_code"]), (&json!("aborted"), &json!(143)));
    assert!(!stdout.contains("private-fixture") && !stderr.contains("private-fixture"));
    assert_eq!(query(dir.path(), "SELECT status FROM run"), "interrupted");
    server.abort();
}
