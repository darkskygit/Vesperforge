//! Deterministic integration tests for managed background jobs, live command output,
//! rollback/revert separation, exit wakeups, and startup recovery.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::collections::VecDeque;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use rusqlite::params;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::sync::Notify;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web;
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::sessions::{SessionQuery, SessionUpdate};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{
    ApprovalDecision, ContentPart, KernelCommand, RunPhase, RunProgressStage, ServerEvent,
};
use vf_harness_proto::ext::SandboxPolicy;
use vf_harness_proto::jobs::{JobStatus, JobView, JobWakeMeta};
use vf_harness_proto::rollback::{
    FileRollbackBlocked, FileRollbackChoice, FileRollbackPreflight, FileRollbackSelection,
};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};
use vf_harness_proto::workspace::RevertDiffRequest;

fn mkfifo(path: &Path) {
    let status = Command::new("mkfifo")
        .arg(path)
        .status()
        .expect("run mkfifo");
    assert!(status.success(), "mkfifo failed for {}", path.display());
}

fn init_git_repo(root: &Path) {
    let run = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(root)
            .args(args)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&["init", "-q"]);
    run(&["config", "user.email", "lin@example.com"]);
    run(&["config", "user.name", "Lin"]);
    fs::write(root.join("app.txt"), "line1\nline2\n").unwrap();
    run(&["add", "app.txt"]);
    run(&["commit", "-q", "-m", "init"]);
}

enum ScriptStep {
    Reply(ModelTurn),
    Gate {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        turn: ModelTurn,
    },
    Dynamic(Box<dyn Fn(&ModelRequest) -> ModelTurn + Send + Sync>),
}

struct ScriptModel {
    steps: Mutex<VecDeque<ScriptStep>>,
    seen: Mutex<Vec<ModelRequest>>,
}

impl ScriptModel {
    fn new(steps: Vec<ScriptStep>) -> Arc<Self> {
        Arc::new(Self {
            steps: Mutex::new(steps.into()),
            seen: Mutex::new(Vec::new()),
        })
    }

    fn push(&self, step: ScriptStep) {
        self.steps.lock().unwrap().push_back(step);
    }

    fn seen_count(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

impl Model for ScriptModel {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _on_delta: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            self.seen.lock().unwrap().push(req.clone());
            let next = self.steps.lock().unwrap().pop_front();
            match next {
                Some(ScriptStep::Reply(turn)) => Ok(turn),
                Some(ScriptStep::Gate {
                    entered,
                    release,
                    turn,
                }) => {
                    entered.notify_one();
                    release.notified().await;
                    Ok(turn)
                }
                Some(ScriptStep::Dynamic(f)) => Ok(f(&req)),
                None => Ok(ModelTurn {
                    text: "done".to_owned(),
                    ..ModelTurn::default()
                }),
            }
        })
    }
}

fn call_turn(id: &str, name: &str, args: Value) -> ModelTurn {
    ModelTurn {
        tool_calls: vec![ToolCallReq {
            call_id: id.to_owned(),
            name: name.to_owned(),
            args,
            thought: None,
        }],
        ..ModelTurn::default()
    }
}

fn text_turn(text: &str) -> ModelTurn {
    ModelTurn {
        text: text.to_owned(),
        ..ModelTurn::default()
    }
}

fn extract_last_tool_json(req: &ModelRequest) -> Value {
    let body = req
        .messages
        .iter()
        .rev()
        .find_map(|msg| match msg {
            Message::ToolResult { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .unwrap_or("{}");
    serde_json::from_str(body).unwrap_or(Value::Null)
}

async fn wait_run_done(
    stream: &mut vf_harness::kernel::EventStream,
) -> Vec<vf_harness_proto::events::Envelope> {
    let mut seen = Vec::new();
    while let Some(env) = stream.next().await {
        let done = matches!(
            env.ev,
            ServerEvent::RunState {
                phase: RunPhase::Done | RunPhase::Aborted | RunPhase::Failed | RunPhase::Interrupted,
                ..
            }
        );
        seen.push(env);
        if done {
            break;
        }
    }
    seen
}

fn prompt_cmd(addr: &SessionAddr, op: &str, text: &str) -> KernelCommand {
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

fn start_harness(
    data: &TempDir,
    model: Arc<dyn Model>,
    mode: PermissionMode,
    policy: Option<SandboxPolicy>,
) -> SessionKernel {
    if let Some(policy) = policy {
        let registry = Arc::new(Registry::new(builtin::core_contributions(mode)));
        let data_dir = data.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let trust = vf_harness::ext::trust::TrustStore::json_file(
            data_dir.join("plugin-trust.json"),
        )
        .unwrap();
        let plugin_host = Arc::new(vf_harness::ext::reload::PluginHost::new(
            Arc::new(trust),
            policy,
        ));
        let cfg = KernelConfig {
            data_dir,
            model,
            registry,
            streams: None,
            log_poll: None,
        };
        SessionKernel::start_with_plugin_host(cfg, plugin_host).unwrap()
    } else {
        builtin::start_kernel(data.path().join("data"), model, mode, None).unwrap()
    }
}

async fn spawn_http(kernel: SessionKernel) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = web::router(kernel);
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

/// Shell that waits for one line on the `hold` fifo. It holds the fifo open for reading and
/// writing, so `release_fifo` never waits in `open` and its line stays buffered until the shell
/// reads it. A writer that only opens and closes the fifo can miss a reader still inside `open`.
fn hold_fifo_cmd(hold: &Path) -> String {
    format!("exec 3<>'{}'; read -r _ <&3; exec 3<&-", hold.display())
}

fn release_fifo(hold: &Path) {
    fs::OpenOptions::new()
        .write(true)
        .open(hold)
        .unwrap()
        .write_all(b"go\n")
        .unwrap();
}

/// Watches `fifo` until every writer closes it. The command under test writes one byte to the
/// fifo right after it opens it. The watcher opens its read end beside a writer of its own before
/// it returns, so no `open` on either side waits for the other end, and lets go of that writer
/// once the byte arrives. It sends `Ok(())` at EOF and the error when `open` or `read` fails.
fn watch_fifo_eof(fifo: PathBuf) -> tokio::sync::oneshot::Receiver<std::io::Result<()>> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let opened = open_fifo_reader(&fifo);
    std::thread::spawn(move || {
        let _ = tx.send(opened.and_then(|(mut reader, held)| {
            reader.read_exact(&mut [0u8; 1])?;
            drop(held);
            let mut rest = Vec::new();
            reader.read_to_end(&mut rest)?;
            if rest.is_empty() {
                Ok(())
            } else {
                Err(std::io::Error::other(format!("unexpected fifo bytes {rest:?}")))
            }
        }));
    });
    rx
}

/// Opens a blocking read end of `fifo` and a writer that keeps it from reaching EOF. A
/// nonblocking reader opened first lets the writer open without waiting.
fn open_fifo_reader(fifo: &Path) -> std::io::Result<(fs::File, fs::File)> {
    let probe = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(fifo)?;
    let held = fs::OpenOptions::new().write(true).open(fifo)?;
    let reader = fs::File::open(fifo)?;
    drop(probe);
    Ok((reader, held))
}

#[tokio::test]
async fn watch_fifo_eof_reports_open_errors() {
    let dir = tempfile::tempdir().unwrap();
    let err = watch_fifo_eof(dir.path().join("missing.fifo"))
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[tokio::test]
async fn job_start_wait_live_output_rollback_interlock_and_hunk_revert() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("workspace");
    fs::create_dir_all(&root).unwrap();
    init_git_repo(&root);

    let hold = root.join("hold.fifo");
    let done = root.join("done.fifo");
    mkfifo(&hold);
    mkfifo(&done);

    // Command opens `done` on FD 3, sends the watcher its byte, prints READY, spawns a grandchild
    // reading `hold`, and waits. As long as the shell or its grandchild is alive, `done` stays
    // open. SIGKILL on the group closes FD 3 immediately and delivers EOF to `done_eof`.
    let bg_cmd = format!(
        "exec 3>'{}'; printf x >&3; printf 'READY\\n'; (cat '{}' > /dev/null) & wait",
        done.display(),
        hold.display()
    );

    let model = ScriptModel::new(vec![
        // Step 1: edit app.txt via write tool so rollback has a tracked file and git diff has a change.
        ScriptStep::Reply(call_turn(
            "c1",
            "write",
            json!({ "path": "app.txt", "content": "line1\nline2-edited\n" }),
        )),
        // Step 2: run foreground bash and verify volatile ExecOutputDelta(job_id: None).
        ScriptStep::Reply(call_turn(
            "c2",
            "bash",
            json!({ "command": "printf 'FG_ALPHA\\nFG_BETA\\n'" }),
        )),
        // Step 3: start background job.
        ScriptStep::Reply(call_turn(
            "c3",
            "job_start",
            json!({ "command": bg_cmd }),
        )),
        // Step 4: wait for READY via event-driven job_wait.
        ScriptStep::Dynamic(Box::new(|req| {
            let res = extract_last_tool_json(req);
            let job_id = res["job_id"].as_str().expect("job_id").to_owned();
            call_turn(
                "c4",
                "job_wait",
                json!({ "job_id": job_id, "until_output": "READY", "timeout_ms": 10_000 }),
            )
        })),
        // Step 5: finish turn while background job remains alive.
        ScriptStep::Reply(text_turn("server ready")),
    ]);

    let kernel = start_harness(&data, model, PermissionMode::FullAccess, None);
    let addr = kernel
        .open(root.clone(), HostInjection::default())
        .await
        .unwrap();
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();

    // Start EOF watcher on `done` FIFO (will unblock once the child sends its byte and then dies).
    let done_eof = watch_fifo_eof(done.clone());

    kernel
        .dispatch(prompt_cmd(&addr, "op-1", "start server"))
        .await
        .unwrap();
    let events = wait_run_done(&mut stream).await;

    // 1. Verify foreground bash emitted volatile ExecOutputDelta with job_id: None and seq: None.
    let fg_deltas: String = events
        .iter()
        .filter_map(|env| match &env.ev {
            ServerEvent::ExecOutputDelta {
                job_id: None,
                chunk,
                ..
            } => {
                assert_eq!(env.seq, None, "ExecOutputDelta must be volatile");
                Some(chunk.as_str())
            }
            _ => None,
        })
        .collect();
    assert!(
        fg_deltas.contains("FG_ALPHA") && fg_deltas.contains("FG_BETA"),
        "missing foreground ExecOutputDelta: {fg_deltas:?}"
    );

    // 2. Verify background job emitted JobUpdated (durable) and ExecOutputDelta (volatile).
    let job_id = events
        .iter()
        .find_map(|env| match &env.ev {
            ServerEvent::JobUpdated { job, .. } => {
                assert!(env.seq.is_some(), "JobUpdated must be durable");
                Some(job.job_id.clone())
            }
            _ => None,
        })
        .expect("expected JobUpdated event");
    let bg_deltas: String = events
        .iter()
        .filter_map(|env| match &env.ev {
            ServerEvent::ExecOutputDelta {
                job_id: Some(id),
                chunk,
                ..
            } if id == &job_id => {
                assert_eq!(env.seq, None);
                Some(chunk.as_str())
            }
            _ => None,
        })
        .collect();
    assert!(
        bg_deltas.contains("READY"),
        "missing background ExecOutputDelta: {bg_deltas:?}"
    );

    // 3. Verify RunProgress emitted WaitingJob during job_wait.
    assert!(events.iter().any(|env| matches!(
        &env.ev,
        ServerEvent::RunProgress {
            stage: RunProgressStage::WaitingJob { job_id: id, pattern, backend_stage: None, queue_position: None },
            ..
        } if id == &job_id && pattern.as_deref() == Some("READY")
    )));

    // 4. Verify PathSnapshot.jobs and SessionSummary.running_jobs == 1.
    let snap = kernel.snapshot(&addr).unwrap();
    assert_eq!(snap.jobs.len(), 1);
    assert_eq!(snap.jobs[0].job_id, job_id);
    assert_eq!(snap.jobs[0].branch_id, addr.branch);
    assert_eq!(snap.jobs[0].status, JobStatus::Running);
    assert!(snap.jobs[0].tail_lines.iter().any(|l| l.contains("READY")));

    let page = kernel.list_sessions(&SessionQuery::default()).unwrap();
    let summary = page
        .sessions
        .iter()
        .find(|s| s.uid == addr.session)
        .unwrap();
    assert_eq!(summary.running_jobs, 1);

    // 5. Verify GitDiffView.workspace_busy is FALSE while background job runs, and revert works!
    let diff = kernel.session_diff(&addr.session).unwrap();
    assert!(
        !diff.workspace_busy,
        "running background job must never set GitDiffView.workspace_busy"
    );
    let reverted = kernel
        .revert_session_diff(
            &addr.session,
            RevertDiffRequest::File {
                path: "app.txt".to_owned(),
                confirm_irreversible: true,
            },
        )
        .await
        .unwrap();
    assert!(reverted.reverted);

    // 6. Verify RollbackPreflight reports running_jobs == 1 and blocks FileRollback with 409.
    let tip = snap.head.expect("head node");
    let plan = kernel
        .rollback_preflight(&addr, FileRollbackPreflight { anchor: None, tip })
        .unwrap();
    assert_eq!(plan.running_jobs, 1);
    assert_eq!(plan.blocked, Some(FileRollbackBlocked::BackgroundJobRunning));

    let (base_url, server_handle) = spawn_http(kernel.clone()).await;
    let client = reqwest::Client::new();
    let rollback_cmd = KernelCommand::FileRollback {
        addr: addr.clone(),
        op: OpId("op-rb".to_owned()),
        plan_id: plan.plan_id.clone(),
        plan_fp: plan.plan_fp.clone(),
        choices: vec![FileRollbackSelection {
            path: "app.txt".to_owned(),
            choice: FileRollbackChoice::RestoreBefore,
        }],
    };
    let resp = client
        .post(format!("{base_url}/v1/commands"))
        .header("content-type", "application/json")
        .body(serde_json::to_string(&rollback_cmd).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::CONFLICT);
    let err_json: Value = serde_json::from_str(&resp.text().await.unwrap()).unwrap();
    assert_eq!(err_json["code"], "background_job_running");

    // 7. Stop via HTTP POST /v1/sessions/{uid}/jobs/{job_id}/stop -> grandchild dies (FIFO EOF)
    // and NO job_wake node is created.
    let stop_url = format!("{base_url}/v1/sessions/{}/jobs/{job_id}/stop", addr.session);
    let stop_resp = client.post(&stop_url).send().await.unwrap();
    assert_eq!(stop_resp.status(), reqwest::StatusCode::OK);
    let stopped_view: JobView = serde_json::from_str(&stop_resp.text().await.unwrap()).unwrap();
    assert_eq!(stopped_view.status, JobStatus::Stopped);

    // Grandchild process group must be gone -> `done` FIFO reaches EOF immediately.
    done_eof
        .await
        .unwrap()
        .expect("done FIFO must reach EOF on stop");

    // Idempotent second stop returns 200 Stopped.
    let stop_again = client.post(&stop_url).send().await.unwrap();
    assert_eq!(stop_again.status(), reqwest::StatusCode::OK);
    server_handle.abort();

    // Running jobs is now 0 and no job_wake user node was committed.
    let page_after = kernel.list_sessions(&SessionQuery::default()).unwrap();
    assert_eq!(
        page_after
            .sessions
            .iter()
            .find(|s| s.uid == addr.session)
            .unwrap()
            .running_jobs,
        0
    );
    let snap_after = kernel.snapshot(&addr).unwrap();
    assert!(
        !snap_after
            .nodes
            .iter()
            .any(|n| n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some()),
        "manual stop must never trigger job_wake"
    );
}

#[tokio::test]
async fn job_permissions_plan_readonly_ask_and_limit() {
    // 1. Plan mode denies job_start, job_wait, job_stop with policy_blocked = "plan".
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("plan-ws");
        fs::create_dir_all(&root).unwrap();
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("p1", "job_start", json!({ "command": "true" }))),
            ScriptStep::Reply(call_turn("p2", "job_wait", json!({ "job_id": "job_x" }))),
            ScriptStep::Reply(call_turn("p3", "job_stop", json!({ "job_id": "job_x" }))),
            ScriptStep::Reply(text_turn("done")),
        ]);
        let kernel = start_harness(&data, model, PermissionMode::Plan, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-plan", "try jobs"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;
        let snap = kernel.snapshot(&addr).unwrap();
        let blocked: Vec<_> = snap
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::ToolResult)
            .filter(|n| {
                n.meta
                    .as_ref()
                    .and_then(|m| m.get("policy_blocked"))
                    .and_then(Value::as_str)
                    == Some("plan")
            })
            .collect();
        assert_eq!(blocked.len(), 3, "all three job tools must be plan-blocked");
    }

    // 2. ReadOnly sandbox rejects job_start with exact message.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("ro-ws");
        fs::create_dir_all(&root).unwrap();
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("r1", "job_start", json!({ "command": "true" }))),
            ScriptStep::Reply(text_turn("done")),
        ]);
        let kernel = start_harness(
            &data,
            model,
            PermissionMode::FullAccess,
            Some(SandboxPolicy::read_only()),
        );
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-ro", "try readonly"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;
        let snap = kernel.snapshot(&addr).unwrap();
        let res = snap
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::ToolResult)
            .expect("tool result");
        assert!(
            res.body
                .contains("background jobs require a writable workspace sandbox"),
            "unexpected readonly message: {}",
            res.body
        );
    }

    // 3. Ask mode tags ApprovalRequested with "background", reuses bash command classifier,
    // and allows job_wait / job_stop without a second prompt.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("ask-ws");
        fs::create_dir_all(&root).unwrap();
        let hold = root.join("ask-hold.fifo");
        mkfifo(&hold);
        let bg_cmd = format!("printf 'OK\\n'; cat '{}'", hold.display());

        let model = ScriptModel::new(vec![
            // Dispatcher command: cannot be remembered (session_rule == None), tagged "background".
            ScriptStep::Reply(call_turn("a1", "job_start", json!({ "command": bg_cmd }))),
            // job_wait & job_stop should NOT prompt again.
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "a2",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "OK", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn("a3", "job_stop", json!({ "job_id": job_id }))
            })),
            // Safe simple command: session_rule == Some(command:cargo test), tagged "background".
            ScriptStep::Reply(call_turn(
                "a4",
                "job_start",
                json!({ "command": "cargo test" }),
            )),
            ScriptStep::Reply(text_turn("all good")),
        ]);
        let kernel = start_harness(&data, model, PermissionMode::Ask, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-ask", "ask flow"))
            .await
            .unwrap();

        let mut approvals = Vec::new();
        while let Some(env) = stream.next().await {
            match env.ev {
                ServerEvent::ApprovalRequested {
                    approval,
                    tool,
                    session_rule,
                    scope_tags,
                    ..
                } => {
                    assert_eq!(tool, "job_start", "only job_start should prompt");
                    assert_eq!(scope_tags, vec!["background".to_owned()]);
                    approvals.push((approval.clone(), session_rule.clone()));
                    if approvals.len() == 1 {
                        assert!(session_rule.is_none(), "shell syntax must not be rememberable");
                        kernel
                            .dispatch(KernelCommand::Resolve {
                                approval,
                                decision: ApprovalDecision::Allow,
                            })
                            .await
                            .unwrap();
                    } else {
                        assert_eq!(
                            session_rule.as_ref().map(|r| r.label.as_str()),
                            Some("cargo test")
                        );
                        kernel
                            .dispatch(KernelCommand::Resolve {
                                approval,
                                decision: ApprovalDecision::Deny,
                            })
                            .await
                            .unwrap();
                    }
                }
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                } => break,
                _ => {}
            }
        }
        assert_eq!(approvals.len(), 2);
    }

    // 4. MAX_JOBS_PER_SESSION = 4 enforced. A 5th job returns job_limit_reached, and HTTP stop-all clears all.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("limit-ws");
        fs::create_dir_all(&root).unwrap();
        let hold = root.join("limit-hold.fifo");
        mkfifo(&hold);
        let cmd = format!("cat '{}'", hold.display());
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("l1", "job_start", json!({ "command": cmd }))),
            ScriptStep::Reply(call_turn("l2", "job_start", json!({ "command": cmd }))),
            ScriptStep::Reply(call_turn("l3", "job_start", json!({ "command": cmd }))),
            ScriptStep::Reply(call_turn("l4", "job_start", json!({ "command": cmd }))),
            ScriptStep::Reply(call_turn("l5", "job_start", json!({ "command": cmd }))),
            ScriptStep::Reply(text_turn("limit checked")),
        ]);
        let kernel = start_harness(&data, model, PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-lim", "spawn 5"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        let snap = kernel.snapshot(&addr).unwrap();
        assert_eq!(snap.jobs.len(), 4);
        let fifth_result = snap
            .nodes
            .iter()
            .rev()
            .find(|n| n.kind == NodeKind::ToolResult)
            .expect("fifth tool result");
        assert!(
            fifth_result.body.contains("job_limit_reached"),
            "expected job_limit_reached, got {}",
            fifth_result.body
        );

        let (base_url, server_handle) = spawn_http(kernel.clone()).await;
        let client = reqwest::Client::new();
        let resp = client
            .post(format!("{base_url}/v1/sessions/{}/jobs/stop", addr.session))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        server_handle.abort();

        let page = kernel.list_sessions(&SessionQuery::default()).unwrap();
        assert_eq!(
            page.sessions
                .iter()
                .find(|s| s.uid == addr.session)
                .unwrap()
                .running_jobs,
            0
        );
    }
}

#[tokio::test]
async fn job_archive_kills_grandchildren_without_wake() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("archive-ws");
    fs::create_dir_all(&root).unwrap();
    let hold = root.join("arch-hold.fifo");
    let done = root.join("arch-done.fifo");
    mkfifo(&hold);
    mkfifo(&done);

    let bg_cmd = format!(
        "exec 3>'{}'; printf x >&3; printf 'ALIVE\\n'; (cat '{}' > /dev/null) & wait",
        done.display(),
        hold.display()
    );
    let model = ScriptModel::new(vec![
        ScriptStep::Reply(call_turn("c1", "job_start", json!({ "command": bg_cmd }))),
        ScriptStep::Dynamic(Box::new(|req| {
            let res = extract_last_tool_json(req);
            let job_id = res["job_id"].as_str().expect("job_id").to_owned();
            call_turn(
                "c2",
                "job_wait",
                json!({ "job_id": job_id, "until_output": "ALIVE", "timeout_ms": 10_000 }),
            )
        })),
        ScriptStep::Reply(text_turn("running")),
    ]);
    let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
    let addr = kernel.open(root, HostInjection::default()).await.unwrap();
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let done_eof = watch_fifo_eof(done.clone());

    kernel
        .dispatch(prompt_cmd(&addr, "op-arch", "start"))
        .await
        .unwrap();
    let _ = wait_run_done(&mut stream).await;

    let updated = kernel
        .update_session(
            &addr.session,
            SessionUpdate {
                title: None,
                archived: Some(true),
                force: false,
                expected_meta_rev: 0,
                cwd: None,
            },
        )
        .unwrap();
    assert_eq!(updated.running_jobs, 0);
    done_eof
        .await
        .unwrap()
        .expect("archive must kill grandchildren (EOF)");

    let snap = kernel.snapshot(&addr).unwrap();
    assert_eq!(snap.jobs.len(), 1);
    assert_eq!(snap.jobs[0].status, JobStatus::Stopped);
    assert!(
        !snap
            .nodes
            .iter()
            .any(|n| n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some()),
        "archive stop must never trigger job_wake"
    );
}

#[tokio::test]
async fn job_exit_wakes_idle_branch_and_queues_while_busy() {
    // 1. Idle exit triggers automatic job_wake turn with JobWakeMeta.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("wake-idle-ws");
        fs::create_dir_all(&root).unwrap();
        let hold = root.join("wake-hold.fifo");
        mkfifo(&hold);
        let bg_cmd = format!(
            "printf 'UP\\n'; {}; exit 7",
            hold_fifo_cmd(&hold)
        );

        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("w1", "job_start", json!({ "command": bg_cmd }))),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "w2",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "UP", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Reply(text_turn("first turn done")),
            // Automatic wake turn response:
            ScriptStep::Reply(text_turn("handled exit 7")),
        ]);

        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-w1", "start bg"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        // Release `hold` FIFO so the background job exits with status 7 while branch is idle.
        release_fifo(&hold);

        // Wait for the wake turn to complete.
        let _ = wait_run_done(&mut stream).await;

        let snap = kernel.snapshot(&addr).unwrap();
        let wake_node = snap
            .nodes
            .iter()
            .find(|n| {
                n.kind == NodeKind::User
                    && n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some()
            })
            .expect("expected job_wake user node");
        let wake_meta: JobWakeMeta =
            serde_json::from_value(wake_node.meta.as_ref().unwrap()["job_wake"].clone()).unwrap();
        assert_eq!(wake_meta.reason, "exited 7");
        assert_eq!(snap.jobs[0].status, JobStatus::Exited { exit_code: Some(7) });
    }

    // 2. Exit while branch is busy queues wake without double-running, then runs after turn ends.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("wake-busy-ws");
        fs::create_dir_all(&root).unwrap();
        let hold = root.join("busy-hold.fifo");
        mkfifo(&hold);
        let bg_cmd = format!(
            "printf 'UP\\n'; {}; exit 0",
            hold_fifo_cmd(&hold)
        );

        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("b1", "job_start", json!({ "command": bg_cmd }))),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "b2",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "UP", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Reply(text_turn("started")),
        ]);
        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-b1", "start bg"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        // Enqueue gated second turn + queued wake turn response.
        model.push(ScriptStep::Gate {
            entered: entered.clone(),
            release: release.clone(),
            turn: text_turn("second turn done"),
        });
        model.push(ScriptStep::Reply(text_turn("queued wake handled")));

        kernel
            .dispatch(prompt_cmd(&addr, "op-b2", "busy turn"))
            .await
            .unwrap();
        entered.notified().await;
        let seen_during_busy = model.seen_count();

        // Now let the background job exit while the second turn is actively running.
        release_fifo(&hold);

        // Wait until JobUpdated(Exited) arrives on the stream.
        while let Some(env) = stream.next().await {
            if matches!(
                env.ev,
                ServerEvent::JobUpdated {
                    job: JobView {
                        status: JobStatus::Exited { exit_code: Some(0) },
                        ..
                    },
                    ..
                }
            ) {
                break;
            }
        }
        // Still only the active turn's model call has run (no concurrent double-run).
        assert_eq!(model.seen_count(), seen_during_busy);

        // Release the busy turn. First it finishes, then the queued wake turn runs automatically.
        release.notify_one();
        let _ = wait_run_done(&mut stream).await;
        let _ = wait_run_done(&mut stream).await;

        let snap = kernel.snapshot(&addr).unwrap();
        let wake_node = snap
            .nodes
            .iter()
            .find(|n| {
                n.kind == NodeKind::User
                    && n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some()
            })
            .expect("expected queued job_wake user node");
        let wake_meta: JobWakeMeta =
            serde_json::from_value(wake_node.meta.as_ref().unwrap()["job_wake"].clone()).unwrap();
        assert_eq!(wake_meta.reason, "exited 0");
    }
}

#[tokio::test]
async fn kernel_startup_recovers_stale_running_jobs_as_lost() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("recover-ws");
    fs::create_dir_all(&root).unwrap();

    let model = ScriptModel::new(vec![]);
    let addr = {
        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let conn = db::open(&data.path().join("data/harness.sqlite")).unwrap();
        let session_id: i64 = conn
            .query_row(
                "SELECT id FROM session WHERE uid = ?1",
                [&addr.session],
                |row| row.get(0),
            )
            .unwrap();
        conn.execute(
            "INSERT INTO background_job
             (job_id, session_id, branch_id, call_node_id, owner, command, status, exit_code, started_ms, ended_ms, tail_json)
             VALUES ('job_orphan', ?1, 'main', 1, 'dead-owner', 'cargo watch', 'running', NULL, 100, NULL, '[\"prev\"]')",
            params![session_id],
        )
        .unwrap();
        addr
    };

    // Start a fresh kernel on the same data_dir: startup recovery sweeps `running` -> `lost`.
    let kernel = start_harness(&data, model, PermissionMode::FullAccess, None);
    let snap = kernel.snapshot(&addr).unwrap();
    assert_eq!(snap.jobs.len(), 1);
    assert_eq!(snap.jobs[0].job_id, "job_orphan");
    assert_eq!(snap.jobs[0].status, JobStatus::Lost);
    assert!(snap.jobs[0].ended_ms.is_some());
    assert_eq!(snap.jobs[0].tail_lines, vec!["prev".to_owned()]);

    let page = kernel.list_sessions(&SessionQuery::default()).unwrap();
    assert_eq!(
        page.sessions
            .iter()
            .find(|s| s.uid == addr.session)
            .unwrap()
            .running_jobs,
        0
    );
}

#[tokio::test]
async fn remove_session_worktree_precheck_preserves_running_jobs() {
    let data = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    let root = ws.path().canonicalize().unwrap().join("wt-src");
    fs::create_dir_all(&root).unwrap();
    init_git_repo(&root);

    // 1. Session without a worktree: remove_session_worktree fails with NotFound and keeps job running.
    {
        let hold = root.join("nowt-hold.fifo");
        mkfifo(&hold);
        let bg_cmd = format!("printf 'UP\\n'; cat '{}' > /dev/null", hold.display());
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("nw1", "job_start", json!({ "command": bg_cmd }))),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "nw2",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "UP", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Reply(text_turn("ready")),
        ]);
        let kernel = start_harness(&data, model, PermissionMode::FullAccess, None);
        let addr = kernel
            .open(root.clone(), HostInjection::default())
            .await
            .unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-nw", "start"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        let err = kernel.remove_session_worktree(&addr.session).unwrap_err();
        assert_eq!(err.code(), "not_found");
        let snap = kernel.snapshot(&addr).unwrap();
        assert_eq!(snap.jobs.len(), 1);
        assert_eq!(snap.jobs[0].status, JobStatus::Running);
        let _ = kernel.stop_all_jobs(&addr.session).await.unwrap();
    }

    // 2. Worktree session with an active foreground run: remove_session_worktree fails with
    // run_active and keeps the background job running.
    {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let model = ScriptModel::new(vec![]);
        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel
            .open_isolated(root.clone(), HostInjection::default())
            .await
            .unwrap();
        let wt_root = PathBuf::from(kernel.session_worktree(&addr.session).unwrap().root);
        let hold = wt_root.join("wt-hold.fifo");
        mkfifo(&hold);
        let bg_cmd = format!("printf 'UP\\n'; cat '{}' > /dev/null", hold.display());
        model.push(ScriptStep::Reply(call_turn(
            "wt1",
            "job_start",
            json!({ "command": bg_cmd }),
        )));
        model.push(ScriptStep::Dynamic(Box::new(|req| {
            let res = extract_last_tool_json(req);
            let job_id = res["job_id"].as_str().expect("job_id").to_owned();
            call_turn(
                "wt2",
                "job_wait",
                json!({ "job_id": job_id, "until_output": "UP", "timeout_ms": 10_000 }),
            )
        })));
        model.push(ScriptStep::Reply(text_turn("started")));

        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-wt1", "start"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        model.push(ScriptStep::Gate {
            entered: entered.clone(),
            release: release.clone(),
            turn: text_turn("done"),
        });
        kernel
            .dispatch(prompt_cmd(&addr, "op-wt2", "busy"))
            .await
            .unwrap();
        entered.notified().await;

        let err = kernel.remove_session_worktree(&addr.session).unwrap_err();
        assert_eq!(err.code(), "run_active");
        let snap = kernel.snapshot(&addr).unwrap();
        assert_eq!(snap.jobs[0].status, JobStatus::Running);

        release.notify_one();
        let _ = wait_run_done(&mut stream).await;
        kernel.remove_session_worktree(&addr.session).unwrap();
        let snap_after = kernel.snapshot(&addr).unwrap();
        assert_eq!(snap_after.jobs[0].status, JobStatus::Stopped);
    }
}

#[tokio::test]
async fn job_tools_refused_in_read_only_team_sessions() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("team-ws");
    fs::create_dir_all(&root).unwrap();

    let model = ScriptModel::new(vec![
        ScriptStep::Reply(call_turn("t1", "job_start", json!({ "command": "true" }))),
        ScriptStep::Reply(text_turn("team done")),
    ]);
    let kernel = start_harness(&data, model, PermissionMode::FullAccess, None);
    let ack = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: OpId("op-team".to_owned()),
            workspace: root.to_string_lossy().into_owned(),
            preset: vf_harness_proto::events::TeamPreset::ReadOnly,
            brief: "try background job".to_owned(),
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
        })
        .await
        .unwrap();
    let team_id = ack.result.as_ref().unwrap()["team"].as_i64().unwrap();
    let team_snap = kernel.team_snapshot(team_id).unwrap();
    let lead_uid = team_snap
        .members
        .iter()
        .find(|m| m.lead)
        .expect("team lead")
        .session
        .clone();
    let lead_addr = SessionAddr {
        session: lead_uid,
        branch: "main".to_owned(),
    };
    let mut stream = kernel.subscribe(&lead_addr, Cursor::After(0)).unwrap();
    // Wait for lead run to finish.
    let mut done = kernel
        .snapshot(&lead_addr)
        .unwrap()
        .run
        .is_none();
    while !done {
        if let Some(env) = stream.next().await
            && matches!(
                env.ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done | RunPhase::Failed | RunPhase::Aborted,
                    ..
                }
            )
        {
            done = true;
        }
    }
    let snap = kernel.snapshot(&lead_addr).unwrap();
    let res = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult)
        .expect("tool result");
    assert!(
        res.body.contains(
            "background jobs require an interactive root session or a writable team session"
        ),
        "unexpected team refusal: {}",
        res.body
    );
    assert!(snap.jobs.is_empty());
}

#[tokio::test]
async fn job_wake_skips_plan_mode_move_head_and_preserves_title_preview() {
    // 1. Plan mode skips wake while persisting JobUpdated(Exited).
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("wake-plan-ws");
        fs::create_dir_all(&root).unwrap();
        let hold = root.join("plan-hold.fifo");
        mkfifo(&hold);
        let bg_cmd = format!("printf 'UP\\n'; {}; exit 0", hold_fifo_cmd(&hold));
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("wp1", "job_start", json!({ "command": bg_cmd }))),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "wp2",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "UP", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Reply(text_turn("started")),
        ]);
        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-wp", "original user prompt"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        let calls_before = model.seen_count();
        kernel
            .set_permission_mode(&addr.session, PermissionMode::Plan)
            .unwrap();
        release_fifo(&hold);
        while let Some(env) = stream.next().await {
            if matches!(
                env.ev,
                ServerEvent::JobUpdated {
                    job: JobView {
                        status: JobStatus::Exited { exit_code: Some(0) },
                        ..
                    },
                    ..
                }
            ) {
                break;
            }
        }
        assert_eq!(model.seen_count(), calls_before);
        let snap = kernel.snapshot(&addr).unwrap();
        assert!(!snap
            .nodes
            .iter()
            .any(|n| n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some()));
    }

    // 2. MoveHead away from call_node_id drops stale wake.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("wake-move-ws");
        fs::create_dir_all(&root).unwrap();
        let hold = root.join("move-hold.fifo");
        mkfifo(&hold);
        let bg_cmd = format!("printf 'UP\\n'; {}; exit 0", hold_fifo_cmd(&hold));
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("wm1", "job_start", json!({ "command": bg_cmd }))),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "wm2",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "UP", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Reply(text_turn("started")),
        ]);
        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-wm", "first user message"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        let snap = kernel.snapshot(&addr).unwrap();
        let user_node_id = snap
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::User)
            .unwrap()
            .id;
        kernel
            .dispatch(KernelCommand::MoveHead {
                addr: addr.clone(),
                op: OpId("op-mv".to_owned()),
                to: user_node_id,
                expected_rev: snap.rev,
            })
            .await
            .unwrap();

        let calls_before = model.seen_count();
        release_fifo(&hold);
        while let Some(env) = stream.next().await {
            if matches!(
                env.ev,
                ServerEvent::JobUpdated {
                    job: JobView {
                        status: JobStatus::Exited { exit_code: Some(0) },
                        ..
                    },
                    ..
                }
            ) {
                break;
            }
        }
        assert_eq!(model.seen_count(), calls_before);
        let snap_after = kernel.snapshot(&addr).unwrap();
        assert!(!snap_after
            .nodes
            .iter()
            .any(|n| n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some()));
    }
}

#[tokio::test]
async fn job_wake_dedup_cancel_clear_batching_and_tail_summary() {
    // 1. job_wait observing exit deduplicates wake so no duplicate wake turn runs.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("dedup-ws");
        fs::create_dir_all(&root).unwrap();
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn(
                "d1",
                "job_start",
                json!({ "command": "printf 'QUICK\\n'; exit 0" }),
            )),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn("d2", "job_wait", json!({ "job_id": job_id, "timeout_ms": 10_000 }))
            })),
            ScriptStep::Reply(text_turn("observed exit")),
        ]);
        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-d", "run quick"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;
        let snap = kernel.snapshot(&addr).unwrap();
        assert!(!snap
            .nodes
            .iter()
            .any(|n| n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some()));
        assert_eq!(model.seen_count(), 3);
    }

    // 2. Two jobs exit during one busy turn: batched into ONE wake turn with tail summary.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("batch-ws");
        fs::create_dir_all(&root).unwrap();
        let hold1 = root.join("h1.fifo");
        let hold2 = root.join("h2.fifo");
        mkfifo(&hold1);
        mkfifo(&hold2);
        let cmd1 = format!(
            "printf 'OUT_ONE\\n'; {}; exit 2",
            hold_fifo_cmd(&hold1)
        );
        let cmd2 = format!(
            "printf 'OUT_TWO\\n'; {}; exit 3",
            hold_fifo_cmd(&hold2)
        );

        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("j1", "job_start", json!({ "command": cmd1 }))),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "j1w",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "OUT_ONE", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Reply(call_turn("j2", "job_start", json!({ "command": cmd2 }))),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "j2w",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "OUT_TWO", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Reply(text_turn("both running")),
        ]);
        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-bt1", "start two"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        model.push(ScriptStep::Gate {
            entered: entered.clone(),
            release: release.clone(),
            turn: text_turn("busy finished"),
        });
        model.push(ScriptStep::Reply(text_turn("batched wake handled")));

        kernel
            .dispatch(prompt_cmd(&addr, "op-bt2", "busy turn"))
            .await
            .unwrap();
        entered.notified().await;
        let seen_before_release = model.seen_count();

        release_fifo(&hold1);
        release_fifo(&hold2);

        let mut exited_count = 0usize;
        while let Some(env) = stream.next().await {
            if matches!(
                env.ev,
                ServerEvent::JobUpdated {
                    job: JobView {
                        status: JobStatus::Exited { .. },
                        ..
                    },
                    ..
                }
            ) {
                exited_count += 1;
                if exited_count == 2 {
                    break;
                }
            }
        }
        release.notify_one();
        let _ = wait_run_done(&mut stream).await;
        let _ = wait_run_done(&mut stream).await;

        // Exactly ONE additional model call for both queued wakes combined.
        assert_eq!(model.seen_count(), seen_before_release + 1);
        let snap = kernel.snapshot(&addr).unwrap();
        let wake_nodes: Vec<_> = snap
            .nodes
            .iter()
            .filter(|n| n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some())
            .collect();
        assert_eq!(wake_nodes.len(), 2);
        assert!(wake_nodes.iter().any(|n| n.body.contains("OUT_ONE")));
        assert!(wake_nodes.iter().any(|n| n.body.contains("OUT_TWO")));

        // Verify session title and preview were not polluted by job_wake text.
        let page = kernel.list_sessions(&SessionQuery::default()).unwrap();
        let summary = page
            .sessions
            .iter()
            .find(|s| s.uid == addr.session)
            .unwrap();
        assert_eq!(summary.title, "start two");
        assert_eq!(summary.preview, "batched wake handled");
    }

    // 3. Cancel clears pending wakes so no automatic wake turn runs after Cancel.
    {
        let data = tempfile::tempdir().unwrap();
        let root = data.path().canonicalize().unwrap().join("cancel-ws");
        fs::create_dir_all(&root).unwrap();
        let hold = root.join("c-hold.fifo");
        mkfifo(&hold);
        let bg_cmd = format!("printf 'UP\\n'; {}; exit 0", hold_fifo_cmd(&hold));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let model = ScriptModel::new(vec![
            ScriptStep::Reply(call_turn("c1", "job_start", json!({ "command": bg_cmd }))),
            ScriptStep::Dynamic(Box::new(|req| {
                let res = extract_last_tool_json(req);
                let job_id = res["job_id"].as_str().expect("job_id").to_owned();
                call_turn(
                    "c2",
                    "job_wait",
                    json!({ "job_id": job_id, "until_output": "UP", "timeout_ms": 10_000 }),
                )
            })),
            ScriptStep::Reply(text_turn("started")),
        ]);
        let kernel = start_harness(&data, model.clone(), PermissionMode::FullAccess, None);
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(prompt_cmd(&addr, "op-c1", "start"))
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;

        model.push(ScriptStep::Gate {
            entered: entered.clone(),
            release: release.clone(),
            turn: text_turn("never"),
        });
        kernel
            .dispatch(prompt_cmd(&addr, "op-c2", "to cancel"))
            .await
            .unwrap();
        entered.notified().await;
        let seen_at_cancel = model.seen_count();

        release_fifo(&hold);
        while let Some(env) = stream.next().await {
            if matches!(
                env.ev,
                ServerEvent::JobUpdated {
                    job: JobView {
                        status: JobStatus::Exited { .. },
                        ..
                    },
                    ..
                }
            ) {
                break;
            }
        }
        kernel
            .dispatch(KernelCommand::Cancel { addr: addr.clone() })
            .await
            .unwrap();
        let _ = wait_run_done(&mut stream).await;
        assert_eq!(model.seen_count(), seen_at_cancel);
        let snap = kernel.snapshot(&addr).unwrap();
        assert!(!snap
            .nodes
            .iter()
            .any(|n| n.meta.as_ref().and_then(|m| m.get("job_wake")).is_some()));
    }
}

#[tokio::test]
async fn rollback_preflight_splits_own_and_other_session_jobs() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("shared-ws");
    fs::create_dir_all(&root).unwrap();
    let hold = root.join("other-hold.fifo");
    mkfifo(&hold);
    let bg_cmd = format!("printf 'UP\\n'; cat '{}' > /dev/null", hold.display());

    let model_a = ScriptModel::new(vec![
        ScriptStep::Reply(call_turn(
            "fa1",
            "write",
            json!({ "path": "note.txt", "content": "hello\n" }),
        )),
        ScriptStep::Reply(text_turn("written")),
    ]);
    let model_b = ScriptModel::new(vec![
        ScriptStep::Reply(call_turn("fb1", "job_start", json!({ "command": bg_cmd }))),
        ScriptStep::Dynamic(Box::new(|req| {
            let res = extract_last_tool_json(req);
            let job_id = res["job_id"].as_str().expect("job_id").to_owned();
            call_turn(
                "fb2",
                "job_wait",
                json!({ "job_id": job_id, "until_output": "UP", "timeout_ms": 10_000 }),
            )
        })),
        ScriptStep::Reply(text_turn("bg up")),
    ]);

    let kernel = start_harness(&data, model_a, PermissionMode::FullAccess, None);
    let addr_a = kernel
        .open(root.clone(), HostInjection::default())
        .await
        .unwrap();
    let mut stream_a = kernel.subscribe(&addr_a, Cursor::Live).unwrap();
    kernel
        .dispatch(prompt_cmd(&addr_a, "op-a1", "write note"))
        .await
        .unwrap();
    let _ = wait_run_done(&mut stream_a).await;

    // Start a second session in the same workspace with a running background job.
    let kernel_b = start_harness(&data, model_b, PermissionMode::FullAccess, None);
    let addr_b = kernel_b
        .open(root.clone(), HostInjection::default())
        .await
        .unwrap();
    let mut stream_b = kernel_b.subscribe(&addr_b, Cursor::Live).unwrap();
    kernel_b
        .dispatch(prompt_cmd(&addr_b, "op-b1", "start bg"))
        .await
        .unwrap();
    let _ = wait_run_done(&mut stream_b).await;

    // Session A has 0 own running jobs, 1 other-session running job, and rollback is blocked.
    let tip = kernel.snapshot(&addr_a).unwrap().head.unwrap();
    let plan = kernel
        .rollback_preflight(&addr_a, FileRollbackPreflight { anchor: None, tip })
        .unwrap();
    assert_eq!(plan.running_jobs, 0);
    assert_eq!(plan.other_session_running_jobs, 1);
    assert_eq!(plan.blocked, Some(FileRollbackBlocked::BackgroundJobRunning));

    let _ = kernel_b.stop_all_jobs(&addr_b.session).await.unwrap();
}

#[tokio::test]
async fn stop_job_completes_when_detached_grandchild_holds_pipe() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("detach-ws");
    fs::create_dir_all(&root).unwrap();
    let hold = root.join("main-hold.fifo");
    let detach_hold = root.join("detach-hold.fifo");
    mkfifo(&hold);
    mkfifo(&detach_hold);

    // Spawn a grandchild in its own session that prints READY once it has left the job's
    // process group and keeps stdout open while waiting on `detach_hold`. The main job blocks on
    // `hold`. POSIX `setsid()` comes from Perl because macOS has no `setsid` command.
    let bg_cmd = format!(
        "perl -MPOSIX -e 'POSIX::setsid() or die; exec @ARGV' sh -c \"printf 'READY\\n'; {}\" < /dev/null & cat '{}' > /dev/null",
        hold_fifo_cmd(&detach_hold),
        hold.display()
    );
    let model = ScriptModel::new(vec![
        ScriptStep::Reply(call_turn("dg1", "job_start", json!({ "command": bg_cmd }))),
        ScriptStep::Dynamic(Box::new(|req| {
            let res = extract_last_tool_json(req);
            let job_id = res["job_id"].as_str().expect("job_id").to_owned();
            call_turn(
                "dg2",
                "job_wait",
                json!({ "job_id": job_id, "until_output": "READY", "timeout_ms": 10_000 }),
            )
        })),
        ScriptStep::Reply(text_turn("ready")),
    ]);
    let kernel = start_harness(&data, model, PermissionMode::FullAccess, None);
    let addr = kernel.open(root, HostInjection::default()).await.unwrap();
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    kernel
        .dispatch(prompt_cmd(&addr, "op-dg", "start"))
        .await
        .unwrap();
    let _ = wait_run_done(&mut stream).await;

    let job_id = kernel.snapshot(&addr).unwrap().jobs[0].job_id.clone();
    // Stopping must finish promptly without hanging on the detached grandchild's open stdout fd.
    let stopped = kernel.stop_job(&addr.session, &job_id).await.unwrap();
    assert_eq!(stopped.status, JobStatus::Stopped);

    // Cleanly release the detached grandchild so no test process lingers.
    release_fifo(&detach_hold);
}

#[tokio::test]
async fn reaper_kills_same_pgrp_orphan_after_leader_exits() {
    let data = tempfile::tempdir().unwrap();
    let root = data.path().canonicalize().unwrap().join("orphan-pgrp-ws");
    fs::create_dir_all(&root).unwrap();
    let hold = root.join("orphan-hold.fifo");
    let done = root.join("orphan-done.fifo");
    mkfifo(&hold);
    mkfifo(&done);

    // Leader shell opens `done` on FD 3 and sends the watcher its byte, then spawns a same-pgrp
    // background child that inherits FD 3 (with stdout and stderr closed so pipes hit EOF
    // immediately) and exits 0. The reaper must still kill the process group so `done` reaches
    // EOF promptly.
    let bg_cmd = format!(
        "exec 3>'{}'; printf x >&3; (cat '{}' >/dev/null 2>&1) & exit 0",
        done.display(),
        hold.display()
    );
    let model = ScriptModel::new(vec![
        ScriptStep::Reply(call_turn("op1", "job_start", json!({ "command": bg_cmd }))),
        ScriptStep::Reply(text_turn("launched")),
        ScriptStep::Reply(text_turn("wake handled")),
    ]);
    let kernel = start_harness(&data, model, PermissionMode::FullAccess, None);
    let addr = kernel.open(root, HostInjection::default()).await.unwrap();
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let done_eof = watch_fifo_eof(done.clone());

    kernel
        .dispatch(prompt_cmd(&addr, "op-orphan", "launch orphan"))
        .await
        .unwrap();
    let _ = wait_run_done(&mut stream).await;

    // The same-pgrp orphan must be killed by the reaper so `done` reaches EOF immediately.
    done_eof
        .await
        .unwrap()
        .expect("reaper must kill same-pgrp orphan after leader exits");
}
