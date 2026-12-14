//! Clean-context reviews: the request they send, the findings they stream and keep, cancel, and
//! the branch they leave alone.

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use serde_json::{Value, json};
use tokio::sync::oneshot;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::router;
use vf_harness::kernel::model::{
    CacheProbe, ContextProbeQuery, Delta, Message, Model, ModelError, ModelRequest, ModelTurn,
    ToolCallReq,
};
use vf_harness::kernel::sessions::SessionUpdate;
use vf_harness::kernel::{
    Cursor, EventStream, HostInjection, KernelConfig, KernelError, SessionKernel,
};
use vf_harness_proto::events::{BtwRequest, ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::review::{
    ReviewFindingStatus, ReviewRequest, ReviewSeverity, ReviewStatus, ReviewView,
};
use vf_harness_proto::tree::{OpId, SessionAddr};

/// One scripted model answer. A step with a gate answers once the test releases it, tells
/// `started` when the kernel makes the call, and tells `dropped` when the kernel drops the call
/// first.
struct Step {
    gate: Option<oneshot::Receiver<()>>,
    started: Option<oneshot::Sender<()>>,
    dropped: Option<oneshot::Sender<()>>,
    turn: ModelTurn,
}

#[derive(Default)]
struct Script {
    steps: Mutex<VecDeque<Step>>,
    requests: Mutex<Vec<ModelRequest>>,
    probes: Mutex<Vec<ModelRequest>>,
}

impl Script {
    fn push(&self, turn: ModelTurn) {
        self.steps.lock().unwrap().push_back(Step {
            gate: None,
            started: None,
            dropped: None,
            turn,
        });
    }

    /// Queues a step that waits for the returned sender.
    fn push_gated(&self, turn: ModelTurn) -> oneshot::Sender<()> {
        let (open, gate) = oneshot::channel();
        self.steps.lock().unwrap().push_back(Step {
            gate: Some(gate),
            started: None,
            dropped: None,
            turn,
        });
        open
    }

    /// Queues a step that waits while the test holds the returned sender, and reports when its call
    /// starts and when it is dropped.
    fn push_stuck(
        &self,
    ) -> (
        oneshot::Sender<()>,
        oneshot::Receiver<()>,
        oneshot::Receiver<()>,
    ) {
        let (open, gate) = oneshot::channel();
        let (started, called) = oneshot::channel();
        let (dropped, seen) = oneshot::channel();
        self.steps.lock().unwrap().push_back(Step {
            gate: Some(gate),
            started: Some(started),
            dropped: Some(dropped),
            turn: text("never"),
        });
        (open, called, seen)
    }

    fn requests(&self) -> Vec<ModelRequest> {
        self.requests.lock().unwrap().clone()
    }
}

struct ScriptModel(Arc<Script>);

/// Sends on its sender when the call that holds it is dropped before it answers.
struct DropSignal(Option<oneshot::Sender<()>>);

impl Drop for DropSignal {
    fn drop(&mut self) {
        if let Some(signal) = self.0.take() {
            let _ = signal.send(());
        }
    }
}

impl Model for ScriptModel {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        self.0.requests.lock().unwrap().push(req);
        let step = self.0.steps.lock().unwrap().pop_front();
        Box::pin(async move {
            let Some(step) = step else {
                return Ok(text("NO_FINDINGS"));
            };
            let mut signal = DropSignal(step.dropped);
            if let Some(started) = step.started {
                let _ = started.send(());
            }
            if let Some(gate) = step.gate {
                let _ = gate.await;
            }
            signal.0 = None;
            Ok(step.turn)
        })
    }

    fn probe_context<'a>(&'a self, req: ModelRequest) -> BoxFuture<'a, CacheProbe> {
        self.0.probes.lock().unwrap().push(req);
        Box::pin(async { CacheProbe::unknown() })
    }
}

fn tool_names(req: &ModelRequest) -> Vec<String> {
    req.tools.iter().map(|tool| tool.name.clone()).collect()
}

fn text(text: &str) -> ModelTurn {
    ModelTurn {
        text: text.to_owned(),
        ..ModelTurn::default()
    }
}

fn calls(calls: &[(&str, Value)]) -> ModelTurn {
    ModelTurn {
        tool_calls: calls
            .iter()
            .enumerate()
            .map(|(at, (name, args))| ToolCallReq {
                call_id: format!("call_{at}_{name}"),
                name: (*name).to_owned(),
                args: args.clone(),
                thought: None,
            })
            .collect(),
        ..ModelTurn::default()
    }
}

fn start_kernel(data_dir: &Path, script: &Arc<Script>) -> SessionKernel {
    SessionKernel::start(KernelConfig {
        data_dir: data_dir.to_path_buf(),
        model: Arc::new(ScriptModel(script.clone())),
        registry: Arc::new(Registry::new(builtin::core_contributions(
            PermissionMode::Ask,
        ))),
        streams: None,
        log_poll: None,
    })
    .unwrap()
}

fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(dir)
        .args([
            "-c",
            "user.name=tester",
            "-c",
            "user.email=tester@example.com",
            "-c",
            "commit.gpgSign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A repository with a committed `AGENTS.md` and `src/lib.rs`.
fn repo(dir: &Path) -> PathBuf {
    let repo = dir.join("repo");
    fs::create_dir_all(repo.join("src")).unwrap();
    git(&repo, &["init", "--quiet", "-b", "main"]);
    fs::write(repo.join("AGENTS.md"), "Every change needs a test.\n").unwrap();
    fs::write(repo.join("src/lib.rs"), "pub fn one() -> u32 {\n    1\n}\n").unwrap();
    git(&repo, &["add", "-A"]);
    git(&repo, &["commit", "--quiet", "-m", "initial"]);
    repo.canonicalize().unwrap()
}

fn change(repo: &Path, body: &str) {
    fs::write(
        repo.join("src/lib.rs"),
        format!("pub fn one() -> u32 {{\n    {body}\n}}\n"),
    )
    .unwrap();
}

fn start(kernel: &SessionKernel, addr: &SessionAddr) -> Result<ReviewView, KernelError> {
    let started = kernel.start_review(addr, ReviewRequest::default())?;
    assert!(!started.empty_diff);
    assert_eq!(started.status, ReviewStatus::Running);
    let review = started.review.unwrap();
    assert_eq!(
        started.review_id.as_deref(),
        Some(review.review_id.as_str())
    );
    Ok(review)
}

/// The next review the branch's event stream reports.
async fn next_review(stream: &mut EventStream) -> ReviewView {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = stream.next().await.expect("event stream closed");
            if let ServerEvent::ReviewUpdated { review, .. } = env.ev {
                return review;
            }
        }
    })
    .await
    .expect("no review event")
}

/// Reads review events until one matches.
async fn review_until(stream: &mut EventStream, pred: impl Fn(&ReviewView) -> bool) -> ReviewView {
    loop {
        let review = next_review(stream).await;
        if pred(&review) {
            return review;
        }
    }
}

fn message_text(message: &Message) -> String {
    match message {
        Message::System { text } | Message::User { text, .. } => text.clone(),
        Message::Assistant { text, .. } => text.clone(),
        Message::ToolResult { content, .. } => content.clone(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn review_without_changes_calls_no_model_and_keeps_no_review() {
    let dir = tempfile::tempdir().unwrap();
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let plain = dir.path().join("plain");
    fs::create_dir_all(&plain).unwrap();
    fs::write(plain.join("notes.txt"), "not in Git").unwrap();
    for workspace in [repo(dir.path()), plain] {
        let addr = kernel
            .open(workspace, HostInjection::default())
            .await
            .unwrap();
        let started = kernel
            .start_review(&addr, ReviewRequest::default())
            .unwrap();
        assert!(started.empty_diff);
        assert_eq!(started.status, ReviewStatus::Completed);
        assert_eq!(started.review_id, None);
        assert_eq!(kernel.snapshot(&addr).unwrap().review, None);
    }
    assert!(script.requests().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn review_sends_only_the_diff_and_streams_each_finding_as_it_commits() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    script.push(text("history answer"));
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p1".to_owned()),
            content: vec![ContentPart::Text {
                text: "private conversation marker".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = stream.next().await.unwrap();
            if matches!(
                env.ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            ) {
                return;
            }
        }
    })
    .await
    .unwrap();
    let before = kernel.snapshot(&addr).unwrap();
    let sessions = kernel.health().unwrap().sessions;
    let run_requests = script.requests().len();

    change(&repo, "2");
    script.push(calls(&[
        ("read", json!({"path": "src/lib.rs"})),
        (
            "report_finding",
            json!({"severity": "issue", "path": "src/lib.rs", "line": 2, "body": "returns 2"}),
        ),
        (
            "report_finding",
            json!({"severity": "issue", "path": "../etc/passwd", "body": "outside"}),
        ),
        (
            "report_finding",
            json!({"severity": "p0", "body": "unknown severity"}),
        ),
    ]));
    let second = script.push_gated(calls(&[(
        "report_finding",
        json!({"severity": "suggestion", "body": "add a test"}),
    )]));
    let last = script.push_gated(text("two findings"));
    let review = start(&kernel, &addr).unwrap();
    assert!(review.findings.is_empty());
    let diff = kernel.session_diff(&addr.session).unwrap();
    let hash = diff.file_hashes["src/lib.rs"].clone();
    assert_eq!(review.file_hashes, diff.file_hashes);

    // The first finding arrives while the model still holds its second answer.
    let one = review_until(&mut stream, |review| review.findings.len() == 1).await;
    assert_eq!(one.status, ReviewStatus::Running);
    let finding = &one.findings[0];
    assert_eq!(finding.severity, ReviewSeverity::Issue);
    assert_eq!(finding.path.as_deref(), Some("src/lib.rs"));
    assert_eq!(finding.line, Some(2));
    assert_eq!(finding.file_diff_hash.as_deref(), Some(hash.as_str()));
    assert_eq!(finding.status, ReviewFindingStatus::Open);
    second.send(()).unwrap();
    let two = review_until(&mut stream, |review| review.findings.len() == 2).await;
    assert_eq!(two.findings[1].path, None);
    assert_eq!(two.findings[1].file_diff_hash, None);
    assert_eq!(two.findings[1].severity, ReviewSeverity::Suggestion);
    last.send(()).unwrap();
    let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
    assert_eq!(done.status, ReviewStatus::Completed);
    assert_eq!(done.findings.len(), 2);
    assert!(!done.diff_truncated);

    let requests = script.requests().split_off(run_requests);
    assert_eq!(requests.len(), 3);
    for request in &requests {
        assert!(request.ephemeral_store);
        assert!(!request.disable_tool_calls);
        assert_eq!(
            request.cache_key.as_deref(),
            Some(format!("review:{}:{}", addr.session, review.review_id).as_str())
        );
        let mut tools: Vec<&str> = request
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        tools.sort_unstable();
        assert_eq!(tools, ["bash", "read", "report_finding"]);
        for message in &request.messages {
            assert!(!message_text(message).contains("private conversation marker"));
            assert!(!message_text(message).contains("history answer"));
        }
    }
    let first = &requests[0].messages;
    assert_eq!(first.len(), 2);
    assert!(
        matches!(&first[0], Message::System { text } if text.contains("Every change needs a test."))
    );
    assert!(matches!(&first[1], Message::User { text, .. }
        if text.contains("diff --git a/src/lib.rs b/src/lib.rs") && text.contains("+    2")));
    let results: Vec<(String, bool)> = requests[1]
        .messages
        .iter()
        .filter_map(|message| match message {
            Message::ToolResult {
                content, is_error, ..
            } => Some((content.clone(), *is_error)),
            _ => None,
        })
        .collect();
    assert_eq!(results.len(), 4);
    assert!(
        !results[0].1 && results[0].0.contains("pub fn one"),
        "{results:?}"
    );
    assert_eq!(results[1], ("Recorded".to_owned(), false));
    assert!(results[2].1 && results[2].0.contains("not a file of the workspace"));
    assert!(results[3].1 && results[3].0.contains("severity"));

    // The branch, its log and the session list stay as they were.
    let after = kernel.snapshot(&addr).unwrap();
    assert_eq!(after.nodes, before.nodes);
    assert_eq!(
        (after.head, after.rev, after.last_seq),
        (before.head, before.rev, before.last_seq)
    );
    assert_eq!(after.review.as_ref(), Some(&done));
    assert_eq!(kernel.health().unwrap().sessions, sessions);

    // A later change of the file gives it another hash, so the client drops the finding.
    change(&repo, "3");
    let changed = kernel.session_diff(&addr.session).unwrap();
    assert_ne!(changed.file_hashes["src/lib.rs"], hash);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reply_without_findings_becomes_one_suggestion_unless_it_says_none() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    change(&repo, "2");
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    for (reply, expected) in [
        ("The function now returns 2 but its callers expect 1.", 1),
        ("NO_FINDINGS", 0),
    ] {
        script.push(text(reply));
        start(&kernel, &addr).unwrap();
        let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
        assert_eq!(done.status, ReviewStatus::Completed);
        assert_eq!(done.findings.len(), expected, "{reply}");
        if let Some(finding) = done.findings.first() {
            assert_eq!(finding.severity, ReviewSeverity::Suggestion);
            assert_eq!((finding.path.as_ref(), finding.line), (None, None));
            assert_eq!(finding.body, reply);
        }
        // A new review replaced the previous one.
        assert_eq!(kernel.snapshot(&addr).unwrap().review, Some(done));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finding_status_persists_across_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let data = dir.path().join("data");
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&data, &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    change(&repo, "2");
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    script.push(calls(&[(
        "report_finding",
        json!({"severity": "issue", "path": "src/lib.rs", "line": 2, "end_line": 2, "body": "two"}),
    )]));
    start(&kernel, &addr).unwrap();
    let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
    let id = done.findings[0].id.clone();
    for status in [
        ReviewFindingStatus::Steered,
        ReviewFindingStatus::Dismissed,
        ReviewFindingStatus::Open,
        ReviewFindingStatus::Dismissed,
    ] {
        let review = kernel.set_review_finding(&addr, &id, status).unwrap();
        assert_eq!(review.findings[0].status, status);
        assert_eq!(next_review(&mut stream).await, review);
        assert_eq!(kernel.snapshot(&addr).unwrap().review, Some(review));
    }
    assert!(matches!(
        kernel.set_review_finding(&addr, "f-missing", ReviewFindingStatus::Open),
        Err(KernelError::NotFound(_))
    ));
    let other = SessionAddr {
        session: addr.session.clone(),
        branch: "other".to_owned(),
    };
    assert!(
        kernel
            .set_review_finding(&other, &id, ReviewFindingStatus::Open)
            .is_err()
    );
    drop(stream);
    drop(kernel);

    let kernel = start_kernel(&data, &script);
    let review = kernel.snapshot(&addr).unwrap().review.unwrap();
    assert_eq!(review.status, ReviewStatus::Completed);
    assert_eq!(review.findings.len(), 1);
    assert_eq!(review.findings[0].status, ReviewFindingStatus::Dismissed);
    assert_eq!(review.findings[0].end_line, Some(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_stops_a_running_review_at_once_and_keeps_its_findings() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    change(&repo, "2");
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    script.push(calls(&[(
        "report_finding",
        json!({"severity": "issue", "path": "src/lib.rs", "body": "two"}),
    )]));
    let (_open, started, dropped) = script.push_stuck();
    let review = start(&kernel, &addr).unwrap();
    assert!(matches!(
        kernel.start_review(&addr, ReviewRequest::default()),
        Err(KernelError::Rejected {
            code: "review_running",
            ..
        })
    ));
    review_until(&mut stream, |review| review.findings.len() == 1).await;
    // Cancel only once the second call runs, so the kernel has a call to drop.
    tokio::time::timeout(Duration::from_secs(30), started)
        .await
        .unwrap()
        .unwrap();

    let cancelled = kernel.cancel_review(&addr, &review.review_id).unwrap();
    assert_eq!(cancelled.status, ReviewStatus::Cancelled);
    assert_eq!(cancelled.findings.len(), 1);
    assert_eq!(next_review(&mut stream).await, cancelled);
    // The model call that still ran is dropped.
    tokio::time::timeout(Duration::from_secs(30), dropped)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        kernel.cancel_review(&addr, &review.review_id).unwrap(),
        cancelled
    );
    assert_eq!(kernel.snapshot(&addr).unwrap().review, Some(cancelled));
    assert!(matches!(
        kernel.cancel_review(&addr, "r-missing"),
        Err(KernelError::NotFound(_))
    ));

    // A new review replaces the cancelled one.
    script.push(text("NO_FINDINGS"));
    let next = start(&kernel, &addr).unwrap();
    assert_ne!(next.review_id, review.review_id);
    let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
    assert_eq!(done.review_id, next.review_id);
    assert!(done.findings.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn review_refuses_to_start_while_a_run_of_the_session_runs() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    change(&repo, "2");
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let release = script.push_gated(text("answer"));
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p1".to_owned()),
            content: vec![ContentPart::Text {
                text: "work".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    assert!(matches!(
        kernel.start_review(&addr, ReviewRequest::default()),
        Err(KernelError::Rejected {
            code: "session_running",
            ..
        })
    ));
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = stream.next().await.unwrap();
            if matches!(
                env.ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            ) {
                return;
            }
        }
    })
    .await
    .unwrap();
    script.push(text("NO_FINDINGS"));
    start(&kernel, &addr).unwrap();
    let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
    assert_eq!(done.status, ReviewStatus::Completed);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn review_routes_check_their_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = router(kernel);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();
    let branch = format!(
        "{base}/v1/sessions/{}/branches/{}",
        addr.session, addr.branch
    );
    let send = |request: reqwest::RequestBuilder, body: Option<Value>| async move {
        let request = match body {
            Some(body) => request
                .header("content-type", "application/json")
                .body(body.to_string()),
            None => request,
        };
        let response = request.send().await.unwrap();
        let status = StatusCode::from_u16(response.status().as_u16()).unwrap();
        let body: Value = serde_json::from_slice(&response.bytes().await.unwrap()).unwrap();
        (status, body)
    };
    let (status, body) = send(client.post(format!("{branch}/review")), None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["empty_diff"], true);
    assert_eq!(body["status"], "completed");
    let cases = [
        (
            client.post(format!("{branch}/review")),
            json!({"focus": "tests", "model": "other"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            client.post(format!("{branch}/review")),
            json!({"base": "HEAD"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            client.patch(format!("{branch}/review/findings/f-missing")),
            json!({"status": "open", "note": "x"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            client.patch(format!("{branch}/review/findings/f-missing")),
            json!({"status": "open"}),
            StatusCode::NOT_FOUND,
        ),
        (
            client.post(format!("{branch}/review/r-missing/cancel")),
            json!({}),
            StatusCode::NOT_FOUND,
        ),
    ];
    for (request, body, expected) in cases {
        let (status, answer) = send(request, Some(body.clone())).await;
        assert_eq!(status, expected, "{body} {answer}");
    }
    let (status, body) = send(client.get(format!("{branch}/review")), None).await;
    assert_eq!((status, body), (StatusCode::OK, json!({"review": null})));
    change(&repo, "2");
    let (status, body) = send(
        client.post(format!("{branch}/review")),
        Some(json!({"focus": "the return value"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["empty_diff"], false);
    assert_eq!(body["status"], "running");
    let review_id = body["review_id"].as_str().unwrap().to_owned();
    let (status, body) = send(client.get(format!("{branch}/review")), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["review"]["review_id"], review_id.as_str());
    let (status, body) = send(
        client.post(format!("{branch}/review/{review_id}/cancel")),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(matches!(
        body["status"].as_str(),
        Some("cancelled" | "completed")
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn steps_that_run_out_fail_without_findings_and_the_last_step_can_only_report() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    change(&repo, "2");
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let read = || calls(&[("read", json!({"path": "src/lib.rs"}))]);
    let report = || {
        calls(&[(
            "report_finding",
            json!({"severity": "issue", "path": "src/lib.rs", "body": "two"}),
        )])
    };
    for (last, status, error, findings) in [
        (
            read(),
            ReviewStatus::Failed,
            Some("review reached the step limit before concluding"),
            0,
        ),
        (report(), ReviewStatus::Completed, None, 1),
    ] {
        let before = script.requests().len();
        for _ in 0..5 {
            script.push(read());
        }
        script.push(last);
        start(&kernel, &addr).unwrap();
        let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
        assert_eq!(done.status, status);
        assert_eq!(done.error.as_deref(), error);
        assert_eq!(done.findings.len(), findings);
        let requests = script.requests().split_off(before);
        assert_eq!(requests.len(), 6);
        for request in &requests[..5] {
            assert_eq!(request.tools.len(), 3);
        }
        let tools: Vec<&str> = requests[5]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert_eq!(tools, ["report_finding"]);
        assert!(
            matches!(requests[5].messages.last(), Some(Message::User { text, .. })
            if text.contains("last step"))
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn report_finding_normalizes_paths_and_refuses_directories() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    change(&repo, "2");
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    script.push(calls(&[
        (
            "report_finding",
            json!({"severity": "issue", "path": "./src//./lib.rs", "line": 2, "body": "two"}),
        ),
        (
            "report_finding",
            json!({"severity": "issue", "path": "src", "body": "a directory"}),
        ),
        (
            "report_finding",
            json!({"severity": "issue", "path": ".git/config", "body": "git"}),
        ),
        (
            "report_finding",
            json!({"severity": "suggestion", "path": "AGENTS.md", "body": "unchanged file"}),
        ),
    ]));
    let review = start(&kernel, &addr).unwrap();
    let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
    let paths: Vec<Option<&str>> = done
        .findings
        .iter()
        .map(|finding| finding.path.as_deref())
        .collect();
    assert_eq!(paths, [Some("src/lib.rs"), Some("AGENTS.md")]);
    assert_eq!(
        done.findings[0].file_diff_hash.as_ref(),
        review.file_hashes.get("src/lib.rs")
    );
    assert_eq!(done.findings[1].file_diff_hash, None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_diff_past_the_view_limit_marks_the_review_truncated() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let long: String = (0..1000).map(|line| format!("line {line}\n")).collect();
    fs::write(repo.join("src/long.txt"), long).unwrap();
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    script.push(text("NO_FINDINGS"));
    let review = start(&kernel, &addr).unwrap();
    assert!(review.diff_truncated);
    let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
    assert_eq!(done.status, ReviewStatus::Completed);
    assert!(done.findings.is_empty());
    assert!(done.diff_truncated);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn archiving_a_session_or_removing_its_worktree_cancels_its_review() {
    for archive in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let repo = repo(dir.path());
        let script = Arc::new(Script::default());
        let kernel = start_kernel(&dir.path().join("data"), &script);
        let addr = if archive {
            kernel.open(repo.clone(), HostInjection::default()).await
        } else {
            kernel
                .open_isolated(repo.clone(), HostInjection::default())
                .await
        }
        .unwrap();
        let root = PathBuf::from(
            kernel
                .session_worktree(&addr.session)
                .map_or_else(|_| repo.to_string_lossy().into_owned(), |info| info.root),
        );
        change(&root, "2");
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        let (_open, started, dropped) = script.push_stuck();
        let review = start(&kernel, &addr).unwrap();
        // Archive or remove only once the review calls the model, so the kernel has a call to drop.
        tokio::time::timeout(Duration::from_secs(30), started)
            .await
            .unwrap()
            .unwrap();
        if archive {
            kernel
                .update_session(
                    &addr.session,
                    SessionUpdate {
                        expected_meta_rev: 0,
                        title: None,
                        archived: Some(true),
                        force: false,
                        cwd: None,
                    },
                )
                .unwrap();
        } else {
            kernel.remove_session_worktree(&addr.session).unwrap();
        }
        let cancelled =
            review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
        assert_eq!(cancelled.review_id, review.review_id);
        assert_eq!(
            cancelled.status,
            ReviewStatus::Cancelled,
            "archive {archive}"
        );
        tokio::time::timeout(Duration::from_secs(30), dropped)
            .await
            .unwrap()
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fenced_run_or_a_rollback_intent_refuses_a_review() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let data = dir.path().join("data");
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&data, &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    change(&repo, "2");
    let db = rusqlite::Connection::open(data.join("harness.sqlite")).unwrap();
    db.busy_timeout(Duration::from_secs(5)).unwrap();
    // The rows below stand for state another process left, without its nodes.
    db.pragma_update(None, "foreign_keys", false).unwrap();
    let session: i64 = db
        .query_row(
            "SELECT id FROM session WHERE uid = ?1",
            [&addr.session],
            |row| row.get(0),
        )
        .unwrap();
    db.execute(
        "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
         VALUES (?1, 'other', 'gone', 1, 'fenced', 0, ?2)",
        rusqlite::params![session, vf_harness::kernel::db::WRITE_LOCK_PROTOCOL],
    )
    .unwrap();
    assert!(matches!(
        kernel.start_review(&addr, ReviewRequest::default()),
        Err(KernelError::Rejected {
            code: "session_running",
            ..
        })
    ));
    db.execute(
        "UPDATE run SET status = 'done' WHERE session_id = ?1",
        [session],
    )
    .unwrap();
    db.execute(
        "INSERT INTO file_rollback_file (node_id, file_path, owner, workspace_root, state,
             initial_outcome, updated_ms, restore_json, lock_protocol)
         VALUES (1, 'src/lib.rs', 'gone', ?1, 'intent', 'restored', 0, '{}', ?2)",
        rusqlite::params![repo.to_string_lossy(), vf_harness::kernel::db::WRITE_LOCK_PROTOCOL],
    )
    .unwrap();
    assert!(matches!(
        kernel.start_review(&addr, ReviewRequest::default()),
        Err(KernelError::Rejected {
            code: "rollback_active",
            ..
        })
    ));
    db.execute("DELETE FROM file_rollback_file", []).unwrap();
    script.push(text("NO_FINDINGS"));
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    start(&kernel, &addr).unwrap();
    let done = review_until(&mut stream, |review| review.status != ReviewStatus::Running).await;
    assert_eq!(done.status, ReviewStatus::Completed);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_context_probe_and_a_side_question_send_the_tools_of_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let repo = repo(dir.path());
    let script = Arc::new(Script::default());
    let kernel = start_kernel(&dir.path().join("data"), &script);
    let addr = kernel
        .open(repo.clone(), HostInjection::default())
        .await
        .unwrap();
    let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    script.push(text("answer"));
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p1".to_owned()),
            content: vec![ContentPart::Text {
                text: "hello".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = stream.next().await.unwrap();
            if matches!(
                env.ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            ) {
                return;
            }
        }
    })
    .await
    .unwrap();

    kernel
        .probe_context(&addr, ContextProbeQuery::default())
        .await
        .unwrap();
    let call = kernel
        .prepare_btw(
            &addr,
            &BtwRequest {
                question: "what did I ask?".to_owned(),
                head: None,
            },
        )
        .unwrap();
    kernel.run_btw(call, &|_| {}).await.unwrap();
    let requests = script.requests();
    let run = tool_names(&requests[0]);
    let probe = tool_names(&script.probes.lock().unwrap()[0]);
    assert_eq!(probe, run);
    assert_eq!(tool_names(&requests[1]), run);
    for team_tool in ["send", "wait_for", "start_member", "retire_member"] {
        assert!(!run.iter().any(|name| name == team_tool), "{team_tool}");
    }
}
