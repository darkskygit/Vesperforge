//! Boundary contracts of the session kernel, run against a scripted model and gated tools.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Registry, Tool, ToolCtx, ToolDecision,
    ToolGuard, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelIdentity, ModelRequest, ModelSelection, ModelTurn,
    SKIPPED_TEXT, ToolCallReq, UNKNOWN_TEXT,
};
use vf_harness::kernel::{
    Cursor, EventStream, HostInjection, KernelConfig, KernelError, SessionKernel, db,
};
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, Envelope, KernelCommand, RunPhase,
    RunProgressStage, ServerEvent,
};
use vf_harness_proto::tree::{ExecClass, NodeKind, OpId, SessionAddr};

/// Answers by the last message: `parallel` asks for three gated calls, `call <tool> <id>` for one,
/// a tool result gets `done` and anything else gets `ok`.
#[derive(Default)]
struct ScriptModel {
    calls: AtomicUsize,
    seen: Mutex<Vec<ModelRequest>>,
    known_identity: bool,
}

impl ScriptModel {
    fn count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

fn call(id: &str, tool: &str) -> ToolCallReq {
    ToolCallReq {
        call_id: format!("call_{}", id.to_lowercase()),
        name: tool.to_owned(),
        args: json!({ "id": id }),
        thought: None,
    }
}

impl Model for ScriptModel {
    fn family(&self) -> &str {
        "script"
    }

    fn identity(&self, _: Option<&ModelSelection>) -> Option<ModelIdentity> {
        self.known_identity.then(|| ModelIdentity {
            provider: "fixture-provider".into(),
            protocol: "fixture-protocol".into(),
            model: "fixture-model".into(),
        })
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let last = req.messages.last().cloned();
            self.seen.lock().unwrap().push(req);
            let mut turn = ModelTurn {
                provider: "script".to_owned(),
                protocol: "script".to_owned(),
                model: "m".to_owned(),
                ..ModelTurn::default()
            };
            match last {
                Some(Message::User { text, .. }) if text == "parallel" => {
                    turn.tool_calls = vec![call("A", "gate"), call("B", "gate"), call("C", "gate")];
                }
                Some(Message::User { text, .. }) if text.starts_with("call ") => {
                    let parts: Vec<&str> = text.split(' ').collect();
                    turn.tool_calls = vec![call(parts[2], parts[1])];
                }
                Some(Message::ToolResult { .. }) => turn.text = "done".to_owned(),
                _ => {
                    sink(Delta::Reasoning("r".to_owned()));
                    sink(Delta::Text("ok".to_owned()));
                    turn.reasoning = "r".to_owned();
                    turn.text = "ok".to_owned();
                }
            }
            Ok(turn)
        })
    }
}

/// A tool that blocks until the test releases its `id`.
struct Gate {
    spec: ToolSpec,
    gates: Mutex<HashMap<String, Arc<Notify>>>,
    runs: AtomicUsize,
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            spec: ToolSpec {
                name: "gate".to_owned(),
                description: "test gate".to_owned(),
                parameters: json!({ "type": "object" }),
                class: ExecClass::Shell,
            },
            gates: Mutex::new(HashMap::new()),
            runs: AtomicUsize::new(0),
        })
    }

    fn notify(&self, id: &str) -> Arc<Notify> {
        self.gates
            .lock()
            .unwrap()
            .entry(id.to_owned())
            .or_default()
            .clone()
    }

    fn release(&self, id: &str) {
        self.notify(id).notify_one();
    }

    fn runs(&self) -> usize {
        self.runs.load(Ordering::SeqCst)
    }
}

impl Tool for Gate {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let id = args["id"].as_str().unwrap_or_default().to_owned();
            self.notify(&id).notified().await;
            self.runs.fetch_add(1, Ordering::SeqCst);
            ToolOutput::ok(format!("result {id}"))
        })
    }
}

struct Vote(ToolDecision);

impl ToolGuard for Vote {
    fn decide(&self, _input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        Ok(self.0)
    }
}

struct Harness {
    kernel: SessionKernel,
    model: Arc<ScriptModel>,
    gate: Arc<Gate>,
}

fn start(dir: &Path, vote: ToolDecision) -> Harness {
    start_with_options(dir, vote, ScriptModel::default(), None)
}

fn start_with_model(dir: &Path, vote: ToolDecision, model: ScriptModel) -> Harness {
    start_with_options(dir, vote, model, None)
}

fn start_with_options(
    dir: &Path,
    vote: ToolDecision,
    model: ScriptModel,
    log_poll: Option<Duration>,
) -> Harness {
    let model = Arc::new(model);
    let gate = Gate::new();
    let registry = Registry::new(vec![
        Contribution {
            origin: Origin::Core,
            plugin_id: "test".to_owned(),
            order: 0,
            item: Item::Tool(gate.clone()),
        },
        Contribution {
            origin: Origin::Core,
            plugin_id: "test.guard".to_owned(),
            order: 0,
            item: Item::Guard(Arc::new(Vote(vote))),
        },
    ]);
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.join("data"),
        model: model.clone(),
        registry: Arc::new(registry),
        streams: None,
        log_poll,
    })
    .unwrap();
    Harness {
        kernel,
        model,
        gate,
    }
}

fn text(t: &str) -> Vec<ContentPart> {
    vec![ContentPart::Text { text: t.to_owned() }]
}

fn prompt(addr: &SessionAddr, op: &str, t: &str, turn_key: Option<&str>) -> KernelCommand {
    KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId(op.to_owned()),
        content: text(t),
        expected_head: None,
        turn_key: turn_key.map(str::to_owned),
        plan_implement: false,
    }
}

async fn until(stream: &mut EventStream, pred: impl Fn(&Envelope) -> bool) -> Envelope {
    let mut seen = Vec::new();
    let found = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = stream.next().await.expect("event stream closed");
            if pred(&env) {
                return env;
            }
            seen.push(format!(
                "{:?} {}",
                env.seq,
                serde_json::to_string(&env.ev).unwrap()
            ));
        }
    })
    .await;
    found.unwrap_or_else(|_| panic!("event did not arrive, saw:\n{}", seen.join("\n")))
}

fn is_phase(env: &Envelope, want: RunPhase) -> bool {
    matches!(&env.ev, ServerEvent::RunState { phase, .. } if *phase == want)
}

fn committed(env: &Envelope, kind: NodeKind, body: &str) -> Option<i64> {
    match &env.ev {
        ServerEvent::NodeCommitted { node, .. } if node.kind == kind && node.body == body => {
            Some(node.id)
        }
        _ => None,
    }
}

fn sql_count(dir: &Path, sql: &str) -> i64 {
    let conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    conn.query_row(sql, [], |row| row.get(0)).unwrap()
}

fn sql_text(dir: &Path, sql: &str) -> String {
    let conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    conn.query_row(sql, [], |row| row.get(0)).unwrap()
}

#[tokio::test]
async fn replay_checks_generation_completeness_session_and_each_identity_component() {
    let dir = tempfile::tempdir().unwrap();
    let h = start_with_model(
        dir.path(),
        ToolDecision::Allow,
        ScriptModel {
            known_identity: true,
            ..Default::default()
        },
    );
    let addr = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    h.kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let tx = conn.transaction().unwrap();
    let mut parent = None;
    let mut tags = Vec::new();
    for (tag, session, provider, protocol, model, with_opaque) in [
        (
            "valid",
            1,
            "fixture-provider",
            "fixture-protocol",
            "fixture-model",
            true,
        ),
        (
            "tool-only",
            1,
            "fixture-provider",
            "fixture-protocol",
            "fixture-model",
            false,
        ),
        (
            "truncated",
            1,
            "fixture-provider",
            "fixture-protocol",
            "fixture-model",
            true,
        ),
        (
            "another-session",
            2,
            "fixture-provider",
            "fixture-protocol",
            "fixture-model",
            true,
        ),
        (
            "another-endpoint",
            1,
            "other-provider",
            "fixture-protocol",
            "fixture-model",
            true,
        ),
        (
            "another-protocol",
            1,
            "fixture-provider",
            "other-protocol",
            "fixture-model",
            true,
        ),
        (
            "another-model",
            1,
            "fixture-provider",
            "fixture-protocol",
            "other-model",
            true,
        ),
        ("legacy", 1, "", "fixture-protocol", "fixture-model", true),
    ] {
        tx.execute(
            "INSERT INTO generation (session_id, registry_rev, provider, protocol, model, response_id)
             VALUES (?1, 0, ?2, ?3, ?4, 'unused-response')",
            rusqlite::params![session, provider, protocol, model],
        ).unwrap();
        let generation = tx.last_insert_rowid();
        if with_opaque {
            tx.execute(
                "INSERT INTO node (session_id,parent_id,gen_id,kind,body,created_ms)
                 VALUES (1,?1,?2,'reasoning',?3,0)",
                rusqlite::params![parent, generation, tag],
            )
            .unwrap();
            parent = Some(tx.last_insert_rowid());
            tx.execute(
                "INSERT INTO provider_opaque (node_id,provider_family,opaque_blob) VALUES (?1,'script',?2)",
                rusqlite::params![parent, tag.as_bytes()],
            ).unwrap();
        }
        tx.execute(
            "INSERT INTO node (session_id,parent_id,gen_id,kind,call_id,meta_json,created_ms)
             VALUES (1,?1,?2,'tool_call',?3,?4,0)",
            rusqlite::params![
                parent,
                generation,
                tag,
                json!({"tool":"fixture-tool","args":{"tag":tag},"thought":format!("sig-{tag}")})
                    .to_string(),
            ],
        )
        .unwrap();
        let call = tx.last_insert_rowid();
        if tag == "truncated" {
            tx.execute(
                "INSERT INTO node (session_id,parent_id,gen_id,kind,created_ms)
                 VALUES (1,?1,?2,'assistant',0)",
                rusqlite::params![call, generation],
            )
            .unwrap();
        }
        tx.execute(
            "INSERT INTO node (session_id,parent_id,kind,call_node_id,call_id,body,created_ms)
             VALUES (1,?1,'tool_result',?1,?2,?2,0)",
            rusqlite::params![call, tag],
        )
        .unwrap();
        parent = Some(tx.last_insert_rowid());
        tags.push(tag);
    }
    tx.execute(
        "UPDATE branch SET head_node_id = ?1 WHERE session_id = 1",
        [parent],
    )
    .unwrap();
    tx.commit().unwrap();

    let mut events = h.kernel.subscribe(&addr, Cursor::Live).unwrap();
    h.kernel
        .dispatch(prompt(&addr, "replay", "replay", None))
        .await
        .unwrap();
    until(&mut events, |event| is_phase(event, RunPhase::Done)).await;
    let requests = h.model.seen.lock().unwrap();
    let projected: Vec<_> = requests[0]
        .messages
        .iter()
        .filter_map(|message| match message {
            Message::Assistant {
                reasoning,
                opaque,
                tool_calls,
                ..
            } => Some((reasoning, opaque, &tool_calls[0])),
            _ => None,
        })
        .collect();
    assert_eq!(projected.len(), tags.len());
    for ((reasoning, opaque, call), tag) in projected.into_iter().zip(tags) {
        assert_eq!(call.call_id, tag);
        assert_eq!(call.args, json!({"tag":tag}));
        assert_eq!(reasoning, if tag == "tool-only" { "" } else { tag });
        assert_eq!(
            opaque.as_deref(),
            (tag == "valid").then_some(tag.as_bytes())
        );
        assert_eq!(
            call.thought,
            matches!(tag, "valid" | "tool-only").then(|| format!("sig-{tag}"))
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn revert_and_fork_add_no_turn_no_tool_and_no_node() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::Allow);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    h.kernel
        .dispatch(prompt(&main, "p1", "hello", None))
        .await
        .unwrap();
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;

    let snap = h.kernel.snapshot(&main).unwrap();
    let user = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::User)
        .unwrap()
        .id;
    let answer = snap.head.unwrap();
    let nodes_before = sql_count(dir.path(), "SELECT COUNT(*) FROM node");
    let runs_before = sql_count(dir.path(), "SELECT COUNT(*) FROM run");
    assert_eq!(h.model.count(), 1);

    let moved = h
        .kernel
        .dispatch(KernelCommand::MoveHead {
            addr: main.clone(),
            op: OpId("m1".to_owned()),
            to: user,
            expected_rev: snap.rev,
        })
        .await
        .unwrap();
    let again = h
        .kernel
        .dispatch(KernelCommand::MoveHead {
            addr: main.clone(),
            op: OpId("m1".to_owned()),
            to: user,
            expected_rev: snap.rev,
        })
        .await
        .unwrap();
    assert!(again.duplicate);
    assert_eq!(again.seq, moved.seq);
    let stale = h
        .kernel
        .dispatch(KernelCommand::MoveHead {
            addr: main.clone(),
            op: OpId("m2".to_owned()),
            to: answer,
            expected_rev: snap.rev,
        })
        .await;
    assert!(matches!(stale, Err(KernelError::Stale(_))));
    let fork = h
        .kernel
        .dispatch(KernelCommand::Fork {
            addr: main.clone(),
            op: OpId("f1".to_owned()),
            at: answer,
            name: "keep".to_owned(),
        })
        .await
        .unwrap();
    let alt = SessionAddr {
        session: main.session.clone(),
        branch: fork.branch.unwrap(),
    };
    assert!(
        alt.branch
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
    );
    assert_eq!(h.kernel.snapshot(&main).unwrap().head, Some(user));
    assert_eq!(h.kernel.snapshot(&alt).unwrap().head, Some(answer));

    assert_eq!(h.model.count(), 1, "navigation must not call the model");
    assert_eq!(h.gate.runs(), 0, "navigation must not run tools");
    assert_eq!(
        sql_count(dir.path(), "SELECT COUNT(*) FROM node"),
        nodes_before,
        "navigation must not add nodes"
    );
    assert_eq!(
        sql_count(dir.path(), "SELECT COUNT(*) FROM run"),
        runs_before,
        "navigation must not start runs"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn late_parallel_result_lands_on_old_branch_only() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::Allow);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut main_events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    h.kernel
        .dispatch(prompt(&main, "p1", "parallel", None))
        .await
        .unwrap();

    h.gate.release("A");
    until(&mut main_events, |e| {
        committed(e, NodeKind::ToolResult, "result A").is_some()
    })
    .await;
    h.gate.release("B");
    let result_b = until(&mut main_events, |e| {
        committed(e, NodeKind::ToolResult, "result B").is_some()
    })
    .await;
    let result_b = committed(&result_b, NodeKind::ToolResult, "result B").unwrap();
    assert_eq!(h.model.count(), 1);

    let nodes_before = sql_count(dir.path(), "SELECT COUNT(*) FROM node");
    let fork = h
        .kernel
        .dispatch(KernelCommand::Fork {
            addr: main.clone(),
            op: OpId("f1".to_owned()),
            at: result_b,
            name: "retry".to_owned(),
        })
        .await
        .unwrap();
    assert_eq!(
        sql_count(dir.path(), "SELECT COUNT(*) FROM node"),
        nodes_before
    );
    assert_eq!(h.model.count(), 1);
    let alt = SessionAddr {
        session: main.session.clone(),
        branch: fork.branch.unwrap(),
    };

    let mut alt_events = h.kernel.subscribe(&alt, Cursor::Live).unwrap();
    h.kernel
        .dispatch(prompt(&alt, "p2", "follow up", None))
        .await
        .unwrap();
    until(&mut alt_events, |e| is_phase(e, RunPhase::Done)).await;

    let alt_nodes = h.kernel.snapshot(&alt).unwrap().nodes;
    let call_c = alt_nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolCall && n.call_id.as_deref() == Some("call_c"))
        .unwrap()
        .id;
    let skipped = alt_nodes
        .iter()
        .find(|n| n.kind == NodeKind::SkippedToolResult)
        .unwrap();
    assert_eq!(skipped.call_node_id, Some(call_c));
    assert_eq!(skipped.body, SKIPPED_TEXT);
    {
        let seen = h.model.seen.lock().unwrap();
        let alt_request = &seen[1].messages;
        assert!(alt_request.iter().any(|m| matches!(m, Message::ToolResult { call_id, content, is_error: true } if call_id == "call_c" && content == SKIPPED_TEXT)));
    }

    let alt_head = h.kernel.snapshot(&alt).unwrap().head;
    h.gate.release("C");
    until(&mut main_events, |e| is_phase(e, RunPhase::Done)).await;

    let main_nodes = h.kernel.snapshot(&main).unwrap().nodes;
    assert!(
        main_nodes
            .iter()
            .any(|n| n.kind == NodeKind::ToolResult && n.body == "result C")
    );
    let alt_after = h.kernel.snapshot(&alt).unwrap();
    assert_eq!(
        alt_after.head, alt_head,
        "late result must not move the new branch"
    );
    assert!(!alt_after.nodes.iter().any(|n| n.body == "result C"));
    assert_eq!(h.gate.runs(), 3, "each call runs exactly once");
    assert_eq!(h.model.count(), 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recovery_seals_dead_runs_marks_intent_unknown_and_spares_live_owner() {
    let dir = tempfile::tempdir().unwrap();
    let live = start(dir.path(), ToolDecision::Allow);
    let main = live
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = live.kernel.subscribe(&main, Cursor::Live).unwrap();
    live.kernel
        .dispatch(prompt(&main, "p1", "hello", None))
        .await
        .unwrap();
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;
    let head = live.kernel.snapshot(&main).unwrap().head.unwrap();
    let mut branches = Vec::new();
    for op in ["f1", "f2"] {
        let ack = live
            .kernel
            .dispatch(KernelCommand::Fork {
                addr: main.clone(),
                op: OpId(op.to_owned()),
                at: head,
                name: op.to_owned(),
            })
            .await
            .unwrap();
        branches.push(ack.branch.unwrap());
    }
    let (live_branch, draft_branch) = (branches[0].clone(), branches[1].clone());

    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let session_id: i64 = conn
        .query_row(
            "SELECT id FROM session WHERE uid = ?1",
            [&main.session],
            |r| r.get(0),
        )
        .unwrap();
    conn.execute(
        "INSERT INTO node (session_id, parent_id, kind, call_id, body, meta_json, created_ms) VALUES (?1, ?2, 'tool_call', 'call_x', '{}', ?3, 0)",
        rusqlite::params![session_id, head, json!({ "tool": "gate", "args": { "id": "X" } }).to_string()],
    )
    .unwrap();
    let call_x = conn.last_insert_rowid();
    conn.execute(
        "UPDATE branch SET head_node_id = ?1 WHERE session_id = ?2 AND id = 'main'",
        rusqlite::params![call_x, session_id],
    )
    .unwrap();
    let insert_run = "INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, draft_json, updated_ms, lock_protocol) VALUES (?1, ?2, ?3, 9, ?4, 'running', ?5, 0, ?6)";
    conn.execute(
        insert_run,
        rusqlite::params![session_id, "main", "deadbeef01", call_x, "", db::WRITE_LOCK_PROTOCOL],
    )
    .unwrap();
    let dead_tool_run = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (?1, ?2, 'shell', 'intent', ?3)",
        rusqlite::params![call_x, dead_tool_run, db::WRITE_LOCK_PROTOCOL],
    )
    .unwrap();
    let draft = json!({ "text": "partial answer", "reasoning": "half thought" }).to_string();
    conn.execute(
        insert_run,
        rusqlite::params![session_id, draft_branch, "deadbeef01", head, draft, db::WRITE_LOCK_PROTOCOL],
    )
    .unwrap();
    conn.execute(
        insert_run,
        rusqlite::params![session_id, live_branch, live.kernel.owner(), head, "", db::WRITE_LOCK_PROTOCOL],
    )
    .unwrap();
    std::fs::write(dir.path().join("data/locks/proc-deadbeef01.lock"), b"").unwrap();
    drop(conn);

    let second = start(dir.path(), ToolDecision::Allow);
    assert_eq!(
        second.kernel.recover_dead_runs().unwrap(),
        0,
        "recovery already ran at start"
    );
    let status = |branch: &str| {
        sql_text(
            dir.path(),
            &format!(
                "SELECT status FROM run WHERE branch_id = '{branch}' ORDER BY id DESC LIMIT 1"
            ),
        )
    };
    assert_eq!(status("main"), "interrupted");
    assert_eq!(status(&draft_branch), "interrupted");
    assert_eq!(
        status(&live_branch),
        "running",
        "a live owner's run is never recovered"
    );
    assert_eq!(
        sql_text(
            dir.path(),
            &format!("SELECT state FROM exec WHERE call_node_id = {call_x}")
        ),
        "unknown"
    );
    assert!(!dir.path().join("data/locks/proc-deadbeef01.lock").exists());
    assert!(
        dir.path()
            .join(format!("data/locks/proc-{}.lock", live.kernel.owner()))
            .exists()
    );

    let sealed = second
        .kernel
        .snapshot(&SessionAddr {
            session: main.session.clone(),
            branch: draft_branch.clone(),
        })
        .unwrap()
        .nodes;
    for (kind, body) in [
        (NodeKind::Reasoning, "half thought"),
        (NodeKind::Assistant, "partial answer"),
    ] {
        let node = sealed
            .iter()
            .find(|n| n.kind == kind && n.body == body)
            .unwrap();
        assert_eq!(node.meta.as_ref().unwrap()["interrupted"], json!(true));
    }

    let mut second_events = second.kernel.subscribe(&main, Cursor::Live).unwrap();
    second
        .kernel
        .dispatch(prompt(&main, "p2", "next", None))
        .await
        .unwrap();
    until(&mut second_events, |e| is_phase(e, RunPhase::Done)).await;
    let nodes = second.kernel.snapshot(&main).unwrap().nodes;
    let filled = nodes
        .iter()
        .find(|n| n.kind == NodeKind::SkippedToolResult)
        .unwrap();
    assert_eq!(filled.call_node_id, Some(call_x));
    assert_eq!(filled.body, UNKNOWN_TEXT);
    assert_eq!(
        second.gate.runs() + live.gate.runs(),
        0,
        "an unknown tool call is never run again"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn steer_is_idempotent_consumed_at_step_boundary_and_unapplied_on_cancel() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::Allow);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    let steer = |op: &str, turn: &str, t: &str| KernelCommand::Steer {
        addr: main.clone(),
        op: OpId(op.to_owned()),
        turn_key: turn.to_owned(),
        content: text(t),
    };

    h.kernel
        .dispatch(prompt(&main, "p1", "call gate S1", Some("t1")))
        .await
        .unwrap();
    until(&mut events, |e| {
        matches!(
            &e.ev,
            ServerEvent::ToolCallUpdated {
                status: vf_harness_proto::tree::ExecStatus::Intent,
                ..
            }
        )
    })
    .await;
    let first = h
        .kernel
        .dispatch(steer("s1", "t1", "also check"))
        .await
        .unwrap();
    assert_eq!(first.status.as_deref(), Some("queued"));
    assert!(!first.duplicate);
    let retry = h
        .kernel
        .dispatch(steer("s1", "t1", "also check"))
        .await
        .unwrap();
    assert!(retry.duplicate);
    assert_eq!(retry.seq, first.seq);
    assert!(matches!(
        h.kernel.dispatch(steer("s1", "t1", "something else")).await,
        Err(KernelError::Conflict(_))
    ));
    assert!(matches!(
        h.kernel.dispatch(steer("s2", "other-turn", "x")).await,
        Err(KernelError::Conflict(_))
    ));

    h.gate.release("S1");
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;
    let snap = h.kernel.snapshot(&main).unwrap();
    assert_eq!(snap.steer.len(), 1);
    assert_eq!(snap.steer[0].status, "applied");
    let steered = snap
        .nodes
        .iter()
        .position(|n| n.meta.as_ref().is_some_and(|m| m["steered"] == json!(true)))
        .unwrap();
    let result = snap
        .nodes
        .iter()
        .position(|n| n.kind == NodeKind::ToolResult)
        .unwrap();
    assert_eq!(snap.steer[0].applied_node_id, Some(snap.nodes[steered].id));
    assert!(result < steered, "steer lands after the tool batch");
    assert_eq!(snap.nodes.last().unwrap().kind, NodeKind::Assistant);
    {
        let seen = h.model.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(
            seen[1].messages.last(),
            Some(&Message::User {
                text: "also check".to_owned(),
                steered: true,
                images: Vec::new(),
            })
        );
    }
    assert!(matches!(
        h.kernel.dispatch(steer("s3", "t1", "late")).await,
        Err(KernelError::Conflict(_))
    ));

    h.kernel
        .dispatch(prompt(&main, "p2", "call gate S2", Some("t2")))
        .await
        .unwrap();
    let intent = until(&mut events, |e| {
        matches!(
            &e.ev,
            ServerEvent::ToolCallUpdated {
                status: vf_harness_proto::tree::ExecStatus::Intent,
                ..
            }
        )
    })
    .await;
    let ServerEvent::ToolCallUpdated { call_node_id, .. } = intent.ev else {
        unreachable!()
    };
    h.kernel
        .dispatch(steer("s4", "t2", "never mind"))
        .await
        .unwrap();
    h.kernel
        .dispatch(KernelCommand::Cancel { addr: main.clone() })
        .await
        .unwrap();
    until(&mut events, |e| is_phase(e, RunPhase::Aborted)).await;
    let snap = h.kernel.snapshot(&main).unwrap();
    assert_eq!(snap.steer.len(), 1);
    assert_eq!(snap.steer[0].status, "unapplied");
    assert_eq!(snap.steer[0].reason.as_deref(), Some("cancelled"));
    assert!(snap.run.is_none());
    assert_eq!(
        sql_text(
            dir.path(),
            &format!("SELECT state FROM exec WHERE call_node_id = {call_node_id}")
        ),
        "unknown"
    );
    assert_eq!(h.gate.runs(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn approval_waits_durably_and_resolves_once_by_fingerprint() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::AskHuman);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    let approval_of = |env: &Envelope| match &env.ev {
        ServerEvent::ApprovalRequested {
            approval,
            principal,
            ..
        } => Some((approval.clone(), principal.clone())),
        _ => None,
    };

    h.gate.release("Q1");
    h.kernel
        .dispatch(prompt(&main, "p1", "call gate Q1", None))
        .await
        .unwrap();
    let env = until(&mut events, |e| approval_of(e).is_some()).await;
    let (first, principal) = approval_of(&env).unwrap();
    assert!(principal.starts_with("root:"));
    until(&mut events, |e| is_phase(e, RunPhase::Parked)).await;
    let snap = h.kernel.snapshot(&main).unwrap();
    assert_eq!(snap.approvals.len(), 1);
    assert_eq!(snap.approvals[0].approval, first);
    assert_eq!(snap.approvals[0].args, json!({ "id": "Q1" }));
    assert_eq!(snap.run.as_ref().unwrap().status, "parked");
    assert_eq!(h.gate.runs(), 0);

    let forged = ApprovalId {
        call_node_id: first.call_node_id,
        fingerprint: "00".repeat(32),
    };
    let resolve = |approval: ApprovalId, decision| KernelCommand::Resolve { approval, decision };
    assert!(matches!(
        h.kernel
            .dispatch(resolve(forged, ApprovalDecision::Allow))
            .await,
        Err(KernelError::Stale(_))
    ));
    h.kernel
        .dispatch(resolve(first.clone(), ApprovalDecision::Allow))
        .await
        .unwrap();
    assert!(matches!(
        h.kernel
            .dispatch(resolve(first.clone(), ApprovalDecision::Allow))
            .await,
        Err(KernelError::Stale(_))
    ));
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;
    assert_eq!(h.gate.runs(), 1);

    h.kernel
        .dispatch(prompt(&main, "p2", "call gate Q2", None))
        .await
        .unwrap();
    let env = until(&mut events, |e| approval_of(e).is_some()).await;
    let (second, _) = approval_of(&env).unwrap();
    assert_ne!(second.fingerprint, first.fingerprint);
    h.kernel
        .dispatch(resolve(second.clone(), ApprovalDecision::Deny))
        .await
        .unwrap();
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;
    assert_eq!(h.gate.runs(), 1, "a denied call never runs");
    assert_eq!(
        sql_text(
            dir.path(),
            &format!(
                "SELECT state FROM exec WHERE call_node_id = {}",
                second.call_node_id
            )
        ),
        "denied"
    );
    let nodes = h.kernel.snapshot(&main).unwrap().nodes;
    assert!(
        nodes
            .iter()
            .any(|n| n.kind == NodeKind::ToolResult && n.body == "Denied by the user")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn progress_names_each_stage_the_kernel_saw_and_no_counts_it_was_not_told() {
    use RunProgressStage::{Decoding, Prefilling, RunningTool};
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::Allow);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    h.gate.release("G1");
    let mut stages = Vec::new();
    for (op, text) in [("p1", "hello"), ("p2", "call gate G1")] {
        h.kernel
            .dispatch(prompt(&main, op, text, None))
            .await
            .unwrap();
        loop {
            let env = until(&mut events, |e| {
                is_phase(e, RunPhase::Done) || matches!(e.ev, ServerEvent::RunProgress { .. })
            })
            .await;
            match env.ev {
                ServerEvent::RunProgress {
                    stage,
                    completed: None,
                    total: None,
                    percent: None,
                    detail,
                    ..
                } => stages.push((op, stage, detail)),
                ServerEvent::RunProgress { .. } => panic!("unreported counts: {:?}", env.ev),
                _ => break,
            }
        }
    }
    let gate = Some("gate".to_owned());
    assert_eq!(
        stages,
        vec![
            ("p1", Prefilling, None),
            ("p1", Decoding, None),
            ("p2", Prefilling, None),
            ("p2", RunningTool, gate),
            ("p2", Prefilling, None),
        ]
    );
}

#[test]
fn concurrent_immediate_writers_never_see_busy_and_one_active_run_per_branch() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("data")).unwrap();
    let path = dir.path().join("data/harness.sqlite");
    let lock =
        vf_harness::kernel::lock::ProcLock::acquire(&dir.path().join("data/locks"), "schema")
            .unwrap();
    db::ensure_schema(&mut db::open(&path).unwrap(), &lock).unwrap();
    let threads: Vec<_> = (0..8)
        .map(|t| {
            let path = path.clone();
            std::thread::spawn(move || {
                let mut conn = db::open(&path).unwrap();
                for i in 0..100 {
                    db::write_tx(&mut conn, |tx| {
                        let before: i64 = tx.query_row("SELECT COUNT(*) FROM session", [], |r| r.get(0))?;
                        tx.execute(
                            "INSERT INTO session (uid, workspace_root, created_ms) VALUES (?1, '/w', ?2)",
                            rusqlite::params![format!("s-{t}-{i}"), before],
                        )?;
                        Ok(())
                    })
                    .unwrap_or_else(|err| panic!("writer {t} op {i}: {err}"));
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(sql_count(dir.path(), "SELECT COUNT(*) FROM session"), 800);

    let conn = db::open(&path).unwrap();
    let run = |branch: &str, status: &str| {
        conn.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol) VALUES (1, ?1, 'o1', 1, ?2, 0, ?3)",
            rusqlite::params![branch, status, db::WRITE_LOCK_PROTOCOL],
        )
    };
    run("main", "running").unwrap();
    let dup = run("main", "parked").unwrap_err();
    assert_eq!(
        dup.sqlite_error_code(),
        Some(rusqlite::ErrorCode::ConstraintViolation)
    );
    run("main", "done").unwrap();
    run("other", "running").unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn host_overlay_is_mounted_before_open_returns_and_rejects_shadowing() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::Allow);
    let host_tool: Arc<dyn Tool> = Arc::new(Named(ToolSpec {
        name: "mcp__docs__search".to_owned(),
        description: "search docs".to_owned(),
        parameters: json!({ "type": "object" }),
        class: ExecClass::Mcp,
    }));
    let host = HostInjection {
        caller_env: None,
        system_prompt: Some("You are a careful reviewer.".to_owned()),
        contributions: vec![Contribution {
            origin: Origin::UserGlobal,
            plugin_id: "host.mcp".to_owned(),
            order: 0,
            item: Item::Tool(host_tool),
        }],
    };
    let main = h.kernel.open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, host).await.unwrap();
    let snap = h.kernel.snapshot(&main).unwrap();
    let config = snap.nodes.first().unwrap();
    assert_eq!(config.kind, NodeKind::Config);
    assert_eq!(
        config.meta.as_ref().unwrap()["tools"],
        json!(["mcp__docs__search"])
    );
    assert!(
        !config
            .meta
            .as_ref()
            .unwrap()
            .to_string()
            .contains("careful reviewer"),
        "config records a hash, not the prompt"
    );

    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    h.kernel
        .dispatch(prompt(&main, "p1", "hello", None))
        .await
        .unwrap();
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;
    {
        let seen = h.model.seen.lock().unwrap();
        assert!(seen[0].tools.iter().any(|t| t.name == "mcp__docs__search"));
        assert_eq!(
            seen[0].messages.first(),
            Some(&Message::System {
                text: "You are a careful reviewer.".to_owned()
            })
        );
    }

    let other = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut other_events = h.kernel.subscribe(&other, Cursor::Live).unwrap();
    h.kernel
        .dispatch(prompt(&other, "p1", "hello", None))
        .await
        .unwrap();
    until(&mut other_events, |e| is_phase(e, RunPhase::Done)).await;
    assert!(
        !h.model.seen.lock().unwrap()[1]
            .tools
            .iter()
            .any(|t| t.name == "mcp__docs__search")
    );

    let sessions = sql_count(dir.path(), "SELECT COUNT(*) FROM session");
    let shadow: Arc<dyn Tool> = h.gate.clone();
    let bad = HostInjection {
        caller_env: None,
        system_prompt: None,
        contributions: vec![Contribution {
            origin: Origin::Session,
            plugin_id: "host".to_owned(),
            order: 0,
            item: Item::Tool(shadow),
        }],
    };
    assert!(matches!(
        h.kernel.open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, bad).await,
        Err(KernelError::Invalid(_))
    ));
    assert_eq!(
        sql_count(dir.path(), "SELECT COUNT(*) FROM session"),
        sessions,
        "a failed mount leaves no session row"
    );
}

struct Named(ToolSpec);

impl Tool for Named {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::ok("") })
    }
}

fn run_phase(env: &Envelope, run: i64, want: RunPhase) -> bool {
    env.run == Some(run) && is_phase(env, want)
}

async fn first_turn(h: &Harness, main: &SessionAddr, events: &mut EventStream) -> (i64, u64) {
    h.kernel
        .dispatch(prompt(main, "p1", "hello", None))
        .await
        .unwrap();
    until(events, |e| is_phase(e, RunPhase::Done)).await;
    let snap = h.kernel.snapshot(main).unwrap();
    let user = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::User)
        .unwrap()
        .id;
    (user, snap.rev)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resolve_from_another_process_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let owner = start(dir.path(), ToolDecision::AskHuman);
    let other = start(dir.path(), ToolDecision::AskHuman);
    let main = owner
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = owner.kernel.subscribe(&main, Cursor::Live).unwrap();
    owner.gate.release("Q1");
    owner
        .kernel
        .dispatch(prompt(&main, "p1", "call gate Q1", None))
        .await
        .unwrap();
    let env = until(&mut events, |e| {
        matches!(e.ev, ServerEvent::ApprovalRequested { .. })
    })
    .await;
    let ServerEvent::ApprovalRequested { approval, .. } = env.ev else {
        unreachable!()
    };
    let resolve = || KernelCommand::Resolve {
        approval: approval.clone(),
        decision: ApprovalDecision::Allow,
    };
    assert!(matches!(
        other.kernel.dispatch(resolve()).await,
        Err(KernelError::Conflict(_))
    ));
    assert_eq!(
        sql_text(
            dir.path(),
            &format!(
                "SELECT state FROM exec WHERE call_node_id = {}",
                approval.call_node_id
            )
        ),
        "awaiting"
    );
    let ack = owner.kernel.dispatch(resolve()).await.unwrap();
    assert_eq!(ack.status.as_deref(), Some("approved"));
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;
    assert_eq!(owner.gate.runs(), 1);
    assert_eq!(
        sql_text(
            dir.path(),
            &format!(
                "SELECT state FROM exec WHERE call_node_id = {}",
                approval.call_node_id
            )
        ),
        "done"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn move_head_closes_a_parked_turn_and_frees_the_branch() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::AskHuman);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    let (user, _) = first_turn(&h, &main, &mut events).await;

    let ack = h
        .kernel
        .dispatch(prompt(&main, "p2", "call gate P1", Some("t1")))
        .await
        .unwrap();
    let run = ack.run.unwrap();
    let env = until(&mut events, |e| {
        matches!(e.ev, ServerEvent::ApprovalRequested { .. })
    })
    .await;
    let ServerEvent::ApprovalRequested { approval, .. } = env.ev else {
        unreachable!()
    };
    until(&mut events, |e| run_phase(e, run, RunPhase::Parked)).await;
    let steer = |op: &str, content: Vec<ContentPart>| KernelCommand::Steer {
        addr: main.clone(),
        op: OpId(op.to_owned()),
        turn_key: "t1".to_owned(),
        content,
    };
    let missing = vec![ContentPart::Blob {
        hash: "ab".repeat(32),
        mime: "image/png".to_owned(),
    }];
    assert!(matches!(
        h.kernel.dispatch(steer("s0", missing)).await,
        Err(KernelError::Invalid(_))
    ));
    h.kernel.dispatch(steer("s1", text("later"))).await.unwrap();

    let rev = h.kernel.snapshot(&main).unwrap().rev;
    h.kernel
        .dispatch(KernelCommand::MoveHead {
            addr: main.clone(),
            op: OpId("m1".to_owned()),
            to: user,
            expected_rev: rev,
        })
        .await
        .unwrap();
    until(&mut events, |e| run_phase(e, run, RunPhase::Interrupted)).await;
    let snap = h.kernel.snapshot(&main).unwrap();
    assert!(snap.run.is_none());
    assert!(snap.approvals.is_empty());
    assert_eq!(snap.steer[0].status, "unapplied");
    assert_eq!(snap.steer[0].reason.as_deref(), Some("forked"));
    assert_eq!(
        sql_text(
            dir.path(),
            &format!(
                "SELECT state FROM exec WHERE call_node_id = {}",
                approval.call_node_id
            )
        ),
        "denied"
    );
    let late = KernelCommand::Resolve {
        approval,
        decision: ApprovalDecision::Allow,
    };
    assert!(matches!(
        h.kernel.dispatch(late).await,
        Err(KernelError::Stale(_))
    ));

    let next = h
        .kernel
        .dispatch(prompt(&main, "p3", "hello again", None))
        .await
        .unwrap();
    until(&mut events, |e| {
        run_phase(e, next.run.unwrap(), RunPhase::Done)
    })
    .await;
    assert_eq!(h.gate.runs(), 0);
    assert_eq!(
        sql_text(
            dir.path(),
            &format!("SELECT status FROM run WHERE id = {run}")
        ),
        "interrupted"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn move_head_fences_a_running_turn_and_keeps_its_late_result_off_the_branch() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::Allow);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    let (user, _) = first_turn(&h, &main, &mut events).await;

    let old = h
        .kernel
        .dispatch(prompt(&main, "p2", "call gate R1", None))
        .await
        .unwrap()
        .run
        .unwrap();
    until(&mut events, |e| {
        matches!(
            &e.ev,
            ServerEvent::ToolCallUpdated {
                status: vf_harness_proto::tree::ExecStatus::Intent,
                ..
            }
        )
    })
    .await;
    let rev = h.kernel.snapshot(&main).unwrap().rev;
    h.kernel
        .dispatch(KernelCommand::MoveHead {
            addr: main.clone(),
            op: OpId("m1".to_owned()),
            to: user,
            expected_rev: rev,
        })
        .await
        .unwrap();
    until(&mut events, |e| run_phase(e, old, RunPhase::Fenced)).await;

    let next = h
        .kernel
        .dispatch(prompt(&main, "p3", "hello again", None))
        .await
        .unwrap()
        .run
        .unwrap();
    until(&mut events, |e| run_phase(e, next, RunPhase::Done)).await;
    let head = h.kernel.snapshot(&main).unwrap().head;

    h.gate.release("R1");
    until(&mut events, |e| run_phase(e, old, RunPhase::Interrupted)).await;
    let snap = h.kernel.snapshot(&main).unwrap();
    assert_eq!(snap.head, head, "a fenced run never moves the branch head");
    assert!(!snap.nodes.iter().any(|n| n.body == "result R1"));
    assert_eq!(
        sql_count(
            dir.path(),
            "SELECT COUNT(*) FROM node WHERE body = 'result R1'"
        ),
        1,
        "the late result stays as a receipt"
    );
    assert_eq!(h.gate.runs(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reused_op_id_with_another_request_conflicts_and_a_retry_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::Allow);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    let first = h
        .kernel
        .dispatch(prompt(&main, "op-1", "first", None))
        .await
        .unwrap();
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;

    // A second client that reuses the op id with its own message must not get the old receipt.
    let other = h
        .kernel
        .dispatch(prompt(&main, "op-1", "second", None))
        .await;
    assert!(matches!(other, Err(KernelError::Conflict(_))), "{other:?}");
    // The first client retries its own request and gets its receipt back.
    let retry = h
        .kernel
        .dispatch(prompt(&main, "op-1", "first", None))
        .await
        .unwrap();
    assert!(retry.duplicate);
    assert_eq!((retry.seq, retry.node), (first.seq, first.node));
    assert_eq!(h.model.count(), 1);
    assert_eq!(
        sql_count(dir.path(), "SELECT COUNT(*) FROM node WHERE kind = 'user'"),
        1
    );
    assert_eq!(sql_count(dir.path(), "SELECT COUNT(*) FROM run"), 1);

    let set = |value: i64| KernelCommand::SetConfig {
        addr: main.clone(),
        op: OpId("op-2".to_owned()),
        key: "k".to_owned(),
        value: json!(value),
    };
    let applied = h.kernel.dispatch(set(1)).await.unwrap();
    assert!(matches!(
        h.kernel.dispatch(set(2)).await,
        Err(KernelError::Conflict(_))
    ));
    let again = h.kernel.dispatch(set(1)).await.unwrap();
    assert!(again.duplicate);
    assert_eq!(again.seq, applied.seq);
    assert_eq!(
        sql_count(
            dir.path(),
            "SELECT COUNT(*) FROM node WHERE kind = 'config'"
        ),
        1
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn snapshot_last_seq_resumes_the_stream_without_replaying_history() {
    let dir = tempfile::tempdir().unwrap();
    let h = start(dir.path(), ToolDecision::Allow);
    let main = h
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = h.kernel.subscribe(&main, Cursor::Live).unwrap();
    h.kernel
        .dispatch(prompt(&main, "p1", "hello", None))
        .await
        .unwrap();
    until(&mut events, |e| is_phase(e, RunPhase::Done)).await;

    let snap = h.kernel.snapshot(&main).unwrap();
    let logged = sql_count(
        dir.path(),
        "SELECT MAX(seq) FROM change_log WHERE json_extract(payload_json, '$.addr.branch') = 'main'",
    );
    assert!(snap.last_seq > 0);
    assert_eq!(snap.last_seq, u64::try_from(logged).unwrap());
    assert_eq!(
        serde_json::to_value(&snap).unwrap()["last_seq"],
        json!(snap.last_seq)
    );

    let mut resumed = h
        .kernel
        .subscribe(&main, Cursor::After(snap.last_seq))
        .unwrap();
    let ack = h
        .kernel
        .dispatch(KernelCommand::SetConfig {
            addr: main.clone(),
            op: OpId("c1".to_owned()),
            key: "k".to_owned(),
            value: json!(1),
        })
        .await
        .unwrap();
    let next = until(&mut resumed, |_| true).await;
    assert_eq!(next.seq, ack.seq, "the first resumed event is the new one");
    assert!(next.seq.unwrap() > snap.last_seq);

    let mut full = h.kernel.subscribe(&main, Cursor::After(0)).unwrap();
    let oldest = sql_count(
        dir.path(),
        "SELECT MIN(seq) FROM change_log WHERE json_extract(payload_json, '$.addr.branch') = 'main'",
    );
    let first = until(&mut full, |_| true).await;
    assert_eq!(first.seq, Some(u64::try_from(oldest).unwrap()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscription_receives_commits_of_another_process() {
    let dir = tempfile::tempdir().unwrap();
    let poll = Some(Duration::from_millis(15));
    let reader = start_with_options(dir.path(), ToolDecision::Allow, ScriptModel::default(), poll);
    let writer = start_with_options(dir.path(), ToolDecision::Allow, ScriptModel::default(), poll);
    let main = reader
        .kernel
        .open({ let p = dir.path().join("workspace"); std::fs::create_dir_all(&p).unwrap(); p }, HostInjection::default())
        .await
        .unwrap();
    let mut events = reader.kernel.subscribe(&main, Cursor::Live).unwrap();
    // The writer has its own broadcast, so only the shared log can tell the reader.
    let ack = writer
        .kernel
        .dispatch(KernelCommand::SetConfig {
            addr: main.clone(),
            op: OpId("c1".to_owned()),
            key: "k".to_owned(),
            value: json!(1),
        })
        .await
        .unwrap();
    let env = until(&mut events, |e| e.seq == ack.seq).await;
    assert_eq!(
        committed(&env, NodeKind::Config, "k"),
        ack.node,
        "{:?}",
        env.ev
    );
}
