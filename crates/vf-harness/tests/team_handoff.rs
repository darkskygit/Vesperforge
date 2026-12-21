//! Deterministic tests for team in-chat handoff, model switching, fallback checkpoints,
//! vf-serve context overflow recovery, stop notices, Team state injection, and lead session_read.

use std::path::Path;
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};

use axum::{Router, http::StatusCode, response::IntoResponse, routing::post};
use rusqlite::params;
use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode, llm::AdapterModel};
use vf_harness::ext::BoxFuture;
use vf_harness::kernel::handoff::{FallbackCheckpointInput, SECTIONS, build_fallback_note};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelCatalog, ModelError, ModelRequest, ModelSelection, ModelTurn,
    ToolCallReq,
};
use vf_harness::kernel::{KernelConfig, SessionKernel, db, secret::Secret};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent, TeamPreset};
use vf_harness_proto::models::Effort;
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

type Handler = Box<dyn FnMut(&ModelRequest) -> Result<ModelTurn, ModelError> + Send>;

struct ScriptModel { catalog: ModelCatalog, handler: Mutex<Handler>, seen: Mutex<Vec<ModelRequest>> }
impl ScriptModel {
    fn new(h: impl FnMut(&ModelRequest) -> Result<ModelTurn, ModelError> + Send + 'static) -> Arc<Self> {
        let catalog = ModelCatalog::new(vec!["model-a".into(), "model-b".into()], |_| vec![Effort::Low, Effort::High]).unwrap();
        Arc::new(Self { catalog, handler: Mutex::new(Box::new(h)), seen: Mutex::new(Vec::new()) })
    }
}
impl Model for ScriptModel {
    fn family(&self) -> &str { "script" }
    fn catalog(&self) -> Option<&ModelCatalog> { Some(&self.catalog) }
    fn complete<'a>(&'a self, req: ModelRequest, _: &'a (dyn Fn(Delta) + Send + Sync)) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        self.seen.lock().unwrap().push(req.clone());
        let res = (self.handler.lock().unwrap())(&req);
        Box::pin(async move { res })
    }
}

fn turn_text(s: &str) -> ModelTurn { ModelTurn { text: s.to_owned(), ..ModelTurn::default() } }
fn turn_call(id: &str, name: &str, args: Value) -> ModelTurn {
    ModelTurn { tool_calls: vec![ToolCallReq { call_id: id.into(), name: name.into(), args, thought: None }], ..ModelTurn::default() }
}
fn valid_note(extra: &str) -> String { SECTIONS.iter().map(|s| format!("## {s}\n{extra}\n")).collect() }
fn msg_text(m: &Message) -> &str {
    match m {
        Message::System { text } | Message::User { text, .. } | Message::Assistant { text, .. } => text,
        Message::ToolResult { content, .. } => content,
    }
}
fn last_msg_id(req: &ModelRequest) -> i64 {
    req.messages.iter().rev().find_map(|m| serde_json::from_str::<Value>(msg_text(m)).ok()?.get("message")?.as_i64()).unwrap()
}
fn last_team_post_id(req: &ModelRequest) -> i64 {
    req.messages.iter().rev().find_map(|m| msg_text(m).split("Message #").nth(1)?.split_whitespace().next()?.parse::<i64>().ok()).unwrap()
}
async fn create_team(dir: &Path, model: Arc<dyn Model>, op: &str) -> (SessionKernel, i64, String) {
    let ws = dir.join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let k = builtin::start_kernel(dir.join("data"), model, PermissionMode::Ask, None).unwrap();
    let ack = k.dispatch(KernelCommand::CreateTeam {
        op: OpId(op.into()), workspace: ws.to_string_lossy().into_owned(), preset: TeamPreset::WorkspaceWrite,
        brief: "delegate".into(), selection: Some(ModelSelection { model: "model-a".into(), effort: Effort::Auto }),
        session_uid: None, attachments: Vec::new(),
    }).await.unwrap();
    let res = ack.result.as_ref().unwrap();
    (k, res["team"].as_i64().unwrap(), res["lead"].as_str().unwrap().to_owned())
}
async fn wait_team_idle(kernel: &SessionKernel, dir: &Path, team: i64) {
    let mut sub = kernel.subscribe_team(team, 0).unwrap();
    loop {
        if kernel.team_snapshot(team).unwrap().members.iter().all(|m| m.run.is_none()) {
            let conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
            let waiting: i64 = conn.query_row(
                "SELECT COUNT(*) FROM delivery d JOIN member m ON m.session_id = d.recipient
                 WHERE m.team_id = ?1 AND m.status = 'active' AND d.status = 'delivered'", [team], |r| r.get(0),
            ).unwrap();
            if waiting == 0 { return; }
        }
        let _ = sub.next().await;
    }
}

#[tokio::test]
async fn failed_member_notice_compact_session_read_and_handoff_preserves_copy() {
    let dir = tempfile::tempdir().unwrap();
    let mut step = 0usize;
    let model = ScriptModel::new(move |req| {
        if req.disable_tool_calls { return Ok(turn_text(&valid_note("Saved progress."))); }
        if req.messages.iter().any(|m| msg_text(m).contains("Team role: lead")) {
            step += 1;
            match step {
                1 => Ok(turn_call("c1", "start_member", json!({ "name": "scout", "brief": "edit a.txt", "copy": true }))),
                2 => Ok(turn_call("c2", "wait_for", json!({ "message": last_msg_id(req) }))),
                3 => Ok(turn_call("c3", "session_read", json!({ "session": "scout" }))),
                4 => Ok(turn_call("c4", "handoff_member", json!({ "member": "scout", "prompt": "finish a.txt", "note": "keep draft" }))),
                5 => Ok(turn_call("c5", "wait_for", json!({ "message": last_msg_id(req) }))),
                _ => Ok(turn_text("All done.")),
            }
        } else if !req.messages.iter().any(|m| msg_text(m).contains("## Team state")) {
            if !req.messages.iter().any(|m| matches!(m, Message::ToolResult { .. })) {
                Ok(turn_call("w1", "write", json!({ "path": "a.txt", "content": "draft-v1\n" })))
            } else {
                Err(ModelError { kind: "model".into(), message: "HTTP 503: backend overloaded".into() })
            }
        } else {
            Ok(turn_call("w2", "send", json!({ "to": "lead", "body": "finished", "reply_to": last_team_post_id(req) })))
        }
    });
    let (kernel, team, _) = create_team(dir.path(), model.clone(), "t1").await;
    wait_team_idle(&kernel, dir.path(), team).await;

    let snap = kernel.team_snapshot(team).unwrap();
    let scout_uid = snap.members.iter().find(|m| m.name == "scout").unwrap().session.clone();
    let seen = model.seen.lock().unwrap().clone();
    assert!(seen.iter().any(|r| r.messages.iter().any(|m| {
        let t = msg_text(m);
        t.contains("scout is idle") && t.contains("1 modified file in workspace") && t.contains("handoff_member")
    })));
    assert!(seen.iter().any(|r| r.messages.iter().any(|m| matches!(m, Message::ToolResult { content, is_error: false, .. } if content.contains(&scout_uid)))));
    // After system stop notice closed brief #M1, handoff_member delivered new prompt #M2 and worker replied to #M2.
    assert!(seen.iter().any(|r| r.messages.iter().any(|m| msg_text(m).contains("## Team state") && msg_text(m).contains("Member: scout") && !msg_text(m).contains("Messages that still need your reply:"))));
    assert!(String::from_utf8_lossy(&kernel.export_team_member_patch(team, &scout_uid).unwrap()).contains("draft-v1"));

    // Inject a dangling ToolCall + an unanswered needs_reply message (no system stop notice yet)
    // and verify manual Compact settles the dangling call and retains the open #N in Team state.
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let sid: i64 = conn.query_row("SELECT id FROM session WHERE uid = ?1", [&scout_uid], |r| r.get(0)).unwrap();
    let open_id: i64 = db::write_tx(&mut conn, |tx| {
        let head: i64 = tx.query_row("SELECT head_node_id FROM branch WHERE session_id = ?1 AND id = 'main'", [sid], |r| r.get(0))?;
        tx.execute("INSERT INTO node (session_id, parent_id, kind, call_id, body, meta_json, created_ms) VALUES (?1, ?2, 'tool_call', 'dangling-1', '{}', '{\"tool\":\"write\",\"args\":{}}', 99)", params![sid, head])?;
        let cid = tx.last_insert_rowid();
        tx.execute("UPDATE branch SET head_node_id = ?1, rev = rev + 1 WHERE session_id = ?2 AND id = 'main'", params![cid, sid])?;
        tx.execute("INSERT INTO message (sender_scope, op, body, target, needs_reply, created_ms) VALUES ('person:1', 'open-q', 'status?', ?1, 1, 100)", [&scout_uid])?;
        let mid = tx.last_insert_rowid();
        tx.execute("INSERT INTO delivery (message_id, recipient, status, adopted_node) VALUES (?1, ?2, 'picked_up', ?3)", params![mid, sid, cid])?;
        Ok(mid)
    }).unwrap();
    let ack = kernel.dispatch(KernelCommand::Compact {
        addr: SessionAddr { session: scout_uid, branch: "main".into() }, op: OpId("compact-dangling".into()),
    }).await.unwrap();
    let cp_body: String = conn.query_row("SELECT body FROM node WHERE id = ?1", [ack.node.unwrap()], |r| r.get(0)).unwrap();
    assert!(cp_body.contains(&format!("Messages that still need your reply: #{open_id}. Set reply_to when you answer.")), "{cp_body}");
}

#[tokio::test]
async fn handoff_member_fallback_atomic_switch_busy_guard_and_fence_safety() {
    let dir = tempfile::tempdir().unwrap();
    let mut lead_step = 0usize;
    let fail_with_503 = Arc::new(AtomicUsize::new(1));
    let f503 = fail_with_503.clone();
    let model = ScriptModel::new(move |req| {
        let selected = req.selection.as_ref().map(|s| s.model.as_str()).unwrap_or("model-a");
        if req.disable_tool_calls {
            return if f503.fetch_sub(1, Ordering::SeqCst) > 0 {
                Err(ModelError { kind: "model".into(), message: "HTTP 503: transient outage".into() })
            } else {
                Err(ModelError { kind: "context_overflow".into(), message: "Input and generation exceed the checkpoint context window".into() })
            };
        }
        if req.messages.iter().any(|m| msg_text(m).contains("Team role: lead")) {
            lead_step += 1;
            match lead_step {
                1 => Ok(turn_call("l1", "start_member", json!({ "name": "worker", "brief": "build module", "copy": true }))),
                2 => Ok(turn_call("l2", "wait_for", json!({ "message": last_msg_id(req) }))),
                3 => Ok(turn_call("l3", "handoff_member", json!({ "member": "worker", "selection": { "model": "model-b", "effort": "high" }, "note": "retry on b" }))),
                4 => Ok(turn_call("l4", "handoff_member", json!({ "member": "worker", "selection": { "model": "model-b", "effort": "high" }, "note": "use model-b", "prompt": "continue" }))),
                5 => Ok(turn_call("l5", "wait_for", json!({ "message": last_msg_id(req) }))),
                6 => Ok(turn_text("Recovered.")),
                7 => Ok(turn_call("l6", "handoff_member", json!({ "member": "worker" }))),
                _ => Ok(turn_text("Busy observed.")),
            }
        } else if selected == "model-a" {
            Err(ModelError { kind: "model".into(), message: "HTTP 503: model-a unavailable".into() })
        } else {
            Ok(turn_call("w-ok", "send", json!({ "to": "lead", "body": "done on model-b", "reply_to": last_team_post_id(req) })))
        }
    });
    let (kernel, team, _) = create_team(dir.path(), model.clone(), "t2").await;
    wait_team_idle(&kernel, dir.path(), team).await;

    let seen = model.seen.lock().unwrap().clone();
    // First handoff_member hit transient 503: returned error (no fallback) and left model untouched until second call succeeded.
    assert!(seen.iter().any(|r| r.messages.iter().any(|m| matches!(m, Message::ToolResult { call_id, is_error: true, content } if call_id == "l3" && content.contains("503")))));
    assert!(seen.iter().any(|r| r.messages.iter().any(|m| matches!(m, Message::ToolResult { call_id, is_error: false, content } if call_id == "l4" && content.contains("fallback_note")))));
    let snap = kernel.team_snapshot(team).unwrap();
    let worker = snap.members.iter().find(|m| m.name == "worker").unwrap();
    assert_eq!(worker.model.as_deref(), Some("model-b"));
    assert!(seen.iter().any(|r| r.selection.as_ref().map(|s| s.model.as_str()) == Some("model-b")
        && r.messages.iter().any(|m| msg_text(m).contains("Lead note: use model-b"))));

    // Truncated fenced code block inside fallback note closes its fence and passes normalize_note.
    let fenced_goal = format!("```rust\n{}", "let x = 1;\n".repeat(500));
    let note = build_fallback_note(&FallbackCheckpointInput {
        goal: Some(fenced_goal), fallback_reason: "context_overflow".into(), ..Default::default()
    }).unwrap();
    assert_eq!(note.lines().filter(|l| l.trim_start().starts_with("```")).count() % 2, 0);

    // Running member rejects handoff_member with busy.
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let wid: i64 = conn.query_row("SELECT id FROM session WHERE uid = ?1", [&worker.session], |r| r.get(0)).unwrap();
    db::write_tx(&mut conn, |tx| {
        tx.execute("INSERT INTO run (session_id, branch_id, owner, turn_key, epoch, status, updated_ms, lock_protocol) VALUES (?1, 'main', 'o', 'k', 1, 'running', 1, ?2)", params![wid, db::WRITE_LOCK_PROTOCOL])?;
        Ok(())
    }).unwrap();
    kernel.dispatch(KernelCommand::Post {
        op: OpId("p-busy".into()), team, targets: vec!["lead".into()], body: "try handoff while running".into(),
        reply_to: None, needs_reply: false, selected_ids: Vec::new(), attachments: Vec::new(),
    }).await.unwrap();
    let mut sub = kernel.subscribe_team(team, 0).unwrap();
    loop {
        if kernel.team_snapshot(team).unwrap().members.iter().find(|m| m.session == snap.lead).unwrap().run.is_none()
            && model.seen.lock().unwrap().iter().any(|r| r.messages.iter().any(|m| matches!(m, Message::ToolResult { call_id, is_error: true, content } if call_id == "l6" && content.contains("is still running"))))
        { break; }
        let _ = sub.next().await;
    }
}

#[tokio::test]
async fn vf_serve_context_length_exceeded_triggers_single_in_run_handoff_retry() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let app = Router::new().route("/v1/chat/completions", post(move || {
        let n = c.fetch_add(1, Ordering::SeqCst);
        async move {
            if n == 0 {
                return (StatusCode::BAD_REQUEST, axum::Json(json!({ "error": {
                    "code": "context_length_exceeded", "message": "Input and generation exceed the checkpoint context window"
                }}))).into_response();
            }
            let text = if n == 1 { valid_note("Compacted on vf-serve overflow.") } else { "Recovered after vf-serve overflow.".into() };
            let sse = format!("data: {}\n\ndata: [DONE]\n\n", json!({ "id": "c", "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": "stop" }] }));
            (StatusCode::OK, [("content-type", "text/event-stream")], sse).into_response()
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_http = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let model = AdapterModel::new(AdapterModel::protocol("chat").unwrap(), format!("http://{addr_http}/v1"), vec!["local-model".into()], Secret::new("k".into()), reqwest::Client::new()).unwrap();
    let k = SessionKernel::start(KernelConfig { data_dir: dir.path().join("data"), model: Arc::new(model), registry: Arc::new(vf_harness::ext::Registry::new(Vec::new())), streams: None, log_poll: None }).unwrap();
    let addr = k.open(ws, Default::default()).await.unwrap();
    let mut events = k.subscribe(&addr, vf_harness::kernel::Cursor::After(0)).unwrap();
    k.dispatch(KernelCommand::Prompt { addr: addr.clone(), op: OpId("p1".into()), content: vec![ContentPart::Text { text: "big prompt".into() }], expected_head: None, turn_key: None, plan_implement: false }).await.unwrap();
    loop { if let ServerEvent::RunState { phase: RunPhase::Done, .. } = events.next().await.unwrap().ev { break; } }
    let snap = k.snapshot(&addr).unwrap();
    assert!(snap.nodes.iter().any(|n| n.kind == NodeKind::Compaction) && snap.nodes.iter().any(|n| n.body.contains("Recovered after vf-serve overflow.")) && calls.load(Ordering::SeqCst) == 3);
}

#[tokio::test]
async fn driver_budget_notice_and_lead_team_state_injection() {
    let dir = tempfile::tempdir().unwrap();
    let wait_msg = Arc::new(Mutex::new(None::<i64>));
    let wm = wait_msg.clone();
    let model = ScriptModel::new(move |req| {
        if req.disable_tool_calls { return Ok(turn_text(&valid_note("Lead handoff."))); }
        if let Some(mid) = wm.lock().unwrap().take() { return Ok(turn_call("lw", "wait_for", json!({ "message": mid }))); }
        Ok(turn_text("ok"))
    });
    let (kernel, team, lead_uid) = create_team(dir.path(), model, "t3").await;
    wait_team_idle(&kernel, dir.path(), team).await;

    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let lead_id: i64 = conn.query_row("SELECT id FROM session WHERE uid = ?1", [&lead_uid], |r| r.get(0)).unwrap();
    let worker_uid = uuid::Uuid::now_v7().to_string();
    let retired_uid = uuid::Uuid::now_v7().to_string();
    let mid: i64 = db::write_tx(&mut conn, |tx| {
        let lhead: i64 = tx.query_row("SELECT head_node_id FROM branch WHERE session_id = ?1 AND id = 'main'", [lead_id], |r| r.get(0))?;
        tx.execute("INSERT INTO session (uid, workspace_root, title, created_ms) VALUES (?1, '/tmp', 'scout', 1)", [&worker_uid])?;
        let wid = tx.last_insert_rowid();
        tx.execute("INSERT INTO node (session_id, kind, body, created_ms) VALUES (?1, 'inject', 'do work', 1)", [wid])?;
        let wnode = tx.last_insert_rowid();
        tx.execute("INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms) VALUES (?1, 'main', 'main', ?2, 1, 1)", params![wid, wnode])?;
        tx.execute("INSERT INTO member (session_id, team_id, started_by, source_node, status) VALUES (?1, ?2, ?3, ?4, 'active')", params![wid, team, lead_id, lhead])?;
        tx.execute("INSERT INTO run (session_id, branch_id, owner, turn_key, epoch, tail_node_id, status, reason, updated_ms, lock_protocol) VALUES (?1, 'main', 'o', 'k', 1, ?2, 'done', 'driver_budget', 2, ?3)", params![wid, wnode, db::WRITE_LOCK_PROTOCOL])?;
        tx.execute("INSERT INTO session (uid, workspace_root, title, created_ms) VALUES (?1, '/tmp', 'old-worker', 1)", [&retired_uid])?;
        let rid = tx.last_insert_rowid();
        tx.execute("INSERT INTO member (session_id, team_id, started_by, source_node, status) VALUES (?1, ?2, ?3, ?4, 'exited')", params![rid, team, lead_id, lhead])?;
        tx.execute("INSERT INTO message (sender_scope, op, body, target, needs_reply, source_node, created_ms) VALUES ('brief', 'b1', 'do work', ?1, 1, ?2, 1)", params![worker_uid, lhead])?;
        let mid = tx.last_insert_rowid();
        tx.execute("INSERT INTO delivery (message_id, recipient, status, adopted_node) VALUES (?1, ?2, 'picked_up', ?3)", params![mid, wid, wnode])?;
        tx.execute("UPDATE member SET wait_for = ?1 WHERE session_id = ?2", params![json!({"kind":"inbox","request_id":mid}).to_string(), lead_id])?;
        Ok(mid)
    }).unwrap();

    let c = kernel.dispatch(KernelCommand::Compact {
        addr: SessionAddr { session: lead_uid, branch: "main".into() }, op: OpId("lead-cp".into()),
    }).await.unwrap();
    let body: String = conn.query_row("SELECT body FROM node WHERE id = ?1", [c.node.unwrap()], |r| r.get(0)).unwrap();
    assert!(body.contains("## Team state") && body.contains("scout") && body.contains("stopped: step budget reached")
        && body.contains("you are waiting on it") && body.contains("Retired members: old-worker") && !body.contains("status=active"), "{body}");

    *wait_msg.lock().unwrap() = Some(mid);
    kernel.dispatch(KernelCommand::Post {
        op: OpId("p-wait".into()), team, targets: vec!["lead".into()], body: "check".into(),
        reply_to: None, needs_reply: false, selected_ids: Vec::new(), attachments: Vec::new(),
    }).await.unwrap();
    wait_team_idle(&kernel, dir.path(), team).await;
    let notice: String = conn.query_row("SELECT body FROM message WHERE sender_scope = 'system' ORDER BY id DESC LIMIT 1", [], |r| r.get(0)).unwrap();
    assert!(notice.contains("stopped: step budget reached") && notice.contains("scout is idle") && !notice.contains("(completed)"), "{notice}");
}

#[tokio::test]
async fn team_member_select_model_via_http_allows_null_head_and_preserves_cas() {
    let dir = tempfile::tempdir().unwrap();
    let mut lead_step = 0usize;
    let model = ScriptModel::new(move |req| {
        if req.messages.iter().any(|m| msg_text(m).contains("Team role: lead")) {
            lead_step += 1;
            match lead_step {
                1 => Ok(turn_call("m1", "start_member", json!({ "name": "scout", "brief": "report ready" }))),
                2 => Ok(turn_call("m2", "wait_for", json!({ "message": last_msg_id(req) }))),
                _ => Ok(turn_text("Lead done.")),
            }
        } else if req.messages.iter().any(|m| msg_text(m).contains("Message #")) {
            Ok(turn_call("s1", "send", json!({ "to": "lead", "body": "ready", "reply_to": last_team_post_id(req) })))
        } else {
            Ok(turn_text("Solo done."))
        }
    });
    let (kernel, team, lead_uid) = create_team(dir.path(), model, "t-select-model").await;
    wait_team_idle(&kernel, dir.path(), team).await;

    let snap = kernel.team_snapshot(team).unwrap();
    let scout_uid = snap.members.iter().find(|m| m.name == "scout").unwrap().session.clone();
    let scout_addr = SessionAddr { session: scout_uid.clone(), branch: "main".into() };
    let lead_addr = SessionAddr { session: lead_uid.clone(), branch: "main".into() };
    assert!(kernel.snapshot(&scout_addr).unwrap().head.is_some());
    assert!(kernel.snapshot(&lead_addr).unwrap().head.is_some());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = vf_harness::front::web::router(kernel.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();

    for (uid, op, effort) in [
        (&scout_uid, "sel-scout-null", "high"),
        (&lead_uid, "sel-lead-null", "low"),
    ] {
        let resp = client
            .post(format!("{base}/v1/commands"))
            .header("content-type", "application/json")
            .body(json!({
                "type": "select_model",
                "addr": { "session": uid, "branch": "main" },
                "op": op,
                "expected_head": null,
                "model": "model-b",
                "effort": effort,
            }).to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "member {uid} select_model failed");
    }

    assert_eq!(
        kernel.snapshot(&scout_addr).unwrap().selection,
        Some(ModelSelection { model: "model-b".into(), effort: Effort::High })
    );
    assert_eq!(
        kernel.snapshot(&lead_addr).unwrap().selection,
        Some(ModelSelection { model: "model-b".into(), effort: Effort::Low })
    );
    let after = kernel.team_snapshot(team).unwrap();
    assert_eq!(after.members.iter().find(|m| m.session == scout_uid).unwrap().model.as_deref(), Some("model-b"));
    assert_eq!(after.members.iter().find(|m| m.session == lead_uid).unwrap().model.as_deref(), Some("model-b"));

    let mut team_sub = kernel.subscribe_team(team, 0).unwrap();
    let (mut saw_scout, mut saw_lead) = (false, false);
    while !(saw_scout && saw_lead) {
        if let vf_harness_proto::team::TeamEvent::Journal(ev) = team_sub.next().await.unwrap()
            && ev.kind == "member_model"
        {
            let member = ev.subject.get("member").and_then(Value::as_str);
            if member == Some(scout_uid.as_str()) {
                saw_scout = true;
            }
            if member == Some(lead_uid.as_str()) {
                saw_lead = true;
            }
        }
    }

    // Explicit wrong expected_head on a non-empty team member still returns 409 Stale.
    let stale_team = client
        .post(format!("{base}/v1/commands"))
        .header("content-type", "application/json")
        .body(json!({
            "type": "select_model",
            "addr": { "session": scout_uid, "branch": "main" },
            "op": "sel-scout-wrong-head",
            "expected_head": 999999,
            "model": "model-a",
            "effort": null,
        }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(stale_team.status(), StatusCode::CONFLICT);
    let stale_team_body: Value = serde_json::from_str(&stale_team.text().await.unwrap()).unwrap();
    assert_eq!(stale_team_body["code"], "stale");
    assert_eq!(
        kernel.snapshot(&scout_addr).unwrap().selection,
        Some(ModelSelection { model: "model-b".into(), effort: Effort::High })
    );

    // Non-empty solo session with expected_head: null still returns 409 Stale.
    let solo_ws = dir.path().join("solo-ws");
    std::fs::create_dir_all(&solo_ws).unwrap();
    let solo_addr = kernel.open(solo_ws, Default::default()).await.unwrap();
    let mut solo_events = kernel.subscribe(&solo_addr, vf_harness::kernel::Cursor::After(0)).unwrap();
    kernel.dispatch(KernelCommand::Prompt {
        addr: solo_addr.clone(),
        op: OpId("solo-p1".into()),
        content: vec![ContentPart::Text { text: "hello solo".into() }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase: RunPhase::Done, .. } = solo_events.next().await.unwrap().ev {
            break;
        }
    }
    assert!(kernel.snapshot(&solo_addr).unwrap().head.is_some());
    let stale_solo = client
        .post(format!("{base}/v1/commands"))
        .header("content-type", "application/json")
        .body(json!({
            "type": "select_model",
            "addr": { "session": solo_addr.session, "branch": solo_addr.branch },
            "op": "sel-solo-null",
            "expected_head": null,
            "model": "model-b",
            "effort": null,
        }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(stale_solo.status(), StatusCode::CONFLICT);
    let stale_solo_body: Value = serde_json::from_str(&stale_solo.text().await.unwrap()).unwrap();
    assert_eq!(stale_solo_body["code"], "stale");
    assert_eq!(
        kernel.snapshot(&solo_addr).unwrap().selection,
        Some(ModelSelection { model: "model-a".into(), effort: Effort::Auto })
    );
}
