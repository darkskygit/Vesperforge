use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::Connection;
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{OpId, SessionAddr};

use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use crate::kernel::{Cursor, EventStream, HostInjection, SessionKernel, db};

type Step = Box<dyn Fn(Option<Message>) -> BoxFuture<'static, ModelTurn> + Send + Sync>;

/// Answers each request with `step` once the team exists, and keeps every tool result by call.
struct Live {
    open: watch::Receiver<bool>,
    step: Step,
    results: Mutex<HashMap<String, (String, bool)>>,
}

impl Model for Live {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let _ = self.open.clone().wait_for(|open| *open).await;
            let last = request.messages.last().cloned();
            if let Some(Message::ToolResult { call_id, content, is_error }) = &last {
                self.results.lock().unwrap().insert(call_id.clone(), (content.clone(), *is_error));
            }
            Ok((self.step)(last).await)
        })
    }
}

fn call(id: &str, name: &str, args: Value) -> ModelTurn {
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

fn text(text: &str) -> ModelTurn {
    ModelTurn {
        text: text.to_owned(),
        ..ModelTurn::default()
    }
}

fn user(message: &Option<Message>) -> &str {
    match message {
        Some(Message::User { text, .. }) => text,
        _ => "",
    }
}

fn result(message: &Option<Message>) -> (&str, &str) {
    match message {
        Some(Message::ToolResult { call_id, content, .. }) => (call_id, content),
        _ => ("", ""),
    }
}

struct Team {
    kernel: SessionKernel,
    model: Arc<Live>,
    conn: Connection,
    events: EventStream,
}

/// A lead that leads team 1 and got the prompt `lead`.
async fn team(dir: &Path, step: Step) -> Team {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (open, gate) = watch::channel(false);
    let model = Arc::new(Live { open: gate, step, results: Mutex::default() });
    let kernel =
        builtin::start_kernel(dir.join("data"), model.clone(), PermissionMode::Ask, None).unwrap();
    let lead = kernel.open(workspace, HostInjection::default()).await.unwrap();
    let events = kernel.subscribe(&lead, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: lead.clone(),
            op: OpId("lead".into()),
            content: vec![ContentPart::Text { text: "lead".into() }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    let mut conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    let uid = lead.session.clone();
    db::write_tx(&mut conn, |tx| {
        let lead: i64 = tx.query_row("SELECT id FROM session WHERE uid = ?1", [&uid], |row| row.get(0))?;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead])?;
        Ok(())
    })
    .unwrap();
    open.send_replace(true);
    Team { kernel, model, conn, events }
}

/// Waits until `key` names a committed node of the stream, by call id or by text, and the run
/// that holds it ends. Returns how it ended.
async fn ended_after(events: &mut EventStream, key: &str) -> RunPhase {
    let mut seen = false;
    loop {
        let env = tokio::time::timeout(Duration::from_secs(30), events.next())
            .await
            .expect("the run did not end within 30 s")
            .expect("the event stream closed");
        match env.ev {
            ServerEvent::NodeCommitted { node, .. }
                if node.call_id.as_deref() == Some(key) || node.body == key =>
            {
                seen = true;
            }
            ServerEvent::RunState { phase, .. } if seen && phase != RunPhase::Running => {
                return phase;
            }
            _ => {}
        }
    }
}

impl Team {
    fn member(&self, name: &str) -> (i64, SessionAddr) {
        let (id, uid) = self
            .conn
            .query_row(
                "SELECT s.id, s.uid FROM member m JOIN session s ON s.id = m.session_id
                 WHERE m.started_by IS NOT NULL AND s.title = ?1",
                [name],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
            )
            .unwrap();
        (id, SessionAddr { session: uid, branch: "main".into() })
    }

    /// The receipt of call `call` as `(content, is_error)`, read from its committed result.
    fn result(&self, call: &str) -> (String, bool) {
        let receipt = self
            .conn
            .query_row(
                "SELECT body, json_extract(meta_json, '$.is_error') FROM node
                 WHERE kind = 'tool_result' AND call_id = ?1",
                [call],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, bool>(1)?)),
            )
            .unwrap();
        if let Some(seen) = self.model.results.lock().unwrap().get(call) {
            assert_eq!(seen, &receipt);
        }
        receipt
    }

    fn i64(&self, sql: &str, param: i64) -> i64 {
        self.conn.query_row(sql, [param], |row| row.get(0)).unwrap()
    }

    fn run_status(&self, session: i64) -> String {
        self.conn
            .query_row(
                "SELECT status FROM run WHERE session_id = ?1 ORDER BY id DESC LIMIT 1",
                [session],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn brief(&self, member: i64) -> i64 {
        self.i64(
            "SELECT m.id FROM message m JOIN member b ON b.source_node = m.source_node
             WHERE b.session_id = ?1 AND m.sender_scope = 'brief'",
            member,
        )
    }
}

fn start(name: &str, brief: &str) -> ModelTurn {
    call("l-start", "start_member", json!({ "name": name, "brief": brief }))
}

/// The id of the post an adopted `Message #N from ...` line carries.
fn post_id(line: &str) -> i64 {
    line.trim_start_matches("Message #").split(' ').next().unwrap().parse().unwrap()
}

/// The brief id a `start_member` receipt names.
fn briefed(content: &str) -> Value {
    serde_json::from_str::<Value>(content).unwrap()["message"].clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn start_member_brief_can_be_waited_on_and_wakes_if_member_exits_unanswered() {
    let dir = tempfile::tempdir().unwrap();
    let step: Step = Box::new(|last| {
        Box::pin(async move {
            match result(&last) {
                ("l-start", content) => call("l-wait", "wait_for", json!({ "message": briefed(content) })),
                ("", _) if user(&last) == "lead" => start("tester", "check the build"),
                ("", _) if user(&last).ends_with("check the build") => text("on it"),
                ("", _) if user(&last).contains("without replying to message") => text("finished"),
                _ => text("unexpected"),
            }
        })
    });
    let mut team = team(dir.path(), step).await;
    assert_eq!(ended_after(&mut team.events, "finished").await, RunPhase::Done);

    let (member, _) = team.member("tester");
    let brief = team.brief(member);
    let (waited, failed) = team.result("l-wait");
    assert!(!failed, "{waited}");
    assert!(
        waited == json!({ "waiting_for": brief }).to_string()
            || waited == json!({ "answered": brief }).to_string(),
        "{waited}"
    );
    // The brief itself still asks for nothing, so a lead that does not wait gets no notice.
    assert_eq!(team.i64("SELECT needs_reply FROM message WHERE id = ?1", brief), 0);
    let notices = team.i64(
        "SELECT COUNT(*) FROM message WHERE reply_to = ?1 AND sender_scope = 'system'",
        brief,
    );
    assert_eq!(notices, 1);
    let lead = team.i64("SELECT lead_session_id FROM team WHERE id = ?1", 1);
    assert_eq!(team.run_status(lead), "done");
    assert_eq!(team.run_status(member), "done");
}

#[tokio::test(flavor = "multi_thread")]
async fn lead_retire_member_stops_active_read_only_or_looping_member_and_drains_closing_writer() {
    let dir = tempfile::tempdir().unwrap();
    let (started_tx, started) = watch::channel(0_u8);
    let (release_writer, writer_gate) = watch::channel(false);
    let started_tx = Arc::new(started_tx);
    let release_writer = Arc::new(release_writer);
    let step: Step = Box::new(move |last| {
        let (started_tx, mut started) = (started_tx.clone(), started.clone());
        let (release_writer, mut writer_gate) = (release_writer.clone(), writer_gate.clone());
        Box::pin(async move {
            match result(&last) {
                ("l-start", _) => {
                    let _ = started.wait_for(|count| *count == 2).await;
                    call("l-send", "send", json!({ "to": "tester", "body": "also check the docs" }))
                }
                ("l-send", _) => {
                    call("l-keep", "retire_member", json!({ "member": "tester", "apply_first": true }))
                }
                ("l-keep", _) => call("l-stop", "retire_member", json!({ "member": "tester" })),
                ("l-stop", _) => {
                    release_writer.send_replace(true);
                    call("l-drain", "retire_member", json!({ "member": "writer", "apply_first": true }))
                }
                ("l-drain", _) => text("finished"),
                ("", _) if user(&last) == "lead" => call(
                    "l-start",
                    "start_member",
                    json!({ "members": [
                        { "name": "tester", "brief": "lint the code" },
                        { "name": "writer", "brief": "write the notes" }
                    ] }),
                ),
                ("", _) if user(&last).ends_with("lint the code") => {
                    started_tx.send_modify(|count| *count += 1);
                    // The member loops on its work until something stops it.
                    std::future::pending::<ModelTurn>().await
                }
                ("", _) if user(&last).ends_with("write the notes") => {
                    started_tx.send_modify(|count| *count += 1);
                    let _ = writer_gate.wait_for(|open| *open).await;
                    text("notes written")
                }
                _ => text("unexpected"),
            }
        })
    });
    let mut team = team(dir.path(), step).await;
    assert_eq!(ended_after(&mut team.events, "finished").await, RunPhase::Done);

    // A working member with a waiting post is never stopped to apply its patch.
    let (kept, failed) = team.result("l-keep");
    assert!(failed);
    assert_eq!(
        kept,
        "member tester is still running. Call wait_for to wait for its report, or call \
         retire_member with apply_first: false to stop and discard its run"
    );
    // Without apply_first the run stops, its waiting post is refused and the member retires.
    for call in ["l-stop", "l-drain"] {
        let (retired, failed) = team.result(call);
        assert!(!failed, "{retired}");
        assert_eq!(serde_json::from_str::<Value>(&retired).unwrap()["status"], "exited");
    }
    let (tester, _) = team.member("tester");
    assert_eq!(team.run_status(tester), "aborted");
    let refused: (String, String) = team
        .conn
        .query_row(
            "SELECT d.status, d.reason FROM delivery d JOIN message m ON m.id = d.message_id
             WHERE m.body = 'also check the docs'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(refused, ("refused".into(), "the member retired".into()));
    // A writer that ends on its own is drained and retired, not stopped.
    let (writer, _) = team.member("writer");
    assert_eq!(team.run_status(writer), "done");
    let exited = |id| team.i64("SELECT status = 'exited' FROM member WHERE session_id = ?1", id);
    assert_eq!((exited(tester), exited(writer)), (1, 1));
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_reply_to_reports_awaiting_and_already_answered_message_ids() {
    let dir = tempfile::tempdir().unwrap();
    let brief = Arc::new(Mutex::new(0_i64));
    let step: Step = Box::new(move |last| {
        let brief = brief.clone();
        Box::pin(async move {
            match result(&last) {
                ("l-start", content) => call("l-wait", "wait_for", json!({ "message": briefed(content) })),
                ("m-early", _) => {
                    let brief = *brief.lock().unwrap();
                    call("m-reply", "send", json!({ "to": "lead", "body": "triaged", "reply_to": brief }))
                }
                ("m-reply", _) => {
                    call("m-late", "send", json!({ "to": "lead", "body": "again", "reply_to": 998 }))
                }
                ("m-late", _) => text("member done"),
                ("", _) if user(&last) == "lead" => start("tester", "triage the bug"),
                ("", _) if user(&last).ends_with("triage the bug") => {
                    *brief.lock().unwrap() = post_id(user(&last));
                    call("m-early", "send", json!({ "to": "lead", "body": "triaged", "reply_to": 999 }))
                }
                ("", _) if user(&last).contains("in reply to") => text("finished"),
                _ => text("unexpected"),
            }
        })
    });
    let mut team = team(dir.path(), step).await;
    assert_eq!(ended_after(&mut team.events, "finished").await, RunPhase::Done);

    let (member, member_addr) = team.member("tester");
    let mut events = team.kernel.subscribe(&member_addr, Cursor::After(0)).unwrap();
    assert_eq!(ended_after(&mut events, "member done").await, RunPhase::Done);
    let brief = team.brief(member);
    let (early, failed) = team.result("m-early");
    assert!(failed);
    assert_eq!(
        early,
        format!(
            "there is no message 999 to reply to. Messages awaiting your reply: #{brief}. \
             Recent received messages: #{brief}"
        )
    );
    let (reply, failed) = team.result("m-reply");
    assert!(!failed, "{reply}");
    let (late, failed) = team.result("m-late");
    assert!(failed);
    assert_eq!(
        late,
        format!(
            "there is no message 998 to reply to. You have no unanswered messages \
             (already replied to: #{brief}). Do not call send again. \
             Reply with no tool calls to end your turn"
        )
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn repeated_post_after_delivery_is_blocked_and_converges_run_to_done() {
    let dir = tempfile::tempdir().unwrap();
    let steps = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen = steps.clone();
    let step: Step = Box::new(move |last| {
        let seen = seen.clone();
        Box::pin(async move {
            let (id, content) = result(&last);
            seen.lock().unwrap().push(if id.is_empty() { user(&last).to_owned() } else { id.to_owned() });
            match id {
                "l-start" => call("l-wait", "wait_for", json!({ "message": briefed(content) })),
                // The member answers its brief once, then keeps sending replies to posts that do
                // not exist.
                "m-report" => call("m-bad-1", "send", json!({ "to": "lead", "body": "done again", "reply_to": 999 })),
                "m-bad-1" => call("m-bad-2", "send", json!({ "to": "lead", "body": "done again", "reply_to": 999 })),
                // The lead reports, then keeps sending reworded summaries with no new work.
                "l-sum-1" => call("l-sum-2", "send", json!({ "to": "user", "body": "Summary: all checks pass" })),
                "l-sum-2" => call("l-sum-3", "send", json!({ "to": "user", "body": "Final summary: checks pass" })),
                "" if user(&last) == "lead" => start("tester", "run the checks"),
                "" if user(&last).ends_with("run the checks") => {
                    let brief = post_id(user(&last));
                    call("m-report", "send", json!({ "to": "lead", "body": "all checks pass", "reply_to": brief }))
                }
                "" if user(&last).contains("in reply to") => {
                    call("l-sum-1", "send", json!({ "to": "user", "body": "All checks pass." }))
                }
                _ => text("unexpected"),
            }
        })
    });
    let mut team = team(dir.path(), step).await;
    assert_eq!(ended_after(&mut team.events, "l-sum-3").await, RunPhase::Done);
    let (member, member_addr) = team.member("tester");
    let mut events = team.kernel.subscribe(&member_addr, Cursor::After(0)).unwrap();
    assert_eq!(ended_after(&mut events, "m-bad-2").await, RunPhase::Done);

    // The user got one summary, and the member one report.
    let lead = team.i64("SELECT lead_session_id FROM team WHERE id = ?1", 1);
    assert_eq!(team.i64("SELECT COUNT(*) FROM message WHERE target = 'user' AND ?1 > 0", 1), 1);
    let sent_by = |session| {
        team.i64(
            "SELECT COUNT(*) FROM message m JOIN node n ON n.id = m.source_node
             WHERE n.session_id = ?1 AND m.sender_scope = 'call'",
            session,
        )
    };
    assert_eq!((sent_by(lead), sent_by(member)), (1, 1));
    for (call, refusal) in [
        ("l-sum-2", "was already delivered to user in this turn and no new work ran since"),
        ("l-sum-3", "was already delivered to user in this turn and no new work ran since"),
        ("m-bad-1", "You have no unanswered messages"),
        ("m-bad-2", "You have no unanswered messages"),
    ] {
        let (content, failed) = team.result(call);
        assert!(failed);
        assert!(content.contains(refusal), "{call}: {content}");
    }
    // Both runs end as done without another model step after the second failed send.
    assert_eq!((team.run_status(lead), team.run_status(member)), ("done".into(), "done".into()));
    let steps = steps.lock().unwrap().clone();
    assert!(!steps.iter().any(|step| step == "l-sum-3" || step == "m-bad-2"), "{steps:?}");
}
