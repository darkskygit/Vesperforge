use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use tokio::sync::{Notify, watch};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent, StopTarget};
use vf_harness_proto::team::TeamEvent;
use vf_harness_proto::tree::{OpId, SessionAddr};

use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{
    CacheProbe, Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use crate::kernel::{Cursor, EventStream, HostInjection, KernelError, SessionKernel, db};

use super::mail;

type Step = Box<dyn Fn(Option<Message>) -> BoxFuture<'static, ModelTurn> + Send + Sync>;

/// Answers each request with `step` once the team exists, and keeps every tool result by call.
struct Live {
    open: watch::Receiver<bool>,
    step: Step,
    results: Mutex<HashMap<String, (String, bool)>>,
    requests: Mutex<Vec<ModelRequest>>,
    probes: Mutex<Vec<ModelRequest>>,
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
            self.requests.lock().unwrap().push(request);
            let turn = (self.step)(last).await;
            if turn.text == UNAVAILABLE {
                return Err(ModelError { kind: "model".to_owned(), message: UNAVAILABLE.to_owned() });
            }
            Ok(turn)
        })
    }

    fn probe_context(&self, request: ModelRequest) -> BoxFuture<'_, CacheProbe> {
        self.probes.lock().unwrap().push(request);
        Box::pin(async { CacheProbe::unknown() })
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

/// The text of a step that the model answers with an error instead of a turn.
const UNAVAILABLE: &str = "HTTP 503: the model is unavailable";

fn unavailable() -> ModelTurn {
    text(UNAVAILABLE)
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
    lead: SessionAddr,
}

/// A lead that leads team 1 and got the prompt `lead`.
async fn team(dir: &Path, step: Step) -> Team {
    team_with(dir, step, None).await
}

/// `team` whose runs may call at most `tool_calls` tools each.
async fn team_with(dir: &Path, step: Step, tool_calls: Option<usize>) -> Team {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (open, gate) = watch::channel(false);
    let model = Arc::new(Live {
        open: gate,
        step,
        results: Mutex::default(),
        requests: Mutex::default(),
        probes: Mutex::default(),
    });
    let kernel = builtin::start_kernel(dir.join("data"), model.clone(), PermissionMode::Ask, None)
        .unwrap()
        .with_loop_budget(None, tool_calls);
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
    Team { kernel, model, conn, events, lead }
}

/// Waits until `key` names a committed node of the stream, by call id or by text, and the run
/// that holds it ends. Returns how it ended.
async fn ended_after(events: &mut EventStream, key: &str) -> RunPhase {
    let mut seen = false;
    loop {
        let env = events.next().await.expect("the event stream closed");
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
             JOIN delivery d ON d.message_id = m.id AND d.recipient = b.session_id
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
    line.lines()
        .find_map(|l| l.strip_prefix("Message #"))
        .unwrap()
        .split(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

/// The brief id a `start_member` receipt names.
fn briefed(content: &str) -> Value {
    serde_json::from_str::<Value>(content).unwrap()["message"].clone()
}

#[tokio::test]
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

#[tokio::test]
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

#[tokio::test]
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

#[tokio::test]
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

async fn review_team(dir: &Path) -> Team {
    let mut team = team(dir, Box::new(|last| Box::pin(async move {
        let input = user(&last);
        if input == "lead" {
            call("start-workers", "start_member", json!({"members": [
                {"name": "alpha", "brief": "Implement alpha", "copy": true, "role": "backend"},
                {"name": "beta", "brief": "Test beta", "copy": false, "role": "tests"}
            ]}))
        } else if input.ends_with("Test beta") {
            call("forged-worker", "member_diff", json!({"member": "alpha"}))
        } else if input == "forge" {
            call("forged-solo", "member_diff", json!({"member": "alpha"}))
        } else if let Some(args) = input.strip_prefix("review ") {
            call("review", "member_diff", serde_json::from_str(args).unwrap())
        } else {
            text("done")
        }
    }))).await;
    assert_eq!(
        ended_after(&mut team.events, "start-workers").await,
        RunPhase::Done
    );
    assert!(!team.result("start-workers").1);
    for name in ["alpha", "beta"] {
        let (_, addr) = team.member(name);
        let mut events = team.kernel.subscribe(&addr, Cursor::After(0)).unwrap();
        assert_eq!(ended_after(&mut events, "done").await, RunPhase::Done);
    }
    team
}

impl Team {
    fn member_root(&self, name: &str) -> std::path::PathBuf {
        let (id, _) = self.member(name);
        let path: String = self
            .conn
            .query_row(
                "SELECT workspace_root FROM session WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .unwrap();
        path.into()
    }

    fn inspect(&self, args: Value) -> Result<String, crate::kernel::KernelError> {
        self.kernel
            .inspect_team_member_diff(1, &serde_json::from_value(args).unwrap())
    }

    async fn prompt(&self, addr: &SessionAddr, input: String) {
        self.kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId(input.clone()),
                content: vec![ContentPart::Text { text: input }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn first_member_requests_share_tools_rules_memory_and_protocol() {
    use crate::kernel::memory::memory_dir;

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    let data = dir.path().join("data");
    std::fs::create_dir(&workspace).unwrap();
    let rules = "A".repeat(16 * 1024);
    std::fs::write(workspace.join("AGENTS.md"), &rules).unwrap();
    let memory = memory_dir(&data, None, &workspace, None).unwrap();
    std::fs::create_dir_all(&memory).unwrap();
    std::fs::write(memory.join("MEMORY.md"), "Keep examples reproducible.\n").unwrap();
    let team = review_team(dir.path()).await;
    let requests = team.model.requests.lock().unwrap();
    let first = |name| {
        let (_, addr) = team.member(name);
        requests
            .iter()
            .find(|req| req.cache_key.as_deref() == Some(&addr.session))
            .unwrap()
    };
    let (alpha, beta) = (first("alpha"), first("beta"));
    assert_eq!(alpha.tools, beta.tools);
    fn systems(req: &crate::kernel::model::ModelRequest) -> Vec<&Message> {
        req.messages
            .iter()
            .filter(|message| matches!(message, Message::System { .. }))
            .collect()
    }
    let (alpha_sys, beta_sys) = (systems(alpha), systems(beta));
    assert_eq!(alpha_sys, beta_sys);
    assert_eq!(alpha_sys.len(), 4);
    for (message, expected) in alpha_sys.iter().zip([
        crate::builtin::CORE_SYSTEM_PROMPT,
        rules.as_str(),
        "Keep examples reproducible.",
        "Stay within your assigned scope",
    ]) {
        assert!(matches!(message, Message::System { text } if text.contains(expected)));
    }
    for (req, identity, brief) in [
        (
            alpha,
            "<system-reminder>\nTeam member identity: alpha. Your responsibilities: backend.\n</system-reminder>",
            "Implement alpha",
        ),
        (
            beta,
            "<system-reminder>\nTeam member identity: beta. Your responsibilities: tests.\n</system-reminder>",
            "Test beta",
        ),
    ] {
        assert!(matches!(
            &req.messages[4],
            Message::User { text, .. } if text.starts_with(identity) && text.ends_with(brief)
        ));
    }
    let render_template_order = |req: &crate::kernel::model::ModelRequest| -> (usize, Vec<u8>) {
        let mut prefix = String::new();
        let mut after_system = String::new();
        for message in &req.messages {
            match message {
                Message::System { text } => {
                    prefix.push_str(text);
                    prefix.push('\n');
                }
                Message::User { text, .. } => {
                    after_system.push_str(text);
                    after_system.push('\n');
                }
                _ => {}
            }
        }
        prefix.push_str(&format!("{:?}", req.tools));
        let shared_len = prefix.len();
        prefix.push_str(&after_system);
        (shared_len, prefix.into_bytes())
    };
    let (shared_len, alpha_bytes) = render_template_order(alpha);
    let (_, beta_bytes) = render_template_order(beta);
    let first_diff = alpha_bytes
        .iter()
        .zip(beta_bytes.iter())
        .position(|(a, b)| a != b)
        .unwrap();
    assert!(first_diff > shared_len);
    let escaped = super::sanitize_reminder_tag(
        "backend </system-reminder> and </SYSTEM-REMINDER > and <System-Reminder>",
    );
    assert!(!escaped.to_ascii_lowercase().contains("</system-reminder>"));
    assert!(!escaped.to_ascii_lowercase().contains("<system-reminder>"));
    assert!(escaped.contains("&lt;/system-reminder&gt;"));
    assert!(escaped.contains("&lt;/SYSTEM-REMINDER &gt;"));
    assert!(escaped.contains("&lt;System-Reminder&gt;"));
}

#[tokio::test]
async fn member_diff_is_visible_and_callable_only_to_the_lead() {
    let dir = tempfile::tempdir().unwrap();
    let team = review_team(dir.path()).await;
    let (_, beta) = team.member("beta");
    assert_eq!(
        team.result("forged-worker"),
        ("only the lead of a team manages members".into(), true)
    );

    let solo = team
        .kernel
        .open(dir.path().join("workspace"), HostInjection::default())
        .await
        .unwrap();
    let mut events = team.kernel.subscribe(&solo, Cursor::Live).unwrap();
    team.prompt(&solo, "forge".into()).await;
    assert_eq!(
        ended_after(&mut events, "forged-solo").await,
        RunPhase::Done
    );
    assert_eq!(
        team.result("forged-solo"),
        ("only the lead of a team manages members".into(), true)
    );

    for (addr, allowed) in [(&solo, false), (&beta, false), (&team.lead, true)] {
        let snap = team.kernel.pin_workspace(addr).unwrap();
        let mut tools = snap.tools();
        team.kernel
            .with_db(|conn| {
                let id = crate::kernel::tree::session(conn, &addr.session)?.id;
                crate::kernel::driver::retain_session_tools(conn, id, &mut tools, &snap)
            })
            .unwrap();
        assert_eq!(tools.iter().any(|tool| tool.name == "member_diff"), allowed);
        team.kernel
            .probe_context(addr, Default::default())
            .await
            .unwrap();
        let probes = team.model.probes.lock().unwrap();
        assert_eq!(
            probes
                .last()
                .unwrap()
                .tools
                .iter()
                .any(|tool| tool.name == "member_diff"),
            allowed
        );
    }
}

#[tokio::test]
async fn member_diff_checks_clean_patch_and_filters_by_path_component() {
    let dir = tempfile::tempdir().unwrap();
    let mut team = review_team(dir.path()).await;
    let shared = dir.path().join("workspace");
    let copy = team.member_root("alpha");
    let clean = team.inspect(json!({"member": "alpha"})).unwrap();
    assert!(clean.contains("state=clean, files=0 (+0 -0), merge_check=clean"));
    std::fs::create_dir(copy.join("dir")).unwrap();
    std::fs::create_dir(copy.join("directory")).unwrap();
    for file in ["a.rs", "dir/b.rs", "directory/c.rs"] {
        std::fs::write(copy.join(file), "member edit\n").unwrap();
    }
    let lease = team.kernel.writer_lease(&shared).await.unwrap();
    let (_, addr) = team.member("alpha");
    let member_admission = team
        .kernel
        .try_member_admission(&addr.session)
        .unwrap()
        .unwrap();
    team.kernel
        .dispatch(KernelCommand::Post {
            op: OpId("review".into()),
            team: 1,
            targets: vec!["lead".into()],
            body: format!("review {}", json!({"member": "ALPHA"})),
            reply_to: None,
            needs_reply: false,
            selected_ids: Vec::new(),
            attachments: Vec::new(),
        })
        .await
        .unwrap();
    assert_eq!(
        ended_after(&mut team.events, "review").await,
        RunPhase::Done
    );
    let (report, error) = team.result("review");
    assert!(!error, "{report}");
    assert!(
        report.contains("state=pending, files=3 (+3 -0), merge_check=clean"),
        "{report}"
    );
    for path in ["a.rs", "dir/b.rs", "directory/c.rs"] {
        assert!(report.contains(&format!("diff --git a/{path} b/{path}")));
    }
    let filtered = team
        .inspect(json!({"member": addr.session, "path": "dir"}))
        .unwrap();
    assert!(filtered.contains("added dir/b.rs (+1 -0)"));
    assert!(filtered.contains("diff --git a/dir/b.rs b/dir/b.rs"));
    assert!(!filtered.contains("a.rs") && !filtered.contains("directory/"));
    for path in ["/dir", "../dir", "dir/../a.rs"] {
        assert!(
            team.inspect(json!({"member": "alpha", "path": path}))
                .is_err()
        );
    }
    drop(member_admission);
    drop(lease);
    assert!(
        team.kernel
            .apply_team_member_patch(1, &addr.session, false)
            .await
            .unwrap()
            .applied
    );
    let applied = team.inspect(json!({"member": "alpha"})).unwrap();
    assert!(applied.contains("state=applied, files=3 (+3 -0), merge_check=already_applied"));
}

#[tokio::test]
async fn member_diff_reports_conflicts_without_writing_either_workspace() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("workspace");
    std::fs::create_dir(&shared).unwrap();
    std::fs::write(shared.join("a.rs"), "base\n").unwrap();
    let team = review_team(dir.path()).await;
    let copy = team.member_root("alpha");
    std::fs::write(copy.join("a.rs"), "member\n").unwrap();
    std::fs::write(shared.join("a.rs"), "lead\n").unwrap();
    let shared_before = std::fs::read(shared.join("a.rs")).unwrap();
    let copy_before = std::fs::read(copy.join("a.rs")).unwrap();
    let report = team.inspect(json!({"member": "alpha"})).unwrap();
    assert!(
        report.contains("state=pending, files=1 (+1 -1), merge_check=conflict"),
        "{report}"
    );
    assert!(report.contains("conflicts: a.rs"));
    assert_eq!(std::fs::read(shared.join("a.rs")).unwrap(), shared_before);
    assert_eq!(std::fs::read(copy.join("a.rs")).unwrap(), copy_before);
}

#[tokio::test]
async fn member_diff_pages_lines_and_clips_large_utf8_lines() {
    let dir = tempfile::tempdir().unwrap();
    let team = review_team(dir.path()).await;
    let copy = team.member_root("alpha");
    let (_, addr) = team.member("alpha");
    let short_diff: String = (1..=609).map(|n| format!("第 {n} 行 🦀\n")).collect();
    std::fs::write(copy.join("a.rs"), short_diff).unwrap();
    let patch = team.kernel.export_patch(&addr.session).unwrap();
    let patch = std::str::from_utf8(&patch).unwrap();
    let expected = patch.lines().collect::<Vec<_>>();
    let first = team.inspect(json!({"member": "alpha"})).unwrap();
    assert!(first.contains(&format!(
        "[Showing diff lines 1-500 of {}. Call member_diff with offset: 501 to read more.]",
        expected.len()
    )));
    assert_eq!(
        first.lines().skip(2).take(500).collect::<Vec<_>>(),
        expected[..500]
    );
    let second = team
        .inspect(json!({"member": "alpha", "offset": 501, "limit": 200}))
        .unwrap();
    assert_eq!(second.lines().skip(2).collect::<Vec<_>>(), expected[500..]);

    std::fs::write(copy.join("a.rs"), format!("{}\n", "界🦀".repeat(11_000))).unwrap();
    let patch = team.kernel.export_patch(&addr.session).unwrap();
    let patch = std::str::from_utf8(&patch).unwrap();
    let long = patch.lines().last().unwrap();
    let offset = patch.lines().count();
    for (limit, budget) in [(None, 32 * 1024), (Some(200), 64 * 1024)] {
        let report = team
            .inspect(json!({"member": "alpha", "offset": offset, "limit": limit}))
            .unwrap();
        let clipped = report.lines().nth(2).unwrap();
        assert_eq!(clipped, &long[..long.floor_char_boundary(budget - 1)]);
        assert!(report.contains(&format!(
            "Call member_diff with offset: {} to read more.",
            offset + 1
        )));
    }
}

#[tokio::test]
async fn member_diff_reports_shared_and_retired_members() {
    let dir = tempfile::tempdir().unwrap();
    let team = review_team(dir.path()).await;
    let (_, beta) = team.member("beta");
    assert_eq!(
        team.inspect(json!({"member": "beta"})).unwrap(),
        format!(
            "Member beta ({}): shared workspace (copy: false), no isolated patch.",
            beta.session
        )
    );
    let copy = team.member_root("alpha");
    let (_, alpha) = team.member("alpha");
    std::fs::write(copy.join("a.rs"), "retained\n").unwrap();
    team.kernel
        .retire_team_member(1, "alpha", true)
        .await
        .unwrap();
    assert!(!copy.exists());
    assert_eq!(
        team.inspect(json!({"member": alpha.session})).unwrap(),
        format!(
            "Member alpha ({}): retired, applied=true, files=1 (+1 -0). Workspace copy was removed at retirement.",
            alpha.session
        )
    );
}

impl Team {
    /// The system notices that answer request `request`.
    fn notices(&self, request: i64) -> i64 {
        self.i64("SELECT COUNT(*) FROM message WHERE sender_scope = 'system' AND reply_to = ?1", request)
    }

    fn count(&self, sql: &str) -> i64 {
        self.conn.query_row(sql, [], |row| row.get(0)).unwrap()
    }

    fn all_notices(&self) -> i64 {
        self.count("SELECT COUNT(*) FROM message WHERE sender_scope = 'system'")
    }

    fn lead_runs(&self) -> Vec<String> {
        let lead = self.i64("SELECT lead_session_id FROM team WHERE id = ?1", 1);
        let mut stmt = self.conn.prepare("SELECT status FROM run WHERE session_id = ?1 ORDER BY id").unwrap();
        stmt.query_map([lead], |row| row.get(0)).unwrap().collect::<rusqlite::Result<_>>().unwrap()
    }

    /// Waits until members other than the lead closed `count` runs, and returns their statuses.
    async fn member_closes(&self, count: usize) -> Vec<String> {
        let mut stream = self.kernel.subscribe_team(1, 0).unwrap();
        let mut closed = Vec::new();
        while closed.len() < count {
            let event = stream.next().await.expect("the team stream closed");
            if let TeamEvent::Journal(event) = event
                && event.kind == "run_closed"
                && event.subject["member"].as_str() != Some(self.lead.session.as_str())
            {
                closed.push(event.subject["status"].as_str().unwrap().to_owned());
            }
        }
        closed
    }

    /// Waits until no member runs and no post waits for adoption.
    async fn idle(&self) {
        let mut stream = self.kernel.subscribe_team(1, 0).unwrap();
        loop {
            let running = self.kernel.team_snapshot(1).unwrap().members.iter().any(|m| m.run.is_some());
            let waiting = self.count("SELECT COUNT(*) FROM delivery WHERE status = 'delivered'");
            if !running && waiting == 0 {
                return;
            }
            let _ = stream.next().await;
        }
    }

    async fn post(&self, op: &str, body: &str) {
        self.kernel
            .dispatch(KernelCommand::Post {
                op: OpId(op.into()),
                team: 1,
                targets: vec!["lead".into()],
                body: body.into(),
                reply_to: None,
                needs_reply: false,
                selected_ids: Vec::new(),
                attachments: Vec::new(),
            })
            .await
            .unwrap();
    }
}

/// Counts the notices the stream commits before the next run turns `running`.
async fn notices_before_running(events: &mut EventStream) -> usize {
    let mut notices = 0;
    loop {
        match events.next().await.expect("the event stream closed").ev {
            ServerEvent::NodeCommitted { node, .. } if node.body.contains("without replying") => notices += 1,
            ServerEvent::RunState { phase: RunPhase::Running, .. } => return notices,
            _ => {}
        }
    }
}

fn ask(to: &str, body: &str) -> ModelTurn {
    call("l-ask", "send", json!({ "to": to, "body": body, "needs_reply": true }))
}

#[tokio::test]
async fn lead_run_that_fails_before_waiting_is_woken_once_its_member_finishes_unanswered() {
    // (the lead also asks with needs_reply, the member stops at its step budget, its status)
    for (asks, budget, status) in [
        (false, false, "completed"),
        (false, true, "stopped: step budget reached"),
        (true, false, "completed"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (down, lead_down) = watch::channel(false);
        let step: Step = Box::new(move |last| {
            let mut lead_down = lead_down.clone();
            Box::pin(async move {
                match result(&last) {
                    ("l-start", _) if asks => ask("tester", "run the tests"),
                    ("l-start" | "l-ask", _) => unavailable(),
                    ("w-1", _) => call("w-2", "wait_for", json!({ "message": 999_999 })),
                    ("", _) if user(&last) == "lead" => start("tester", "check the build"),
                    ("", _)
                        if user(&last).ends_with("check the build")
                            || user(&last).ends_with("run the tests") =>
                    {
                        // The ask can already be the last input on the member's first step.
                        lead_down.wait_for(|down| *down).await.unwrap();
                        if budget {
                            call("w-1", "wait_for", json!({ "message": 999_999 }))
                        } else {
                            text("on it")
                        }
                    }
                    ("", _) if user(&last).starts_with("The run reached its budget") => text("stopped"),
                    ("", _) if user(&last).contains("without replying to message") => text("finished"),
                    _ => text("unexpected"),
                }
            })
        });
        let mut team = team_with(dir.path(), step, budget.then_some(1)).await;
        assert_eq!(ended_after(&mut team.events, "l-start").await, RunPhase::Failed);
        assert_eq!(team.all_notices(), 0);
        down.send_replace(true);
        assert_eq!(ended_after(&mut team.events, "finished").await, RunPhase::Done);

        let (member, _) = team.member("tester");
        let brief = team.brief(member);
        assert_eq!(team.notices(brief), 1);
        let body: String = team
            .conn
            .query_row("SELECT body FROM message WHERE sender_scope = 'system' AND reply_to = ?1", [brief], |r| r.get(0))
            .unwrap();
        assert!(body.contains(&format!("ended run ({status}) without replying to message #{brief}")), "{body}");
        if asks {
            let asked = team.i64("SELECT id FROM message WHERE body = 'run the tests' AND needs_reply = ?1", 1);
            assert_eq!(team.notices(asked), 1);
        }
        assert_eq!(team.lead_runs(), ["failed", "done"]);
        assert_eq!(team.run_status(member), "done");
        team.idle().await;
        assert_eq!(team.all_notices(), if asks { 2 } else { 1 });
        assert_eq!(team.lead_runs().len(), 2);
    }
}

#[derive(Clone, Copy, Debug)]
enum Outage {
    MembersFirst,
    LeadFirst,
    Stopped,
}

#[tokio::test]
async fn team_that_fails_or_stops_wakes_nobody_and_the_next_lead_turn_adopts_each_notice_once() {
    for outage in [Outage::MembersFirst, Outage::LeadFirst, Outage::Stopped] {
        let dir = tempfile::tempdir().unwrap();
        let (down, gate) = watch::channel(false);
        let (blocked, blocked_count) = watch::channel(0_u8);
        let blocked = Arc::new(blocked);
        let step: Step = Box::new(move |last| {
            let (mut gate, blocked) = (gate.clone(), blocked.clone());
            Box::pin(async move {
                let stall = move || async move {
                    blocked.send_modify(|count| *count += 1);
                    std::future::pending::<ModelTurn>().await
                };
                match (result(&last), outage) {
                    (("l-start", _), Outage::MembersFirst) => {
                        let _ = gate.wait_for(|down| *down).await;
                        unavailable()
                    }
                    (("l-start", _), Outage::LeadFirst) => unavailable(),
                    (("l-start", _), Outage::Stopped) => stall().await,
                    (("", _), _) if user(&last) == "lead" => call(
                        "l-start",
                        "start_member",
                        json!({ "members": [
                            { "name": "linter", "brief": "lint the code" },
                            { "name": "writer", "brief": "write the notes" }
                        ] }),
                    ),
                    (("", _), _) if user(&last).ends_with("lint the code") || user(&last).ends_with("write the notes") => {
                        match outage {
                            Outage::MembersFirst => unavailable(),
                            Outage::LeadFirst => {
                                let _ = gate.wait_for(|down| *down).await;
                                unavailable()
                            }
                            Outage::Stopped => stall().await,
                        }
                    }
                    (("", _), _) if user(&last).contains("without replying to message") => text("caught up"),
                    (("", _), _) if user(&last) == "status?" => text("idle"),
                    _ => text("unexpected"),
                }
            })
        });
        let mut team = team(dir.path(), step).await;
        match outage {
            Outage::MembersFirst => {
                assert_eq!(team.member_closes(2).await, ["failed", "failed"]);
                down.send_replace(true);
                assert_eq!(ended_after(&mut team.events, "l-start").await, RunPhase::Failed);
            }
            Outage::LeadFirst => {
                assert_eq!(ended_after(&mut team.events, "l-start").await, RunPhase::Failed);
                down.send_replace(true);
                assert_eq!(team.member_closes(2).await, ["failed", "failed"]);
            }
            Outage::Stopped => {
                let _ = blocked_count.clone().wait_for(|count| *count == 3).await;
                let mut stmt = team
                    .conn
                    .prepare("SELECT s.uid, r.id, r.epoch FROM run r JOIN session s ON s.id = r.session_id WHERE r.status = 'running'")
                    .unwrap();
                let targets = stmt
                    .query_map([], |row| Ok(StopTarget { session: row.get(0)?, run: row.get(1)?, epoch: row.get(2)? }))
                    .unwrap()
                    .collect::<rusqlite::Result<Vec<_>>>()
                    .unwrap();
                drop(stmt);
                assert_eq!(targets.len(), 3);
                team.kernel.dispatch(KernelCommand::StopMembers { team: 1, targets }).await.unwrap();
                assert_eq!(team.member_closes(2).await, ["aborted", "aborted"]);
                assert_eq!(ended_after(&mut team.events, "l-start").await, RunPhase::Aborted);
            }
        }
        team.idle().await;
        assert_eq!(team.all_notices(), 0, "{outage:?}");
        assert_eq!(team.lead_runs().len(), 1, "{outage:?}");

        team.post("p-check", "check in").await;
        // The wake adopts both notices as inputs of the turn it opens, so no notice is left
        // `delivered` once the turn exists.
        assert_eq!(notices_before_running(&mut team.events).await, 2, "{outage:?}");
        assert_eq!(ended_after(&mut team.events, "caught up").await, RunPhase::Done);
        team.idle().await;
        let briefs = [team.member("linter").0, team.member("writer").0].map(|member| team.brief(member));
        assert_eq!(briefs.map(|brief| team.notices(brief)), [1, 1], "{outage:?}");
        let adopted = team.i64(
            "SELECT COUNT(*) FROM delivery d JOIN message m ON m.id = d.message_id
             WHERE m.sender_scope = 'system' AND d.status = 'picked_up' AND d.recipient = (SELECT lead_session_id FROM team WHERE id = ?1)",
            1,
        );
        assert_eq!(adopted, 2, "{outage:?}");
        // The turn the post opened reads both notices before its first model step.
        let requests = team.model.requests.lock().unwrap();
        let first = requests
            .iter()
            .find(|request| user(&request.messages.last().cloned()).contains("without replying"))
            .unwrap();
        let seen = first
            .messages
            .iter()
            .filter(|message| matches!(message, Message::User { text, .. } if text.contains("without replying to message")))
            .count();
        assert_eq!(seen, 2, "{outage:?}");
        drop(requests);

        team.post("p-status", "status?").await;
        assert_eq!(ended_after(&mut team.events, "idle").await, RunPhase::Done);
        team.idle().await;
        assert_eq!(team.all_notices(), 2, "{outage:?}");
        assert_eq!(team.lead_runs().len(), 3, "{outage:?}");
    }
}

#[tokio::test]
async fn running_lead_gets_no_notice_until_it_waits() {
    let dir = tempfile::tempdir().unwrap();
    let release = Arc::new(Notify::new());
    let held = release.clone();
    let step: Step = Box::new(move |last| {
        let held = held.clone();
        Box::pin(async move {
            match result(&last) {
                ("l-start", content) => {
                    held.notified().await;
                    call("l-wait", "wait_for", json!({ "message": briefed(content) }))
                }
                ("", _) if user(&last) == "lead" => start("tester", "check the build"),
                ("", _) if user(&last).ends_with("check the build") => text("on it"),
                ("", _) if user(&last).contains("without replying to message") => text("finished"),
                _ => text("unexpected"),
            }
        })
    });
    let mut team = team(dir.path(), step).await;
    assert_eq!(team.member_closes(1).await, ["done"]);
    let (member, _) = team.member("tester");
    let brief = team.brief(member);
    assert_eq!(team.notices(brief), 0);
    assert_eq!(team.lead_runs(), ["running"]);

    release.notify_one();
    assert_eq!(ended_after(&mut team.events, "finished").await, RunPhase::Done);
    assert_eq!(team.notices(brief), 1);
    assert_eq!(team.lead_runs(), ["done"]);
    // No lead request carries the notice ahead of the wait that asked for it.
    let requests = team.model.requests.lock().unwrap();
    assert!(requests.iter().any(|request| result(&request.messages.last().cloned()).0 == "l-start"));
    for request in requests.iter() {
        let at = |found: &dyn Fn(&Message) -> bool| request.messages.iter().position(found);
        let notice = at(&|m| matches!(m, Message::User { text, .. } if text.contains("without replying")));
        let waited = at(&|m| matches!(m, Message::ToolResult { call_id, .. } if call_id == "l-wait"));
        assert!(notice.is_none() || waited.is_some_and(|w| Some(w) < notice), "{:?}", request.messages);
    }
}

#[tokio::test]
async fn lead_run_that_ends_cleanly_without_waiting_gets_no_notice() {
    for asks in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let (down, lead_down) = watch::channel(false);
        let step: Step = Box::new(move |last| {
            let mut lead_down = lead_down.clone();
            Box::pin(async move {
                match result(&last) {
                    ("l-start", _) if asks => ask("tester", "run the tests"),
                    ("l-start" | "l-ask", _) => text("delegated"),
                    ("", _) if user(&last) == "lead" => start("tester", "check the build"),
                    ("", _)
                        if user(&last).ends_with("check the build")
                            || user(&last).ends_with("run the tests") =>
                    {
                        lead_down.wait_for(|down| *down).await.unwrap();
                        text("on it")
                    }
                    _ => text("unexpected"),
                }
            })
        });
        let mut team = team(dir.path(), step).await;
        assert_eq!(ended_after(&mut team.events, "l-start").await, RunPhase::Done);
        down.send_replace(true);
        assert_eq!(team.member_closes(1).await, ["done"]);
        team.idle().await;
        assert_eq!(team.all_notices(), 0, "asks={asks}");
        assert_eq!(team.lead_runs(), ["done"], "asks={asks}");
    }
}

#[tokio::test]
async fn lead_working_in_a_later_turn_adopts_the_notice_of_its_failed_run() {
    let dir = tempfile::tempdir().unwrap();
    let (release_member, member_gate) = watch::channel(false);
    let (entered, resumed) = watch::channel(false);
    let entered = Arc::new(entered);
    let hold = Arc::new(Notify::new());
    let held = hold.clone();
    let step: Step = Box::new(move |last| {
        let (mut member_gate, entered, held) = (member_gate.clone(), entered.clone(), held.clone());
        Box::pin(async move {
            match result(&last) {
                ("l-start", _) => unavailable(),
                ("", _) if user(&last) == "lead" => start("tester", "check the build"),
                ("", _) if user(&last).ends_with("check the build") => {
                    let _ = member_gate.wait_for(|open| *open).await;
                    text("on it")
                }
                ("", _) if user(&last) == "resume" => {
                    entered.send_replace(true);
                    held.notified().await;
                    text("resumed")
                }
                ("", _) if user(&last).contains("without replying to message") => text("finished"),
                _ => text("unexpected"),
            }
        })
    });
    let mut team = team(dir.path(), step).await;
    assert_eq!(ended_after(&mut team.events, "l-start").await, RunPhase::Failed);
    team.post("p-resume", "resume").await;
    let _ = resumed.clone().wait_for(|entered| *entered).await;
    release_member.send_replace(true);
    assert_eq!(team.member_closes(1).await, ["done"]);
    let (member, _) = team.member("tester");
    let brief = team.brief(member);
    // The member finished while the lead works in its next turn, so the notice waits for it.
    assert_eq!(team.notices(brief), 1);
    assert_eq!(team.lead_runs(), ["failed", "running"]);

    hold.notify_one();
    assert_eq!(ended_after(&mut team.events, "finished").await, RunPhase::Done);
    assert_eq!(team.lead_runs(), ["failed", "done"]);
    assert_eq!(team.notices(brief), 1);
    team.idle().await;
    assert_eq!(team.count("SELECT COUNT(*) FROM delivery WHERE status = 'delivered'"), 0);
}

/// The input of a turn that the exit of the fixture job opens.
const WAKE: &str = "Background job job_fixture (fixture) exited 0.";

#[tokio::test]
async fn job_wake_of_a_lead_whose_run_failed_before_waiting_adopts_each_notice_once() {
    let dir = tempfile::tempdir().unwrap();
    let step: Step = Box::new(move |last| {
        Box::pin(async move {
            match result(&last) {
                ("l-start", _) => unavailable(),
                ("", _) if user(&last) == "lead" => call(
                    "l-start",
                    "start_member",
                    json!({ "members": [
                        { "name": "linter", "brief": "lint the code" },
                        { "name": "writer", "brief": "write the notes" }
                    ] }),
                ),
                ("", _) if user(&last).ends_with("lint the code") || user(&last).ends_with("write the notes") => {
                    unavailable()
                }
                ("", _) if user(&last).contains("without replying to message") => text("caught up"),
                ("", _) if user(&last) == WAKE => text("job seen"),
                _ => text("unexpected"),
            }
        })
    });
    let mut team = team(dir.path(), step).await;
    assert_eq!(ended_after(&mut team.events, "l-start").await, RunPhase::Failed);
    team.idle().await;
    let members = [team.member("linter").0, team.member("writer").0];
    assert_eq!(members.map(|member| team.run_status(member)), ["failed", "failed"].map(String::from));
    // Both runs stopped while the lead had no wait, so nothing reported them yet.
    assert_eq!(team.all_notices(), 0);
    assert_eq!(team.lead_runs(), ["failed"]);

    let start = team.i64("SELECT id FROM node WHERE kind = 'tool_call' AND call_id = 'l-start' AND session_id = ?1",
        team.i64("SELECT lead_session_id FROM team WHERE id = ?1", 1));
    let briefs = members.map(|member| team.brief(member));
    assert_ne!(briefs[0], briefs[1]);
    let lead = team.i64("SELECT lead_session_id FROM team WHERE id = ?1", 1);
    let adopted = |team: &Team, status: &str| {
        team.conn
            .query_row(
                "SELECT COUNT(*) FROM delivery d JOIN message m ON m.id = d.message_id
                 WHERE m.sender_scope = 'system' AND d.recipient = ?1 AND d.status = ?2",
                params![lead, status],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
    };
    team.kernel.queue_job_wake(&team.lead, start);
    team.kernel.drain_pending_job_wake(&team.lead);
    // The transaction that opens the wake turn commits both notices and adopts them, before
    // the turn runs a single step.
    assert_eq!(briefs.map(|brief| team.notices(brief)), [1, 1]);
    assert_eq!((adopted(&team, "picked_up"), adopted(&team, "delivered")), (2, 0));
    assert_eq!(ended_after(&mut team.events, WAKE).await, RunPhase::Done);
    team.idle().await;
    assert_eq!(briefs.map(|brief| team.notices(brief)), [1, 1]);
    assert_eq!((adopted(&team, "picked_up"), adopted(&team, "delivered")), (2, 0));
    // The first request of the wake turn already holds the job input and both notices.
    {
        let requests = team.model.requests.lock().unwrap();
        let first = requests
            .iter()
            .find(|request| request.messages.iter().any(|m| matches!(m, Message::User { text, .. } if text == WAKE)))
            .unwrap();
        let seen = first
            .messages
            .iter()
            .filter(|message| matches!(message, Message::User { text, .. } if text.contains("without replying to message")))
            .count();
        assert_eq!(seen, 2);
    }
    // The wake reaches only the lead: each member keeps its one failed run.
    let runs = |team: &Team| members.map(|member| team.i64("SELECT COUNT(*) FROM run WHERE session_id = ?1", member));
    assert_eq!(runs(&team), [1, 1]);
    assert_eq!(team.lead_runs(), ["failed", "done"]);

    // A second wake finds every request answered and adds no notice.
    team.kernel.queue_job_wake(&team.lead, start);
    team.kernel.drain_pending_job_wake(&team.lead);
    assert_eq!(ended_after(&mut team.events, WAKE).await, RunPhase::Done);
    team.idle().await;
    assert_eq!(team.all_notices(), 2);
    assert_eq!(runs(&team), [1, 1]);
    assert_eq!(team.lead_runs(), ["failed", "done", "done"]);
}

/// Adds a team whose lead sent `tester` a request from a run that failed before it waited, and
/// whose `tester` then failed too. Returns `(lead, tester)`.
fn unanswered_request(tx: &rusqlite::Transaction<'_>) -> Result<(i64, i64), KernelError> {
    let n: i64 = tx.query_row("SELECT COUNT(*) FROM session", [], |row| row.get(0))?;
    let session = |name: &str| -> Result<i64, KernelError> {
        tx.execute(
            "INSERT INTO session (uid, workspace_root, title, created_ms) VALUES (?1, '/w', ?2, 0)",
            params![format!("{name}-{n}"), name],
        )?;
        let id = tx.last_insert_rowid();
        tx.execute("INSERT INTO branch (session_id, id, name, updated_ms) VALUES (?1, 'main', 'main', 0)", [id])?;
        Ok(id)
    };
    let node = |session: i64, kind: &str| -> Result<i64, KernelError> {
        tx.execute("INSERT INTO node (session_id, kind, created_ms) VALUES (?1, ?2, 0)", params![session, kind])?;
        Ok(tx.last_insert_rowid())
    };
    let run = |session: i64, tail: Option<i64>| -> Result<i64, KernelError> {
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
             VALUES (?1, 'main', 'gone', 1, ?2, 'failed', 0, ?3)",
            params![session, tail, db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok(tx.last_insert_rowid())
    };
    let (lead, tester) = (session("lead")?, session("tester")?);
    tx.execute("INSERT INTO team (lead_session_id, preset, budget) VALUES (?1, 'workspace_write', '{}')", [lead])?;
    let team = tx.last_insert_rowid();
    let started = node(lead, "tool_call")?;
    tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, ?2)", [lead, team])?;
    tx.execute(
        "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, ?2, ?3, ?4)",
        [tester, team, lead, started],
    )?;
    let sent = node(lead, "tool_call")?;
    let failed = run(lead, Some(sent))?;
    tx.execute(
        "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (?1, ?2, 'plugin', 'done', ?3)",
        params![sent, failed, db::WRITE_LOCK_PROTOCOL],
    )?;
    tx.execute(
        "INSERT INTO message (sender_scope, op, body, target, needs_reply, source_node, created_ms)
         VALUES ('call', ?1, 'run the tests', 'tester', 1, ?2, 0)",
        params![format!("ask-{n}"), sent],
    )?;
    let request = tx.last_insert_rowid();
    let adopted = node(tester, "inject")?;
    tx.execute(
        "INSERT INTO delivery (message_id, recipient, status, adopted_node) VALUES (?1, ?2, 'picked_up', ?3)",
        [request, tester, adopted],
    )?;
    run(tester, Some(adopted))?;
    Ok((lead, tester))
}

/// A model that is never asked.
struct Idle;

impl Model for Idle {
    fn family(&self) -> &str {
        "idle"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async { Ok(ModelTurn::default()) })
    }
}

/// What one call of `acknowledge_closed_recipients` did: its query plan, the full scan steps
/// and virtual machine steps of its query, and the notices it committed.
#[derive(Debug, PartialEq)]
struct AckCost {
    plan: Vec<String>,
    full_scan_steps: i32,
    vm_steps: i32,
    notices: i64,
}

#[tokio::test]
async fn closed_recipient_check_reads_no_unrelated_team_history() {
    use rusqlite::StatementStatus::{FullscanStep, VmStep};
    let measure = |others: usize| {
        let dir = tempfile::tempdir().unwrap();
        let kernel = builtin::start_kernel(dir.path().join("data"), Arc::new(Idle), PermissionMode::Ask, None).unwrap();
        kernel
            .write(|tx| {
                for _ in 0..others {
                    unanswered_request(tx)?;
                }
                let (lead, tester) = unanswered_request(tx)?;
                let mut costs = Vec::new();
                // A stopped recipient with a failed run reports nothing yet. The sweep of the
                // woken lead then reports it.
                for (waiter, recipient, mode) in [
                    (None, Some(tester), mail::AckMode::Closed),
                    (Some(lead), None, mail::AckMode::Sweep),
                ] {
                    let sql = mail::ack_sql(waiter.is_some());
                    let args = params![waiter, recipient, matches!(mode, mail::AckMode::Sweep)];
                    let mut explain = tx.prepare(&format!("EXPLAIN QUERY PLAN {sql}"))?;
                    let plan = explain
                        .query_map(args, |row| row.get::<_, String>(3))?
                        .collect::<rusqlite::Result<Vec<_>>>()?;
                    drop(explain);
                    {
                        let stmt = tx.prepare_cached(&sql)?;
                        stmt.reset_status(FullscanStep);
                        stmt.reset_status(VmStep);
                    }
                    let before: i64 = tx.query_row("SELECT COUNT(*) FROM message WHERE sender_scope = 'system'", [], |r| r.get(0))?;
                    mail::acknowledge_closed_recipients(None, tx, waiter, recipient, mode, &mut Vec::new())?;
                    let after: i64 = tx.query_row("SELECT COUNT(*) FROM message WHERE sender_scope = 'system'", [], |r| r.get(0))?;
                    let stmt = tx.prepare_cached(&sql)?;
                    costs.push(AckCost {
                        plan,
                        full_scan_steps: stmt.get_status(FullscanStep),
                        vm_steps: stmt.get_status(VmStep),
                        notices: after - before,
                    });
                }
                Ok(costs)
            })
            .unwrap()
    };
    let (small, large) = (measure(20), measure(100));
    eprintln!("{small:#?}\n{large:#?}");
    for cost in &small {
        for line in &cost.plan {
            assert!(!line.starts_with("SCAN") || line == "SCAN pair", "{line}\n{:#?}", cost.plan);
        }
        assert_eq!(cost.full_scan_steps, 0, "{cost:#?}");
        assert!(cost.vm_steps > 0, "{cost:#?}");
    }
    assert_eq!(small.iter().map(|cost| cost.notices).collect::<Vec<_>>(), [0, 1]);
    // Five times more teams change nothing the query reads.
    assert_eq!(small, large);
}
