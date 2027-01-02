use std::path::Path;
use std::sync::{Arc, Mutex};

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{Node, NodeKind, OpId, SessionAddr};

use super::start_members_in_tx;
use crate::builtin::team::{StartArgs, StartRequest};
use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use crate::kernel::{Cursor, EventStream, HostInjection, SessionKernel, db};

/// The lead starts `tester` once its gate opens. The member answers its brief with text, or,
/// when `asks`, asks the lead for a hint and waits for the reply.
struct Script {
    open: watch::Receiver<bool>,
    hint_released: watch::Receiver<bool>,
    asks: bool,
    /// The tools each request offered, by the last input it answered.
    tools: Mutex<Vec<(String, Vec<String>)>>,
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

impl Model for Script {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let tools = request.tools.iter().map(|tool| tool.name.clone()).collect();
            let last = request.messages.last();
            let input = match last {
                Some(Message::User { text, .. }) => text.clone(),
                Some(Message::ToolResult { content, .. }) => content.clone(),
                _ => String::new(),
            };
            self.tools.lock().unwrap().push((input.clone(), tools));
            Ok(match last {
                Some(Message::User { text: input, .. }) if input == "lead" => {
                    let _ = self.open.clone().wait_for(|open| *open).await;
                    call(
                        "start",
                        "start_member",
                        json!({ "name": "tester", "brief": "check the build" }),
                    )
                }
                Some(Message::User { text: input, .. }) if input.ends_with("check the build") => {
                    if self.asks {
                        call(
                            "ask",
                            "send",
                            json!({ "to": "lead", "body": "need a hint", "needs_reply": true }),
                        )
                    } else {
                        text("on it")
                    }
                }
                Some(Message::User { text: input, .. }) if input.ends_with("need a hint") => {
                    let _ = self.hint_released.clone().wait_for(|open| *open).await;
                    text("noted")
                }
                Some(Message::User { text: input, .. }) if input.contains("in reply to") => {
                    text("thanks")
                }
                Some(Message::ToolResult { content, .. }) if content.contains("deliveries") => {
                    let receipt: Value = serde_json::from_str(content).unwrap();
                    call("wait", "wait_for", json!({ "message": receipt["message"] }))
                }
                Some(Message::ToolResult { .. }) => text("started"),
                other => panic!("unexpected input {other:?}"),
            })
        })
    }
}

struct Team {
    kernel: SessionKernel,
    script: Arc<Script>,
    conn: Connection,
    lead: SessionAddr,
    lead_id: i64,
    release_hint: watch::Sender<bool>,
}

fn id_of(conn: &Connection, uid: &str) -> i64 {
    conn.query_row("SELECT id FROM session WHERE uid = ?1", [uid], |row| {
        row.get(0)
    })
    .unwrap()
}

async fn until_ended(events: &mut EventStream) {
    loop {
        let env = events.next().await.expect("the event stream closed");
        if let ServerEvent::RunState { phase, .. } = env.ev
            && phase != RunPhase::Running
        {
            assert_eq!(phase, RunPhase::Done);
            return;
        }
    }
}

/// A lead whose first turn starts `tester`, after which both turns end.
async fn started(dir: &Path, asks: bool) -> (Team, SessionAddr) {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (open, gate) = watch::channel(false);
    let (release_hint, hint_released) = watch::channel(false);
    let script = Arc::new(Script {
        open: gate,
        hint_released,
        asks,
        tools: Mutex::default(),
    });
    let kernel =
        builtin::start_kernel(dir.join("data"), script.clone(), PermissionMode::Ask, None).unwrap();
    let lead = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    let mut events = kernel.subscribe(&lead, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: lead.clone(),
            op: OpId("lead".into()),
            content: vec![ContentPart::Text {
                text: "lead".into(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    // The session leads a team while its first model step waits.
    let mut conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    let lead_id = id_of(&conn, &lead.session);
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1)",
            [lead_id],
        )?;
        Ok(())
    })
    .unwrap();
    open.send_replace(true);
    if asks {
        loop {
            let event = events.next().await.unwrap();
            if matches!(event.ev, ServerEvent::NodeCommitted { node, .. }
                if node.kind == NodeKind::ToolResult && node.call_id.as_deref() == Some("start"))
            {
                break;
            }
        }
    } else {
        until_ended(&mut events).await;
    }
    let uid: String = conn
        .query_row(
            "SELECT s.uid FROM member m JOIN session s ON s.id = m.session_id WHERE m.started_by = ?1",
            [lead_id],
            |row| row.get(0),
        )
        .unwrap();
    let member = SessionAddr {
        session: uid,
        branch: "main".into(),
    };
    let mut events = kernel.subscribe(&member, Cursor::After(0)).unwrap();
    until_ended(&mut events).await;
    (
        Team {
            kernel,
            script,
            conn,
            lead,
            lead_id,
            release_hint,
        },
        member,
    )
}

fn nodes(kernel: &SessionKernel, addr: &SessionAddr) -> Vec<Node> {
    kernel
        .snapshot(addr)
        .unwrap()
        .nodes
        .into_iter()
        .filter(|node| node.kind != NodeKind::Config)
        .collect()
}

#[tokio::test]
async fn start_once_with_fresh_brief() {
    let dir = tempfile::tempdir().unwrap();
    let (mut team, member) = started(dir.path(), false).await;

    // The lead's call made one member of its team, named as asked and started by that call.
    let lead_nodes = nodes(&team.kernel, &team.lead);
    let start = lead_nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolCall)
        .unwrap();
    let result = lead_nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult)
        .unwrap();
    let receipt: Value = serde_json::from_str(&result.body).unwrap();
    assert_eq!(receipt["member"], json!(member.session));
    assert_eq!(receipt["name"], "tester");
    let row: (i64, i64, String, String, String) = team
        .conn
        .query_row(
            "SELECT m.started_by, m.source_node, m.status, s.title, s.title_source
             FROM member m JOIN session s ON s.id = m.session_id WHERE s.uid = ?1",
            [&member.session],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .unwrap();
    assert_eq!(
        row,
        (
            team.lead_id,
            start.id,
            "active".into(),
            "tester".into(),
            "agent".into()
        )
    );

    // The member starts with its brief and nothing of the lead's history.
    let path = nodes(&team.kernel, &member);
    let kinds: Vec<_> = path.iter().map(|node| node.kind).collect();
    assert_eq!(kinds, [NodeKind::Inject, NodeKind::Assistant]);
    let message = receipt["message"].as_i64().unwrap();
    assert_eq!(
        path[0].body,
        format!(
            "Message #{message} from lead ({}):\ncheck the build",
            team.lead.session
        )
    );
    assert_eq!(path[1].body, "on it");
    let delivery: (String, i64) = team
        .conn
        .query_row(
            "SELECT status, adopted_node FROM delivery WHERE message_id = ?1",
            [message],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(delivery, ("picked_up".into(), path[0].id));
    let wakes: i64 = team
        .conn
        .query_row("SELECT wakes FROM team", [], |row| row.get(0))
        .unwrap();
    assert_eq!(wakes, 1, "the brief is a post of a member");

    // Only the lead sees `start_member`. Every member sees `send` and `wait_for`.
    let tools = team.script.tools.lock().unwrap().clone();
    let offered = |input: &str| {
        tools
            .iter()
            .find(|(seen, _)| seen.contains(input))
            .map(|(_, tools)| tools.clone())
            .unwrap()
    };
    for (input, starts) in [("check the build", false), ("\"name\":\"tester\"", true)] {
        let names = offered(input);
        assert_eq!(
            names.iter().any(|tool| tool == "start_member"),
            starts,
            "{names:?}"
        );
        assert!(
            names.iter().any(|tool| tool == "send") && names.iter().any(|tool| tool == "wait_for")
        );
    }

    // A replay of the call returns its first receipt and starts nobody. Other arguments under the
    // same call fail, and a member that does not lead starts nobody.
    let count = |conn: &Connection| -> i64 {
        conn.query_row("SELECT count(*) FROM session", [], |row| row.get(0))
            .unwrap()
    };
    let before = count(&team.conn);
    let args = |name: &str| {
        StartRequest::Single(StartArgs {
            name: name.into(),
            brief: "check the build".into(),
            copy: false,
            role: None,
            selection: None,
        })
    };
    let member_id = id_of(&team.conn, &member.session);
    let (lead, call) = (team.lead_id, start.id);
    let (again, changed, refused) = db::write_tx(&mut team.conn, |tx| {
        let mut envs = Vec::new();
        let (again, _) =
            start_members_in_tx(tx, lead, call, &args("tester"), &[], None, &mut envs)?;
        let (changed, _) =
            start_members_in_tx(tx, lead, call, &args("other"), &[], None, &mut envs)?;
        let (refused, _) =
            start_members_in_tx(tx, member_id, call, &args("tester"), &[], None, &mut envs)?;
        assert!(envs.is_empty());
        Ok((again, changed, refused))
    })
    .unwrap();
    assert_eq!(
        (again.content, again.is_error),
        (result.body.clone(), false)
    );
    assert!(
        changed.is_error
            && changed
                .content
                .contains("already started a different member")
    );
    assert!(refused.is_error && refused.content.contains("only the lead"));
    assert_eq!(count(&team.conn), before);
}

#[tokio::test]
async fn wait_ends_the_turn_until_a_reply() {
    let dir = tempfile::tempdir().unwrap();
    let (mut team, member) = started(dir.path(), true).await;

    // The member asked, waited and ended its turn without another model step.
    let path = nodes(&team.kernel, &member);
    let last = path.last().unwrap();
    assert_eq!(
        (last.kind, last.call_id.as_deref()),
        (NodeKind::ToolResult, Some("wait"))
    );
    let member_id = id_of(&team.conn, &member.session);
    let asked: i64 = team
        .conn
        .query_row(
            "SELECT m.id FROM message m JOIN node n ON n.id = m.source_node WHERE n.session_id = ?1",
            [member_id],
            |row| row.get(0),
        )
        .unwrap();
    let wait = |conn: &Connection| -> Option<String> {
        conn.query_row(
            "SELECT wait_for FROM member WHERE session_id = ?1",
            [member_id],
            |row| row.get(0),
        )
        .unwrap()
    };
    let waiting: Value = serde_json::from_str(&wait(&team.conn).unwrap()).unwrap();
    assert_eq!(
        waiting,
        json!({ "kind": "inbox", "target": "lead", "request_id": asked })
    );

    // The lead's reply wakes the member, which adopts it, stops waiting and answers.
    let mut events = team.kernel.subscribe(&member, Cursor::Live).unwrap();
    let lead_node = nodes(&team.kernel, &team.lead).last().unwrap().id;
    let target = member.session.clone();
    let reply = db::write_tx(&mut team.conn, |tx| {
        tx.execute(
            "INSERT INTO message (sender_scope, op, body, target, reply_to, source_node, created_ms)
             VALUES ('call', 'reply', 'try the cache', ?1, ?2, ?3, 9)",
            params![target, asked, lead_node],
        )?;
        let reply = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO delivery (message_id, recipient, status) VALUES (?1, ?2, 'delivered')",
            params![reply, member_id],
        )?;
        Ok(reply)
    })
    .unwrap();
    team.release_hint.send_replace(true);
    team.kernel.wake_team(team.lead_id);
    until_ended(&mut events).await;
    assert_eq!(wait(&team.conn), None);
    let path = nodes(&team.kernel, &member);
    assert_eq!(path.last().unwrap().body, "thanks");

    // `history` with `message` shows what the member adopted and what it sent, newest first.
    let page = team
        .kernel
        .history(
            &member.session,
            path.last().unwrap().id,
            &json!({ "kinds": ["message"] }),
        )
        .unwrap();
    let page: Value = serde_json::from_str(&page.content).unwrap();
    let shown: Vec<_> = page["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| (entry["direction"].clone(), entry["message"].clone()))
        .collect();
    let brief: i64 = team
        .conn
        .query_row(
            "SELECT m.id FROM message m JOIN member b ON b.source_node = m.source_node
             WHERE b.session_id = ?1",
            [member_id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        shown,
        [
            (json!("in"), json!(reply)),
            (json!("out"), json!(asked)),
            (json!("in"), json!(brief)),
        ]
    );
}

#[tokio::test]
async fn unrelated_member_post_waking_waiting_lead_clears_wait_for() {
    let dir = tempfile::tempdir().unwrap();
    let (mut team, member_a) = started(dir.path(), false).await;

    // Create a second member B and make Lead wait on an unanswered message to member A.
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let member_b = team
        .kernel
        .open(ws, HostInjection::default())
        .await
        .unwrap();
    let member_b_id = id_of(&team.conn, &member_b.session);
    let lead_node = nodes(&team.kernel, &team.lead).last().unwrap().id;
    let req_to_a: i64 = db::write_tx(&mut team.conn, |tx| {
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![member_b_id, team.lead_id, lead_node],
        )?;
        tx.execute(
            "INSERT INTO message (sender_scope, op, body, target, needs_reply, source_node, created_ms)
             VALUES ('call', 'req-a', 'analyze arch', ?1, 1, ?2, 10)",
            params![member_a.session, lead_node],
        )?;
        let req = tx.last_insert_rowid();
        let wait = json!({ "kind": "inbox", "target": member_a.session, "request_id": req });
        tx.execute(
            "UPDATE member SET wait_for = ?1 WHERE session_id = ?2",
            params![wait.to_string(), team.lead_id],
        )?;
        Ok(req)
    })
    .unwrap();
    let _ = req_to_a;

    // Member B sends an unrelated report (reply_to = NULL) to Lead.
    let mut lead_events = team.kernel.subscribe(&team.lead, Cursor::Live).unwrap();
    let b_node = db::write_tx(&mut team.conn, |tx| {
        tx.execute(
            "INSERT INTO node (session_id, kind, body, created_ms)
             VALUES (?1, 'tool_call', '', 11)",
            [member_b_id],
        )?;
        let src = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO message (sender_scope, op, body, target, source_node, created_ms)
             VALUES ('call', 'report-b', 'need a hint', 'lead', ?1, 12)",
            [src],
        )?;
        let msg = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO delivery (message_id, recipient, status) VALUES (?1, ?2, 'delivered')",
            params![msg, team.lead_id],
        )?;
        Ok(src)
    })
    .unwrap();
    let _ = b_node;

    // Waking Lead adopts B's post, immediately clears Lead's stale wait_for, and runs Lead.
    team.kernel.wake_team(team.lead_id);
    loop {
        let env = lead_events.next().await.unwrap();
        if matches!(
            env.ev,
            ServerEvent::RunState { phase: RunPhase::Running, .. }
        ) {
            break;
        }
    }
    let snap = team.kernel.team_snapshot(1).unwrap();
    assert!(
        snap.wait_for.is_empty(),
        "waking Lead with member B's post must clear stale wait_for while running"
    );
    let lead_view = snap.members.iter().find(|m| m.session == team.lead.session).unwrap();
    assert_eq!(lead_view.run.as_ref().map(|r| r.status.as_str()), Some("running"));

    team.release_hint.send_replace(true);
    until_ended(&mut lead_events).await;

    let lead_wait: Option<String> = team
        .conn
        .query_row(
            "SELECT wait_for FROM member WHERE session_id = ?1",
            [team.lead_id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(lead_wait, None, "Lead wait_for must remain cleared after run ends");
}
