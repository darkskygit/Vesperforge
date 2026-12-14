use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::{Connection, params};
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{Node, NodeKind, OpId, SessionAddr};

use super::mail::post_in_tx;
use crate::builtin::team::SendArgs;
use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use crate::kernel::{Cursor, EventStream, HostInjection, db};

/// Answers a prompt `<name>` with the `send` calls planned for it once `open` turns true, and
/// ends the turn after the results. It records the tools each prompt could see.
struct Script {
    open: watch::Receiver<bool>,
    plans: Mutex<HashMap<String, Vec<Value>>>,
    seen: Mutex<HashMap<String, Vec<String>>>,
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
            // The last request of a run wins, so a session that joined a team during its run
            // shows the tools of a member.
            if let Some(Message::User { text, .. }) = request
                .messages
                .iter()
                .find(|message| matches!(message, Message::User { .. }))
            {
                self.seen.lock().unwrap().insert(
                    text.clone(),
                    request.tools.iter().map(|tool| tool.name.clone()).collect(),
                );
            }
            let Some(Message::User { text, .. }) = request.messages.last() else {
                return Ok(ModelTurn {
                    text: "done".to_owned(),
                    ..ModelTurn::default()
                });
            };
            let name = text.clone();
            let mut open = self.open.clone();
            let _ = open.wait_for(|open| *open).await;
            let plan = self.plans.lock().unwrap().remove(&name).unwrap_or_default();
            Ok(ModelTurn {
                tool_calls: plan
                    .into_iter()
                    .enumerate()
                    .map(|(index, args)| ToolCallReq {
                        call_id: format!("{name}-{index}"),
                        name: "send".to_owned(),
                        args,
                        thought: None,
                    })
                    .collect(),
                ..ModelTurn::default()
            })
        })
    }
}

async fn until_ended(events: &mut EventStream) -> RunPhase {
    loop {
        let env = tokio::time::timeout(Duration::from_secs(30), events.next())
            .await
            .expect("the run did not end within 30 s")
            .expect("the event stream closed");
        if let ServerEvent::RunState { phase, .. } = env.ev
            && phase != RunPhase::Running
        {
            return phase;
        }
    }
}

fn id_of(conn: &Connection, addr: &SessionAddr) -> i64 {
    super::super::tree::session(conn, &addr.session).unwrap().id
}

/// The call node and the receipt `(body, is_error)` of call `<name>-<index>`.
fn call(nodes: &[Node], name: &str, index: usize) -> (i64, String, bool) {
    let id = format!("{name}-{index}");
    let find = |kind| {
        nodes
            .iter()
            .find(|node| node.kind == kind && node.call_id.as_deref() == Some(id.as_str()))
    };
    let call = find(NodeKind::ToolCall).unwrap_or_else(|| panic!("no call {id}"));
    let result = find(NodeKind::ToolResult).unwrap_or_else(|| panic!("no result {id}"));
    let error = result
        .meta
        .as_ref()
        .is_some_and(|meta| meta["is_error"] == true);
    (call.id, result.body.clone(), error)
}

/// The post a call node made, as `(body, target, needs_reply, deliveries)`.
fn post(conn: &Connection, call: i64) -> Option<(String, String, bool, Vec<(i64, String)>)> {
    let (id, body, target, needs_reply): (i64, String, String, bool) = conn
        .query_row(
            "SELECT id, body, target, needs_reply FROM message
             WHERE source_node = ?1 AND sender_scope = 'call' AND op = ?2",
            params![call, call.to_string()],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .ok()?;
    let mut stmt = conn
        .prepare("SELECT recipient, status FROM delivery WHERE message_id = ?1 ORDER BY recipient")
        .unwrap();
    let deliveries = stmt
        .query_map([id], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    Some((body, target, needs_reply, deliveries))
}

fn exec_state(conn: &Connection, call: i64) -> String {
    conn.query_row(
        "SELECT class || ':' || state FROM exec WHERE call_node_id = ?1",
        [call],
        |row| row.get(0),
    )
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn send_receipt_and_delivery_are_atomic() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (open, gate) = watch::channel(false);
    let script = Arc::new(Script {
        open: gate,
        plans: Mutex::new(HashMap::new()),
        seen: Mutex::new(HashMap::new()),
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        script.clone(),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let mut sessions = HashMap::new();
    for name in ["lead", "alice", "bob", "carol", "fine", "doomed"] {
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        sessions.insert(name, addr);
    }
    let mut events = HashMap::new();
    for name in ["lead", "fine", "doomed"] {
        let addr = &sessions[name];
        events.insert(name, kernel.subscribe(addr, Cursor::Live).unwrap());
        kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId(format!("{name}-prompt")),
                content: vec![ContentPart::Text {
                    text: name.to_owned(),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
    }

    // `lead` leads alice, bob and carol, who never ran. Bob's session is archived and carol
    // left. `doomed` leads a team of its own, and its receipt cannot be written.
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let ids: HashMap<&str, i64> = sessions
        .iter()
        .map(|(name, addr)| (*name, id_of(&conn, addr)))
        .collect();
    db::write_tx(&mut conn, |tx| {
        let source: i64 = tx.query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1",
            [ids["lead"]],
            |row| row.get(0),
        )?;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}'),
                (2, ?2, 'workspace_write', '{}')",
            params![ids["lead"], ids["doomed"]],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1), (?2, 2)",
            params![ids["lead"], ids["doomed"]],
        )?;
        for (name, status) in [("alice", "active"), ("bob", "active"), ("carol", "exited")] {
            tx.execute(
                "INSERT INTO member (session_id, team_id, started_by, source_node, status)
                 VALUES (?1, 1, ?2, ?3, ?4)",
                params![ids[name], ids["lead"], source, status],
            )?;
        }
        tx.execute(
            "UPDATE session SET archived = 1 WHERE id = ?1",
            [ids["bob"]],
        )?;
        tx.execute_batch(
            "CREATE TRIGGER doomed_receipt BEFORE INSERT ON node
             WHEN NEW.kind = 'tool_result' AND NEW.call_id = 'doomed-0'
             BEGIN SELECT RAISE(ABORT, 'the receipt cannot be written'); END;",
        )?;
        Ok(())
    })
    .unwrap();
    let uid = |name: &str| sessions[name].session.clone();
    let plans = HashMap::from([
        (
            "lead".to_owned(),
            vec![
                json!({ "to": "everyone", "body": "plan" }),
                json!({ "to": uid("alice"), "body": "ping", "needs_reply": true }),
                json!({ "to": "user", "body": "status" }),
                json!({ "to": uid("carol"), "body": "late" }),
                json!({ "to": uid("bob"), "body": "late" }),
                json!({ "to": uid("lead"), "body": "self" }),
                json!({ "to": "lead", "body": "self" }),
                json!({ "to": uid("fine"), "body": "outside" }),
                json!({ "to": uid("alice"), "body": "answer", "reply_to": 999_999 }),
            ],
        ),
        (
            "fine".to_owned(),
            vec![json!({ "to": "user", "body": "hi" })],
        ),
        (
            "doomed".to_owned(),
            vec![json!({ "to": "user", "body": "lost" })],
        ),
    ]);
    *script.plans.lock().unwrap() = plans;
    let mut alice = kernel.subscribe(&sessions["alice"], Cursor::Live).unwrap();
    open.send_replace(true);
    let mut ended = HashMap::new();
    for (name, stream) in &mut events {
        ended.insert(*name, until_ended(stream).await);
    }
    // The first post wakes alice, and she adopts both of hers before her last run ends.
    loop {
        assert_eq!(until_ended(&mut alice).await, RunPhase::Done);
        let busy: bool = conn
            .query_row(
                "SELECT EXISTS (SELECT 1 FROM delivery WHERE recipient = ?1 AND status = 'delivered')
                 OR EXISTS (SELECT 1 FROM run WHERE session_id = ?1 AND status IN ('running', 'parked'))",
                [ids["alice"]],
                |row| row.get(0),
            )
            .unwrap();
        if !busy {
            break;
        }
    }
    assert_eq!(ended["lead"], RunPhase::Done);
    assert_eq!(ended["fine"], RunPhase::Done);
    assert_eq!(ended["doomed"], RunPhase::Failed);

    // Only a member sees the tool, and only a member can use it.
    let seen = script.seen.lock().unwrap().clone();
    assert!(seen["lead"].iter().any(|tool| tool == "send"), "{seen:?}");
    assert!(!seen["fine"].iter().any(|tool| tool == "send"), "{seen:?}");
    let fine = kernel.snapshot(&sessions["fine"]).unwrap().nodes;
    let (fine_call, body, error) = call(&fine, "fine", 0);
    assert!(
        error && body.contains("only a team member can send"),
        "{body}"
    );
    assert_eq!(post(&conn, fine_call), None);

    // Each post, its deliveries and its receipt landed together. The roster of `everyone` was
    // fixed at the send: alice only, since bob is archived and carol left.
    let lead = kernel.snapshot(&sessions["lead"]).unwrap().nodes;
    let receipt = |index| call(&lead, "lead", index);
    let adopted = |name: &str| (ids[name], "picked_up".to_owned());
    let refused = |name: &str| (ids[name], "refused".to_owned());
    let expected = [
        ("plan", "everyone".to_owned(), false, vec![adopted("alice")]),
        ("ping", uid("alice"), true, vec![adopted("alice")]),
        ("status", "user".to_owned(), false, vec![]),
        ("late", uid("carol"), false, vec![refused("carol")]),
        ("late", uid("bob"), false, vec![refused("bob")]),
    ];
    for (index, (body, target, needs_reply, deliveries)) in expected.into_iter().enumerate() {
        let (node, receipt, error) = receipt(index);
        assert_eq!(
            post(&conn, node),
            Some((body.to_owned(), target, needs_reply, deliveries.clone())),
            "lead-{index}"
        );
        let shown: Value = serde_json::from_str(&receipt).unwrap();
        let refused_only = !deliveries.is_empty() && deliveries.iter().all(|(_, s)| s == "refused");
        assert_eq!(error, refused_only, "lead-{index}: {receipt}");
        assert_eq!(
            exec_state(&conn, node),
            if refused_only {
                "plugin:failed"
            } else {
                "plugin:done"
            }
        );
        if index == 3 {
            assert_eq!(shown["deliveries"][0]["reason"], "the member left the team");
        }
        if index == 2 {
            assert_eq!(shown["status"], "delivered");
        }
    }
    // A post that cannot go out shows an error and writes nothing.
    for (index, reason) in [
        (5, "cannot send to itself"),
        (6, "cannot send to itself"),
        (7, "is not a member of this team"),
        (8, "no message 999999 to reply to"),
    ] {
        let (node, receipt, error) = receipt(index);
        assert!(error && receipt.contains(reason), "lead-{index}: {receipt}");
        assert_eq!(post(&conn, node), None, "lead-{index}");
        assert_eq!(exec_state(&conn, node), "plugin:failed");
    }

    // The team counts its posts, and each recipient's log carries the post it received.
    let seq = |conn: &Connection, team: i64| -> i64 {
        conn.query_row("SELECT seq FROM team WHERE id = ?1", [team], |row| {
            row.get(0)
        })
        .unwrap()
    };
    // Five posts, alice adopting two of them, and two or three closed runs.
    let closed_runs: i64 = conn
        .query_row(
            "SELECT count(*) FROM run WHERE session_id IN (?1, ?2) AND status = 'done'",
            [ids["lead"], ids["alice"]],
            |row| row.get(0),
        )
        .unwrap();
    assert!(
        closed_runs == 2 || closed_runs == 3,
        "closed_runs={closed_runs}"
    );
    let expected_seq = 5 + 2 + closed_runs;
    assert_eq!(seq(&conn, 1), expected_seq);
    let mail = |name: &str| -> Vec<i64> {
        let mut stmt = conn
            .prepare(
                "SELECT json_extract(payload_json, '$.ev.value.seq') FROM change_log
                 WHERE session_id = ?1 AND json_extract(payload_json, '$.ev.scope') = 'team_mail'
                 ORDER BY seq",
            )
            .unwrap();
        stmt.query_map([ids[name]], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    let alice = mail("alice");
    assert_eq!(alice.len(), 4, "{alice:?}");
    assert!(alice.iter().all(|seq| (1..=expected_seq).contains(seq)));
    assert!(alice.windows(2).all(|pair| pair[0] < pair[1]), "{alice:?}");
    assert!(mail("bob").is_empty() && mail("carol").is_empty());

    // A receipt that fails to commit takes its post with it.
    let doomed = kernel.snapshot(&sessions["doomed"]).unwrap().nodes;
    assert!(
        !doomed.iter().any(|node| node.kind == NodeKind::ToolResult),
        "{doomed:?}"
    );
    let lost: i64 = conn
        .query_row(
            "SELECT count(*) FROM message WHERE body = 'lost'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    // The rolled-back receipt left no message and no team_mail event; team 2's only seq is the
    // closed failed run.
    assert_eq!((lost, mail("doomed").len(), seq(&conn, 2)), (0, 0, 1));

    // A replay of a committed call returns its first receipt and writes nothing more. Another
    // payload under the same call fails.
    let (node, first, _) = receipt(1);
    let count = |conn: &Connection| -> (i64, i64) {
        conn.query_row(
            "SELECT (SELECT count(*) FROM message), (SELECT count(*) FROM delivery)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap()
    };
    let before = (count(&conn), seq(&conn, 1));
    let args = |body: &str| SendArgs {
        to: uid("alice"),
        body: body.to_owned(),
        reply_to: None,
        needs_reply: true,
        details: Default::default(),
    };
    let (again, changed) = db::write_tx(&mut conn, |tx| {
        let mut envs = Vec::new();
        let again = post_in_tx(tx, ids["lead"], node, None, &args("ping"), &mut envs)?;
        let changed = post_in_tx(tx, ids["lead"], node, None, &args("pong"), &mut envs)?;
        assert!(envs.is_empty());
        Ok((again, changed))
    })
    .unwrap();
    assert_eq!((again.content, again.is_error), (first, false));
    assert!(changed.is_error && changed.content.contains("already sent a different message"));
    assert_eq!((count(&conn), seq(&conn, 1)), before);
    // A call of another session can never post as this one.
    let err = db::write_tx(&mut conn, |tx| {
        post_in_tx(tx, ids["alice"], node, None, &args("ping"), &mut Vec::new())
    })
    .unwrap_err();
    assert!(
        err.to_string().contains("not in the sending session"),
        "{err}"
    );
}
