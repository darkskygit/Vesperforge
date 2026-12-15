use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::{Connection, params};
use serde_json::json;
use tokio::sync::{Notify, watch};
use vf_harness_proto::events::{RunPhase, ServerEvent};
use vf_harness_proto::tree::{NodeKind, SessionAddr};

use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{Delta, Message, Model, ModelError, ModelRequest, ModelTurn};
use crate::kernel::{Cursor, EventStream, HostInjection, SessionKernel, db};

/// Answers every request with text once `open` turns true. It records the last input it saw.
struct Script {
    open: watch::Receiver<bool>,
    inputs: Mutex<Vec<String>>,
    asked: Notify,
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
            let input = request
                .messages
                .iter()
                .rev()
                .find_map(|message| match message {
                    Message::User { text, .. } => Some(text.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            self.inputs.lock().unwrap().push(input);
            self.asked.notify_one();
            let _ = self.open.clone().wait_for(|open| *open).await;
            Ok(ModelTurn {
                text: "noted".to_owned(),
                ..ModelTurn::default()
            })
        })
    }
}

struct Team {
    kernel: SessionKernel,
    script: Arc<Script>,
    open: watch::Sender<bool>,
    conn: Connection,
    lead: SessionAddr,
    member: SessionAddr,
    ids: (i64, i64),
    /// The call in the lead session that started the member and sends its posts.
    call: i64,
}

fn id_of(conn: &Connection, addr: &SessionAddr) -> i64 {
    conn.query_row(
        "SELECT id FROM session WHERE uid = ?1",
        [&addr.session],
        |row| row.get(0),
    )
    .unwrap()
}

/// A lead and one member that never ran, with the model closed.
async fn team(dir: &std::path::Path) -> Team {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (open, gate) = watch::channel(false);
    let script = Arc::new(Script {
        open: gate,
        inputs: Mutex::default(),
        asked: Notify::new(),
    });
    let kernel =
        builtin::start_kernel(dir.join("data"), script.clone(), PermissionMode::Ask, None).unwrap();
    let lead = kernel
        .open(workspace.clone(), HostInjection::default())
        .await
        .unwrap();
    let member = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    let mut conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    let ids = (id_of(&conn, &lead), id_of(&conn, &member));
    let call = db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO node (session_id, kind, call_id, body, meta_json, created_ms)
             VALUES (?1, 'tool_call', 'start', '', '{\"tool\":\"send\",\"args\":{}}', 1)",
            [ids.0],
        )?;
        let call = tx.last_insert_rowid();
        tx.execute(
            "UPDATE branch SET head_node_id = ?1, rev = rev + 1 WHERE session_id = ?2",
            params![call, ids.0],
        )?;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [ids.0],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1)",
            [ids.0],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![ids.1, ids.0, call],
        )?;
        Ok(call)
    })
    .unwrap();
    Team {
        kernel,
        script,
        open,
        conn,
        lead,
        member,
        ids,
        call,
    }
}

impl Team {
    /// Commits a post from the lead to the member the way `send` does, without its wake.
    fn post(&mut self, op: &str, body: &str) -> i64 {
        let (member, call) = (self.ids.1, self.call);
        let target = self.member.session.clone();
        db::write_tx(&mut self.conn, |tx| {
            tx.execute(
                "INSERT INTO message (sender_scope, op, body, target, source_node, created_ms)
                 VALUES ('call', ?1, ?2, ?3, ?4, 2)",
                params![op, body, target, call],
            )?;
            let message = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO delivery (message_id, recipient, status) VALUES (?1, ?2, 'delivered')",
                params![message, member],
            )?;
            Ok(message)
        })
        .unwrap()
    }

    /// Commits a post from the session of `source`, or from a person when it is `None`, to
    /// the session `to`, the way `send` does, without its wake.
    fn send(&mut self, source: Option<i64>, to: i64, op: &str, body: &str) -> i64 {
        let target: String = self
            .conn
            .query_row("SELECT uid FROM session WHERE id = ?1", [to], |row| {
                row.get(0)
            })
            .unwrap();
        let scope = if source.is_some() { "call" } else { "person" };
        db::write_tx(&mut self.conn, |tx| {
            tx.execute(
                "INSERT INTO message (sender_scope, op, body, target, needs_reply, source_node, created_ms)
                 VALUES (?1, ?2, ?3, ?4, 1, ?5, 2)",
                params![scope, op, body, target, source],
            )?;
            let message = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO delivery (message_id, recipient, status) VALUES (?1, ?2, 'delivered')",
                params![message, to],
            )?;
            Ok(message)
        })
        .unwrap()
    }

    fn value(&self, sql: &str) -> i64 {
        self.conn.query_row(sql, [], |row| row.get(0)).unwrap()
    }

    /// `(status, adopted node)` of each delivery to the member, in post order.
    fn deliveries(&self) -> Vec<(String, Option<i64>)> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT status, adopted_node FROM delivery WHERE recipient = ?1 ORDER BY message_id",
            )
            .unwrap();
        stmt.query_map([self.ids.1], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    }

    fn count(&self, sql: &str) -> i64 {
        self.conn
            .query_row(sql, [self.ids.1], |row| row.get(0))
            .unwrap()
    }

    fn inputs(&self) -> Vec<String> {
        self.script.inputs.lock().unwrap().clone()
    }

    /// The member's nodes after the configuration its session opened with.
    fn history(&self, kernel: &SessionKernel) -> Vec<vf_harness_proto::tree::Node> {
        history(kernel, &self.member)
    }
}

fn history(kernel: &SessionKernel, addr: &SessionAddr) -> Vec<vf_harness_proto::tree::Node> {
    let nodes = kernel.snapshot(addr).unwrap().nodes;
    nodes
        .into_iter()
        .filter(|node| node.kind != NodeKind::Config)
        .collect()
}

async fn until_done(events: &mut EventStream) {
    loop {
        let env = tokio::time::timeout(Duration::from_secs(30), events.next())
            .await
            .expect("the run did not end within 30 s")
            .expect("the event stream closed");
        if let ServerEvent::RunState { phase, .. } = env.ev
            && phase != RunPhase::Running
        {
            assert_eq!(phase, RunPhase::Done);
            return;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn crash_between_commits_adopts_once() {
    let dir = tempfile::tempdir().unwrap();
    let mut team = team(dir.path()).await;
    // The sender's process died after the post committed and before any run adopted it.
    let message = team.post("sent", "hello");
    let lead = team.ids.0;
    let call = team.call;
    db::write_tx(&mut team.conn, |tx| {
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
             VALUES (?1, 'main', 'gone', 1, ?2, 'running', 3, ?3)",
            params![lead, call, db::WRITE_LOCK_PROTOCOL],
        )?;
        Ok(())
    })
    .unwrap();
    let mut events = team.kernel.subscribe(&team.member, Cursor::Live).unwrap();
    team.open.send_replace(true);
    assert_eq!(team.kernel.recover_dead_runs().unwrap(), 1);
    until_done(&mut events).await;

    // One run adopted the post as a node that names its sender, then answered it.
    let nodes = team.history(&team.kernel);
    let adopted = &nodes[0];
    assert_eq!(adopted.kind, NodeKind::Inject);
    assert_eq!(
        adopted.body,
        format!(
            "Message #{message} from lead ({}):\nhello",
            team.lead.session
        )
    );
    assert_eq!(
        adopted.meta.as_ref().unwrap()["from"],
        json!(team.lead.session)
    );
    assert_eq!(nodes.last().unwrap().body, "noted");
    assert_eq!(
        team.deliveries(),
        [("picked_up".to_owned(), Some(adopted.id))]
    );
    let reminder = "<system-reminder>\nTeam member identity: . Your responsibilities: the scope assigned in your brief.\n</system-reminder>\n\n";
    assert_eq!(team.inputs(), [format!("{reminder}{}", adopted.body)]);

    // Waking again, recovering again or restarting adopts nothing more.
    team.kernel.wake_team(team.ids.1);
    assert_eq!(team.kernel.recover_dead_runs().unwrap(), 0);
    let restarted = builtin::start_kernel(
        dir.path().join("data"),
        team.script.clone(),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    drop(std::mem::replace(&mut team.kernel, restarted.clone()));
    restarted.wake_team(team.ids.1);
    assert_eq!(
        team.count("SELECT count(*) FROM run WHERE session_id = ?1"),
        1
    );
    assert_eq!(
        team.count("SELECT count(*) FROM node WHERE session_id = ?1 AND kind = 'inject'"),
        1
    );
    assert_eq!(team.inputs().len(), 1);
    // Nothing goes back to the sender: its session holds only the call it started with.
    let lead_nodes = history(&restarted, &team.lead);
    assert_eq!(lead_nodes.len(), 1);
    assert_eq!(lead_nodes[0].id, team.call);
}

#[tokio::test(flavor = "multi_thread")]
async fn post_during_a_run_joins_before_it_ends() {
    let dir = tempfile::tempdir().unwrap();
    let mut team = team(dir.path()).await;
    let mut events = team.kernel.subscribe(&team.member, Cursor::Live).unwrap();
    let first = team.post("first", "plan");
    team.kernel.wake_team(team.ids.0);
    // The run works on the first post. A second post finds it busy and starts nothing.
    team.script.asked.notified().await;
    let second = team.post("second", "change");
    team.kernel.wake_team(team.ids.0);
    assert_eq!(
        team.count("SELECT count(*) FROM run WHERE session_id = ?1"),
        1
    );
    team.open.send_replace(true);
    until_done(&mut events).await;

    // The run did not end with a post waiting: it adopted the second one and answered again.
    let nodes = team.history(&team.kernel);
    let kinds: Vec<_> = nodes.iter().map(|node| node.kind).collect();
    use NodeKind::{Assistant, Inject};
    assert_eq!(kinds, [Inject, Assistant, Inject, Assistant]);
    let lead = &team.lead.session;
    let reminder = "<system-reminder>\nTeam member identity: . Your responsibilities: the scope assigned in your brief.\n</system-reminder>\n\n";
    assert_eq!(
        team.inputs(),
        [
            format!("{reminder}Message #{first} from lead ({lead}):\nplan"),
            format!("Message #{second} from lead ({lead}):\nchange"),
        ]
    );
    assert_eq!(
        team.deliveries(),
        [
            ("picked_up".to_owned(), Some(nodes[0].id)),
            ("picked_up".to_owned(), Some(nodes[2].id)),
        ]
    );
    assert_eq!(
        team.count("SELECT count(*) FROM run WHERE session_id = ?1"),
        1
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn archived_member_refuses_waiting_posts() {
    let dir = tempfile::tempdir().unwrap();
    let mut team = team(dir.path()).await;
    let member = team.ids.1;
    db::write_tx(&mut team.conn, |tx| {
        tx.execute("UPDATE session SET archived = 1 WHERE id = ?1", [member])?;
        Ok(())
    })
    .unwrap();
    team.post("late", "hello");
    team.open.send_replace(true);
    team.kernel.wake_team(team.ids.0);
    let reason: String = team
        .conn
        .query_row(
            "SELECT reason FROM delivery WHERE recipient = ?1",
            [member],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(reason, super::mail::ARCHIVED);
    assert_eq!(team.deliveries(), [("refused".to_owned(), None)]);
    assert_eq!(
        team.count("SELECT count(*) FROM run WHERE session_id = ?1"),
        0
    );
    assert!(team.history(&team.kernel).is_empty());
}

/// Wakes of one process never skip a member because another wake of the process holds its
/// admission: every concurrent wake checks the waiting post.
#[tokio::test(flavor = "multi_thread")]
async fn concurrent_member_wakes_each_check_the_waiting_post() {
    const WAKES: usize = 8;
    let dir = tempfile::tempdir().unwrap();
    let mut team = team(dir.path()).await;
    db::write_tx(&mut team.conn, |tx| {
        tx.execute(
            r#"UPDATE team SET budget = '{"wakes": 0}' WHERE id = 1"#,
            [],
        )?;
        Ok(())
    })
    .unwrap();
    let (lead, member) = team.ids;
    team.send(Some(team.call), member, "a", "one");

    let barrier = Arc::new(std::sync::Barrier::new(WAKES));
    let wakes: Vec<_> = (0..WAKES)
        .map(|_| {
            let kernel = team.kernel.clone();
            let barrier = barrier.clone();
            tokio::task::spawn_blocking(move || {
                barrier.wait();
                kernel.wake_team(lead);
            })
        })
        .collect();
    for wake in wakes {
        wake.await.unwrap();
    }

    let refusals = format!(
        "SELECT count(*) FROM change_log WHERE session_id = {member}
         AND json_extract(payload_json, '$.ev.scope') = 'team_wake'"
    );
    assert_eq!(team.value(&refusals), WAKES as i64);
    assert_eq!(
        team.count("SELECT count(*) FROM run WHERE session_id = ?1"),
        0
    );
    assert_eq!(team.deliveries(), [("delivered".to_owned(), None)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn member_wakes_stop_at_the_limit_and_a_person_resets_them() {
    let dir = tempfile::tempdir().unwrap();
    let mut team = team(dir.path()).await;
    team.open.send_replace(true);
    db::write_tx(&mut team.conn, |tx| {
        tx.execute(
            r#"UPDATE team SET budget = '{"wakes": 2}' WHERE id = 1"#,
            [],
        )?;
        Ok(())
    })
    .unwrap();
    let (lead, member) = team.ids;
    let last = |team: &Team, addr: &SessionAddr| history(&team.kernel, addr).last().unwrap().id;
    let member_runs = format!("SELECT count(*) FROM run WHERE session_id = {member}");
    let refusals = format!(
        "SELECT count(*) FROM change_log WHERE session_id = {member}
         AND json_extract(payload_json, '$.ev.scope') = 'team_wake'"
    );

    // The lead and the member answer each other. Each post of a member wakes the other one.
    let mut events = team.kernel.subscribe(&team.member, Cursor::Live).unwrap();
    team.send(Some(team.call), member, "a", "one");
    team.kernel.wake_team(lead);
    until_done(&mut events).await;
    let mut events = team.kernel.subscribe(&team.lead, Cursor::Live).unwrap();
    let source = last(&team, &team.member);
    team.send(Some(source), lead, "b", "two");
    team.kernel.wake_team(member);
    until_done(&mut events).await;
    assert_eq!(team.value("SELECT wakes FROM team"), 2);

    // The third wake would pass the limit: the post waits and the team sees why.
    let source = last(&team, &team.lead);
    let waiting = team.send(Some(source), member, "c", "three");
    team.kernel.wake_team(lead);
    assert_eq!(team.value(&member_runs), 1);
    assert_eq!(team.value(&refusals), 1);
    assert_eq!(
        team.deliveries()[1],
        ("delivered".to_owned(), None),
        "post {waiting} waits"
    );

    // A restart keeps the count, so the post still waits.
    let restarted = builtin::start_kernel(
        dir.path().join("data"),
        team.script.clone(),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    drop(std::mem::replace(&mut team.kernel, restarted));
    team.kernel.wake_team(lead);
    assert_eq!(team.value("SELECT wakes FROM team"), 2);
    assert_eq!(team.value(&member_runs), 1);
    assert_eq!(team.value(&refusals), 2);

    // A person writes to the member. That run counts nothing, adopts every waiting post and
    // lets the members wake each other again.
    let mut events = team.kernel.subscribe(&team.member, Cursor::Live).unwrap();
    team.send(None, member, "d", "four");
    team.kernel.wake_team(lead);
    until_done(&mut events).await;
    assert_eq!(team.value("SELECT wakes FROM team"), 0);
    assert_eq!(team.value(&member_runs), 2);
    let adopted: Vec<_> = team
        .deliveries()
        .into_iter()
        .map(|(status, _)| status)
        .collect();
    assert_eq!(adopted, ["picked_up", "picked_up", "picked_up"]);
    assert_eq!(team.inputs().len(), 3);
    let nodes = team.history(&team.kernel);
    let tail: Vec<_> = nodes[nodes.len() - 3..]
        .iter()
        .map(|node| (node.kind, node.body.clone()))
        .collect();
    let lead_uid = &team.lead.session;
    assert_eq!(
        tail,
        [
            (
                NodeKind::Inject,
                format!("Message #{waiting} from lead ({lead_uid}), needs a reply:\nthree")
            ),
            (NodeKind::User, "four".to_owned()),
            (NodeKind::Assistant, "noted".to_owned()),
        ]
    );
}
