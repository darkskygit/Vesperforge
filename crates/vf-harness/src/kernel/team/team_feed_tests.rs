use std::sync::Arc;
use std::time::Duration;

use rusqlite::{Connection, Transaction, params};
use serde_json::{Value, json};

use vf_harness_proto::events::ServerEvent;
use vf_harness_proto::team::TeamJournalEvent;
use vf_harness_proto::tree::SessionAddr;

use super::feed::{EVENTS, MainEntry, TeamEvent, TeamStream};
use super::mail::{ARCHIVED, post_in_tx};
use crate::builtin::team::SendArgs;
use crate::builtin::{self, guard::PermissionMode};
use crate::ext::{BoxFuture, Registry};
use crate::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use crate::kernel::{HostInjection, KernelConfig, SessionKernel, db};

struct NoModel;

impl Model for NoModel {
    fn family(&self) -> &str {
        "none"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(std::future::pending())
    }
}

/// Text that only lives in the member's own session and never leaves it.
const PRIVATE: [&str; 4] = [
    "secret thoughts",
    "secret args",
    "secret output",
    "unsent draft",
];

fn id_of(conn: &Connection, uid: &str) -> i64 {
    conn.query_row("SELECT id FROM session WHERE uid = ?1", [uid], |row| {
        row.get(0)
    })
    .unwrap()
}

/// Appends a node to `session` after its head and returns it.
fn append(conn: &mut Connection, session: i64, kind: &str, body: &str, meta: Value) -> i64 {
    db::write_tx(conn, |tx| {
        let head: Option<i64> = tx.query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1",
            [session],
            |row| row.get(0),
        )?;
        let call_id = (kind == "tool_call" || kind == "tool_result").then_some("call");
        tx.execute(
            "INSERT INTO node (session_id, parent_id, kind, call_id, body, meta_json, created_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1)",
            params![session, head, kind, call_id, body, meta.to_string()],
        )?;
        let node = tx.last_insert_rowid();
        tx.execute(
            "UPDATE branch SET head_node_id = ?1, rev = rev + 1 WHERE session_id = ?2",
            params![node, session],
        )?;
        Ok(node)
    })
    .unwrap()
}

fn post(conn: &mut Connection, sender: i64, call: i64, to: &str, body: &str) -> Value {
    let args = SendArgs {
        to: to.to_owned(),
        body: body.to_owned(),
        reply_to: None,
        needs_reply: true,
        details: Default::default(),
    };
    let out = db::write_tx(conn, |tx| {
        post_in_tx(tx, sender, call, None, &args, &mut Vec::new())
    })
    .unwrap();
    assert!(!out.is_error, "{}", out.content);
    serde_json::from_str(&out.content).unwrap()
}

/// A kernel whose model never answers, `count` sessions in one workspace and a connection to
/// its database.
async fn sessions(
    dir: &std::path::Path,
    count: usize,
) -> (SessionKernel, Vec<SessionAddr>, Connection) {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let kernel = SessionKernel::start_with_permission_mode(
        KernelConfig {
            data_dir: dir.join("data"),
            model: Arc::new(NoModel),
            registry: Arc::new(Registry::new(builtin::core_contributions(
                PermissionMode::Ask,
            ))),
            streams: None,
            log_poll: Some(Duration::from_millis(15)),
        },
        Some(PermissionMode::Ask),
    )
    .unwrap();
    let mut addrs = Vec::new();
    for _ in 0..count {
        addrs.push(
            kernel
                .open(workspace.clone(), HostInjection::default())
                .await
                .unwrap(),
        );
    }
    let conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    (kernel, addrs, conn)
}

async fn next(stream: &mut TeamStream) -> TeamJournalEvent {
    while let Some(event) = stream.next().await {
        if let TeamEvent::Journal(event) = event {
            return event;
        }
    }
    panic!("the team stream ended")
}

#[tokio::test]
async fn resume_excludes_private_output() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, addrs, mut conn) = sessions(dir.path(), 3).await;
    let [lead, member, other] = [0, 1, 2].map(|index| id_of(&conn, &addrs[index].session));

    // The member works: it thinks, calls a tool, drafts an answer and sends twice.
    let start = append(
        &mut conn,
        lead,
        "tool_call",
        "",
        json!({"tool": "start_member"}),
    );
    append(&mut conn, member, "reasoning", PRIVATE[0], json!({}));
    append(
        &mut conn,
        member,
        "tool_call",
        "",
        json!({"tool": "read", "args": {"path": PRIVATE[1]}}),
    );
    append(&mut conn, member, "tool_result", PRIVATE[2], json!({}));
    append(&mut conn, member, "assistant", PRIVATE[3], json!({}));
    let report = append(&mut conn, member, "tool_call", "", json!({"tool": "send"}));
    let status = append(&mut conn, member, "tool_call", "", json!({"tool": "send"}));
    // `other` leads a team of its own, which never shows here.
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES
                (1, ?1, 'workspace_write', '{}'), (2, ?2, 'workspace_write', '{}')",
            params![lead, other],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1), (?2, 2)",
            params![lead, other],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![member, lead, start],
        )?;
        tx.execute(
            r#"UPDATE member SET wait_for = '{"kind":"inbox","target":"lead","request_id":7}'
               WHERE session_id = ?1"#,
            [member],
        )?;
        Ok(())
    })
    .unwrap();
    let outside = append(&mut conn, other, "tool_call", "", json!({"tool": "send"}));
    post(&mut conn, other, outside, "user", "another team");
    let to_user = post(&mut conn, member, report, "user", "public report");
    let to_lead = post(&mut conn, member, status, "lead", "status");

    // The lead's page shows each post where it belongs, the member's wait and nothing else.
    let view = kernel.team_snapshot(1).unwrap();
    assert_eq!(view.last_seq, 2);
    assert_eq!(view.lead, addrs[0].session);
    let names: Vec<_> = view
        .members
        .iter()
        .map(|member| (member.session.clone(), member.lead))
        .collect();
    assert_eq!(
        names,
        [
            (addrs[0].session.clone(), true),
            (addrs[1].session.clone(), false)
        ]
    );
    assert_eq!(view.wait_for.len(), 1);
    assert_eq!(
        (
            view.wait_for[0].member.as_str(),
            view.wait_for[0].kind.as_str(),
            view.wait_for[0].request_id
        ),
        (addrs[1].session.as_str(), "inbox", Some(7))
    );
    let [MainEntry::Post(main)] = view.main.as_slice() else {
        panic!("one post to the person: {:?}", view.main);
    };
    assert_eq!(
        (main.message, main.body.as_str()),
        (to_user["message"].as_i64().unwrap(), "public report")
    );
    assert_eq!(view.activity.len(), 1);
    let activity = &view.activity[0];
    assert_eq!(
        (activity.message, activity.body.as_str()),
        (to_lead["message"].as_i64().unwrap(), "status")
    );
    assert_eq!(activity.deliveries[0].to, addrs[0].session);
    assert_eq!(activity.deliveries[0].status, "delivered");
    let page = serde_json::to_string(&view).unwrap();
    for text in PRIVATE.iter().chain(&["another team"]) {
        assert!(!page.contains(text), "{text} in {page}");
    }

    // The events carry each committed post and its recipients. A resume starts after its cursor.
    let mut stream = kernel.subscribe_team(1, 0).unwrap();
    let first = next(&mut stream).await;
    let second = next(&mut stream).await;
    assert_eq!((first.seq, first.kind.as_str()), (1, "post"));
    assert_eq!(
        first.subject,
        json!({ "from": addrs[1].session, "to": "user", "message": to_user["message"], "delivered": [],
            "post": main })
    );
    assert_eq!((second.seq, second.kind.as_str()), (2, "post"));
    assert_eq!(second.subject["delivered"], json!([addrs[0].session]));
    let mut resumed = kernel.subscribe_team(1, 1).unwrap();
    assert_eq!(next(&mut resumed).await, second);

    // A new post reaches both open streams without exposing drafts or other teams.
    let late = append(&mut conn, member, "tool_call", "", json!({"tool": "send"}));
    post(&mut conn, member, late, "user", "late report");
    let third = next(&mut stream).await;
    assert_eq!(next(&mut resumed).await, third);
    assert_eq!((third.seq, third.kind.as_str()), (3, "post"));
    let events = serde_json::to_string(&[first, second, third]).unwrap();
    for text in PRIVATE.iter().chain(&["another team"]) {
        assert!(!events.contains(text), "{text} in {events}");
    }
    assert!(kernel.team_snapshot(9).is_err());
    assert!(kernel.subscribe_team(9, 0).is_err());
}

#[test]
fn team_events_read_the_team_index_only() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(db::SCHEMA).unwrap();
    let mut stmt = conn
        .prepare(&format!("EXPLAIN QUERY PLAN {EVENTS}"))
        .unwrap();
    let plan: Vec<String> = stmt
        .query_map(params![1, 0], |row| row.get(3))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let plan = plan.join("\n");
    assert!(
        plan.contains("SEARCH c USING INDEX idx_change_log_team"),
        "{plan}"
    );
    assert!(!plan.contains("SCAN"), "{plan}");
}

/// Sets up what a member does with a waiting post, in a write of the member's session id.
type Setup = fn(&Transaction<'_>, i64) -> rusqlite::Result<usize>;

#[tokio::test]
async fn delivery_events_include_the_changed_post() {
    let cases: [(&str, Setup); 3] = [
        ("picked_up", |_, _| Ok(0)),
        ("refused", |tx, member| {
            tx.execute("UPDATE session SET archived = 1 WHERE id = ?1", [member])
        }),
        ("wake_limit", |tx, _| {
            tx.execute(
                r#"UPDATE team SET budget = '{"wakes": 0}' WHERE id = 1"#,
                [],
            )
        }),
    ];
    for (kind, setup) in cases {
        let dir = tempfile::tempdir().unwrap();
        let (kernel, addrs, mut conn) = sessions(dir.path(), 2).await;
        let [lead, member] = [0, 1].map(|index| id_of(&conn, &addrs[index].session));
        let start = append(
            &mut conn,
            lead,
            "tool_call",
            "",
            json!({"tool": "start_member"}),
        );
        db::write_tx(&mut conn, |tx| {
            tx.execute(
                "INSERT INTO team (id, lead_session_id, preset, budget) VALUES
                    (1, ?1, 'workspace_write', '{}')",
                [lead],
            )?;
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead])?;
            tx.execute(
                "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
                params![member, lead, start],
            )?;
            Ok(())
        })
        .unwrap();
        let call = append(&mut conn, lead, "tool_call", "", json!({"tool": "send"}));
        let sent = post(&mut conn, lead, call, &addrs[1].session, "private brief");
        db::write_tx(&mut conn, |tx| Ok(setup(tx, member)?)).unwrap();
        kernel.wake_team(lead);

        let message = sent["message"].clone();
        let node: Option<i64> = conn
            .query_row(
                "SELECT adopted_node FROM delivery WHERE recipient = ?1",
                [member],
                |row| row.get(0),
            )
            .unwrap();
        let subject = match kind {
            "picked_up" => {
                json!({ "member": addrs[1].session, "message": message, "node": node.unwrap() })
            }
            "refused" => {
                json!({ "member": addrs[1].session, "message": message, "reason": ARCHIVED })
            }
            _ => json!({ "member": addrs[1].session, "limit": 0 }),
        };
        let mut stream = kernel.subscribe_team(1, 1).unwrap();
        let mut event = next(&mut stream).await;
        if kind == "picked_up" || kind == "refused" {
            assert_eq!(event.subject["post"]["body"], "private brief");
            event.subject.as_object_mut().unwrap().remove("post");
        }
        assert_eq!(
            (event.seq, event.kind.as_str(), &event.subject),
            (2, kind, &subject)
        );
    }
}

#[tokio::test]
async fn team_snapshot_projects_handoffs_changes_external_leads_and_wait_events() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, addrs, mut conn) = sessions(dir.path(), 3).await;
    let [lead, member, other_lead] = [0, 1, 2].map(|index| id_of(&conn, &addrs[index].session));
    let start = append(
        &mut conn,
        lead,
        "tool_call",
        "",
        json!({"tool": "start_member"}),
    );
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "UPDATE session SET title = 'Core Team' WHERE id = ?1",
            [lead],
        )?;
        tx.execute(
            "UPDATE session SET title = 'Worker' WHERE id = ?1",
            [member],
        )?;
        tx.execute(
            "UPDATE session SET title = 'Docs Team' WHERE id = ?1",
            [other_lead],
        )?;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES
                (1, ?1, 'workspace_write', '{}'),
                (2, ?2, 'workspace_write', '{}')",
            params![lead, other_lead],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead])?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![member, lead, start],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 2)", [other_lead])?;
        tx.execute(
            "INSERT INTO message (sender_scope, op, body, target, created_ms)
             VALUES ('person', 'seed-docs', 'docs brief', 'lead', 1)",
            [],
        )?;
        let docs_msg = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO delivery (message_id, recipient, status) VALUES (?1, ?2, 'delivered')",
            params![docs_msg, other_lead],
        )?;
        Ok(())
    })
    .unwrap();

    // Member handoff compaction node projects into activity (kind = "handoff"), never main.
    let handoff_node = append(
        &mut conn,
        member,
        "compaction",
        "member handoff summary",
        json!({"source": "handoff"}),
    );
    // Committed write in fs_write_file projects into changes.
    let write_call = append(&mut conn, member, "tool_call", "", json!({"tool": "write"}));
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO run (id, session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
             VALUES (10, ?1, 'main', 'test', 1, 'done', 1, ?2)",
            params![member, db::WRITE_LOCK_PROTOCOL],
        )?;
        tx.execute(
            "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol)
             VALUES (?1, 10, 'fs_write', 'done', ?2)",
            params![write_call, db::WRITE_LOCK_PROTOCOL],
        )?;
        tx.execute(
            "INSERT INTO fs_write_file (call_node_id, file_path, before_blob_hash, after_blob_hash, before_json, after_json)
             VALUES (?1, 'src/main.rs', NULL, 'abc123', '{}', '{}')",
            [write_call],
        )?;
        Ok(())
    })
    .unwrap();

    // Send a needs_reply post and register wait_in_tx to verify the team_wake wait event.
    let ask_call = append(&mut conn, member, "tool_call", "", json!({"tool": "send"}));
    let msg_id: i64 = db::write_tx(&mut conn, |tx| {
        let mut envs = Vec::new();
        let out = super::mail::post_in_tx(
            tx,
            member,
            ask_call,
            None,
            &SendArgs {
                to: "lead".to_owned(),
                body: "need review".to_owned(),
                reply_to: None,
                needs_reply: true,
                details: Default::default(),
            },
            &mut envs,
        )?;
        assert!(!out.is_error, "{}", out.content);
        let parsed: Value = serde_json::from_str(&out.content).unwrap();
        let msg = parsed["message"].as_i64().unwrap();
        let wait_out = super::mail::wait_in_tx(
            None,
            tx,
            member,
            &addrs[1],
            msg,
            &mut envs,
        )?;
        assert!(!wait_out.is_error, "{}", wait_out.content);
        Ok(msg)
    })
    .unwrap();

    let snap = kernel.team_snapshot(1).unwrap();
    assert_eq!(snap.name.as_deref(), Some("Core Team"));
    assert_eq!(snap.external_leads.len(), 1);
    assert_eq!(snap.external_leads[0].team, 2);
    assert_eq!(snap.external_leads[0].name, "Docs Team");
    assert_eq!(snap.external_leads[0].lead_session, addrs[2].session);
    assert!(snap.external_leads[0].receive_external);

    assert!(snap.main.is_empty(), "handoff must never leak into main");
    let handoff = snap
        .activity
        .iter()
        .find(|p| p.kind.as_deref() == Some("handoff"))
        .expect("handoff entry in activity");
    assert_eq!(handoff.message, handoff_node);
    assert_eq!(handoff.from.as_deref(), Some(addrs[1].session.as_str()));
    assert_eq!(handoff.to, "handoff");
    assert_eq!(handoff.body, "member handoff summary");

    assert_eq!(snap.changes.len(), 1);
    assert_eq!(snap.changes[0].path, "src/main.rs");
    assert_eq!(snap.changes[0].kind, "added");
    assert_eq!(snap.changes[0].member.as_deref(), Some("Worker"));
    assert_eq!(snap.changes[0].session.as_deref(), Some(addrs[1].session.as_str()));
    let worker = snap.members.iter().find(|member| member.session == addrs[1].session).unwrap();
    assert_eq!(worker.diff_stats.files, 1);
    assert!(!worker.has_copy);
    assert_eq!(worker.patch_state, vf_harness_proto::team::TeamPatchState::Clean);

    let mut stream = kernel.subscribe_team(1, 0).unwrap();
    let ev1 = next(&mut stream).await;
    let ev2 = next(&mut stream).await;
    assert_eq!((ev1.seq, ev1.kind.as_str()), (1, "post"));
    assert_eq!((ev2.seq, ev2.kind.as_str()), (2, "wait"));
    assert_eq!(
        ev2.subject,
        json!({
            "member": addrs[1].session,
            "kind": "inbox",
            "target": "lead",
            "request_id": msg_id,
        })
    );
}

#[tokio::test(start_paused = true)]
async fn snapshots_order_handoffs_and_main_entries_by_commit_after_clock_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, addrs, mut conn) = sessions(dir.path(), 2).await;
    let [lead, worker] = [0, 1].map(|i| id_of(&conn, &addrs[i].session));
    let source = append(&mut conn, lead, "tool_call", "", json!({"tool":"start_member"}));
    db::write_tx(&mut conn, |tx| {
        tx.execute("INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')", [lead])?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead])?;
        tx.execute("INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![worker, lead, source])?;
        Ok(())
    }).unwrap();
    db::write_tx(&mut conn, |tx| {
        let addr = &addrs[1];
        crate::kernel::tree::log(tx, worker, None, addr, None, ServerEvent::Error {
            code: "fixture".to_owned(), message: "An unrelated commit".to_owned(), pointer: None,
        })?;
        Ok(())
    }).unwrap();
    let call = append(&mut conn, worker, "tool_call", "", json!({"tool":"send"}));
    let first = post(&mut conn, worker, call, "lead", "before handoff");
    let handoff = append(&mut conn, worker, "compaction", "handoff", json!({}));
    db::write_tx(&mut conn, |tx| {
        let addr = &addrs[1];
        let node = crate::kernel::tree::node(tx, &addr.session, handoff)?;
        crate::kernel::tree::log(tx, worker, None, addr, None, ServerEvent::NodeCommitted {
            session_uid: addr.session.clone(), branch_id: addr.branch.clone(), node,
        })?;
        Ok(())
    }).unwrap();
    let call = append(&mut conn, worker, "tool_call", "", json!({"tool":"send"}));
    let last = post(&mut conn, worker, call, "lead", "after handoff");
    let call = append(&mut conn, worker, "tool_call", "", json!({"tool":"send"}));
    let report = post(&mut conn, worker, call, "user", "public report");
    let run = db::write_tx(&mut conn, |tx| {
        tx.execute("INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
                    VALUES (?1, 'main', 'fixture', 1, 'failed', 10, ?2)", params![worker, db::WRITE_LOCK_PROTOCOL])?;
        let run = tx.last_insert_rowid();
        super::mail::run_closed_in_tx(None, tx, 1, worker, &addrs[1], run, "failed", None, &mut Vec::new())?;
        tx.execute("INSERT INTO team_retirement (session_id, at_ms, applied, diff_stats_json)
                    VALUES (?1, 0, 1, ?2)", params![worker,
            serde_json::to_string(&vf_harness_proto::team::TeamDiffStats::default()).unwrap()])?;
        super::mail::member_event(tx, 1, worker, &addrs[1], "member_retired", json!({}), None)?;
        Ok(run)
    }).unwrap();
    conn.execute_batch("DROP TRIGGER message_sent; UPDATE message SET created_ms = 1000 - id;").unwrap();
    db::write_tx(&mut conn, |tx| {
        tx.execute("UPDATE node SET created_ms = 2000 WHERE id = ?1", [handoff])?;
        Ok(())
    }).unwrap();
    let snapshot = kernel.team_snapshot(1).unwrap();
    let seq: Vec<_> = snapshot.main.iter().map(MainEntry::seq).collect();
    let activity: Vec<_> = snapshot.activity.iter().map(|post| post.message).collect();
    assert_eq!(activity, [first["message"].as_i64().unwrap(), handoff, last["message"].as_i64().unwrap()]);
    assert!(matches!(snapshot.main.as_slice(),
        [MainEntry::Post(post), MainEntry::Run { run: failed, .. }, MainEntry::Run { status, .. }]
        if post.message == report["message"].as_i64().unwrap() && *failed == run && status == "retired"
    ));
    assert!(seq.iter().all(Option::is_some) && seq.windows(2).all(|pair| pair[0] < pair[1]));
    let mut stream = kernel.subscribe_team(1, 0).unwrap();
    let activity_seq: Vec<_> = snapshot.activity.iter().map(|post| post.seq.unwrap()).collect();
    assert!(activity_seq.windows(2).all(|pair| pair[0] < pair[1]));
    let posts = snapshot.main.iter().filter_map(|entry| match entry {
        MainEntry::Post(post) => Some(post),
        MainEntry::Run { .. } => None,
    }).chain(snapshot.activity.iter().filter(|post| post.kind.as_deref() != Some("handoff")));
    let mut streamed_posts = 0;
    let mut main = Vec::new();
    for _ in 0..snapshot.last_seq {
        let Some(TeamEvent::Journal(event)) = stream.next().await else { panic!("missing team commit") };
        if event.kind == "post"
            && let Some(post) = posts.clone().find(|post| Some(post.message) == event.subject["message"].as_i64())
        {
            streamed_posts += 1;
            assert_eq!(event.subject["post"]["seq"].as_u64(), post.seq);
            assert_ne!(event.subject["post"]["seq"].as_u64(), Some(event.seq));
        }
        if event.kind == "run_closed" {
            assert_eq!(event.subject["entry"]["seq"].as_u64(), snapshot.main[1].seq());
        }
        if event.subject["message"] == report["message"] && event.kind == "post"
            || matches!(event.kind.as_str(), "run_closed" | "member_retired")
        {
            main.push(event.kind);
        }
    }
    assert_eq!(streamed_posts, 3);
    assert_eq!(main, ["post", "run_closed", "member_retired"]);
}

#[tokio::test]
async fn speed_sums_cover_every_call_of_each_member_and_the_session() {
    use vf_harness_proto::session::SpeedTotals;
    let dir = tempfile::tempdir().unwrap();
    let (kernel, addrs, mut conn) = sessions(dir.path(), 3).await;
    let [lead, worker, retired] = [0, 1, 2].map(|index| id_of(&conn, &addrs[index].session));
    let start = append(&mut conn, lead, "tool_call", "", json!({"tool": "start_member"}));
    let prompt = append(&mut conn, lead, "user", "Count the files.", Value::Null);
    // `(session, prefill_tokens, prefill_ms, tokens_out, decode_ms)`. A NULL prefill is a full
    // cache hit, and a zero time is a call the engine did not measure.
    let calls: [(i64, Option<i64>, i64, i64, i64); 7] = [
        (lead, Some(200), 1_000, 50, 500),
        (lead, Some(40_000), 10_000, 4_000, 80_000),
        (worker, Some(1_000), 500, 100, 2_000),
        (worker, None, 300, 0, 400),
        (worker, Some(700), 0, 60, 0),
        (retired, Some(3_000), 1_000, 300, 6_000),
        (retired, Some(0), 200, 10, 100),
    ];
    let gens = db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead])?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![worker, lead, start],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node, status)
             VALUES (?1, 1, ?2, ?3, 'exited')",
            params![retired, lead, start],
        )?;
        let mut gens = Vec::new();
        for (session, prefill_tokens, prefill_ms, tokens_out, decode_ms) in calls {
            tx.execute(
                "INSERT INTO generation (session_id, registry_rev, provider, protocol, model,
                     tokens_out, prefill_tokens, prefill_ms, decode_ms)
                 VALUES (?1, 1, 'local', 'responses', 'fixture', ?2, ?3, ?4, ?5)",
                params![session, tokens_out, prefill_tokens, prefill_ms, decode_ms],
            )?;
            gens.push(tx.last_insert_rowid());
        }
        Ok(gens)
    })
    .unwrap();
    // Only the first lead call stays on the path. The long call left it, as after a rollback
    // or a compaction, and still counts for the session.
    let reply = append(&mut conn, lead, "assistant", "Two files.", Value::Null);
    db::write_tx(&mut conn, |tx| {
        tx.execute("UPDATE node SET gen_id = ?1 WHERE id = ?2", params![gens[0], reply])?;
        Ok(())
    })
    .unwrap();

    let short = SpeedTotals { prefill_tokens: 200, prefill_ms: 1_000, decode_tokens: 50, decode_ms: 500 };
    let lead_speed = SpeedTotals { prefill_tokens: 40_200, prefill_ms: 11_000, decode_tokens: 4_050, decode_ms: 80_500 };
    let path = kernel.snapshot(&addrs[0]).unwrap();
    assert_eq!(path.session_speed, Some(lead_speed));
    // The sums weigh by tokens: the long call pulls the rate far from the short call's rate.
    assert_eq!((lead_speed.prefill_tok_s(), short.prefill_tok_s()), (Some(3654.5), Some(200.0)));
    assert_eq!((lead_speed.decode_tok_s(), short.decode_tok_s()), (Some(50.3), Some(100.0)));
    let turn = path.turn_summaries.iter().find(|turn| turn.turn_node_id == prompt).unwrap();
    assert_eq!(turn.speed, Some(short));
    assert_eq!((turn.prefill_tok_s, turn.decode_tok_s), (short.prefill_tok_s(), short.decode_tok_s()));

    let team = kernel.team_snapshot(1).unwrap();
    let speeds: Vec<_> = team
        .members
        .iter()
        .map(|member| (member.session.as_str(), member.status.as_str(), member.speed))
        .collect();
    let worker_speed = SpeedTotals { prefill_tokens: 1_000, prefill_ms: 500, decode_tokens: 100, decode_ms: 2_000 };
    let retired_speed = SpeedTotals { prefill_tokens: 3_000, prefill_ms: 1_000, decode_tokens: 310, decode_ms: 6_100 };
    assert_eq!(
        speeds,
        [
            (addrs[0].session.as_str(), "active", Some(lead_speed)),
            (addrs[1].session.as_str(), "active", Some(worker_speed)),
            (addrs[2].session.as_str(), "exited", Some(retired_speed)),
        ]
    );
    for (index, speed) in [lead_speed, worker_speed, retired_speed].into_iter().enumerate() {
        assert_eq!(kernel.snapshot(&addrs[index]).unwrap().session_speed, Some(speed));
    }
}

#[tokio::test]
async fn external_leads_filters_empty_teams_and_falls_back_without_team_number() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, addrs, mut conn) = sessions(dir.path(), 5).await;
    let [lead1, lead2, lead3, lead4, lead5] =
        [0, 1, 2, 3, 4].map(|i| id_of(&conn, &addrs[i].session));
    let lead4_user = append(&mut conn, lead4, "user", "First user prompt for team four", Value::Null);
    let _ = lead4_user;
    let lead4_call = append(&mut conn, lead4, "tool_call", "", json!({"tool": "send"}));
    let lead5_call = append(&mut conn, lead5, "tool_call", "", json!({"tool": "send"}));
    db::write_tx(&mut conn, |tx| {
        for (team_id, session_id) in [(1, lead1), (2, lead2), (3, lead3), (4, lead4), (5, lead5)] {
            tx.execute("UPDATE session SET title = '' WHERE id = ?1", [session_id])?;
            tx.execute(
                "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (?1, ?2, 'workspace_write', '{}')",
                params![team_id, session_id],
            )?;
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, ?2)", params![session_id, team_id])?;
        }
        // Team 2: empty (no messages) -> must be filtered out.
        // Team 3: person brief message -> falls back to team_brief.
        tx.execute(
            "INSERT INTO message (sender_scope, op, body, target, created_ms)
             VALUES ('person', 'brief-3', 'Ship the search index', 'lead', 1)",
            [],
        )?;
        let m3 = tx.last_insert_rowid();
        tx.execute("INSERT INTO delivery (message_id, recipient, status) VALUES (?1, ?2, 'delivered')", params![m3, lead3])?;
        // Team 4: internal message only (source_node NOT NULL) + user node -> falls back to first_user_text.
        tx.execute(
            "INSERT INTO message (sender_scope, op, body, target, source_node, created_ms)
             VALUES ('call', 'msg-4', 'internal note', 'lead', ?1, 2)",
            [lead4_call],
        )?;
        let m4 = tx.last_insert_rowid();
        tx.execute("INSERT INTO delivery (message_id, recipient, status) VALUES (?1, ?2, 'delivered')", params![m4, lead4])?;
        // Team 5: internal message only, no person brief, no user node -> skipped, never "Team 5".
        tx.execute(
            "INSERT INTO message (sender_scope, op, body, target, source_node, created_ms)
             VALUES ('call', 'msg-5', 'orphan note', 'lead', ?1, 3)",
            [lead5_call],
        )?;
        let m5 = tx.last_insert_rowid();
        tx.execute("INSERT INTO delivery (message_id, recipient, status) VALUES (?1, ?2, 'delivered')", params![m5, lead5])?;
        Ok(())
    })
    .unwrap();

    let snap = kernel.team_snapshot(1).unwrap();
    let names: Vec<(i64, &str)> = snap
        .external_leads
        .iter()
        .map(|e| (e.team, e.name.as_str()))
        .collect();
    assert_eq!(
        names,
        vec![
            (3, "Ship the search index"),
            (4, "First user prompt for team four"),
        ]
    );
    assert!(snap.external_leads.iter().all(|e| !e.name.starts_with("Team ")));
}
