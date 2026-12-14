//! Contracts for the commands a person gives a team: start it, post to it, stop its runs and
//! copy a member's path into a session of its own.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Semaphore;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::reload::PluginHost;
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::sessions::{SessionQuery, SessionStatus};
use vf_harness::kernel::{Ack, Cursor, EventStream, KernelConfig, KernelError, SessionKernel, db};
use vf_harness_proto::events::{KernelCommand, RunPhase, ServerEvent, StopTarget, TeamPreset};
use vf_harness_proto::ext::SandboxPolicy;
use vf_harness_proto::tree::{OpId, SessionAddr};

/// Answers each request with text once a permit is given.
struct Gated(Arc<Semaphore>);

impl Model for Gated {
    fn family(&self) -> &str {
        "gated"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            self.0.acquire().await.unwrap().forget();
            Ok(text("done"))
        })
    }
}

fn text(text: &str) -> ModelTurn {
    ModelTurn {
        text: text.to_owned(),
        ..ModelTurn::default()
    }
}

fn call(id: &str, name: &str, args: Value, reasoning: &str) -> ModelTurn {
    ModelTurn {
        reasoning: reasoning.to_owned(),
        tool_calls: vec![ToolCallReq {
            call_id: id.to_owned(),
            name: name.to_owned(),
            args,
            thought: None,
        }],
        ..ModelTurn::default()
    }
}

fn kernel(dir: &Path, model: Arc<dyn Model>) -> (SessionKernel, String) {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let kernel = builtin::start_kernel(dir.join("data"), model, PermissionMode::Ask, None).unwrap();
    (kernel, workspace.to_string_lossy().into_owned())
}

fn op(name: &str) -> OpId {
    OpId(name.to_owned())
}

async fn create(kernel: &SessionKernel, op_id: &str, workspace: &str, brief: &str) -> Ack {
    kernel
        .dispatch(KernelCommand::CreateTeam {
            op: op(op_id),
            workspace: workspace.to_owned(),
            preset: TeamPreset::WorkspaceWrite,
            brief: brief.to_owned(),
        })
        .await
        .unwrap()
}

/// The team and the lead session a `CreateTeam` returned.
fn team_of(ack: &Ack) -> (i64, String) {
    let result = ack.result.as_ref().unwrap();
    (
        result["team"].as_i64().unwrap(),
        result["lead"].as_str().unwrap().to_owned(),
    )
}

fn main_branch(session: &str) -> SessionAddr {
    SessionAddr {
        session: session.to_owned(),
        branch: "main".to_owned(),
    }
}

fn snapshot(kernel: &SessionKernel, team: i64) -> Value {
    serde_json::to_value(kernel.team_snapshot(team).unwrap()).unwrap()
}

/// The run of `member` in a snapshot, as `(id, epoch)`.
fn run_of(view: &Value, member: &str) -> Option<(i64, i64)> {
    let row = view["members"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["session"] == member)
        .unwrap();
    row["run"]
        .as_object()
        .map(|run| (run["id"].as_i64().unwrap(), run["epoch"].as_i64().unwrap()))
}

async fn next(events: &mut EventStream) -> ServerEvent {
    tokio::time::timeout(Duration::from_secs(30), events.next())
        .await
        .expect("no event within 30 s")
        .expect("the event stream closed")
        .ev
}

/// Reads the branch log until run `run` ends and returns how it ended.
async fn ended(events: &mut EventStream, run: i64) -> RunPhase {
    loop {
        if let ServerEvent::RunState { run_id, phase, .. } = next(events).await
            && run_id == run
            && phase != RunPhase::Running
        {
            return phase;
        }
    }
}

/// Reads the branch log until the assistant said `said` and the run that said it ended.
async fn said_then_ended(events: &mut EventStream, said: &str) {
    let mut seen = false;
    loop {
        match next(events).await {
            ServerEvent::NodeCommitted { node, .. } if node.body == said => seen = true,
            ServerEvent::RunState { phase, .. } if seen && phase != RunPhase::Running => {
                assert_eq!(phase, RunPhase::Done);
                return;
            }
            _ => {}
        }
    }
}

fn stop(team: i64, session: &str, (run, epoch): (i64, i64)) -> KernelCommand {
    KernelCommand::StopMembers {
        team,
        targets: vec![StopTarget {
            session: session.to_owned(),
            run,
            epoch,
        }],
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_snapshot_skips_new_turn() {
    let dir = tempfile::tempdir().unwrap();
    let permits = Arc::new(Semaphore::new(0));
    let (kernel, workspace) = kernel(dir.path(), Arc::new(Gated(permits.clone())));
    let first = create(&kernel, "start", &workspace, "plan the release").await;
    let (team, lead) = team_of(&first);
    let mut events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();

    // The brief starts the lead's first turn. The person reads it from the snapshot.
    let old = run_of(&snapshot(&kernel, team), &lead).expect("the brief starts a turn");
    permits.add_permits(1);
    assert_eq!(ended(&mut events, old.0).await, RunPhase::Done);

    // A later post starts a newer turn. Stopping the turn the old snapshot showed skips it.
    let ack = kernel
        .dispatch(KernelCommand::Post {
            op: op("next"),
            team,
            targets: vec!["lead".to_owned()],
            body: "next step".to_owned(),
            reply_to: None,
            needs_reply: false,
        })
        .await
        .unwrap();
    assert_eq!(ack.result.unwrap()["deliveries"][0]["status"], "delivered");
    let new = run_of(&snapshot(&kernel, team), &lead).expect("the post starts a turn");
    assert_ne!(new, old);
    let skipped = kernel.dispatch(stop(team, &lead, old)).await.unwrap();
    assert_eq!(
        skipped.result.unwrap()["targets"],
        json!([{ "session": lead, "run": old.0, "status": "skipped", "reason": "a newer turn runs" }])
    );
    let wrong_epoch = kernel
        .dispatch(stop(team, &lead, (new.0, new.1 + 1)))
        .await
        .unwrap();
    assert_eq!(
        wrong_epoch.result.unwrap()["targets"][0]["reason"],
        "the epoch differs"
    );
    assert_eq!(run_of(&snapshot(&kernel, team), &lead), Some(new));

    // A person never stops a member of another team through this one, and nothing stops.
    let other = create(&kernel, "other", &workspace, "another plan").await;
    let (_, other_lead) = team_of(&other);
    let other_run = run_of(&snapshot(&kernel, team_of(&other).0), &other_lead).unwrap();
    let err = kernel
        .dispatch(KernelCommand::StopMembers {
            team,
            targets: vec![
                StopTarget {
                    session: lead.clone(),
                    run: new.0,
                    epoch: new.1,
                },
                StopTarget {
                    session: other_lead.clone(),
                    run: other_run.0,
                    epoch: other_run.1,
                },
            ],
        })
        .await
        .unwrap_err();
    assert_eq!(err.code(), "not_team_member");
    assert_eq!(run_of(&snapshot(&kernel, team), &lead), Some(new));

    // The turn the snapshot shows stops, and the team sees the accepted stop.
    let stopped = kernel.dispatch(stop(team, &lead, new)).await.unwrap();
    assert_eq!(stopped.result.unwrap()["targets"][0]["status"], "stopping");
    assert_eq!(ended(&mut events, new.0).await, RunPhase::Aborted);
    let view = snapshot(&kernel, team);
    assert_eq!(run_of(&view, &lead), None);
    let runs: Vec<_> = view["main"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry["type"] == "run")
        .map(|entry| {
            (
                entry["member"].clone(),
                entry["run"].clone(),
                entry["status"].clone(),
            )
        })
        .collect();
    assert_eq!(runs, [(json!(lead), json!(new.0), json!("aborted"))]);
    let mut feed = kernel.subscribe_team(team, 0).unwrap();
    let mut kinds = Vec::new();
    let mut closed_runs = Vec::new();
    let last = view["last_seq"].as_u64().unwrap();
    while kinds.len() < last as usize {
        let event = tokio::time::timeout(Duration::from_secs(10), feed.next())
            .await
            .unwrap()
            .unwrap();
        if event.kind == "stopping" {
            assert_eq!(event.subject, json!({ "member": lead, "run": new.0 }));
        }
        if event.kind == "run_closed" {
            closed_runs.push(event.subject.clone());
        }
        kinds.push(event.kind);
    }
    assert_eq!(
        kinds,
        [
            "post",
            "picked_up",
            "run_closed",
            "post",
            "picked_up",
            "stopping",
            "run_closed",
        ]
    );
    assert_eq!(
        closed_runs,
        [
            json!({ "member": lead, "run": old.0, "status": "done" }),
            json!({ "member": lead, "run": new.0, "status": "aborted" }),
        ]
    );

    // A replayed create returns its team, and the same op never starts a second one.
    let replay = create(&kernel, "start", &workspace, "plan the release").await;
    assert!(replay.duplicate);
    assert_eq!(team_of(&replay), (team, lead.clone()));
    let err = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: op("start"),
            workspace: workspace.clone(),
            preset: TeamPreset::WorkspaceWrite,
            brief: "a different plan".to_owned(),
        })
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::Conflict(_)), "{err}");
}

/// Text that stays in the session that wrote it.
const PRIVATE: [&str; 5] = [
    "lead thinks",
    "lead draft",
    "member thinks",
    "member draft",
    "member thanks",
];

/// The lead starts `tester`. The member reports to the person, tries to post as someone else,
/// tells the lead and answers the person's reply.
struct Team;

impl Model for Team {
    fn family(&self) -> &str {
        "team"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            Ok(match request.messages.last() {
                Some(Message::User { text: input, .. }) if input == "plan the work" => call(
                    "start",
                    "start_member",
                    json!({ "name": "tester", "brief": "check the build" }),
                    PRIVATE[0],
                ),
                Some(Message::User { text: input, .. }) if input.ends_with("check the build") => {
                    call(
                        "report",
                        "send",
                        json!({ "to": "user", "body": "public report", "needs_reply": true }),
                        PRIVATE[2],
                    )
                }
                Some(Message::User { text: input, .. }) if input.ends_with("progress update") => text("ok"),
                Some(Message::User { text: input, .. }) if input == "use the cache" => {
                    text(PRIVATE[4])
                }
                Some(Message::ToolResult { content, .. }) if content.contains("\"tester\"") => {
                    text(PRIVATE[1])
                }
                Some(Message::ToolResult { content, .. }) if content.contains("\"user\"") => call(
                    "spoof",
                    "send",
                    json!({ "to": "lead", "body": "progress update", "from": "user" }),
                    "",
                ),
                Some(Message::ToolResult { content, .. })
                    if content == "Rejected invalid tool arguments" =>
                {
                    call(
                        "progress update",
                        "send",
                        json!({ "to": "lead", "body": "progress update" }),
                        "",
                    )
                }
                Some(Message::ToolResult { content, .. }) if content.contains("deliveries") => {
                    text(PRIVATE[3])
                }
                other => panic!("unexpected input {other:?}"),
            })
        })
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn team_feed_from_commands_hides_private_output() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, workspace) = kernel(dir.path(), Arc::new(Team));
    let (team, lead) = team_of(&create(&kernel, "start", &workspace, "plan the work").await);
    let mut lead_events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();

    // The lead starts the member, which reports to the person and tells the lead.
    let mut feed = kernel.subscribe_team(team, 0).unwrap();
    let mut events = Vec::new();
    let mut tester = None;
    while events.len() < 7 {
        let event = tokio::time::timeout(Duration::from_secs(30), feed.next())
            .await
            .expect("no team event within 30 s")
            .unwrap();
        if event.seq == 3 {
            tester = event.subject["delivered"][0].as_str().map(str::to_owned);
        }
        events.push(event);
    }
    let tester = tester.expect("the lead's brief reached the member");
    let mut tester_events = kernel
        .subscribe(&main_branch(&tester), Cursor::After(0))
        .unwrap();
    said_then_ended(&mut tester_events, PRIVATE[3]).await;
    said_then_ended(&mut lead_events, "ok").await;

    // The report asks the person, so the team's row asks too until the person answers.
    let rows = kernel
        .list_sessions(&SessionQuery::default())
        .unwrap()
        .sessions;
    assert_eq!(rows.len(), 1, "members never get rows of their own");
    let row = &rows[0];
    assert_eq!(
        (row.uid.as_str(), row.title.as_str()),
        (lead.as_str(), "plan the work")
    );
    assert_eq!(row.status, SessionStatus::AsksYou);
    assert_eq!(row.preview, "public report");
    let listing = row.team.as_ref().unwrap();
    assert_eq!((listing.id, listing.members), (team, 2));
    assert_eq!(listing.last_from.as_deref(), Some(tester.as_str()));

    let view = snapshot(&kernel, team);
    let report = view["main"][1]["message"].as_i64().unwrap();
    let ack = kernel
        .dispatch(KernelCommand::Post {
            op: op("answer"),
            team,
            targets: vec![tester.clone()],
            body: "use the cache".to_owned(),
            reply_to: Some(report),
            needs_reply: false,
        })
        .await
        .unwrap();
    said_then_ended(&mut tester_events, PRIVATE[4]).await;
    let replay = kernel
        .dispatch(KernelCommand::Post {
            op: op("answer"),
            team,
            targets: vec![tester.clone()],
            body: "use the cache".to_owned(),
            reply_to: Some(report),
            needs_reply: false,
        })
        .await
        .unwrap();
    assert!(replay.duplicate);
    assert_eq!(replay.result, ack.result);
    let row = kernel
        .list_sessions(&SessionQuery::default())
        .unwrap()
        .sessions
        .remove(0);
    assert_eq!(row.status, SessionStatus::Idle);
    assert_eq!(row.preview, "use the cache");
    assert_eq!(row.team.as_ref().unwrap().last_from, None);

    // The main view holds the person's posts and the report. The rest is activity.
    let view = snapshot(&kernel, team);
    let posts = |part: &str| -> Vec<(Value, Value, Value)> {
        view[part]
            .as_array()
            .unwrap()
            .iter()
            .map(|post| {
                (
                    post["from"].clone(),
                    post["to"].clone(),
                    post["body"].clone(),
                )
            })
            .collect()
    };
    assert_eq!(
        posts("main"),
        [
            (Value::Null, json!("lead"), json!("plan the work")),
            (json!(tester), json!("user"), json!("public report")),
            (Value::Null, json!(tester), json!("use the cache")),
        ]
    );
    assert_eq!(view["main"][2]["reply_to"], report);
    assert_eq!(
        posts("activity"),
        [
            (json!(lead), json!(tester), json!("check the build")),
            (json!(tester), json!("lead"), json!("progress update")),
        ]
    );
    let page = view.to_string();
    for text in PRIVATE {
        assert!(!page.contains(text), "{text} in {page}");
    }

    // The events name every post once, a person's without a sender, and never carry text.
    while events.len() < view["last_seq"].as_u64().unwrap() as usize {
        events.push(feed.next().await.unwrap());
    }
    let posts: Vec<_> = events
        .iter()
        .filter(|event| event.kind == "post")
        .map(|event| event.subject["from"].clone())
        .collect();
    assert_eq!(
        posts,
        [
            Value::Null,
            json!(lead),
            json!(tester),
            json!(tester),
            Value::Null
        ]
    );
    let wire = serde_json::to_string(&events).unwrap();
    for text in PRIVATE.iter().chain(&[
        "plan the work",
        "check the build",
        "public report",
        "progress update",
        "use the cache",
    ]) {
        assert!(!wire.contains(text), "{text} in {wire}");
    }

    // A tool post is bound to the call that made it, and a person's post to no call.
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let sources: Vec<(String, Option<String>, Option<String>)> = conn
        .prepare(
            "SELECT m.body, s.uid, json_extract(n.meta_json, '$.tool') FROM message m
             LEFT JOIN node n ON n.id = m.source_node LEFT JOIN session s ON s.id = n.session_id
             ORDER BY m.id",
        )
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let start = Some("start_member".to_owned());
    let send = Some("send".to_owned());
    assert_eq!(
        sources,
        [
            ("plan the work".to_owned(), None, None),
            ("check the build".to_owned(), Some(lead.clone()), start),
            (
                "public report".to_owned(),
                Some(tester.clone()),
                send.clone()
            ),
            ("progress update".to_owned(), Some(tester.clone()), send),
            ("use the cache".to_owned(), None, None),
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn copy_path_starts_in_ask() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    let elsewhere = dir.path().join("elsewhere");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::create_dir_all(&elsewhere).unwrap();
    let workspace = workspace.to_string_lossy().into_owned();
    let elsewhere = elsewhere.to_string_lossy().into_owned();

    // A host that opens full access starts a team with the full preset.
    let permits = Arc::new(Semaphore::new(1));
    let model: Arc<dyn Model> = Arc::new(Gated(permits.clone()));
    let full = SessionKernel::start_with_plugin_host(
        KernelConfig {
            data_dir: dir.path().join("data"),
            model: model.clone(),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        },
        Arc::new(PluginHost::new(
            Arc::new(TrustStore::default()),
            SandboxPolicy::danger_full_access(),
        )),
    )
    .unwrap();
    let ack = full
        .dispatch(KernelCommand::CreateTeam {
            op: op("start"),
            workspace: workspace.clone(),
            preset: TeamPreset::Full,
            brief: "plan the release".to_owned(),
        })
        .await
        .unwrap();
    let (team, lead) = team_of(&ack);
    let lead_addr = main_branch(&lead);
    let mut events = full.subscribe(&lead_addr, Cursor::After(0)).unwrap();
    said_then_ended(&mut events, "done").await;

    // A host that asks copies the lead's path. The copy is a plain session that asks too.
    let kernel =
        builtin::start_kernel(dir.path().join("data"), model, PermissionMode::Ask, None).unwrap();
    let source = kernel.snapshot(&lead_addr).unwrap();
    let brief = source.nodes[0].id;
    let copy = |op_id: &str, node: i64, cwd: &str| KernelCommand::CopyPath {
        addr: lead_addr.clone(),
        op: op(op_id),
        node,
        cwd: cwd.to_owned(),
    };
    let first = kernel
        .dispatch(copy("copy", brief, &elsewhere))
        .await
        .unwrap();
    assert!(!first.duplicate);
    let session = first.result.as_ref().unwrap()["session"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(session, lead);
    let copied = kernel.snapshot(&main_branch(&session)).unwrap();
    let permissions = serde_json::to_value(copied.permissions).unwrap();
    assert_eq!(permissions["mode"], "ask", "{permissions}");
    let bodies: Vec<_> = copied.nodes.iter().map(|node| node.body.clone()).collect();
    assert_eq!(bodies, ["plan the release"]);
    assert!(copied.run.is_none());

    // The copy has no member row, post, wait, run or grant, and the team never lists it.
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let left: Vec<i64> = conn
        .query_row(
            "SELECT s.id,
                (SELECT count(*) FROM member WHERE session_id = s.id),
                (SELECT count(*) FROM delivery WHERE recipient = s.id),
                (SELECT count(*) FROM message m JOIN node n ON n.id = m.source_node
                    WHERE n.session_id = s.id),
                (SELECT count(*) FROM run WHERE session_id = s.id),
                (SELECT count(*) FROM exec e JOIN node n ON n.id = e.call_node_id
                    WHERE n.session_id = s.id),
                (SELECT count(*) FROM session_kv WHERE session_id = s.id),
                s.workspace_root = ?2
             FROM session s WHERE s.uid = ?1",
            rusqlite::params![
                session,
                std::fs::canonicalize(&elsewhere).unwrap().to_string_lossy()
            ],
            |row| (1..8).map(|index| row.get(index)).collect(),
        )
        .unwrap();
    assert_eq!(left, [0, 0, 0, 0, 0, 0, 1]);
    let view = snapshot(&kernel, team);
    assert_eq!(view["members"].as_array().unwrap().len(), 1);
    assert!(!view.to_string().contains(&session));

    // A replay returns the same copy. Another request under the op conflicts.
    let replay = kernel
        .dispatch(copy("copy", brief, &elsewhere))
        .await
        .unwrap();
    assert!(replay.duplicate);
    assert_eq!(replay.result, first.result);
    let err = kernel
        .dispatch(copy("copy", brief, &workspace))
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::Conflict(_)), "{err}");

    // A node of another session is not on this path, and nothing is copied.
    let other = kernel
        .dispatch(KernelCommand::CreateTeam {
            op: op("other"),
            workspace: workspace.clone(),
            preset: TeamPreset::WorkspaceWrite,
            brief: "another plan".to_owned(),
        })
        .await
        .unwrap();
    let (_, other_lead) = team_of(&other);
    let other_node = kernel.snapshot(&main_branch(&other_lead)).unwrap().nodes[0].id;
    let sessions = |conn: &rusqlite::Connection| -> i64 {
        conn.query_row("SELECT count(*) FROM session", [], |row| row.get(0))
            .unwrap()
    };
    let before = sessions(&conn);
    for (command, code) in [
        (copy("foreign", other_node, &elsewhere), "not_found"),
        (copy("relative", brief, "relative/dir"), "invalid"),
        (
            KernelCommand::CopyPath {
                addr: main_branch("missing"),
                op: op("missing"),
                node: brief,
                cwd: elsewhere.clone(),
            },
            "not_found",
        ),
    ] {
        let err = kernel.dispatch(command).await.unwrap_err();
        assert_eq!(err.code(), code, "{err}");
    }
    assert_eq!(sessions(&conn), before);

    // The source goes on: its path is unchanged and only its log records the copy.
    let after = kernel.snapshot(&lead_addr).unwrap();
    assert_eq!(
        (after.head, after.nodes.len()),
        (source.head, source.nodes.len())
    );
}

/// The lead starts a member with `copy: true`; the member edits `notes.txt` and creates `added.txt`.
struct CopyTeam;

impl Model for CopyTeam {
    fn family(&self) -> &str {
        "copy-team"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            Ok(match request.messages.last() {
                Some(Message::User { text: input, .. }) if input == "start copy" => call(
                    "start",
                    "start_member",
                    json!({ "name": "editor", "brief": "edit notes", "copy": true }),
                    "",
                ),
                Some(Message::User { text: input, .. }) if input.ends_with("edit notes") => {
                    ModelTurn {
                        tool_calls: vec![
                            ToolCallReq {
                                call_id: "w1".to_owned(),
                                name: "write".to_owned(),
                                args: json!({ "path": "notes.txt", "content": "one\nthree\n" }),
                                thought: None,
                            },
                            ToolCallReq {
                                call_id: "w2".to_owned(),
                                name: "write".to_owned(),
                                args: json!({ "path": "added.txt", "content": "hello\n" }),
                                thought: None,
                            },
                        ],
                        ..ModelTurn::default()
                    }
                }
                Some(Message::ToolResult { .. }) | Some(Message::User { .. }) => text("done"),
                other => panic!("unexpected input {other:?}"),
            })
        })
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn start_member_copy_isolates_workspace_and_exports_patch() {
    let dir = tempfile::tempdir().unwrap();
    let workspace_path = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace_path).unwrap();
    std::fs::write(workspace_path.join("notes.txt"), "one\ntwo\n").unwrap();
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(CopyTeam),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let workspace = workspace_path.to_string_lossy().into_owned();
    let (team, lead) = team_of(&create(&kernel, "start", &workspace, "start copy").await);
    let mut lead_events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();
    said_then_ended(&mut lead_events, "done").await;

    let view = snapshot(&kernel, team);
    let editor = view["members"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["session"] != lead)
        .expect("editor member created")["session"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut editor_events = kernel
        .subscribe(&main_branch(&editor), Cursor::After(0))
        .unwrap();
    said_then_ended(&mut editor_events, "done").await;

    // The member got its own copy root and did not touch the shared workspace.
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let member_root: String = conn
        .query_row(
            "SELECT workspace_root FROM session WHERE uid = ?1",
            [&editor],
            |row| row.get(0),
        )
        .unwrap();
    let expected_root = dir
        .path()
        .join("data")
        .canonicalize()
        .unwrap()
        .join("team-copies")
        .join(&editor)
        .join("root");
    assert_eq!(Path::new(&member_root), expected_root);
    assert_eq!(
        std::fs::read_to_string(workspace_path.join("notes.txt")).unwrap(),
        "one\ntwo\n"
    );
    assert!(!workspace_path.join("added.txt").exists());
    assert_eq!(
        std::fs::read_to_string(expected_root.join("notes.txt")).unwrap(),
        "one\nthree\n"
    );
    assert_eq!(
        std::fs::read_to_string(expected_root.join("added.txt")).unwrap(),
        "hello\n"
    );

    // A second team must not read this member's patch.
    let (other_team, other_lead) = team_of(&create(&kernel, "other", &workspace, "idle").await);
    let mut other_events = kernel
        .subscribe(&main_branch(&other_lead), Cursor::After(0))
        .unwrap();
    said_then_ended(&mut other_events, "done").await;

    // TeamSnapshot exposes lead name, external_leads, and member copy changes;
    // PathSnapshot exposes read-only member metadata for team members and omits it otherwise.
    kernel
        .update_session(
            &lead,
            vf_harness::kernel::sessions::SessionUpdate {
                expected_meta_rev: 0,
                title: Some("Alpha Team".to_owned()),
                archived: None,
                cwd: None,
            },
        )
        .unwrap();
    let team_snap = snapshot(&kernel, team);
    assert_eq!(team_snap["name"], "Alpha Team");
    let changes = team_snap["changes"].as_array().unwrap();
    assert!(
        changes
            .iter()
            .any(|row| row["path"] == "added.txt" && row["kind"] == "added" && row["member"] == "editor"),
        "expected added.txt in changes: {changes:?}"
    );
    assert!(
        changes
            .iter()
            .any(|row| row["path"] == "notes.txt" && row["kind"] == "modified" && row["member"] == "editor"),
        "expected notes.txt in changes: {changes:?}"
    );
    let external = team_snap["external_leads"].as_array().unwrap();
    assert_eq!(external.len(), 1);
    assert_eq!(external[0]["team"], other_team);
    assert_eq!(external[0]["lead_session"], other_lead);
    assert_eq!(external[0]["receive_external"], true);

    let editor_path = serde_json::to_value(kernel.snapshot(&main_branch(&editor)).unwrap()).unwrap();
    assert_eq!(
        editor_path["member"],
        json!({
            "team_id": team,
            "team_name": "Alpha Team",
            "session_uid": editor,
            "name": "editor",
            "lead": false,
            "status": "active",
        })
    );
    let lead_path = serde_json::to_value(kernel.snapshot(&main_branch(&lead)).unwrap()).unwrap();
    assert_eq!(lead_path["member"]["lead"], true);
    assert_eq!(lead_path["member"]["team_id"], team);
    let solo = kernel
        .open(
            workspace_path.clone(),
            vf_harness::kernel::HostInjection::default(),
        )
        .await
        .unwrap();
    let solo_path = serde_json::to_value(kernel.snapshot(&solo).unwrap()).unwrap();
    assert!(solo_path.get("member").is_none());

    // The HTTP patch route returns unified diff for the member and 404 for non-members or no-copy.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, vf_harness::front::web::router(kernel))
            .await
            .unwrap();
    });
    let client = reqwest::Client::new();

    let resp = client
        .get(format!(
            "http://{addr}/v1/teams/{team}/members/{editor}/patch"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/plain; charset=utf-8")
    );
    let patch = resp.text().await.unwrap();
    let expected_patch = concat!(
        "diff --git a/added.txt b/added.txt\n",
        "new file mode 100644\n",
        "--- /dev/null\n",
        "+++ b/added.txt\n",
        "@@ -0,0 +1,1 @@\n",
        "+hello\n",
        "diff --git a/notes.txt b/notes.txt\n",
        "--- a/notes.txt\n",
        "+++ b/notes.txt\n",
        "@@ -1,2 +1,2 @@\n",
        " one\n",
        "-two\n",
        "+three\n",
    );
    assert_eq!(patch, expected_patch);

    for url in [
        format!("http://{addr}/v1/teams/{other_team}/members/{editor}/patch"),
        format!("http://{addr}/v1/teams/99999/members/{editor}/patch"),
        format!("http://{addr}/v1/teams/{team}/members/{lead}/patch"),
        format!("http://{addr}/v1/teams/{team}/members/non-existent/patch"),
    ] {
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::NOT_FOUND, "{url}");
    }

    server.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn start_member_copy_failure_creates_no_member() {
    let dir = tempfile::tempdir().unwrap();
    let workspace_path = dir.path().join("workspace");
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&workspace_path).unwrap();
    let kernel = builtin::start_kernel(
        data_dir.clone(),
        Arc::new(CopyTeam),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    // Block `team-copies` with a regular file so `prepare_copy` fails.
    std::fs::write(data_dir.join("team-copies"), "not a directory").unwrap();

    let workspace = workspace_path.to_string_lossy().into_owned();
    let (team, lead) = team_of(&create(&kernel, "start", &workspace, "start copy").await);
    let mut lead_events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();
    said_then_ended(&mut lead_events, "done").await;

    // The tool call failed and no member or session was created.
    let snap = kernel.snapshot(&main_branch(&lead)).unwrap();
    let result = snap
        .nodes
        .iter()
        .find(|node| node.kind == vf_harness_proto::tree::NodeKind::ToolResult)
        .expect("start_member tool result");
    let meta = result.meta.as_ref().expect("tool result meta");
    assert_eq!(meta["is_error"], true);
    assert_eq!(meta["status"], "failed");

    let conn = db::open(&data_dir.join("harness.sqlite")).unwrap();
    let counts: (i64, i64) = conn
        .query_row(
            "SELECT (SELECT count(*) FROM session), (SELECT count(*) FROM member)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(counts, (1, 1));
    assert_eq!(
        snapshot(&kernel, team)["members"].as_array().unwrap().len(),
        1
    );
}
