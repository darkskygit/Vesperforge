//! Contracts for the commands a person gives a team: start it, post to it, stop its runs and
//! copy a member's path into a session of its own.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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
use vf_harness_proto::team::TeamEvent;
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

struct ParseThenHold {
    release: Semaphore,
    attempted: AtomicBool,
}

impl Model for ParseThenHold {
    fn family(&self) -> &str {
        "parse-then-hold"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            if self.attempted.swap(true, Ordering::Relaxed) {
                return std::future::pending().await;
            }
            self.release.acquire().await.unwrap().forget();
            Err(ModelError {
                kind: "output_parse_error".into(),
                message: "incomplete tool call".into(),
            })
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
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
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
    events
        .next()
        .await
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

#[tokio::test(start_paused = true)]
async fn stop_snapshot_accepts_an_older_epoch_of_the_same_run() {
    let dir = tempfile::tempdir().unwrap();
    let model = Arc::new(ParseThenHold {
        release: Semaphore::new(0),
        attempted: AtomicBool::new(false),
    });
    let (kernel, workspace) = kernel(dir.path(), model.clone());
    let first = create(&kernel, "start", &workspace, "plan the release").await;
    let (team, lead) = team_of(&first);
    let old = run_of(&snapshot(&kernel, team), &lead).unwrap();
    let mut events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();
    model.release.add_permits(1);
    loop {
        if let ServerEvent::RunState {
            run_id,
            epoch,
            phase: RunPhase::Running,
            ..
        } = events.next().await.expect("the event stream closed").ev
            && run_id == old.0
            && epoch > old.1 as u64
        {
            break;
        }
    }
    let bumped = run_of(&snapshot(&kernel, team), &lead).unwrap();
    assert_eq!(bumped, (old.0, old.1 + 1));
    for invalid in [0, bumped.1 + 1] {
        let skipped = kernel
            .dispatch(stop(team, &lead, (old.0, invalid)))
            .await
            .unwrap();
        let target = &skipped.result.unwrap()["targets"][0];
        assert_eq!(target["status"], "skipped");
        assert_eq!(target["reason"], "the epoch differs");
    }
    let stopped = kernel.dispatch(stop(team, &lead, old)).await.unwrap();
    assert_eq!(stopped.status.as_deref(), Some("stopping"));
    assert_eq!(stopped.result.unwrap()["targets"][0]["status"], "stopping");
    loop {
        let event = events.next().await.expect("the event stream closed");
        if let ServerEvent::RunState { run_id, phase, .. } = event.ev
            && run_id == old.0
            && phase != RunPhase::Running
        {
            assert_eq!(phase, RunPhase::Aborted);
            break;
        }
    }
    assert_eq!(run_of(&snapshot(&kernel, team), &lead), None);
}

#[cfg(unix)]
#[tokio::test]
async fn create_team_through_symlink_reuses_the_opened_session() {
    use vf_harness::kernel::HostInjection;

    let dir = tempfile::tempdir().unwrap();
    let (kernel, workspace) = kernel(dir.path(), Arc::new(Gated(Arc::new(Semaphore::new(1)))));
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&workspace, &link).unwrap();
    let link = link.to_string_lossy().into_owned();
    let launchpad = kernel
        .open(workspace.clone().into(), HostInjection::default())
        .await
        .unwrap();
    let start = |workspace: &str| KernelCommand::CreateTeam {
        op: op("start"),
        workspace: workspace.to_owned(),
        preset: TeamPreset::WorkspaceWrite,
        brief: "plan the release".to_owned(),
        selection: None,
        session_uid: Some(launchpad.session.clone()),
        attachments: Vec::new(),
    };
    let ack = kernel.dispatch(start(&link)).await.unwrap();
    let (_, lead) = team_of(&ack);
    assert_eq!(lead, launchpad.session);
    let mut events = kernel
        .subscribe(&main_branch(&lead), Cursor::After(0))
        .unwrap();
    said_then_ended(&mut events, "done").await;

    // The lead keeps the canonical root, and a replay through the real path is the same team.
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let root: String = conn
        .query_row(
            "SELECT workspace_root FROM session WHERE uid = ?1",
            [&lead],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        root,
        std::fs::canonicalize(&workspace).unwrap().to_string_lossy()
    );
    let replay = kernel.dispatch(start(&workspace)).await.unwrap();
    assert!(replay.duplicate);
    assert_eq!(replay.result, ack.result);
}

#[tokio::test]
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
            selected_ids: Vec::new(),
            attachments: Vec::new(),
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
        let event = journal_next(&mut feed).await;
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
        closed_runs[0],
        json!({ "member": lead, "run": old.0, "status": "done" })
    );
    assert_eq!(closed_runs[1]["member"], lead);
    assert_eq!(closed_runs[1]["run"], new.0);
    assert_eq!(closed_runs[1]["status"], "aborted");
    assert_eq!(closed_runs[1]["entry"]["status"], "aborted");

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
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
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

#[tokio::test]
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
        let event = journal_next(&mut feed).await;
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
            selected_ids: Vec::new(),
            attachments: Vec::new(),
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
            selected_ids: Vec::new(),
            attachments: Vec::new(),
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

    // The events carry committed posts. A person's post has no sender.
    while events.len() < view["last_seq"].as_u64().unwrap() as usize {
        if let Some(TeamEvent::Journal(event)) = feed.next().await {
            events.push(event);
        }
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
    for text in PRIVATE {
        assert!(!wire.contains(text), "{text} in {wire}");
    }
    assert!(wire.contains("public report"));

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

#[tokio::test]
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
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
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
            selection: None,
            session_uid: None,
            attachments: Vec::new(),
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

#[tokio::test]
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
                force: false,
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

#[tokio::test]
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

struct TeamContractModel {
    catalog: vf_harness::kernel::model::ModelCatalog,
    member_gate: Semaphore,
    assignment_gate: Semaphore,
}

impl Model for TeamContractModel {
    fn family(&self) -> &str {
        "team-test"
    }

    fn catalog(&self) -> Option<&vf_harness::kernel::model::ModelCatalog> {
        Some(&self.catalog)
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let system: Vec<_> = request.messages.iter().filter_map(|message| match message {
                Message::System { text } => Some(text.as_str()),
                _ => None,
            }).collect();
            let is_lead = system.iter().any(|text| text.starts_with("Team role: lead."));
            assert!(!system.iter().any(|text| text.contains("Team member identity:")));
            let first_user = request.messages.iter().find_map(|message| match message {
                Message::User { text, .. } => Some(text.as_str()),
                _ => None,
            });
            let writer = first_user.is_some_and(|text| {
                text.starts_with("<system-reminder>\nTeam member identity: writer.")
            });
            let selection = request.selection.as_ref().unwrap();
            assert_eq!(selection.model, if writer { "alternate" } else { "selected" });
            assert_eq!(selection.effort.as_str(), if writer { "low" } else { "high" });
            if is_lead {
                assert!(system.iter().any(|text| text.contains("invisible to the user")
                    && text.contains("copy: true") && text.contains("member_diff")));
            } else {
                assert!(system.iter().any(|text| text.contains("do not rewrite") && text.contains("reply_to")));
            }
            Ok(match request.messages.last() {
                Some(Message::User { text: input, .. }) if input.ends_with("Coordinate the release") => {
                    call(
                        "start",
                        "start_member",
                        json!({"members": [
                            {"name": "Tester", "role": "Verify the release", "brief": "Check the result"},
                            {"name": "Writer", "role": "Edit the notes", "brief": "Write the notes\nDetails",
                             "copy": true, "selection": {"model": "alternate", "effort": "low"}}
                        ]}),
                        "",
                    )
                }
                Some(Message::User { text: input, .. }) if input.ends_with("Check the result") => {
                    call("check-write", "write", json!({"path": "check.txt", "content": "checked\n"}), "")
                }
                Some(Message::ToolResult { call_id, is_error, .. }) if call_id == "check-write" => {
                    assert!(!is_error);
                    text("available")
                }
                Some(Message::User { text: input, .. })
                    if input.ends_with("Write the notes\nDetails") =>
                {
                    assert!(input.starts_with(
                        "<system-reminder>\nTeam member identity: writer. Your responsibilities: Edit the notes.\n</system-reminder>\n\n"
                    ));
                    call(
                        "write",
                        "write",
                        json!({"path": "notes.txt", "content": "first\nsecond\n"}),
                        "",
                    )
                }
                Some(Message::User { text: input, .. }) if input.ends_with("Check the gate") => {
                    assert!(input.starts_with("Message #") && input.contains("from lead ("));
                    self.member_gate.acquire().await.unwrap().forget();
                    text("finished without replying")
                }
                Some(Message::User { text: input, .. })
                    if input.contains("[System: member tester ended run") =>
                {
                    call(
                        "question",
                        "send",
                        json!({"to": "user", "body": "Ship this build?", "needs_reply": true,
                            "options": [{"id": "ship", "label": "Ship"}, {"id": "hold", "label": "Hold", "detail": "Wait for review"}]}),
                        "",
                    )
                }
                Some(Message::User { text: input, .. }) if input.contains("(selected ship)") => {
                    call("retire", "retire_member", json!({"member": "TESTER"}), "")
                }
                Some(Message::ToolResult { call_id, is_error, content }) if call_id == "retire" => {
                    assert!(!is_error, "{content}");
                    assert_eq!(serde_json::from_str::<Value>(content).unwrap()["status"], "exited");
                    text("decision received")
                }
                Some(Message::ToolResult { call_id, is_error, .. }) if call_id == "write" => {
                    assert!(!is_error);
                    call("start-job", "job_start", json!({"command": "printf ready"}), "")
                }
                Some(Message::ToolResult { call_id, content, is_error }) if call_id == "start-job" => {
                    assert!(!is_error, "{content}");
                    let job: Value = serde_json::from_str(content).unwrap();
                    call("wait-job", "job_wait", json!({"job_id": job["job_id"]}), "")
                }
                Some(Message::ToolResult { call_id, content, is_error }) if call_id == "wait-job" => {
                    assert!(!is_error && content.contains("ready"), "{content}");
                    call("list-jobs", "job_list", json!({}), "")
                }
                Some(Message::ToolResult { call_id, content, is_error }) if call_id == "list-jobs" => {
                    assert!(!is_error, "{content}");
                    let list: Value = serde_json::from_str(content).unwrap();
                    call("stop-job", "job_stop", json!({"job_id": list["jobs"][0]["job_id"]}), "")
                }
                Some(Message::ToolResult { call_id, is_error, .. }) if call_id == "stop-job" => {
                    assert!(!is_error);
                    text("notes written")
                }
                Some(Message::ToolResult { content, .. }) if content.contains("\"members\"") => {
                    self.assignment_gate.acquire().await.unwrap().forget();
                    call(
                        "assign",
                        "send",
                        json!({"to": "TESTER", "body": "Check the gate", "needs_reply": true}),
                        "",
                    )
                }
                Some(Message::ToolResult { content, .. })
                    if content.contains("\"deliveries\"") || content.contains("\"user\"") =>
                {
                    let receipt: Value = serde_json::from_str(content).unwrap();
                    call(
                        "wait",
                        "wait_for",
                        json!({"message": receipt["message"]}),
                        "",
                    )
                }
                Some(Message::ToolResult { .. }) => text("notes written"),
                other => panic!("unexpected team input {other:?}"),
            })
        })
    }
}

async fn journal_next(
    feed: &mut vf_harness::kernel::TeamStream,
) -> vf_harness_proto::team::TeamJournalEvent {
    loop {
        if let TeamEvent::Journal(event) = feed.next().await.expect("the team stream closed") {
            return event;
        }
    }
}

fn check_team_fixture(mut snapshot: Value, members: &[(&str, &str)], fixture: &str, expected: &str) {
    fn normalize(value: &mut Value, members: &[(&str, &str)]) {
        match value {
            Value::String(text) => {
                let mut parts = text.split(',').map(|part| {
                    members.iter().find(|(uid, _)| part == *uid).map_or(part, |(_, label)| label)
                });
                if let Some(first) = parts.next() {
                    *text = std::iter::once(first).chain(parts).collect::<Vec<_>>().join(",");
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| normalize(item, members)),
            Value::Object(fields) => {
                for (key, value) in fields {
                    if key == "wave_started_ms" {
                        *value = json!(FIXTURE_EPOCH_MS);
                    } else if key == "last_seq" || (key == "context_used" && value.is_number()) {
                        *value = json!(0);
                    } else {
                        normalize(value, members);
                    }
                }
            }
            _ => {}
        }
    }

    const FIXTURE_EPOCH_MS: i64 = 1_781_532_000_000;
    let mut latest = FIXTURE_EPOCH_MS;
    for feed in ["main", "activity"] {
        let mut previous = None;
        for entry in snapshot[feed].as_array_mut().unwrap() {
            // Global commit numbers vary with member scheduling. Check order while
            // keeping the published fixtures readable by clients that omit sequence.
            if let Some(seq) = entry.as_object_mut().unwrap().remove("seq") {
                let seq = seq.as_u64().unwrap();
                assert!(previous.is_none_or(|previous| seq > previous), "{fixture}: {feed}");
                previous = Some(seq);
            }
            if let Some(id) = entry["message"].as_i64() {
                let at = FIXTURE_EPOCH_MS + 1000 * id;
                latest = latest.max(at);
                entry["created_ms"] = json!(at);
            }
        }
    }
    for (index, entry) in snapshot["main"].as_array_mut().unwrap().iter_mut().enumerate() {
        if entry.get("at_ms").is_some() {
            latest += 1000;
            entry["at_ms"] = json!(latest);
        }
        if entry["run"].as_i64().is_some_and(|run| run > 0) {
            entry["run"] = json!(200 + index);
        }
    }
    for (index, member) in snapshot["members"].as_array_mut().unwrap().iter_mut().enumerate() {
        if let Some(activity) = member["activity"].as_object_mut() {
            latest += 1000;
            activity.insert("started_ms".to_owned(), json!(latest));
        }
        if let Some(run) = member["run"].as_object_mut() {
            run.insert("id".to_owned(), json!(100 + index));
        }
    }
    normalize(&mut snapshot, members);
    let rendered = format!("{}\n", serde_json::to_string_pretty(&snapshot).unwrap());
    if let Some(dir) = std::env::var_os("VF_TEAM_FIXTURE_DIR") {
        std::fs::write(std::path::PathBuf::from(dir).join(fixture), rendered).unwrap();
    } else {
        assert_eq!(rendered, expected, "{fixture}");
    }
}

async fn snapshot_when(
    kernel: &SessionKernel, team: i64, ready: impl Fn(&Value) -> bool,
) -> Value {
    let mut feed = kernel.subscribe_team(team, 0).unwrap();
    loop {
        let view = snapshot(kernel, team);
        if ready(&view) {
            return view;
        }
        feed.next().await.expect("the team stream closed before the fixture state");
    }
}

fn member_view<'a>(snapshot: &'a Value, uid: &str) -> &'a Value {
    snapshot["members"].as_array().unwrap().iter()
        .find(|member| member["session"] == uid).unwrap()
}

#[tokio::test]
async fn team_contract_uses_real_commands_and_delivers_a_system_reply() {
    use vf_harness::kernel::model::{Effort, ModelCatalog, ModelSelection};
    use vf_harness::kernel::{HostInjection, sessions::SessionUpdate};
    use vf_harness_proto::team::{TeamPatchState, TeamSnapshot};

    let dir = tempfile::tempdir().unwrap();
    let model = Arc::new(TeamContractModel {
        catalog: ModelCatalog::new(
            vec![
                "default".to_owned(),
                "selected".to_owned(),
                "alternate".to_owned(),
            ],
            |_| vec![Effort::Low, Effort::High],
        )
        .unwrap(),
        member_gate: Semaphore::new(0),
        assignment_gate: Semaphore::new(0),
    });
    let (kernel, workspace) = kernel(dir.path(), model.clone());
    let launchpad = kernel
        .open(workspace.clone().into(), HostInjection::default())
        .await
        .unwrap();
    let start = KernelCommand::CreateTeam {
        op: op("coordinate"),
        workspace: workspace.clone(),
        preset: TeamPreset::WorkspaceWrite,
        brief: "Coordinate the release".to_owned(),
        selection: Some(ModelSelection {
            model: "selected".to_owned(),
            effort: Effort::High,
        }),
        session_uid: Some(launchpad.session.clone()),
        attachments: Vec::new(),
    };
    let ack = kernel.dispatch(start.clone()).await.unwrap();
    let (team, lead) = team_of(&ack);
    assert_eq!(lead, launchpad.session);
    assert!(kernel.dispatch(start).await.unwrap().duplicate);
    let mut feed = kernel.subscribe_team(team, 0).unwrap();
    snapshot_when(&kernel, team, |view| view["members"].as_array().unwrap().len() == 3).await;
    let before = kernel.team_snapshot(team).unwrap();
    let tester = before.members.iter().find(|member| member.name == "tester").unwrap();
    let tester_uid = tester.session.clone();
    let writer = before.members.iter().find(|member| member.name == "writer").unwrap().session.clone();
    assert_eq!(tester.model.as_deref(), Some("selected"));
    assert!(!tester.has_copy);
    assert_eq!(tester.patch_state, TeamPatchState::Clean);
    for (uid, finished) in [(&tester_uid, "available"), (&writer, "notes written")] {
        let mut events = kernel.subscribe(&main_branch(uid), Cursor::After(0)).unwrap();
        said_then_ended(&mut events, finished).await;
    }
    model.assignment_gate.add_permits(1);
    loop {
        let event = journal_next(&mut feed).await;
        if event.kind == "wait" {
            assert_eq!(event.subject["target"], tester_uid);
            break;
        }
    }
    let ids = [(&*lead, "s-lead"), (&*tester_uid, "s-tester"), (&*writer, "s-writer")];
    let expected_meta_rev = kernel
        .list_sessions(&SessionQuery::default())
        .unwrap()
        .sessions[0]
        .meta_rev;
    let archive = |expected_meta_rev, archived, force| SessionUpdate {
        expected_meta_rev,
        title: None,
        archived: Some(archived),
        force,
        cwd: None,
    };
    assert_eq!(
        kernel
            .update_session(&lead, archive(expected_meta_rev, true, false))
            .unwrap_err()
            .code(),
        "run_active"
    );

    let running = snapshot_when(&kernel, team, |view| {
        member_view(view, &tester_uid)["activity"]["kind"] == "thinking"
            && member_view(view, &tester_uid)["run"]["status"] == "running"
            && member_view(view, &writer)["activity"].is_null()
            && member_view(view, &lead)["activity"]["kind"] == "waiting"
            && member_view(view, &lead)["run"].is_null()
    }).await;
    let tester_view = member_view(&running, &tester_uid);
    assert_eq!(tester_view["diff_stats"]["files"], 1);
    assert_eq!(tester_view["patch_state"], "clean");
    let mut pulse_feed = kernel.subscribe_team(team, before.last_seq).unwrap();
    loop {
        if let TeamEvent::MemberActivity(event) =
            pulse_feed.next().await.expect("the team stream closed")
            && event.subject.session_uid == tester_uid && event.subject.activity.is_some()
        {
            assert_eq!(event.subject.member, "tester");
            break;
        }
    }
    check_team_fixture(running, &ids, "running-pulse.json",
        include_str!("../../../web/fixtures/team/running-pulse.json"));
    model.member_gate.add_permits(1);
    let question = loop {
        let event = journal_next(&mut feed).await;
        if event.kind == "wait" && event.subject["target"] == "user" {
            break event.subject["request_id"].as_i64().unwrap();
        }
    };
    loop {
        let event = journal_next(&mut feed).await;
        if event.kind == "run_closed" && event.subject["member"] == lead {
            break;
        }
    }
    let raw = snapshot_when(&kernel, team, |view| {
        member_view(view, &tester_uid)["activity"].is_null()
            && member_view(view, &lead)["activity"]["kind"] == "waiting"
            && view["members"].as_array().unwrap().iter().all(|member| member["run"].is_null())
    }).await;
    assert_eq!(raw["preset"], "workspace_write");
    assert!(raw["allow_full_preset"].is_boolean());
    let view: TeamSnapshot = serde_json::from_value(raw.clone()).unwrap();
    assert_eq!(serde_json::to_value(view).unwrap(), raw);
    let writer_view = raw["members"]
        .as_array()
        .unwrap()
        .iter()
        .find(|member| member["session"] == writer)
        .unwrap();
    assert_eq!(writer_view["role"], "Edit the notes");
    assert_eq!(writer_view["brief_summary"], "Write the notes");
    assert_eq!(writer_view["model"], "alternate");
    assert_eq!(
        writer_view["diff_stats"],
        json!({"files": 1, "added": 2, "removed": 0})
    );
    assert_eq!(writer_view["patch_state"], "pending");
    assert_eq!(
        raw["changes"].as_array().unwrap().iter().find(|change| change["session"] == writer).unwrap().clone(),
        json!({"session": writer, "member": "writer", "path": "notes.txt", "kind": "added"})
    );
    let question_view = raw["main"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["message"] == question)
        .unwrap();
    assert_eq!(
        question_view["options"],
        json!([
            {"id": "ship", "label": "Ship"}, {"id": "hold", "label": "Hold", "detail": "Wait for review"}
        ])
    );
    assert_eq!(question_view["answered"], false);
    assert!(raw["activity"].as_array().unwrap().iter().any(|entry| {
        entry["from"] == tester_uid
            && entry["body"]
                .as_str()
                .is_some_and(|body| body.contains("without replying"))
    }));

    check_team_fixture(raw, &ids, "member-question.json",
        include_str!("../../../web/fixtures/team/member-question.json"));

    let reply = |id: &str, selected: &str| KernelCommand::Post {
        op: op(id),
        team,
        targets: vec![tester_uid.clone()],
        body: "Ship".to_owned(),
        reply_to: Some(question),
        needs_reply: false,
        selected_ids: vec![selected.to_owned()],
        attachments: Vec::new(),
    };
    assert!(kernel.dispatch(reply("invalid", "unknown")).await.is_err());
    let mut lead_events = kernel.subscribe(&launchpad, Cursor::After(0)).unwrap();
    kernel.dispatch(reply("decision", "ship")).await.unwrap();
    said_then_ended(&mut lead_events, "decision received").await;
    let raw = snapshot(&kernel, team);
    let posts = raw["main"].as_array().unwrap();
    assert_eq!(
        posts
            .iter()
            .find(|entry| entry["message"] == question)
            .unwrap()["answered"],
        true
    );
    assert!(
        posts
            .iter()
            .any(|entry| entry["selected_ids"] == json!(["ship"]))
    );
    assert_eq!(
        kernel
            .update_session(&writer, archive(0, true, false))
            .unwrap_err()
            .code(),
        "member_session"
    );
    assert_eq!(
        kernel
            .update_session(&lead, archive(expected_meta_rev, true, false))
            .unwrap_err()
            .code(),
        "dirty_team_copies"
    );
    assert!(!snapshot(&kernel, team)["archived"].as_bool().unwrap());

    let retired_view = snapshot_when(&kernel, team, |view| {
        member_view(view, &lead)["activity"].is_null()
            && member_view(view, &tester_uid)["status"] == "exited"
    }).await;
    assert!(
        retired_view["members"]
            .as_array()
            .unwrap()
            .iter()
            .any(|member| member["session"] == tester_uid && member["status"] == "exited")
    );
    assert!(
        retired_view["main"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| entry["member"] == tester_uid
                && entry["status"] == "retired"
                && entry["applied"] == false)
    );
    check_team_fixture(retired_view, &ids, "retired-and-answered.json",
        include_str!("../../../web/fixtures/team/retired-and-answered.json"));
    let archived = kernel
        .update_session(&lead, archive(expected_meta_rev, true, true))
        .unwrap();
    let copies = dir.path().join("data/team-copies");
    assert!(!copies.join(&writer).exists());
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let members_with_archive = |archived| {
        conn.query_row(
        "SELECT COUNT(*) FROM session s JOIN member m ON m.session_id = s.id WHERE m.team_id = ?1 AND s.archived = ?2",
        rusqlite::params![team, archived], |row| row.get::<_, i64>(0),
    ).unwrap()
    };
    assert_eq!(members_with_archive(true), 3);
    check_team_fixture(snapshot(&kernel, team), &ids, "archived.json",
        include_str!("../../../web/fixtures/team/archived.json"));
    kernel
        .update_session(&lead, archive(archived.meta_rev, false, false))
        .unwrap();
    assert_eq!(members_with_archive(false), 3);
    assert!(copies.join(writer).join("root").is_dir());
}

struct GalleryModel {
    workers: usize,
}

impl Model for GalleryModel {
    fn family(&self) -> &str {
        "release-gallery"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let turn = match request.messages.last() {
                Some(Message::User { text: input, .. }) if input == "Prepare the rollout checklist" => {
                    let members: Vec<_> = (1..=self.workers).map(|index| {
                        let name = format!("worker-{index}");
                        json!({
                            "name": name,
                            "role": "Review release readiness",
                            "brief": format!("Review rollout item {index}"),
                            "copy": index < 3
                        })
                    }).collect();
                    call("gallery-start", "start_member", json!({"members": members}), "")
                }
                Some(Message::User { text: input, .. }) if input.ends_with("Review rollout item 1") => {
                    call("gallery-write-one", "write", json!({"path": "checklist.txt", "content": "Review the package\nPublish the notes\n"}), "")
                }
                Some(Message::User { text: input, .. }) if input.ends_with("Review rollout item 2") => {
                    call("gallery-write-two", "write", json!({"path": "checklist.txt", "content": "Verify the package\nReview the notes\n"}), "")
                }
                Some(Message::ToolResult { call_id, .. }) if call_id == "gallery-start" => {
                    call("gallery-public", "send", json!({"to": "user", "body": concat!(
                        "The rollout checklist is in review. Each member owns one part of the release.\n\n",
                        "### Release checks\n\n",
                        "- Verify the archive on a clean machine.\n",
                        "- Compare the bundled model catalog with the signed manifest.\n",
                        "- Keep the release notes and the migration guide together.\n\n",
                        "The package should reach the preview channel first. The release lead can ",
                        "review the results while the other members finish checking the installer."
                    )}), "")
                }
                Some(Message::ToolResult { call_id, .. }) if call_id == "gallery-public" => {
                    call("gallery-free", "send", json!({
                        "to": "user", "body": "Where should we publish the preview notes?", "needs_reply": true
                    }), "")
                }
                Some(Message::ToolResult { call_id, .. }) if call_id == "gallery-free" => {
                    call("gallery-multiple", "send", json!({
                        "to": "user", "body": "Which checks should gate the rollout?", "needs_reply": true,
                        "multiple": true, "allow_custom": true,
                        "options": [
                            {"id": "archive", "label": "Archive checksum"},
                            {"id": "installer", "label": "Installer smoke test"},
                            {"id": "notes", "label": "Release notes review"}
                        ]
                    }), "")
                }
                Some(Message::ToolResult { call_id, .. }) if call_id == "gallery-multiple" => {
                    text("Release checklist published")
                }
                _ => text("Rollout review complete"),
            };
            Ok(turn)
        })
    }
}

#[tokio::test]
async fn large_team_fixtures_capture_the_published_conversation_and_roster() {
    for (workers, file, expected) in [
        (4, "five-members.json", include_str!("../../../web/fixtures/team/five-members.json")),
        (7, "eight-members.json", include_str!("../../../web/fixtures/team/eight-members.json")),
        (11, "twelve-members.json", include_str!("../../../web/fixtures/team/twelve-members.json")),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (kernel, workspace) = kernel(dir.path(), Arc::new(GalleryModel { workers }));
        let ack = create(&kernel, "prepare-rollout", &workspace, "Prepare the rollout checklist").await;
        let (team, lead) = team_of(&ack);
        let mut events = kernel.subscribe(&main_branch(&lead), Cursor::After(0)).unwrap();
        said_then_ended(&mut events, "Release checklist published").await;
        let gallery = snapshot_when(&kernel, team, |view| {
            let members = view["members"].as_array().unwrap();
            members.len() == workers + 1 && members.iter().all(|member| member["run"].is_null())
        }).await;
        let members = gallery["members"].as_array().unwrap();
        let labels: Vec<_> = (0..members.len()).map(|index| format!("s-gallery-{index}")).collect();
        let normalized: Vec<_> = members.iter().zip(&labels)
            .map(|(member, label)| (member["session"].as_str().unwrap(), label.as_str()))
            .collect();
        check_team_fixture(gallery.clone(), &normalized, file, expected);
    }
}

struct ReleaseFixtureModel {
    hold: Semaphore,
}

impl Model for ReleaseFixtureModel {
    fn family(&self) -> &str {
        "release-fixture"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let turn = match request.messages.last() {
                Some(Message::User { text: input, .. }) if input == "Verify the preview" => {
                    call("start-preview", "start_member", json!({"members": [
                        {"name": "verifier", "role": "Verify the preview", "brief": "Wait for the preview build"},
                        {"name": "packager", "role": "Package the release", "brief": "Prepare the package"},
                        {"name": "reviewer", "role": "Review the preview", "brief": "Check the release manifest"}
                    ]}), "")
                }
                Some(Message::User { text: input, .. }) if input == "Publish the notes" => {
                    call("start-notes", "start_member", json!({"members": [
                        {"name": "writer", "role": "Write the notes", "brief": "Draft the release notes", "copy": true},
                        {"name": "editor", "role": "Edit the notes", "brief": "Review the headline"},
                        {"name": "publisher", "role": "Publish the notes", "brief": "Prepare the announcement"}
                    ]}), "")
                }
                Some(Message::User { text: input, .. }) if input.ends_with("Wait for the preview build") => {
                    call("wait-preview", "bash", json!({"command": "cat preview.gate"}), "")
                }
                Some(Message::User { text: input, .. }) if input.ends_with("Check the release manifest") => {
                    return Err(ModelError {
                        kind: "fixture_failure".to_owned(),
                        message: "The manifest could not be verified".to_owned(),
                    });
                }
                Some(Message::User { text: input, .. }) if input.ends_with("Draft the release notes") => {
                    call("notes", "write", json!({"path": "release.md", "content": "# Release\nSigned and ready.\n"}), "")
                }
                Some(Message::ToolResult { call_id, is_error, .. }) if call_id == "notes" => {
                    assert!(!is_error);
                    text("Release notes are ready")
                }
                Some(Message::ToolResult { call_id, .. }) if call_id == "start-preview" => {
                    text("The preview checks are running")
                }
                _ => {
                    self.hold.acquire().await.unwrap().forget();
                    text("Release work is complete")
                }
            };
            Ok(turn)
        })
    }
}

fn check_release_fixture(view: Value, fixture: &str, expected: &str) {
    let ids = view["members"].as_array().unwrap().iter().map(|member| {
        let name = if member["lead"] == true { "lead" } else { member["name"].as_str().unwrap() };
        (member["session"].as_str().unwrap(), format!("s-{name}"))
    }).collect::<Vec<_>>();
    let labels = ids.iter().map(|(uid, name)| (*uid, name.as_str())).collect::<Vec<_>>();
    check_team_fixture(view.clone(), &labels, fixture, expected);
}

#[cfg(unix)]
#[tokio::test]
async fn team_fixture_records_live_tool_failed_and_stopped_members() {
    let dir = tempfile::tempdir().unwrap();
    let (kernel, workspace) = kernel(dir.path(), Arc::new(ReleaseFixtureModel { hold: Semaphore::new(0) }));
    let fifo = Path::new(&workspace).join("preview.gate");
    assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let (team, _) = team_of(&create(&kernel, "verify-preview", &workspace, "Verify the preview").await);
    let before_stop = snapshot_when(&kernel, team, |view| {
        view["main"].as_array().unwrap().iter().any(|entry| entry["status"] == "failed")
            && view["members"].as_array().unwrap().iter().any(|member| {
                member["name"] == "packager" && member["activity"]["kind"] == "thinking"
            })
    }).await;
    let (packager, verifier) = {
        let members = before_stop["members"].as_array().unwrap();
        let uid = |name| members.iter().find(|m| m["name"] == name).unwrap()["session"].as_str().unwrap();
        (uid("packager"), uid("verifier"))
    };
    kernel.dispatch(stop(team, packager, run_of(&before_stop, packager).unwrap())).await.unwrap();
    let view = snapshot_when(&kernel, team, |view| {
        view["main"].as_array().unwrap().iter().any(|entry| entry["status"] == "aborted")
            && view["members"].as_array().unwrap().iter().all(|member| {
                if member["session"] == verifier {
                    member["activity"]["kind"] == "tool"
                } else {
                    member["run"].is_null() && member["activity"].is_null()
                }
            })
    }).await;
    let verification_run = run_of(&view, verifier).unwrap();
    kernel.dispatch(stop(team, verifier, verification_run)).await.unwrap();
    let mut events = kernel.subscribe(&main_branch(verifier), Cursor::After(0)).unwrap();
    assert_eq!(ended(&mut events, verification_run.0).await, RunPhase::Aborted);
    check_release_fixture(view, "tool-and-run-outcomes.json",
        include_str!("../../../web/fixtures/team/tool-and-run-outcomes.json"));
}

#[tokio::test]
async fn team_fixture_records_recipients_delivery_and_applied_retirement() {
    let dir = tempfile::tempdir().unwrap();
    let model = Arc::new(ReleaseFixtureModel { hold: Semaphore::new(0) });
    let (kernel, workspace) = kernel(dir.path(), model.clone());
    let (team, _) = team_of(&create(&kernel, "publish-notes", &workspace, "Publish the notes").await);
    let before_retire = snapshot_when(&kernel, team, |view| {
        view["members"].as_array().unwrap().len() == 4
            && view["members"].as_array().unwrap().iter().all(|member| {
                if member["name"] == "writer" {
                    member["run"].is_null() && member["patch_state"] == "pending"
                } else {
                    member["activity"]["kind"] == "thinking"
                }
            })
    }).await;
    let members = before_retire["members"].as_array().unwrap();
    let uid = |name| members.iter().find(|m| m["name"] == name).unwrap()["session"].as_str().unwrap();
    assert_eq!(kernel.retire_team_member(team, uid("writer"), true).await.unwrap().result.unwrap()["applied"], true);
    for (id, body, targets) in [
        ("pair", "Please check the notes and the announcement.", vec![uid("editor"), uid("publisher")]),
        ("everyone", "The signed notes are ready.", vec!["everyone"]),
        ("retired", "Thanks for drafting the release notes.", vec![uid("writer")]),
    ] {
        kernel.dispatch(KernelCommand::Post {
            op: op(id), team, targets: targets.into_iter().map(ToOwned::to_owned).collect(),
            body: body.to_owned(), reply_to: None, needs_reply: false, selected_ids: Vec::new(),
            attachments: Vec::new(),
        }).await.unwrap();
    }
    let view = snapshot(&kernel, team);
    let entries = view["main"].as_array().unwrap();
    assert!(entries.iter().any(|entry| entry["applied"] == true && entry["diff_stats"]["files"] == 1));
    assert!(entries.iter().any(|entry| entry["deliveries"].as_array().is_some_and(|items|
        items.len() == 2 && items.iter().all(|item| item["status"] == "delivered"))));
    assert!(entries.iter().any(|entry| entry["to"] == "everyone"));
    assert!(entries.iter().any(|entry| entry["deliveries"].as_array().is_some_and(|items|
        items.iter().any(|item| item["status"] == "refused"))));
    model.hold.add_permits(12);
    check_release_fixture(view, "recipients-and-applied-retirement.json",
        include_str!("../../../web/fixtures/team/recipients-and-applied-retirement.json"));
}

struct WaveModel {
    start: Semaphore,
    reply: Semaphore,
    finish: Semaphore,
    request: std::sync::atomic::AtomicI64,
}

impl Model for WaveModel {
    fn family(&self) -> &str {
        "wave"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        use std::sync::atomic::Ordering::Relaxed;

        Box::pin(async move {
            Ok(match request.messages.last().unwrap() {
                Message::User { text: input, .. } if input == "Coordinate the work" => {
                    self.start.acquire().await.unwrap().forget();
                    call("spawn", "start_member",
                        json!({"name": "Worker", "role": "Check the work", "brief": "Check the parser"}), "")
                }
                Message::ToolResult { call_id, content, is_error } if call_id == "spawn" => {
                    assert!(!is_error, "{content}");
                    let receipt: Value = serde_json::from_str(content).unwrap();
                    let message = receipt["message"].as_i64().unwrap();
                    self.request.store(message, Relaxed);
                    call("wait", "wait_for", json!({"message": message}), "")
                }
                Message::User { text: input, .. } if input.ends_with("Check the parser") => {
                    self.reply.acquire().await.unwrap().forget();
                    call("reply", "send", json!({"to": "lead", "body": "Parser checked",
                        "reply_to": self.request.load(Relaxed)}), "")
                }
                Message::ToolResult { call_id, content, is_error } if call_id == "reply" => {
                    assert!(!is_error, "{content}");
                    text("Worker finished")
                }
                Message::User { text: input, .. }
                    if input.contains("Parser checked") || input.contains("Begin another task") =>
                {
                    self.finish.acquire().await.unwrap().forget();
                    text("Lead finished")
                }
                other => panic!("unexpected wave input {other:?}"),
            })
        })
    }
}

#[tokio::test]
async fn team_wave_survives_member_wait_and_reply_then_restarts_after_idle() {
    let dir = tempfile::tempdir().unwrap();
    let model = Arc::new(WaveModel {
        start: Semaphore::new(0), reply: Semaphore::new(0), finish: Semaphore::new(0),
        request: std::sync::atomic::AtomicI64::new(0),
    });
    let (kernel, workspace) = kernel(dir.path(), model.clone());
    let ack = create(&kernel, "start", &workspace, "Coordinate the work").await;
    let (team, lead) = team_of(&ack);
    let addr = main_branch(&lead);
    let mut lead_events = kernel.subscribe(&addr, Cursor::After(0)).unwrap();
    let lead_run = kernel.snapshot(&addr).unwrap().run.unwrap();
    let lead_started = lead_run.started_ms;
    assert_eq!(snapshot(&kernel, team)["wave_started_ms"], lead_started);

    model.start.add_permits(1);
    assert_eq!(ended(&mut lead_events, lead_run.id).await, RunPhase::Done);
    let working = snapshot_when(&kernel, team, |view| {
        view["members"].as_array().unwrap().iter()
            .any(|member| member["name"] == "worker" && !member["run"].is_null())
    }).await;
    assert!(member_view(&working, &lead)["run"].is_null());
    assert_eq!(working["wait_for"][0]["member"], lead);
    assert_eq!(working["wave_started_ms"], lead_started);

    let worker = working["members"][1]["session"].as_str().unwrap();
    let mut worker_events = kernel.subscribe(&main_branch(worker), Cursor::After(0)).unwrap();
    model.reply.add_permits(1);
    said_then_ended(&mut worker_events, "Worker finished").await;
    let resumed = snapshot_when(&kernel, team, |view| run_of(view, &lead).is_some()).await;
    assert_eq!(resumed["wave_started_ms"], lead_started);
    model.finish.add_permits(1);
    said_then_ended(&mut lead_events, "Lead finished").await;
    assert!(snapshot(&kernel, team)["wave_started_ms"].is_null());

    kernel.dispatch(KernelCommand::Post {
        op: op("next-task"), team, targets: vec![lead.clone()], body: "Begin another task".into(),
        reply_to: None, needs_reply: false, selected_ids: vec![],
        attachments: Vec::new(),
    }).await.unwrap();
    let next = snapshot_when(&kernel, team, |view| run_of(view, &lead).is_some()).await;
    let next_run = run_of(&next, &lead).unwrap().0;
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    // Fix the idle gap even when the two waves share a clock tick.
    let next_started: i64 = db::write_tx(&mut conn, |tx| {
        Ok(tx.query_row(
            "UPDATE run SET started_ms = (SELECT MAX(updated_ms) + 1000 FROM run WHERE id <> ?1)
             WHERE id = ?1 RETURNING started_ms", [next_run], |row| row.get(0),
        )?)
    }).unwrap();
    assert!(next_started > lead_started);
    assert_eq!(snapshot(&kernel, team)["wave_started_ms"], next_started);
    model.finish.add_permits(1);
    assert_eq!(ended(&mut lead_events, next_run).await, RunPhase::Done);
    assert!(snapshot(&kernel, team)["wave_started_ms"].is_null());
}

#[tokio::test]
async fn create_team_rejects_inconvertible_session_uid_without_orphan_rows() {
    use reqwest::StatusCode;
    use vf_harness::kernel::HostInjection;
    use vf_harness::kernel::sessions::SessionUpdate;
    use vf_harness_proto::events::ContentPart;

    let dir = tempfile::tempdir().unwrap();
    let permits = Arc::new(Semaphore::new(0));
    let (kernel, workspace) = kernel(dir.path(), Arc::new(Gated(permits.clone())));
    let other_workspace = dir.path().join("other-workspace");
    std::fs::create_dir_all(&other_workspace).unwrap();
    let other_workspace = other_workspace.to_string_lossy().into_owned();
    let db_path = dir.path().join("data/harness.sqlite");
    let counts = || -> (i64, i64) {
        let conn = db::open(&db_path).unwrap();
        let sessions: i64 = conn
            .query_row("SELECT COUNT(*) FROM session", [], |row| row.get(0))
            .unwrap();
        let teams: i64 = conn
            .query_row("SELECT COUNT(*) FROM team", [], |row| row.get(0))
            .unwrap();
        (sessions, teams)
    };
    let create_cmd = |op_id: &str, ws: &str, session_uid: Option<String>| KernelCommand::CreateTeam {
        op: op(op_id),
        workspace: ws.to_owned(),
        preset: TeamPreset::WorkspaceWrite,
        brief: "plan the release".to_owned(),
        selection: None,
        session_uid,
        attachments: Vec::new(),
    };

    // 1. Session with an active run and first message returns Conflict and maps to HTTP 409.
    let busy = kernel
        .open(workspace.clone().into(), HostInjection::default())
        .await
        .unwrap();
    let mut busy_events = kernel.subscribe(&busy, Cursor::After(0)).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: busy.clone(),
            op: op("solo-prompt"),
            content: vec![ContentPart::Text {
                text: "solo hello".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    let busy_run = kernel.snapshot(&busy).unwrap().run.unwrap().id;
    let before = counts();
    let err = kernel
        .dispatch(create_cmd("busy-conflict", &workspace, Some(busy.session.clone())))
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::Conflict(_)), "expected Conflict, got {err:?}");
    assert_eq!(counts(), before, "rejected CreateTeam must not create orphan rows");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = vf_harness::front::web::router(kernel.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();
    let http_resp = client
        .post(format!("{base}/v1/commands"))
        .header("content-type", "application/json")
        .body(
            serde_json::to_string(&create_cmd(
                "busy-conflict-http",
                &workspace,
                Some(busy.session.clone()),
            ))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(http_resp.status(), StatusCode::CONFLICT);
    let body: Value = serde_json::from_str(&http_resp.text().await.unwrap()).unwrap();
    assert_eq!(body["code"], "conflict");
    assert_eq!(counts(), before);

    // After the run completes, the session still has messages and returns Conflict.
    permits.add_permits(1);
    assert_eq!(ended(&mut busy_events, busy_run).await, RunPhase::Done);
    let err = kernel
        .dispatch(create_cmd("msg-conflict", &workspace, Some(busy.session.clone())))
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::Conflict(_)), "expected Conflict, got {err:?}");
    assert_eq!(counts(), before);

    // 2. Missing and archived sessions return NotFound without orphan rows.
    let err = kernel
        .dispatch(create_cmd("missing-uid", &workspace, Some("missing-session".to_owned())))
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::NotFound(_)), "expected NotFound, got {err:?}");
    assert_eq!(counts(), before);

    let archived = kernel
        .open(workspace.clone().into(), HostInjection::default())
        .await
        .unwrap();
    let meta_rev = kernel
        .list_sessions(&SessionQuery::default())
        .unwrap()
        .sessions
        .into_iter()
        .find(|s| s.uid == archived.session)
        .unwrap()
        .meta_rev;
    kernel
        .update_session(
            &archived.session,
            SessionUpdate {
                expected_meta_rev: meta_rev,
                title: None,
                archived: Some(true),
                force: false,
                cwd: None,
            },
        )
        .unwrap();
    let before = counts();
    let err = kernel
        .dispatch(create_cmd("archived-uid", &workspace, Some(archived.session.clone())))
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::NotFound(_)), "expected NotFound, got {err:?}");
    assert_eq!(counts(), before);

    // 3. Mismatched workspace_root returns Invalid without orphan rows.
    let clean = kernel
        .open(workspace.clone().into(), HostInjection::default())
        .await
        .unwrap();
    let before = counts();
    let err = kernel
        .dispatch(create_cmd("wrong-ws", &other_workspace, Some(clean.session.clone())))
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::Invalid(_)), "expected Invalid, got {err:?}");
    assert_eq!(counts(), before);

    // 4. Isolated worktree session returns Conflict without orphan rows.
    let isolated = kernel
        .open_isolated(workspace.clone().into(), HostInjection::default())
        .await
        .unwrap();
    let isolated_root = kernel.session_worktree(&isolated.session).unwrap().root;
    let before = counts();
    let err = kernel
        .dispatch(create_cmd(
            "isolated-uid",
            &isolated_root,
            Some(isolated.session.clone()),
        ))
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::Conflict(_)), "expected Conflict, got {err:?}");
    assert_eq!(counts(), before);

    // 5. Converting a clean session succeeds, same-op replay stays idempotent, and a new op returns Conflict.
    let start_cmd = create_cmd("promote-clean", &workspace, Some(clean.session.clone()));
    let ack = kernel.dispatch(start_cmd.clone()).await.unwrap();
    let (_, lead) = team_of(&ack);
    assert_eq!(lead, clean.session);
    let replay = kernel.dispatch(start_cmd).await.unwrap();
    assert!(replay.duplicate);
    assert_eq!(replay.result, ack.result);

    let before = counts();
    let err = kernel
        .dispatch(create_cmd("already-member", &workspace, Some(clean.session.clone())))
        .await
        .unwrap_err();
    assert!(matches!(err, KernelError::Conflict(_)), "expected Conflict, got {err:?}");
    assert_eq!(counts(), before);

    // 6. session_uid: None still creates a fresh lead session and team.
    let fresh = kernel
        .dispatch(create_cmd("fresh-none", &workspace, None))
        .await
        .unwrap();
    let (_, fresh_lead) = team_of(&fresh);
    assert_ne!(fresh_lead, clean.session);
    assert_eq!(counts(), (before.0 + 1, before.1 + 1));
}
