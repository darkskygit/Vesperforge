use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use rusqlite::params;
use serde_json::json;
use tokio::sync::watch;
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

use super::budget::{Limits, Reservation, Settlement, StreamPermit, Teams, reserve, settle};
use crate::builtin::{self, guard::PermissionMode};
use crate::ext::BoxFuture;
use crate::kernel::model::{
    Delta, Message, Model, ModelCatalog, ModelError, ModelRequest, ModelSelection, ModelTurn,
    TitleGenerator, TitleInput, ToolCallReq, Usage,
};
use crate::kernel::{Cursor, EventStream, HostInjection, SessionKernel, db};

/// Polls a future once without a runtime waker.
fn ready<F: Future + ?Sized>(future: Pin<&mut F>) -> Option<F::Output> {
    match future.poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(output) => Some(output),
        Poll::Pending => None,
    }
}

#[test]
fn reserve_and_settle_keep_a_team_within_its_tokens() {
    let limits = Limits::parse(r#"{"concurrency": 2, "tokens": 100, "wakes": 3}"#).unwrap();
    assert_eq!(
        limits,
        Limits {
            concurrency: Some(2),
            tokens: Some(100),
            wakes: Some(3),
        }
    );
    assert_eq!(Limits::parse("{}").unwrap(), Limits::default());
    for bad in [r#"{"concurrency": 0}"#, r#"{"lanes": 3}"#, "[]"] {
        assert!(Limits::parse(bad).is_err(), "{bad}");
    }
    // A step holds its estimate, at least one token, and only while the team has room.
    for (spent, held, estimate, expected) in [
        (0, 0, 0, Some(1)),
        (40, 20, 40, Some(40)),
        (40, 20, 41, None),
        (99, 0, 0, Some(1)),
        (100, 0, 0, None),
        (u64::MAX, 0, 0, None),
    ] {
        assert_eq!(
            reserve(&limits, spent, held, estimate),
            expected.map(|tokens| Reservation { tokens }),
            "{spent} {held} {estimate}"
        );
    }
    assert_eq!(
        reserve(&Limits::default(), u64::MAX, u64::MAX, 7),
        Some(Reservation { tokens: 7 })
    );
    assert_eq!(
        settle(Reservation { tokens: 40 }, 55),
        Settlement {
            released: 40,
            spent: 55
        }
    );
}

#[tokio::test]
async fn lanes_bound_working_members_and_streams_rotate_teams() {
    let budget = |team| super::budget::TeamBudget {
        team,
        limits: Limits {
            concurrency: Some(1),
            tokens: None,
            wakes: None,
        },
        spent: 0,
    };
    let teams = Teams::new(None);
    let (first, second) = (
        SessionKernel::run_lane(&budget(1)),
        SessionKernel::run_lane(&budget(1)),
    );
    // Two pieces of one run share its lane. Another run of the team waits until both end.
    let work = first.enter(&teams).await;
    let more = first.enter(&teams).await;
    let mut other = pin!(second.enter(&teams));
    assert!(ready(other.as_mut()).is_none());
    drop(work);
    assert!(ready(other.as_mut()).is_none());
    drop(more);
    let entered = ready(other.as_mut()).expect("the lane is free");
    drop(entered);
    // Another team has lanes of its own.
    let other_team = SessionKernel::run_lane(&budget(2));
    assert!(ready(pin!(other_team.enter(&teams)).as_mut()).is_some());
    // Without a bound a model step never waits for a stream.
    let unbounded = ready(pin!(teams.stream_turn(1)).as_mut()).expect("no queue");
    assert!(unbounded.is_none());

    // Two streams, both taken. Team 1 and team 2 each wait with three steps, team 1 first: the
    // freed streams alternate between them, so neither team runs twice while the other waits.
    let teams = Teams::new(NonZeroUsize::new(2));
    let mut held = VecDeque::new();
    for _ in 0..2 {
        held.push_back((9, teams.stream_turn(9).await.expect("a bounded stream")));
    }
    let mut waiting: Vec<(
        i64,
        Pin<Box<dyn Future<Output = Option<StreamPermit>> + '_>>,
    )> = Vec::new();
    for team in [1, 1, 1, 2, 2, 2] {
        let mut step = Box::pin(teams.stream_turn(team));
        assert!(ready(step.as_mut()).is_none(), "both streams are taken");
        waiting.push((team, step));
    }
    let mut granted = Vec::new();
    while let Some((_, permit)) = held.pop_front() {
        drop(permit);
        let before = waiting.len();
        let mut index = 0;
        while index < waiting.len() {
            match ready(waiting[index].1.as_mut()) {
                Some(permit) => {
                    let (team, _) = waiting.remove(index);
                    granted.push(team);
                    held.push_back((team, permit.expect("a bounded stream")));
                }
                None => index += 1,
            }
        }
        assert!(
            waiting.len() + 1 >= before,
            "one freed stream serves one step"
        );
    }
    assert_eq!(granted, [1, 2, 1, 2, 1, 2]);
}

#[tokio::test]
async fn spent_tokens_survive_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let start = || {
        builtin::start_kernel(
            dir.path().join("data"),
            Arc::new(Script::default()),
            PermissionMode::Ask,
            None,
        )
        .unwrap()
    };
    let kernel = start();
    let lead = kernel
        .open(workspace.clone(), HostInjection::default())
        .await
        .unwrap();
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let session = super::super::tree::session(&conn, &lead.session)
        .unwrap()
        .id;
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            r#"INSERT INTO team (id, lead_session_id, preset, budget)
               VALUES (1, ?1, 'workspace_write', '{"tokens": 100}')"#,
            [session],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [session])?;
        tx.execute(
            "INSERT INTO generation (session_id, registry_rev, provider, protocol, model,
                 tokens_in, tokens_out, cache_read, cache_write)
             VALUES (?1, 0, 'p', 'p', 'm', 30, 20, 10, NULL), (?1, 0, 'p', 'p', 'm', 15, NULL, NULL, 5)",
            [session],
        )?;
        Ok(())
    })
    .unwrap();
    let budget = kernel.team_budget(session).unwrap().unwrap();
    assert_eq!(budget.spent, 80);
    let held = kernel.hold_tokens(&budget, 15).unwrap();
    assert!(
        kernel.hold_tokens(&budget, 6).is_err(),
        "80 spent and 15 held"
    );
    assert_eq!(held.settle(10), 10);
    kernel.hold_tokens(&budget, 6).unwrap();
    drop(kernel);

    // The record of what the team spent is the generations its members committed.
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            "INSERT INTO generation (session_id, registry_rev, provider, protocol, model, tokens_in)
             VALUES (?1, 0, 'p', 'p', 'm', 20)",
            [session],
        )?;
        Ok(())
    })
    .unwrap();
    let kernel = start();
    let budget = kernel.team_budget(session).unwrap().unwrap();
    assert_eq!(budget.spent, 100);
    let err = kernel.hold_tokens(&budget, 0).err().unwrap();
    assert_eq!(err.code(), "team_budget");
}

/// Answers prompt `<name>` with a `read` call once its gate opens, counting the first steps that
/// started. After that read, `writer` writes, and every other run ends its turn.
#[derive(Default)]
struct Script {
    gates: HashMap<String, watch::Receiver<bool>>,
    /// First model steps that started, before their gates opened.
    started: watch::Sender<usize>,
    /// Model steps in flight after a tool result, and the most seen at once. Such a step waits
    /// until another one runs beside it.
    overlap: Option<(watch::Sender<usize>, AtomicUsize)>,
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
            let call = |name: &str, tool: &str, args: serde_json::Value| ModelTurn {
                tool_calls: vec![ToolCallReq {
                    call_id: format!("{name}-{tool}"),
                    name: tool.to_owned(),
                    args,
                    thought: None,
                }],
                ..ModelTurn::default()
            };
            let Some(Message::User { text, .. }) = request.messages.last() else {
                let writer = request.messages.iter().any(|message| {
                    matches!(message, Message::User { text, .. } if prompt_of(text) == "writer")
                });
                let results = request
                    .messages
                    .iter()
                    .filter(|message| matches!(message, Message::ToolResult { .. }))
                    .count();
                if writer && results == 1 {
                    return Ok(call(
                        "writer",
                        "write",
                        json!({ "path": "written.txt", "content": "x" }),
                    ));
                }
                if let Some((in_flight, most)) = &self.overlap {
                    in_flight.send_modify(|count| *count += 1);
                    most.fetch_max(*in_flight.borrow(), Ordering::SeqCst);
                    let _ = in_flight.subscribe().wait_for(|count| *count >= 2).await;
                }
                return Ok(ModelTurn {
                    text: "done".to_owned(),
                    ..ModelTurn::default()
                });
            };
            let text = prompt_of(text);
            self.started.send_modify(|started| *started += 1);
            let mut gate = self.gates[text].clone();
            let _ = gate.wait_for(|open| *open).await;
            Ok(call(text, "read", json!({ "path": "notes.txt" })))
        })
    }
}

/// The prompt a person typed, without the identity reminder that the first prompt of a member
/// carries once its member row exists.
fn prompt_of(text: &str) -> &str {
    text.strip_prefix("<system-reminder>\n")
        .and_then(|rest| rest.split_once("\n</system-reminder>\n\n"))
        .map_or(text, |(_, prompt)| prompt)
}

async fn next_event(events: &mut EventStream) -> ServerEvent {
    tokio::time::timeout(Duration::from_secs(30), events.next())
        .await
        .expect("no event within 30 s")
        .expect("the event stream closed")
        .ev
}

#[tokio::test(flavor = "multi_thread")]
async fn waiting_member_releases_lane() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::write(workspace.join("notes.txt"), "notes").unwrap();
    let mut gates = HashMap::new();
    let mut opens = HashMap::new();
    for name in ["writer", "reader"] {
        let (open, gate) = watch::channel(false);
        gates.insert(name.to_owned(), gate);
        opens.insert(name, open);
    }
    let script = Arc::new(Script {
        gates,
        ..Script::default()
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        script.clone(),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let mut sessions: HashMap<&str, (SessionAddr, EventStream)> = HashMap::new();
    for name in ["writer", "reader"] {
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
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
        sessions.insert(name, (addr, events));
    }

    // Both join one team with a single lane once their first model steps started, so neither
    // first step holds a lane. A person never prompts a member, so the runs start outside the
    // team.
    script
        .started
        .subscribe()
        .wait_for(|started| *started == 2)
        .await
        .unwrap();
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let id = |name: &str| {
        super::super::tree::session(&conn, &sessions[name].0.session)
            .unwrap()
            .id
    };
    let (writer, reader) = (id("writer"), id("reader"));
    db::write_tx(&mut conn, |tx| {
        let source: i64 = tx.query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1",
            [writer],
            |row| row.get(0),
        )?;
        tx.execute(
            r#"INSERT INTO team (id, lead_session_id, preset, budget)
               VALUES (1, ?1, 'workspace_write', '{"concurrency": 1}')"#,
            [writer],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [writer])?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![reader, writer, source],
        )?;
        Ok(())
    })
    .unwrap();

    // Another writer holds the workspace. The writer reads, then takes the one lane for its next
    // model step, which asks to write, and its write waits for the lease.
    let lease = kernel.writer_lease(&workspace).await.unwrap();
    opens["writer"].send_replace(true);
    let (writer_addr, writer_events) = sessions.get_mut("writer").unwrap();
    loop {
        if let ServerEvent::NodeCommitted { node, .. } = next_event(writer_events).await
            && node.kind == NodeKind::ToolCall
            && node.call_id.as_deref() == Some("writer-write")
        {
            break;
        }
    }
    let writer_addr = writer_addr.clone();

    // The waiting writer gives the lane back: the reader's read and its next model step, which
    // needs the lane, run while the writer waits.
    opens["reader"].send_replace(true);
    let (_, reader_events) = sessions.get_mut("reader").unwrap();
    loop {
        if let ServerEvent::RunState { phase, .. } = next_event(reader_events).await
            && phase != RunPhase::Running
        {
            assert_eq!(phase, RunPhase::Done);
            break;
        }
    }
    let waiting = kernel.snapshot(&writer_addr).unwrap();
    assert!(
        !waiting
            .nodes
            .iter()
            .any(|node| node.kind == NodeKind::ToolResult
                && node.call_id.as_deref() == Some("writer-write")),
        "the writer still waits for the lease"
    );
    assert!(!workspace.join("written.txt").exists());

    // Once the lease is free the writer takes the lane back and finishes.
    drop(lease);
    let (_, writer_events) = sessions.get_mut("writer").unwrap();
    loop {
        if let ServerEvent::RunState { phase, .. } = next_event(writer_events).await
            && phase != RunPhase::Running
        {
            assert_eq!(phase, RunPhase::Done);
            break;
        }
    }
    assert_eq!(
        std::fs::read_to_string(workspace.join("written.txt")).unwrap(),
        "x"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn unbounded_streams_run_team_steps_together() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::write(workspace.join("notes.txt"), "notes").unwrap();
    let mut gates = HashMap::new();
    let mut opens = Vec::new();
    for name in ["first", "second"] {
        let (open, gate) = watch::channel(false);
        gates.insert(name.to_owned(), gate);
        opens.push(open);
    }
    let script = Arc::new(Script {
        gates,
        overlap: Some((watch::Sender::new(0), AtomicUsize::new(0))),
        ..Script::default()
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        script.clone(),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let mut runs = Vec::new();
    for name in ["first", "second"] {
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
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
        runs.push((addr, events));
    }
    // A team with two lanes and no stream bound: both members' next model steps run together,
    // so the backend can batch them.
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let ids: Vec<i64> = runs
        .iter()
        .map(|(addr, _)| {
            super::super::tree::session(&conn, &addr.session)
                .unwrap()
                .id
        })
        .collect();
    db::write_tx(&mut conn, |tx| {
        let source: i64 = tx.query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1",
            [ids[0]],
            |row| row.get(0),
        )?;
        tx.execute(
            r#"INSERT INTO team (id, lead_session_id, preset, budget)
               VALUES (1, ?1, 'workspace_write', '{"concurrency": 2}')"#,
            [ids[0]],
        )?;
        tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [ids[0]])?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![ids[1], ids[0], source],
        )?;
        Ok(())
    })
    .unwrap();
    for open in &opens {
        open.send_replace(true);
    }
    for (_, events) in &mut runs {
        loop {
            if let ServerEvent::RunState { phase, .. } = next_event(events).await
                && phase != RunPhase::Running
            {
                assert_eq!(phase, RunPhase::Done);
                break;
            }
        }
    }
    let most = script.overlap.as_ref().unwrap().1.load(Ordering::SeqCst);
    assert_eq!(most, 2, "the steps reached the lane bound together");
}

/// Answers every request with fixed counts and counts the requests.
#[derive(Default)]
struct Counted(AtomicUsize);

impl Model for Counted {
    fn family(&self) -> &str {
        "counted"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async {
            // Count a request when it runs, not when its future is made.
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(ModelTurn {
                text: "note".into(),
                usage: Usage {
                    input: Some(900),
                    output: Some(100),
                    ..Default::default()
                },
                ..ModelTurn::default()
            })
        })
    }
}

fn quiet(_: Delta) {}

fn side(text: &str) -> ModelRequest {
    ModelRequest {
        selection: None,
        messages: vec![Message::User {
            text: text.into(),
            steered: false,
            images: Vec::new(),
        }],
        tools: Vec::new(),
        cache_key: None,
        disable_tool_calls: false,
        ephemeral_store: false,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn side_requests_charge_the_team_and_wait_for_a_stream() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let model = Arc::new(Counted::default());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model.clone(),
        PermissionMode::Ask,
        NonZeroUsize::new(1),
    )
    .unwrap();
    let lead = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let session = super::super::tree::session(&conn, &lead.session)
        .unwrap()
        .id;
    db::write_tx(&mut conn, |tx| {
        tx.execute(
            r#"INSERT INTO team (id, lead_session_id, preset, budget)
               VALUES (1, ?1, 'workspace_write', '{"tokens": 2500}')"#,
            [session],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1)",
            [session],
        )?;
        Ok(())
    })
    .unwrap();

    // With the only stream taken, a side request waits for it and never takes a lane.
    let taken = kernel
        .teams()
        .stream_turn(1)
        .await
        .expect("a bounded stream");
    let waiting = tokio::spawn({
        let kernel = kernel.clone();
        async move {
            let call = kernel.inner.model.complete(side("first"), &quiet);
            kernel.side_request(session, 0, 0, None, call).await
        }
    });
    kernel
        .teams()
        .queued_streams()
        .wait_for(|queued| *queued == 1)
        .await
        .unwrap();
    assert!(!waiting.is_finished(), "the request waits for the stream");
    assert_eq!(model.0.load(Ordering::SeqCst), 0);
    // A caller that holds the stream passes it and does not wait.
    let (_, held_gen) = kernel
        .side_request(
            session,
            0,
            0,
            Some(&taken),
            kernel.inner.model.complete(side("held"), &|_| {}),
        )
        .await
        .unwrap();
    drop(taken);
    let (turn, gen_id) = tokio::time::timeout(Duration::from_secs(5), waiting)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(turn.text, "note");
    assert_ne!(gen_id, held_gen);

    // Both requests count toward the team as generations, and no usage update goes out.
    assert_eq!(kernel.team_budget(session).unwrap().unwrap().spent, 2_000);
    let row: (i64, i64) = conn
        .query_row(
            "SELECT tokens_in, tokens_out FROM generation WHERE id = ?1",
            [gen_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(row, (900, 100));
    assert!(
        super::super::tree::latest_usage(&conn, session, "main")
            .unwrap()
            .is_none()
    );

    // A team that spent its tokens sends nothing more and says why.
    let err = kernel
        .side_request(
            session,
            0,
            600,
            None,
            kernel.inner.model.complete(side("third"), &|_| {}),
        )
        .await
        .unwrap_err();
    assert_eq!(err.code(), "team_budget");
    assert_eq!(model.0.load(Ordering::SeqCst), 2);
}

/// Ends every turn with fixed counts. Once `names` is on it also makes titles, and counts them.
#[derive(Default)]
struct Namer {
    names: AtomicBool,
    titles: AtomicUsize,
}

fn counts() -> Usage {
    Usage {
        input: Some(900),
        output: Some(100),
        ..Usage::default()
    }
}

impl Model for Namer {
    fn family(&self) -> &str {
        "namer"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async {
            Ok(ModelTurn {
                text: "answer".into(),
                usage: counts(),
                ..ModelTurn::default()
            })
        })
    }

    fn titles(&self) -> Option<&dyn TitleGenerator> {
        self.names
            .load(Ordering::SeqCst)
            .then_some(self as &dyn TitleGenerator)
    }
}

impl TitleGenerator for Namer {
    fn generate<'a>(
        &'a self,
        _: Option<&'a ModelSelection>,
        _: &'a TitleInput,
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async {
            self.titles.fetch_add(1, Ordering::SeqCst);
            Ok(ModelTurn {
                text: "Team plan".into(),
                usage: counts(),
                ..ModelTurn::default()
            })
        })
    }
}

// One thread, so a spawned title task runs exactly when the test yields.
#[tokio::test]
async fn titles_in_a_team_run_only_on_a_free_stream() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let model = Arc::new(Namer::default());
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        model.clone(),
        PermissionMode::Ask,
        NonZeroUsize::new(1),
    )
    .unwrap();
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    // Each session finishes three turns before titles exist. Then it leads a team of its own and
    // counts as its member, so its title goes through the team's budget and streams. A person
    // never prompts a member, so the turns run before it joins.
    let mut leads = Vec::new();
    for team in [1, 2] {
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        for turn in 0..3 {
            kernel
                .dispatch(KernelCommand::Prompt {
                    addr: addr.clone(),
                    op: OpId(format!("team-{team}-{turn}")),
                    content: vec![ContentPart::Text {
                        text: format!("turn {turn}"),
                    }],
                    expected_head: None,
                    turn_key: None,
                    plan_implement: false,
                })
                .await
                .unwrap();
            loop {
                if let ServerEvent::RunState { phase, .. } = next_event(&mut events).await
                    && phase != RunPhase::Running
                {
                    assert_eq!(phase, RunPhase::Done);
                    break;
                }
            }
        }
        let id = super::super::tree::session(&conn, &addr.session)
            .unwrap()
            .id;
        db::write_tx(&mut conn, |tx| {
            tx.execute(
                r#"INSERT INTO team (id, lead_session_id, preset, budget)
                   VALUES (?1, ?2, 'workspace_write', '{"tokens": 100000}')"#,
                params![team, id],
            )?;
            tx.execute(
                "INSERT INTO member (session_id, team_id) VALUES (?1, ?2)",
                params![id, team],
            )?;
            Ok(())
        })
        .unwrap();
        leads.push((addr, id, events));
    }
    model.names.store(true, Ordering::SeqCst);
    let state = |id: i64| -> (String, bool, u64) {
        let (source, attempted) = conn
            .query_row(
                "SELECT title_source, title_attempted FROM session WHERE id = ?1",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        let spent = kernel.team_budget(id).unwrap().unwrap().spent;
        (source, attempted, spent)
    };

    // With the only stream taken, the title is skipped. Its claim stays used, so it never comes
    // back once the stream is free.
    let (busy, busy_id, _) = &leads[0];
    let taken = kernel
        .teams()
        .stream_turn(1)
        .await
        .expect("a bounded stream");
    kernel.offer_title(busy, *busy_id, None);
    tokio::task::yield_now().await;
    drop(taken);
    kernel.offer_title(busy, *busy_id, None);
    tokio::task::yield_now().await;
    assert_eq!(model.titles.load(Ordering::SeqCst), 0);
    assert_eq!(state(*busy_id), ("empty".to_owned(), true, 3_000));

    // On a free stream the title runs, and the team pays for it.
    let (free, free_id, events) = &mut leads[1];
    kernel.offer_title(free, *free_id, None);
    loop {
        if let ServerEvent::DocPatch { scope, .. } = next_event(events).await
            && scope == "session_meta"
        {
            break;
        }
    }
    assert_eq!(model.titles.load(Ordering::SeqCst), 1);
    assert_eq!(state(*free_id), ("generated".to_owned(), true, 4_000));
}

/// Gates each first step by its prompt and writes handoff notes. It logs each request as
/// `(session, kind)` in the order the requests run.
struct Relay {
    catalog: ModelCatalog,
    gates: HashMap<String, watch::Receiver<bool>>,
    started: watch::Sender<usize>,
    log: Mutex<Vec<(String, &'static str)>>,
    /// Holds a note request until the test opens it.
    note_gate: watch::Receiver<bool>,
    note_held: watch::Sender<bool>,
    broken: bool,
}

impl Model for Relay {
    fn family(&self) -> &str {
        "relay"
    }

    fn catalog(&self) -> Option<&ModelCatalog> {
        Some(&self.catalog)
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let session = request.cache_key.clone().unwrap_or_default();
            let usage = |input| Usage {
                input: Some(input),
                output: Some(100),
                ..Usage::default()
            };
            if request.disable_tool_calls {
                self.log.lock().unwrap().push((session, "note"));
                self.note_held.send_replace(true);
                let _ = self.note_gate.clone().wait_for(|open| *open).await;
                let text = if self.broken {
                    "## Goal and acceptance\nonly this".to_owned()
                } else {
                    crate::kernel::handoff::SECTIONS
                        .iter()
                        .map(|title| format!("## {title}\nNone\n"))
                        .collect()
                };
                return Ok(ModelTurn {
                    text,
                    usage: usage(900),
                    ..ModelTurn::default()
                });
            }
            let prompt = match request.messages.last() {
                Some(Message::User { text, .. }) if self.gates.contains_key(prompt_of(text)) => {
                    Some(prompt_of(text).to_owned())
                }
                _ => None,
            };
            let Some(prompt) = prompt else {
                self.log.lock().unwrap().push((session, "step"));
                return Ok(ModelTurn {
                    text: "done".into(),
                    usage: usage(100),
                    ..ModelTurn::default()
                });
            };
            self.started.send_modify(|started| *started += 1);
            let _ = self.gates[&prompt].clone().wait_for(|open| *open).await;
            // Only the step of `a` goes past the soft line.
            let input = if prompt == "a" { 6_000 } else { 100 };
            Ok(ModelTurn {
                tool_calls: vec![ToolCallReq {
                    call_id: "read".into(),
                    name: "read".into(),
                    args: json!({ "path": "notes.txt" }),
                    thought: None,
                }],
                usage: usage(input),
                ..ModelTurn::default()
            })
        })
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_handoff_and_the_step_after_it_share_one_stream() {
    for broken in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("notes.txt"), "notes").unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir_all(&data).unwrap();
        // Every run of this model hands off past 5,000 tokens.
        std::fs::write(data.join("context-limits.json"), r#"{"m": {"cap": 5000}}"#).unwrap();
        let mut gates = HashMap::new();
        let mut opens = HashMap::new();
        for name in ["a", "b"] {
            let (open, gate) = watch::channel(false);
            gates.insert(name.to_owned(), gate);
            opens.insert(name, open);
        }
        let (open_note, note_gate) = watch::channel(false);
        let model = Arc::new(Relay {
            catalog: ModelCatalog::new(vec!["m".into()], |_| Vec::new()).unwrap(),
            gates,
            started: watch::Sender::new(0),
            log: Mutex::default(),
            note_gate,
            note_held: watch::Sender::new(false),
            broken,
        });
        let kernel = builtin::start_kernel(
            data.clone(),
            model.clone(),
            PermissionMode::Ask,
            NonZeroUsize::new(1),
        )
        .unwrap();
        let mut runs = HashMap::new();
        for name in ["a", "b"] {
            let addr = kernel
                .open(workspace.clone(), HostInjection::default())
                .await
                .unwrap();
            let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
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
            runs.insert(name, (addr, events));
        }
        // Both join one team with two lanes and the host's single stream once their first steps
        // started. A person never prompts a member, so the runs start outside the team.
        model
            .started
            .subscribe()
            .wait_for(|started| *started == 2)
            .await
            .unwrap();
        let mut conn = db::open(&data.join("harness.sqlite")).unwrap();
        let id = |name: &str| {
            super::super::tree::session(&conn, &runs[name].0.session)
                .unwrap()
                .id
        };
        let (a, b) = (id("a"), id("b"));
        db::write_tx(&mut conn, |tx| {
            let source: i64 = tx.query_row(
                "SELECT head_node_id FROM branch WHERE session_id = ?1",
                [a],
                |row| row.get(0),
            )?;
            tx.execute(
                r#"INSERT INTO team (id, lead_session_id, preset, budget)
                   VALUES (1, ?1, 'workspace_write', '{"concurrency": 2}')"#,
                [a],
            )?;
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [a])?;
            tx.execute(
                "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
                params![b, a, source],
            )?;
            Ok(())
        })
        .unwrap();

        // `a` reads past the line and takes the stream for its note. `b` reads meanwhile and its
        // next step queues for the stream while the note is held.
        opens["a"].send_replace(true);
        model
            .note_held
            .subscribe()
            .wait_for(|held| *held)
            .await
            .unwrap();
        opens["b"].send_replace(true);
        kernel
            .teams()
            .queued_streams()
            .wait_for(|queued| *queued == 1)
            .await
            .unwrap();
        assert!(
            !model
                .log
                .lock()
                .unwrap()
                .iter()
                .any(|(_, kind)| *kind == "step"),
            "no step runs while the note holds the only stream"
        );
        open_note.send_replace(true);
        for name in ["a", "b"] {
            let (_, events) = runs.get_mut(name).unwrap();
            loop {
                if let ServerEvent::RunState { phase, .. } = next_event(events).await
                    && phase != RunPhase::Running
                {
                    assert_eq!(phase, RunPhase::Done, "{name}, broken note {broken}");
                    break;
                }
            }
        }
        // The note and the step after it ran back to back on one stream, then `b` took it. A
        // failed note hands the stream to the next step the same way and never keeps it.
        let (a_uid, b_uid) = (runs["a"].0.session.clone(), runs["b"].0.session.clone());
        assert_eq!(
            *model.log.lock().unwrap(),
            [(a_uid.clone(), "note"), (a_uid, "step"), (b_uid, "step")],
            "broken note {broken}"
        );
        let checkpoints: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM node WHERE session_id = ?1 AND kind = 'compaction'",
                [a],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(checkpoints, i64::from(!broken));
    }
}
