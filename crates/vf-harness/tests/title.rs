//! Contracts for the titles a run gives its own session.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use rusqlite::params;
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use vf_harness::ext::{BoxFuture, Contribution, Item, Origin, Registry};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelCatalog, ModelError, ModelRequest, ModelSelection, ModelTurn,
    TitleGenerator, TitleInput, ToolCallReq, Usage,
};
use vf_harness::kernel::sessions::{SessionQuery, SessionSummary, SessionUpdate};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

/// Answers a prompt `<title>` with `set_title(<title>)` once `open` turns true, and ends the
/// turn after the result. A prompt `look` only lists the tools it sees.
struct Script {
    open: watch::Receiver<bool>,
    seen: std::sync::Mutex<Vec<(String, Vec<String>)>>,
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
            let Some(Message::User { text, .. }) = request.messages.last() else {
                return Ok(ModelTurn {
                    text: "done".to_owned(),
                    ..ModelTurn::default()
                });
            };
            let title = text
                .strip_prefix("<system-reminder>\n")
                .and_then(|rest| rest.split_once("</system-reminder>\n\n"))
                .map_or(text.as_str(), |(_, body)| body)
                .to_owned();
            let mut open = self.open.clone();
            let _ = open.wait_for(|open| *open).await;
            self.seen.lock().unwrap().push((
                title.clone(),
                request.tools.iter().map(|tool| tool.name.clone()).collect(),
            ));
            Ok(ModelTurn {
                tool_calls: vec![ToolCallReq {
                    call_id: format!("title-{}", title.trim()),
                    name: "set_title".to_owned(),
                    args: json!({ "title": title }),
                    thought: None,
                }],
                ..ModelTurn::default()
            })
        })
    }
}

/// Spawns one subtask before the first model call of a run.
struct SpawnOnce(AtomicBool);

impl LoopDriver for SpawnOnce {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            Ok(match input.phase {
                DriverPhase::Ready if input.depth == 0 && !self.0.swap(true, Ordering::SeqCst) => {
                    Directive::SpawnSubtask {
                        prompt: "Child title".to_owned(),
                    }
                }
                DriverPhase::Ready => Directive::CallModel {},
                DriverPhase::ToolsPending => Directive::RunTools {},
                DriverPhase::ModelComplete => Directive::Finish {},
            })
        })
    }
}

struct Harness {
    kernel: SessionKernel,
    open: watch::Sender<bool>,
    script: Arc<Script>,
}

fn harness(dir: &Path, driver: Option<Arc<dyn LoopDriver>>) -> Harness {
    let (open, gate) = watch::channel(false);
    let script = Arc::new(Script {
        open: gate,
        seen: std::sync::Mutex::new(Vec::new()),
    });
    let mut contributions = builtin::core_contributions(PermissionMode::Ask);
    contributions.extend(driver.map(|driver| Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "spawn".to_owned(),
        order: 0,
        item: Item::Driver(driver),
    }));
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.join("data"),
        model: script.clone(),
        registry: Arc::new(Registry::new(contributions)),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    Harness {
        kernel,
        open,
        script,
    }
}

async fn prompt(kernel: &SessionKernel, addr: &SessionAddr, text: &str) -> EventStream {
    let events = kernel.subscribe(addr, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId(format!("{}-{text}", addr.session)),
            content: vec![ContentPart::Text {
                text: text.to_owned(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    events
}

/// Waits for the root run of `events` to end, past the waits for its subtasks, and returns the
/// session metadata events it saw.
async fn finish(events: &mut EventStream, addr: &SessionAddr) -> Vec<Value> {
    let mut meta = Vec::new();
    loop {
        let env = tokio::time::timeout(Duration::from_secs(30), events.next())
            .await
            .expect("the run did not end within 30 s")
            .expect("the event stream closed");
        match env.ev {
            ServerEvent::DocPatch { scope, value, .. } if scope == "session_meta" => {
                meta.push(value)
            }
            ServerEvent::RunState {
                branch_id, phase, ..
            } if branch_id == addr.branch
                && !matches!(phase, RunPhase::Running | RunPhase::Parked) =>
            {
                assert_eq!(phase, RunPhase::Done);
                return meta;
            }
            _ => {}
        }
    }
}

/// The receipt `(body, is_error)` of the last `set_title` call named `title`.
fn receipt(kernel: &SessionKernel, addr: &SessionAddr, title: &str) -> (String, bool) {
    let id = format!("title-{}", title.trim());
    kernel
        .snapshot(addr)
        .unwrap()
        .nodes
        .into_iter()
        .rev()
        .find(|node| node.kind == NodeKind::ToolResult && node.call_id.as_deref() == Some(&id))
        .map(|node| {
            let error = node
                .meta
                .as_ref()
                .is_some_and(|meta| meta["is_error"] == true);
            (node.body, error)
        })
        .unwrap_or_else(|| panic!("no result for {id}"))
}

fn summary(kernel: &SessionKernel, addr: &SessionAddr) -> SessionSummary {
    let mut all = kernel
        .list_sessions(&SessionQuery::default())
        .unwrap()
        .sessions;
    all.extend(
        kernel
            .list_sessions(&SessionQuery {
                archived: true,
                ..SessionQuery::default()
            })
            .unwrap()
            .sessions,
    );
    all.into_iter()
        .find(|summary| summary.uid == addr.session)
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn title_tool_obeys_manual_lock() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let h = harness(dir.path(), None);
    h.open.send_replace(true);
    let open = || h.kernel.open(workspace.clone(), HostInjection::default());
    let fine = open().await.unwrap();

    // A run names its session, and a later run renames it. The list shows the name, and the
    // metadata version moves with each change.
    let before = summary(&h.kernel, &fine);
    let mut events = prompt(&h.kernel, &fine, "  Release notes  ").await;
    let meta = finish(&mut events, &fine).await;
    let named = summary(&h.kernel, &fine);
    assert_eq!(named.title, "Release notes");
    assert_eq!(named.meta_rev, before.meta_rev + 1);
    assert_eq!(
        meta,
        vec![
            json!({ "title": "Release notes", "title_source": "agent", "meta_rev": named.meta_rev })
        ]
    );
    assert_eq!(
        receipt(&h.kernel, &fine, "Release notes"),
        (json!({ "title": "Release notes" }).to_string(), false)
    );
    let mut events = prompt(&h.kernel, &fine, "Second draft").await;
    finish(&mut events, &fine).await;
    assert_eq!(summary(&h.kernel, &fine).title, "Second draft");

    // A title the person sets locks the name. Later calls fail and change nothing.
    let manual = h
        .kernel
        .update_session(
            &fine.session,
            SessionUpdate {
                expected_meta_rev: summary(&h.kernel, &fine).meta_rev,
                title: Some("Mine".to_owned()),
                archived: None,
                force: false,
                cwd: None,
            },
        )
        .unwrap();
    let mut events = prompt(&h.kernel, &fine, "Agent wins").await;
    let meta = finish(&mut events, &fine).await;
    assert!(meta.is_empty(), "{meta:?}");
    let (body, error) = receipt(&h.kernel, &fine, "Agent wins");
    assert!(
        error && body.contains("the person named this session"),
        "{body}"
    );
    let locked = summary(&h.kernel, &fine);
    assert_eq!(
        (locked.title.as_str(), locked.meta_rev),
        ("Mine", manual.meta_rev)
    );

    // A title the list cannot show fails the call.
    let other = open().await.unwrap();
    let mut events = prompt(&h.kernel, &other, "   ").await;
    finish(&mut events, &other).await;
    let (body, error) = receipt(&h.kernel, &other, "   ");
    assert!(error && body.contains("title must not be empty"), "{body}");

    // The lead names its team. Another member never names its session.
    h.open.send_replace(false);
    let lead = open().await.unwrap();
    let member = open().await.unwrap();
    let mut lead_events = prompt(&h.kernel, &lead, "Team plan").await;
    let mut member_events = prompt(&h.kernel, &member, "Member plan").await;
    let mut conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let id = |addr: &SessionAddr| -> rusqlite::Result<i64> {
            tx.query_row(
                "SELECT id FROM session WHERE uid = ?1",
                [&addr.session],
                |row| row.get(0),
            )
        };
        let (lead_id, member_id) = (id(&lead)?, id(&member)?);
        let source: i64 = tx.query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1",
            [lead_id],
            |row| row.get(0),
        )?;
        tx.execute(
            "INSERT INTO team (id, lead_session_id, preset, budget) VALUES (1, ?1, 'workspace_write', '{}')",
            [lead_id],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id) VALUES (?1, 1)",
            [lead_id],
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, 1, ?2, ?3)",
            params![member_id, lead_id, source],
        )?;
        Ok(())
    })
    .unwrap();
    h.open.send_replace(true);
    finish(&mut lead_events, &lead).await;
    finish(&mut member_events, &member).await;
    assert_eq!(summary(&h.kernel, &lead).title, "Team plan");
    let (body, error) = receipt(&h.kernel, &member, "Member plan");
    assert!(
        error && body.contains("only the lead names its team"),
        "{body}"
    );
    let title: String = conn
        .query_row(
            "SELECT title FROM session WHERE uid = ?1",
            [&member.session],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(title, "");
    let seen = h.script.seen.lock().unwrap().clone();
    let tools = |prompt: &str| {
        seen.iter()
            .rev()
            .find(|(title, _)| title == prompt)
            .map(|(_, tools)| tools.clone())
            .unwrap()
    };
    assert!(
        tools("  Release notes  ")
            .iter()
            .any(|tool| tool == "set_title")
    );
    drop(seen);

    // A synchronous subtask works for its parent and never names the parent's session.
    let sub = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(sub.path().join("workspace")).unwrap();
    let h = harness(
        sub.path(),
        Some(Arc::new(SpawnOnce(AtomicBool::new(false)))),
    );
    h.open.send_replace(true);
    let parent = h
        .kernel
        .open(sub.path().join("workspace"), HostInjection::default())
        .await
        .unwrap();
    let mut events = prompt(&h.kernel, &parent, "Parent title").await;
    finish(&mut events, &parent).await;
    let child = h
        .kernel
        .snapshot(&parent)
        .unwrap()
        .branches
        .into_iter()
        .find(|branch| branch.id != "main")
        .map(|branch| SessionAddr {
            session: parent.session.clone(),
            branch: branch.id,
        })
        .expect("the subtask branch");
    let (body, error) = receipt(&h.kernel, &child, "Child title");
    assert!(
        error && body.contains("a subtask cannot rename its session"),
        "{body}"
    );
    assert_ne!(summary(&h.kernel, &parent).title, "Child title");
}

/// Answers each prompt with a reply, `think` with reasoning, `look` with one `history` call and
/// `name <title>` with `set_title(<title>)`. It names sessions with `answers` in order: each title
/// request records its input, counts as started and waits for `open`.
struct Talk {
    open: watch::Receiver<bool>,
    started: watch::Sender<usize>,
    answers: std::sync::Mutex<VecDeque<Result<String, ModelError>>>,
    inputs: std::sync::Mutex<Vec<TitleInput>>,
    catalog: Option<ModelCatalog>,
    selections: std::sync::Mutex<Vec<Option<ModelSelection>>>,
}

impl Model for Talk {
    fn family(&self) -> &str {
        "talk"
    }

    fn catalog(&self) -> Option<&ModelCatalog> {
        self.catalog.as_ref()
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let Some(Message::User { text, .. }) = request.messages.last() else {
                return Ok(ModelTurn {
                    text: "Looked it up".to_owned(),
                    ..ModelTurn::default()
                });
            };
            let call = |name: &str, args: Value| ModelTurn {
                tool_calls: vec![ToolCallReq {
                    call_id: format!("{name}-{text}"),
                    name: name.to_owned(),
                    args,
                    thought: None,
                }],
                ..ModelTurn::default()
            };
            Ok(match text.as_str() {
                "think" => ModelTurn {
                    reasoning: "secret reasoning".to_owned(),
                    text: "Thought it through".to_owned(),
                    ..ModelTurn::default()
                },
                "look" => call("history", json!({})),
                _ => match text.strip_prefix("name ") {
                    Some(title) => call("set_title", json!({ "title": title })),
                    None => ModelTurn {
                        text: format!("Answer to {text}"),
                        ..ModelTurn::default()
                    },
                },
            })
        })
    }

    fn titles(&self) -> Option<&dyn TitleGenerator> {
        Some(self)
    }
}

impl TitleGenerator for Talk {
    fn generate<'a>(
        &'a self,
        selection: Option<&'a ModelSelection>,
        input: &'a TitleInput,
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            self.selections.lock().unwrap().push(selection.cloned());
            self.inputs.lock().unwrap().push(input.clone());
            self.started.send_modify(|started| *started += 1);
            let mut open = self.open.clone();
            let _ = open.wait_for(|open| *open).await;
            let text = self
                .answers
                .lock()
                .unwrap()
                .pop_front()
                .expect("a queued title answer")?;
            Ok(ModelTurn {
                text,
                usage: Usage {
                    input: Some(40),
                    output: Some(5),
                    ..Usage::default()
                },
                ..ModelTurn::default()
            })
        })
    }
}

/// Waits for the next session metadata change in `events`.
async fn next_meta(events: &mut EventStream) -> Value {
    loop {
        let env = tokio::time::timeout(Duration::from_secs(30), events.next())
            .await
            .expect("no title within 30 s")
            .expect("the event stream closed");
        if let ServerEvent::DocPatch { scope, value, .. } = env.ev
            && scope == "session_meta"
        {
            return value;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn third_turn_claim_is_once_and_user_wins() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (open, gate) = watch::channel(true);
    let (started, mut seen) = watch::channel(0);
    let talk = Arc::new(Talk {
        open: gate,
        started,
        answers: std::sync::Mutex::new(VecDeque::from([
            Ok("# Title: \"Trip   plan.\"".to_owned()),
            Ok("Generated loses".to_owned()),
            Err(ModelError {
                kind: "network".to_owned(),
                message: "the endpoint is down".to_owned(),
            }),
        ])),
        inputs: std::sync::Mutex::new(Vec::new()),
        catalog: None,
        selections: std::sync::Mutex::new(Vec::new()),
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        talk.clone(),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let source = |addr: &SessionAddr| -> (String, bool) {
        conn.query_row(
            "SELECT title_source, title_attempted FROM session WHERE uid = ?1",
            [&addr.session],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap()
    };
    let turn = |addr: SessionAddr, text: &'static str| {
        let kernel = kernel.clone();
        async move {
            let mut events = prompt(&kernel, &addr, text).await;
            finish(&mut events, &addr).await;
        }
    };
    let open_session = || kernel.open(workspace.clone(), HostInjection::default());

    // Two turns earn no title. The third does, made once from the visible start of the
    // conversation: no reasoning, no tool call and no tool result go in.
    let trip = open_session().await.unwrap();
    turn(trip.clone(), "Plan a trip").await;
    turn(trip.clone(), "think").await;
    assert_eq!(source(&trip), ("empty".to_owned(), false));
    let mut events = kernel.subscribe(&trip, Cursor::Live).unwrap();
    turn(trip.clone(), "look").await;
    let meta = next_meta(&mut events).await;
    let titled = summary(&kernel, &trip);
    assert_eq!(titled.title, "Trip plan");
    assert_eq!(
        meta,
        json!({ "title": "Trip plan", "title_source": "generated", "meta_rev": titled.meta_rev })
    );
    assert_eq!(source(&trip), ("generated".to_owned(), true));
    // The title request is recorded as a generation of the session like any model step.
    let title_generations: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM generation g JOIN session s ON s.id = g.session_id
             WHERE s.uid = ?1 AND g.tokens_in = 40 AND g.tokens_out = 5",
            [&trip.session],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(title_generations, 1);
    let turns = |input: &TitleInput| -> Vec<(String, String)> {
        input
            .turns
            .iter()
            .map(|turn| (turn.question.clone(), turn.answer.clone()))
            .collect()
    };
    assert_eq!(
        turns(&talk.inputs.lock().unwrap()[0]),
        [
            ("Plan a trip", "Answer to Plan a trip"),
            ("think", "Thought it through"),
            ("look", "Looked it up"),
        ]
        .map(|(question, answer)| (question.to_owned(), answer.to_owned()))
    );
    // Later turns never ask again, and a run can still replace the generated title.
    turn(trip.clone(), "Fourth turn").await;
    turn(trip.clone(), "name Better trip").await;
    assert_eq!(summary(&kernel, &trip).title, "Better trip");
    assert_eq!(source(&trip).0, "agent");

    // A person who names the session while the title is being made wins.
    let mine = open_session().await.unwrap();
    turn(mine.clone(), "First").await;
    turn(mine.clone(), "Second").await;
    open.send_replace(false);
    turn(mine.clone(), "Third").await;
    seen.wait_for(|started| *started == 2).await.unwrap();
    let renamed = kernel
        .update_session(
            &mine.session,
            SessionUpdate {
                expected_meta_rev: summary(&kernel, &mine).meta_rev,
                title: Some("Mine".to_owned()),
                archived: None,
                force: false,
                cwd: None,
            },
        )
        .unwrap();
    open.send_replace(true);
    turn(mine.clone(), "Fourth").await;
    let kept = summary(&kernel, &mine);
    assert_eq!(
        (kept.title.as_str(), kept.meta_rev),
        ("Mine", renamed.meta_rev)
    );
    assert_eq!(source(&mine), ("user".to_owned(), true));

    // A session a run named earns no generated title.
    let named = open_session().await.unwrap();
    for text in ["name Agent title", "Two", "Three", "Four"] {
        turn(named.clone(), text).await;
    }
    assert_eq!(summary(&kernel, &named).title, "Agent title");
    assert_eq!(source(&named), ("agent".to_owned(), false));

    // A failed request leaves the first message as the title, and the claim never comes back.
    let failed = open_session().await.unwrap();
    for text in ["Fail first", "Fail second", "Fail third"] {
        turn(failed.clone(), text).await;
    }
    seen.wait_for(|started| *started == 3).await.unwrap();
    turn(failed.clone(), "Fail fourth").await;
    assert_eq!(summary(&kernel, &failed).title, "Fail first");
    assert_eq!(source(&failed), ("empty".to_owned(), true));
    assert_eq!(*seen.borrow(), 3);
    assert_eq!(talk.inputs.lock().unwrap().len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn turn_two_close_never_claims_third_turn_title_on_model_switch() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (open, gate) = watch::channel(false);
    let (started, mut seen) = watch::channel(0);
    let catalog = ModelCatalog::new(
        vec!["org/model-a".to_owned(), "org/model-b".to_owned()],
        |_| Vec::new(),
    )
    .unwrap();
    let talk = Arc::new(Talk {
        open: gate,
        started,
        answers: std::sync::Mutex::new(VecDeque::from([Ok("Third turn title".to_owned())])),
        inputs: std::sync::Mutex::new(Vec::new()),
        catalog: Some(catalog),
        selections: std::sync::Mutex::new(Vec::new()),
    });
    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        talk.clone(),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let attempted = |addr: &SessionAddr| -> bool {
        conn.query_row(
            "SELECT title_attempted FROM session WHERE uid = ?1",
            [&addr.session],
            |row| row.get(0),
        )
        .unwrap()
    };
    let addr = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();

    for (idx, text) in ["One", "Two"].into_iter().enumerate() {
        let mut events = prompt(&kernel, &addr, text).await;
        finish(&mut events, &addr).await;
        if idx == 1 {
            // Switch model and start turn three immediately after turn two emits Done.
            let expected_head = kernel.snapshot(&addr).unwrap().head;
            kernel
                .dispatch(KernelCommand::SelectModel {
                    addr: addr.clone(),
                    op: OpId(format!("{}-select", addr.session)),
                    expected_head,
                    model: "org/model-b".to_owned(),
                    effort: None,
                })
                .await
                .unwrap();
            let mut turn_three = prompt(&kernel, &addr, "Three").await;
            finish(&mut turn_three, &addr).await;
        }
    }

    // Closing the third root run claims the title in the same transaction before the async task
    // finishes.
    assert!(attempted(&addr));
    seen.wait_for(|count| *count == 1).await.unwrap();
    let mut live = kernel.subscribe(&addr, Cursor::Live).unwrap();
    open.send_replace(true);
    let meta = next_meta(&mut live).await;
    assert_eq!(meta["title"], "Third turn title");
    assert_eq!(summary(&kernel, &addr).title, "Third turn title");

    let selections = talk.selections.lock().unwrap();
    assert_eq!(selections.len(), 1);
    assert_eq!(
        selections[0].as_ref().map(|selection| selection.model.as_str()),
        Some("org/model-b")
    );
    let inputs = talk.inputs.lock().unwrap();
    assert_eq!(inputs.len(), 1);
    let turns: Vec<(String, String)> = inputs[0]
        .turns
        .iter()
        .map(|turn| (turn.question.clone(), turn.answer.clone()))
        .collect();
    assert_eq!(
        turns,
        [
            ("One", "Answer to One"),
            ("Two", "Answer to Two"),
            ("Three", "Answer to Three"),
        ]
        .map(|(q, a)| (q.to_owned(), a.to_owned()))
    );
}

/// Spawns one subtask at the start of the third root turn.
struct SpawnOnThirdTurn(AtomicUsize);

impl LoopDriver for SpawnOnThirdTurn {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            Ok(match input.phase {
                DriverPhase::Ready if input.depth == 0 => {
                    if self.0.fetch_add(1, Ordering::SeqCst) == 2 {
                        Directive::SpawnSubtask {
                            prompt: "Child work".to_owned(),
                        }
                    } else {
                        Directive::CallModel {}
                    }
                }
                DriverPhase::Ready => Directive::CallModel {},
                DriverPhase::ToolsPending => Directive::RunTools {},
                DriverPhase::ModelComplete => Directive::Finish {},
            })
        })
    }
}

/// Holds the third root model call until `parent_open` turns true, so the test can inspect DB
/// state right after the synchronous subtask finishes done.
struct SubtaskTitleProbe {
    parent_entered: watch::Sender<bool>,
    parent_open: watch::Receiver<bool>,
    title_started: watch::Sender<usize>,
    title_open: watch::Receiver<bool>,
}

impl Model for SubtaskTitleProbe {
    fn family(&self) -> &str {
        "probe"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let has_three = request
                .messages
                .iter()
                .any(|msg| matches!(msg, Message::User { text, .. } if text == "Three"));
            let text = match request.messages.last() {
                Some(Message::User { text, .. }) => text.clone(),
                _ => "settled".to_owned(),
            };
            if has_three && text != "Child work" {
                self.parent_entered.send_replace(true);
                let mut open = self.parent_open.clone();
                let _ = open.wait_for(|open| *open).await;
            }
            Ok(ModelTurn {
                text: format!("Answer to {text}"),
                ..ModelTurn::default()
            })
        })
    }

    fn titles(&self) -> Option<&dyn TitleGenerator> {
        Some(self)
    }
}

impl TitleGenerator for SubtaskTitleProbe {
    fn generate<'a>(
        &'a self,
        _: Option<&'a ModelSelection>,
        _: &'a TitleInput,
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            self.title_started.send_modify(|count| *count += 1);
            let mut open = self.title_open.clone();
            let _ = open.wait_for(|open| *open).await;
            Ok(ModelTurn {
                text: "Parent generated title".to_owned(),
                ..ModelTurn::default()
            })
        })
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sync_subtask_during_third_turn_never_claims_title() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let (parent_entered, mut parent_seen) = watch::channel(false);
    let (parent_open, parent_gate) = watch::channel(false);
    let (title_started, mut title_seen) = watch::channel(0);
    let (title_open, title_gate) = watch::channel(true);
    let probe = Arc::new(SubtaskTitleProbe {
        parent_entered,
        parent_open: parent_gate,
        title_started,
        title_open: title_gate,
    });
    let mut contributions = builtin::core_contributions(PermissionMode::Ask);
    contributions.push(Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "spawn-on-third".to_owned(),
        order: 0,
        item: Item::Driver(Arc::new(SpawnOnThirdTurn(AtomicUsize::new(0)))),
    });
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: probe,
        registry: Arc::new(Registry::new(contributions)),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let attempted = |addr: &SessionAddr| -> bool {
        conn.query_row(
            "SELECT title_attempted FROM session WHERE uid = ?1",
            [&addr.session],
            |row| row.get(0),
        )
        .unwrap()
    };
    let addr = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();

    for text in ["One", "Two"] {
        let mut events = prompt(&kernel, &addr, text).await;
        finish(&mut events, &addr).await;
    }
    assert!(!attempted(&addr));

    // Turn three spawns a synchronous subtask first, which finishes done while the branch already
    // has three user turns. Wait until the parent resumes and calls the model.
    let mut turn_three = prompt(&kernel, &addr, "Three").await;
    parent_seen.wait_for(|entered| *entered).await.unwrap();
    assert!(!attempted(&addr));
    assert_eq!(*title_seen.borrow(), 0);

    // Let the root run finish. Now the title is claimed and generated once.
    let mut live = kernel.subscribe(&addr, Cursor::Live).unwrap();
    parent_open.send_replace(true);
    finish(&mut turn_three, &addr).await;
    assert!(attempted(&addr));
    title_seen.wait_for(|count| *count == 1).await.unwrap();
    let meta = next_meta(&mut live).await;
    assert_eq!(meta["title"], "Parent generated title");
    assert_eq!(*title_seen.borrow(), 1);
    let _ = title_open;
}
