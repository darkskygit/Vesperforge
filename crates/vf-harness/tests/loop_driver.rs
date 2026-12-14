//! Loop decisions through the same kernel entry point used by the front ends.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Principal, Registry, Tool, ToolCtx,
    ToolDecision, ToolGuard, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{
    ApprovalDecision, ContentPart, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::tree::{ExecClass, ExecStatus, NodeKind, OpId, SessionAddr};

#[derive(Default)]
struct ScriptModel {
    requests: Mutex<Vec<ModelRequest>>,
    tool_calls: usize,
}

impl Model for ScriptModel {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let mut requests = self.requests.lock().unwrap();
            requests.push(request);
            let mut turn = ModelTurn {
                text: "answer".to_owned(),
                ..ModelTurn::default()
            };
            if requests.len() == 1 {
                turn.tool_calls = (0..self.tool_calls)
                    .map(|index| ToolCallReq {
                        call_id: format!("call-{index}"),
                        name: "fixture".to_owned(),
                        args: json!({"index": index}),
                        thought: None,
                    })
                    .collect();
            }
            Ok(turn)
        })
    }
}

struct ScriptDriver {
    seen: Mutex<Vec<DriverPhase>>,
    decide: fn(DriverPhase) -> Directive,
}

impl ScriptDriver {
    fn new(decide: fn(DriverPhase) -> Directive) -> Arc<Self> {
        Arc::new(Self {
            seen: Mutex::new(Vec::new()),
            decide,
        })
    }
}

impl LoopDriver for ScriptDriver {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            self.seen.lock().unwrap().push(input.phase);
            Ok((self.decide)(input.phase))
        })
    }
}

#[derive(Default)]
struct WaitingDriver {
    started: Notify,
    reply: Notify,
}

impl LoopDriver for WaitingDriver {
    fn decide<'a>(&'a self, _input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            self.started.notify_one();
            self.reply.notified().await;
            Ok(Directive::Finish {})
        })
    }
}

struct PauseAtFirstCompletion {
    reached: Notify,
    release: Notify,
    completions: AtomicUsize,
    first_reply: Directive,
}

impl PauseAtFirstCompletion {
    fn new(first_reply: Directive) -> Arc<Self> {
        Arc::new(Self {
            reached: Notify::new(),
            release: Notify::new(),
            completions: AtomicUsize::new(0),
            first_reply,
        })
    }
}

impl LoopDriver for PauseAtFirstCompletion {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            match input.phase {
                DriverPhase::Ready => Ok(Directive::CallModel {}),
                DriverPhase::ModelComplete => {
                    if self.completions.fetch_add(1, Ordering::Relaxed) == 0 {
                        self.reached.notify_one();
                        self.release.notified().await;
                        return Ok(self.first_reply.clone());
                    }
                    Ok(Directive::Finish {})
                }
                DriverPhase::ToolsPending => panic!("the fixture returns text only"),
            }
        })
    }
}

struct FixtureTool {
    spec: ToolSpec,
    inputs: Mutex<Vec<Value>>,
}

impl Tool for FixtureTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn freeze_args(&self, mut args: Value) -> Result<Value, String> {
        args["frozen"] = json!(true);
        Ok(args)
    }

    fn call<'a>(&'a self, args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            self.inputs.lock().unwrap().push(args);
            ToolOutput::ok("fixture result")
        })
    }
}

struct FixedGuard {
    vote: ToolDecision,
    seen: Mutex<Vec<(Principal, String, Value)>>,
}

impl ToolGuard for FixedGuard {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        self.seen.lock().unwrap().push((
            input.principal.clone(),
            input.tool.to_owned(),
            input.args.clone(),
        ));
        Ok(self.vote)
    }
}

fn driver_contribution(id: &str, driver: Arc<dyn LoopDriver>) -> Contribution {
    Contribution {
        origin: Origin::UserGlobal,
        plugin_id: id.to_owned(),
        order: 0,
        item: Item::Driver(driver),
    }
}

struct Fixture {
    dir: tempfile::TempDir,
    kernel: SessionKernel,
    addr: SessionAddr,
    events: EventStream,
    model: Arc<ScriptModel>,
    tool: Arc<FixtureTool>,
    guard: Arc<FixedGuard>,
    registry: Arc<Registry>,
}

impl Fixture {
    async fn start(
        driver: Option<Arc<dyn LoopDriver>>,
        tool_calls: usize,
        vote: ToolDecision,
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let model = Arc::new(ScriptModel {
            tool_calls,
            ..ScriptModel::default()
        });
        let tool = Arc::new(FixtureTool {
            spec: ToolSpec {
                name: "fixture".to_owned(),
                description: "Record test calls".to_owned(),
                parameters: json!({"type": "object"}),
                class: ExecClass::Read,
            },
            inputs: Mutex::new(Vec::new()),
        });
        let guard = Arc::new(FixedGuard {
            vote,
            seen: Mutex::new(Vec::new()),
        });
        let mut contributions = vec![
            Contribution {
                origin: Origin::Core,
                plugin_id: "fixture".to_owned(),
                order: 0,
                item: Item::Tool(tool.clone()),
            },
            Contribution {
                origin: Origin::Core,
                plugin_id: "fixture".to_owned(),
                order: 0,
                item: Item::Guard(guard.clone()),
            },
        ];
        if let Some(driver) = driver {
            contributions.push(driver_contribution("alternate", driver));
        }
        let registry = Arc::new(Registry::new(contributions));
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().join("state"),
            model: model.clone(),
            registry: registry.clone(),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let ws = dir.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        let addr = kernel
            .open(ws.canonicalize().unwrap(), HostInjection::default())
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        Self {
            dir,
            kernel,
            addr,
            events,
            model,
            tool,
            guard,
            registry,
        }
    }

    async fn prompt(&self) -> i64 {
        self.kernel
            .dispatch(KernelCommand::Prompt {
                addr: self.addr.clone(),
                op: OpId("prompt".to_owned()),
                content: vec![ContentPart::Text {
                    text: "prompt".to_owned(),
                }],
                expected_head: None,
                turn_key: Some("turn".to_owned()),
                plan_implement: false,
            })
            .await
            .unwrap()
            .run
            .unwrap()
    }

    async fn steer(&self, text: &str) {
        self.kernel
            .dispatch(KernelCommand::Steer {
                addr: self.addr.clone(),
                op: OpId("steer".to_owned()),
                turn_key: "turn".to_owned(),
                content: vec![ContentPart::Text {
                    text: text.to_owned(),
                }],
            })
            .await
            .unwrap();
    }

    async fn next_matching(&mut self, predicate: impl Fn(&ServerEvent) -> bool) -> ServerEvent {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let event = self.events.next().await.unwrap().ev;
                if predicate(&event) {
                    return event;
                }
            }
        })
        .await
        .expect("expected run event did not arrive")
    }

    async fn end(&mut self) -> RunPhase {
        let ServerEvent::RunState { phase, .. } = self
            .next_matching(|event| {
                matches!(
                    event,
                    ServerEvent::RunState {
                        phase: RunPhase::Done
                            | RunPhase::Failed
                            | RunPhase::Aborted
                            | RunPhase::Interrupted,
                        ..
                    }
                )
            })
            .await
        else {
            unreachable!()
        };
        phase
    }

    fn model_calls(&self) -> usize {
        self.model.requests.lock().unwrap().len()
    }
}

#[tokio::test]
async fn core_driver_settles_model_tool_calls_without_an_alternate() {
    let mut fixture = Fixture::start(None, 1, ToolDecision::Allow).await;
    fixture.prompt().await;
    assert_eq!(fixture.end().await, RunPhase::Done);
    assert_eq!(fixture.model_calls(), 2);
    assert_eq!(
        *fixture.tool.inputs.lock().unwrap(),
        [json!({"index": 0, "frozen": true})]
    );
    let snapshot = fixture.kernel.snapshot(&fixture.addr).unwrap();
    assert_eq!(snapshot.nodes.last().unwrap().kind, NodeKind::Assistant);
    let receipt = snapshot
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult)
        .unwrap();
    assert!(
        receipt.meta.as_ref().unwrap()["duration_ms"].is_u64(),
        "a tool that ran records how long it ran"
    );
}

#[tokio::test]
async fn alternate_driver_can_finish_before_the_first_model_call() {
    let alternate = ScriptDriver::new(|_| Directive::Finish {});
    let mut fixture = Fixture::start(Some(alternate.clone()), 0, ToolDecision::Allow).await;
    fixture.prompt().await;
    assert_eq!(fixture.end().await, RunPhase::Done);
    assert_eq!(fixture.model_calls(), 0);
    assert_eq!(*alternate.seen.lock().unwrap(), [DriverPhase::Ready]);
    let snapshot = fixture.kernel.snapshot(&fixture.addr).unwrap();
    assert_eq!(snapshot.nodes.last().unwrap().kind, NodeKind::User);
}

#[tokio::test]
async fn forbidden_finish_with_pending_calls_leaves_core_to_settle_the_batch() {
    let alternate = ScriptDriver::new(|phase| match phase {
        DriverPhase::Ready => Directive::CallModel {},
        _ => Directive::Finish {},
    });
    let mut fixture = Fixture::start(Some(alternate.clone()), 2, ToolDecision::Allow).await;
    fixture.prompt().await;
    assert_eq!(fixture.end().await, RunPhase::Done);
    assert_eq!(fixture.model_calls(), 2);
    let mut inputs = fixture.tool.inputs.lock().unwrap().clone();
    inputs.sort_by_key(|args| args["index"].as_u64());
    assert_eq!(
        inputs,
        [
            json!({"index": 0, "frozen": true}),
            json!({"index": 1, "frozen": true}),
        ]
    );
    assert_eq!(
        *alternate.seen.lock().unwrap(),
        [DriverPhase::Ready, DriverPhase::ToolsPending]
    );
}

#[tokio::test]
async fn alternate_driver_tool_batches_still_require_human_approval() {
    let alternate = ScriptDriver::new(|phase| match phase {
        DriverPhase::Ready => Directive::CallModel {},
        DriverPhase::ToolsPending => Directive::RunTools {},
        DriverPhase::ModelComplete => Directive::Finish {},
    });
    let mut fixture = Fixture::start(Some(alternate.clone()), 1, ToolDecision::AskHuman).await;
    let run_id = fixture.prompt().await;
    let ServerEvent::ApprovalRequested {
        approval,
        run_id: approval_run,
        tool,
        args,
        principal,
        ..
    } = fixture
        .next_matching(|event| matches!(event, ServerEvent::ApprovalRequested { .. }))
        .await
    else {
        unreachable!()
    };
    let frozen = json!({"index": 0, "frozen": true});
    assert_eq!(approval_run, run_id);
    assert_eq!(tool, "fixture");
    assert_eq!(args, frozen);
    assert_eq!(principal, format!("root:{run_id}"));
    {
        let seen = fixture.guard.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let (subject, name, args) = &seen[0];
        assert!(subject.is_root());
        assert_eq!(subject.run(), run_id);
        assert_eq!(subject.label(), principal);
        assert_eq!(name, &tool);
        assert_eq!(args, &frozen);
    }
    let approved_call = approval.call_node_id;
    let conn = db::open(&fixture.dir.path().join("state/harness.sqlite")).unwrap();
    let (state, stored_args): (String, String) = conn
        .query_row(
            "SELECT state, final_args_json FROM exec WHERE call_node_id = ?1",
            [approved_call],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(state, "awaiting");
    assert_eq!(serde_json::from_str::<Value>(&stored_args).unwrap(), frozen);
    assert!(fixture.tool.inputs.lock().unwrap().is_empty());
    fixture
        .kernel
        .dispatch(KernelCommand::Resolve {
            approval,
            decision: ApprovalDecision::Deny,
        })
        .await
        .unwrap();
    let denied = fixture
        .next_matching(|event| {
            matches!(
                event,
                ServerEvent::ToolCallUpdated {
                    status: ExecStatus::Denied,
                    ..
                }
            )
        })
        .await;
    assert!(
        matches!(denied, ServerEvent::ToolCallUpdated { run_id: id, call_node_id, tool, .. }
        if id == run_id && call_node_id == approved_call && tool == "fixture")
    );
    assert_eq!(fixture.end().await, RunPhase::Done);
    assert_eq!(fixture.model_calls(), 2);
    assert_eq!(
        *alternate.seen.lock().unwrap(),
        [
            DriverPhase::Ready,
            DriverPhase::ToolsPending,
            DriverPhase::Ready,
            DriverPhase::ModelComplete
        ]
    );
    assert!(fixture.tool.inputs.lock().unwrap().is_empty());
    let snapshot = fixture.kernel.snapshot(&fixture.addr).unwrap();
    let call = snapshot
        .nodes
        .iter()
        .find(|node| node.id == approved_call)
        .unwrap();
    assert_eq!(call.kind, NodeKind::ToolCall);
    assert_eq!(call.call_id.as_deref(), Some("call-0"));
    let receipt = snapshot
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult)
        .unwrap();
    assert_eq!(receipt.call_node_id, Some(approved_call));
    assert_eq!(receipt.call_id, call.call_id);
    assert!(
        receipt
            .meta
            .as_ref()
            .is_some_and(|meta| meta["is_error"] == true && meta.get("duration_ms").is_none())
    );
}

#[tokio::test]
async fn cancelling_a_pending_driver_decision_prevents_effects() {
    let alternate = Arc::new(WaitingDriver::default());
    let mut fixture = Fixture::start(Some(alternate.clone()), 1, ToolDecision::Allow).await;
    fixture.prompt().await;
    tokio::time::timeout(Duration::from_secs(10), alternate.started.notified())
        .await
        .expect("driver was not queried");
    fixture
        .kernel
        .dispatch(KernelCommand::Cancel {
            addr: fixture.addr.clone(),
        })
        .await
        .unwrap();
    assert_eq!(fixture.end().await, RunPhase::Aborted);
    assert_eq!(fixture.model_calls(), 0);
    assert!(fixture.tool.inputs.lock().unwrap().is_empty());
}

#[tokio::test]
async fn revoked_driver_reply_falls_back_to_core_without_using_its_replacement() {
    let alternate = Arc::new(WaitingDriver::default());
    let replacement = ScriptDriver::new(|_| Directive::Finish {});
    let mut fixture = Fixture::start(Some(alternate.clone()), 0, ToolDecision::Allow).await;
    fixture.prompt().await;
    tokio::time::timeout(Duration::from_secs(10), alternate.started.notified())
        .await
        .expect("driver was not queried");
    fixture
        .registry
        .publish_global(vec![driver_contribution(
            "replacement",
            replacement.clone(),
        )])
        .unwrap();
    alternate.reply.notify_one();
    assert_eq!(fixture.end().await, RunPhase::Done);
    assert_eq!(fixture.model_calls(), 1);
    assert!(replacement.seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn steer_queued_while_the_driver_finishes_reopens_the_model_boundary() {
    let alternate = PauseAtFirstCompletion::new(Directive::Finish {});
    let mut fixture = Fixture::start(Some(alternate.clone()), 0, ToolDecision::Allow).await;
    fixture.prompt().await;
    tokio::time::timeout(Duration::from_secs(10), alternate.reached.notified())
        .await
        .expect("driver did not reach its first finish");
    fixture.steer("follow up").await;
    alternate.release.notify_one();
    assert_eq!(fixture.end().await, RunPhase::Done);
    assert_eq!(fixture.model_calls(), 2);
    let snapshot = fixture.kernel.snapshot(&fixture.addr).unwrap();
    assert_eq!(snapshot.steer[0].status, "applied");
    assert_eq!(snapshot.nodes[snapshot.nodes.len() - 2].body, "follow up");
}

#[tokio::test]
async fn call_model_after_completion_applies_steer_and_refreshes_tools() {
    let alternate = PauseAtFirstCompletion::new(Directive::CallModel {});
    let mut fixture = Fixture::start(Some(alternate.clone()), 0, ToolDecision::Allow).await;
    fixture.prompt().await;
    tokio::time::timeout(Duration::from_secs(10), alternate.reached.notified())
        .await
        .expect("driver did not reach its first model completion");

    let refreshed = ToolSpec {
        name: "refreshed".to_owned(),
        ..fixture.tool.spec.clone()
    };
    fixture
        .registry
        .publish_global(vec![
            driver_contribution("alternate", alternate.clone()),
            Contribution {
                origin: Origin::Core,
                plugin_id: "fixture".to_owned(),
                order: 0,
                item: Item::Tool(Arc::new(FixtureTool {
                    spec: refreshed.clone(),
                    inputs: Mutex::new(Vec::new()),
                })),
            },
        ])
        .unwrap();
    fixture.steer("follow up").await;
    alternate.release.notify_one();

    assert_eq!(fixture.end().await, RunPhase::Done);
    assert_eq!(alternate.completions.load(Ordering::Relaxed), 2);
    let requests = fixture.model.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(requests[0].tools.contains(&fixture.tool.spec));
    assert!(!requests[0].tools.contains(&refreshed));
    assert!(requests[1].tools.contains(&refreshed));
    assert!(!requests[1].tools.contains(&fixture.tool.spec));
    assert!(matches!(
        requests[1].messages.last(),
        Some(Message::User { text, steered: true, .. }) if text == "follow up"
    ));
}

#[test]
fn wire_directives_reject_extra_fields_and_invalid_transitions() {
    for wire in [
        json!({"kind": "run_tools", "args": {"index": 1}}),
        json!({"kind": "call_model", "principal": "root:1"}),
        json!({"kind": "await_user"}),
        json!({"kind": "spawn_subtask", "prompt": "test", "depth": 0}),
    ] {
        assert!(
            serde_json::from_value::<Directive>(wire.clone()).is_err(),
            "{wire}"
        );
    }
    let pending = DriverInput {
        phase: DriverPhase::ToolsPending,
        pending_tools: 2,
        model_calls_left: 3,
        tool_calls_left: 2,
        subtasks_left: 1,
        depth: 0,
    };
    let batch = serde_json::from_value::<Directive>(json!({"kind": "run_tools"})).unwrap();
    assert!(batch.validate(&pending).is_ok());
    assert!(Directive::CallModel {}.validate(&pending).is_err());
    let child = DriverInput {
        phase: DriverPhase::Ready,
        pending_tools: 0,
        depth: 1,
        ..pending
    };
    assert!(batch.validate(&child).is_err());
    assert!(Directive::Park {}.validate(&child).is_err());
    for question in ["  ".to_owned(), "é".repeat(2049)] {
        assert!(Directive::AwaitUser { question }.validate(&child).is_err());
    }
}

#[tokio::test]
async fn tool_budget_rejects_an_entire_batch_before_any_call_runs() {
    let alternate = ScriptDriver::new(|phase| match phase {
        DriverPhase::ToolsPending => Directive::RunTools {},
        _ => Directive::CallModel {},
    });
    let mut fixture = Fixture::start(Some(alternate.clone()), 257, ToolDecision::AskHuman).await;
    let run_id = fixture.prompt().await;
    let error = fixture
        .next_matching(|event| {
            assert!(!matches!(
                event,
                ServerEvent::ApprovalRequested { .. }
                    | ServerEvent::ToolCallUpdated {
                        status: ExecStatus::Awaiting | ExecStatus::Intent,
                        ..
                    }
            ));
            matches!(event, ServerEvent::Error { .. })
        })
        .await;
    assert!(matches!(error, ServerEvent::Error { code, .. } if code == "driver_budget"));
    assert_eq!(fixture.end().await, RunPhase::Failed);
    assert_eq!(fixture.model_calls(), 1);
    assert_eq!(
        *alternate.seen.lock().unwrap(),
        [DriverPhase::Ready, DriverPhase::ToolsPending]
    );
    assert!(fixture.tool.inputs.lock().unwrap().is_empty());
    assert!(fixture.guard.seen.lock().unwrap().is_empty());
    assert!(
        fixture
            .kernel
            .snapshot(&fixture.addr)
            .unwrap()
            .approvals
            .is_empty()
    );
    let conn = db::open(&fixture.dir.path().join("state/harness.sqlite")).unwrap();
    let exec_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM exec WHERE run_id = ?1",
            [run_id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(exec_count, 0);
}

#[tokio::test]
async fn model_budget_prevents_an_alternate_from_repeating_forever() {
    let alternate = ScriptDriver::new(|_| Directive::CallModel {});
    let mut fixture = Fixture::start(Some(alternate), 0, ToolDecision::Allow).await;
    fixture.prompt().await;
    let error = fixture
        .next_matching(|event| matches!(event, ServerEvent::Error { .. }))
        .await;
    let ServerEvent::Error { code, message, .. } = error else {
        unreachable!("matched an error")
    };
    assert_eq!(code, "driver_budget");
    assert_eq!(fixture.end().await, RunPhase::Failed);
    assert_eq!(fixture.model_calls(), 64);
    // A reload still shows why the latest run failed.
    let failure = fixture.kernel.snapshot(&fixture.addr).unwrap().failure.unwrap();
    assert_eq!(failure.message, message);
}

#[tokio::test]
async fn await_user_commits_the_question_and_returns_control_to_the_host() {
    let alternate = ScriptDriver::new(|_| Directive::AwaitUser {
        question: "Which option?".to_owned(),
    });
    let mut fixture = Fixture::start(Some(alternate), 0, ToolDecision::Allow).await;
    fixture.prompt().await;
    assert_eq!(fixture.end().await, RunPhase::Done);
    assert_eq!(fixture.model_calls(), 0);
    let snapshot = fixture.kernel.snapshot(&fixture.addr).unwrap();
    let last = snapshot.nodes.last().unwrap();
    assert_eq!(last.kind, NodeKind::Assistant);
    assert_eq!(last.body, "Which option?");
    assert!(snapshot.run.is_none());
}
