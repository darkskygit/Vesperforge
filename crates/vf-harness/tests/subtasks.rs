//! Run the checked subtask directive through the normal model and tool loop.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::ext::hooks::{HookFailure, HookPoint, LifecycleHook};
use vf_harness::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use vf_harness::ext::state::StateSnapshot;
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Registry, Tool, ToolCtx, ToolDecision,
    ToolGuard, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ApprovalSource, ContentPart, Envelope, KernelCommand, RunPhase,
    ServerEvent, WaitFor, WaitKind,
};
use vf_harness_proto::tree::{ExecClass, NodeKind, OpId, SessionAddr};

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Normal,
    Exhaust,
    HoldTool,
    HoldResult,
    HoldAfterRun,
    HoldPostTool,
    ExhaustSpawns,
    ExhaustTools,
    Park,
}

struct Script {
    mode: Mode,
    held: AtomicBool,
    entered: Notify,
    release: Notify,
    depth: u8,
    vote: ToolDecision,
    spec: ToolSpec,
    calls: AtomicUsize,
    guarded: Mutex<Vec<i64>>,
    host_tool_visible: Mutex<Vec<bool>>,
    inputs: Mutex<Vec<DriverInput>>,
    requests: Mutex<Vec<String>>,
}

impl Script {
    fn new(vote: ToolDecision, depth: u8, mode: Mode) -> Self {
        Self {
            depth,
            vote,
            mode,
            held: AtomicBool::new(false),
            entered: Notify::new(),
            release: Notify::new(),
            spec: ToolSpec {
                name: "inspect".into(),
                description: "inspect a part".into(),
                parameters: json!({"type":"object","properties":{"part":{"type":"integer"}}}),
                class: ExecClass::Read,
            },
            calls: AtomicUsize::new(0),
            guarded: Mutex::default(),
            host_tool_visible: Mutex::default(),
            inputs: Mutex::default(),
            requests: Mutex::default(),
        }
    }

    async fn hold_once(&self, point: Mode) {
        if self.mode == point && !self.held.swap(true, Ordering::SeqCst) {
            self.entered.notify_one();
            self.release.notified().await;
        }
    }
}

impl LifecycleHook for Script {
    fn point(&self) -> HookPoint {
        if self.mode == Mode::HoldPostTool {
            HookPoint::PostTool
        } else {
            HookPoint::AfterRun
        }
    }

    fn call<'a>(
        &'a self,
        _: Value,
        _: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, Result<Value, HookFailure>> {
        Box::pin(async move {
            self.hold_once(self.mode).await;
            Ok(json!({}))
        })
    }
}

impl LoopDriver for Script {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            let first = {
                let mut inputs = self.inputs.lock().unwrap();
                let first = !inputs.iter().any(|old| old.depth == input.depth);
                inputs.push(*input);
                first
            };
            Ok(match input.phase {
                DriverPhase::Ready if self.mode == Mode::Park => Directive::Park {},
                DriverPhase::Ready if self.mode == Mode::ExhaustSpawns && input.depth > 0 => {
                    Directive::Finish {}
                }
                DriverPhase::Ready
                    if (first || self.mode == Mode::ExhaustSpawns) && input.depth < self.depth =>
                {
                    Directive::SpawnSubtask {
                        prompt: "inspect".into(),
                    }
                }
                DriverPhase::Ready => Directive::CallModel {},
                DriverPhase::ToolsPending => Directive::RunTools {},
                DriverPhase::ModelComplete if self.mode == Mode::Exhaust && input.depth == 0 => {
                    Directive::CallModel {}
                }
                DriverPhase::ModelComplete => Directive::Finish {},
            })
        })
    }
}

fn probe(id: &str, part: usize) -> ToolCallReq {
    ToolCallReq {
        call_id: id.into(),
        name: "inspect".into(),
        args: json!({"part": part}),
        thought: None,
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
            self.host_tool_visible
                .lock()
                .unwrap()
                .push(request.tools.iter().any(|tool| tool.name == "host_only"));
            let mut turn = ModelTurn::default();
            let input = match request.messages.last().unwrap() {
                Message::User { text, .. }
                    if text == "inspect"
                        || (text == "delegate" && self.mode == Mode::HoldPostTool) =>
                {
                    turn.tool_calls.push(probe("probe", 7));
                    if self.mode == Mode::HoldPostTool {
                        turn.tool_calls.push(probe("pending", 8));
                    }
                    text.clone()
                }
                Message::User { text, .. } if text == "fresh" => {
                    turn.tool_calls.push(probe("fresh", 9));
                    text.clone()
                }
                Message::User { text, .. } if self.mode == Mode::ExhaustTools => {
                    turn.tool_calls = (0..256).map(|i| probe(&format!("batch-{i}"), 7)).collect();
                    text.clone()
                }
                Message::ToolResult {
                    content, is_error, ..
                } => {
                    self.hold_once(Mode::HoldResult).await;
                    turn.text = if *is_error { "blocked" } else { "verified" }.into();
                    content.clone()
                }
                Message::User { text, .. } => {
                    turn.text = "parent reply".into();
                    text.clone()
                }
                Message::Assistant { text, .. } if self.mode == Mode::Exhaust => {
                    turn.text = "continue".into();
                    text.clone()
                }
                other => panic!("unexpected final message {other:?}"),
            };
            self.requests.lock().unwrap().push(input);
            Ok(turn)
        })
    }
}

impl ToolGuard for Script {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        self.guarded.lock().unwrap().push(input.principal.run());
        if input.args["part"] == 8 {
            return Ok(ToolDecision::AskHuman);
        }
        // A child-only vote would bypass this restriction on the root.
        Ok(if input.principal.is_root() {
            self.vote
        } else {
            ToolDecision::Allow
        })
    }
}

impl Tool for Script {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }
    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            self.hold_once(Mode::HoldTool).await;
            ToolOutput::ok("receipt")
        })
    }
}

fn contribution(item: Item) -> Contribution {
    Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "test".into(),
        order: 0,
        item,
    }
}

fn open(dir: &Path, script: &Arc<Script>) -> SessionKernel {
    static BUDGETS: Once = Once::new();
    BUDGETS.call_once(|| {
        SessionKernel::configure_process_loop_budget(Some(64), Some(256)).unwrap();
    });
    let mut items = vec![
        contribution(Item::Driver(script.clone())),
        contribution(Item::Tool(script.clone())),
    ];
    if matches!(script.mode, Mode::HoldAfterRun | Mode::HoldPostTool) {
        items.push(contribution(Item::Hook(script.clone())));
    }
    SessionKernel::start(KernelConfig {
        data_dir: dir.join("data"),
        model: script.clone(),
        registry: Arc::new(Registry::new(items)),
        streams: None,
        log_poll: Some(Duration::from_millis(15)),
    })
    .unwrap()
}

struct Turn {
    kernel: SessionKernel,
    script: Arc<Script>,
    addr: SessionAddr,
    root: i64,
    user: i64,
    events: EventStream,
}

fn prompt(addr: &SessionAddr) -> KernelCommand {
    KernelCommand::Prompt {
        addr: addr.clone(),
        op: OpId("start".into()),
        content: vec![ContentPart::Text {
            text: "delegate".into(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    }
}

impl Turn {
    async fn start(dir: &Path, vote: ToolDecision, depth: u8, mode: Mode) -> Self {
        let script = Arc::new(Script::new(vote, depth, mode));
        let kernel = open(dir, &script);
        let ws = dir.join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        let addr = kernel
            .open(
                ws,
                HostInjection {
                    contributions: vec![contribution(Item::Guard(script.clone()))],
                    ..HostInjection::default()
                },
            )
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        let ack = kernel.dispatch(prompt(&addr)).await.unwrap();
        Self {
            kernel,
            script,
            addr,
            root: ack.run.unwrap(),
            user: ack.node.unwrap(),
            events,
        }
    }

    async fn until(&mut self, matches: impl Fn(&ServerEvent) -> bool) -> Envelope {
        until(&mut self.events, self.root, matches).await
    }

    async fn terminal(&mut self, expected: RunPhase) {
        self.until(|e| matches!(e, ServerEvent::RunState { phase, .. } if *phase == expected))
            .await;
        assert_eq!(self.kernel.health().unwrap().active_runs, 0);
    }

    async fn pending(&mut self) -> ApprovalId {
        let env = self
            .until(|e| matches!(e, ServerEvent::ApprovalRequested { .. }))
            .await;
        assert_eq!(env.run, Some(self.root));
        assert_eq!(env.addr, self.addr);
        let ServerEvent::ApprovalRequested {
            approval,
            run_id,
            branch_id,
            args,
            principal,
            ..
        } = env.ev
        else {
            unreachable!()
        };
        let parent = self.kernel.snapshot(&self.addr).unwrap();
        let child = SessionAddr {
            branch: branch_id,
            ..self.addr.clone()
        };
        let child_view = self.kernel.snapshot(&child).unwrap();
        assert_eq!(child_view.run.unwrap().id, run_id);
        assert_ne!(self.root, run_id);
        assert!(principal.starts_with(&format!("child:{}>", self.root)));
        assert!(principal.ends_with(&format!(">{run_id}")));
        assert_eq!(args, json!({"part": 7}));
        assert_eq!(parent.run.unwrap().status, "parked");
        assert_eq!(parent.approvals, child_view.approvals);
        assert_eq!(parent.approvals.len(), 1);
        assert_eq!(parent.approvals[0].approval, approval);
        assert_eq!(parent.approvals[0].source.run_id, run_id);
        assert!(
            self.kernel
                .attach(&child, HostInjection::default())
                .await
                .is_err()
        );
        assert!(
            self.kernel
                .attach(&self.addr, HostInjection::default())
                .await
                .is_err()
        );
        approval
    }
}

async fn until(
    events: &mut EventStream,
    run: i64,
    matches: impl Fn(&ServerEvent) -> bool,
) -> Envelope {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let event = events.next().await.unwrap();
            if event.run != Some(run) {
                continue;
            }
            if matches(&event.ev) {
                return event;
            }
            assert!(
                !matches!(
                    event.ev,
                    ServerEvent::RunState {
                        phase: RunPhase::Done
                            | RunPhase::Aborted
                            | RunPhase::Interrupted
                            | RunPhase::Failed,
                        ..
                    }
                ),
                "unexpected terminal event {event:?}"
            );
        }
    })
    .await
    .expect("run event")
}

fn resolve(approval: &ApprovalId, decision: ApprovalDecision) -> KernelCommand {
    KernelCommand::Resolve {
        approval: approval.clone(),
        decision,
    }
}

#[tokio::test]
async fn child_uses_parent_guards_and_delivers_one_durable_result() {
    for (vote, answer, calls, text) in [
        (
            ToolDecision::AskHuman,
            Some(ApprovalDecision::Allow),
            1,
            "verified",
        ),
        (
            ToolDecision::AskHuman,
            Some(ApprovalDecision::Deny),
            0,
            "blocked",
        ),
        (ToolDecision::Deny, None, 0, "blocked"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut turn = Turn::start(dir.path(), vote, 1, Mode::Normal).await;
        if let Some(answer) = answer {
            let approval = turn.pending().await;
            turn.kernel
                .dispatch(resolve(&approval, answer))
                .await
                .unwrap();
            assert!(
                turn.kernel
                    .dispatch(resolve(&approval, answer))
                    .await
                    .is_err()
            );
        }
        turn.terminal(RunPhase::Done).await;
        assert!(
            turn.kernel
                .dispatch(prompt(&turn.addr))
                .await
                .unwrap()
                .duplicate
        );
        let parent = turn.kernel.snapshot(&turn.addr).unwrap();
        assert_eq!(parent.branches.len(), 2);
        assert!(parent.approvals.is_empty());
        assert_eq!(turn.script.calls.load(Ordering::SeqCst), calls);
        assert_eq!(forwarded_updates(dir.path()), i64::from(answer.is_some()));
        let child = SessionAddr {
            branch: parent
                .branches
                .iter()
                .find(|b| b.id != turn.addr.branch)
                .unwrap()
                .id
                .clone(),
            ..turn.addr.clone()
        };
        let path = turn.kernel.snapshot(&child).unwrap();
        assert!(path.run.is_none());
        assert_eq!(path.nodes.last().unwrap().body, text);
        assert!(
            path.nodes
                .iter()
                .any(|node| node.kind == NodeKind::ToolResult)
        );
        assert!(
            !parent
                .nodes
                .iter()
                .any(|node| node.kind == NodeKind::ToolCall)
        );
        let receipts: Vec<_> = parent
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Inject)
            .collect();
        assert_eq!(receipts.len(), 1);
        let receipt = receipts[0];
        assert_eq!(
            receipt.meta,
            Some(json!({"subtask_branch":child.branch, "status":"done"}))
        );
        assert!(receipt.body.ends_with(text));
        assert_eq!(
            turn.script.requests.lock().unwrap().last(),
            Some(&receipt.body)
        );
        assert_eq!(parent.nodes.last().unwrap().body, "parent reply");
        let inputs = turn.script.inputs.lock().unwrap();
        assert_eq!(inputs[1].depth, 1);
        assert_eq!(inputs[1].model_calls_left, inputs[0].model_calls_left);
        assert_eq!(inputs[1].tool_calls_left, inputs[0].tool_calls_left);
        assert_eq!(inputs[1].subtasks_left, inputs[0].subtasks_left - 1);
        let resumed = inputs.iter().filter(|i| i.depth == 0).nth(1).unwrap();
        assert_eq!(resumed.model_calls_left, inputs[0].model_calls_left - 2);
        assert_eq!(resumed.tool_calls_left, inputs[0].tool_calls_left - 1);
        assert_eq!(resumed.subtasks_left, inputs[0].subtasks_left - 1);
    }
}

#[tokio::test]
async fn approval_source_and_wait_survive_reload() {
    for depth in [1, 2] {
        let dir = tempfile::tempdir().unwrap();
        let mut turn = Turn::start(dir.path(), ToolDecision::AskHuman, depth, Mode::Normal).await;
        let env = turn
            .until(|e| matches!(e, ServerEvent::ApprovalRequested { .. }))
            .await;
        let ServerEvent::ApprovalRequested {
            approval,
            run_id,
            branch_id,
            principal,
            ..
        } = env.ev
        else {
            unreachable!()
        };
        let source = ApprovalSource {
            addr: SessionAddr {
                branch: branch_id,
                ..turn.addr.clone()
            },
            run_id,
            principal,
        };
        // A second kernel on the same database sees only what was committed.
        let reloaded = open(dir.path(), &turn.script);
        let mut addr = turn.addr.clone();
        let mut lineage = Vec::new();
        loop {
            let view = turn.kernel.snapshot(&addr).unwrap();
            assert_eq!(view, reloaded.snapshot(&addr).unwrap());
            let run = view.run.as_ref().unwrap();
            assert_eq!(run.status, "parked");
            lineage.push(run.id.to_string());
            let role = if lineage.len() == 1 { "root" } else { "child" };
            assert_eq!(run.principal, format!("{role}:{}", lineage.join(">")));
            assert_eq!(view.approvals.len(), 1);
            assert_eq!(view.approvals[0].approval, approval);
            assert_eq!(view.approvals[0].source, source);
            if addr == source.addr {
                assert_eq!(run.principal, source.principal);
                let edge = WaitFor {
                    kind: WaitKind::Approval,
                    target: None,
                    request_id: Some(approval.call_node_id),
                };
                assert_eq!(view.wait_for, vec![edge]);
                break;
            }
            let [
                WaitFor {
                    kind: WaitKind::Join,
                    target: Some(child),
                    request_id: None,
                },
            ] = view.wait_for.as_slice()
            else {
                panic!("expected one join edge, got {:?}", view.wait_for);
            };
            addr.branch.clone_from(child);
        }
        assert_eq!(lineage.len(), usize::from(depth) + 1);
        turn.kernel
            .dispatch(resolve(&approval, ApprovalDecision::Allow))
            .await
            .unwrap();
        turn.terminal(RunPhase::Done).await;
        let branches = turn.kernel.snapshot(&turn.addr).unwrap().branches;
        assert_eq!(branches.len(), usize::from(depth) + 1);
        for branch in branches {
            let addr = SessionAddr {
                branch: branch.id,
                ..turn.addr.clone()
            };
            for kernel in [&turn.kernel, &reloaded] {
                let idle = kernel.snapshot(&addr).unwrap();
                assert!(idle.run.is_none() && idle.approvals.is_empty());
                assert!(idle.wait_for.is_empty());
            }
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let mut turn = Turn::start(dir.path(), ToolDecision::Allow, 0, Mode::Park).await;
    turn.until(|e| {
        matches!(
            e,
            ServerEvent::RunState {
                phase: RunPhase::Parked,
                resume_turn_key: Some(_),
                ..
            }
        )
    })
    .await;
    let reloaded = open(dir.path(), &turn.script);
    let view = turn.kernel.snapshot(&turn.addr).unwrap();
    assert_eq!(view, reloaded.snapshot(&turn.addr).unwrap());
    assert_eq!(view.run.unwrap().principal, format!("root:{}", turn.root));
    assert!(view.approvals.is_empty());
    let edge = WaitFor {
        kind: WaitKind::User,
        target: None,
        request_id: None,
    };
    assert_eq!(view.wait_for, vec![edge]);
    turn.kernel
        .dispatch(KernelCommand::Cancel {
            addr: turn.addr.clone(),
        })
        .await
        .unwrap();
    turn.terminal(RunPhase::Aborted).await;
    assert!(reloaded.snapshot(&turn.addr).unwrap().wait_for.is_empty());
}

fn forwarded_updates(dir: &Path) -> i64 {
    count(
        dir,
        "SELECT count(*) FROM change_log WHERE json_extract(payload_json, '$.addr.branch') = 'main'
        AND json_extract(payload_json, '$.ev.type') = 'tool_call_updated'",
    )
}

fn count(dir: &Path, sql: &str) -> i64 {
    db::open(&dir.join("data/harness.sqlite"))
        .unwrap()
        .query_row(sql, [], |row| row.get(0))
        .unwrap()
}

#[tokio::test]
async fn shared_model_budget_and_depth_limit_stop_before_the_excess_effect() {
    for (depth, mode, runs, requests, phase) in [
        (1, Mode::Exhaust, 2, 65, RunPhase::Done),
        (5, Mode::Normal, 5, 0, RunPhase::Failed),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut turn = Turn::start(dir.path(), ToolDecision::Allow, depth, mode).await;
        if phase == RunPhase::Failed {
            turn.until(|e| matches!(e, ServerEvent::Error { code, .. } if code == "driver_budget"))
                .await;
        }
        turn.terminal(phase).await;
        if mode == Mode::Exhaust {
            let requests = turn.script.requests.lock().unwrap();
            assert!(requests.last().unwrap().contains("write a handoff note"));
        }
        assert_eq!(turn.script.requests.lock().unwrap().len(), requests);
        assert_eq!(
            count(dir.path(), "SELECT count(*) FROM generation"),
            requests as i64
        );
        assert_eq!(count(dir.path(), "SELECT count(*) FROM run"), runs);
        assert_eq!(count(dir.path(), "SELECT count(*) FROM branch"), runs);
    }
}

#[tokio::test]
async fn parent_cancel_or_remote_move_closes_descendants_before_settling_the_parent() {
    for moved in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let mut turn = Turn::start(dir.path(), ToolDecision::AskHuman, 2, Mode::Normal).await;
        let approval = turn.pending().await;
        let before = turn.kernel.snapshot(&turn.addr).unwrap();
        assert_eq!(turn.kernel.health().unwrap().active_runs, 3);
        let (phase, status, head) = if moved {
            let other = open(dir.path(), &turn.script);
            other
                .dispatch(KernelCommand::MoveHead {
                    addr: turn.addr.clone(),
                    op: OpId("move".into()),
                    to: turn.user,
                    expected_rev: before.rev,
                })
                .await
                .unwrap();
            (RunPhase::Interrupted, "interrupted", Some(turn.user))
        } else {
            turn.kernel
                .dispatch(KernelCommand::Cancel {
                    addr: turn.addr.clone(),
                })
                .await
                .unwrap();
            (RunPhase::Aborted, "aborted", before.head)
        };
        turn.until(|e| matches!(e, ServerEvent::ToolCallUpdated { call_node_id, status: vf_harness_proto::tree::ExecStatus::Denied, .. } if *call_node_id == approval.call_node_id)).await;
        turn.terminal(phase).await;
        assert_eq!(forwarded_updates(dir.path()), 1);
        let after = turn.kernel.snapshot(&turn.addr).unwrap();
        assert_eq!(after.head, head);
        assert!(after.approvals.is_empty());
        assert!(!after.nodes.iter().any(|node| node.kind == NodeKind::Inject));
        assert!(
            turn.kernel
                .dispatch(resolve(&approval, ApprovalDecision::Allow))
                .await
                .is_err()
        );
        assert_eq!(turn.script.calls.load(Ordering::SeqCst), 0);
        assert_eq!(turn.script.requests.lock().unwrap().len(), 1);
        assert_eq!(
            count(
                dir.path(),
                &format!("SELECT count(*) FROM run WHERE status = '{status}'")
            ),
            3
        );
    }
}

#[test]
fn recovery_denies_a_child_approval_and_never_replays_the_spawn() {
    let dir = tempfile::tempdir().unwrap();
    // Drop the runtime with both runs parked. No driver gets to finish.
    let (script, addr, approval) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let mut turn = Turn::start(dir.path(), ToolDecision::AskHuman, 1, Mode::Normal).await;
            let approval = turn.pending().await;
            (turn.script, turn.addr, approval)
        });
    let kernel = open(dir.path(), &script);
    let view = kernel.snapshot(&addr).unwrap();
    assert!(view.run.is_none());
    assert!(view.approvals.is_empty());
    assert_eq!(
        count(
            dir.path(),
            "SELECT count(*) FROM run WHERE status = 'interrupted'"
        ),
        2
    );
    assert_eq!(
        count(
            dir.path(),
            "SELECT count(*) FROM exec WHERE state = 'denied'"
        ),
        1
    );
    assert_eq!(kernel.recover_dead_runs().unwrap(), 0);
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            assert!(
                kernel
                    .dispatch(resolve(&approval, ApprovalDecision::Allow))
                    .await
                    .is_err()
            );
            assert!(kernel.dispatch(prompt(&addr)).await.unwrap().duplicate);
        });
    assert_eq!(count(dir.path(), "SELECT count(*) FROM run"), 2);
    assert_eq!(script.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn new_prompt_on_child_branch_does_not_steal_a_late_receipt_or_a_completed_result() {
    for mode in [Mode::HoldTool, Mode::HoldAfterRun] {
        let dir = tempfile::tempdir().unwrap();
        let mut turn = Turn::start(dir.path(), ToolDecision::Allow, 1, mode).await;
        tokio::time::timeout(Duration::from_secs(30), turn.script.entered.notified())
            .await
            .expect("child reached the gate");
        let parent = turn.kernel.snapshot(&turn.addr).unwrap();
        let join = parent.nodes.last().unwrap();
        assert_eq!(join.kind, NodeKind::Config);
        let child = SessionAddr {
            branch: join.meta.as_ref().unwrap()["subtask_branch"]
                .as_str()
                .unwrap()
                .into(),
            ..turn.addr.clone()
        };
        let before = turn.kernel.snapshot(&child).unwrap();
        let mut events = turn.kernel.subscribe(&child, Cursor::Live).unwrap();
        if mode == Mode::HoldTool {
            turn.kernel
                .dispatch(KernelCommand::MoveHead {
                    addr: child.clone(),
                    op: OpId("rewind".into()),
                    to: turn.user,
                    expected_rev: before.rev,
                })
                .await
                .unwrap();
        } else {
            assert!(before.run.is_none());
            assert_eq!(before.nodes.last().unwrap().body, "verified");
        }
        let next = turn
            .kernel
            .dispatch(KernelCommand::Prompt {
                addr: child.clone(),
                op: OpId("follow-up".into()),
                content: vec![ContentPart::Text {
                    text: "fresh".into(),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        let run = next.run.unwrap();
        let ask = until(&mut events, run, |e| {
            matches!(e, ServerEvent::ApprovalRequested { .. })
        })
        .await;
        let ServerEvent::ApprovalRequested {
            approval,
            principal,
            ..
        } = ask.ev
        else {
            unreachable!()
        };
        assert_eq!(principal, format!("root:{run}"));
        assert!(!turn.script.guarded.lock().unwrap().contains(&run));
        let fresh = turn.kernel.snapshot(&child).unwrap();
        assert_eq!(fresh.approvals.len(), 1);
        turn.script.release.notify_one();
        let fenced = mode == Mode::HoldTool;
        let terminal = if fenced {
            RunPhase::Interrupted
        } else {
            RunPhase::Done
        };
        turn.until(|e| matches!(e, ServerEvent::RunState {phase, ..} if *phase == terminal))
            .await;
        let still_pending = turn.kernel.snapshot(&child).unwrap();
        assert_eq!(still_pending.head, fresh.head);
        assert_eq!(still_pending.approvals, fresh.approvals);
        assert_eq!(turn.script.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            count(
                dir.path(),
                "SELECT count(*) FROM node WHERE kind = 'tool_result' AND body = 'receipt'"
            ),
            1
        );
        assert_eq!(
            count(dir.path(), "SELECT count(*) FROM exec WHERE state = 'done'"),
            1
        );
        assert_eq!(forwarded_updates(dir.path()), 0);
        let settled = turn.kernel.snapshot(&turn.addr).unwrap();
        let mut receipts = settled
            .nodes
            .iter()
            .filter(|node| node.kind == NodeKind::Inject);
        if fenced {
            assert_eq!(settled.head, Some(join.id));
            assert!(!fresh.nodes.iter().any(|n| n.kind == NodeKind::ToolResult));
        } else {
            assert!(receipts.next().unwrap().body.ends_with("verified"));
        }
        assert!(receipts.next().is_none());
        turn.kernel
            .dispatch(resolve(&approval, ApprovalDecision::Allow))
            .await
            .unwrap();
        until(&mut events, run, |e| {
            matches!(
                e,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            )
        })
        .await;
        assert_eq!(turn.script.calls.load(Ordering::SeqCst), 2);
        assert!(!turn.script.guarded.lock().unwrap().contains(&run));
        assert_eq!(
            turn.kernel
                .snapshot(&child)
                .unwrap()
                .nodes
                .last()
                .unwrap()
                .body,
            "verified"
        );
    }
}

#[tokio::test]
async fn cancellation_does_not_repeat_a_settled_approval() {
    let dir = tempfile::tempdir().unwrap();
    let mut turn = Turn::start(dir.path(), ToolDecision::AskHuman, 1, Mode::HoldResult).await;
    let approval = turn.pending().await;
    turn.kernel
        .dispatch(resolve(&approval, ApprovalDecision::Deny))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(30), turn.script.entered.notified())
        .await
        .expect("child read the denial");
    assert_eq!(forwarded_updates(dir.path()), 1);
    turn.kernel
        .dispatch(KernelCommand::Cancel {
            addr: turn.addr.clone(),
        })
        .await
        .unwrap();
    turn.terminal(RunPhase::Aborted).await;
    assert_eq!(forwarded_updates(dir.path()), 1);
}

#[derive(Clone, Copy, PartialEq)]
enum MoveTarget {
    Root,
    Child,
    Parent,
}

#[tokio::test]
async fn moving_a_parked_run_or_its_parent_drains_post_tool_and_revokes_sibling_approval() {
    for target in [MoveTarget::Root, MoveTarget::Child, MoveTarget::Parent] {
        for remote in [false, true] {
            check_parked_move(target, remote).await;
        }
    }
}

async fn check_parked_move(target: MoveTarget, remote: bool) {
    let dir = tempfile::tempdir().unwrap();
    let depth = u8::from(target != MoveTarget::Root);
    let mut turn = Turn::start(dir.path(), ToolDecision::Allow, depth, Mode::HoldPostTool).await;
    let ask = turn
        .until(|e| matches!(e, ServerEvent::ApprovalRequested { .. }))
        .await;
    let ServerEvent::ApprovalRequested {
        approval,
        branch_id,
        run_id,
        args,
        ..
    } = ask.ev
    else {
        unreachable!()
    };
    assert_eq!(args["part"], 8);
    tokio::time::timeout(Duration::from_secs(30), turn.script.entered.notified())
        .await
        .expect("the other tool returned and entered post_tool");
    let caller = SessionAddr {
        session: turn.addr.session.clone(),
        branch: branch_id,
    };
    assert_eq!(caller == turn.addr, target == MoveTarget::Root);
    let mut events = turn.kernel.subscribe(&caller, Cursor::Live).unwrap();
    let before = turn.kernel.snapshot(&caller).unwrap();
    let parent = turn.kernel.snapshot(&turn.addr).unwrap();
    assert_eq!(before.approvals.len(), 1);
    assert_eq!(parent.approvals.len(), 1);
    let mover = if remote {
        open(dir.path(), &turn.script)
    } else {
        turn.kernel.clone()
    };
    let (addr, expected_rev) = if target == MoveTarget::Child {
        (caller.clone(), before.rev)
    } else {
        (turn.addr.clone(), parent.rev)
    };
    mover
        .dispatch(KernelCommand::MoveHead {
            addr,
            op: OpId("rewind".into()),
            to: turn.user,
            expected_rev,
        })
        .await
        .unwrap();

    assert!(
        turn.kernel
            .dispatch(resolve(&approval, ApprovalDecision::Allow))
            .await
            .is_err()
    );
    // Never release the display hook. The owner must wake and commit the
    // completed output even when another process moved the branch.
    until(&mut events, run_id, |e| {
        matches!(
            e,
            ServerEvent::RunState {
                phase: RunPhase::Fenced,
                ..
            }
        )
    })
    .await;
    let receipt = until(&mut events, run_id, |e| {
        matches!(e, ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::ToolResult)
    }).await;
    let ServerEvent::NodeCommitted { node, .. } = receipt.ev else {
        unreachable!()
    };
    assert_eq!(node.parent_id, before.head);
    assert_eq!(node.body, "receipt");
    assert_eq!(node.call_id.as_deref(), Some("probe"));
    until(&mut events, run_id, |e| {
        matches!(
            e,
            ServerEvent::ToolCallUpdated {
                status: vf_harness_proto::tree::ExecStatus::Done, call_node_id, ..
            } if Some(*call_node_id) == node.call_node_id
        )
    })
    .await;
    until(&mut events, run_id, |e| {
        matches!(
            e,
            ServerEvent::RunState {
                phase: RunPhase::Interrupted,
                ..
            }
        )
    })
    .await;
    turn.terminal(RunPhase::Interrupted).await;
    assert_eq!(turn.script.calls.load(Ordering::SeqCst), 1);
    assert_eq!(turn.script.requests.lock().unwrap().len(), 1);
    let root = turn.kernel.snapshot(&turn.addr).unwrap();
    assert_eq!(
        root.head,
        if target == MoveTarget::Child {
            parent.head
        } else {
            Some(turn.user)
        }
    );
    assert!(root.approvals.is_empty());
    assert!(!root.nodes.iter().any(|n| n.kind == NodeKind::Inject));
    let after = turn.kernel.snapshot(&caller).unwrap();
    assert!(after.approvals.is_empty());
    assert_eq!(
        after.head,
        if target == MoveTarget::Parent {
            before.head
        } else {
            Some(turn.user)
        }
    );
    assert!(
        !after
            .nodes
            .iter()
            .any(|node| node.kind == NodeKind::ToolResult)
    );
    assert_eq!(count(dir.path(), "SELECT count(*) FROM exec"), 2);
    assert_eq!(
        count(
            dir.path(),
            "SELECT count(*) FROM node WHERE kind = 'tool_result'"
        ),
        1
    );
    assert_eq!(
        count(dir.path(), "SELECT count(*) FROM exec WHERE state = 'done'"),
        1
    );
    assert_eq!(
        count(
            dir.path(),
            "SELECT count(*) FROM exec WHERE state = 'denied'"
        ),
        1
    );
    assert_eq!(
        count(
            dir.path(),
            "SELECT count(*) FROM change_log WHERE json_extract(payload_json, '$.ev.type') = 'tool_call_updated' AND json_extract(payload_json, '$.ev.status') = 'done'"
        ),
        1
    );
}

#[tokio::test]
async fn sibling_spawns_and_tool_batches_share_the_root_limits() {
    for mode in [Mode::ExhaustSpawns, Mode::ExhaustTools] {
        let dir = tempfile::tempdir().unwrap();
        let mut turn = Turn::start(dir.path(), ToolDecision::Allow, 1, mode).await;
        if mode == Mode::ExhaustSpawns {
            turn.until(|e| matches!(e, ServerEvent::Error { code, .. } if code == "driver_budget"))
                .await;
            turn.terminal(RunPhase::Failed).await;
        } else {
            turn.terminal(RunPhase::Done).await;
        }
        let inputs = turn.script.inputs.lock().unwrap();
        let rejected = inputs.last().unwrap();
        assert_eq!(rejected.depth, 0);
        if mode == Mode::ExhaustSpawns {
            assert_eq!(rejected.subtasks_left, 0);
            assert_eq!(inputs.iter().filter(|i| i.depth == 0).count(), 33);
            assert_eq!(
                count(dir.path(), "SELECT count(*) FROM run WHERE status = 'done'"),
                32
            );
            assert_eq!(count(dir.path(), "SELECT count(*) FROM branch"), 33);
        } else {
            // The child spent one call. Refuse the parent's entire 256-call
            // batch without admitting even the first 255.
            assert_eq!(rejected.pending_tools, 256);
            assert_eq!(rejected.tool_calls_left, 255);
            assert_eq!(turn.script.calls.load(Ordering::SeqCst), 1);
            assert_eq!(count(dir.path(), "SELECT count(*) FROM exec"), 1);
            assert_eq!(
                count(
                    dir.path(),
                    "SELECT count(*) FROM node WHERE kind = 'tool_result'
                     AND body = 'tool call budget exhausted'"
                ),
                256
            );
            assert_eq!(
                count(
                    dir.path(),
                    "SELECT count(*) FROM node WHERE kind = 'tool_call'"
                ),
                257
            );
        }
    }
}

#[tokio::test]
async fn mixed_host_injection_passes_only_guards_to_children_and_grandchildren() {
    for depth in [1, 2] {
        let dir = tempfile::tempdir().unwrap();
        let mut host = Script::new(ToolDecision::Deny, 1, Mode::Normal);
        host.spec.name = "host_only".into();
        let host = Arc::new(host);
        // The core driver can delegate again. Losing the session guard
        // would let the global policy approve the leaf tool.
        let core = Arc::new(Script::new(ToolDecision::Allow, depth, Mode::Normal));
        let ws = dir.path().join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().join("data"),
            model: core.clone(),
            registry: Arc::new(Registry::new(vec![
                Contribution {
                    origin: Origin::Core,
                    ..contribution(Item::Driver(core.clone()))
                },
                contribution(Item::Guard(core.clone())),
                contribution(Item::Tool(core.clone())),
            ])),
            streams: None,
            log_poll: Some(Duration::from_millis(15)),
        })
        .unwrap();
        let addr = kernel
            .open(
                ws,
                HostInjection {
                    contributions: vec![
                        contribution(Item::Driver(host.clone())),
                        contribution(Item::Guard(host.clone())),
                        contribution(Item::Tool(host.clone())),
                    ],
                    ..HostInjection::default()
                },
            )
            .await
            .unwrap();
        let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        let root = kernel.dispatch(prompt(&addr)).await.unwrap().run.unwrap();
        until(&mut events, root, |e| {
            matches!(
                e,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            )
        })
        .await;

        assert_eq!(
            kernel.snapshot(&addr).unwrap().branches.len(),
            usize::from(depth) + 1
        );
        let inputs = host.inputs.lock().unwrap();
        assert!(!inputs.is_empty() && inputs.iter().all(|input| input.depth == 0));
        assert!(host.guarded.lock().unwrap().contains(&root));
        assert_eq!(core.calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            count(
                dir.path(),
                "SELECT count(*) FROM exec WHERE state = 'denied'"
            ),
            1
        );
        assert_eq!(
            count(
                dir.path(),
                "SELECT count(*) FROM node WHERE kind = 'assistant' AND body = 'blocked'"
            ),
            1
        );
        // The leaf calls the model twice. Each ancestor then consumes its result.
        let mut expected = vec![false; usize::from(depth) + 1];
        expected.push(true);
        assert_eq!(*core.host_tool_visible.lock().unwrap(), expected);
    }
}
