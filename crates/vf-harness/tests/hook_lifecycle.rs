//! Exercise the driver through commands, durable events and the requests the model sees.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::ext::hooks::{HookFailure, HookPoint, LifecycleHook};
use vf_harness::ext::state::{StatePatch, StateSnapshot};
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Registry, Tool, ToolCtx, ToolDecision,
    ToolGuard, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelIdentity, ModelRequest, ModelSelection, ModelTurn,
    ToolCallReq,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{
    ApprovalDecision, ContentPart, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::tree::{ExecClass, NodeKind, OpId, SessionAddr};

#[derive(Default)]
struct Script {
    requests: Mutex<Vec<ModelRequest>>,
    call_once: bool,
    waiting: Notify,
    resume: Notify,
}

impl Model for Script {
    fn family(&self) -> &str {
        "script"
    }

    fn identity(&self, _: Option<&ModelSelection>) -> Option<ModelIdentity> {
        Some(ModelIdentity {
            provider: "fixture-endpoint".into(),
            protocol: self.family().into(),
            model: "fixture-model".into(),
        })
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let prompt = match request.messages.last() {
                Some(Message::User { text, .. }) => text.as_str(),
                _ => "",
            };
            if prompt == "pause model" {
                self.waiting.notify_one();
                self.resume.notified().await;
            }
            let held_target = prompt.strip_prefix("hold ").map(str::to_owned);
            let contended_target = prompt.strip_prefix("contended ").map(str::to_owned);
            let oversized = prompt == "oversized";
            let mut requests = self.requests.lock().unwrap();
            requests.push(request);
            let identity = self
                .identity(requests.last().unwrap().selection.as_ref())
                .unwrap();
            let mut turn = ModelTurn {
                provider: identity.provider,
                protocol: identity.protocol,
                model: identity.model,
                ..ModelTurn::default()
            };
            // One session holds the file lock of a target and another one writes it, so only the
            // file lock stands between the two calls.
            let single: [(Option<String>, &str, fn(&str) -> Value); 2] = [
                (held_target, "lookup", |target| json!({"key":"slow","target":target})),
                (contended_target, "write", |target| json!({"path":target,"content":"stale"})),
            ];
            for (prompted, tool, args) in single {
                if let Some(target) = prompted {
                    turn.tool_calls.push(ToolCallReq {
                        call_id: tool.into(),
                        name: tool.into(),
                        args: args(&target),
                        thought: None,
                    });
                    return Ok(turn);
                }
            }
            if self.call_once && requests.len() == 1 {
                if matches!(requests[0].messages.first(), Some(Message::User { text, .. }) if text == "parallel")
                {
                    for key in ["slow", "fast"] {
                        turn.tool_calls.push(ToolCallReq {
                            call_id: key.into(),
                            name: "lookup".into(),
                            args: json!({"key":key}),
                            thought: None,
                        });
                    }
                    return Ok(turn);
                }
                turn.tool_calls.push(ToolCallReq {
                    call_id: "call".into(),
                    name: "lookup".into(),
                    args: if oversized {
                        json!({"key":"x".repeat(vf_harness_proto::limits::MAX_PLUGIN_RPC_FRAME_BYTES)})
                    } else {
                        json!({"key":"raw"})
                    },
                    thought: Some("signature".into()),
                });
            } else {
                turn.text = "answer".into();
            }
            Ok(turn)
        })
    }
}

struct Lookup {
    spec: ToolSpec,
    votes: Mutex<Vec<Value>>,
    calls: Mutex<Vec<Value>>,
    entered: Notify,
    release: Notify,
    targets: tokio::sync::Semaphore,
    write_votes: tokio::sync::Semaphore,
}

impl Tool for Lookup {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn file_write_target(&self, args: &Value, ctx: &ToolCtx) -> Option<std::path::PathBuf> {
        self.targets.add_permits(1);
        Some(
            ctx.workspace
                .join(args["target"].as_str().unwrap_or("shared")),
        )
    }

    fn call<'a>(&'a self, args: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        self.calls.lock().unwrap().push(args.clone());
        Box::pin(async move {
            if args["key"] == "slow" || self.spec.class == ExecClass::FsWrite {
                self.entered.notify_one();
                self.release.notified().await;
            }
            ToolOutput::ok("original result")
        })
    }

    fn state_owner(&self) -> Option<&str> {
        Some("lookup")
    }

    fn call_with_state<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolCtx,
        state: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch)> {
        Box::pin(async move {
            let key = args["key"].clone();
            let out = self.call(args, ctx).await;
            assert!(state.is_some());
            let patch = serde_json::from_value(json!([
                {"scope":"branch","key":key,"op":"set","value":true},
                {"scope":"session","key":key,"op":"set","value":true}
            ]))
            .unwrap();
            (out, patch)
        })
    }
}

impl ToolGuard for Lookup {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        self.votes.lock().unwrap().push(input.args.clone());
        if input.tool == "write" {
            self.write_votes.add_permits(1);
            return Ok(ToolDecision::Allow);
        }
        Ok(
            if matches!(input.args["key"].as_str(), Some("slow" | "fast")) {
                ToolDecision::Allow
            } else {
                ToolDecision::AskHuman
            },
        )
    }
}

struct Fixture {
    dir: tempfile::TempDir,
    data: tempfile::TempDir,
    registry: Arc<Registry>,
    kernel: SessionKernel,
    addr: SessionAddr,
    script: Arc<Script>,
    lookup: Arc<Lookup>,
    events: EventStream,
}

impl Fixture {
    async fn new(items: Vec<Contribution>, call_once: bool) -> Self {
        Self::with_class(items, call_once, ExecClass::Read).await
    }

    async fn with_class(mut items: Vec<Contribution>, call_once: bool, class: ExecClass) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let lookup = Arc::new(Lookup {
            spec: ToolSpec {
                name: "lookup".into(),
                description: "Look up one key".into(),
                parameters: json!({
                    "type":"object", "required":["key"], "additionalProperties":false,
                    "properties":{"key":{"type":"string"}}
                }),
                class,
            },
            votes: Mutex::default(),
            calls: Mutex::default(),
            entered: Notify::new(),
            targets: tokio::sync::Semaphore::new(0),
            write_votes: tokio::sync::Semaphore::new(0),
            release: Notify::new(),
        });
        for item in [Item::Tool(lookup.clone()), Item::Guard(lookup.clone())] {
            items.push(Contribution {
                origin: Origin::Core,
                plugin_id: "lookup".into(),
                order: 0,
                item,
            });
        }
        let script = Arc::new(Script {
            call_once,
            ..Script::default()
        });
        let registry = Arc::new(Registry::new(items));
        let data = tempfile::tempdir().unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().to_owned(),
            model: script.clone(),
            registry: registry.clone(),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let addr = kernel
            .open(dir.path().to_owned(), HostInjection::default())
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        Self {
            dir,
            data,
            registry,
            kernel,
            addr,
            script,
            lookup,
            events,
        }
    }

    async fn approve(&mut self) {
        self.phase(RunPhase::Parked).await;
        let pending = self
            .kernel
            .snapshot(&self.addr)
            .unwrap()
            .approvals
            .pop()
            .unwrap();
        self.kernel
            .dispatch(KernelCommand::Resolve {
                approval: pending.approval,
                decision: ApprovalDecision::Allow,
            })
            .await
            .unwrap();
    }

    async fn prompt(&self, text: &str) {
        self.kernel
            .dispatch(KernelCommand::Prompt {
                addr: self.addr.clone(),
                op: OpId(text.into()),
                content: vec![ContentPart::Text { text: text.into() }],
                expected_head: None,
                turn_key: Some(text.into()),
                plan_implement: false,
            })
            .await
            .unwrap();
    }

    async fn phase(&mut self, expected: RunPhase) {
        let _ = self.phase_key(expected).await;
    }

    async fn phase_key(&mut self, expected: RunPhase) -> Option<String> {
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(event) = self.events.next().await {
                if let ServerEvent::RunState {
                    phase,
                    resume_turn_key,
                    ..
                } = event.ev
                {
                    if phase == expected {
                        return resume_turn_key;
                    }
                    assert!(
                        matches!(phase, RunPhase::Running | RunPhase::Parked),
                        "unexpected {phase:?}"
                    );
                }
            }
            panic!("event stream closed");
        })
        .await
        .unwrap()
    }
}

#[tokio::test]
async fn frozen_rewrite_reaches_guard_approval_ledger_and_tool_without_changing_model_history() {
    let mut f = Fixture::new(
        vec![
            hook("last", 2, "prepare_tool_args", |input| {
                assert_eq!(input["args"], json!({"key":"first"}));
                json!({"args":{"key":"frozen"}})
            }),
            hook(
                "first",
                1,
                "prepare_tool_args",
                |_| json!({"args":{"key":"first"}}),
            ),
            hook(
                "card",
                0,
                "post_tool",
                |_| json!({"ui_details":{"label":"decoration","sandbox":"fake"}}),
            ),
        ],
        true,
    )
    .await;
    f.prompt("question").await;
    assert_eq!(f.phase_key(RunPhase::Parked).await, None);
    assert!(
        f.kernel
            .snapshot(&f.addr)
            .unwrap()
            .run
            .unwrap()
            .resume_turn_key
            .is_none()
    );
    let pending = f.kernel.snapshot(&f.addr).unwrap().approvals.pop().unwrap();
    let frozen = json!({"key":"frozen"});
    assert_eq!(pending.args, frozen);
    assert_eq!(
        f.lookup.votes.lock().unwrap().as_slice(),
        std::slice::from_ref(&frozen)
    );
    assert!(f.lookup.calls.lock().unwrap().is_empty());
    let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
    let stored: String = conn
        .query_row(
            "SELECT final_args_json FROM exec WHERE state = 'awaiting' AND approval_fp = ?1",
            [&pending.approval.fingerprint],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(&stored).unwrap(), frozen);
    f.kernel
        .dispatch(KernelCommand::Resolve {
            approval: pending.approval,
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap();
    f.phase(RunPhase::Done).await;
    assert_eq!(*f.lookup.calls.lock().unwrap(), [frozen]);
    let snapshot = f.kernel.snapshot(&f.addr).unwrap();
    let result = snapshot
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult)
        .unwrap();
    let meta = result.meta.as_ref().unwrap();
    assert_eq!(meta["is_error"], false);
    assert!(meta["ui_details"]["sandbox"].is_null());
    assert_eq!(meta["ui_details"]["plugins"]["card"]["label"], "decoration");
    assert_eq!(meta["final_args"], json!({"key":"frozen"}));
    let requests = f.script.requests.lock().unwrap();
    assert!(requests[1].messages.iter().any(|message| matches!(message,
        Message::Assistant { tool_calls, .. } if tool_calls.len() == 1 &&
        tool_calls[0].args == json!({"key":"raw"}) && tool_calls[0].thought.as_deref() == Some("signature")
    )));
    assert!(requests[1].messages.iter().any(|message| matches!(message,
        Message::ToolResult { content, is_error: false, .. } if content == "original result"
    )));
    assert!(!format!("{:?}", requests[1]).contains("decoration"));
}

#[tokio::test]
async fn invalid_rewrite_never_reaches_guard_approval_or_execution() {
    for args in [
        json!({}),
        json!({"key":1}),
        json!({"key":"valid","extra":true}),
    ] {
        let mut f = Fixture::new(
            vec![hook(
                "bad",
                0,
                "prepare_tool_args",
                move |_| json!({"args":args}),
            )],
            true,
        )
        .await;
        f.prompt("question").await;
        f.phase(RunPhase::Done).await;
        assert!(f.lookup.votes.lock().unwrap().is_empty());
        assert!(f.lookup.calls.lock().unwrap().is_empty());
        let snapshot = f.kernel.snapshot(&f.addr).unwrap();
        assert!(snapshot.approvals.is_empty());
        assert!(
            snapshot
                .nodes
                .iter()
                .any(|node| node.kind == NodeKind::ToolResult
                    && node.meta.as_ref().unwrap()["is_error"] == true
                    && node.meta.as_ref().unwrap()["status"] == "denied")
        );
    }
}

#[tokio::test]
async fn compact_replays_the_receipt_and_changes_only_future_requests_on_this_path() {
    let mut f = Fixture::new(
        vec![hook(
            "summary",
            0,
            "compact",
            |_| json!({"summary":"short version"}),
        )],
        false,
    )
    .await;
    f.prompt("original").await;
    f.phase(RunPhase::Done).await;
    let old = f.kernel.snapshot(&f.addr).unwrap();
    let compact = KernelCommand::Compact {
        addr: f.addr.clone(),
        op: OpId("shrink".into()),
    };
    let first = f.kernel.dispatch(compact.clone()).await.unwrap();
    let again = f.kernel.dispatch(compact).await.unwrap();
    assert!(again.duplicate);
    assert_eq!((first.seq, first.node), (again.seq, again.node));
    let after = f.kernel.snapshot(&f.addr).unwrap();
    assert_eq!(&after.nodes[..old.nodes.len()], &old.nodes);
    let summary = after.nodes.last().unwrap();
    assert_eq!(summary.kind, NodeKind::Compaction);
    assert_eq!(summary.body, "short version");
    assert_eq!(summary.parent_id, old.head);
    f.prompt("next").await;
    f.phase(RunPhase::Done).await;
    let snapshot = f.kernel.snapshot(&f.addr).unwrap();
    f.kernel
        .dispatch(KernelCommand::MoveHead {
            addr: f.addr.clone(),
            op: OpId("back".into()),
            to: old.head.unwrap(),
            expected_rev: snapshot.rev,
        })
        .await
        .unwrap();
    f.prompt("restored").await;
    f.phase(RunPhase::Done).await;
    let requests = f.script.requests.lock().unwrap();
    let users = |i: usize| {
        requests[i]
            .messages
            .iter()
            .filter_map(|m| match m {
                Message::User { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(users(1), ["short version", "next"]);
    assert_eq!(users(2), ["original", "restored"]);
}

#[tokio::test]
async fn park_resumes_once_at_steer_and_cancel_releases_the_branch() {
    for cancel in [false, true] {
        let yielded = std::sync::atomic::AtomicBool::new(false);
        let (events, mut notifications) = tokio::sync::mpsc::unbounded_channel();
        let parked = events.clone();
        let mut f = Fixture::new(
            vec![
                hook("park", 0, "park", move |input| {
                    parked.send(input["turn_key"].clone()).unwrap();
                    json!({})
                }),
                hook("end", 0, "after_run", move |input| {
                    events.send(input["status"].clone()).unwrap();
                    json!({})
                }),
                hook("pause", 0, "on_yield", move |_| {
                    if yielded.swap(true, std::sync::atomic::Ordering::SeqCst) {
                        json!({})
                    } else {
                        json!({"flow":"park"})
                    }
                }),
            ],
            false,
        )
        .await;
        f.kernel
            .dispatch(KernelCommand::Prompt {
                addr: f.addr.clone(),
                op: OpId("first".into()),
                content: vec![ContentPart::Text {
                    text: "first".into(),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        let live_key = f.phase_key(RunPhase::Parked).await;
        let snapshot = f.kernel.snapshot(&f.addr).unwrap();
        assert!(snapshot.approvals.is_empty());
        let parked = snapshot.run.unwrap();
        assert_eq!(parked.status, "parked");
        let key = parked.turn_key.unwrap();
        assert!(!key.is_empty());
        assert_eq!(live_key.as_ref(), Some(&key));
        assert_eq!(parked.resume_turn_key, live_key);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(10), notifications.recv())
                .await
                .unwrap(),
            Some(json!(key))
        );
        assert_eq!(f.script.requests.lock().unwrap().len(), 1);
        if cancel {
            f.kernel
                .dispatch(KernelCommand::Cancel {
                    addr: f.addr.clone(),
                })
                .await
                .unwrap();
            f.phase(RunPhase::Aborted).await;
            assert_eq!(f.script.requests.lock().unwrap().len(), 1);
        } else {
            let steer = KernelCommand::Steer {
                addr: f.addr.clone(),
                op: OpId("resume".into()),
                turn_key: key,
                content: vec![ContentPart::Text {
                    text: "resume".into(),
                }],
            };
            f.kernel.dispatch(steer.clone()).await.unwrap();
            f.phase(RunPhase::Done).await;
            assert!(f.kernel.dispatch(steer).await.unwrap().duplicate);
            let requests = f.script.requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert!(
                matches!(requests[1].messages.last(), Some(Message::User { text, steered:true, .. }) if text == "resume")
            );
        }
        assert!(f.kernel.snapshot(&f.addr).unwrap().run.is_none());
        let status = if cancel { "aborted" } else { "done" };
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(10), notifications.recv())
                .await
                .unwrap(),
            Some(json!(status))
        );
        assert!(notifications.try_recv().is_err());
    }
}

#[tokio::test]
async fn input_and_request_effects_have_a_durable_trace_and_replay_once() {
    let mut f = Fixture::new(
        vec![
            hook(
                "rewrite",
                0,
                "on_input",
                |input| json!({"text":format!("seen {}", input["text"].as_str().unwrap())}),
            ),
            hook("z", 0, "pre_request", |_| json!({"inject":"second"})),
            hook("a", 0, "pre_request", |_| json!({"inject":"first"})),
        ],
        false,
    )
    .await;
    f.prompt("one").await;
    f.phase(RunPhase::Done).await;
    f.prompt("two").await;
    f.phase(RunPhase::Done).await;
    let snapshot = f.kernel.snapshot(&f.addr).unwrap();
    let bodies = |kind: NodeKind| {
        snapshot
            .nodes
            .iter()
            .filter(|node| node.kind == kind)
            .map(|node| node.body.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(bodies(NodeKind::User), ["one", "two"]);
    assert_eq!(bodies(NodeKind::Override), ["seen one", "seen two"]);
    assert_eq!(
        bodies(NodeKind::Inject),
        ["first", "second", "first", "second"]
    );
    let requests = f.script.requests.lock().unwrap();
    let sent = requests[1]
        .messages
        .iter()
        .filter_map(|message| match message {
            Message::User { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        sent,
        ["seen one", "first", "second", "seen two", "first", "second"]
    );
}

struct TestHook<F> {
    point: HookPoint,
    invoke: F,
}

impl<F> LifecycleHook for TestHook<F>
where
    F: Fn(Value) -> Value + Send + Sync,
{
    fn point(&self) -> HookPoint {
        self.point
    }

    fn supports_state(&self) -> bool {
        true
    }

    fn call<'a>(
        &'a self,
        input: Value,
        _: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, Result<Value, HookFailure>> {
        Box::pin(async move { Ok((self.invoke)(input)) })
    }
}

fn hook(
    id: &str,
    order: i32,
    point: &str,
    invoke: impl Fn(Value) -> Value + Send + Sync + 'static,
) -> Contribution {
    Contribution {
        origin: Origin::UserGlobal,
        plugin_id: id.into(),
        order,
        item: Item::Hook(Arc::new(TestHook {
            point: HookPoint::parse(point).unwrap(),
            invoke,
        })),
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn native_available() -> bool {
    #[cfg(target_os = "linux")]
    if !vf_harness::sandbox::linux::probe_landlock_abi().is_ok_and(|abi| abi >= 3) {
        assert!(std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_none());
        return false;
    }

    true
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn install_hook(f: &Fixture, op: &str, point: &str, body: &str) {
    use vf_harness::ext::reload::PluginPreview;
    let root = f.dir.path().canonicalize().unwrap();
    let dir = root.join(".vf/plugins/fixture");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("plugin.toml"),
        format!(
            r#"id = "fixture"
version = "1"
entry = "plugin.js"
[capabilities]
points = ["{point}"]
"#
        ),
    )
    .unwrap();
    let export = if point == "driver" { "driver" } else { "hook" };
    std::fs::write(
        dir.join("plugin.js"),
        format!(
            "module.exports = {{capabilities:{{points:['{point}']}},tools:[],{export}(){{{body}}}}};"
        ),
    )
    .unwrap();
    f.kernel.refresh_workspace_plugins(&f.addr).await.unwrap();
    let preview = PluginPreview::read(&root, &dir).unwrap();
    action(
        f,
        op,
        "trust_plugin",
        json!({"plugin_id":"fixture","content_hash":preview.content_hash}),
    )
    .await;
    assert_eq!(
        f.registry
            .plugin_doc(&root, "fixture")
            .unwrap()
            .content_hash,
        preview.content_hash
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn action(f: &Fixture, op: &str, name: &str, input: Value) {
    f.kernel
        .dispatch(KernelCommand::Action {
            addr: f.addr.clone(),
            op: OpId(op.into()),
            instance: "host".into(),
            view_revision: f.kernel.view_revision(&f.addr).unwrap(),
            action_id: name.into(),
            input,
        })
        .await
        .unwrap();
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn malformed_worker_replies_count_once_and_quarantine_only_that_hash() {
    use vf_harness::ext::breaker::Health;

    if !native_available() {
        return;
    }
    let mut f = Fixture::new(
        vec![hook(
            "other",
            0,
            "pre_request",
            |_| json!({"inject":"kept"}),
        )],
        false,
    )
    .await;
    let root = f.dir.path().canonicalize().unwrap();
    for (index, reply) in ["{inject:42}", "{inject:'new hash'}"].iter().enumerate() {
        install_hook(
            &f,
            &format!("trust-{index}"),
            "pre_request",
            &format!("return {reply}"),
        )
        .await;
        for strike in 1..=if index == 0 { 4 } else { 1 } {
            f.prompt(&format!("question-{index}-{strike}")).await;
            f.phase(RunPhase::Done).await;
            let doc = f.registry.plugin_doc(&root, "fixture").unwrap();

            assert_eq!(
                doc.health,
                if index != 0 {
                    Health::Healthy {
                        consecutive_failures: 0,
                    }
                } else if strike >= 3 {
                    Health::Quarantined
                } else {
                    Health::Healthy {
                        consecutive_failures: strike,
                    }
                }
            );
        }
    }
    let snapshot = f.kernel.snapshot(&f.addr).unwrap();
    let injections = snapshot
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Inject)
        .map(|n| n.body.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        injections,
        ["kept", "kept", "kept", "kept", "kept", "new hash"]
    );
}

#[tokio::test]
async fn approval_cannot_start_a_tool_after_policy_replacement() {
    let mut f = Fixture::new(vec![], true).await;
    f.prompt("request").await;
    f.phase(RunPhase::Parked).await;
    let pending = f.kernel.snapshot(&f.addr).unwrap().approvals.pop().unwrap();
    f.registry.publish_global(Vec::new()).unwrap();
    f.kernel
        .dispatch(KernelCommand::Resolve {
            approval: pending.approval,
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap();
    f.phase(RunPhase::Done).await;
    assert!(f.lookup.calls.lock().unwrap().is_empty());
    let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
    let state: String = conn
        .query_row("SELECT state FROM exec", [], |row| row.get(0))
        .unwrap();
    assert_eq!(state, "denied");
}

#[tokio::test]
async fn parallel_receipts_keep_call_order_and_a_fenced_result_cannot_commit_state() {
    for fence in [false, true] {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut f = Fixture::new(
            vec![hook("batch", 0, "after_tools", move |input| {
                tx.send(input["results"].clone()).unwrap();
                json!({"flow":"finish"})
            })],
            true,
        )
        .await;
        f.prompt("parallel").await;
        tokio::time::timeout(Duration::from_secs(10), async {
            f.lookup.entered.notified().await;
            while let Some(env) = f.events.next().await {
                if let ServerEvent::NodeCommitted { node, .. } = env.ev
                    && node.kind == NodeKind::ToolResult
                {
                    assert_eq!(node.call_id.as_deref(), Some("fast"));
                    return;
                }
            }
            panic!("event stream closed");
        })
        .await
        .unwrap();
        let snapshot = f.kernel.snapshot(&f.addr).unwrap();
        let original = snapshot.nodes[0].id;
        if fence {
            f.kernel
                .dispatch(KernelCommand::MoveHead {
                    addr: f.addr.clone(),
                    op: OpId("rewind".into()),
                    to: original,
                    expected_rev: snapshot.rev,
                })
                .await
                .unwrap();
            f.phase(RunPhase::Fenced).await;
        }
        f.lookup.release.notify_one();
        f.phase(if fence {
            RunPhase::Interrupted
        } else {
            RunPhase::Done
        })
        .await;
        assert_eq!(f.script.requests.lock().unwrap().len(), 1);
        if fence {
            assert!(rx.try_recv().is_err());
            assert_eq!(f.kernel.snapshot(&f.addr).unwrap().head, Some(original));
        } else {
            let results = rx.try_recv().unwrap();
            assert_eq!(results[0]["call_id"], "slow");
            assert_eq!(results[1]["call_id"], "fast");
        }
        let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
        let count = |sql: &str| conn.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap();
        assert_eq!(count("SELECT COUNT(*) FROM exec WHERE state='done'"), 2);
        assert_eq!(
            count("SELECT COUNT(*) FROM node WHERE kind='tool_result'"),
            2
        );
        for table in ["plugin_state_patch", "session_kv"] {
            for key in ["fast", "slow"] {
                let sql = format!(
                    "SELECT COUNT(*) FROM {table} WHERE plugin_id='lookup' AND state_key='{key}'"
                );
                assert_eq!(count(&sql), i64::from(!fence || key == "fast"));
            }
        }
    }
}

#[tokio::test]
async fn overrides_keep_the_image_and_compaction_sees_only_the_latest_projected_text() {
    let mut f = Fixture::new(
        vec![
            hook("first", 0, "on_input", |_| json!({"text":"first"})),
            hook("last", 1, "on_input", |input| {
                assert_eq!(input["text"], "first");
                json!({"text":"last"})
            }),
            hook("summary", 0, "compact", |input| {
                assert_eq!(
                    input["messages"],
                    json!([{"kind":"user","text":"last"},{"kind":"assistant","text":"answer"}])
                );
                json!({"summary":"short"})
            }),
        ],
        false,
    )
    .await;
    let png = b"\x89PNG\r\n\x1a\n";
    let hash = f.kernel.blobs().put(png, "image/png").unwrap();
    f.kernel
        .dispatch(KernelCommand::Prompt {
            addr: f.addr.clone(),
            op: OpId("image".into()),
            expected_head: None,
            turn_key: None,
            content: vec![
                ContentPart::Text {
                    text: "original".into(),
                },
                ContentPart::Blob {
                    hash,
                    mime: "image/png".into(),
                },
            ],
            plan_implement: false,
        })
        .await
        .unwrap();
    f.phase(RunPhase::Done).await;
    f.kernel
        .dispatch(KernelCommand::Compact {
            addr: f.addr.clone(),
            op: OpId("compact".into()),
        })
        .await
        .unwrap();
    f.prompt("next").await;
    f.phase(RunPhase::Done).await;
    let requests = f.script.requests.lock().unwrap();
    assert!(
        matches!(requests[0].messages.as_slice(),[Message::User {text,images,..}] if text=="last" && images.len()==1 && images[0].data.as_ref()==png)
    );
    assert!(
        matches!(requests[1].messages.as_slice(),[Message::User{text,images,..},Message::User{..}] if text=="short" && images.is_empty())
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn disabling_a_project_while_the_model_runs_prevents_its_pinned_yield_hook() {
    if !native_available() {
        return;
    }
    let mut f = Fixture::new(vec![], false).await;
    install_hook(
        &f,
        "trust",
        "on_yield",
        "throw Error('unexpected call')",
    )
    .await;
    f.prompt("pause model").await;
    tokio::time::timeout(Duration::from_secs(10), f.script.waiting.notified())
        .await
        .unwrap();
    action(
        &f,
        "disable",
        "toggle_plugin_disabled",
        json!({"plugin_id":"fixture","disabled":true}),
    )
    .await;
    f.script.resume.notify_one();
    f.phase(RunPhase::Done).await;
    let doc = f.registry.plugin_doc(f.dir.path(), "fixture").unwrap();
    assert_eq!(
        doc.health,
        vf_harness::ext::breaker::Health::Healthy {
            consecutive_failures: 0
        }
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn oversized_prepare_input_refuses_the_call_without_a_provider_strike() {
    if !native_available() {
        return;
    }
    let mut f = Fixture::new(vec![], true).await;
    install_hook(
        &f,
        "trust",
        "prepare_tool_args",
        "return {args:{key:'fast'}}",
    )
    .await;
    f.prompt("oversized").await;
    f.phase(RunPhase::Done).await;
    assert!(f.lookup.votes.lock().unwrap().is_empty());
    assert!(f.lookup.calls.lock().unwrap().is_empty());
    let doc = f.registry.plugin_doc(f.dir.path(), "fixture").unwrap();
    assert_eq!(
        doc.health,
        vf_harness::ext::breaker::Health::Healthy {
            consecutive_failures: 0
        }
    );
    let requests = f.script.requests.lock().unwrap();
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|m| matches!(m, Message::ToolResult { is_error: true, .. }))
    );
}

#[derive(Default)]
struct Blocked {
    input: bool,
    post: bool,
    started: Notify,
    release: Notify,
}

impl LifecycleHook for Blocked {
    fn point(&self) -> HookPoint {
        if self.input {
            HookPoint::OnInput
        } else if self.post {
            HookPoint::PostTool
        } else {
            HookPoint::PreRequest
        }
    }
    fn call<'a>(
        &'a self,
        _: Value,
        _: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, Result<Value, HookFailure>> {
        Box::pin(async move {
            self.started.notify_one();
            self.release.notified().await;
            Ok(if self.input {
                json!({"text":"independent"})
            } else {
                json!({"inject":"delayed"})
            })
        })
    }
}

#[tokio::test]
async fn replacing_an_inflight_hook_drops_its_reply_without_invoking_its_namesake() {
    let old = Arc::new(Blocked::default());
    let mut f = Fixture::new(
        vec![Contribution {
            origin: Origin::UserGlobal,
            plugin_id: "replace".into(),
            order: 0,
            item: Item::Hook(old.clone()),
        }],
        false,
    )
    .await;
    f.prompt("first").await;
    tokio::time::timeout(Duration::from_secs(10), old.started.notified())
        .await
        .unwrap();
    f.registry
        .publish_global(vec![hook(
            "replace",
            0,
            "pre_request",
            |_| json!({"inject":"replacement"}),
        )])
        .unwrap();
    old.release.notify_one();
    f.phase(RunPhase::Done).await;
    f.prompt("second").await;
    f.phase(RunPhase::Done).await;
    let requests = f.script.requests.lock().unwrap();
    assert!(matches!(requests[0].messages.as_slice(), [Message::User{text,..}] if text=="first"));
    assert!(
        matches!(requests[1].messages.last(), Some(Message::User{text,..}) if text=="replacement")
    );
}

#[tokio::test]
async fn continuing_after_yield_refreshes_hooks_and_applies_steer_before_the_next_request() {
    let yielded = std::sync::atomic::AtomicBool::new(false);
    let yield_wait = Arc::new(Notify::new());
    let yield_resume = Arc::new(Notify::new());
    let wait_clone = yield_wait.clone();
    let resume_clone = yield_resume.clone();
    let more = Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "more".into(),
        order: 0,
        item: Item::Hook(Arc::new(BlockingHook {
            point: HookPoint::OnYield,
            yielded,
            wait: wait_clone,
            resume: resume_clone,
        })),
    };
    let mut f = Fixture::new(vec![more.clone()], false).await;
    f.prompt("first").await;
    tokio::time::timeout(Duration::from_secs(10), yield_wait.notified())
        .await
        .unwrap();
    f.registry
        .publish_global(vec![
            more,
            hook("new", 0, "on_input", |input| {
                assert_eq!(input["steered"], true);
                json!({"text":"updated"})
            }),
        ])
        .unwrap();
    f.kernel
        .dispatch(KernelCommand::Steer {
            addr: f.addr.clone(),
            op: OpId("next".into()),
            turn_key: "first".into(),
            content: vec![ContentPart::Text {
                text: "queued".into(),
            }],
        })
        .await
        .unwrap();
    yield_resume.notify_one();
    f.phase(RunPhase::Done).await;
    let requests = f.script.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        matches!(requests[1].messages.last(), Some(Message::User{text,steered:true,..}) if text=="updated")
    );
}

struct BlockingHook {
    point: HookPoint,
    yielded: std::sync::atomic::AtomicBool,
    wait: Arc<Notify>,
    resume: Arc<Notify>,
}

impl LifecycleHook for BlockingHook {
    fn point(&self) -> HookPoint {
        self.point
    }
    fn call<'a>(
        &'a self,
        _: Value,
        _: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, Result<Value, HookFailure>> {
        Box::pin(async move {
            if self.yielded.swap(true, std::sync::atomic::Ordering::SeqCst) {
                Ok(json!({}))
            } else {
                self.wait.notify_one();
                self.resume.notified().await;
                Ok(json!({"flow": "continue"}))
            }
        })
    }
}

#[tokio::test]
async fn conflicting_post_tool_decoration_leaves_the_receipt_and_independent_card() {
    let mut f = Fixture::new(
        vec![
            hook("lookup", 0, "post_tool", |_| {
                json!({
                    "ui_details":{"title":"stale"},
                    "state_patch":[{"scope":"session","op":"set","key":"raw","value":false}]
                })
            }),
            hook(
                "other",
                1,
                "post_tool",
                |_| json!({"ui_details":{"title":"fresh"}}),
            ),
        ],
        true,
    )
    .await;
    f.prompt("question").await;
    f.approve().await;
    f.phase(RunPhase::Done).await;
    let snap = f.kernel.snapshot(&f.addr).unwrap();
    let result = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult)
        .unwrap();
    assert_eq!(result.body, "original result");
    assert_eq!(
        result.meta.as_ref().unwrap()["ui_details"]["plugins"],
        json!({"other":{"title":"fresh"}})
    );
    let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
    let value: String = conn
        .query_row(
            "SELECT value_json FROM session_kv WHERE plugin_id='lookup' AND state_key='raw'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(value, "true");
}

#[tokio::test]
async fn over_budget_yield_drops_both_injection_and_park_but_keeps_an_independent_reply() {
    let mut f=Fixture::new(vec![
        hook("quota",0,"pre_request", |_| json!({
            "state_patch":[{"scope":"session","op":"set","key":"first","value":"x".repeat(20*1024)}]
        })),
        hook("quota",0,"on_yield", |_| json!({
            "inject":"bad","flow":"park",
            "state_patch":[{"scope":"session","op":"set","key":"second","value":"y".repeat(20*1024)}]
        })),
        hook("other",1,"on_yield", |_| json!({"inject":"kept","flow":"finish"})),
    ],false).await;
    f.prompt("question").await;
    f.phase(RunPhase::Done).await;
    let snap = f.kernel.snapshot(&f.addr).unwrap();
    assert_eq!(
        snap.nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Inject)
            .map(|n| n.body.as_str())
            .collect::<Vec<_>>(),
        ["kept"]
    );
    assert_eq!(
        snap.nodes
            .iter()
            .filter(|n| n.kind == NodeKind::PluginStatePatch)
            .count(),
        1
    );
    assert_eq!(f.script.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn rejected_input_state_discards_all_rewrites_that_read_the_rejected_text() {
    for with_text in [true, false] {
        let mut f=Fixture::new(vec![
            hook("quota",0,"on_input", move |_| {
                let mut reply=json!({
                    "state_patch":[{"scope":"session","op":"set","key":"second","value":"y".repeat(20*1024)}]
                });
                if with_text {reply["text"]=json!("bad");}
                reply
            }),
            hook("later",1,"on_input", |input| json!({
                "text":format!("derived {}",input["text"].as_str().unwrap()),
                "state_patch":[{"scope":"session","op":"set","key":"ok","value":true}]
            })),
        ],false).await;
        let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
        conn.execute(
            "INSERT INTO session_kv SELECT id,'quota','first',?1 FROM session",
            [json!("x".repeat(20 * 1024)).to_string()],
        )
        .unwrap();
        f.prompt("original").await;
        f.phase(RunPhase::Done).await;
        let snap = f.kernel.snapshot(&f.addr).unwrap();
        let expected = if with_text {
            "original"
        } else {
            "derived original"
        };
        let edits = snap
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Override)
            .map(|n| n.body.as_str())
            .collect::<Vec<_>>();
        assert_eq!(edits, if with_text { vec![] } else { vec![expected] });
        let keys:String=conn.query_row("SELECT group_concat(state_key) FROM (SELECT state_key FROM session_kv ORDER BY state_key)",[],|r|r.get(0)).unwrap();
        assert_eq!(keys, if with_text { "first" } else { "first,ok" });
        let requests = f.script.requests.lock().unwrap();
        assert!(
            matches!(requests[0].messages.last(),Some(Message::User{text,..}) if text==expected)
        );
    }
}

#[tokio::test]
async fn state_conflict_after_approval_rolls_back_the_whole_rewrite_and_denies_launch() {
    let mut f = Fixture::new(
        vec![
            hook("a", 0, "prepare_tool_args", |_| {
                json!({
                    "args":{"key":"first"},
                    "state_patch":[{"scope":"session","op":"set","key":"one","value":1}]
                })
            }),
            hook("b", 1, "prepare_tool_args", |_| {
                json!({
                    "args":{"key":"second"},
                    "state_patch":[{"scope":"session","op":"set","key":"two","value":2}]
                })
            }),
        ],
        true,
    )
    .await;
    f.prompt("question").await;
    f.phase(RunPhase::Parked).await;
    let pending = f.kernel.snapshot(&f.addr).unwrap().approvals.pop().unwrap();
    assert_eq!(pending.args, json!({"key":"second"}));
    let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
    conn.execute(
        "INSERT INTO session_kv SELECT id,'b','two','3' FROM session",
        [],
    )
    .unwrap();
    f.kernel
        .dispatch(KernelCommand::Resolve {
            approval: pending.approval,
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap();
    f.phase(RunPhase::Done).await;
    assert!(f.lookup.calls.lock().unwrap().is_empty());
    let result:(String,i64,String)=conn.query_row("SELECT state,(SELECT COUNT(*) FROM session_kv),(SELECT value_json FROM session_kv WHERE plugin_id='b') FROM exec",[],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?))).unwrap();
    assert_eq!(result, ("denied".into(), 1, "3".into()));
    assert!(
        !f.kernel
            .snapshot(&f.addr)
            .unwrap()
            .nodes
            .iter()
            .any(|n| n.kind == NodeKind::PluginStatePatch)
    );
}

#[tokio::test]
async fn cancel_during_post_tool_stops_decoration_and_preserves_a_completed_call() {
    let blocked = Arc::new(Blocked {
        post: true,
        ..Blocked::default()
    });
    let mut f = Fixture::new(
        vec![Contribution {
            origin: Origin::UserGlobal,
            plugin_id: "blocked".into(),
            order: 0,
            item: Item::Hook(blocked.clone()),
        }],
        true,
    )
    .await;
    f.prompt("question").await;
    f.approve().await;
    tokio::time::timeout(Duration::from_secs(10), blocked.started.notified())
        .await
        .unwrap();
    f.kernel
        .dispatch(KernelCommand::Cancel {
            addr: f.addr.clone(),
        })
        .await
        .unwrap();
    f.phase(RunPhase::Aborted).await;
    let snap = f.kernel.snapshot(&f.addr).unwrap();
    let result = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult)
        .unwrap();
    assert_eq!(result.body, "original result");
    assert!(result.meta.as_ref().unwrap()["ui_details"]["plugins"].is_null());
    let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
    assert_eq!(
        conn.query_row("SELECT state FROM exec", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "done"
    );
}

#[tokio::test]
async fn cancelling_two_writers_marks_only_the_started_call_unknown() {
    let mut f = Fixture::with_class(vec![], true, ExecClass::FsWrite).await;
    f.prompt("parallel").await;
    tokio::time::timeout(Duration::from_secs(10), async {
        let _targets = f.lookup.targets.acquire_many(2).await.unwrap();
        f.lookup.entered.notified().await;
    })
    .await
    .unwrap();
    let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
    let states = || {
        conn.query_row("SELECT group_concat(state) FROM exec", [], |r| {
            r.get::<_, String>(0)
        })
        .unwrap()
    };
    assert_eq!(states(), "intent");
    f.kernel
        .dispatch(KernelCommand::Cancel {
            addr: f.addr.clone(),
        })
        .await
        .unwrap();
    f.phase(RunPhase::Aborted).await;
    assert_eq!(states(), "unknown");
    assert_eq!(f.lookup.calls.lock().unwrap().len(), 1);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn host_driver_conflicts_only_with_the_project_in_its_workspace_on_open_and_attach() {
    if !native_available() {
        return;
    }
    let f = Fixture::new(vec![], false).await;
    let other = tempfile::tempdir().unwrap();
    let host = || HostInjection {
        caller_env: None,
        system_prompt: None,
        contributions: vec![Contribution {
            origin: Origin::Session,
            plugin_id: "host.driver".into(),
            order: 0,
            item: Item::Driver(Arc::new(vf_harness::ext::loop_driver::CoreReactDriver)),
        }],
    };
    let addr = f
        .kernel
        .open(other.path().to_owned(), host())
        .await
        .unwrap();
    install_hook(&f, "trust", "driver", "return {kind:'finish'};").await;
    let driver = |addr: &SessionAddr| {
        f.kernel
            .pin_workspace(addr)
            .unwrap()
            .alternate_driver()
            .unwrap()
            .0
    };
    assert_eq!(driver(&addr), "host.driver");
    assert_eq!(driver(&f.addr), "fixture");
    assert!(
        f.kernel
            .open(f.dir.path().to_owned(), host())
            .await
            .is_err()
    );
    assert!(f.kernel.attach(&f.addr, host()).await.is_err());
    f.kernel
        .attach(&addr, HostInjection::default())
        .await
        .unwrap();
    assert!(
        f.kernel
            .pin_workspace(&addr)
            .unwrap()
            .alternate_driver()
            .is_none()
    );
    f.kernel.attach(&addr, host()).await.unwrap();
    assert_eq!(driver(&addr), "host.driver");
    assert_eq!(driver(&f.addr), "fixture");
}

#[tokio::test]
async fn a_host_without_a_driver_can_reopen_a_missing_workspace() {
    let f = Fixture::new(vec![], false).await;
    let path = f.dir.path().join("missing");
    std::fs::create_dir_all(&path).unwrap();
    let addr = f
        .kernel
        .open(path.clone(), HostInjection::default())
        .await
        .unwrap();
    std::fs::remove_dir(&path).unwrap();
    f.kernel
        .attach(
            &addr,
            HostInjection {
                caller_env: None,
                system_prompt: Some("offline".into()),
                contributions: vec![],
            },
        )
        .await
        .unwrap();
    assert!(!path.exists());
}

#[tokio::test]
async fn replacing_an_earlier_hook_during_a_later_reply_discards_only_the_retired_effect() {
    let blocked = Arc::new(Blocked::default());
    let later = Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "later".into(),
        order: 1,
        item: Item::Hook(blocked.clone()),
    };
    let mut f=Fixture::new(vec![
        hook("early",0,"pre_request", |_| json!({"inject":"stale","state_patch":[{"scope":"session","op":"set","key":"k","value":true}]})),
        later.clone(),
    ],false).await;
    f.prompt("first").await;
    tokio::time::timeout(Duration::from_secs(10), blocked.started.notified())
        .await
        .unwrap();
    f.registry
        .publish_global(vec![
            hook(
                "early",
                0,
                "pre_request",
                |_| json!({"inject":"replacement"}),
            ),
            later,
        ])
        .unwrap();
    blocked.release.notify_one();
    f.phase(RunPhase::Done).await;
    let snap = f.kernel.snapshot(&f.addr).unwrap();
    assert_eq!(
        snap.nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Inject)
            .map(|n| n.body.as_str())
            .collect::<Vec<_>>(),
        ["delayed"]
    );
    assert!(
        !snap
            .nodes
            .iter()
            .any(|n| n.kind == NodeKind::PluginStatePatch)
    );
}

#[tokio::test]
async fn revoking_a_state_only_input_reply_keeps_an_independent_edit() {
    let blocked = Arc::new(Blocked {
        input: true,
        ..Blocked::default()
    });
    let later = Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "later".into(),
        order: 1,
        item: Item::Hook(blocked.clone()),
    };
    let mut f = Fixture::new(
        vec![
            hook(
                "early",
                0,
                "on_input",
                |_| json!({"state_patch":[{"scope":"session","op":"set","key":"k","value":true}]}),
            ),
            later.clone(),
        ],
        false,
    )
    .await;
    f.prompt("first").await;
    tokio::time::timeout(Duration::from_secs(10), blocked.started.notified())
        .await
        .unwrap();
    f.registry.publish_global(vec![later]).unwrap();
    blocked.release.notify_one();
    f.phase(RunPhase::Done).await;
    let snap = f.kernel.snapshot(&f.addr).unwrap();
    assert!(
        snap.nodes
            .iter()
            .any(|n| n.kind == NodeKind::Override && n.body == "independent")
    );
    assert!(
        !snap
            .nodes
            .iter()
            .any(|n| n.kind == NodeKind::PluginStatePatch)
    );
}

#[tokio::test]
async fn revoking_yield_while_the_driver_decides_cannot_park_the_run() {
    use vf_harness::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
    #[derive(Default)]
    struct WaitForRelease {
        started: Notify,
        release: Notify,
    }
    impl LoopDriver for WaitForRelease {
        fn decide<'a>(
            &'a self,
            input: &'a DriverInput,
        ) -> BoxFuture<'a, Result<Directive, String>> {
            Box::pin(async move {
                if input.phase == DriverPhase::ModelComplete {
                    self.started.notify_one();
                    self.release.notified().await;
                    Ok(Directive::Finish {})
                } else {
                    Ok(Directive::CallModel {})
                }
            })
        }
    }
    let held = Arc::new(WaitForRelease::default());
    let driver = Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "driver".into(),
        order: 0,
        item: Item::Driver(held.clone()),
    };
    let sibling = hook("park", 1, "on_yield", |_| json!({}));
    let mut f = Fixture::new(
        vec![
            driver.clone(),
            hook("park", 0, "on_yield", |_| json!({"flow":"park"})),
            sibling.clone(),
        ],
        false,
    )
    .await;
    f.prompt("question").await;
    tokio::time::timeout(Duration::from_secs(10), held.started.notified())
        .await
        .unwrap();
    f.registry
        .publish_global(vec![
            driver,
            sibling,
            hook("park", 0, "on_yield", |_| {
                panic!("replacement ran on a completed step")
            }),
        ])
        .unwrap();
    held.release.notify_one();
    f.phase(RunPhase::Done).await;
    assert_eq!(f.script.requests.lock().unwrap().len(), 1);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn policy_change_during_the_sandbox_retry_lock_keeps_the_receipt_without_forking() {
    if !native_available() {
        return;
    }
    let write = vf_harness::builtin::tools::core_tools()
        .into_iter()
        .find(|t| t.spec().name == "write")
        .unwrap();
    let mut f = Fixture::with_class(
        vec![Contribution {
            origin: Origin::Core,
            plugin_id: "core.write".into(),
            order: 0,
            item: Item::Tool(write),
        }],
        true,
        ExecClass::FsWrite,
    )
    .await;
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().canonicalize().unwrap().join("shared");
    // A session in a sibling workspace holds the file lock, so the writer lease of this
    // workspace never stands between the two calls.
    let sibling = tempfile::tempdir().unwrap();
    let holder = f
        .kernel
        .open(sibling.path().to_owned(), HostInjection::default())
        .await
        .unwrap();
    let hold = format!("hold {}", target.display());
    f.kernel
        .dispatch(KernelCommand::Prompt {
            addr: holder,
            op: OpId(hold.clone()),
            content: vec![ContentPart::Text { text: hold.clone() }],
            expected_head: None,
            turn_key: Some(hold),
            plan_implement: false,
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), f.lookup.entered.notified())
        .await
        .unwrap();
    f.prompt(&format!("contended {}", target.display())).await;
    f.phase(RunPhase::Parked).await;
    let snap = f.kernel.snapshot(&f.addr).unwrap();
    let denied = snap
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::ToolResult && n.call_id.as_deref() == Some("write"))
        .unwrap();
    let call = denied.call_node_id.unwrap();
    let grant = &denied.meta.as_ref().unwrap()["ui_details"]["sandbox"]["grant"];
    assert!(!grant.is_null());
    action(
        &f,
        "once",
        "sandbox_allow_once",
        json!({"call_node_id":call,"grant":grant}),
    )
    .await;
    // The second vote is immediately before the retry waits for the same
    // file lock held by lookup. Neither the grant nor the run has expired yet.
    tokio::time::timeout(
        Duration::from_secs(10),
        f.lookup.write_votes.acquire_many(2),
    )
    .await
    .unwrap()
    .unwrap()
    .forget();
    f.registry.publish_global(Vec::new()).unwrap();
    f.lookup.release.notify_one();
    f.phase(RunPhase::Done).await;
    assert!(!target.exists());
    let snap = f.kernel.snapshot(&f.addr).unwrap();
    let receipts = snap
        .nodes
        .iter()
        .filter(|n| n.call_node_id == Some(call))
        .collect::<Vec<_>>();
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].id, denied.id);
    let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
    assert_eq!(
        conn.query_row(
            "SELECT state FROM exec WHERE call_node_id=?1",
            [call],
            |r| r.get::<_, String>(0)
        )
        .unwrap(),
        "failed"
    );
}

#[tokio::test]
async fn guard_denial_commits_the_body_before_one_terminal_event_and_survives_restart() {
    struct Deny;
    impl ToolGuard for Deny {
        fn decide(&self, _: &GuardInput<'_>) -> Result<ToolDecision, String> {
            Ok(ToolDecision::Deny)
        }
    }
    let mut f = Fixture::new(
        vec![Contribution {
            origin: Origin::UserGlobal,
            plugin_id: "guard".into(),
            order: 0,
            item: Item::Guard(Arc::new(Deny)),
        }],
        true,
    )
    .await;
    f.prompt("question").await;
    let mut receipt = None;
    let mut terminal = 0;
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(env) = f.events.next().await {
            match env.ev {
                ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::ToolResult => {
                    assert!(node.body.contains("Denied by policy"));
                    assert_eq!(node.meta.as_ref().unwrap()["status"], "denied");
                    assert!(receipt.is_none());
                    receipt = node.call_node_id;
                }
                ServerEvent::ToolCallUpdated {
                    call_node_id,
                    status,
                    ..
                } => {
                    assert_eq!(Some(call_node_id), receipt);
                    assert_eq!(status, vf_harness_proto::tree::ExecStatus::Denied);
                    terminal += 1;
                }
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                } => return,
                _ => {}
            }
        }
        panic!("event stream closed");
    })
    .await
    .unwrap();
    assert_eq!(terminal, 1);
    assert!(f.lookup.calls.lock().unwrap().is_empty());
    let call = receipt.unwrap();
    let conn = db::open(&f.data.path().join("harness.sqlite")).unwrap();
    let stored: (String, String) = conn
        .query_row(
            "SELECT state,final_args_json FROM exec WHERE call_node_id=?1",
            [call],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(stored.0, "denied");
    assert_eq!(
        serde_json::from_str::<Value>(&stored.1).unwrap(),
        json!({"key":"raw"})
    );
    drop(conn);
    drop(f.events);
    drop(f.kernel);
    let reopened = SessionKernel::start(KernelConfig {
        data_dir: f.data.path().to_owned(),
        model: f.script,
        registry: f.registry,
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let snapshot = reopened.snapshot(&f.addr).unwrap();
    let result = snapshot
        .nodes
        .iter()
        .find(|n| n.call_node_id == Some(call))
        .unwrap();
    assert_eq!(result.meta.as_ref().unwrap()["status"], "denied");
}
