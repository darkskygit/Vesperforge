//! Handoff checkpoints: the current model writes the note, and only an unchanged idle branch
//! takes it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::json;
use tokio::sync::Notify;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::handoff::{RESULT_BYTES, SECTIONS};
use vf_harness::kernel::model::{
    CacheProbe, ContextProbeQuery, Delta, Message, Model, ModelCatalog, ModelError, ModelRequest,
    ModelTurn, ModelWindows, ToolCallReq, Usage,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{
    NodeKind, OpId, SessionAddr, TreeNavigateMode, TreeNavigatePlacement, TreeNavigateRequest,
};

fn note() -> String {
    SECTIONS
        .iter()
        .map(|title| format!("## {title}\nnote for {title}\n"))
        .collect()
}

/// Answers prompts, and writes a handoff note for a request with tool calls disabled.
struct Writer {
    catalog: ModelCatalog,
    /// The window `fixture-a` reports, if any.
    window: Option<u64>,
    requests: Mutex<Vec<ModelRequest>>,
    probed: Mutex<Vec<ModelRequest>>,
    /// Turns that answer the next step requests, in order, before the plain answer.
    steps: Mutex<VecDeque<ModelTurn>>,
    /// Holds the next handoff request until the test releases it.
    hold: AtomicBool,
    /// Holds the next step request until the test releases it.
    hold_step: AtomicBool,
    held: Notify,
    release: Notify,
    broken: AtomicBool,
}

impl Model for Writer {
    fn family(&self) -> &str {
        "fixture"
    }

    fn catalog(&self) -> Option<&ModelCatalog> {
        Some(&self.catalog)
    }

    fn model_windows(&self) -> BoxFuture<'_, Option<ModelWindows>> {
        Box::pin(async { Some(ModelWindows::from([("fixture-a".to_owned(), self.window)])) })
    }

    fn probe_context<'a>(&'a self, request: ModelRequest) -> BoxFuture<'a, CacheProbe> {
        Box::pin(async move {
            self.probed.lock().unwrap().push(request);
            CacheProbe::unknown()
        })
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let handoff = request.disable_tool_calls;
            self.requests.lock().unwrap().push(request);
            let hold = if handoff { &self.hold } else { &self.hold_step };
            if hold.swap(false, Ordering::SeqCst) {
                self.held.notify_one();
                self.release.notified().await;
            }
            if !handoff && let Some(turn) = self.steps.lock().unwrap().pop_front() {
                return Ok(turn);
            }
            let text = if !handoff {
                "answer".to_owned()
            } else if self.broken.load(Ordering::SeqCst) {
                "## Goal and acceptance\nonly this".to_owned()
            } else {
                note()
            };
            Ok(ModelTurn {
                text,
                usage: Usage {
                    input: Some(900),
                    output: Some(100),
                    ..Usage::default()
                },
                ..ModelTurn::default()
            })
        })
    }
}

struct Fixture {
    data: tempfile::TempDir,
    model: Arc<Writer>,
    kernel: SessionKernel,
    addr: SessionAddr,
    events: EventStream,
    ops: usize,
}

impl Fixture {
    async fn new() -> Self {
        Self::with_window(None).await
    }

    async fn with_window(window: Option<u64>) -> Self {
        Self::with_mode(window, PermissionMode::Ask).await
    }

    async fn with_mode(window: Option<u64>, mode: PermissionMode) -> Self {
        let data = tempfile::tempdir().unwrap();
        let model = Arc::new(Writer {
            catalog: ModelCatalog::new(vec!["fixture-a".into()], |_| Vec::new()).unwrap(),
            window,
            requests: Mutex::default(),
            probed: Mutex::default(),
            steps: Mutex::default(),
            hold: AtomicBool::new(false),
            hold_step: AtomicBool::new(false),
            held: Notify::new(),
            release: Notify::new(),
            broken: AtomicBool::new(false),
        });
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().join("data"),
            model: model.clone(),
            registry: Arc::new(Registry::new(builtin::core_contributions(mode))),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let root = data.path().join("workspace");
        std::fs::create_dir_all(&root).unwrap();
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        Self {
            data,
            model,
            kernel,
            addr,
            events,
            ops: 0,
        }
    }

    fn op(&mut self) -> OpId {
        self.ops += 1;
        OpId(format!("op-{}", self.ops))
    }

    async fn prompt(&mut self, text: &str) {
        let command = KernelCommand::Prompt {
            addr: self.addr.clone(),
            op: self.op(),
            content: vec![ContentPart::Text { text: text.into() }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        };
        self.kernel.dispatch(command).await.unwrap();
        self.done().await;
    }

    /// Waits for the run to end and returns its events, the last one ending it.
    async fn done(&mut self) -> Vec<ServerEvent> {
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut seen = Vec::new();
            loop {
                let event = self.events.next().await.expect("event stream closed");
                let end = matches!(
                    event.ev,
                    ServerEvent::RunState {
                        phase: RunPhase::Done | RunPhase::Failed | RunPhase::Aborted,
                        ..
                    }
                );
                seen.push(event.ev);
                if end {
                    return seen;
                }
            }
        })
        .await
        .unwrap()
    }

    /// Reads the model list now, so the windows are published before the next step.
    async fn windows(&self) {
        self.kernel.refresh_models().await;
        assert!(
            self.kernel
                .snapshot(&self.addr)
                .unwrap()
                .context
                .and_then(|context| context.window)
                .is_some(),
            "model windows were never published"
        );
    }

    /// Scripts a step that reads `notes.txt` and reports `input` tokens.
    fn read_step(&self, call: &str, input: u64) {
        self.model.steps.lock().unwrap().push_back(ModelTurn {
            tool_calls: vec![ToolCallReq {
                call_id: call.into(),
                name: "read".into(),
                args: json!({ "path": "notes.txt" }),
                thought: None,
            }],
            usage: Usage {
                input: Some(input),
                output: Some(100),
                ..Usage::default()
            },
            ..ModelTurn::default()
        });
    }

    async fn set_cap(&mut self, cap: u64) {
        let config = KernelCommand::SetConfig {
            addr: self.addr.clone(),
            op: self.op(),
            key: "context".into(),
            value: json!({ "cap": cap }),
        };
        self.kernel.dispatch(config).await.unwrap();
    }

    fn compact(&mut self) -> KernelCommand {
        KernelCommand::Compact {
            addr: self.addr.clone(),
            op: self.op(),
        }
    }

    fn compactions(&self, addr: &SessionAddr) -> usize {
        self.kernel
            .snapshot(addr)
            .unwrap()
            .nodes
            .iter()
            .filter(|node| node.kind == NodeKind::Compaction)
            .count()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manual_handoff_fences_changed_head() {
    let mut f = Fixture::new().await;
    let addr = f.addr.clone();
    f.prompt("first question").await;

    // The head moves while the model writes, so the note never lands.
    f.model.hold.store(true, Ordering::SeqCst);
    let compact = f.compact();
    let kernel = f.kernel.clone();
    let pending = tokio::spawn(async move { kernel.dispatch(compact).await });
    f.model.held.notified().await;
    let config = KernelCommand::SetConfig {
        addr: addr.clone(),
        op: f.op(),
        key: "note".into(),
        value: json!("moved"),
    };
    f.kernel.dispatch(config).await.unwrap();
    let moved = f.kernel.snapshot(&addr).unwrap().head;
    f.model.release.notify_one();
    let refused = pending.await.unwrap().unwrap_err();
    assert_eq!(refused.code(), "stale");
    assert_eq!(f.compactions(&addr), 0);
    assert_eq!(f.kernel.snapshot(&addr).unwrap().head, moved);

    // A note without every section fails the handoff and adds nothing.
    f.model.broken.store(true, Ordering::SeqCst);
    let compact = f.compact();
    assert_eq!(
        f.kernel.dispatch(compact).await.unwrap_err().code(),
        "model"
    );
    assert_eq!(f.compactions(&addr), 0);
    f.model.broken.store(false, Ordering::SeqCst);

    let before = f.kernel.snapshot(&addr).unwrap();
    let compact = f.compact();
    let ack = f.kernel.dispatch(compact).await.unwrap();
    let after = f.kernel.snapshot(&addr).unwrap();
    let checkpoint = after.nodes.last().unwrap();
    assert_eq!(Some(checkpoint.id), ack.node);
    assert_eq!(checkpoint.kind, NodeKind::Compaction);
    assert_eq!(checkpoint.body, note(), "the model's note, not an excerpt");
    let last_user = before
        .nodes
        .iter()
        .rev()
        .find(|node| node.kind == NodeKind::User)
        .unwrap()
        .id;
    let meta = checkpoint.meta.clone().unwrap();
    assert_eq!(meta["covered_through"], json!(before.head));
    assert_eq!(meta["model"], "fixture-a");
    assert_eq!(meta["before"], json!(before.usage.clone().unwrap().used));
    // The request is a generation like any model step. Its counts live there and nowhere else,
    // and the context usage of the branch still reports the last run step.
    assert!(meta.get("usage").is_none());
    let generation = checkpoint
        .gen_id
        .expect("the checkpoint names its generation");
    let counts: (i64, i64) = db::open(&f.data.path().join("data/harness.sqlite"))
        .unwrap()
        .query_row(
            "SELECT tokens_in, tokens_out FROM generation WHERE id = ?1",
            [generation],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(counts, (900, 100));
    assert_eq!(after.usage, before.usage);
    assert_eq!(meta["refs"]["last_user"], last_user);
    {
        let requests = f.model.requests.lock().unwrap();
        let request = requests.last().unwrap();
        assert!(!request.tools.is_empty());
        assert!(request.disable_tool_calls);
        assert!(request.ephemeral_store);
        assert!(request.messages.iter().any(
            |message| matches!(message, Message::User { text, .. } if text == "first question")
        ));
        let Some(Message::User { text, .. }) = request.messages.last() else {
            panic!("the handoff instruction comes last");
        };
        assert!(text.contains("## Do not redo"));
    }

    // The next step starts from the note. The earlier question stays in the tree only.
    f.prompt("next question").await;
    {
        let requests = f.model.requests.lock().unwrap();
        let next = requests.last().unwrap();
        assert!(!next.tools.is_empty());
        assert!(!next.messages.iter().any(
            |message| matches!(message, Message::User { text, .. } if text == "first question")
        ));
    }

    // An archive keeps the checkpoint and its link to the user's instruction.
    let bytes = f.kernel.export_session(&addr.session).unwrap();
    let copy = tempfile::tempdir().unwrap();
    let imported = f
        .kernel
        .import_session(copy.path().to_path_buf(), &bytes)
        .unwrap();
    let nodes = f.kernel.snapshot(&imported).unwrap().nodes;
    let checkpoint = nodes
        .iter()
        .find(|node| node.kind == NodeKind::Compaction)
        .unwrap();
    let link = checkpoint.meta.as_ref().unwrap()["refs"]["last_user"]
        .as_i64()
        .unwrap();
    let linked = nodes.iter().find(|node| node.id == link).unwrap();
    assert_eq!(
        (linked.kind, linked.body.as_str()),
        (NodeKind::User, "first question")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn automatic_handoff_preserves_pending_input() {
    let mut f = Fixture::new().await;
    let addr = f.addr.clone();
    f.set_cap(5_000).await;
    // A result larger than a note request carries whole.
    let notes = format!("{}{}", "start ".repeat(4_000), "end".repeat(2_000));
    std::fs::write(f.data.path().join("workspace/notes.txt"), &notes).unwrap();
    f.read_step("c1", 4_000);

    // A steer arrives while the first step works, so it waits for the step after the tools.
    f.model.hold_step.store(true, Ordering::SeqCst);
    let prompt = KernelCommand::Prompt {
        addr: addr.clone(),
        op: f.op(),
        content: vec![ContentPart::Text {
            text: "first task".into(),
        }],
        expected_head: None,
        turn_key: Some("t1".into()),
        plan_implement: false,
    };
    f.kernel.dispatch(prompt).await.unwrap();
    f.model.held.notified().await;
    let steer = KernelCommand::Steer {
        addr: addr.clone(),
        op: f.op(),
        turn_key: "t1".into(),
        content: vec![ContentPart::Text {
            text: "also check the tests".into(),
        }],
    };
    f.kernel.dispatch(steer).await.unwrap();
    // A limit set meanwhile lands at the same safe step, before the checkpoint.
    let config = KernelCommand::SetConfig {
        addr: addr.clone(),
        op: f.op(),
        key: "context".into(),
        value: json!({ "ratio": 50 }),
    };
    f.kernel.dispatch(config).await.unwrap();
    f.model.release.notify_one();
    f.done().await;

    let says = |message: &Message, needle: &str| match message {
        Message::User { text, .. } => text.contains(needle),
        Message::ToolResult { content, .. } => content.contains(needle),
        Message::Assistant { text, .. } => text.contains(needle),
        Message::System { .. } => false,
    };
    {
        let requests = f.model.requests.lock().unwrap();
        assert_eq!(requests.len(), 3, "a step, the note and the step after it");
        let handoff = &requests[1];
        assert!(!handoff.tools.is_empty());
        assert!(handoff.disable_tool_calls);
        assert!(handoff.ephemeral_store);
        assert!(handoff.messages.iter().any(|m| says(m, "first task")));
        assert!(
            !handoff.messages.iter().any(|m| says(m, "also check")),
            "the note never covers input that came after the tools"
        );
        let result = handoff
            .messages
            .iter()
            .find_map(|m| match m {
                Message::ToolResult { content, .. } => Some(content),
                _ => None,
            })
            .unwrap();
        assert!(result.len() < notes.len(), "{}", result.len());
        assert!(result.contains("of the result of call c1 are left out here"));
        let next = &requests[2];
        assert!(!next.tools.is_empty());
        assert!(next.messages.iter().any(|m| says(m, "note for Next step")));
        assert!(!next.messages.iter().any(|m| says(m, "first task")));
        assert!(
            next.messages.iter().any(|m| matches!(
                m,
                Message::User { text, steered: true, .. } if text == "also check the tests"
            )),
            "the steer reaches the step after the checkpoint word for word"
        );
    }

    let snapshot = f.kernel.snapshot(&addr).unwrap();
    assert_eq!(snapshot.context.unwrap().pending, None);
    let nodes = snapshot.nodes;
    let landed = nodes.last_chunk::<5>().unwrap();
    assert_eq!(
        landed.iter().map(|node| node.kind).collect::<Vec<_>>(),
        [
            NodeKind::ToolResult,
            NodeKind::Config,
            NodeKind::Compaction,
            NodeKind::User,
            NodeKind::Assistant,
        ]
    );
    let limits = &landed[1].meta.as_ref().unwrap()["limits"];
    assert_eq!(
        (limits["cap"].as_u64(), limits["ratio"].as_u64()),
        (Some(5_000), Some(50))
    );
    let kinds: Vec<NodeKind> = nodes
        .iter()
        .filter(|node| node.kind != NodeKind::Config)
        .map(|node| node.kind)
        .collect();
    assert_eq!(
        kinds,
        [
            NodeKind::User,
            NodeKind::ToolCall,
            NodeKind::ToolResult,
            NodeKind::Compaction,
            NodeKind::User,
            NodeKind::Assistant,
        ]
    );
    let at = |kind: NodeKind| nodes.iter().find(|node| node.kind == kind).unwrap();
    let checkpoint = at(NodeKind::Compaction);
    let meta = checkpoint.meta.clone().unwrap();
    assert_eq!(meta["covered_through"], json!(landed[1].id));
    assert_eq!(meta["refs"]["last_user"], json!(at(NodeKind::User).id));
    assert_eq!(meta["model"], "fixture-a");
    assert!(meta["before"].as_u64().unwrap() > 5_000);
    assert!(checkpoint.gen_id.is_some());
    assert_eq!(f.compactions(&addr), 1, "one handoff for one input");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_handoff_is_not_retried_and_the_hard_line_stops_the_run() {
    // Below the hard line a failed handoff is reported once and the run goes on without it.
    let mut f = Fixture::new().await;
    let addr = f.addr.clone();
    f.set_cap(5_000).await;
    std::fs::write(f.data.path().join("workspace/notes.txt"), "notes").unwrap();
    f.read_step("c1", 6_000);
    f.read_step("c2", 7_000);
    f.model.broken.store(true, Ordering::SeqCst);
    let prompt = KernelCommand::Prompt {
        addr: addr.clone(),
        op: f.op(),
        content: vec![ContentPart::Text {
            text: "long task".into(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    };
    f.kernel.dispatch(prompt).await.unwrap();
    let events = f.done().await;
    let errors: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            ServerEvent::Error { code, .. } => Some(code.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(errors, ["handoff"]);
    assert!(matches!(
        events.last(),
        Some(ServerEvent::RunState {
            phase: RunPhase::Done,
            ..
        })
    ));
    let handoffs = |f: &Fixture| {
        f.model
            .requests
            .lock()
            .unwrap()
            .iter()
            .filter(|request| request.disable_tool_calls)
            .count()
    };
    assert_eq!(handoffs(&f), 1, "two steps past the line, one attempt");
    assert_eq!(f.model.requests.lock().unwrap().len(), 4);
    assert_eq!(f.compactions(&addr), 0);

    // Past the hard line the run stops instead of sending a request that cannot fit.
    let mut f = Fixture::with_window(Some(20_000)).await;
    let addr = f.addr.clone();
    f.windows().await;
    std::fs::write(f.data.path().join("workspace/notes.txt"), "notes").unwrap();
    f.read_step("c1", 6_000);
    f.model.broken.store(true, Ordering::SeqCst);
    let prompt = KernelCommand::Prompt {
        addr: addr.clone(),
        op: f.op(),
        content: vec![ContentPart::Text {
            text: "long task".into(),
        }],
        expected_head: None,
        turn_key: None,
        plan_implement: false,
    };
    f.kernel.dispatch(prompt).await.unwrap();
    let events = f.done().await;
    let errors: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            ServerEvent::Error { code, .. } => Some(code.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(errors, ["handoff", "context_full"]);
    assert!(matches!(
        events.last(),
        Some(ServerEvent::RunState {
            phase: RunPhase::Failed,
            ..
        })
    ));
    assert_eq!(handoffs(&f), 1);
    assert_eq!(
        f.model.requests.lock().unwrap().len(),
        2,
        "no step past the hard line"
    );
    assert_eq!(f.compactions(&addr), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn workspace_rules_survive_a_compaction() {
    let mut f = Fixture::new().await;
    let root = f.data.path().join("workspace");
    let write = |rel: &str, text: &str| {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write("AGENTS.md", "root rule");
    write("sub/CLAUDE.md", "sub rule");
    write("sub/deep/AGENTS.md", "deep rule");
    write("sub/deep/notes.txt", "notes");
    let systems = |request: &ModelRequest| -> Vec<String> {
        request
            .messages
            .iter()
            .filter_map(|message| match message {
                Message::System { text } => Some(text.clone()),
                _ => None,
            })
            .collect()
    };
    let root_rule = "Workspace rules from AGENTS.md:\n\nroot rule";
    let sub_rule = "Rules for files under sub/ from sub/CLAUDE.md:\n\nsub rule";
    let deep_rule = "Rules for files under sub/deep/ from sub/deep/AGENTS.md:\n\ndeep rule";
    f.prompt("hello").await;
    let first_systems = systems(f.model.requests.lock().unwrap().last().unwrap());
    assert_eq!(first_systems.iter().filter(|s| *s == root_rule).count(), 1);
    for call in ["read-1", "read-2"] {
        f.model.steps.lock().unwrap().push_back(ModelTurn {
            tool_calls: vec![ToolCallReq {
                call_id: call.into(),
                name: "read".into(),
                args: json!({ "path": "sub/deep/notes.txt" }),
                thought: None,
            }],
            ..ModelTurn::default()
        });
    }
    f.prompt("read the notes").await;
    f.prompt("read them again").await;
    {
        let requests = f.model.requests.lock().unwrap();
        let last = requests.last().unwrap();
        assert_eq!(
            systems(last),
            first_systems,
            "a rule reached mid-path leaves the system messages unchanged"
        );
        let results: Vec<&str> = last
            .messages
            .iter()
            .filter_map(|message| match message {
                Message::ToolResult { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        let reminder = |rule: &str| format!("\n\n<system-reminder>\n{rule}\n</system-reminder>");
        assert_eq!(
            results,
            [
                format!("notes{}{}", reminder(sub_rule), reminder(deep_rule)),
                "notes".to_owned()
            ],
            "each directory rides once, on the first result that reached it"
        );
    }

    let compact = f.compact();
    f.kernel.dispatch(compact).await.unwrap();
    f.prompt("next question").await;
    let requests = f.model.requests.lock().unwrap();
    let next = requests.last().unwrap();
    assert!(!next.tools.is_empty());
    assert!(
        !next.messages.iter().any(
            |message| matches!(message, Message::User { text, .. } if text == "read the notes")
        )
    );
    let after = systems(next);
    let rules: Vec<&str> = after
        .iter()
        .map(String::as_str)
        .filter(|text| [root_rule, sub_rule, deep_rule].contains(text))
        .collect();
    assert_eq!(rules, [root_rule, sub_rule, deep_rule]);
    let first_user = next
        .messages
        .iter()
        .position(|message| matches!(message, Message::User { .. }))
        .unwrap();
    assert!(
        next.messages[..first_user]
            .iter()
            .filter(|message| matches!(message, Message::System { .. }))
            .count()
            >= 3,
        "rules lead the request after a compaction"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handoff_preserves_prefix_below_hard_line_including_plan_mode() {
    let big_notes = "a".repeat(24 * 1024);
    for mode in [PermissionMode::Ask, PermissionMode::Plan] {
        let mut f = Fixture::with_mode(Some(200_000), mode).await;
        if mode == PermissionMode::Plan {
            let workspace = f.data.path().join("workspace").canonicalize().unwrap();
            let plugin_dir = workspace.join(".vf/plugins/tool");
            std::fs::create_dir_all(&plugin_dir).unwrap();
            std::fs::write(
                plugin_dir.join("plugin.toml"),
                "id = \"fixture.tool\"\nversion = \"1\"\n[capabilities]\ntools = [\"fixture_print\"]\n\n\
                 [[cli_tool]]\nname = \"fixture_print\"\ndescription = \"Print one argument\"\n\
                 argv = [\"/usr/bin/printf\", \"<%s>\", { param = \"text\" }]\n",
            )
            .unwrap();
            f.kernel.refresh_workspace_plugins(&f.addr).await.unwrap();
            let preview =
                vf_harness::ext::reload::PluginPreview::read(&workspace, &plugin_dir).unwrap();
            let trust = KernelCommand::Action {
                addr: f.addr.clone(),
                op: f.op(),
                instance: "host".into(),
                view_revision: f.kernel.view_revision(&f.addr).unwrap(),
                action_id: "trust_plugin".into(),
                input: json!({
                    "plugin_id": "fixture.tool",
                    "content_hash": preview.content_hash,
                }),
            };
            f.kernel.dispatch(trust).await.unwrap();
        }
        f.windows().await;
        f.set_cap(5_000).await;
        std::fs::write(f.data.path().join("workspace/notes.txt"), &big_notes).unwrap();
        f.read_step("c1", 4_000);
        f.prompt("prefix alignment task").await;

        let snap = f.kernel.snapshot(&f.addr).unwrap();
        let tool_result_id = snap
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::ToolResult)
            .unwrap()
            .id;
        f.kernel
            .probe_context(
                &f.addr,
                ContextProbeQuery {
                    head: Some(tool_result_id),
                    handoff: false,
                },
            )
            .await
            .unwrap();

        let requests = f.model.requests.lock().unwrap();
        assert_eq!(requests.len(), 3, "step, handoff, step after handoff");
        let step_req = &requests[0];
        let handoff_req = &requests[1];
        assert!(!step_req.tools.is_empty());
        if mode == PermissionMode::Plan {
            assert!(
                step_req.tools.iter().any(|t| t.name == "fixture_print"),
                "plan mode step request keeps wider plugin tool via request_view"
            );
        }
        assert_eq!(handoff_req.tools, step_req.tools);
        assert!(handoff_req.disable_tool_calls);
        assert!(handoff_req.ephemeral_store);
        assert_eq!(handoff_req.cache_key, step_req.cache_key);

        let probed = f.model.probed.lock().unwrap();
        let step_before_compact = probed.last().unwrap();
        assert_eq!(
            &handoff_req.messages[..handoff_req.messages.len() - 1],
            step_before_compact.messages.as_slice()
        );
        let tool_output = handoff_req
            .messages
            .iter()
            .find_map(|m| match m {
                Message::ToolResult { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .unwrap();
        assert_eq!(tool_output.len(), big_notes.len());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handoff_bounds_oversized_results_at_hard_line_or_unknown_window() {
    let big_notes = "b".repeat(24 * 1024);

    // Known window with used >= hard (20_000 - 16_384 = 3_616) bounds oversized results.
    let mut f = Fixture::with_window(Some(20_000)).await;
    f.windows().await;
    std::fs::write(f.data.path().join("workspace/notes.txt"), &big_notes).unwrap();
    f.read_step("c1", 4_500);
    f.prompt("hard line task").await;
    {
        let requests = f.model.requests.lock().unwrap();
        let handoff_req = requests.iter().find(|r| r.disable_tool_calls).unwrap();
        let tool_output = handoff_req
            .messages
            .iter()
            .find_map(|m| match m {
                Message::ToolResult { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .unwrap();
        assert!(tool_output.len() <= RESULT_BYTES + 200, "{}", tool_output.len());
        assert!(tool_output.contains("are left out here"));
    }

    // Unknown window also bounds oversized results as a safety fallback.
    let mut f = Fixture::with_window(None).await;
    f.set_cap(5_000).await;
    std::fs::write(f.data.path().join("workspace/notes.txt"), &big_notes).unwrap();
    f.read_step("c1", 4_000);
    f.prompt("unknown window task").await;
    {
        let requests = f.model.requests.lock().unwrap();
        let handoff_req = requests.iter().find(|r| r.disable_tool_calls).unwrap();
        let tool_output = handoff_req
            .messages
            .iter()
            .find_map(|m| match m {
                Message::ToolResult { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .unwrap();
        assert!(tool_output.len() <= RESULT_BYTES + 200, "{}", tool_output.len());
        assert!(tool_output.contains("are left out here"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_context_handoff_matches_prefix_and_tools() {
    let big_notes = "c".repeat(24 * 1024);
    let mut f = Fixture::with_window(Some(200_000)).await;
    f.windows().await;
    std::fs::write(f.data.path().join("workspace/notes.txt"), &big_notes).unwrap();
    f.read_step("c1", 1_000);
    f.prompt("probe task").await;

    f.kernel
        .probe_context(
            &f.addr,
            ContextProbeQuery {
                head: None,
                handoff: false,
            },
        )
        .await
        .unwrap();
    f.kernel
        .probe_context(
            &f.addr,
            ContextProbeQuery {
                head: None,
                handoff: true,
            },
        )
        .await
        .unwrap();

    let probed = f.model.probed.lock().unwrap();
    assert_eq!(probed.len(), 2);
    let normal = &probed[0];
    let handoff = &probed[1];
    assert!(!normal.tools.is_empty());
    assert_eq!(handoff.tools, normal.tools);
    assert!(handoff.disable_tool_calls);
    assert!(handoff.ephemeral_store);
    assert_eq!(
        &handoff.messages[..handoff.messages.len() - 1],
        normal.messages.as_slice()
    );
    let tool_output = handoff
        .messages
        .iter()
        .find_map(|m| match m {
            Message::ToolResult { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .unwrap();
    assert_eq!(tool_output.len(), big_notes.len());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tree_summarize_abandoned_reuses_abandoned_branch_prefix() {
    let mut f = Fixture::with_window(Some(200_000)).await;
    f.windows().await;
    f.prompt("turn one prompt").await;
    let turn1_tip = f.kernel.snapshot(&f.addr).unwrap().head.unwrap();
    f.prompt("turn two abandoned root").await;
    f.prompt("turn three leaf").await;
    let turn3_tip = f.kernel.snapshot(&f.addr).unwrap().head;

    f.kernel
        .probe_context(
            &f.addr,
            ContextProbeQuery {
                head: turn3_tip,
                handoff: false,
            },
        )
        .await
        .unwrap();
    let expected = f.model.probed.lock().unwrap().last().unwrap().clone();

    let nav = f
        .kernel
        .navigate_tree(
            &f.addr.session,
            None,
            TreeNavigateRequest {
                target_node_id: turn1_tip,
                mode: TreeNavigateMode::RewindInPlace,
                placement: TreeNavigatePlacement::After,
                branch_name: None,
                expected_rev: None,
                restore_files: false,
                summarize_abandoned: true,
                summary_focus: None,
            },
        )
        .await
        .unwrap();
    assert!(nav.nav.summary_run_id.is_some());
    f.done().await;

    let requests = f.model.requests.lock().unwrap();
    let summary_req = requests.last().unwrap();
    assert!(!expected.tools.is_empty());
    assert_eq!(summary_req.tools, expected.tools);
    assert!(summary_req.disable_tool_calls);
    assert!(summary_req.ephemeral_store);
    assert_eq!(summary_req.cache_key, expected.cache_key);
    assert_eq!(
        &summary_req.messages[..summary_req.messages.len() - 1],
        expected.messages.as_slice()
    );
    let Some(Message::User { text, .. }) = summary_req.messages.last() else {
        panic!("branch summary instruction comes last");
    };
    assert!(text.contains("turn two abandoned root"), "{text}");
    assert!(text.contains("2 abandoned turns"), "{text}");
}

fn cache_prefix(request: &ModelRequest) -> (Vec<String>, Vec<u8>) {
    let system = request.messages.iter().take_while(|message| matches!(message, Message::System { .. }))
        .filter_map(|message| match message {
            Message::System { text } => Some(text.clone()),
            _ => None,
        }).collect();
    let tools: Vec<_> = request.tools.iter().map(|tool| (&tool.name, &tool.description, &tool.parameters, tool.class)).collect();
    (system, serde_json::to_vec(&tools).unwrap())
}

#[tokio::test]
async fn branch_summary_btw_probe_and_handoff_share_the_run_prefix() {
    let mut f = Fixture::with_window(Some(200_000)).await;
    f.prompt("first turn").await;
    let first = f.kernel.snapshot(&f.addr).unwrap().head.unwrap();
    f.prompt("second turn").await;
    f.kernel.probe_context(&f.addr, ContextProbeQuery::default()).await.unwrap();
    let side = f.kernel.prepare_btw(&f.addr, &vf_harness_proto::events::BtwRequest {
        question: "one detail".into(), head: None,
    }).unwrap();
    f.kernel.run_btw(side, &|_| {}).await.unwrap();
    let compact = f.compact();
    f.kernel.dispatch(compact).await.unwrap();
    let nav = f.kernel.navigate_tree(&f.addr.session, Some(&f.addr.branch), TreeNavigateRequest {
        target_node_id: first, mode: TreeNavigateMode::RewindInPlace,
        placement: TreeNavigatePlacement::After, branch_name: None, expected_rev: None,
        restore_files: false, summarize_abandoned: true, summary_focus: None,
    }).await.unwrap();
    let run = nav.nav.summary_run_id.unwrap();
    loop {
        let event = f.events.next().await.unwrap();
        if event.run == Some(run) && matches!(event.ev, ServerEvent::RunState { phase: RunPhase::Done | RunPhase::Failed, .. }) {
            assert!(matches!(event.ev, ServerEvent::RunState { phase: RunPhase::Done, .. }));
            break;
        }
    }
    let requests = f.model.requests.lock().unwrap();
    assert_eq!(requests.len(), 5);
    let prefix = cache_prefix(&requests[0]);
    assert!(!prefix.0.is_empty());
    assert!(requests.iter().all(|request| cache_prefix(request) == prefix));
    assert_eq!(cache_prefix(&f.model.probed.lock().unwrap()[0]), prefix);
}

#[tokio::test]
async fn readonly_team_handoff_and_side_paths_use_the_confined_plugin_prefix() {
    let mut f = Fixture::with_window(Some(200_000)).await;
    f.windows().await;
    f.set_cap(5_000).await;
    let workspace = f.data.path().join("workspace").canonicalize().unwrap();
    let plugin = workspace.join(".vf/plugins/tool");
    std::fs::create_dir_all(&plugin).unwrap();
    std::fs::write(plugin.join("plugin.toml"), r#"
id = "fixture.tool"
version = "1"
[capabilities]
tools = ["fixture_print"]
[[cli_tool]]
name = "fixture_print"
description = "Print one argument"
argv = ["/usr/bin/printf", "<%s>", { param = "text" }]
"#).unwrap();
    f.kernel.refresh_workspace_plugins(&f.addr).await.unwrap();
    let preview = vf_harness::ext::reload::PluginPreview::read(&workspace, &plugin).unwrap();
    let trust = KernelCommand::Action {
        addr: f.addr.clone(), op: f.op(), instance: "host".into(),
        view_revision: f.kernel.view_revision(&f.addr).unwrap(), action_id: "trust_plugin".into(),
        input: json!({"plugin_id":"fixture.tool", "content_hash":preview.content_hash}),
    };
    f.kernel.dispatch(trust).await.unwrap();
    f.kernel.probe_context(&f.addr, ContextProbeQuery::default()).await.unwrap();
    assert!(f.model.probed.lock().unwrap()[0].tools.iter().any(|tool| tool.name == "fixture_print"));

    std::fs::write(workspace.join("notes.txt"), "a".repeat(24 * 1024)).unwrap();
    f.read_step("large-read", 4_000);
    let make = KernelCommand::CreateTeam {
        op: f.op(), workspace: workspace.to_string_lossy().into_owned(),
        preset: vf_harness_proto::events::TeamPreset::ReadOnly,
        brief: "Summarize the notes".into(), selection: None, session_uid: Some(f.addr.session.clone()),
    };
    f.kernel.dispatch(make).await.unwrap();
    loop {
        if let ServerEvent::RunState { phase: RunPhase::Done | RunPhase::Failed, .. } = f.events.next().await.unwrap().ev {
            break;
        }
    }
    let view = f.kernel.snapshot(&f.addr).unwrap();
    let anchor = view.nodes.iter().find(|node| node.kind == NodeKind::ToolResult).unwrap().id;
    f.kernel.probe_context(&f.addr, ContextProbeQuery { head: Some(anchor), handoff: false }).await.unwrap();
    let side = f.kernel.prepare_btw(&f.addr, &vf_harness_proto::events::BtwRequest {
        question: "one note".into(), head: Some(anchor),
    }).unwrap();
    f.kernel.run_btw(side, &|_| {}).await.unwrap();
    let requests = f.model.requests.lock().unwrap();
    let first = &requests[0];
    let handoff = &requests[1];
    assert!(handoff.disable_tool_calls);
    assert!(!first.tools.iter().any(|tool| tool.name == "fixture_print"));
    let prefix = cache_prefix(first);
    assert_eq!(cache_prefix(handoff), prefix);
    assert_eq!(cache_prefix(requests.last().unwrap()), prefix);
    assert_eq!(cache_prefix(f.model.probed.lock().unwrap().last().unwrap()), prefix);
}
