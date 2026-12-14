//! Runs in overlapping workspaces share one writer at a time, across processes.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::{Notify, watch};
use vf_harness::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use vf_harness::ext::{
    BoxFuture, Contribution, GuardInput, Item, Origin, Registry, Tool, ToolCtx, ToolDecision,
    ToolGuard, ToolOutput, ToolSpec,
};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel, db};
use vf_harness_proto::events::{
    ApprovalDecision, ContentPart, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::tree::{ExecClass, OpId, SessionAddr};

const WAIT: Duration = Duration::from_secs(10);

/// Shell-class tool `gate` and read-class tool `peek`. A held `gate` call waits for its release.
struct Tools {
    gate: ToolSpec,
    peek: ToolSpec,
    log: watch::Sender<Vec<String>>,
    held: Mutex<HashSet<String>>,
    releases: Mutex<Vec<(String, Arc<Notify>)>>,
}

impl Tools {
    fn new() -> Arc<Self> {
        let spec = |name: &str, class| ToolSpec {
            name: name.into(),
            description: format!("fixture {name}"),
            parameters: json!({"type": "object"}),
            class,
        };
        Arc::new(Self {
            gate: spec("gate", ExecClass::Shell),
            peek: spec("peek", ExecClass::Read),
            log: watch::Sender::new(Vec::new()),
            held: Mutex::default(),
            releases: Mutex::default(),
        })
    }

    fn release_of(&self, id: &str) -> Arc<Notify> {
        let mut releases = self.releases.lock().unwrap();
        if let Some((_, notify)) = releases.iter().find(|(key, _)| key == id) {
            return notify.clone();
        }
        let notify = Arc::new(Notify::new());
        releases.push((id.to_owned(), notify.clone()));
        notify
    }

    /// Makes `gate` calls with these IDs wait for `release`.
    fn hold(&self, ids: &[&str]) {
        let mut held = self.held.lock().unwrap();
        held.extend(ids.iter().map(|id| (*id).to_owned()));
    }

    fn release(&self, id: &str) {
        self.release_of(id).notify_one();
    }

    fn record(&self, line: String) {
        self.log.send_modify(|log| log.push(line));
    }

    fn logged(&self, line: &str) -> bool {
        self.log.borrow().iter().any(|entry| entry == line)
    }

    async fn wait_logged(&self, line: &str) {
        let mut log = self.log.subscribe();
        tokio::time::timeout(
            WAIT,
            log.wait_for(|log| log.iter().any(|entry| entry == line)),
        )
        .await
        .unwrap_or_else(|_| panic!("{line} was never logged: {:?}", self.log.borrow()))
        .unwrap();
    }
}

struct Fixture(Arc<Tools>, bool);

impl Tool for Fixture {
    fn spec(&self) -> &ToolSpec {
        if self.1 { &self.0.gate } else { &self.0.peek }
    }

    fn call<'a>(&'a self, args: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let id = args["id"].as_str().unwrap_or_default().to_owned();
            let tools = &self.0;
            tools.record(format!("start {id}"));
            if self.1 && tools.held.lock().unwrap().contains(&id) {
                tools.release_of(&id).notified().await;
            }
            tools.record(format!("end {id}"));
            ToolOutput::ok(format!("ran {id}"))
        })
    }
}

/// A user text `gate a b` asks for one `gate` call per ID and `peek a` for `peek` calls.
struct Script;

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
            let mut turn = ModelTurn::default();
            match request.messages.last() {
                Some(Message::User { text, .. })
                    if text.starts_with("gate ") || text.starts_with("peek ") =>
                {
                    let mut words = text.split(' ');
                    let tool = words.next().unwrap_or_default().to_owned();
                    turn.tool_calls = words
                        .map(|id| ToolCallReq {
                            call_id: format!("{tool}-{id}"),
                            name: tool.clone(),
                            args: json!({"id": id}),
                            thought: None,
                        })
                        .collect();
                }
                _ => turn.text = "done".into(),
            }
            Ok(turn)
        })
    }
}

/// Asks a person about IDs that start with `ask`, allows the rest and logs each vote. A vote comes
/// right before a call waits for the lease.
struct Allow(Arc<Tools>);

impl ToolGuard for Allow {
    fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
        let id = input.args["id"].as_str().unwrap_or_default();
        self.0.record(format!("vote {id}"));
        Ok(if id.starts_with("ask") {
            ToolDecision::AskHuman
        } else {
            ToolDecision::Allow
        })
    }
}

/// Spawns one subtask after the first tool batch of the root run.
struct Delegate {
    readies: Mutex<[usize; 2]>,
    subtask: String,
}

impl LoopDriver for Delegate {
    fn decide<'a>(&'a self, input: &'a DriverInput) -> BoxFuture<'a, Result<Directive, String>> {
        Box::pin(async move {
            Ok(match input.phase {
                DriverPhase::Ready => {
                    let visit = {
                        let mut readies = self.readies.lock().unwrap();
                        readies[usize::from(input.depth.min(1))] += 1;
                        readies[usize::from(input.depth.min(1))]
                    };
                    if input.depth == 0 && visit == 2 {
                        Directive::SpawnSubtask {
                            prompt: self.subtask.clone(),
                        }
                    } else {
                        Directive::CallModel {}
                    }
                }
                DriverPhase::ToolsPending => Directive::RunTools {},
                DriverPhase::ModelComplete => Directive::Finish {},
            })
        })
    }
}

fn item(item: Item) -> Contribution {
    Contribution {
        origin: Origin::UserGlobal,
        plugin_id: "fixture".into(),
        order: 0,
        item,
    }
}

fn start(data: &Path, tools: &Arc<Tools>, driver: Option<Arc<Delegate>>) -> SessionKernel {
    let mut items = vec![
        item(Item::Guard(Arc::new(Allow(tools.clone())))),
        item(Item::Tool(Arc::new(Fixture(tools.clone(), true)))),
        item(Item::Tool(Arc::new(Fixture(tools.clone(), false)))),
    ];
    items.extend(driver.map(|driver| item(Item::Driver(driver))));
    SessionKernel::start(KernelConfig {
        data_dir: data.join("data"),
        model: Arc::new(Script),
        registry: Arc::new(Registry::new(items)),
        streams: None,
        log_poll: None,
    })
    .unwrap()
}

struct Session {
    kernel: SessionKernel,
    addr: SessionAddr,
    events: EventStream,
    turns: usize,
}

impl Session {
    async fn open(kernel: &SessionKernel, root: PathBuf) -> Self {
        std::fs::create_dir_all(&root).unwrap();
        let addr = kernel.open(root, HostInjection::default()).await.unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        Self {
            kernel: kernel.clone(),
            addr,
            events,
            turns: 0,
        }
    }

    async fn prompt(&mut self, text: &str) {
        self.turns += 1;
        self.kernel
            .dispatch(KernelCommand::Prompt {
                addr: self.addr.clone(),
                op: OpId(format!("turn-{}", self.turns)),
                content: vec![ContentPart::Text { text: text.into() }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
    }

    /// Waits until the run parks on an approval and allows it.
    async fn approve(&mut self) {
        tokio::time::timeout(WAIT, async {
            loop {
                let event = self.events.next().await.expect("event stream closed");
                if let ServerEvent::RunState {
                    phase: RunPhase::Parked,
                    ..
                } = event.ev
                {
                    return;
                }
            }
        })
        .await
        .expect("run did not park");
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

    /// The phase that ends the current run.
    async fn ended(&mut self) -> RunPhase {
        tokio::time::timeout(WAIT, async {
            loop {
                let event = self.events.next().await.expect("event stream closed");
                if let ServerEvent::RunState { phase, .. } = event.ev
                    && !matches!(phase, RunPhase::Running | RunPhase::Parked)
                {
                    return phase;
                }
            }
        })
        .await
        .expect("run did not end")
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nested_roots_serialize_writable_batches() {
    let data = tempfile::tempdir().unwrap();
    let base = data.path().canonicalize().unwrap();
    let outer = base.join("outer");
    let tools = Tools::new();
    tools.hold(&["a1", "s1", "a3", "n2"]);
    // Two kernels on one data directory act as two harness processes.
    let first = start(data.path(), &tools, None);
    let second = start(data.path(), &tools, None);
    let mut writer = Session::open(&first, outer.clone()).await;
    let mut nested = Session::open(&second, outer.join("inner")).await;
    let mut reader = Session::open(&second, outer.join("inner")).await;
    let mut sibling = Session::open(&second, base.join("sibling")).await;

    writer.prompt("gate a1 a2").await;
    tools.wait_logged("start a1").await;
    nested.prompt("gate n1").await;
    sibling.prompt("gate s1").await;
    // A root beside the held one writes at the same time, and a read call never waits.
    tools.wait_logged("start s1").await;
    reader.prompt("peek r1").await;
    assert_eq!(reader.ended().await, RunPhase::Done);
    assert!(tools.logged("end r1"));
    assert!(
        !tools.logged("start a2"),
        "calls of one batch write one at a time"
    );
    assert!(
        !tools.logged("start n1"),
        "a nested root waits while the batch writes"
    );

    tools.release("a1");
    assert_eq!(writer.ended().await, RunPhase::Done);
    assert_eq!(nested.ended().await, RunPhase::Done);
    tools.release("s1");
    assert_eq!(sibling.ended().await, RunPhase::Done);
    // Writes in overlapping roots never overlap in time, and a batch writes in call order.
    {
        let log = tools.log.borrow();
        let span = |id: &str| {
            let at = |line: String| log.iter().position(|entry| *entry == line).unwrap();
            (at(format!("start {id}")), at(format!("end {id}")))
        };
        let spans = [span("a1"), span("a2"), span("n1")];
        for (i, a) in spans.iter().enumerate() {
            for b in &spans[i + 1..] {
                assert!(a.1 < b.0 || b.1 < a.0, "{:?}", *log);
            }
        }
        assert!(spans[0].1 < spans[1].0);
    }

    // A cancelled waiter gives up its place and holds nothing afterwards.
    writer.prompt("gate a3").await;
    tools.wait_logged("start a3").await;
    nested.prompt("gate n2").await;
    tools.wait_logged("vote n2").await;
    // A waiting call has recorded no write intent, so it holds no file lock either.
    let intents = |addr: &SessionAddr| -> i64 {
        db::open(&data.path().join("data/harness.sqlite"))
            .unwrap()
            .query_row(
                "SELECT COUNT(*) FROM exec e JOIN run r ON r.id = e.run_id
                 JOIN session s ON s.id = r.session_id WHERE s.uid = ?1 AND e.state = 'intent'",
                [&addr.session],
                |row| row.get(0),
            )
            .unwrap()
    };
    assert_eq!(intents(&nested.addr), 0);
    second
        .dispatch(KernelCommand::Cancel {
            addr: nested.addr.clone(),
        })
        .await
        .unwrap();
    assert_eq!(nested.ended().await, RunPhase::Aborted);
    assert_eq!(intents(&nested.addr), 0);
    tools.release("a3");
    assert_eq!(writer.ended().await, RunPhase::Done);
    assert!(!tools.logged("start n2"));
    nested.prompt("gate n3").await;
    assert_eq!(nested.ended().await, RunPhase::Done);
    assert!(tools.logged("end n3"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parent_releases_its_lease_before_a_subtask_writes() {
    let data = tempfile::tempdir().unwrap();
    let tools = Tools::new();
    let driver = Arc::new(Delegate {
        readies: Mutex::default(),
        subtask: "gate child".into(),
    });
    let kernel = start(data.path(), &tools, Some(driver));
    let mut parent = Session::open(&kernel, data.path().canonicalize().unwrap().join("workspace")).await;
    parent.prompt("gate parent").await;
    assert_eq!(parent.ended().await, RunPhase::Done);
    let log: Vec<String> = tools
        .log
        .borrow()
        .iter()
        .filter(|line| !line.starts_with("vote "))
        .cloned()
        .collect();
    assert_eq!(
        log,
        ["start parent", "end parent", "start child", "end child"]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_batch_waiting_for_approval_lets_an_overlapping_run_write() {
    let data = tempfile::tempdir().unwrap();
    let outer = data.path().canonicalize().unwrap().join("outer");
    let tools = Tools::new();
    tools.hold(&["a1"]);
    let first = start(data.path(), &tools, None);
    let second = start(data.path(), &tools, None);
    let mut writer = Session::open(&first, outer.clone()).await;
    let mut nested = Session::open(&second, outer.join("inner")).await;

    // `a1` writes under the lease while `ask1` of the same batch waits for a person.
    writer.prompt("gate a1 ask1").await;
    tools.wait_logged("start a1").await;
    tools.wait_logged("vote ask1").await;
    tools.release("a1");
    tools.wait_logged("end a1").await;
    // The batch has stopped at an approval, so it holds no lease and a nested root writes.
    nested.prompt("gate n1").await;
    assert_eq!(nested.ended().await, RunPhase::Done);
    assert!(!tools.logged("start ask1"));
    writer.approve().await;
    assert_eq!(writer.ended().await, RunPhase::Done);
    let log = tools.log.borrow().clone();
    let at = |line: &str| log.iter().position(|entry| entry == line).unwrap();
    assert!(at("end a1") < at("start n1"));
    assert!(at("end n1") < at("start ask1"));
    assert!(at("start ask1") < at("end ask1"));
}
