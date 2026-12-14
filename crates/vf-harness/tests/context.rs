//! Context lines in the path snapshot: model windows, saved limits and branch settings.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Notify;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::context::LimitSource;
use vf_harness::kernel::handoff::SECTIONS;
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelCatalog, ModelError, ModelRequest, ModelTurn, ModelWindows, Usage,
};
use vf_harness::kernel::{
    CONTEXT_KEY, ContextView, Cursor, EventStream, HostInjection, KernelConfig, SessionKernel,
};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{OpId, SessionAddr};

/// `fixture-a` reports a 200,000 token window and `fixture-b` reports none.
struct Windows {
    catalog: ModelCatalog,
    hold: Notify,
    /// Tells that a held request waits.
    held: Notify,
}

impl Model for Windows {
    fn family(&self) -> &str {
        "fixture"
    }

    fn catalog(&self) -> Option<&ModelCatalog> {
        Some(&self.catalog)
    }

    fn model_windows(&self) -> BoxFuture<'_, Option<ModelWindows>> {
        Box::pin(async {
            Some(ModelWindows::from([
                ("fixture-a".to_owned(), Some(200_000)),
                ("fixture-b".to_owned(), None),
            ]))
        })
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let last = match request.messages.last() {
                Some(Message::User { text, .. }) => text.as_str(),
                _ => "",
            };
            if last.contains("## Do not redo") {
                let text = SECTIONS
                    .iter()
                    .map(|title| format!("## {title}\nNone\n"))
                    .collect();
                return Ok(ModelTurn {
                    text,
                    usage: Usage {
                        input: Some(500),
                        output: Some(100),
                        ..Usage::default()
                    },
                    ..ModelTurn::default()
                });
            }
            if last == "hold" {
                self.held.notify_one();
                self.hold.notified().await;
            }
            let (input, output) = if last == "large" {
                (80_000, 4_000)
            } else {
                (1_000, 200)
            };
            Ok(ModelTurn {
                text: "answer".into(),
                usage: Usage {
                    input: Some(input),
                    output: Some(output),
                    ..Usage::default()
                },
                ..ModelTurn::default()
            })
        })
    }
}

struct Fixture {
    data: tempfile::TempDir,
    model: Arc<Windows>,
    kernel: SessionKernel,
    addr: SessionAddr,
    events: EventStream,
    ops: usize,
}

impl Fixture {
    async fn new() -> Self {
        let data = tempfile::tempdir().unwrap();
        let catalog =
            ModelCatalog::new(vec!["fixture-a".into(), "fixture-b".into()], |_| Vec::new())
                .unwrap();
        let model = Arc::new(Windows {
            catalog,
            hold: Notify::new(),
            held: Notify::new(),
        });
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().to_path_buf(),
            model: model.clone(),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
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

    fn context(&self, addr: &SessionAddr) -> ContextView {
        self.kernel.snapshot(addr).unwrap().context.unwrap()
    }

    /// Waits until the background query has published the windows.
    async fn windows(&self) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while self.context(&self.addr).window.is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("model windows were never published");
    }

    async fn configure(&mut self, value: Value) -> Result<(), &'static str> {
        let command = KernelCommand::SetConfig {
            addr: self.addr.clone(),
            op: self.op(),
            key: CONTEXT_KEY.into(),
            value,
        };
        self.kernel
            .dispatch(command)
            .await
            .map(drop)
            .map_err(|err| err.code())
    }

    fn save_user_limits(&self, limits: Value) {
        std::fs::write(
            self.data.path().join("context-limits.json"),
            limits.to_string(),
        )
        .unwrap();
    }

    async fn select(&mut self, model: &str) {
        let command = KernelCommand::SelectModel {
            addr: self.addr.clone(),
            op: self.op(),
            expected_head: self.kernel.snapshot(&self.addr).unwrap().head,
            model: model.into(),
            effort: None,
        };
        self.kernel.dispatch(command).await.unwrap();
    }

    async fn prompt(&mut self, text: &str) {
        self.start(text).await;
        self.done().await;
    }

    async fn start(&mut self, text: &str) {
        let command = KernelCommand::Prompt {
            addr: self.addr.clone(),
            op: self.op(),
            content: vec![ContentPart::Text { text: text.into() }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        };
        self.kernel.dispatch(command).await.unwrap();
    }

    /// Runs until the current run finishes and returns the latest `UsageUpdated.used` seen.
    async fn done(&mut self) -> Option<u64> {
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut latest_used = None;
            loop {
                let event = self.events.next().await.expect("event stream closed");
                match event.ev {
                    ServerEvent::UsageUpdated { used, .. } => latest_used = Some(used),
                    ServerEvent::RunState {
                        phase: RunPhase::Done,
                        ..
                    } => return latest_used,
                    _ => {}
                }
            }
        })
        .await
        .unwrap()
    }
}

/// `(soft, hard, effective, source)` of a view.
fn lines(view: &ContextView) -> (Option<u64>, Option<u64>, Option<u64>, LimitSource) {
    (
        view.lines.soft,
        view.lines.hard,
        view.lines.effective,
        view.policy.source,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn thresholds_follow_branch_and_model() {
    let mut f = Fixture::new().await;
    let addr = f.addr.clone();
    f.windows().await;
    // The default soft line is 60% of the window and the hard line keeps the reserve free.
    let view = f.context(&addr);
    assert_eq!(view.model, "fixture-a");
    assert_eq!(view.window, Some(200_000));
    assert_eq!(view.used, Some(0), "empty branch estimates zero bytes");
    assert_eq!(
        lines(&view),
        (
            Some(120_000),
            Some(183_616),
            Some(120_000),
            LimitSource::Default
        )
    );

    // Limits a person saved for this model apply on every branch.
    f.save_user_limits(json!({"fixture-a": {"cap": 48_000}, "fixture-b": {"ratio": 90}}));
    assert_eq!(
        lines(&f.context(&addr)),
        (Some(48_000), Some(183_616), Some(48_000), LimitSource::User)
    );

    f.prompt("first question").await;
    let before = f.kernel.snapshot(&addr).unwrap();
    let reported = before.usage.as_ref().unwrap().used;
    assert_eq!(before.context.unwrap().used, Some(reported));

    // A branch setting overrides field by field, and the next one keeps the fields it omits.
    for bad in [
        json!({"ratio": 0}),
        json!({"cap": 0}),
        json!({"ceiling": 1}),
    ] {
        assert_eq!(f.configure(bad).await, Err("invalid"));
    }
    f.configure(json!({"ratio": 50})).await.unwrap();
    f.configure(json!({"cap": 150_000})).await.unwrap();
    let view = f.context(&addr);
    assert_eq!(
        lines(&view),
        (
            Some(100_000),
            Some(183_616),
            Some(100_000),
            LimitSource::Branch
        )
    );
    assert_eq!((view.policy.cap, view.policy.ratio), (Some(150_000), 50));
    // The two settings reached no model yet, so their text counts on top of the report.
    let unsent = 2 * CONTEXT_KEY.len() as u64;
    assert_eq!(view.used, Some(reported + unsent.div_ceil(4)));

    // A fork before the settings keeps the saved limits only.
    let fork = KernelCommand::Fork {
        addr: addr.clone(),
        op: f.op(),
        at: before.head.unwrap(),
        name: "earlier".into(),
    };
    let branch = f.kernel.dispatch(fork).await.unwrap().branch.unwrap();
    let forked = SessionAddr {
        session: addr.session.clone(),
        branch,
    };
    assert_eq!(
        lines(&f.context(&forked)),
        (Some(48_000), Some(183_616), Some(48_000), LimitSource::User)
    );

    // Without a window only an absolute cap gives a line, and nothing guesses a hard line.
    f.select("fixture-b").await;
    let view = f.context(&addr);
    assert_eq!((view.model.as_str(), view.window), ("fixture-b", None));
    assert_eq!(
        lines(&view),
        (Some(150_000), None, Some(150_000), LimitSource::Branch)
    );
    assert_eq!(
        view.policy.ratio, 50,
        "the branch ratio wins over the saved 90"
    );

    // A broken saved file never breaks the snapshot. The view says why and leaves the file out.
    for broken in [
        r#"{"fixture-b": {"ratio": 500}}"#,
        "{not json",
        r#"{"fixture-b": {"cap": "secret"}}"#,
    ] {
        std::fs::write(f.data.path().join("context-limits.json"), broken).unwrap();
        let view = f.context(&addr);
        let error = view
            .limits_error
            .clone()
            .expect("the view reports the broken file");
        assert!(error.starts_with("context-limits.json: "), "{error}");
        assert!(!error.contains("secret"), "{error}");
        assert_eq!(
            (view.policy.cap, view.policy.ratio, view.policy.reserve),
            (Some(150_000), 50, 16_384)
        );
        assert_eq!(view.lines.soft, Some(150_000));
    }
    f.save_user_limits(json!({"fixture-b": {"reserve": 4_000}}));
    let view = f.context(&addr);
    assert_eq!(view.limits_error, None);
    assert_eq!(view.policy.reserve, 4_000, "the saved limits apply again");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_running_branch_takes_new_limits_when_its_run_ends() {
    let mut f = Fixture::new().await;
    let addr = f.addr.clone();
    f.configure(json!({"cap": 90_000})).await.unwrap();
    f.start("hold").await;
    // The run takes limits at its next safe step, so they are set while its model step works.
    f.model.held.notified().await;
    // Changes while the run works wait. The later one wins field by field.
    f.configure(json!({"ratio": 40})).await.unwrap();
    f.configure(json!({"ratio": 30, "reserve": 8_000}))
        .await
        .unwrap();
    let running = f.kernel.snapshot(&addr).unwrap();
    let view = running.context.unwrap();
    assert_eq!((view.policy.cap, view.policy.ratio), (Some(90_000), 60));
    assert_eq!(
        view.pending,
        Some(serde_json::from_value(json!({"ratio": 30, "reserve": 8_000})).unwrap())
    );
    // A model change still needs an idle branch.
    let select = KernelCommand::SelectModel {
        addr: addr.clone(),
        op: f.op(),
        expected_head: running.head,
        model: "fixture-b".into(),
        effort: None,
    };
    assert_eq!(f.kernel.dispatch(select).await.unwrap_err().code(), "busy");

    f.model.hold.notify_one();
    f.done().await;
    let idle = f.kernel.snapshot(&addr).unwrap();
    let view = idle.context.unwrap();
    assert_eq!(view.pending, None);
    assert_eq!(
        (view.policy.cap, view.policy.ratio, view.policy.reserve),
        (Some(90_000), 30, 8_000)
    );
    let last = idle.nodes.last().unwrap();
    assert_eq!(last.meta.as_ref().unwrap()["source"], CONTEXT_KEY);
    assert_eq!(idle.head, Some(last.id));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_used_resets_after_handoff_and_matches_live_usage() {
    let mut f = Fixture::new().await;
    let addr = f.addr.clone();

    // A fresh branch with no run steps estimates from node bytes on the path.
    assert_eq!(f.context(&addr).used, Some(0));
    f.configure(json!({"cap": 100_000})).await.unwrap();
    assert_eq!(
        f.context(&addr).used,
        Some((CONTEXT_KEY.len() as u64).div_ceil(4))
    );

    // After a model step finishes, the snapshot count matches the live UsageUpdated event.
    f.start("large").await;
    let live_used = f.done().await.expect("step reports usage");
    assert_eq!(live_used, 84_000);
    let before = f.kernel.snapshot(&addr).unwrap();
    assert_eq!(before.context.as_ref().unwrap().used, Some(live_used));

    // A handoff resets the snapshot count to the path estimate starting at the checkpoint.
    let compact = KernelCommand::Compact {
        addr: addr.clone(),
        op: f.op(),
    };
    f.kernel.dispatch(compact).await.unwrap();
    let after = f.kernel.snapshot(&addr).unwrap();
    let note_bytes = after.nodes.last().unwrap().body.len() as u64;
    let after_used = after.context.as_ref().unwrap().used.unwrap();
    assert_eq!(after_used, note_bytes.div_ceil(4));
    assert!(
        after_used < live_used / 10,
        "expected handoff count {after_used} to be far below {live_used}"
    );

    // Text appended after the checkpoint adds to the path byte estimate.
    f.configure(json!({"ratio": 50})).await.unwrap();
    assert_eq!(
        f.context(&addr).used,
        Some((note_bytes + CONTEXT_KEY.len() as u64).div_ceil(4))
    );

    // A new step after the checkpoint drives live UsageUpdated and matches the snapshot again.
    f.start("next").await;
    let next_live = f.done().await.expect("follow-up step reports usage");
    assert_eq!(next_live, 1_200);
    assert_eq!(f.context(&addr).used, Some(next_live));
}
