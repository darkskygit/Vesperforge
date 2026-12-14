//! Approvals a person gives for the rest of a session skip only the question. They never reach
//! another session and never widen the sandbox.

use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use vf_harness::builtin::guard::{CoreGuard, PermissionMode};
use vf_harness::builtin::tools::core_tools_with_sandbox_policy;
use vf_harness::ext::{BoxFuture, Contribution, Item, Origin, Registry};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{
    Cursor, EventStream, HostInjection, KernelConfig, KernelError, SessionKernel,
};
use vf_harness::sandbox::SandboxPolicy;
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, KernelCommand, RunPhase, ServerEvent,
    SessionRuleKind, SessionRuleView,
};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

/// Runs `run <command>` as one `bash` call and answers a tool result with `done`.
struct Shell;

impl Model for Shell {
    fn family(&self) -> &str {
        "shell"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let mut turn = ModelTurn::default();
            match req.messages.last() {
                Some(Message::User { text, .. }) if text.starts_with("run ") => {
                    turn.tool_calls = vec![ToolCallReq {
                        call_id: "call".into(),
                        name: "bash".into(),
                        args: json!({ "command": &text[4..], "timeout_ms": 10000 }),
                        thought: None,
                    }];
                }
                _ => turn.text = "done".into(),
            }
            Ok(turn)
        })
    }
}

/// What one prompt led to: the approval it asked for, if any, or the end of its run.
enum Step {
    Asked(ApprovalId),
    Done,
}

async fn next_step(events: &mut EventStream) -> Step {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = events.next().await.expect("event stream closed");
            match env.ev {
                ServerEvent::ApprovalRequested { approval, .. } => return Step::Asked(approval),
                ServerEvent::RunState {
                    phase: RunPhase::Done | RunPhase::Failed | RunPhase::Aborted,
                    ..
                } => return Step::Done,
                _ => {}
            }
        }
    })
    .await
    .expect("the run neither asked nor ended")
}

struct Session {
    addr: SessionAddr,
    events: EventStream,
    ops: usize,
}

impl Session {
    async fn open(kernel: &SessionKernel, workspace: &std::path::Path) -> Self {
        let addr = kernel
            .open(workspace.to_path_buf(), HostInjection::default())
            .await
            .unwrap();
        let events = kernel.subscribe(&addr, Cursor::Live).unwrap();
        Self {
            addr,
            events,
            ops: 0,
        }
    }

    async fn run(&mut self, kernel: &SessionKernel, command: &str) -> Step {
        self.ops += 1;
        kernel
            .dispatch(KernelCommand::Prompt {
                addr: self.addr.clone(),
                op: OpId(format!("op-{}", self.ops)),
                content: vec![ContentPart::Text {
                    text: format!("run {command}"),
                }],
                expected_head: None,
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        next_step(&mut self.events).await
    }

    fn last_result(&self, kernel: &SessionKernel) -> (String, bool) {
        let nodes = kernel.snapshot(&self.addr).unwrap().nodes;
        let result = nodes
            .iter()
            .rev()
            .find(|node| node.kind == NodeKind::ToolResult)
            .unwrap();
        let error = result
            .meta
            .as_ref()
            .and_then(|meta| meta["is_error"].as_bool())
            .unwrap_or(false);
        (result.body.clone(), error)
    }
}

fn resolve(approval: &ApprovalId, decision: ApprovalDecision) -> KernelCommand {
    KernelCommand::Resolve {
        approval: approval.clone(),
        decision,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_session_approval_skips_the_question_but_never_the_read_only_sandbox() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    let mut contributions: Vec<Contribution> =
        core_tools_with_sandbox_policy(Some(SandboxPolicy::read_only()))
            .into_iter()
            .map(|tool| Contribution {
                origin: Origin::Core,
                plugin_id: "core".to_owned(),
                order: 0,
                item: Item::Tool(tool),
            })
            .collect();
    contributions.push(Contribution {
        origin: Origin::Core,
        plugin_id: "core.guard".to_owned(),
        order: 0,
        item: Item::Guard(Arc::new(CoreGuard {
            mode: PermissionMode::Ask,
        })),
    });
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(Shell),
        registry: Arc::new(Registry::new(contributions)),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let blocked = workspace.join("blocked.txt");
    let mut session = Session::open(&kernel, &workspace).await;

    let Step::Asked(first) = session.run(&kernel, "touch blocked.txt").await else {
        panic!("the first call asks");
    };
    let touch_rule = SessionRuleView {
        id: "command:touch blocked.txt".to_owned(),
        kind: SessionRuleKind::Command,
        label: "touch blocked.txt".to_owned(),
    };
    let pending = kernel.snapshot(&session.addr).unwrap();
    assert_eq!(pending.approvals[0].session_rule, Some(touch_rule.clone()));
    assert!(pending.session_rules.is_empty());
    kernel
        .dispatch(resolve(&first, ApprovalDecision::AllowSession))
        .await
        .unwrap();
    assert!(matches!(next_step(&mut session.events).await, Step::Done));
    assert!(
        session.last_result(&kernel).1,
        "the read-only sandbox refuses the write"
    );
    assert!(!blocked.exists());

    // The same command runs without a question and the sandbox still refuses it.
    assert!(matches!(
        session.run(&kernel, "touch blocked.txt").await,
        Step::Done
    ));
    let (body, error) = session.last_result(&kernel);
    assert!(error, "{body}");
    assert!(!blocked.exists());
    let snap = kernel.snapshot(&session.addr).unwrap();
    assert_eq!(snap.session_rules, [touch_rule.clone()]);
    let receipt = snap
        .nodes
        .iter()
        .rev()
        .find(|node| node.kind == NodeKind::ToolResult)
        .unwrap();
    assert_eq!(
        receipt.meta.as_ref().unwrap()["approved_by_rule"],
        json!("touch blocked.txt"),
        "the receipt names the rule that skipped the question"
    );

    // A revoked rule asks again, and a restored one does not.
    let uid = session.addr.session.clone();
    assert!(
        kernel
            .revoke_session_rule(&uid, &touch_rule.id)
            .unwrap()
            .is_empty()
    );
    let Step::Asked(revoked) = session.run(&kernel, "touch blocked.txt").await else {
        panic!("a revoked rule asks again");
    };
    kernel
        .dispatch(resolve(&revoked, ApprovalDecision::Deny))
        .await
        .unwrap();
    assert!(matches!(next_step(&mut session.events).await, Step::Done));
    assert_eq!(
        kernel.restore_session_rule(&uid, &touch_rule.id).unwrap(),
        [touch_rule.clone()]
    );
    assert!(kernel.restore_session_rule(&uid, &touch_rule.id).is_err());
    assert!(matches!(
        session.run(&kernel, "touch blocked.txt").await,
        Step::Done
    ));

    // An injected command asks again and cannot be remembered.
    let Step::Asked(injected) = session.run(&kernel, "touch blocked.txt; id").await else {
        panic!("a command with shell syntax asks again");
    };
    let refused = kernel
        .dispatch(resolve(&injected, ApprovalDecision::AllowSession))
        .await
        .unwrap_err();
    assert!(matches!(refused, KernelError::Invalid(_)), "{refused}");
    assert_eq!(kernel.snapshot(&session.addr).unwrap().approvals.len(), 1);
    kernel
        .dispatch(resolve(&injected, ApprovalDecision::Deny))
        .await
        .unwrap();
    assert!(matches!(next_step(&mut session.events).await, Step::Done));

    // Another session of the same workspace asks again.
    let mut other = Session::open(&kernel, &workspace).await;
    let Step::Asked(again) = other.run(&kernel, "touch blocked.txt").await else {
        panic!("a session approval never reaches another session");
    };
    kernel
        .dispatch(resolve(&again, ApprovalDecision::Deny))
        .await
        .unwrap();
    assert!(matches!(next_step(&mut other.events).await, Step::Done));
    assert!(!blocked.exists());
}
