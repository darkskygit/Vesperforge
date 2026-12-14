//! Real creation flags and bounded prior contents in write and edit tool receipts.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::VecDeque;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use vf_harness::builtin::guard::{CoreGuard, PermissionMode};
use vf_harness::builtin::tools::core_tools_with_sandbox_policy;
use vf_harness::ext::{BoxFuture, Contribution, Item, Origin, Registry};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel};
use vf_harness::sandbox::{SandboxKind, SandboxPolicy, default_backend};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::rollback::FileRollbackPreflight;
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

const RECEIPT_TEXT_LIMIT: usize = 64 * 1024;

#[derive(Default)]
struct Script {
    calls: Mutex<VecDeque<ToolCallReq>>,
}

impl Model for Script {
    fn family(&self) -> &str {
        "script"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            let prompt = matches!(request.messages.last(), Some(Message::User { .. }));
            let next = if prompt {
                self.calls.lock().unwrap().pop_front()
            } else {
                None
            };
            Ok(ModelTurn {
                tool_calls: next.into_iter().collect(),
                text: if prompt {
                    String::new()
                } else {
                    "done".to_owned()
                },
                ..ModelTurn::default()
            })
        })
    }
}

struct Harness {
    _data: TempDir,
    workspace: TempDir,
    kernel: SessionKernel,
    addr: SessionAddr,
    model: Arc<Script>,
    sequence: AtomicUsize,
}

impl Harness {
    async fn new(policy: Option<SandboxPolicy>, mode: PermissionMode) -> Self {
        let data = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let model = Arc::new(Script::default());
        let mut items: Vec<_> = core_tools_with_sandbox_policy(policy)
            .into_iter()
            .map(|tool| Contribution {
                origin: Origin::Core,
                plugin_id: "core".into(),
                order: 0,
                item: Item::Tool(tool),
            })
            .collect();
        items.push(Contribution {
            origin: Origin::Core,
            plugin_id: "core.guard".into(),
            order: 0,
            item: Item::Guard(Arc::new(CoreGuard::new(mode))),
        });
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data.path().into(),
            model: model.clone(),
            registry: Arc::new(Registry::new(items)),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let addr = kernel
            .open(
                workspace.path().canonicalize().unwrap(),
                HostInjection::default(),
            )
            .await
            .unwrap();
        Self {
            _data: data,
            workspace,
            kernel,
            addr,
            model,
            sequence: AtomicUsize::new(0),
        }
    }

    fn op(&self) -> OpId {
        OpId(format!(
            "op-{}",
            self.sequence.fetch_add(1, Ordering::Relaxed)
        ))
    }

    async fn prompt(&self, name: &str, args: Value) -> EventStream {
        let stream = self.kernel.subscribe(&self.addr, Cursor::Live).unwrap();
        self.model.calls.lock().unwrap().push_back(ToolCallReq {
            call_id: self.op().0,
            name: name.to_owned(),
            args,
            thought: None,
        });
        self.kernel
            .dispatch(KernelCommand::Prompt {
                addr: self.addr.clone(),
                op: self.op(),
                expected_head: self.kernel.snapshot(&self.addr).unwrap().head,
                content: vec![ContentPart::Text {
                    text: "Run tool".to_owned(),
                }],
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        stream
    }

    async fn action(&self, name: &str, input: Value) {
        self.kernel
            .dispatch(KernelCommand::Action {
                addr: self.addr.clone(),
                op: self.op(),
                instance: "host".to_owned(),
                view_revision: self.kernel.view_revision(&self.addr).unwrap(),
                action_id: name.to_owned(),
                input,
            })
            .await
            .unwrap();
    }
}

async fn event(stream: &mut EventStream, want: impl Fn(&ServerEvent) -> bool) -> ServerEvent {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let env = stream.next().await.expect("event stream closed");
            if want(&env.ev) {
                return env.ev;
            }
        }
    })
    .await
    .unwrap()
}

async fn tool_result(stream: &mut EventStream) -> (i64, String, Value) {
    let ServerEvent::NodeCommitted { node, .. } = event(
        stream,
        |ev| matches!(ev, ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::ToolResult),
    )
    .await
    else {
        unreachable!()
    };
    (
        node.call_node_id.unwrap(),
        node.body,
        node.meta.unwrap_or(Value::Null),
    )
}

async fn done(stream: &mut EventStream) {
    event(stream, |ev| {
        matches!(
            ev,
            ServerEvent::RunState {
                phase: RunPhase::Done
                    | RunPhase::Failed
                    | RunPhase::Interrupted
                    | RunPhase::Aborted,
                ..
            }
        )
    })
    .await;
}

fn require_native() -> bool {
    let available = default_backend().kind() != SandboxKind::Unavailable;
    if !available && std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_some() {
        panic!("VF_REQUIRE_OS_SANDBOX is set, but no native sandbox backend is available");
    }
    available
}

#[tokio::test]
async fn write_receipt_reports_real_creation_and_overwrite_diff() {
    let h = Harness::new(None, PermissionMode::FullAccess).await;

    // 1. Creating a new file reports created=true and empty before.
    let mut create = h
        .prompt(
            "write",
            json!({"path": "fresh.rs", "content": "fn one() {}\nfn two() {}\n"}),
        )
        .await;
    let (_, _, create_meta) = tool_result(&mut create).await;
    done(&mut create).await;
    let details = &create_meta["ui_details"];
    assert_eq!(details["path"], "fresh.rs");
    assert_eq!(details["language"], "rust");
    assert_eq!(details["created"], true);
    assert_eq!(details["before"], "");
    assert_eq!(details["after"], "fn one() {}\nfn two() {}\n");
    assert_eq!(details["bytes"], 24);
    assert_eq!(details["added"], 2);
    assert_eq!(details["removed"], 0);
    assert!(details["before_unavailable"].is_null());
    assert!(details["before_bytes"].is_null());
    assert!(details["sandbox_allowed_once"].is_null());

    // 2. Overwriting an existing file reports created=false, real before text, and real diff counts.
    let mut overwrite = h
        .prompt(
            "write",
            json!({"path": "fresh.rs", "content": "fn one() {}\nfn three() {}\n"}),
        )
        .await;
    let (_, _, overwrite_meta) = tool_result(&mut overwrite).await;
    done(&mut overwrite).await;
    let details = &overwrite_meta["ui_details"];
    assert_eq!(details["created"], false);
    assert_eq!(details["before"], "fn one() {}\nfn two() {}\n");
    assert_eq!(details["after"], "fn one() {}\nfn three() {}\n");
    assert_eq!(details["before_bytes"], 24);
    assert_eq!(details["before_lines"], 2);
    assert_eq!(details["added"], 1);
    assert_eq!(details["removed"], 1);
    assert!(details["before_unavailable"].is_null());

    // Confirm rollback ledger captured the same write without conflict.
    let tip = h.kernel.snapshot(&h.addr).unwrap().head.unwrap();
    let plan = h
        .kernel
        .rollback_preflight(&h.addr, FileRollbackPreflight { anchor: None, tip })
        .unwrap();
    assert_eq!(plan.files.len(), 1);
    assert_eq!(plan.files[0].path, "fresh.rs");
}

#[tokio::test]
async fn sandbox_allow_once_write_reports_real_creation_and_overwrite() {
    if !require_native() {
        return;
    }
    let h = Harness::new(None, PermissionMode::FullAccess).await;
    let outside = tempfile::tempdir().unwrap();
    let dir = outside.path().canonicalize().unwrap();

    // 3a. Single-use sandbox write creating a new file outside the workspace.
    let created_path = dir.join("created.txt");
    let mut run = h
        .prompt("write", json!({"path": created_path, "content": "hello\n"}))
        .await;
    let (call, _, denied_meta) = tool_result(&mut run).await;
    let grant = denied_meta["ui_details"]["sandbox"]["grant"].clone();
    assert!(!grant.is_null());
    h.action(
        "sandbox_allow_once",
        json!({"call_node_id": call, "grant": grant}),
    )
    .await;
    let (_, _, meta) = tool_result(&mut run).await;
    done(&mut run).await;
    let details = &meta["ui_details"];
    assert_eq!(details["sandbox_allowed_once"], true);
    assert_eq!(details["created"], true);
    assert_eq!(details["before"], "");
    assert_eq!(details["after"], "hello\n");
    assert_eq!(details["added"], 1);
    assert_eq!(details["removed"], 0);

    // 3b. Single-use sandbox write overwriting an existing file outside the workspace.
    let existing_path = dir.join("existing.txt");
    fs::write(&existing_path, "line 1\nold\nline 3\n").unwrap();
    let mut run = h
        .prompt(
            "write",
            json!({"path": existing_path, "content": "line 1\nnew\nline 3\n"}),
        )
        .await;
    let (call, _, denied_meta) = tool_result(&mut run).await;
    let grant = denied_meta["ui_details"]["sandbox"]["grant"].clone();
    assert!(!grant.is_null());
    h.action(
        "sandbox_allow_once",
        json!({"call_node_id": call, "grant": grant}),
    )
    .await;
    let (_, _, meta) = tool_result(&mut run).await;
    done(&mut run).await;
    let details = &meta["ui_details"];
    assert_eq!(details["sandbox_allowed_once"], true);
    assert_eq!(details["created"], false);
    assert_eq!(details["before"], "line 1\nold\nline 3\n");
    assert_eq!(details["after"], "line 1\nnew\nline 3\n");
    assert_eq!(details["before_bytes"], 18);
    assert_eq!(details["before_lines"], 3);
    assert_eq!(details["added"], 1);
    assert_eq!(details["removed"], 1);
}

#[tokio::test]
async fn large_and_binary_overwrites_omit_before_without_fabricating() {
    let h = Harness::new(None, PermissionMode::FullAccess).await;

    // 4a. Overwriting a file larger than 64 KiB omits `before` and marks too_large.
    let large_before = "a".repeat(RECEIPT_TEXT_LIMIT + 10);
    fs::write(h.workspace.path().join("large.txt"), &large_before).unwrap();
    let mut run = h
        .prompt("write", json!({"path": "large.txt", "content": "small"}))
        .await;
    let (_, _, meta) = tool_result(&mut run).await;
    done(&mut run).await;
    let details = &meta["ui_details"];
    assert_eq!(details["created"], false);
    assert!(details["before"].is_null());
    assert_eq!(details["before_unavailable"], "too_large");
    assert_eq!(details["before_bytes"], (RECEIPT_TEXT_LIMIT + 10) as u64);
    assert_eq!(details["after"], "small");
    assert!(details["added"].is_null());
    assert!(details["removed"].is_null());

    // 4b. Overwriting a binary file omits `before` and marks binary.
    fs::write(
        h.workspace.path().join("blob.bin"),
        [0x89, 0x50, 0x4e, 0x47, 0x00, 0xff],
    )
    .unwrap();
    let mut run = h
        .prompt("write", json!({"path": "blob.bin", "content": "replaced"}))
        .await;
    let (_, _, meta) = tool_result(&mut run).await;
    done(&mut run).await;
    let details = &meta["ui_details"];
    assert_eq!(details["created"], false);
    assert!(details["before"].is_null());
    assert_eq!(details["before_unavailable"], "binary");
    assert_eq!(details["before_bytes"], 6);
    assert!(details["before_lines"].is_null());
    assert_eq!(details["after"], "replaced");

    // 4c. Writing content larger than 64 KiB omits `after` and marks after_unavailable.
    let large_after = "b".repeat(RECEIPT_TEXT_LIMIT + 5);
    let mut run = h
        .prompt(
            "write",
            json!({"path": "big_after.txt", "content": large_after}),
        )
        .await;
    let (_, _, meta) = tool_result(&mut run).await;
    done(&mut run).await;
    let details = &meta["ui_details"];
    assert_eq!(details["created"], true);
    assert_eq!(details["before"], "");
    assert!(details["after"].is_null());
    assert_eq!(details["after_unavailable"], "too_large");
    assert_eq!(details["bytes"], (RECEIPT_TEXT_LIMIT + 5) as u64);
}

#[tokio::test]
async fn failed_write_and_edit_receipts_stay_accurate() {
    // 5. A denied write does not emit fabricated creation or before fields.
    let ro = Harness::new(Some(SandboxPolicy::read_only()), PermissionMode::FullAccess).await;
    let mut run = ro
        .prompt("write", json!({"path": "blocked.txt", "content": "nope"}))
        .await;
    let (_, _, meta) = tool_result(&mut run).await;
    done(&mut run).await;
    assert_eq!(meta["is_error"], true);
    assert!(meta["ui_details"]["created"].is_null());
    assert!(meta["ui_details"]["before"].is_null());
    assert!(meta["ui_details"]["after"].is_null());

    // 6. Normal edit emits ui_details from the kernel with real prefix/suffix-trimmed line counts.
    let h = Harness::new(None, PermissionMode::FullAccess).await;
    fs::write(
        h.workspace.path().join("code.rs"),
        "fn main() {\n    let x = 1;\n    println!(\"{x}\");\n}\n",
    )
    .unwrap();
    let mut run = h
        .prompt(
            "edit",
            json!({
                "path": "code.rs",
                "old": "fn main() {\n    let x = 1;\n    println!(\"{x}\");\n}",
                "new": "fn main() {\n    let x = 2;\n    println!(\"{x}\");\n}"
            }),
        )
        .await;
    let (_, _, meta) = tool_result(&mut run).await;
    done(&mut run).await;
    let details = &meta["ui_details"];
    assert_eq!(details["path"], "code.rs");
    assert_eq!(details["language"], "rust");
    assert_eq!(details["added"], 1);
    assert_eq!(details["removed"], 1);
    assert_eq!(
        details["before"],
        "fn main() {\n    let x = 1;\n    println!(\"{x}\");\n}"
    );
    assert_eq!(
        details["after"],
        "fn main() {\n    let x = 2;\n    println!(\"{x}\");\n}"
    );
    assert!(details["sandbox_allowed_once"].is_null());
}

#[tokio::test]
async fn archive_round_trip_preserves_overwrite_receipt() {
    // 7. Exporting and importing a session keeps created=false and before in ToolResult ui_details.
    let h = Harness::new(None, PermissionMode::FullAccess).await;
    fs::write(h.workspace.path().join("keep.txt"), "before line\n").unwrap();
    let mut run = h
        .prompt(
            "write",
            json!({"path": "keep.txt", "content": "after line\n"}),
        )
        .await;
    let (_, _, _) = tool_result(&mut run).await;
    done(&mut run).await;

    let bytes = h.kernel.export_session(&h.addr.session).unwrap();
    let imported = h
        .kernel
        .import_session(h.workspace.path().canonicalize().unwrap(), &bytes)
        .unwrap();
    let snap = h.kernel.snapshot(&imported).unwrap();
    let result_node = snap
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult)
        .expect("imported session must contain the write tool result");
    let details = &result_node.meta.as_ref().unwrap()["ui_details"];
    assert_eq!(details["created"], false);
    assert_eq!(details["before"], "before line\n");
    assert_eq!(details["after"], "after line\n");
    assert_eq!(details["added"], 1);
    assert_eq!(details["removed"], 1);
}
