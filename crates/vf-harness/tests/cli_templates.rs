//! Contracts for CLI templates published through the workspace plugin registry.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::{Value, json};
use vf_harness::builtin::guard::{CoreGuard, PermissionMode};
use vf_harness::ext::manifest::Manifest;
use vf_harness::ext::reload::{PluginHost, PluginPreview};
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{BoxFuture, Contribution, Item, Origin, Registry, ToolCtx};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, SessionKernel};
use vf_harness::sandbox::{
    ProviderBackend, ProviderLaunch, ProviderRequest, RunPolicy, SandboxError, SandboxKind,
    SandboxMode, SandboxPolicy, SandboxProvider, ToolSandbox, default_denied_read_paths,
};
use vf_harness_proto::events::{
    ApprovalDecision, ContentPart, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::tree::{ExecClass, ExecStatus, Node, NodeKind, OpId};

const PLUGIN: &str = "fixture";
const TOOL: &str = "fixture_print";
const TEXT: &str = "one two\n'\"; $(printf expanded) *";
const MANIFEST: &str = r#"
id = "fixture"
version = "1"
[capabilities]
tools = ["fixture_print"]

[[cli_tool]]
name = "fixture_print"
description = "Print one argument"
argv = ["/usr/bin/printf", "<%s>", { param = "text" }]
"#;

fn plugin(workspace: &Path, source: &str) -> PathBuf {
    let path = PathBuf::from(".vf/plugins/fixture");
    fs::create_dir_all(workspace.join(&path)).unwrap();
    fs::write(workspace.join(&path).join("plugin.toml"), source).unwrap();
    path
}

fn require_native() -> bool {
    if cfg!(target_os = "linux")
        && !vf_harness::sandbox::linux::probe_landlock_abi().is_ok_and(|abi| abi >= 3)
    {
        assert!(
            std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_none(),
            "Landlock ABI 3 or later is required"
        );
        return false;
    }
    true
}

async fn event(stream: &mut EventStream, predicate: impl Fn(&ServerEvent) -> bool) -> ServerEvent {
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let event = stream.next().await.expect("event stream closed").ev;
            if predicate(&event) {
                return event;
            }
        }
    })
    .await
    .expect("expected event")
}

struct PrintModel;

impl Model for PrintModel {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            if matches!(request.messages.last(), Some(Message::User { .. })) {
                let spec = request.tools.iter().find(|spec| spec.name == TOOL).unwrap();
                assert_eq!(spec.class, ExecClass::Shell);
                assert_eq!(spec.parameters["properties"]["text"]["type"], "string");
                assert_eq!(spec.parameters["required"], json!(["text"]));
                assert_eq!(spec.parameters["additionalProperties"], false);
                return Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "print".into(),
                        name: TOOL.into(),
                        args: json!({"text": TEXT}),
                        thought: None,
                    }],
                    ..ModelTurn::default()
                });
            }
            Ok(ModelTurn {
                text: "done".into(),
                ..ModelTurn::default()
            })
        })
    }
}

#[test]
fn template_diagnostics_identify_the_invalid_argument() {
    for (from, to, pointer) in [
        ("\"/usr/bin/printf\"", "\"printf\"", "/cli_tool/0/argv/0"),
        (
            "{ param = \"text\" }",
            "{ param = \"\" }",
            "/cli_tool/0/argv/2/param",
        ),
        ("\"<%s>\"", r#""\u0000""#, "/cli_tool/0/argv/1"),
        (
            "{ param = \"text\" }",
            "{ param = 1 }",
            "/cli_tool/0/argv/2/param",
        ),
        ("{ param = \"text\" }", "{}", "/cli_tool/0/argv/2/param"),
        (
            "{ param = \"text\" }",
            r#"{ param = "text", "extra~/flag" = true }"#,
            "/cli_tool/0/argv/2/extra~0~1flag",
        ),
        ("{ param = \"text\" }", "1", "/cli_tool/0/argv/2"),
        (
            "description = \"Print one argument\"",
            "",
            "/cli_tool/0/description",
        ),
        (
            "description = \"Print one argument\"",
            "description = 1",
            "/cli_tool/0/description",
        ),
        (
            "description = \"Print one argument\"",
            "description = \"Print one argument\"\nextra = true",
            "/cli_tool/0/extra",
        ),
        (
            "argv = [\"/usr/bin/printf\", \"<%s>\", { param = \"text\" }]",
            "",
            "/cli_tool/0/argv",
        ),
    ] {
        let err = Manifest::parse(&MANIFEST.replace(from, to)).unwrap_err();
        assert_eq!(err.pointer, pointer, "{err}");
    }
}

#[tokio::test]
async fn trusted_cli_template_waits_for_approval_and_records_intent_before_result() {
    if !require_native() {
        return;
    }
    let trust = Arc::new(TrustStore::default());
    let node = approved_print(PluginHost::new(trust, SandboxPolicy::read_only())).await;
    assert_eq!(node.meta.unwrap()["is_error"], false);
    assert!(node.body.starts_with(&format!("<{TEXT}>")), "{}", node.body);
}

#[tokio::test]
async fn cli_template_records_provider_spawn_failure_without_fallback() {
    struct CannotSpawn {
        runner: PathBuf,
        preparations: Arc<AtomicUsize>,
    }

    impl SandboxProvider for CannotSpawn {
        fn prepare(&self, request: ProviderRequest<'_>) -> Result<ProviderLaunch, SandboxError> {
            self.preparations.fetch_add(1, Ordering::Relaxed);
            Ok(ProviderLaunch {
                program: self.runner.clone(),
                args: Vec::new(),
                policy: request.policy.clone(),
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let runner = dir.path().join("runner");
    fs::write(&runner, "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(&runner, fs::Permissions::from_mode(0o400)).unwrap();
    let preparations = Arc::new(AtomicUsize::new(0));
    let backend = ProviderBackend::new(
        SandboxKind::Ssh,
        CannotSpawn {
            runner,
            preparations: preparations.clone(),
        },
    )
    .unwrap();
    let trust = Arc::new(TrustStore::default());
    let host =
        PluginHost::new(trust, SandboxPolicy::read_only()).with_sandbox_backend(Arc::new(backend));
    let node = approved_print(host).await;
    let meta = node.meta.unwrap();
    assert_eq!(meta["is_error"], true);
    assert_eq!(meta["status"], ExecStatus::Failed.as_str());
    let receipt = &meta["ui_details"]["sandbox"];
    assert_eq!(receipt["kind"], "sandbox_failure");
    assert_eq!(receipt["error"], "runner_crashed");
    assert_eq!(receipt["backend"], "ssh");
    assert_eq!(receipt.get("grant"), Some(&Value::Null));
    assert!(
        node.body.starts_with("start plugin sandbox provider"),
        "{}",
        node.body
    );
    assert_eq!(preparations.load(Ordering::Relaxed), 1);
}

async fn approved_print(host: PluginHost) -> Node {
    let data = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let path = plugin(workspace.path(), MANIFEST);
    let preview = PluginPreview::read(workspace.path(), &path).unwrap();
    let registry = Arc::new(Registry::new(vec![Contribution {
        origin: Origin::Core,
        plugin_id: "core.guard".into(),
        order: 0,
        item: Item::Guard(Arc::new(CoreGuard::new(PermissionMode::Ask))),
    }]));
    let kernel = SessionKernel::start_with_plugin_host(
        KernelConfig {
            data_dir: data.path().into(),
            model: Arc::new(PrintModel),
            registry,
            streams: None,
            log_poll: None,
        },
        Arc::new(host),
    )
    .unwrap();
    let addr = kernel
        .open(workspace.path().into(), HostInjection::default())
        .await
        .unwrap();
    assert!(kernel.pin_workspace(&addr).unwrap().tool(TOOL).is_none());

    kernel
        .dispatch(KernelCommand::Action {
            addr: addr.clone(),
            op: OpId("trust".into()),
            instance: "host".into(),
            view_revision: kernel.view_revision(&addr).unwrap(),
            action_id: "trust_plugin".into(),
            input: json!({ "plugin_id": PLUGIN, "content_hash": preview.content_hash }),
        })
        .await
        .unwrap();
    assert!(kernel.pin_workspace(&addr).unwrap().tool(TOOL).is_some());

    let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("prompt".into()),
            expected_head: kernel.snapshot(&addr).unwrap().head,
            content: vec![ContentPart::Text {
                text: "Print the fixture".into(),
            }],
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    let ServerEvent::ApprovalRequested {
        approval,
        tool,
        args,
        ..
    } = event(&mut events, |event| {
        matches!(event, ServerEvent::ApprovalRequested { .. })
    })
    .await
    else {
        unreachable!()
    };
    assert_eq!(tool, TOOL);
    assert_eq!(
        args,
        json!({
            "input": {"text": TEXT},
            "argv": ["/usr/bin/printf", "<%s>", TEXT],
            "hash": preview.content_hash,
        })
    );
    let call = approval.call_node_id;
    let db = rusqlite::Connection::open(data.path().join("harness.sqlite")).unwrap();
    let (state, frozen): (String, String) = db
        .query_row(
            "SELECT state, final_args_json FROM exec WHERE call_node_id = ?1",
            [call],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(state, "awaiting");
    assert_eq!(serde_json::from_str::<Value>(&frozen).unwrap(), args);

    kernel
        .dispatch(KernelCommand::Resolve {
            approval,
            decision: ApprovalDecision::Allow,
        })
        .await
        .unwrap();
    event(&mut events, |event| {
        matches!(event, ServerEvent::ToolCallUpdated {
            call_node_id, status: ExecStatus::Intent, ..
        } if *call_node_id == call)
    })
    .await;
    let ServerEvent::NodeCommitted { node, .. } = event(&mut events, |event| {
        matches!(event, ServerEvent::NodeCommitted { node, .. }
            if node.kind == NodeKind::ToolResult && node.call_node_id == Some(call))
    })
    .await
    else {
        unreachable!()
    };
    event(&mut events, |event| {
        matches!(
            event,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        )
    })
    .await;
    node
}

#[tokio::test]
async fn read_only_policy_confines_a_trusted_cli_template() {
    if !require_native() {
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let workspace = workspace.path().canonicalize().unwrap();
    let source = MANIFEST.replace(
        "\"/usr/bin/printf\", \"<%s>\", { param = \"text\" }",
        "\"/usr/bin/uniq\", \"input.txt\", { param = \"output\" }",
    );
    fs::write(workspace.join("input.txt"), "same\nsame\n").unwrap();
    let path = plugin(&workspace, &source);
    let preview = PluginPreview::read(&workspace, &path).unwrap();
    let trust = Arc::new(TrustStore::default());
    trust
        .grant(&workspace, PLUGIN, &preview.content_hash)
        .unwrap();
    let host = PluginHost::new(trust.clone(), SandboxPolicy::danger_full_access());
    let registry = Registry::new(Vec::new());
    registry
        .plugin_reload(&host, &workspace, &path)
        .await
        .unwrap();
    let addr = vf_harness_proto::tree::SessionAddr {
        session: "fixture".into(),
        branch: "main".into(),
    };
    let tool = registry
        .pin_for_workspace(&addr, &workspace, &BTreeSet::new())
        .tool(TOOL)
        .unwrap();
    let ctx = ToolCtx {
        caller_env: None,
        workspace: workspace.clone(),
        run: RunPolicy::HOST,
        session_uid: None,
    };
    let args = tool
        .freeze_args(json!({"output": "forbidden.txt"}))
        .unwrap();
    let out = tool.call(args.clone(), &ctx).await;
    assert!(out.is_error, "{}", out.content);
    assert!(!workspace.join("forbidden.txt").exists());
    let Some(ToolSandbox::Denied { policy, .. }) = out.sandbox.as_deref() else {
        panic!("expected a sandbox denial, got {out:?}");
    };
    assert_eq!(policy.mode, SandboxMode::ReadOnly);
    assert!(!policy.allow_network);
    assert_eq!(
        policy.denied_read_paths,
        default_denied_read_paths().unwrap()
    );

    plugin(&workspace, &format!("{source}\n# changed after grant\n"));
    let out = tool.call(args.clone(), &ctx).await;
    assert!(
        out.is_error && out.content.contains("changed after approval"),
        "{out:?}"
    );
    assert!(out.sandbox.is_none());

    plugin(&workspace, &source);
    trust.revoke(&workspace, PLUGIN).unwrap();
    let out = tool.call(args, &ctx).await;
    assert!(out.is_error && out.content.contains("grant"), "{out:?}");
    assert!(out.sandbox.is_none());
}

#[tokio::test]
async fn ui_call_freezes_a_trusted_cli_template() {
    if !require_native() { return; }
    let data = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let path = plugin(workspace.path(), MANIFEST);
    let preview = PluginPreview::read(workspace.path(), &path).unwrap();
    let trust = Arc::new(TrustStore::default());
    trust.grant(workspace.path(), PLUGIN, &preview.content_hash).unwrap();
    let kernel = SessionKernel::start_with_plugin_host(
        KernelConfig {
            data_dir: data.path().into(), model: Arc::new(PrintModel),
            registry: Arc::new(Registry::new(Vec::new())), streams: None, log_poll: None,
        },
        Arc::new(PluginHost::for_workspaces(trust)),
    ).unwrap();
    let addr = kernel.open(workspace.path().into(), HostInjection::default()).await.unwrap();
    let output = kernel.plugin_ui_call(addr.session, PLUGIN.into(), vf_harness::kernel::plugin_views::UiCall {
        tool: TOOL.into(), op_id: "ui-template".into(), args: json!({"text":"two words"}), confirmed: false,
    }).await.unwrap();
    assert_eq!(output, json!({"content":"<two words>\n[exit 0]","is_error":false}));
    kernel.shutdown().await;
}
