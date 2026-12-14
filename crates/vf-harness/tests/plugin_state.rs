//! Exercise plugin state through the JS worker and session kernel.

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod rpc {
    use std::{fs, path::Path, sync::Arc, time::Duration};

    use serde_json::json;
    use vf_harness::builtin::guard::{CoreGuard, PermissionMode};
    use vf_harness::ext::reload::{PluginHost, PluginPreview};
    use vf_harness::ext::trust::TrustStore;
    use vf_harness::ext::{BoxFuture, Contribution, Item, Origin, Registry};
    use vf_harness::kernel::model::{
        Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
    };
    use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel};
    use vf_harness::sandbox::SandboxPolicy;
    use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
    use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

    struct OneTool;

    impl Model for OneTool {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            request: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(async move {
                let tool_calls = match request.messages.last() {
                    Some(Message::User { text, .. }) => vec![ToolCallReq {
                        call_id: text.clone(),
                        name: "test.bump".to_owned(),
                        args: json!({"operation": text}),
                        thought: None,
                    }],
                    _ => Vec::new(),
                };
                Ok(ModelTurn {
                    tool_calls,
                    ..ModelTurn::default()
                })
            })
        }
    }

    fn start(data: &Path, trust: Arc<TrustStore>) -> SessionKernel {
        let registry = Registry::new(vec![Contribution {
            origin: Origin::Core,
            plugin_id: "core.guard".to_owned(),
            order: 0,
            item: Item::Guard(Arc::new(CoreGuard {
                mode: PermissionMode::FullAccess,
            })),
        }]);
        let host = PluginHost::new(trust, SandboxPolicy::read_only())
            .with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
        SessionKernel::start_with_plugin_host(
            KernelConfig {
                data_dir: data.to_owned(),
                model: Arc::new(OneTool),
                registry: Arc::new(registry),
                streams: None,
                log_poll: None,
            },
            Arc::new(host),
        )
        .unwrap()
    }

    async fn call(
        kernel: &SessionKernel,
        addr: &SessionAddr,
        operation: &str,
    ) -> (String, bool, i64) {
        let mut events = kernel.subscribe(addr, Cursor::Live).unwrap();
        let ack = kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId(operation.to_owned()),
                expected_head: kernel.snapshot(addr).unwrap().head,
                content: vec![ContentPart::Text {
                    text: operation.to_owned(),
                }],
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        let (body, is_error) = tokio::time::timeout(Duration::from_secs(15), async {
            let mut result = None;
            loop {
                let event = events.next().await.expect("event stream closed");
                if event.run != ack.run {
                    continue;
                }
                match event.ev {
                    ServerEvent::NodeCommitted { node, .. }
                        if node.kind == NodeKind::ToolResult =>
                    {
                        result = Some((
                            node.body,
                            node.meta.expect("tool result metadata")["is_error"]
                                .as_bool()
                                .unwrap(),
                        ));
                    }
                    ServerEvent::RunState { phase, .. }
                        if matches!(
                            phase,
                            RunPhase::Done
                                | RunPhase::Failed
                                | RunPhase::Interrupted
                                | RunPhase::Aborted
                        ) =>
                    {
                        assert_eq!(phase, RunPhase::Done);
                        return result.expect("tool result before run completion");
                    }
                    _ => {}
                }
            }
        })
        .await
        .expect("the fixture run completed");
        (body, is_error, kernel.snapshot(addr).unwrap().head.unwrap())
    }

    #[tokio::test]
    async fn l3_worker_round_trips_state_on_a_fork_after_kernel_restart() {
        #[cfg(target_os = "linux")]
        if !vf_harness::sandbox::linux::probe_landlock_abi().is_ok_and(|abi| abi >= 3) {
            assert!(std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_none());
            return;
        }
        let fixture_root = tempfile::tempdir().unwrap();
        let root = fixture_root.path().canonicalize().unwrap();
        let workspace = root.join("workspace");
        let data = root.join("data");
        let fixture = workspace.join(".vf/plugins/counter");
        fs::create_dir_all(&fixture).unwrap();
        fs::write(
            fixture.join("plugin.toml"),
            r#"
id = "test.counter"
version = "1"
entry = "plugin.js"

[capabilities]
levels = ["L1", "L3"]
tools = ["test.bump"]
"#,
        )
        .unwrap();
        fs::write(
            fixture.join("plugin.js"),
            r#"
exports.capabilities = { tools: ["test.bump"] };
exports.tools = [{ name: "test.bump", description: "Read and increment", parameters: {type:"object"} }];
exports.invoke = (name, input, state) => {
    const branch = state.branch.count ?? 0;
    const session = state.session.count ?? 0;
    return {
        content: branch + "/" + session,
        is_error: input.operation === "request-error",
        state_patch: [
            {scope: "branch", op: "set", key: "count", value: branch + 1},
            {scope: "session", op: "set", key: "count", value: session + 1}
        ]
    };
};
"#,
        )
        .unwrap();
        let preview = PluginPreview::read(&workspace, &fixture).unwrap();
        let trust = Arc::new(TrustStore::default());
        trust
            .grant(&workspace, &preview.manifest.id, &preview.content_hash)
            .unwrap();
        let kernel = start(&data, trust.clone());
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();

        let (first, failed, fork_at) = call(&kernel, &addr, "first").await;
        assert_eq!((first.as_str(), failed), ("0/0", false));
        let (_, failed, _) = call(&kernel, &addr, "request-error").await;
        assert!(failed);
        let (second, failed, _) = call(&kernel, &addr, "second").await;
        assert_eq!((second.as_str(), failed), ("1/1", false));
        drop(kernel);

        let kernel = start(&data, trust);
        let ack = kernel
            .dispatch(KernelCommand::Fork {
                addr: addr.clone(),
                op: OpId("fork-first".to_owned()),
                at: fork_at,
                name: "First result".to_owned(),
            })
            .await
            .unwrap();
        let fork = SessionAddr {
            branch: ack.branch.unwrap(),
            ..addr
        };
        let (rewound, failed, _) = call(&kernel, &fork, "rewound").await;
        assert_eq!((rewound.as_str(), failed), ("1/2", false));

        let separate = kernel
            .open(workspace, HostInjection::default())
            .await
            .unwrap();
        let (isolated, failed, _) = call(&kernel, &separate, "new-session").await;
        assert_eq!((isolated.as_str(), failed), ("0/0", false));
    }
}
