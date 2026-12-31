//! Session dispatch contracts for workspace plugins and the core sandbox.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use vf_harness::builtin::guard::{CoreGuard, PermissionMode};
use vf_harness::builtin::tools::{core_tools_with_sandbox_backend, core_tools_with_sandbox_policy};
use vf_harness::ext::breaker::Health;
use vf_harness::ext::reload::{PluginHost, PluginPreview};
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{BoxFuture, Contribution, Item, Origin, Registry, Tool};
use vf_harness::kernel::model::{
    Delta, Message, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq,
};
use vf_harness::kernel::sessions::{SessionQuery, SessionStatus};
use vf_harness::kernel::{
    Cursor, EventStream, HostInjection, KernelConfig, KernelError, SessionKernel,
};
use vf_harness::sandbox::{
    PROVIDER_RUNNER_FAILURE_CODE, ProviderBackend, ProviderLaunch, ProviderRequest, SandboxError,
    SandboxKind, SandboxMode, SandboxPolicy, SandboxProvider, default_backend,
};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

#[derive(Default)]
struct Script {
    calls: Mutex<VecDeque<ToolCallReq>>,
    requests: Mutex<Vec<ModelRequest>>,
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
            self.requests.lock().unwrap().push(request);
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
    registry: Arc<Registry>,
    host: Arc<PluginHost>,
    trust: Arc<TrustStore>,
    sequence: AtomicUsize,
}

impl Harness {
    async fn new(workspace: TempDir, policy: Option<SandboxPolicy>) -> Self {
        Self::with_handshake_timeout(workspace, policy, None).await
    }

    async fn with_handshake_timeout(
        workspace: TempDir,
        policy: Option<SandboxPolicy>,
        handshake_timeout: Option<Duration>,
    ) -> Self {
        Self::with_tools(workspace, core_tools_with_sandbox_policy(policy), handshake_timeout).await
    }

    async fn with_tools(
        workspace: TempDir,
        tools: Vec<Arc<dyn Tool>>,
        handshake_timeout: Option<Duration>,
    ) -> Self {
        let data = tempfile::tempdir().unwrap();
        let model = Arc::new(Script::default());
        let mut items: Vec<_> = tools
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
            item: Item::Guard(Arc::new(CoreGuard::new(PermissionMode::FullAccess))),
        });
        let registry = Arc::new(Registry::new(items));
        let trust = Arc::new(TrustStore::json_file(data.path().join("trust.json")).unwrap());
        let mut host = PluginHost::new(trust.clone(), SandboxPolicy::read_only())
            .with_js_worker(env!("CARGO_BIN_EXE_vesperforge-harness"));
        if let Some(timeout) = handshake_timeout {
            host = host.with_handshake_timeout(timeout);
        }
        let host = Arc::new(host);
        let kernel = SessionKernel::start_with_plugin_host(
            KernelConfig {
                data_dir: data.path().into(),
                model: model.clone(),
                registry: registry.clone(),
                streams: None,
                log_poll: None,
            },
            host.clone(),
        )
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
            registry,
            host,
            trust,
            sequence: AtomicUsize::new(0),
        }
    }

    fn op(&self) -> OpId {
        OpId(format!(
            "op-{}",
            self.sequence.fetch_add(1, Ordering::Relaxed)
        ))
    }

    async fn prompt(&self, addr: &SessionAddr, name: &str, args: Value) -> EventStream {
        let stream = self.kernel.subscribe(addr, Cursor::Live).unwrap();
        self.model.calls.lock().unwrap().push_back(ToolCallReq {
            call_id: self.op().0,
            name: name.to_owned(),
            args,
            thought: None,
        });
        self.kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: self.op(),
                expected_head: self.kernel.snapshot(addr).unwrap().head,
                content: vec![ContentPart::Text {
                    text: "Run the fixture".to_owned(),
                }],
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();
        stream
    }

    async fn action(
        &self,
        addr: &SessionAddr,
        name: &str,
        input: Value,
    ) -> Result<(), KernelError> {
        self.kernel
            .dispatch(KernelCommand::Action {
                addr: addr.clone(),
                op: self.op(),
                instance: "host".to_owned(),
                view_revision: self.kernel.view_revision(addr).unwrap(),
                action_id: name.to_owned(),
                input,
            })
            .await
            .map(|_| ())
    }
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

async fn done(stream: &mut EventStream) {
    let outcome = event(stream, |event| {
        matches!(
            event,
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
    assert!(
        matches!(
            outcome,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        ),
        "{outcome:?}"
    );
}

async fn result(stream: &mut EventStream) -> (i64, String, Value) {
    let ServerEvent::NodeCommitted { node, .. } = event(stream, |event| {
        matches!(
            event, ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::ToolResult
        )
    })
    .await
    else {
        unreachable!()
    };
    (node.call_node_id.unwrap(), node.body, node.meta.unwrap())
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

const MANIFEST: &str = r#"
id = "repo.fixture"
version = "1"
run = ["./worker"]

[capabilities]
points = ["tool_guard"]
tools = ["repo.check"]
"#;

const WORKER: &str = r#"#!/bin/sh
IFS= read -r frame || exit 2
case "$frame" in
  *initialize*)
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"capabilities":{"points":["tool_guard"],"tools":["repo.check"]},"tools":[{"name":"repo.check","description":"Check the project","parameters":{"type":"object"}}]}}'
    ;;
  *break_guard*) printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{}}' ;;
  *deny_fixture*) printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"decision":"deny","reason":"fixture refused"}}' ;;
  *guard.decide*) printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"decision":"allow"}}' ;;
  *) printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"content":"workspace plugin ran"}}' ;;
esac
"#;

#[tokio::test]
async fn js_plugin_routes_tools_and_guard_votes_through_the_kernel() {
    if !require_native() {
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let path = workspace.path().join(".vf/plugins/fixture");
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("plugin.toml"),
        MANIFEST.replace("run = [\"./worker\"]", "entry = \"plugin.js\""),
    )
    .unwrap();
    fs::write(
        path.join("plugin.js"),
        r#"
        module.exports = {
            capabilities: { points: ["tool_guard"], tools: ["repo.check"] },
            tools: [{ name: "repo.check", description: "Check project", parameters: {type:"object"} }],
            invoke(name, input) {
                return { content: name + ":" + input.text };
            },
            guard(input) {
                if (input.point === "tool_guard" && input.args.block) {
                    return { decision: "deny", reason: "JS guard declined" };
                }
                return { decision: "allow" };
            }
        };
        "#,
    )
    .unwrap();
    let preview = PluginPreview::read(workspace.path(), &path).unwrap();
    let h = Harness::new(workspace, None).await;
    let capsule = &h.kernel.snapshot(&h.addr).unwrap().plugins[0];
    assert_eq!(capsule["tier"], "B");
    assert_eq!(
        capsule["permissions"][0],
        json!({
            "verb": "Runs", "detail": "plugin.js", "risk": "elevated"
        })
    );
    assert!(
        capsule["sandbox_summary"]
            .as_str()
            .unwrap()
            .contains("Read only. Network off. 64 MiB memory")
    );
    h.action(
        &h.addr,
        "trust_plugin",
        json!({"plugin_id": preview.manifest.id, "content_hash": preview.content_hash}),
    )
    .await
    .unwrap();

    let mut allowed = h
        .prompt(&h.addr, "repo.check", json!({"text": "fixture"}))
        .await;
    assert_eq!(result(&mut allowed).await.1, "repo.check:fixture");
    done(&mut allowed).await;

    let mut denied = h
        .prompt(&h.addr, "repo.check", json!({"block": true}))
        .await;
    assert!(result(&mut denied).await.1.contains("JS guard declined"));
    done(&mut denied).await;
}

fn plugin(root: &Path) -> PathBuf {
    let dir = PathBuf::from(".vf/plugins/fixture");
    fs::create_dir_all(root.join(&dir)).unwrap();
    fs::write(root.join(&dir).join("plugin.toml"), MANIFEST).unwrap();
    fs::write(root.join(&dir).join("worker"), WORKER).unwrap();
    dir
}

#[tokio::test]
async fn trust_activates_only_this_workspace_and_reload_retains_the_published_hash() {
    if !require_native() {
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let directory = plugin(workspace.path());
    let preview = PluginPreview::read(workspace.path(), &directory).unwrap();
    let h = Harness::new(workspace, None).await;
    let id = &preview.manifest.id;
    let hash = &preview.content_hash;
    let input = json!({"plugin_id": id, "content_hash": hash});
    assert_eq!(
        h.kernel.snapshot(&h.addr).unwrap().plugins[0]["needs_trust"],
        true
    );
    assert!(!h.trust.is_trusted(h.workspace.path(), id, hash).unwrap());
    assert!(
        h.kernel
            .pin_workspace(&h.addr)
            .unwrap()
            .tool("repo.check")
            .is_none()
    );

    h.action(&h.addr, "trust_plugin", input.clone())
        .await
        .unwrap();
    assert!(h.trust.is_trusted(h.workspace.path(), id, hash).unwrap());
    assert_eq!(
        h.kernel.snapshot(&h.addr).unwrap().plugins[0]["needs_trust"],
        false
    );

    let mut run = h.prompt(&h.addr, "repo.check", json!({})).await;
    assert_eq!(result(&mut run).await.1, "workspace plugin ran");
    done(&mut run).await;
    assert!(
        h.model
            .requests
            .lock()
            .unwrap()
            .iter()
            .any(|req| req.tools.iter().any(|tool| tool.name == "repo.check"))
    );

    let other = tempfile::tempdir().unwrap();
    plugin(other.path());
    let second = h
        .kernel
        .open(other.path().to_owned(), HostInjection::default())
        .await
        .unwrap();
    let mut run = h.prompt(&second, "repo.check", json!({})).await;
    assert!(result(&mut run).await.1.contains("unknown tool"));
    done(&mut run).await;
    assert!(!h.trust.is_trusted(other.path(), id, hash).unwrap());

    let mut run = h
        .prompt(&h.addr, "repo.check", json!({"deny_fixture": true}))
        .await;
    assert!(result(&mut run).await.1.contains("fixture refused"));
    done(&mut run).await;

    for _ in 0..3 {
        let mut run = h
            .prompt(&h.addr, "repo.check", json!({"break_guard": true}))
            .await;
        assert!(result(&mut run).await.1.contains("Denied by policy"));
        done(&mut run).await;
    }
    assert_eq!(
        h.host
            .breaker_for(h.workspace.path())
            .unwrap()
            .health(id, hash),
        Health::Quarantined
    );
    assert_ne!(
        h.host.breaker_for(other.path()).unwrap().health(id, hash),
        Health::Quarantined
    );
    h.action(&h.addr, "retry_plugin", input.clone())
        .await
        .unwrap();
    let mut run = h.prompt(&h.addr, "repo.check", json!({})).await;
    assert_eq!(result(&mut run).await.1, "workspace plugin ran");
    done(&mut run).await;

    h.action(
        &h.addr,
        "toggle_plugin_disabled",
        json!({"plugin_id": id, "disabled": true}),
    )
    .await
    .unwrap();
    assert!(
        h.kernel
            .pin_workspace(&h.addr)
            .unwrap()
            .tool("repo.check")
            .is_none()
    );
    h.action(
        &h.addr,
        "toggle_plugin_disabled",
        json!({"plugin_id": id, "disabled": false}),
    )
    .await
    .unwrap();
    assert!(
        h.kernel
            .pin_workspace(&h.addr)
            .unwrap()
            .tool("repo.check")
            .is_some()
    );

    let duplicate = h.workspace.path().join(".vf/plugins/duplicate");
    fs::create_dir_all(&duplicate).unwrap();
    fs::write(duplicate.join("plugin.toml"), MANIFEST).unwrap();
    fs::write(duplicate.join("worker"), WORKER).unwrap();
    h.kernel.refresh_workspace_plugins(&h.addr).await.unwrap();
    assert!(h.kernel.snapshot(&h.addr).unwrap().plugins.is_empty());
    assert!(h.registry.plugin_doc(h.workspace.path(), id).is_none());
    assert!(matches!(
        h.action(&h.addr, "reload_plugin", input.clone()).await,
        Err(KernelError::HostActionFailed(message)) if message.contains("duplicate workspace plugin id")
    ));
    fs::remove_dir_all(duplicate).unwrap();
    h.kernel.refresh_workspace_plugins(&h.addr).await.unwrap();
    assert_eq!(
        h.kernel.snapshot(&h.addr).unwrap().plugins[0]["content_hash"],
        hash.as_str()
    );

    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().canonicalize().unwrap().join("stale.txt");
    let mut pending = h
        .prompt(
            &h.addr,
            "write",
            json!({"path": target, "content": "blocked"}),
        )
        .await;
    let (call, _, meta) = result(&mut pending).await;
    let grant = &meta["ui_details"]["sandbox"]["grant"];
    assert!(!grant.is_null());

    let worker = h.workspace.path().join(&directory).join("worker");
    fs::write(&worker, format!("{WORKER}\n# Updated workspace fixture\n")).unwrap();
    assert!(
        h.action(
            &h.addr,
            "sandbox_allow_once",
            json!({"call_node_id": call, "grant": grant})
        )
        .await
        .is_err()
    );
    done(&mut pending).await;
    assert!(!target.exists());
    h.action(&h.addr, "reload_plugin", input.clone())
        .await
        .unwrap();
    let mut run = h.prompt(&h.addr, "repo.check", json!({})).await;
    assert!(result(&mut run).await.1.contains("unknown tool"));
    done(&mut run).await;
    let changed = &h.kernel.snapshot(&h.addr).unwrap().plugins[0];
    assert_eq!(changed["needs_trust"], true);
    assert_ne!(changed["content_hash"], hash.as_str());
    assert_eq!(changed["previous_trust"]["content_hash"], hash.as_str());
    assert!(changed["previous_trust"]["trusted_at"].is_string());
    fs::write(&worker, WORKER).unwrap();

    fs::write(
        h.workspace.path().join(&directory).join("plugin.toml"),
        "invalid = [",
    )
    .unwrap();
    let mut events = h.kernel.subscribe(&h.addr, Cursor::Live).unwrap();
    assert!(h.action(&h.addr, "reload_plugin", input).await.is_err());
    let ServerEvent::DocPatch { value, .. } = event(&mut events, |ev| matches!(ev,
        ServerEvent::DocPatch { scope, value, .. } if scope == "plugin_reload" && value["status"] == "failed"
    )).await else {
        unreachable!()
    };
    assert_eq!(value["good_hash"], hash.as_str());
    assert_eq!(value["report"]["failed_stage_index"], 0);
    assert_eq!(
        h.registry
            .plugin_doc(h.workspace.path(), id)
            .unwrap()
            .content_hash,
        *hash
    );
    fs::remove_dir_all(h.workspace.path().join(&directory)).unwrap();
    h.kernel.refresh_workspace_plugins(&h.addr).await.unwrap();
    assert!(h.kernel.snapshot(&h.addr).unwrap().plugins.is_empty());
    assert!(h.registry.plugin_doc(h.workspace.path(), id).is_none());
}

#[tokio::test]
async fn sandbox_offers_are_scoped_single_use_and_keep_the_policy() {
    if !require_native() {
        return;
    }
    let h = Harness::new(tempfile::tempdir().unwrap(), None).await;
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().canonicalize().unwrap().join("one.txt");
    let args = json!({"path": target, "content": "approved"});
    let mut run = h.prompt(&h.addr, "write", args.clone()).await;
    let (call, _, meta) = result(&mut run).await;
    let sandbox = &meta["ui_details"]["sandbox"];
    assert_eq!(sandbox["kind"], "policy_denied");
    assert_eq!(sandbox["policy"]["mode"], "workspace-write");
    assert_eq!(
        sandbox["denials"][0]["backend"],
        json!(default_backend().kind())
    );
    assert_eq!(sandbox["denials"][0]["access"], "write");
    assert_eq!(sandbox["denials"][0]["protected"], false);
    let grant = &sandbox["grant"];
    assert_eq!(
        grant["adds"],
        json!([{"kind": "write", "path": target.parent().unwrap()}])
    );
    assert_eq!(grant["fingerprint"].as_str().unwrap().len(), 64);
    assert!(!target.exists());
    event(&mut run, |ev| {
        matches!(
            ev,
            ServerEvent::RunState {
                phase: RunPhase::Parked,
                ..
            }
        )
    })
    .await;

    let mut wrong = grant.clone();
    wrong["adds"][0]["path"] = json!("/");
    assert!(
        h.action(
            &h.addr,
            "sandbox_allow_once",
            json!({"call_node_id": call, "grant": wrong})
        )
        .await
        .is_err()
    );
    let allow = json!({"call_node_id": call, "grant": grant});
    h.action(&h.addr, "sandbox_allow_once", allow.clone())
        .await
        .unwrap();
    assert!(
        h.action(&h.addr, "sandbox_allow_once", allow)
            .await
            .is_err()
    );
    let (reran, content, meta) = result(&mut run).await;
    assert_eq!(reran, call);
    assert_eq!(
        meta["ui_details"]["sandbox_allowed_once"], true,
        "{content}"
    );
    assert_eq!(meta["is_error"], false, "{content}");
    assert_eq!(meta["ui_details"]["path"], json!(target));
    assert_eq!(meta["ui_details"]["after"], "approved");
    assert_eq!(meta["ui_details"]["bytes"], 8);
    assert_eq!(fs::read_to_string(&target).unwrap(), "approved");
    done(&mut run).await;

    let snapshot = h.kernel.snapshot(&h.addr).unwrap();
    let plan = h
        .kernel
        .rollback_preflight(
            &h.addr,
            vf_harness_proto::rollback::FileRollbackPreflight {
                anchor: None,
                tip: snapshot.head.unwrap(),
            },
        )
        .unwrap();
    assert!(plan.files.is_empty());
    assert!(plan.untracked.iter().any(|item| item.call_node_id == call));
    let first = snapshot
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult && node.call_node_id == Some(call))
        .unwrap();
    assert!(first.meta.as_ref().unwrap()["ui_details"]["sandbox"]["grant"].is_null());
    let mut history = h.kernel.subscribe(&h.addr, Cursor::After(0)).unwrap();
    assert!(result(&mut history).await.2["ui_details"]["sandbox"]["grant"].is_null());

    let mut next = h.prompt(&h.addr, "write", args).await;
    let (next_call, _, next_meta) = result(&mut next).await;
    let next_sandbox = &next_meta["ui_details"]["sandbox"];
    assert_ne!(next_sandbox["grant"]["fingerprint"], grant["fingerprint"]);
    assert_eq!(next_sandbox["policy"], sandbox["policy"]);
    h.action(
        &h.addr,
        "sandbox_keep_denied",
        json!({"call_node_id": next_call}),
    )
    .await
    .unwrap();
    done(&mut next).await;
    let snapshot = h.kernel.snapshot(&h.addr).unwrap();
    let denials = snapshot
        .nodes
        .iter()
        .filter(|node| node.kind == NodeKind::ToolResult && node.call_node_id == Some(next_call))
        .count();
    assert_eq!(denials, 1);
}

#[tokio::test]
async fn a_session_asks_only_while_a_sandbox_offer_parks_one_of_its_branches() {
    if !require_native() {
        return;
    }
    let h = Harness::new(tempfile::tempdir().unwrap(), None).await;
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().canonicalize().unwrap().join("one.txt");
    let status = || h.kernel.list_sessions(&SessionQuery::default()).unwrap().sessions[0].status;
    let set_run = |from: &str, to: &str| {
        let conn = rusqlite::Connection::open(h._data.path().join("harness.sqlite")).unwrap();
        assert_eq!(conn.execute("UPDATE run SET status = ?2 WHERE status = ?1", [from, to]).unwrap(), 1);
    };
    let mut addr = h.addr.clone();
    for (revision, answer) in ["sandbox_keep_denied", "sandbox_allow_once", "cancel"].into_iter().enumerate() {
        let mut run = h.prompt(&addr, "write", json!({"path": target, "content": "x"})).await;
        let (call, _, meta) = result(&mut run).await;
        assert_eq!(status(), SessionStatus::AsksYou, "{answer}");
        // A rename reads the row inside its write transaction.
        let renamed = h
            .kernel
            .update_session(&addr.session, serde_json::from_value(json!({"expected_meta_rev": revision, "title": answer})).unwrap())
            .unwrap();
        assert_eq!(renamed.status, SessionStatus::AsksYou, "{answer}");
        set_run("parked", "running");
        assert_eq!(status(), SessionStatus::Running, "an offer whose run still works asks nothing");
        set_run("running", "parked");
        if answer == "cancel" {
            h.kernel.dispatch(KernelCommand::Cancel { addr: addr.clone() }).await.unwrap();
            event(&mut run, |event| matches!(event, ServerEvent::RunState { phase: RunPhase::Aborted | RunPhase::Interrupted, .. })).await;
        } else {
            let grant = &meta["ui_details"]["sandbox"]["grant"];
            h.action(&addr, answer, json!({"call_node_id": call, "grant": grant})).await.unwrap();
            assert_ne!(status(), SessionStatus::AsksYou, "{answer} ends the wait");
            done(&mut run).await;
        }
        assert!(!matches!(status(), SessionStatus::AsksYou | SessionStatus::Running), "{answer}");
        if revision == 0 {
            let fork = KernelCommand::Fork { addr: addr.clone(), op: h.op(), at: call, name: "side".to_owned() };
            addr.branch = h.kernel.dispatch(fork).await.unwrap().branch.unwrap();
        }
    }
}

#[tokio::test]
async fn protected_reads_are_exact_and_advisory_and_failed_runs_cannot_elevate() {
    if !require_native() {
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let protected_root = tempfile::tempdir().unwrap();
    let protected = protected_root
        .path()
        .canonicalize()
        .unwrap()
        .join("sensitive");
    fs::create_dir(&protected).unwrap();
    let file = protected.join("one.txt");
    fs::write(&file, "fixture secret").unwrap();
    let mut policy = SandboxPolicy::read_only();
    policy
        .denied_read_paths
        .push(protected.to_str().unwrap().into());
    let h = Harness::new(workspace, Some(policy)).await;
    let root = h.workspace.path().canonicalize().unwrap();
    std::os::unix::fs::symlink(&protected, root.join("link")).unwrap();

    let mut run = h
        .prompt(&h.addr, "read", json!({"path": "link/one.txt"}))
        .await;
    let (call, _, meta) = result(&mut run).await;
    let sandbox = &meta["ui_details"]["sandbox"];
    assert_eq!(sandbox["denials"][0]["protected"], true);
    assert_eq!(
        sandbox["grant"]["adds"],
        json!([{"kind": "read", "path": file}])
    );
    h.action(
        &h.addr,
        "sandbox_allow_once",
        json!({"call_node_id": call, "grant": sandbox["grant"]}),
    )
    .await
    .unwrap();
    let (_, payload, meta) = result(&mut run).await;
    assert_eq!(meta["is_error"], false, "{payload}");
    assert_eq!(payload, "fixture secret");
    assert_eq!(meta["ui_details"]["path"], "link/one.txt");
    assert_eq!(meta["ui_details"]["total_lines"], 1);
    assert_eq!(meta["ui_details"]["content"], payload);
    done(&mut run).await;

    for (tool, args) in [
        ("read", json!({"path": "link"})),
        (
            "write",
            json!({"path": root.join("new.txt"), "content": "blocked"}),
        ),
        (
            "bash",
            json!({"command": format!("LC_ALL=C /bin/cat '{}'", file.display())}),
        ),
    ] {
        let mut run = h.prompt(&h.addr, tool, args).await;
        let (call, output, meta) = result(&mut run).await;
        let sandbox = &meta["ui_details"]["sandbox"];
        assert_eq!(sandbox["kind"], "policy_denied", "{output}");
        assert_eq!(sandbox["policy"]["mode"], "read-only");
        assert!(sandbox["grant"].is_null());
        if tool == "bash" {
            assert!(sandbox["denials"][0].get("access").is_none());
        }
        assert!(
            h.action(
                &h.addr,
                "sandbox_allow_once",
                json!({"call_node_id": call, "grant": {}})
            )
            .await
            .is_err()
        );
        done(&mut run).await;
    }

    let invalid = SandboxPolicy {
        mode: SandboxMode::DangerFullAccess,
        ..SandboxPolicy::read_only()
    };
    let h = Harness::new(tempfile::tempdir().unwrap(), Some(invalid)).await;
    let mut run = h
        .prompt(&h.addr, "bash", json!({"command": "touch should-not-run"}))
        .await;
    let (call, _, meta) = result(&mut run).await;
    let sandbox = &meta["ui_details"]["sandbox"];
    assert_eq!(sandbox["kind"], "sandbox_failure");
    assert_eq!(sandbox["error"], "policy_invalid");
    assert!(sandbox["grant"].is_null());
    assert!(
        h.action(
            &h.addr,
            "sandbox_allow_once",
            json!({"call_node_id": call, "grant": {}})
        )
        .await
        .is_err()
    );
    assert!(!h.workspace.path().join("should-not-run").exists());
    assert_ne!(default_backend().kind(), SandboxKind::Unavailable);
    done(&mut run).await;
}

#[tokio::test]
async fn acp_sandbox_denial_finishes_the_prompt_without_a_grant_action() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};

    async fn request(
        input: &mut DuplexStream,
        output: &mut BufReader<DuplexStream>,
        id: i64,
        method: &str,
        params: Value,
    ) -> Value {
        let request = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        input
            .write_all(format!("{request}\n").as_bytes())
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let mut line = String::new();
                assert_ne!(output.read_line(&mut line).await.unwrap(), 0);
                let frame: Value = serde_json::from_str(&line).unwrap();
                if frame["id"] == id {
                    assert!(frame.get("error").is_none(), "{frame}");
                    return frame["result"].clone();
                }
                assert_ne!(frame["method"], "session/request_permission");
            }
        })
        .await
        .unwrap()
    }

    let h = Harness::new(tempfile::tempdir().unwrap(), None).await;
    let external = tempfile::tempdir().unwrap();
    let target = external.path().join("external.txt");
    fs::write(&target, "outside the workspace").unwrap();
    h.model.calls.lock().unwrap().push_back(ToolCallReq {
        call_id: "external-read".to_owned(),
        name: "read".to_owned(),
        args: json!({"path": target}),
        thought: None,
    });

    let (mut input, agent_input) = tokio::io::duplex(4096);
    let (agent_output, output) = tokio::io::duplex(4096);
    let mut output = BufReader::new(output);
    let serve = tokio::spawn(vf_harness::front::acp::serve(
        h.kernel.clone(),
        BufReader::new(agent_input),
        agent_output,
    ));
    request(
        &mut input,
        &mut output,
        1,
        "initialize",
        json!({"protocolVersion": 1}),
    )
    .await;
    let session = request(
        &mut input,
        &mut output,
        2,
        "session/new",
        json!({"cwd": h.workspace.path(), "mcpServers": []}),
    )
    .await;
    let result = request(&mut input, &mut output, 3, "session/prompt",
        json!({"sessionId": session["sessionId"], "prompt":[{"type":"text", "text":"Read the fixture"}]})).await;
    assert_eq!(result["stopReason"], "end_turn");
    {
        let requests = h.model.requests.lock().unwrap();
        assert!(
            requests
                .iter()
                .flat_map(|req| &req.messages)
                .any(|message| {
                    matches!(message, Message::ToolResult { content, is_error: true, .. }
            if content.contains("permitted roots"))
                })
        );
    }
    drop(input);
    serve.await.unwrap().unwrap();
}

#[tokio::test]
async fn a_failed_or_cancelled_trust_does_not_persist_an_entry() {
    if !require_native() {
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let directory = plugin(workspace.path());
    let manifest = workspace.path().join(&directory).join("plugin.toml");
    let worker = workspace.path().join(&directory).join("worker");
    fs::write(&manifest, MANIFEST.replace("repo.check", "write")).unwrap();
    fs::write(&worker, WORKER.replace("repo.check", "write")).unwrap();
    let h = Harness::new(workspace, None).await;
    let conflict = PluginPreview::read(h.workspace.path(), &directory).unwrap();
    let id = &conflict.manifest.id;
    let mut events = h.kernel.subscribe(&h.addr, Cursor::Live).unwrap();
    let input = json!({"plugin_id": id, "content_hash": conflict.content_hash});
    assert!(h.action(&h.addr, "trust_plugin", input).await.is_err());
    let outcome = event(&mut events, |ev| matches!(ev,
        ServerEvent::DocPatch { scope, value, .. } if scope == "plugin_reload" && value["status"] == "failed"
    )).await;
    assert!(
        matches!(outcome, ServerEvent::DocPatch { value, .. } if value["report"]["failed_stage_index"] == 3)
    );
    assert!(
        !h.trust
            .is_trusted(h.workspace.path(), id, &conflict.content_hash)
            .unwrap()
    );
    assert!(h.registry.plugin_doc(h.workspace.path(), id).is_none());

    fs::write(&manifest, MANIFEST).unwrap();
    // The worker stops itself, so the reload waits until it is cancelled.
    fs::write(&worker, "#!/bin/sh\nkill -STOP $$\n").unwrap();
    let pending = PluginPreview::read(h.workspace.path(), &directory).unwrap();
    let op = h.op();
    let command = |name: &str| KernelCommand::Action {
        addr: h.addr.clone(),
        op: if name == "trust_plugin" {
            op.clone()
        } else {
            h.op()
        },
        instance: "host".to_owned(),
        view_revision: h.kernel.view_revision(&h.addr).unwrap(),
        action_id: name.to_owned(),
        input: json!({"plugin_id": id, "content_hash": pending.content_hash, "op_id": op.0}),
    };
    let (trust, ()) = tokio::join!(h.kernel.dispatch(command("trust_plugin")), async {
        event(&mut events, |ev| matches!(ev,
                ServerEvent::DocPatch { scope, value, .. } if scope == "plugin_reload" && value["status"] == "reloading"
            )).await;
        let input = json!({"plugin_id": id, "content_hash": pending.content_hash});
        assert!(matches!(
            h.action(&h.addr, "trust_plugin", input).await,
            Err(KernelError::HostActionFailed(message)) if message.contains("plugin reload already started")
        ));
        h.kernel
            .dispatch(command("cancel_plugin_trust"))
            .await
            .unwrap();
    },);
    assert!(matches!(
        trust,
        Err(KernelError::HostActionFailed(message)) if message.contains("plugin reload cancelled")
    ));
    assert!(
        !h.trust
            .is_trusted(h.workspace.path(), id, &pending.content_hash)
            .unwrap()
    );
    assert!(h.registry.plugin_doc(h.workspace.path(), id).is_none());
}

#[tokio::test(start_paused = true)]
async fn short_handshake_timeout_rejects_stalled_worker_without_persisting_trust() {
    if !require_native() {
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let directory = plugin(workspace.path());
    let worker = workspace.path().join(&directory).join("worker");
    assert!(
        std::process::Command::new("mkfifo")
            .arg(workspace.path().join("handshake-release"))
            .status()
            .unwrap()
            .success()
    );
    // The host closes stdin after initialize. Hold the reply pipe open on a separate FIFO.
    fs::write(&worker, "#!/bin/sh\nIFS= read -r request || exit 1\nIFS= read -r release < handshake-release\n")
        .unwrap();
    let h = Harness::with_handshake_timeout(workspace, None, Some(Duration::from_millis(80))).await;
    let preview = PluginPreview::read(h.workspace.path(), &directory).unwrap();
    let id = &preview.manifest.id;
    let input = json!({"plugin_id": id, "content_hash": preview.content_hash});
    let error = h.action(&h.addr, "trust_plugin", input).await.unwrap_err();
    assert!(
        matches!(&error, KernelError::HostActionFailed(message)
            if message.contains("plugin handshake exceeded its budget")),
        "{error}"
    );
    assert!(
        !h.trust
            .is_trusted(h.workspace.path(), id, &preview.content_hash)
            .unwrap()
    );
    assert!(h.registry.plugin_doc(h.workspace.path(), id).is_none());
}

/// Runs the shell command as is, so one script gives the same outcome on every platform.
struct Passthrough;

impl SandboxProvider for Passthrough {
    fn prepare(&self, input: ProviderRequest<'_>) -> Result<ProviderLaunch, SandboxError> {
        Ok(ProviderLaunch {
            program: "/usr/bin/env".into(),
            args: std::iter::once(input.program.to_str().unwrap().to_owned())
                .chain(input.args.iter().cloned())
                .collect(),
            policy: input.policy.clone(),
        })
    }
}

fn normalize_sandbox_fixture(value: &mut Value, names: &[(String, &str)]) {
    match value {
        Value::String(text) => {
            for (from, to) in names {
                *text = text.replace(from, to);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| normalize_sandbox_fixture(item, names)),
        Value::Object(fields) => {
            let id = fields.get("id").and_then(Value::as_i64).unwrap_or(0);
            for (key, value) in fields {
                match key.as_str() {
                    "fingerprint" => *value = json!("0123456789abcdef".repeat(4)),
                    "backend" => *value = json!("seatbelt"),
                    "duration_ms" => *value = json!(120),
                    "owner" | "turn_key" if value.is_string() => *value = json!("fixture"),
                    _ if key.ends_with("_ms") && value.is_number() => *value = json!(1_781_532_000_000 + 1000 * id),
                    _ => normalize_sandbox_fixture(value, names),
                }
            }
        }
        _ => {}
    }
}

#[tokio::test]
async fn sandbox_outcomes_match_the_web_protocol_fixture() {
    let home = tempfile::tempdir().unwrap();
    let home_path = home.path().canonicalize().unwrap();
    fs::create_dir(home_path.join(".ssh")).unwrap();
    fs::write(home_path.join(".ssh/config"), "fixture").unwrap();
    let cache = home_path.join(".local/share/demo-tool/workspaces/release-checklist/cache");
    fs::create_dir_all(&cache).unwrap();
    let write = json!({"path": cache.join("index-of-reviewed-files.json"), "content": "[]"});

    let workspace = tempfile::tempdir().unwrap();
    let root = workspace.path().canonicalize().unwrap();
    for (script, line, code) in [
        ("sync-cache.sh", "touch: /usr/local/share/demo-tool: Operation not permitted", 1),
        ("publish-notes.sh", "the runner lost its connection", PROVIDER_RUNNER_FAILURE_CODE),
    ] {
        fs::write(root.join(script), format!("echo '{line}' >&2\nexit {code}\n")).unwrap();
    }
    let mut policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
    policy.denied_read_paths.push(home_path.join(".ssh").to_str().unwrap().into());
    let backend = Arc::new(ProviderBackend::new(SandboxKind::Container, Passthrough).unwrap());
    let h = Harness::with_tools(workspace, core_tools_with_sandbox_backend(Some(policy), backend), None).await;
    let snapshot = |addr: &SessionAddr| serde_json::to_value(h.kernel.snapshot(addr).unwrap()).unwrap();

    let mut run = h.prompt(&h.addr, "write", write.clone()).await;
    let (call, _, _) = result(&mut run).await;
    let waiting = snapshot(&h.addr);
    h.action(&h.addr, "sandbox_keep_denied", json!({"call_node_id": call})).await.unwrap();
    let kept = event(&mut run, |event| {
        matches!(event, ServerEvent::DocPatch { scope, .. } if scope == "tool_live")
    })
    .await;
    done(&mut run).await;
    let mut run = h.prompt(&h.addr, "bash", json!({"command": "sh sync-cache.sh"})).await;
    result(&mut run).await;
    done(&mut run).await;
    let mut run = h.prompt(&h.addr, "write", write).await;
    let (call, _, meta) = result(&mut run).await;
    let grant = &meta["ui_details"]["sandbox"]["grant"];
    h.action(&h.addr, "sandbox_allow_once", json!({"call_node_id": call, "grant": grant})).await.unwrap();
    done(&mut run).await;
    let settled = snapshot(&h.addr);

    let mut addrs = vec![h.addr.clone()];
    for _ in 0..2 {
        addrs.push(h.kernel.open(root.clone(), HostInjection::default()).await.unwrap());
    }
    let mut run = h.prompt(&addrs[1], "read", json!({"path": home_path.join(".ssh/config")})).await;
    result(&mut run).await;
    let protected = snapshot(&addrs[1]);
    let mut run = h.prompt(&addrs[2], "bash", json!({"command": "sh publish-notes.sh"})).await;
    result(&mut run).await;
    done(&mut run).await;
    let failed = snapshot(&addrs[2]);

    let mut fixture = json!({
        "waiting": waiting, "kept": kept, "settled": settled, "protected": protected, "failed": failed,
    });
    let mut names = vec![
        (root.to_str().unwrap().to_owned(), "/Users/dev/notes"),
        (home_path.to_str().unwrap().to_owned(), "/Users/dev"),
    ];
    names.extend(std::env::var("HOME").ok().map(|home| (home, "/home/dev")));
    names.extend(addrs.iter().zip(["sandbox-1", "sandbox-2", "sandbox-3"]).map(|(addr, name)| (addr.session.clone(), name)));
    normalize_sandbox_fixture(&mut fixture, &names);
    let rendered = format!("{}\n", serde_json::to_string_pretty(&fixture).unwrap());
    if let Some(dir) = std::env::var_os("VF_SANDBOX_FIXTURE_DIR") {
        fs::write(PathBuf::from(dir).join("sandbox-protocol.json"), rendered).unwrap();
    } else {
        assert_eq!(rendered, include_str!("../../../web/fixtures/sandbox-protocol.json"));
    }
}
