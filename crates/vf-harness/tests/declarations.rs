//! Contracts for declarative UI contributions published to a session.

use std::fs;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use vf_harness::ext::manifest::Manifest;
use vf_harness::ext::reload::PluginHost;
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{
    Cursor, EventStream, HostInjection, KernelConfig, KernelError, SessionKernel,
};
use vf_harness::sandbox::{SandboxMode, SandboxPolicy};
use vf_harness_proto::events::{KernelCommand, ServerEvent};
use vf_harness_proto::tree::{OpId, SessionAddr};

const PLUGIN: &str = r##"
id = "repo.declarations"
version = "1"

[capabilities]
commands = ["audit"]

[[command]]
name = "audit"
description = "Review the current changes"
template = 'Review ${$doc.args}'

[[keybinding]]
chord = "Mod+Alt+J"
command = "audit"
"##;

struct FixtureModel;

impl Model for FixtureModel {
    fn family(&self) -> &str {
        "fixture"
    }

    fn complete<'a>(
        &'a self,
        _request: ModelRequest,
        _sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async { Ok(ModelTurn::default()) })
    }
}

struct Fixture {
    _data: TempDir,
    workspace: TempDir,
    kernel: SessionKernel,
    trust: Arc<TrustStore>,
    addr: SessionAddr,
}

impl Fixture {
    async fn open(with_surface: bool) -> Self {
        let data = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let plugin = workspace.path().join(".vf");
        fs::create_dir(&plugin).unwrap();
        fs::write(plugin.join("plugin.toml"), PLUGIN).unwrap();
        if with_surface {
            let surfaces = plugin.join("surfaces");
            fs::create_dir(&surfaces).unwrap();
            fs::write(surfaces.join("panel.html"), "<p>Fixture</p>").unwrap();
        }
        let trust = Arc::new(TrustStore::default());
        let host = Arc::new(PluginHost::new(trust.clone(), SandboxPolicy::read_only()));
        let kernel = SessionKernel::start_with_plugin_host(
            KernelConfig {
                data_dir: data.path().into(),
                model: Arc::new(FixtureModel),
                registry: Arc::new(Registry::new(Vec::new())),
                streams: None,
                log_poll: None,
            },
            host,
        )
        .unwrap();
        let addr = kernel
            .open(
                workspace.path().to_owned(),
                HostInjection {
                    system_prompt: Some("Declaration fixture".into()),
                    ..HostInjection::default()
                },
            )
            .await
            .unwrap();
        Self {
            _data: data,
            workspace,
            kernel,
            trust,
            addr,
        }
    }

    fn registration(&self) -> Value {
        self.kernel.snapshot(&self.addr).unwrap().plugins.remove(0)
    }

    async fn action(&self, op: &str, name: &str, input: Value) {
        self.kernel
            .dispatch(KernelCommand::Action {
                addr: self.addr.clone(),
                op: OpId(op.into()),
                instance: "host".into(),
                view_revision: self.kernel.view_revision(&self.addr).unwrap(),
                action_id: name.into(),
                input,
            })
            .await
            .unwrap();
    }
}

fn assert_declarations(value: &Value) {
    assert_eq!(value["commands"][0]["name"], "audit");
    assert_eq!(value["keybindings"][0]["command"], "audit");
}

fn assert_no_declarations(value: &Value) {
    assert!(value["commands"].as_array().is_none_or(Vec::is_empty));
    assert!(value["keybindings"].as_array().is_none_or(Vec::is_empty));
}

async fn next_registration(events: &mut EventStream) -> Value {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let event = events.next().await.expect("session stream closed");
            if let ServerEvent::DocPatch { scope, value, .. } = event.ev
                && scope == "plugin_trust"
            {
                return value;
            }
        }
    })
    .await
    .expect("missing plugin registration")
}

async fn next_successful_reload(events: &mut EventStream) -> Value {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let event = events.next().await.expect("session stream closed");
            if let ServerEvent::DocPatch { scope, value, .. } = event.ev
                && scope == "plugin_reload"
                && value["status"] == "succeeded"
            {
                return value;
            }
        }
    })
    .await
    .expect("missing successful reload")
}

#[tokio::test]
async fn retry_reports_only_the_requested_active_version() {
    #[derive(Clone, Copy, Debug)]
    enum Source {
        Same,
        Updated,
        Removed,
        FailingSelfTest,
    }

    for source in [
        Source::Same,
        Source::Updated,
        Source::Removed,
        Source::FailingSelfTest,
    ] {
        let fixture = Fixture::open(false).await;
        let manifest = fixture.workspace.path().join(".vf/plugin.toml");
        fixture
            .kernel
            .refresh_workspace_plugins(&fixture.addr)
            .await
            .unwrap();
        let initial = fixture.kernel.snapshot(&fixture.addr).unwrap();
        let hash = initial.plugins[0]["content_hash"].clone();
        let mut events = fixture
            .kernel
            .subscribe(&fixture.addr, Cursor::Live)
            .unwrap();
        match source {
            Source::Same => {}
            Source::Updated => fs::write(
                &manifest,
                PLUGIN.replace("Review the current changes", "Review updated changes"),
            )
            .unwrap(),
            Source::Removed => fs::remove_file(&manifest).unwrap(),
            Source::FailingSelfTest => fs::write(
                &manifest,
                format!(
                    r#"{PLUGIN}
[[self_test]]
kind = "rule"
point = "pre_tool"
input = {{}}
decision = "deny"
"#
                ),
            )
            .unwrap(),
        }
        let result = fixture
            .kernel
            .dispatch(KernelCommand::Action {
                addr: fixture.addr.clone(),
                op: OpId("retry-plugin".into()),
                instance: "host".into(),
                view_revision: initial.view_revision,
                action_id: "retry_plugin".into(),
                input: json!({"plugin_id": "repo.declarations", "content_hash": hash}),
            })
            .await;
        if matches!(source, Source::Same) {
            result.unwrap();
            let receipt = next_successful_reload(&mut events).await;
            assert_eq!(receipt["content_hash"], hash);
            continue;
        }

        assert!(
            matches!(result, Err(KernelError::HostActionFailed(ref message))
            if message == "stale: plugin version is not active"),
            "{source:?}: {result:?}"
        );
        let current = fixture.kernel.snapshot(&fixture.addr).unwrap();
        match source {
            Source::Updated => assert_ne!(current.plugins[0]["content_hash"], hash),
            Source::Removed => assert!(current.plugins.is_empty()),
            Source::FailingSelfTest => assert_eq!(current.plugins[0]["content_hash"], hash),
            Source::Same => unreachable!(),
        }
        let mut seq = initial.last_seq;
        let mut rollback = false;
        tokio::time::timeout(Duration::from_secs(5), async {
            while seq < current.last_seq {
                let event = events.next().await.expect("session stream closed");
                seq = event.seq.expect("durable event");
                if let ServerEvent::DocPatch { scope, value, .. } = event.ev
                    && scope == "plugin_reload"
                {
                    assert_ne!(value["status"], "succeeded", "{source:?}: {value}");
                    rollback |= value["status"] == "failed" && value["good_hash"] == hash;
                }
            }
        })
        .await
        .expect("missing durable events after retry");
        assert_eq!(rollback, matches!(source, Source::FailingSelfTest));
    }
}

#[test]
fn manifest_checks_declaration_templates_and_keybinding_targets() {
    let manifest = Manifest::parse(PLUGIN).unwrap();
    assert_eq!(manifest.commands[0].name, "audit");
    for (source, pointer) in [
        (
            PLUGIN.replace("${$doc.args}", "${$invalid}"),
            "/command/0/template",
        ),
        (
            PLUGIN.replace("command = \"audit\"", "command = \"unknown\""),
            "/keybinding/0/command",
        ),
    ] {
        assert_eq!(Manifest::parse(&source).unwrap_err().pointer, pointer);
    }
}

#[tokio::test]
async fn trust_summary_agrees_with_the_effective_tool_write_roots() {
    let outside = tempfile::tempdir().unwrap();
    let no_root = SandboxPolicy {
        mode: SandboxMode::WorkspaceWrite,
        ..SandboxPolicy::read_only()
    };
    let outside =
        SandboxPolicy::workspace_write(outside.path().canonicalize().unwrap().to_str().unwrap());
    for (policy, mode) in [
        (no_root, "Read only"),
        (SandboxPolicy::danger_full_access(), "Workspace write"),
        (outside, "Read only"),
    ] {
        let data = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let plugin = workspace.path().join(".vf");
        fs::create_dir(&plugin).unwrap();
        fs::write(plugin.join("worker"), "fixture worker bytes").unwrap();
        fs::write(
            plugin.join("plugin.toml"),
            r#"
id = "repo.tool"
version = "1"
run = ["./worker"]

[capabilities]
tools = ["repo.tool"]
sandbox = "workspace-write"
"#,
        )
        .unwrap();
        let host = Arc::new(PluginHost::new(Arc::new(TrustStore::default()), policy));
        let kernel = SessionKernel::start_with_plugin_host(
            KernelConfig {
                data_dir: data.path().into(),
                model: Arc::new(FixtureModel),
                registry: Arc::new(Registry::new(Vec::new())),
                streams: None,
                log_poll: None,
            },
            host,
        )
        .unwrap();
        let addr = kernel
            .open(workspace.path().to_owned(), HostInjection::default())
            .await
            .unwrap();
        let registration = kernel.snapshot(&addr).unwrap().plugins.remove(0);
        assert_eq!(registration["needs_trust"], true);
        assert_eq!(registration["capabilities"], json!(["tools"]));
        assert!(registration["permissions"].as_array().unwrap().contains(
            &json!({"verb": "Adds", "detail": "repo.tool", "risk": "plain"})
        ));
        assert_eq!(
            registration["sandbox_summary"],
            format!("Runs inside the OS sandbox. {mode}. Network off.")
        );
    }
}

#[tokio::test]
async fn declarations_follow_session_disable_and_manifest_removal() {
    let fixture = Fixture::open(false).await;
    let other_workspace = tempfile::tempdir().unwrap();
    let other_addr = fixture
        .kernel
        .open(other_workspace.path().to_owned(), HostInjection::default())
        .await
        .unwrap();
    assert!(
        fixture
            .kernel
            .snapshot(&other_addr)
            .unwrap()
            .plugins
            .is_empty()
    );
    assert_declarations(&fixture.registration());
    let mut events = fixture
        .kernel
        .subscribe(&fixture.addr, Cursor::Live)
        .unwrap();

    fixture
        .action(
            "disable-ui",
            "toggle_plugin_disabled",
            json!({"plugin_id": "repo.declarations", "disabled": true}),
        )
        .await;
    let disabled = next_registration(&mut events).await;
    assert_eq!(disabled["disabled"], true);
    assert_no_declarations(&disabled);
    assert_eq!(fixture.registration(), disabled);

    fixture
        .action(
            "enable-ui",
            "toggle_plugin_disabled",
            json!({"plugin_id": "repo.declarations", "disabled": false}),
        )
        .await;
    assert_declarations(&fixture.registration());
    let enabling = next_registration(&mut events).await;
    assert_eq!(enabling["disabled"], false);
    assert_declarations(&enabling);

    let mut events = fixture
        .kernel
        .subscribe(&fixture.addr, Cursor::Live)
        .unwrap();
    fs::remove_file(fixture.workspace.path().join(".vf/plugin.toml")).unwrap();
    fixture
        .kernel
        .refresh_workspace_plugins(&fixture.addr)
        .await
        .unwrap();
    assert_eq!(next_registration(&mut events).await["removed"], true);
    assert!(
        fixture
            .kernel
            .snapshot(&fixture.addr)
            .unwrap()
            .plugins
            .is_empty()
    );
}

#[tokio::test]
async fn enabling_publishes_only_the_current_hash_to_registered_branches() {
    for refresh_while_disabled in [false, true] {
        let fixture = Fixture::open(false).await;
        let original = fixture.registration()["content_hash"].clone();
        let head = fixture
            .kernel
            .snapshot(&fixture.addr)
            .unwrap()
            .head
            .unwrap();
        let fork = fixture
            .kernel
            .dispatch(KernelCommand::Fork {
                addr: fixture.addr.clone(),
                op: OpId("fork-ui".into()),
                at: head,
                name: "alternate".into(),
            })
            .await
            .unwrap()
            .branch
            .unwrap();
        let alternate = SessionAddr {
            session: fixture.addr.session.clone(),
            branch: fork,
        };
        fixture
            .kernel
            .refresh_workspace_plugins(&alternate)
            .await
            .unwrap();
        let mut primary_events = fixture
            .kernel
            .subscribe(&fixture.addr, Cursor::Live)
            .unwrap();
        let mut alternate_events = fixture.kernel.subscribe(&alternate, Cursor::Live).unwrap();
        fixture
            .action(
                "disable-ui",
                "toggle_plugin_disabled",
                json!({"plugin_id": "repo.declarations", "disabled": true}),
            )
            .await;
        for events in [&mut primary_events, &mut alternate_events] {
            let value = next_registration(events).await;
            assert_eq!(value["disabled"], true);
            assert_no_declarations(&value);
        }
        fs::write(
            fixture.workspace.path().join(".vf/plugin.toml"),
            PLUGIN.replace("current changes", "new changes"),
        )
        .unwrap();
        if refresh_while_disabled {
            fixture
                .kernel
                .refresh_workspace_plugins(&alternate)
                .await
                .unwrap();
            for (addr, events) in [
                (&fixture.addr, &mut primary_events),
                (&alternate, &mut alternate_events),
            ] {
                let value = next_registration(events).await;
                assert_eq!(value["disabled"], true);
                assert_ne!(value["content_hash"], original);
                assert_no_declarations(&value);
                assert_eq!(
                    fixture.kernel.snapshot(addr).unwrap().plugins.remove(0),
                    value
                );
            }
        }
        for addr in [&fixture.addr, &alternate] {
            let value = fixture.kernel.snapshot(addr).unwrap().plugins.remove(0);
            assert_eq!(value["disabled"], true);
            assert_no_declarations(&value);
        }
        fixture
            .action(
                "enable-ui",
                "toggle_plugin_disabled",
                json!({"plugin_id": "repo.declarations", "disabled": false}),
            )
            .await;
        for (addr, events) in [
            (&fixture.addr, &mut primary_events),
            (&alternate, &mut alternate_events),
        ] {
            let value = next_registration(events).await;
            assert_eq!(value["disabled"], false);
            assert_ne!(value["content_hash"], original);
            assert_eq!(
                value["commands"][0]["description"],
                "Review the new changes"
            );
            assert_eq!(
                fixture.kernel.snapshot(addr).unwrap().plugins.remove(0),
                value
            );
        }
    }
}

#[tokio::test]
async fn declarations_follow_the_granted_hash_and_revocation() {
    let fixture = Fixture::open(true).await;
    let preview = fixture.registration();
    assert_eq!(preview["needs_trust"], true);
    assert_no_declarations(&preview);

    let mut events = fixture
        .kernel
        .subscribe(&fixture.addr, Cursor::Live)
        .unwrap();
    fixture
        .action(
            "trust-ui",
            "trust_plugin",
            json!({"plugin_id": preview["plugin_id"], "content_hash": preview["content_hash"]}),
        )
        .await;
    assert_declarations(&next_registration(&mut events).await);
    assert_declarations(&fixture.registration());

    let path = fixture.workspace.path().join(".vf/plugin.toml");
    fs::write(&path, PLUGIN.replace("current changes", "latest changes")).unwrap();
    fixture
        .kernel
        .refresh_workspace_plugins(&fixture.addr)
        .await
        .unwrap();
    let changed = next_registration(&mut events).await;
    assert_eq!(changed["needs_trust"], true);
    assert_ne!(changed["content_hash"], preview["content_hash"]);
    assert_no_declarations(&changed);

    fs::write(&path, PLUGIN).unwrap();
    fixture
        .kernel
        .refresh_workspace_plugins(&fixture.addr)
        .await
        .unwrap();
    assert_declarations(&next_registration(&mut events).await);
    fixture
        .trust
        .revoke(fixture.workspace.path(), "repo.declarations")
        .unwrap();
    fixture
        .kernel
        .refresh_workspace_plugins(&fixture.addr)
        .await
        .unwrap();
    let revoked = next_registration(&mut events).await;
    assert_eq!(revoked["needs_trust"], true);
    assert_no_declarations(&revoked);
    assert_no_declarations(&fixture.registration());
}
