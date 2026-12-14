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

[theme.colors]
card = "#276089"

[theme.geometry]
radius-card = 12

[[command]]
name = "review"
description = "Review the current changes"
template = 'Review ${$doc.args}'

[[keybinding]]
chord = "Mod+Alt+J"
command = "review"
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
    assert_eq!(value["commands"][0]["name"], "review");
    assert_eq!(value["theme"]["colors"]["card"], "#276089");
    assert_eq!(value["keybindings"][0]["command"], "review");
}

fn assert_no_declarations(value: &Value) {
    assert!(value["commands"].as_array().is_none_or(Vec::is_empty));
    assert!(value["theme"].is_null());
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
async fn retry_reports_only_the_requested_active_theme_version() {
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
        let original = PLUGIN.replace(
            "[theme.colors]\n",
            "[theme.colors]\nfixture-token = \"#010203\"\n",
        );
        fs::write(&manifest, &original).unwrap();
        fixture
            .kernel
            .refresh_workspace_plugins(&fixture.addr)
            .await
            .unwrap();
        let initial = fixture.kernel.snapshot(&fixture.addr).unwrap();
        let hash = initial.plugins[0]["content_hash"].clone();
        let diagnostics =
            fixture.kernel.recovery_plugins(&fixture.addr).unwrap()[0]["theme_diagnostics"].clone();
        assert!(
            diagnostics
                .as_array()
                .is_some_and(|items| !items.is_empty())
        );
        let mut events = fixture
            .kernel
            .subscribe(&fixture.addr, Cursor::Live)
            .unwrap();
        match source {
            Source::Same => {}
            Source::Updated => fs::write(
                &manifest,
                original.replace("fixture-token", "updated-token"),
            )
            .unwrap(),
            Source::Removed => fs::remove_file(&manifest).unwrap(),
            Source::FailingSelfTest => fs::write(
                &manifest,
                format!(
                    r#"{original}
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
                op: OpId("retry-theme".into()),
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
            assert_eq!(receipt["theme_diagnostics"], diagnostics);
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
        assert!(
            fixture
                .kernel
                .recovery_theme_log(&fixture.addr)
                .unwrap()
                .is_empty()
        );
    }
}

#[tokio::test]
async fn theme_self_checks_are_bounded_and_recoverable_after_removal() {
    let fixture = Fixture::open(false).await;
    let manifest = fixture.workspace.path().join(".vf/plugin.toml");
    let mut events = fixture
        .kernel
        .subscribe(&fixture.addr, Cursor::Live)
        .unwrap();
    assert!(
        fixture
            .kernel
            .recovery_theme_log(&fixture.addr)
            .unwrap()
            .is_empty()
    );

    let unknown_tokens = (0..40)
        .map(|idx| format!("unknown-{idx:02} = \"#112233\"\n"))
        .collect::<String>();
    fs::write(
        &manifest,
        PLUGIN.replace(
            "[theme.colors]\n",
            &format!("[theme.colors]\n{unknown_tokens}"),
        ),
    )
    .unwrap();
    fixture.action(
        "reload-many-theme-tokens", "reload_plugin",
        json!({"plugin_id": "repo.declarations", "content_hash": fixture.registration()["content_hash"]}),
    ).await;
    let first = next_successful_reload(&mut events).await;
    let first_hash = first["content_hash"].clone();
    let first_diagnostics = first["theme_diagnostics"].as_array().unwrap();
    assert_eq!(first_diagnostics.len(), 64);
    for mode in ["light", "dark"] {
        assert_eq!(
            first_diagnostics
                .iter()
                .filter(|diag| diag["theme"] == mode)
                .count(),
            32
        );
    }

    let private_override = "fixture-value-never-logged";
    let updated = PLUGIN
        .replace(
            "[theme.colors]\n",
            &format!("[theme.colors]\npaper = \"{private_override}\"\n"),
        )
        .replace(
            "radius-card = 12",
            "radius-card = 12\npanel-bottom-height = 600\nhost-island-height = 64",
        );
    fs::write(&manifest, updated).unwrap();
    let recovery = fixture
        .kernel
        .recovery_plugins(&fixture.addr)
        .unwrap()
        .remove(0);
    fixture
        .action(
            "reload-updated-theme",
            "reload_plugin",
            json!({"plugin_id": "repo.declarations", "content_hash": first_hash}),
        )
        .await;
    let second = next_successful_reload(&mut events).await;
    let second_hash = second["content_hash"].clone();
    assert_ne!(first_hash, second_hash);
    assert_eq!(fixture.registration()["content_hash"], second_hash);
    assert_declarations(&fixture.registration());
    let diagnostics = second["theme_diagnostics"].as_array().unwrap();
    assert_eq!(second["theme_diagnostics"], recovery["theme_diagnostics"]);
    for mode in ["light", "dark"] {
        for (code, token) in [
            ("invalid_color", "paper"),
            ("token_locked", "host-island-height"),
            ("geometry_clamped", "panel-bottom-height"),
        ] {
            assert!(diagnostics.contains(&json!({"code": code, "token": token, "theme": mode})));
        }
    }
    assert!(
        diagnostics
            .iter()
            .all(|diag| diag.as_object().is_some_and(|fields| {
                fields.len() == 3
                    && ["code", "token", "theme"]
                        .iter()
                        .all(|key| diag.get(*key).is_some_and(Value::is_string))
            }))
    );
    assert!(!second.to_string().contains(private_override));
    assert!(!recovery.to_string().contains(private_override));

    let history = fixture.kernel.recovery_theme_log(&fixture.addr).unwrap();
    assert_eq!(history.len(), 50);
    assert!(
        history
            .iter()
            .take(diagnostics.len())
            .all(|entry| entry["content_hash"] == second_hash)
    );
    assert!(
        history
            .iter()
            .skip(diagnostics.len())
            .all(|entry| entry["content_hash"] == first_hash)
    );
    for entry in &history {
        assert_eq!(entry["plugin_id"], "repo.declarations");
        let time = entry["time"].as_str().unwrap();
        assert_eq!(time.len(), 8);
        assert_eq!(
            time.split(':').zip([24, 60, 60])
                .filter(|(part, max)| part.len() == 2 && part.parse::<u32>().is_ok_and(|n| n < *max))
                .count(),
            3
        );
    }
    let branch = fixture
        .kernel
        .dispatch(KernelCommand::Fork {
            addr: fixture.addr.clone(),
            op: OpId("fork-for-theme-history".into()),
            at: fixture
                .kernel
                .snapshot(&fixture.addr)
                .unwrap()
                .head
                .unwrap(),
            name: "alternate".into(),
        })
        .await
        .unwrap()
        .branch
        .unwrap();
    let alternate = SessionAddr {
        session: fixture.addr.session.clone(),
        branch,
    };
    assert_eq!(
        fixture.kernel.recovery_theme_log(&alternate).unwrap(),
        history
    );
    let other_workspace = tempfile::tempdir().unwrap();
    let other = fixture
        .kernel
        .open(other_workspace.path().to_owned(), HostInjection::default())
        .await
        .unwrap();
    assert!(
        fixture
            .kernel
            .recovery_theme_log(&other)
            .unwrap()
            .is_empty()
    );
    fs::remove_file(&manifest).unwrap();
    fixture
        .kernel
        .refresh_workspace_plugins(&fixture.addr)
        .await
        .unwrap();
    assert!(
        fixture
            .kernel
            .recovery_plugins(&fixture.addr)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        fixture.kernel.recovery_theme_log(&fixture.addr).unwrap(),
        history
    );
}

#[test]
fn manifest_checks_declaration_templates_and_keybinding_targets() {
    let manifest = Manifest::parse(PLUGIN).unwrap();
    assert_eq!(manifest.commands[0].name, "review");
    for (source, pointer) in [
        (
            PLUGIN.replace("${$doc.args}", "${$invalid}"),
            "/command/0/template",
        ),
        (
            PLUGIN.replace("command = \"review\"", "command = \"unknown\""),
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
levels = ["L1"]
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
