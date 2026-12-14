//! Lifecycle hook contracts for the real command and JavaScript carriers.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use vf_harness::builtin::{core_contributions, guard::PermissionMode};
use vf_harness::ext::breaker::Health;
use vf_harness::ext::hooks::{HookFailure, HookPoint};
use vf_harness::ext::loop_driver::{CoreReactDriver, Directive, DriverInput, DriverPhase};
use vf_harness::ext::reload::{PluginHost, PluginPreview, ReloadStage};
use vf_harness::ext::state::StateSnapshot;
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{BoxFuture, Contribution, Item, Origin, Registry, RegistrySnapshot};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{Cursor, HostInjection, KernelConfig, SessionKernel};
use vf_harness::sandbox::{
    PROVIDER_RUNNER_FAILURE_CODE, ProviderBackend, ProviderLaunch, ProviderRequest, SandboxError,
    SandboxKind, SandboxMode, SandboxPolicy, SandboxProvider, default_backend,
};
use vf_harness_proto::events::{ContentPart, KernelCommand, RunPhase, ServerEvent};
use vf_harness_proto::tree::{OpId, SessionAddr};

const BIN: &str = env!("CARGO_BIN_EXE_vesperforge-harness");

fn sandbox_available() -> bool {
    let backend = default_backend().kind();
    if backend == SandboxKind::LandlockSeccomp
        && !vf_harness::sandbox::linux::probe_landlock_abi().is_ok_and(|abi| abi >= 3)
    {
        assert!(
            std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_none(),
            "Landlock ABI 3 or later is required",
        );
        return false;
    }
    assert_ne!(backend, SandboxKind::Unavailable);
    true
}

struct Fixture {
    root: tempfile::TempDir,
    host: PluginHost,
    trust: Arc<TrustStore>,
    registry: Registry,
    addr: SessionAddr,
}

impl Fixture {
    fn new() -> Self {
        let trust = Arc::new(TrustStore::default());
        Self {
            root: tempfile::tempdir().unwrap(),
            host: PluginHost::new(trust.clone(), SandboxPolicy::read_only()).with_js_worker(BIN),
            trust,
            registry: Registry::new(vec![]),
            addr: SessionAddr {
                session: "fixture".into(),
                branch: "main".into(),
            },
        }
    }

    fn workspace(&self) -> &Path {
        self.root.path()
    }

    fn plugin(
        &self,
        directory: &str,
        id: &str,
        runner: &str,
        levels: &[&str],
        points: &[&str],
    ) -> PathBuf {
        let directory = self.workspace().join(directory);
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("plugin.toml"),
            format!(
                "id = {id:?}\nversion = \"1\"\n{runner}\n\n[capabilities]\nlevels = {levels:?}\npoints = {points:?}\n"
            ),
        )
        .unwrap();
        directory
    }

    fn command(
        &self,
        directory: &str,
        id: &str,
        levels: &[&str],
        points: &[&str],
        sandbox: Option<SandboxMode>,
        body: &str,
    ) -> PathBuf {
        let directory = self.plugin(directory, id, "run = [\"./worker\"]", levels, points);
        let mut capabilities = json!({ "points": points });
        if let Some(sandbox) = sandbox {
            let mode = json!(sandbox);
            capabilities["sandbox"] = mode.clone();
            let manifest = directory.join("plugin.toml");
            let declaration = fs::read_to_string(&manifest).unwrap();
            fs::write(manifest, format!("{declaration}sandbox = {mode}\n")).unwrap();
        }
        let worker = directory.join("worker");
        let handshake = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "capabilities": capabilities,
                "tools": [],
            },
        });
        fs::write(
            &worker,
            format!(
                r#"#!/bin/sh
IFS= read -r frame || exit 2
case "$frame" in
    *'"method":"initialize"'*) printf '%s\n' '{handshake}' ;;
    {body}
    *) exit 3 ;;
esac
"#
            ),
        )
        .unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o500)).unwrap();
        directory
    }

    fn javascript(
        &self,
        directory: &str,
        id: &str,
        levels: &[&str],
        points: &[&str],
        body: &str,
    ) -> PathBuf {
        let directory = self.plugin(directory, id, "entry = \"plugin.js\"", levels, points);
        fs::write(
            directory.join("plugin.js"),
            format!(
                "exports.capabilities = {{ points: {} }};\nexports.tools = [];\n{body}",
                json!(points),
            ),
        )
        .unwrap();
        directory
    }

    fn grant(&self, directory: &Path) -> PluginPreview {
        let preview = PluginPreview::read(self.workspace(), directory).unwrap();
        self.trust
            .grant(
                self.workspace(),
                &preview.manifest.id,
                &preview.content_hash,
            )
            .unwrap();
        preview
    }

    async fn publish(&self, directory: &Path) -> PluginPreview {
        let preview = self.grant(directory);
        self.registry
            .plugin_reload(&self.host, self.workspace(), directory)
            .await
            .unwrap();
        preview
    }

    fn pin(&self) -> RegistrySnapshot {
        self.registry
            .pin_for_workspace(&self.addr, self.workspace(), &BTreeSet::new())
    }
}

fn reply(result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": 1, "result": result })
}

#[tokio::test]
async fn command_and_js_publish_only_declared_hooks_in_order() {
    if !sandbox_available() {
        return;
    }
    let fixture = Fixture::new();
    let points = [
        "on_input",
        "pre_request",
        "prepare_tool_args",
        "post_tool",
        "compact",
        "on_yield",
        "after_tools",
        "after_run",
        "park",
    ];
    let levels = ["L1", "L2"];
    let noop = reply(json!({}));
    let acknowledged = reply(json!({"text": "command"}));
    let command = fixture.command(
        "command",
        "test.a",
        &levels,
        &points,
        None,
        &format!(
            r#"*'"method":"hook.invoke"'*'"marker":"fixture"'*) printf '%s\n' '{acknowledged}' ;;
    *'"method":"hook.invoke"'*) printf '%s\n' '{noop}' ;;"#
        ),
    );
    let javascript = fixture.javascript(
        "javascript",
        "test.z",
        &levels,
        &points,
        r#"exports.hook = (point, input) => {
            if (input.marker === "fixture") return { text: point };
            return {};
        };"#,
    );
    // Publish in reverse order so iteration cannot depend on publication order.
    for directory in [&javascript, &command] {
        fixture.publish(directory).await;
    }
    let snapshot = fixture.pin();
    let disabled = fixture.registry.pin_for_workspace(
        &fixture.addr,
        fixture.workspace(),
        &BTreeSet::from(["test.a".to_owned()]),
    );
    for point in points {
        let point = HookPoint::parse(point).unwrap();
        let hooks: Vec<_> = snapshot.hooks(point).collect();
        assert_eq!(
            hooks
                .iter()
                .map(|hook| hook.plugin_id().to_owned())
                .collect::<Vec<_>>(),
            ["test.a", "test.z"]
        );
        assert_eq!(
            disabled
                .hooks(point)
                .map(|hook| hook.plugin_id().to_owned())
                .collect::<Vec<_>>(),
            ["test.z"]
        );
        for (hook, expected) in hooks.into_iter().zip(["command", point.as_str()]) {
            let reply = hook.invoke(json!({"marker": "fixture"}), Ok).await.unwrap();
            assert_eq!(reply["text"], expected);
        }
    }
}

#[tokio::test]
async fn bad_hook_replies_quarantine_only_their_exact_provider() {
    if !sandbox_available() {
        return;
    }
    let fixture = Fixture::new();
    let failing = fixture.javascript(
        "failing",
        "test.failing",
        &["L1"],
        &["on_input"],
        r#"exports.hook = (point, input) => {
            if (input.mode === "throw") throw Error("fixture");
            if (input.mode === "invalid") return { text: 42 };
            return { text: "valid" };
        };"#,
    );
    let healthy = fixture.javascript(
        "healthy",
        "test.healthy",
        &["L1"],
        &["on_input"],
        r#"exports.hook = () => ({ text: "healthy" });"#,
    );
    let bad = fixture.grant(&failing);
    let good = fixture.grant(&healthy);
    for directory in [&failing, &healthy] {
        fixture
            .registry
            .plugin_reload(&fixture.host, fixture.workspace(), directory)
            .await
            .unwrap();
    }
    let snapshot = fixture.pin();
    assert!(snapshot.hooks(HookPoint::AfterRun).next().is_none());
    let mut hooks = snapshot.hooks(HookPoint::OnInput);
    let bad_hook = hooks.next().unwrap();
    let good_hook = hooks.next().unwrap();
    assert!(hooks.next().is_none());
    let breaker = fixture.host.breaker_for(fixture.workspace()).unwrap();

    fn text(reply: Value) -> Result<String, String> {
        reply["text"]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| "text must be a string".into())
    }

    assert!(
        bad_hook
            .invoke(json!({"mode": "invalid"}), text)
            .await
            .is_err()
    );
    assert_eq!(
        breaker.health(&bad.manifest.id, &bad.content_hash),
        Health::Healthy {
            consecutive_failures: 1
        }
    );
    assert!(matches!(
        bad_hook
            .invoke(json!({"text": "x".repeat(256 * 1024)}), text)
            .await,
        Err(HookFailure::Unavailable(_))
    ));
    assert_eq!(
        breaker.health(&bad.manifest.id, &bad.content_hash),
        Health::Healthy {
            consecutive_failures: 1
        }
    );
    assert_eq!(bad_hook.invoke(json!({}), text).await.unwrap(), "valid");
    assert_eq!(
        breaker.health(&bad.manifest.id, &bad.content_hash),
        Health::Healthy {
            consecutive_failures: 0
        }
    );
    for mode in ["invalid", "throw", "invalid"] {
        assert!(bad_hook.invoke(json!({"mode": mode}), text).await.is_err());
    }
    assert_eq!(
        breaker.health(&bad.manifest.id, &bad.content_hash),
        Health::Quarantined
    );
    assert!(bad_hook.invoke(json!({}), text).await.is_err());
    assert_eq!(good_hook.invoke(json!({}), text).await.unwrap(), "healthy");
    assert_eq!(
        breaker.health(&good.manifest.id, &good.content_hash),
        Health::Healthy {
            consecutive_failures: 0
        }
    );
    assert_eq!(
        snapshot
            .hooks(HookPoint::OnInput)
            .map(|hook| hook.plugin_id().to_owned())
            .collect::<Vec<_>>(),
        ["test.healthy"]
    );

    let revised = fixture.javascript(
        "replacement",
        "test.failing",
        &["L1"],
        &["on_input"],
        r#"exports.hook = () => ({ text: "recovered" });"#,
    );
    let recovered = fixture.grant(&revised);
    assert_ne!(bad.content_hash, recovered.content_hash);
    fixture
        .registry
        .plugin_reload(&fixture.host, fixture.workspace(), &revised)
        .await
        .unwrap();
    let next = fixture.pin();
    assert_eq!(
        next.hooks(HookPoint::OnInput)
            .next()
            .unwrap()
            .invoke(json!({}), text)
            .await
            .unwrap(),
        "recovered"
    );
    assert!(bad_hook.invoke(json!({}), text).await.is_err());
}

#[tokio::test]
async fn an_older_step_keeps_its_provider_but_obeys_live_trust() {
    if !sandbox_available() {
        return;
    }
    let fixture = Fixture::new();
    let publishable = |directory, value| {
        fixture.javascript(
            directory,
            "test.versioned",
            &["L1"],
            &["on_input"],
            &format!(r#"exports.hook = () => ({{ text: {value:?} }});"#),
        )
    };
    let old = publishable("old", "old");
    fixture.publish(&old).await;
    let retained_provider = fixture
        .pin()
        .hooks(HookPoint::OnInput)
        .next()
        .unwrap()
        .provider();
    let first = fixture.pin();
    let first_hook = first.hooks(HookPoint::OnInput).next().unwrap();
    assert!(first_hook.matches_provider(&retained_provider));
    assert!(
        fixture
            .pin()
            .hooks(HookPoint::OnInput)
            .any(|live| live.same_provider(&first_hook))
    );
    let newer = publishable("new", "new");
    fixture.publish(&newer).await;
    let second = fixture.pin();
    assert!(second.rev > first.rev);
    for (snapshot, expected) in [(&first, "old"), (&second, "new")] {
        let hook = snapshot.hooks(HookPoint::OnInput).next().unwrap();
        let result = hook.invoke(json!({}), Ok).await.unwrap();
        assert_eq!(result["text"], expected);
    }
    let second_hook = second.hooks(HookPoint::OnInput).next().unwrap();
    assert!(!second_hook.same_provider(&first_hook));
    assert!(!second_hook.matches_provider(&retained_provider));
    publishable("old", "unapproved");
    assert!(matches!(
        first_hook.invoke(json!({}), Ok).await,
        Err(HookFailure::Unavailable(_))
    ));
    publishable("old", "old");
    fixture
        .trust
        .revoke(fixture.workspace(), "test.versioned")
        .unwrap();
    assert!(first_hook.invoke(json!({}), Ok).await.is_err());
    assert!(second_hook.invoke(json!({}), Ok).await.is_err());
    assert!(first.hooks(HookPoint::OnInput).next().is_none());
    assert!(second.hooks(HookPoint::OnInput).next().is_none());
}

#[tokio::test]
async fn command_hooks_use_read_only_policy_even_with_tool_write_capability() {
    if !sandbox_available() {
        return;
    }
    let fixture = Fixture::new();
    let host = PluginHost::new(
        fixture.trust.clone(),
        SandboxPolicy::workspace_write(fixture.workspace().to_str().unwrap()),
    );
    let noop = reply(json!({}));
    let directory = fixture.command(
        "writer",
        "test.writer",
        &["L1"],
        &["on_input"],
        Some(SandboxMode::WorkspaceWrite),
        &format!(
            r#"*'"method":"hook.invoke"'*)
        if ( : > hook-write ) 2>/dev/null; then exit 4; fi
        printf '%s\n' '{noop}'
        ;;"#
        ),
    );
    fixture.grant(&directory);
    fixture
        .registry
        .plugin_reload(&host, fixture.workspace(), &directory)
        .await
        .unwrap();
    let snapshot = fixture.pin();
    let hook = snapshot.hooks(HookPoint::OnInput).next().unwrap();
    hook.invoke(json!({}), Ok).await.unwrap();
    assert!(!fixture.workspace().join("hook-write").exists());
}

#[tokio::test]
async fn only_an_authorized_lifecycle_boundary_gets_state_and_effects() {
    if !sandbox_available() {
        return;
    }
    let fixture = Fixture::new();
    let path = fixture.javascript(
        "stateful",
        "test.state",
        &["L1", "L2", "L3"],
        &["on_input", "after_run"],
        r#"exports.hook = (point, input, state) => {
            const patch = [{scope: "branch", key: "example", op: "set", value: null}];
            if (point === "after_run") {
                if (state !== undefined) throw Error("state exposed at terminal boundary");
                return { state_patch: patch };
            }
            if (input.state !== undefined) throw Error("state was mixed into input");
            if (!state || !state.branch || !state.session) throw Error("state missing");
            return { text: input.text, state_patch: patch };
        };"#,
    );
    fixture.publish(&path).await;
    let snapshot = fixture.pin();
    let state = StateSnapshot::default();
    let rewrite = snapshot.hooks(HookPoint::OnInput).next().unwrap();
    assert!(rewrite.supports_state());
    let (reply, patch) = rewrite
        .invoke_with_state(json!({"text": "visible content"}), Some(&state), Ok)
        .await
        .unwrap();
    assert_eq!(reply, json!({"text": "visible content"}));
    assert!(!patch.is_empty());

    let terminal = snapshot.hooks(HookPoint::AfterRun).next().unwrap();
    assert!(!terminal.supports_state());
    let err = terminal
        .invoke_with_state(json!({"status": "done"}), Some(&state), Ok)
        .await
        .unwrap_err();
    assert_eq!(
        err,
        HookFailure::Execution("hook does not have writable state".into())
    );
}

#[tokio::test]
async fn drivers_require_an_export_and_allow_only_one_external_provider() {
    if !sandbox_available() {
        return;
    }
    let fixture = Fixture::new();
    let driver = fixture.javascript(
        "driver",
        "test.driver",
        &["L2"],
        &["driver"],
        r#"exports.driver = input => ({
            kind: input.phase === "ready" ? "call_model" : "run_tools"
        });"#,
    );
    fixture.publish(&driver).await;
    let snapshot = fixture.pin();
    let (id, provider) = snapshot.alternate_driver().unwrap();
    assert_eq!(id, "test.driver");
    let input = DriverInput {
        phase: DriverPhase::Ready,
        pending_tools: 0,
        model_calls_left: 1,
        tool_calls_left: 1,
        depth: 0,
        subtasks_left: 0,
    };
    assert_eq!(
        provider.decide(&input).await.unwrap(),
        Directive::CallModel {}
    );

    for (directory, script, stage) in [
        ("missing", "", ReloadStage::Handshake),
        (
            "duplicate",
            r#"exports.driver = () => ({ kind: "finish" });"#,
            ReloadStage::Publication,
        ),
    ] {
        let path = fixture.javascript(directory, "test.other", &["L2"], &["driver"], script);
        fixture.grant(&path);
        let reload = fixture
            .registry
            .plugin_reload(&fixture.host, fixture.workspace(), &path)
            .await
            .unwrap_err();
        assert_eq!(reload.stage, stage);
        assert_eq!(reload.retained_revision, snapshot.rev);
        assert_eq!(fixture.pin().alternate_driver().unwrap().0, "test.driver");
    }
}

fn driver(origin: Origin, id: &str) -> Contribution {
    Contribution {
        origin,
        plugin_id: id.into(),
        order: 0,
        item: Item::Driver(Arc::new(CoreReactDriver)),
    }
}

#[tokio::test]
async fn external_driver_conflicts_preserve_the_first_publication_in_every_order() {
    if !sandbox_available() {
        return;
    }

    async fn publish(fixture: &Fixture, origin: Origin, id: &str) -> Result<u64, String> {
        match origin {
            Origin::Project => {
                let path = fixture.javascript(
                    id,
                    id,
                    &["L2"],
                    &["driver"],
                    r#"exports.driver = () => ({kind: "finish"});"#,
                );
                fixture.grant(&path);
                fixture
                    .registry
                    .plugin_reload(&fixture.host, fixture.workspace(), &path)
                    .await
                    .map(|published| published.revision)
                    .map_err(|rollback| {
                        assert_eq!(rollback.stage, ReloadStage::Publication);
                        rollback.diagnostic.message
                    })
            }
            Origin::UserGlobal => fixture
                .registry
                .publish_global(vec![driver(origin, id)])
                .map_err(|err| err.to_string()),
            Origin::Session => fixture
                .registry
                .publish_overlay_for_workspace(
                    &fixture.addr,
                    fixture.workspace(),
                    vec![driver(origin, id)],
                )
                .map_err(|err| err.to_string()),
            Origin::Core => unreachable!("only external drivers are tested"),
        }
    }

    let kinds = [Origin::Project, Origin::Session, Origin::UserGlobal];
    for first in kinds {
        for second in kinds.into_iter().filter(|&second| second != first) {
            let fixture = Fixture::new();
            let revision = publish(&fixture, first, "fixture.first").await.unwrap();
            let err = publish(&fixture, second, "fixture.second")
                .await
                .unwrap_err();
            assert!(
                err.contains("only one external driver"),
                "{first:?} then {second:?}: {err}"
            );
            let snapshot = fixture.pin();
            assert_eq!(snapshot.rev, revision);
            assert_eq!(snapshot.alternate_driver().unwrap().0, "fixture.first");
        }
    }

    let fixture = Fixture::new();
    let unrelated = tempfile::tempdir().unwrap();
    fixture
        .registry
        .publish_overlay_for_workspace(
            &fixture.addr,
            unrelated.path(),
            vec![driver(Origin::Session, "fixture.unrelated")],
        )
        .unwrap();
    publish(&fixture, Origin::Project, "fixture.project")
        .await
        .unwrap();
    assert_eq!(
        fixture.pin().alternate_driver().unwrap().0,
        "fixture.project"
    );
    let unrelated_snapshot =
        fixture
            .registry
            .pin_for_workspace(&fixture.addr, unrelated.path(), &BTreeSet::new());
    assert_eq!(
        unrelated_snapshot.alternate_driver().unwrap().0,
        "fixture.unrelated"
    );
    let missing = unrelated.path().join("missing");
    for snapshot in [
        fixture.registry.pin(&fixture.addr),
        fixture
            .registry
            .pin_for_workspace(&fixture.addr, &missing, &BTreeSet::new()),
    ] {
        assert!(snapshot.alternate_driver().is_none());
    }

    let legacy = Registry::new(vec![]);
    legacy
        .publish_overlay(
            &fixture.addr,
            vec![driver(Origin::Session, "fixture.unscoped")],
        )
        .unwrap();
    for snapshot in [
        legacy.pin(&fixture.addr),
        legacy.pin_for_workspace(&fixture.addr, &missing, &BTreeSet::new()),
    ] {
        assert_eq!(snapshot.alternate_driver().unwrap().0, "fixture.unscoped");
    }
}

#[tokio::test]
async fn provider_start_and_reserved_exit_failures_do_not_strike_the_plugin() {
    #[derive(Clone, Copy)]
    enum RunnerMode {
        Forward,
        ReservedExit,
        CannotSpawn,
        PluginError,
    }

    struct Runner {
        mode: Arc<Mutex<RunnerMode>>,
        launches: Arc<AtomicUsize>,
        non_executable: PathBuf,
    }

    impl SandboxProvider for Runner {
        fn prepare(&self, input: ProviderRequest<'_>) -> Result<ProviderLaunch, SandboxError> {
            self.launches.fetch_add(1, Ordering::Relaxed);
            let mut program = PathBuf::from("/bin/sh");
            let args = match *self.mode.lock().unwrap() {
                RunnerMode::Forward => vec![
                    "-c".into(),
                    r#"exec "$1""#.into(),
                    "runner".into(),
                    input.program.to_str().unwrap().into(),
                ],
                RunnerMode::ReservedExit => {
                    vec!["-c".into(), format!("exit {PROVIDER_RUNNER_FAILURE_CODE}")]
                }
                RunnerMode::CannotSpawn => {
                    program = self.non_executable.clone();
                    Vec::new()
                }
                RunnerMode::PluginError => vec!["-c".into(), "exit 7".into()],
            };
            Ok(ProviderLaunch {
                program,
                args,
                policy: input.policy.clone(),
            })
        }
    }

    let fixture = Fixture::new();
    let runner_dir = tempfile::tempdir().unwrap();
    let non_executable = runner_dir.path().join("runner");
    fs::write(&non_executable, "#!/bin/sh\nexit 1\n").unwrap();
    fs::set_permissions(&non_executable, fs::Permissions::from_mode(0o400)).unwrap();
    let mode = Arc::new(Mutex::new(RunnerMode::Forward));
    let launches = Arc::new(AtomicUsize::new(0));
    let backend = ProviderBackend::new(
        SandboxKind::Container,
        Runner {
            mode: mode.clone(),
            launches: launches.clone(),
            non_executable,
        },
    )
    .unwrap();
    let host = PluginHost::new(fixture.trust.clone(), SandboxPolicy::read_only())
        .with_sandbox_backend(Arc::new(backend));
    let response = reply(json!({}));
    let plugin = fixture.command(
        "early-exit",
        "fixture.early",
        &["L1"],
        &["on_input"],
        None,
        &format!(r#"*'"method":"hook.invoke"'*) printf '%s\n' '{response}' ;;"#),
    );
    let preview = fixture.grant(&plugin);
    fixture
        .registry
        .plugin_reload(&host, fixture.workspace(), &plugin)
        .await
        .unwrap();
    let snapshot = fixture.pin();
    let hook = snapshot.hooks(HookPoint::OnInput).next().unwrap();
    let breaker = host.breaker_for(fixture.workspace()).unwrap();
    let health = || breaker.health(&preview.manifest.id, &preview.content_hash);

    let before = launches.load(Ordering::Relaxed);
    for (runner_mode, expected) in [
        (RunnerMode::ReservedExit, "plugin sandbox provider failed"),
        (RunnerMode::CannotSpawn, "start plugin sandbox provider"),
    ] {
        *mode.lock().unwrap() = runner_mode;
        for _ in 0..3 {
            let err = hook
                .invoke(json!({"text": "x".repeat(240 * 1024)}), Ok)
                .await
                .unwrap_err();
            assert!(
                matches!(&err, HookFailure::Unavailable(reason) if reason.starts_with(expected)),
                "{err}"
            );
        }
        assert_eq!(
            health(),
            Health::Healthy {
                consecutive_failures: 0
            }
        );
    }
    assert_eq!(launches.load(Ordering::Relaxed) - before, 6);

    *mode.lock().unwrap() = RunnerMode::PluginError;
    assert!(matches!(
        hook.invoke(json!({}), Ok).await,
        Err(HookFailure::Execution(_))
    ));
    assert_eq!(
        health(),
        Health::Healthy {
            consecutive_failures: 1
        }
    );
}

#[tokio::test]
async fn illegal_js_driver_directives_quarantine_once_per_run_and_fall_back_to_core() {
    if !sandbox_available() {
        return;
    }
    #[derive(Default)]
    struct CountingModel(AtomicUsize);

    impl Model for CountingModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            _request: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(async move {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(ModelTurn {
                    text: "core model result".into(),
                    ..ModelTurn::default()
                })
            })
        }
    }

    let fixture = Fixture::new();
    let path = fixture.javascript(
        ".vf/plugins/illegal",
        "fixture.illegal",
        &["L2"],
        &["driver"],
        r#"exports.driver = input => ({kind: input.phase === "ready" ? "run_tools" : "finish"});"#,
    );
    let preview = fixture.grant(&path);
    let data = tempfile::tempdir().unwrap();
    let model = Arc::new(CountingModel::default());
    let registry = Arc::new(Registry::new(core_contributions(
        PermissionMode::FullAccess,
    )));
    let host = Arc::new(
        PluginHost::new(fixture.trust.clone(), SandboxPolicy::read_only()).with_js_worker(BIN),
    );
    let kernel = SessionKernel::start_with_plugin_host(
        KernelConfig {
            data_dir: data.path().into(),
            model: model.clone(),
            registry,
            streams: None,
        },
        host.clone(),
    )
    .unwrap();
    let addr = kernel
        .open(
            fixture.workspace().canonicalize().unwrap(),
            HostInjection::default(),
        )
        .await
        .unwrap();
    assert_eq!(
        kernel
            .pin_workspace(&addr)
            .unwrap()
            .alternate_driver()
            .unwrap()
            .0,
        preview.manifest.id
    );
    let breaker = host.breaker_for(fixture.workspace()).unwrap();

    for strikes in 1..=3 {
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId(format!("fixture-prompt-{strikes}")),
                expected_head: kernel.snapshot(&addr).unwrap().head,
                content: vec![ContentPart::Text {
                    text: "call the model".into(),
                }],
                turn_key: None,
                plan_implement: false,
            })
            .await
            .unwrap();

        let phase = tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                if let ServerEvent::RunState { phase, .. } = stream.next().await.unwrap().ev
                    && matches!(
                        phase,
                        RunPhase::Done
                            | RunPhase::Failed
                            | RunPhase::Interrupted
                            | RunPhase::Aborted
                    )
                {
                    return phase;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(phase, RunPhase::Done);
        assert_eq!(model.0.load(Ordering::Relaxed), usize::from(strikes));

        let expected = if strikes < 3 {
            Health::Healthy {
                consecutive_failures: strikes,
            }
        } else {
            Health::Quarantined
        };
        assert_eq!(
            breaker.health(&preview.manifest.id, &preview.content_hash),
            expected
        );
    }
    assert!(
        kernel
            .pin_workspace(&addr)
            .unwrap()
            .alternate_driver()
            .is_none()
    );
}
