//! Exercise the real worker binary and its shared supervisor.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use serde_json::{Value, json};
use vf_harness::ext::breaker::Health;
use vf_harness::ext::reload::{PluginHost, PluginPreview, ReloadStage};
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{Registry, ToolCtx, ToolOutput};
use vf_harness::sandbox::{RunPolicy, SandboxKind, SandboxPolicy, default_backend};
use vf_harness_proto::tree::SessionAddr;

mod support;

const BIN: &str = env!("CARGO_BIN_EXE_vesperforge-harness");
const MANIFEST: &str = r#"
id = "test.worker"
version = "1"
entry = "plugin.js"

[capabilities]
tools = ["test.echo"]
"#;
const SCRIPT: &str = r#"
exports.capabilities = { tools: ["test.echo"] };
exports.tools = [{ name: "test.echo", description: "Echo", parameters: {type:"object"} }];
exports.invoke = (name, input) => {
    if (input.mode === "loop") {
        while (true) {}
    }
    if (input.mode === "memory") {
        const bytes = new Uint8Array(80 * 1024 * 1024);
        return { content: String(bytes.length) };
    }
    return { content: name + ":" + input.value };
};
"#;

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

fn write_plugin(workspace: &Path, directory: &str, manifest: &str, script: &str) -> PathBuf {
    let directory = workspace.join(directory);
    fs::create_dir_all(&directory).unwrap();
    fs::write(directory.join("plugin.toml"), manifest).unwrap();
    fs::write(directory.join("plugin.js"), script).unwrap();
    directory
}

fn grant(trust: &TrustStore, workspace: &Path, path: &Path) -> PluginPreview {
    let preview = PluginPreview::read(workspace, path).unwrap();
    trust
        .grant(workspace, &preview.manifest.id, &preview.content_hash)
        .unwrap();
    preview
}

fn addr() -> SessionAddr {
    SessionAddr {
        session: "fixture".into(),
        branch: "main".into(),
    }
}

#[test]
fn cli_separates_console_from_rpc_output() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("plugin.js");
    fs::write(&source, format!("{SCRIPT}\nconsole.log('worker started');")).unwrap();
    let mut child = Command::new(BIN)
        .args(["js-worker", "--timeout-ms", "1900", "--"])
        .arg(source)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    )
    .unwrap();
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    let response: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["result"]["tools"][0]["name"], "test.echo");
    assert_eq!(output.stderr, b"worker started\n");
}

#[tokio::test]
async fn failed_js_self_test_retains_the_previous_revision() {
    if !sandbox_available() {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let workspace = root.path().canonicalize().unwrap();
    let trust = Arc::new(TrustStore::default());
    let host = PluginHost::new(trust.clone(), SandboxPolicy::read_only()).with_js_worker(BIN);
    let registry = Registry::new(vec![]);
    let good = write_plugin(&workspace, "good", MANIFEST, SCRIPT);
    let preview = grant(&trust, &workspace, &good);
    let published = registry
        .plugin_reload(&host, &workspace, &good)
        .await
        .unwrap();
    let fixture = format!(
        r#"{MANIFEST}
        [[self_test]]
        kind = "tool"
        tool = "test.echo"
        input = {{ value = "fixture" }}
        content = "wrong output"
    "#
    );
    let bad = write_plugin(&workspace, "bad", &fixture, SCRIPT);
    grant(&trust, &workspace, &bad);
    let rollback = registry
        .plugin_reload(&host, &workspace, &bad)
        .await
        .unwrap_err();
    assert_eq!(rollback.stage, ReloadStage::SelfTest);
    assert_eq!(rollback.diagnostic.pointer, "/self_test/0/content");
    assert_eq!(rollback.retained_revision, published.revision);
    assert_eq!(
        registry
            .plugin_doc(&workspace, &preview.manifest.id)
            .unwrap()
            .content_hash,
        preview.content_hash,
    );
    let tool = registry
        .pin_for_workspace(&addr(), &workspace, &BTreeSet::new())
        .tool("test.echo")
        .unwrap();
    assert_eq!(
        tool.call(
            json!({"value": "retained"}),
            &ToolCtx {
                caller_env: None,
                workspace,
                run: RunPolicy::HOST,
                session_uid: None,
            }
        )
        .await,
        ToolOutput::ok("test.echo:retained"),
    );
}

#[tokio::test]
async fn js_execution_limits_count_toward_the_circuit_breaker() {
    if !sandbox_available() {
        return;
    }
    for (mode, expected) in [("loop", "timed out"), ("memory", "out of memory")] {
        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().canonicalize().unwrap();
        let trust = Arc::new(TrustStore::default());
        let host = PluginHost::new(trust.clone(), SandboxPolicy::read_only())
            .with_js_worker(BIN)
            .with_js_interrupt_polls(2_000);
        let registry = Registry::new(vec![]);
        let directory = write_plugin(&workspace, "fixture", MANIFEST, SCRIPT);
        let preview = grant(&trust, &workspace, &directory);
        registry
            .plugin_reload(&host, &workspace, &directory)
            .await
            .unwrap();
        let tool = registry
            .pin_for_workspace(&addr(), &workspace, &BTreeSet::new())
            .tool("test.echo")
            .unwrap();
        let ctx = ToolCtx {
            caller_env: None,
            workspace: workspace.clone(),
            run: RunPolicy::HOST,
            session_uid: None,
        };
        let breaker = host.breaker_for(&workspace).unwrap();
        for strike in 1..=3 {
            let reply = tool.call(json!({"mode": mode}), &ctx).await;
            assert!(reply.is_error, "{reply:?}");
            // An RPC error shows that QuickJS stopped before the supervisor killed the process.
            assert!(
                reply.content.contains("plugin RPC error -32000"),
                "{reply:?}"
            );
            assert!(reply.content.contains(expected), "{reply:?}");
            let health = if strike < 3 {
                Health::Healthy {
                    consecutive_failures: strike,
                }
            } else {
                Health::Quarantined
            };
            assert_eq!(
                breaker.health(&preview.manifest.id, &preview.content_hash),
                health
            );
        }
        assert!(
            registry
                .pin_for_workspace(&addr(), &workspace, &BTreeSet::new())
                .tool("test.echo")
                .is_none()
        );
    }
}

fn shell_path(path: &Path) -> String {
    format!("'{}'", path.to_str().unwrap().replace('\'', "'\\''"))
}

#[tokio::test(start_paused = true)]
async fn js_worker_inherits_the_core_os_sandbox_and_workspace_scope() {
    if !sandbox_available() {
        return;
    }
    // Keep the paused clock from auto-advancing while the sandboxed child answers over stdio.
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || {
        held.recv_timeout(std::time::Duration::from_secs(120))
    });
    let root = tempfile::tempdir().unwrap();
    let workspace = root.path().join("workspace");
    let other = root.path().join("other");
    fs::create_dir(&workspace).unwrap();
    fs::create_dir(&other).unwrap();
    let workspace = workspace.canonicalize().unwrap();
    let other = other.canonicalize().unwrap();
    let private = other.join("private.txt");
    fs::write(&private, "protected fixture\n").unwrap();
    let output_path = workspace.join("write-probe.txt");
    let wrapper = root.path().join("check-sandbox");
    // Check the OS policy in the same process group before replacing the wrapper with the VM.
    support::write_executable(
        &wrapper,
        &format!(
            "#!/bin/sh\nif (IFS= read -r line < {}) 2>/dev/null; then exit 41; fi\n\
             if (printf '%s' fixture > {}) 2>/dev/null; then exit 42; fi\n\
             test \"$1\" = js-worker && test -r \"$5\" && test ! -x \"$5\" || exit 43\n\
             exec {} \"$@\"\n",
            shell_path(&private),
            shell_path(&output_path),
            shell_path(Path::new(BIN)),
        ),
        0o700,
    );

    let trust = Arc::new(TrustStore::default());
    let mut policy = SandboxPolicy::workspace_write(workspace.to_str().unwrap());
    policy
        .denied_read_paths
        .push(private.to_str().unwrap().to_owned());
    let host = PluginHost::new(trust.clone(), policy).with_js_worker(wrapper);
    let registry = Registry::new(vec![]);
    let path = write_plugin(&workspace, "plugin", MANIFEST, SCRIPT);
    let preview = grant(&trust, &workspace, &path);
    registry
        .plugin_reload(&host, &workspace, &path)
        .await
        .unwrap();
    write_plugin(&other, "plugin", MANIFEST, SCRIPT);

    let tool = registry
        .pin_for_workspace(&addr(), &workspace, &BTreeSet::new())
        .tool("test.echo")
        .unwrap();
    assert_eq!(
        tool.call(
            json!({"value": "scoped"}),
            &ToolCtx {
                caller_env: None,
                workspace,
                run: RunPolicy::HOST,
                session_uid: None,
            }
        )
        .await,
        ToolOutput::ok("test.echo:scoped"),
    );
    assert!(!output_path.exists());
    assert!(
        !trust
            .is_trusted(&other, &preview.manifest.id, &preview.content_hash)
            .unwrap()
    );
    assert!(
        registry
            .pin_for_workspace(&addr(), &other, &BTreeSet::new())
            .tool("test.echo")
            .is_none()
    );
    assert!(
        tool.call(
            json!({}),
            &ToolCtx {
                caller_env: None,
                workspace: other,
                run: RunPolicy::HOST,
                session_uid: None,
            }
        )
        .await
        .is_error
    );
    drop(clock);
    assert_eq!(
        clock_guard.await.unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
    );
}

#[test]
fn worker_tools_and_guards_require_a_worker() {
    let root = tempfile::tempdir().unwrap();
    for (capability, pointer) in [
        ("tools = [\"test.echo\"]", "/capabilities/tools/0"),
        ("points = [\"tool_guard\"]", "/capabilities/points/0"),
    ] {
        let manifest = format!(
            "id = \"test.worker\"\nversion = \"1\"\n[capabilities]\n{capability}\n",
        );
        let dir = write_plugin(root.path(), "fixture", &manifest, SCRIPT);
        let Err(err) = PluginPreview::read(root.path(), &dir) else {
            panic!("accepted a process capability without a worker");
        };
        assert_eq!(err.pointer, pointer);
    }
}

#[test]
fn js_manifest_accepts_only_read_only_sandbox_mode() {
    let root = tempfile::tempdir().unwrap();
    for (setting, accepted) in [
        ("", true),
        ("sandbox = \"read-only\"", true),
        ("sandbox = \"workspace-write\"", false),
        ("sandbox = \"danger-full-access\"", false),
    ] {
        let manifest = format!("{MANIFEST}\n{setting}\n");
        let dir = write_plugin(root.path(), "fixture", &manifest, SCRIPT);
        match PluginPreview::read(root.path(), &dir) {
            Ok(_) => assert!(accepted, "accepted {setting}"),
            Err(err) => {
                assert!(!accepted, "{setting}: {err}");
                assert_eq!(err.pointer, "/capabilities/sandbox");
                assert_eq!(
                    err.message,
                    "JavaScript workers only support read-only sandboxes"
                );
            }
        }
    }
}
