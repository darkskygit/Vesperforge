//! Contracts for declarative plugins, atomic reload and sandboxed workers.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use vf_harness::ext::breaker::{CircuitBreaker, Health};
use vf_harness::ext::manifest::Manifest;
use vf_harness::ext::reload::{PluginHost, PluginPreview, ReloadStage};
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{
    BoxFuture, Contribution, Item, Origin, Registry, Tool, ToolCtx, ToolDecision, ToolOutput,
    ToolSpec,
};
use vf_harness::sandbox::{RunPolicy, SandboxMode, SandboxPolicy};
use vf_harness_proto::tree::SessionAddr;

const DECLARATIVE: &str = r#"
id = "repo.example"
version = "1.0"
[capabilities]
commands = ["audit"]
points = ["tool_guard", "pre_tool"]
slots = ["page"]

[[command]]
name = "audit"
description = "Review the current change"

[[section]]
key = "repo.instructions"
text = "Review changed files"

[[view]]
id = "status"
title = "Review"
spec = { sections = [{ kind = "section", children = [{ kind = "item", title = "Review" }] }] }

[[rule]]
id = "approved"
point = "tool_guard"
when = "true"
decision = "allow"

[[rule]]
id = "needs-review"
point = "pre_tool"
when = "$doc.review"
decision = "ask_human"
reason = "Review the change"

[[rule]]
id = "restricted"
point = "tool_guard"
tool = "write"
when = "$doc.block"
decision = "deny"
reason = "Write is restricted"

[[self_test]]
kind = "rule"
point = "tool_guard"
tool = "write"
input = { review = true, block = true }
decision = "deny"
"#;

fn addr() -> SessionAddr {
    SessionAddr {
        session: "test".into(),
        branch: "main".into(),
    }
}

fn plugin(workspace: &Path, document: &str) -> PathBuf {
    let relative = PathBuf::from(".vf/example");
    fs::create_dir_all(workspace.join(&relative)).unwrap();
    fs::write(workspace.join(&relative).join("plugin.toml"), document).unwrap();
    relative
}

fn grant(store: &TrustStore, workspace: &Path, directory: &Path) -> PluginPreview {
    let preview = PluginPreview::read(workspace, directory).unwrap();
    store
        .grant(workspace, &preview.manifest.id, &preview.content_hash)
        .unwrap();
    preview
}

fn core(text: &str) -> Contribution {
    Contribution {
        origin: Origin::Core,
        plugin_id: "core".into(),
        order: 0,
        item: Item::Section {
            key: "core".into(),
            text: text.into(),
        },
    }
}

#[test]
fn static_diagnostics_identify_the_exact_declaration() {
    for (manifest, pointer) in [
        (
            "id = \"sample\"\nversion = \"1\"\ncapabilities = [\"L0\"]".to_owned(),
            "/capabilities",
        ),
        (
            "id = \"sample\"\nversion = \"1\"\nlevels = [\"L0\"]".to_owned(),
            "/levels",
        ),
        (
            "id = \"sample\"\nversion = \"1\"\n[capabilities]\nlevels = [\"L0\"]".to_owned(),
            "/capabilities/levels",
        ),
        (format!("{DECLARATIVE}\n[theme]\n"), "/theme"),
        (DECLARATIVE.replace("commands = [\"audit\"]", ""), "/command/0/name"),
        (DECLARATIVE.replace("points = [\"tool_guard\", \"pre_tool\"]", ""), "/rule/0/point"),
        (DECLARATIVE.replace("slots = [\"page\"]", ""), "/view/0/id"),
        (
            "id = \"sample\"\nversion = \"1\"\nuses = \"metrics\"".to_owned(),
            "/uses",
        ),
        (
            DECLARATIVE.replace("when = \"true\"", "when = \"(\""),
            "/rule/0/when",
        ),
        (
            DECLARATIVE.replace("decision = \"allow\"", "decision = \"maybe\""),
            "/rule/0/decision",
        ),
        (
            DECLARATIVE.replace("kind = \"section\"", "kind = \"unknown\""),
            "/view/0/spec",
        ),
        (
            DECLARATIVE.replace("spec = { sections", "spec = { version = 0, sections"),
            "/view/0/spec",
        ),
        (
            "id = \"sample\"\nversion = \"1\"\nrun = [\"../outside\"]".to_owned(),
            "/run/0",
        ),
    ] {
        assert_eq!(Manifest::parse(&manifest).unwrap_err().pointer, pointer);
    }
}

#[test]
fn view_titles_are_required_and_reject_host_labels() {
    for (title, message) in [
        ("title = \"sPLit ComPaRe\"", Some("reserved_title")),
        ("title = \"  \"", Some("empty_title")),
        ("", None),
    ] {
        let manifest = DECLARATIVE.replace("title = \"Review\"", title);
        let error = Manifest::parse(&manifest).unwrap_err();
        assert_eq!(error.pointer, "/view/0/title");
        if let Some(message) = message {
            assert_eq!(error.message, message);
        }
    }
}

#[tokio::test]
async fn preview_and_reload_publish_declarations_only_in_the_granted_workspace() {
    let workspace = TempDir::new().unwrap();
    let other = TempDir::new().unwrap();
    let directory = plugin(workspace.path(), DECLARATIVE);
    let trust = Arc::new(TrustStore::default());
    let host = PluginHost::new(trust.clone(), SandboxPolicy::read_only());
    let registry = Registry::new(vec![
        core("Core"),
        Contribution {
            origin: Origin::UserGlobal,
            plugin_id: "user".into(),
            order: 0,
            item: Item::Section {
                key: "repo.instructions".into(),
                text: "User instructions".into(),
            },
        },
    ]);
    let preview = PluginPreview::read(workspace.path(), &directory).unwrap();
    let input = json!({"review": true, "block": true});
    let attempt = preview.plugin_try("tool_guard", Some("write"), &input);
    assert_eq!(attempt.decision, ToolDecision::Deny);
    assert_eq!(attempt.matches.len(), 2);
    assert_eq!(attempt.matches[1].reason, "Write is restricted");
    assert_eq!(
        preview
            .plugin_try("pre_tool", Some("read"), &input)
            .decision,
        ToolDecision::AskHuman
    );
    assert_eq!(preview.manifest.views[0].id, "status");
    assert_eq!(preview.manifest.views[0].title, "Review");
    assert_eq!(preview.manifest.commands[0].name, "audit");

    let error = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap_err();
    assert_eq!(error.stage, ReloadStage::Handshake);
    assert!(
        registry
            .pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new())
            .views()
            .is_empty()
    );

    grant(&trust, workspace.path(), &directory);
    let published = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap();
    let pinned = registry.pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new());
    assert_eq!(pinned.rev, published.revision);
    assert_eq!(
        pinned.sections(),
        [
            ("core".to_owned(), "Core".to_owned()),
            (
                "repo.instructions".to_owned(),
                "Review changed files".to_owned()
            )
        ]
    );
    assert_eq!(pinned.views()[0].1.id, "status");
    assert_eq!(pinned.commands()[0].1.name, "audit");
    assert_eq!(
        pinned.plugin_try("tool_guard", Some("write"), &input),
        attempt
    );
    assert_eq!(
        registry.plugin_try(workspace.path(), "tool_guard", Some("write"), &input),
        attempt
    );
    assert!(registry.pin(&addr()).commands().is_empty());
    assert!(
        registry
            .pin_for_workspace(&addr(), other.path(), &BTreeSet::new())
            .commands()
            .is_empty()
    );
    assert!(registry.plugin_doc(other.path(), "repo.example").is_none());

    let doc = registry
        .plugin_doc(workspace.path(), "repo.example")
        .unwrap();
    assert_eq!(doc.content_hash, published.content_hash);
    assert!(doc.trusted);
    assert_eq!(
        doc.health,
        Health::Healthy {
            consecutive_failures: 0
        }
    );
    for _ in 0..4 {
        assert_eq!(
            pinned
                .plugin_try("tool_guard", Some("write"), &json!({}))
                .decision,
            ToolDecision::Deny
        );
    }
    assert_eq!(
        registry
            .plugin_doc(workspace.path(), "repo.example")
            .unwrap()
            .health,
        doc.health
    );
    trust.revoke(workspace.path(), "repo.example").unwrap();
    assert!(pinned.views().is_empty());
    assert!(
        !registry
            .plugin_doc(workspace.path(), "repo.example")
            .unwrap()
            .trusted
    );
}

#[tokio::test]
async fn reload_keeps_last_known_good_until_all_stages_pass() {
    let workspace = TempDir::new().unwrap();
    let trust = Arc::new(TrustStore::default());
    let host = PluginHost::new(trust.clone(), SandboxPolicy::read_only());
    let registry = Registry::new(vec![core("Core")]);
    let directory = plugin(workspace.path(), DECLARATIVE);
    grant(&trust, workspace.path(), &directory);
    let first = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap();
    let pinned = registry.pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new());
    let malformed = DECLARATIVE.replace("when = \"true\"", "when = \"(\"");
    plugin(workspace.path(), &malformed);
    let err = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap_err();
    assert_eq!(err.stage, ReloadStage::StaticValidation);
    assert_eq!(err.diagnostic.pointer, "/rule/0/when");
    assert_eq!(err.retained_revision, first.revision);

    let changed = DECLARATIVE.replace("Review changed files", "Review staged changes");
    let failing = changed.replace("block = true }", "block = false }");
    plugin(workspace.path(), &failing);
    grant(&trust, workspace.path(), &directory);
    let err = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap_err();
    assert_eq!(err.stage, ReloadStage::SelfTest);
    assert_eq!(err.diagnostic.pointer, "/self_test/0/decision");
    assert_eq!(
        registry
            .pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new())
            .sections(),
        pinned.sections()
    );

    let conflicting = changed.replace("repo.instructions", "core");
    plugin(workspace.path(), &conflicting);
    grant(&trust, workspace.path(), &directory);
    let err = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap_err();
    assert_eq!(err.stage, ReloadStage::Publication);
    assert_eq!(err.retained_revision, first.revision);

    plugin(workspace.path(), &changed);
    grant(&trust, workspace.path(), &directory);
    let second = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap();
    let latest = registry.pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new());
    assert!(second.revision > first.revision);
    assert_eq!(
        latest.sections(),
        [
            ("core".to_owned(), "Core".to_owned()),
            (
                "repo.instructions".to_owned(),
                "Review staged changes".to_owned()
            )
        ]
    );
    assert_eq!(pinned.sections()[1].1, "Review changed files");

    registry.publish_global(vec![core("Updated core")]).unwrap();
    assert_eq!(
        registry
            .pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new())
            .sections()[0]
            .1,
        "Updated core"
    );
    assert_eq!(
        registry
            .plugin_doc(workspace.path(), "repo.example")
            .unwrap()
            .content_hash,
        second.content_hash
    );
}

#[test]
fn trust_is_persisted_and_pinned_to_workspace_manifest_and_entry_bytes() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let workspace = TempDir::new().unwrap();
    let other = TempDir::new().unwrap();
    let host_directory = TempDir::new().unwrap();
    let path = host_directory.path().join("trust.json");
    let store = TrustStore::json_file(&path).unwrap();
    let directory = plugin(
        workspace.path(),
        "id = \"repo.example\"\nversion = \"1\"\nrun = [\"worker\"]",
    );
    let entry = workspace.path().join(&directory).join("worker");
    fs::write(&entry, "original executable").unwrap();
    let original = grant(&store, workspace.path(), &directory);
    let readback = TrustStore::json_file(&path).unwrap();
    assert_eq!(
        fs::metadata(path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(
        readback
            .is_trusted(workspace.path(), "repo.example", &original.content_hash)
            .unwrap()
    );
    assert!(
        !readback
            .is_trusted(other.path(), "repo.example", &original.content_hash)
            .unwrap()
    );

    fs::write(&entry, "changed executable").unwrap();
    let changed = PluginPreview::read(workspace.path(), &directory).unwrap();
    assert_ne!(changed.content_hash, original.content_hash);
    assert!(
        !readback
            .is_trusted(workspace.path(), "repo.example", &changed.content_hash)
            .unwrap()
    );

    fs::remove_file(&entry).unwrap();
    let outside = other.path().join("worker");
    fs::write(&outside, "outside").unwrap();
    symlink(&outside, &entry).unwrap();
    assert_eq!(
        PluginPreview::read(workspace.path(), &directory)
            .err()
            .unwrap()
            .pointer,
        "/run/0"
    );
    readback.revoke(workspace.path(), "repo.example").unwrap();
    assert!(
        !store
            .is_trusted(workspace.path(), "repo.example", &original.content_hash)
            .unwrap()
    );
}

#[test]
fn breaker_requires_consecutive_failures_and_quarantine_requires_reset_or_new_hash() {
    let breaker = CircuitBreaker::default();
    breaker.record_failure("example", "first");
    breaker.record_failure("example", "first");
    breaker.record_success("example", "first");
    for count in 1..=2 {
        breaker.record_failure("example", "first");
        assert_eq!(
            breaker.health("example", "first"),
            Health::Healthy {
                consecutive_failures: count
            }
        );
    }
    breaker.record_failure("example", "first");
    breaker.record_success("example", "first");
    assert_eq!(breaker.health("example", "first"), Health::Quarantined);
    assert_eq!(
        breaker.health("example", "second"),
        Health::Healthy {
            consecutive_failures: 0
        }
    );
    assert_eq!(
        breaker.health("other", "first"),
        Health::Healthy {
            consecutive_failures: 0
        }
    );
    breaker.reset("example", "first");
    assert_eq!(
        breaker.health("example", "first"),
        Health::Healthy {
            consecutive_failures: 0
        }
    );
}

const PROCESS: &str = r#"
id = "repo.process"
version = "1"
run = ["./worker"]

[capabilities]
tools = ["repo.check"]
sandbox = "workspace-write"

[[section]]
key = "process.hint"
text = "Use the check tool"

[[self_test]]
kind = "tool"
tool = "repo.check"
input = { mode = "probe" }
content = "confined"
"#;

const WORKER: &str = r#"#!/bin/sh
IFS= read -r request || exit 2
case "$request" in
  *initialize*)
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"capabilities":{"tools":["repo.check"],"sandbox":"workspace-write"},"tools":[{"name":"repo.check","description":"Check the project","parameters":{"type":"object"}}]}}'
    ;;
  *probe*)
    if ( : > probe-write ) 2>/dev/null; then exit 3; fi
    if [ "${VF_HARNESS_API_KEY+x}" ] || [ "${HOME+x}" ]; then exit 4; fi
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"content":"confined"}}'
    ;;
  *timeout*)
    exec 3>child-exit
    printf x >&3
    /bin/sh -c 'kill -STOP $$' &
    exec 3>&-
    printf '%s\n' "$!" > child-pid
    kill -STOP $$
    ;;
  *broken*)
    printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"content":"wrong id"}}'
    ;;
  *)
    if [ "${VF_HARNESS_API_KEY+x}" ] || [ "${HOME+x}" ]; then exit 4; fi
    [ -n "${TMPDIR:-}" ] || exit 5
    : > "$TMPDIR/tool-write" || exit 5
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"content":"checked"}}'
    ;;
esac
"#;

fn process_plugin(workspace: &Path, script: &str) -> PathBuf {
    let directory = plugin(workspace, PROCESS);
    fs::write(workspace.join(&directory).join("worker"), script).unwrap();
    directory
}

#[test]
fn sandboxed_worker_strips_credentials_times_out_and_quarantines() {
    const KEY: &str = "VF_HARNESS_API_KEY";
    const SENTINEL: &str = "plugin-contract-synthetic-key";
    if std::env::var(KEY).as_deref() != Ok(SENTINEL) {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sandboxed_worker_strips_credentials_times_out_and_quarantines",
                "--nocapture",
            ])
            .env(KEY, SENTINEL)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        // A name that matches no test also exits with success.
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(process_contract());
}

async fn process_contract() {
    let workspace = TempDir::new().unwrap();
    let directory = process_plugin(workspace.path(), WORKER);
    let trust = Arc::new(TrustStore::default());
    let canonical = workspace.path().canonicalize().unwrap();
    let policy = SandboxPolicy::workspace_write(canonical.to_str().unwrap());
    // Keep the default request budget. Each request starts a sandboxed worker, and on macOS that
    // start alone can take longer than a short budget.
    let host = PluginHost::new(trust.clone(), policy);
    let registry = Registry::new(vec![core("Core")]);
    let untrusted = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap_err();
    assert_eq!(untrusted.stage, ReloadStage::Handshake);
    assert!(untrusted.diagnostic.message.contains("untrusted"));
    assert!(
        registry
            .pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new())
            .tool("repo.check")
            .is_none()
    );

    let mismatch = WORKER.replace(r#""tools":["repo.check"]"#, r#""tools":["other"]"#);
    process_plugin(workspace.path(), &mismatch);
    grant(&trust, workspace.path(), &directory);
    let error = registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap_err();
    assert_eq!(error.stage, ReloadStage::Handshake);
    assert_eq!(error.diagnostic.pointer, "/capabilities");

    process_plugin(workspace.path(), WORKER);
    let approved = grant(&trust, workspace.path(), &directory);
    registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap();
    let snap = registry.pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new());
    let tool = snap.tool("repo.check").unwrap();
    struct OverlayTool(ToolSpec);

    impl Tool for OverlayTool {
        fn spec(&self) -> &ToolSpec {
            &self.0
        }

        fn call<'a>(&'a self, _args: Value, _ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
            Box::pin(async { ToolOutput::ok("overlay") })
        }
    }

    let overlay = Arc::new(OverlayTool(tool.spec().clone()));
    registry
        .publish_overlay(
            &addr(),
            vec![Contribution {
                origin: Origin::Session,
                plugin_id: "host".into(),
                order: 0,
                item: Item::Tool(overlay),
            }],
        )
        .unwrap();
    let scoped = registry.pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new());
    assert!(Arc::ptr_eq(&scoped.tool("repo.check").unwrap(), &tool));
    assert!(!Arc::ptr_eq(
        &registry.pin(&addr()).tool("repo.check").unwrap(),
        &tool
    ));
    let ctx = ToolCtx {
        caller_env: None,
        workspace: workspace.path().into(),
        run: RunPolicy::HOST,
        session_uid: None,
    };
    let success = tool.call(json!({}), &ctx).await;
    assert!(!success.is_error, "{}", success.content);
    assert_eq!(success.content, "checked");
    assert!(!workspace.path().join("probe-write").exists());
    assert!(workspace.path().join("tool-write").exists());

    // The stopped child is the only writer of `child-exit` once the worker lets go of it, so the
    // fifo reads to its end once the child has exited. The worker sends the reader its byte
    // before it starts the child.
    let exit = workspace.path().join("child-exit");
    let made = std::process::Command::new("mkfifo")
        .arg(&exit)
        .status()
        .unwrap();
    assert!(made.success());
    let exited = read_fifo_to_end(exit);
    let timeout = tool.call(json!({"mode": "timeout"}), &ctx).await;
    assert!(
        timeout.is_error && timeout.content.contains("timed out"),
        "{}",
        timeout.content
    );
    #[cfg(unix)]
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    struct PidGuard(Option<i32>);
    impl Drop for PidGuard {
        fn drop(&mut self) {
            #[cfg(unix)]
            if let Some(pid) = self.0.filter(|&id| id > 1) {
                // SAFETY: `pid` is the test child recorded by the worker, guarded to > 1.
                unsafe { kill(pid, 9) };
            }
        }
    }
    let pid = fs::read_to_string(workspace.path().join("child-pid")).unwrap();
    let mut guard = PidGuard(pid.trim().parse::<i32>().ok());
    let rest = tokio::time::timeout(Duration::from_secs(30), exited)
        .await
        .unwrap_or_else(|_| panic!("timed-out plugin left the running child {}", pid.trim()))
        .unwrap()
        .unwrap();
    guard.0 = None;
    assert!(rest.is_empty());

    for _ in 0..2 {
        let error = tool.call(json!({"mode": "broken"}), &ctx).await;
        assert!(
            error.is_error && error.content.contains("did not match"),
            "{}",
            error.content
        );
    }
    assert_eq!(
        host.breaker_for(workspace.path())
            .unwrap()
            .health("repo.process", &approved.content_hash),
        Health::Quarantined
    );
    assert!(snap.tool("repo.check").is_none());
    assert_eq!(snap.sections(), [("core".to_owned(), "Core".to_owned())]);
    assert!(tool.call(json!({}), &ctx).await.is_error);

    host.breaker_for(workspace.path())
        .unwrap()
        .reset("repo.process", &approved.content_hash);
    let revised = format!("{WORKER}\n# New pinned contents\n");
    process_plugin(workspace.path(), &revised);
    let denied = tool.call(json!({}), &ctx).await;
    assert!(
        denied.is_error && denied.content.contains("contents changed"),
        "{}",
        denied.content
    );
    let replacement = grant(&trust, workspace.path(), &directory);
    assert_ne!(replacement.content_hash, approved.content_hash);
    registry
        .plugin_reload(&host, workspace.path(), &directory)
        .await
        .unwrap();
    assert!(
        registry
            .pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new())
            .tool("repo.check")
            .is_some()
    );
}

#[tokio::test]
async fn command_tool_writes_only_under_the_effective_workspace_policy() {
    let unrelated_dir = TempDir::new().unwrap();
    let unrelated = unrelated_dir.path().canonicalize().unwrap();
    let cases = [
        (
            SandboxPolicy {
                mode: SandboxMode::WorkspaceWrite,
                ..SandboxPolicy::read_only()
            },
            false,
        ),
        (SandboxPolicy::danger_full_access(), true),
        (
            SandboxPolicy::workspace_write(unrelated.to_str().unwrap()),
            false,
        ),
    ];
    let script = WORKER.replace(
        r#"    [ -n "${TMPDIR:-}" ] || exit 5
    : > "$TMPDIR/tool-write" || exit 5"#,
        r#"    if ( : > tool-write ) 2>/dev/null; then
        [ -n "${TMPDIR:-}" ] || exit 5
    else
        [ -z "${TMPDIR:-}" ] || exit 5
    fi"#,
    );
    assert_ne!(script, WORKER);
    for (policy, should_write) in cases {
        let workspace = TempDir::new().unwrap();
        let directory = process_plugin(workspace.path(), &script);
        let trust = Arc::new(TrustStore::default());
        grant(&trust, workspace.path(), &directory);
        let host = PluginHost::new(trust, policy);
        let registry = Registry::new(vec![]);
        registry
            .plugin_reload(&host, workspace.path(), &directory)
            .await
            .unwrap();
        let tool = registry
            .pin_for_workspace(&addr(), workspace.path(), &BTreeSet::new())
            .tool("repo.check")
            .unwrap();
        let output = tool
            .call(
                json!({}),
                &ToolCtx {
                    caller_env: None,
                    workspace: workspace.path().into(),
                    run: RunPolicy::HOST,
                    session_uid: None,
                },
            )
            .await;
        assert_eq!(output, ToolOutput::ok("checked"));
        assert_eq!(workspace.path().join("tool-write").exists(), should_write);
        assert!(!workspace.path().join("probe-write").exists());
    }
}

#[tokio::test]
async fn reload_cas_keeps_concurrent_global_publication() {
    use std::future::{Future, poll_fn};
    use std::task::Poll;

    let workspace = TempDir::new().unwrap();
    let blocked = WORKER.replace(
        "  *initialize*)",
        "  *initialize*)\n    while [ ! -f release ]; do :; done",
    );
    let directory = process_plugin(workspace.path(), &blocked);
    let trust = Arc::new(TrustStore::default());
    grant(&trust, workspace.path(), &directory);
    let host = PluginHost::new(trust, SandboxPolicy::read_only());
    let registry = Registry::new(vec![core("Old core")]);
    let mut reload = Box::pin(registry.plugin_reload(&host, workspace.path(), &directory));
    poll_fn(|cx| match reload.as_mut().poll(cx) {
        Poll::Pending => Poll::Ready(()),
        Poll::Ready(_) => panic!("reload completed before the isolated handshake was released"),
    })
    .await;
    let revision = registry
        .publish_global(vec![core("Concurrent core")])
        .unwrap();
    fs::write(workspace.path().join("release"), b"").unwrap();
    let error = reload.await.unwrap_err();
    assert_eq!(error.stage, ReloadStage::Publication);
    assert_eq!(error.retained_revision, revision);
    assert!(
        registry
            .plugin_doc(workspace.path(), "repo.process")
            .is_none()
    );
    assert_eq!(
        registry.pin(&addr()).sections(),
        [("core".to_owned(), "Concurrent core".to_owned())]
    );
}

/// Reads `fifo` on a blocking thread and sends what follows its first byte once every writer has
/// closed it. The writer under test sends that byte right after it opens the fifo. The read end
/// opens beside a writer of its own before this returns, so no `open` on either side waits for
/// the other end, and that writer closes once the byte arrives. A nonblocking reader opened
/// first lets that writer open without waiting.
fn read_fifo_to_end(fifo: PathBuf) -> tokio::sync::oneshot::Receiver<std::io::Result<Vec<u8>>> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    let (tx, rx) = tokio::sync::oneshot::channel();
    let opened = (|| {
        let probe = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&fifo)?;
        let held = fs::OpenOptions::new().write(true).open(&fifo)?;
        let reader = fs::File::open(&fifo)?;
        drop(probe);
        Ok((reader, held))
    })();
    std::thread::spawn(move || {
        let read = opened.and_then(|(mut reader, held): (fs::File, fs::File)| {
            reader.read_exact(&mut [0u8; 1])?;
            drop(held);
            let mut rest = Vec::new();
            reader.read_to_end(&mut rest).map(|_| rest)
        });
        let _ = tx.send(read);
    });
    rx
}

#[test]
fn view_diagnostics_reject_costly_actions_and_canvas_entries_outside_the_snapshot() {
    let costly = r#"
id = "studio"
version = "1"
[capabilities]
slots = ["page"]
tools = [{ name = "generate", class = "read", costly = true }]
[[view]]
id = "gallery"
title = "Gallery"
spec = { sections = [{ kind = "section", actions = [{ kind = "button", label = "Generate", action = { kind = "invoke", tool = "generate" } }] }] }
"#;
    assert_eq!(Manifest::parse(costly).unwrap_err().pointer, "/view/0/spec/sections/0/actions/0/action/tool");

    let workspace = TempDir::new().unwrap();
    let canvas = r#"
id = "studio"
version = "1"
[capabilities]
slots = ["page"]
[[view]]
id = "drawing"
title = "Drawing"
kind = "canvas"
entrypoint = "surfaces/canvas.html"
"#;
    let directory = plugin(workspace.path(), canvas);
    let err = PluginPreview::read(workspace.path(), &directory).err().unwrap();
    assert_eq!(err.pointer, "/view/0/entrypoint");
    fs::create_dir_all(workspace.path().join(&directory).join("surfaces")).unwrap();
    fs::write(workspace.path().join(&directory).join("surfaces/canvas.html"), "<p>Drawing</p>").unwrap();
    assert!(PluginPreview::read(workspace.path(), &directory).is_ok());
    let outside = canvas.replace("surfaces/canvas.html", "surfaces/../canvas.html");
    assert_eq!(Manifest::parse(&outside).unwrap_err().pointer, "/view/0/entrypoint");
}
