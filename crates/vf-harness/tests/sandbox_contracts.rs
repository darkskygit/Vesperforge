//! Contracts for native sandbox enforcement and external runners.

use std::path::Path;

use vf_harness::sandbox::linux::{SeccompArch, SockFilter, network_filter};
use vf_harness::sandbox::seatbelt::{profile, quote_path};
use vf_harness::sandbox::{
    DenialEvidence, RunPolicy, SandboxError, SandboxKind, SandboxMode, SandboxPolicy,
};

mod support;

/// Checks that the one test a child process was asked to run did run and pass. A name that matches
/// no test also exits with success.
#[cfg(unix)]
fn assert_child_passed(output: &std::process::Output) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn seatbelt_profiles_scope_writes_and_network() {
    let dir = tempfile::tempdir().unwrap();
    let extra = dir.path().join("additional");
    let denied = dir.path().join("private.txt");
    std::fs::create_dir(&extra).unwrap();
    std::fs::write(&denied, "private").unwrap();
    let root = dir.path().canonicalize().unwrap();
    let extra = extra.canonicalize().unwrap();
    let denied = denied.canonicalize().unwrap();
    let root_literal = quote_path(&root).unwrap();
    let null = quote_path(&Path::new("/dev/null").canonicalize().unwrap()).unwrap();

    let mut policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
    policy
        .additional_writable_roots
        .push(extra.to_str().unwrap().into());
    policy
        .denied_read_paths
        .push(denied.to_str().unwrap().into());
    policy.allow_network = true;
    let write = profile(&policy).unwrap().unwrap();
    assert!(write.starts_with("(version 1)\n(deny default)\n"));
    assert!(write.contains("(deny file-write*)"));
    assert!(write.contains(&format!("(allow file-write* (literal {null}))")));
    assert!(write.contains(&format!("(allow file-write* (subpath {root_literal}))")));
    assert!(write.contains(&format!(
        "(allow file-write* (subpath {}))",
        quote_path(&extra).unwrap()
    )));
    assert!(write.contains(&format!(
        "(deny file-read* file-write* file-map-executable process-exec (subpath {}))",
        quote_path(&denied).unwrap()
    )));
    assert!(write.contains("(allow network*)"));
    let missing = root.join("missing");
    policy
        .denied_read_paths
        .push(missing.to_str().unwrap().into());
    let with_missing = profile(&policy).unwrap().unwrap();
    assert!(with_missing.contains(&format!(
        "(deny file-read* file-write* file-map-executable process-exec (subpath {}))",
        quote_path(&missing).unwrap()
    )));
    assert!(with_missing.contains(&format!(
        "(deny file-write-unlink (literal {root_literal}))"
    )));

    let tightened = policy.tighten(&SandboxPolicy::read_only());
    let read = profile(&tightened).unwrap().unwrap();
    assert!(read.contains("(deny network*)"));
    assert!(read.contains(&format!("(allow file-write* (literal {null}))")));
    assert!(!read.contains("(allow file-write* (subpath"));
    assert!(read.contains("(deny file-read* file-write* file-map-executable process-exec"));
    assert!(
        profile(&SandboxPolicy::danger_full_access())
            .unwrap()
            .is_none()
    );
}

#[test]
fn seatbelt_escapes_rule_strings_and_rejects_invalid_paths() {
    assert_eq!(
        quote_path(Path::new(r#"/root/a"b\c"#)).unwrap(),
        r#""/root/a\"b\\c""#
    );
    for invalid in ["relative/root", "/root/a\0b", "/root/a\nb", "/root/a\rb"] {
        assert!(matches!(
            quote_path(Path::new(invalid)),
            Err(SandboxError::PolicyInvalid(_))
        ));
        assert!(matches!(
            profile(&SandboxPolicy::workspace_write(invalid)),
            Err(SandboxError::PolicyInvalid(_))
        ));
    }
    let mut invalid = SandboxPolicy::danger_full_access();
    invalid.allow_network = false;
    assert!(matches!(
        profile(&invalid),
        Err(SandboxError::PolicyInvalid(_))
    ));
}

fn run_filter(filter: &[SockFilter], arch: u32, nr: u32, domain: u64) -> u32 {
    let mut pc = 0;
    let mut acc = 0;
    loop {
        let insn = filter[pc];
        pc += 1;
        match insn.code {
            0x20 => {
                acc = match insn.k {
                    0 => nr,
                    4 => arch,
                    16 => domain as u32,
                    20 => (domain >> 32) as u32,
                    offset => panic!("unexpected word offset {offset}"),
                };
            }
            0x15 | 0x35 => {
                let matched = if insn.code == 0x15 {
                    acc == insn.k
                } else {
                    acc >= insn.k
                };
                pc += usize::from(if matched { insn.jt } else { insn.jf });
            }
            0x06 => return insn.k,
            code => panic!("unexpected instruction {code}"),
        }
    }
}

#[test]
fn seccomp_checks_both_architectures_and_socket_families() {
    const KILL: u32 = 0x8000_0000;
    const ALLOW: u32 = 0x7fff_0000;
    const EACCES: u32 = 0x0005_000d;
    for (arch, audit, socket, socketpair) in [
        (SeccompArch::X86_64, 0xc000_003e, 41, 53),
        (SeccompArch::Aarch64, 0xc000_00b7, 198, 199),
    ] {
        let filter = network_filter(arch);
        assert_eq!(filter[1].k, audit);
        assert_eq!(run_filter(&filter, 0, socket, 1), KILL);
        assert_eq!(run_filter(&filter, audit, socket | 0x4000_0000, 1), KILL);
        assert_eq!(run_filter(&filter, audit, 425, 0), EACCES);
        assert_eq!(run_filter(&filter, audit, 64, 0), ALLOW);
        for nr in [socket, socketpair] {
            assert_eq!(run_filter(&filter, audit, nr, 1), ALLOW);
            assert_eq!(run_filter(&filter, audit, nr, (1 << 32) | 1), EACCES);
            for domain in [2, 10] {
                assert_eq!(run_filter(&filter, audit, nr, domain), EACCES);
            }
        }
    }
}

#[test]
fn permission_diagnostics_produce_advisory_denial_evidence() {
    for (kind, stderr) in [
        (
            SandboxKind::LandlockSeccomp,
            "touch: cannot touch '/x': Permission denied",
        ),
        (SandboxKind::Seatbelt, "touch: /x: Operation not permitted"),
    ] {
        let evidence =
            DenialEvidence::classify(kind, SandboxMode::ReadOnly, Some(1), stderr).unwrap();
        assert_eq!(evidence.denied_op, "filesystem");
        assert_eq!(evidence.target_hint.as_deref(), Some("/x"));
        assert_eq!(evidence.exit_code, Some(1));
        assert!(DenialEvidence::classify(kind, SandboxMode::ReadOnly, Some(0), stderr).is_none());
        assert!(
            DenialEvidence::classify(kind, SandboxMode::DangerFullAccess, Some(1), stderr)
                .is_none()
        );
        assert!(
            DenialEvidence::classify(kind, SandboxMode::ReadOnly, Some(1), "broken pipe").is_none()
        );
    }
    let fs = DenialEvidence::classify(
        SandboxKind::LandlockSeccomp,
        SandboxMode::WorkspaceWrite,
        Some(1),
        "touch: cannot touch '/x/network-socket': Read-only file system",
    )
    .unwrap();
    assert_eq!(fs.denied_op, "filesystem");
    assert_eq!(fs.target_hint.as_deref(), Some("/x/network-socket"));
    let error = format!("socket connect: EACCES {}", "x".repeat(600));
    let evidence = DenialEvidence::classify(
        SandboxKind::LandlockSeccomp,
        SandboxMode::WorkspaceWrite,
        Some(1),
        &error,
    )
    .unwrap();
    assert_eq!(evidence.denied_op, "network");
    assert_eq!(evidence.stderr_excerpt.chars().count(), 512);
}

#[test]
fn tightening_preserves_the_strictest_policy_dimensions() {
    let mut user = SandboxPolicy::workspace_write("/repo");
    user.additional_writable_roots = vec!["/shared".into(), "/user-only".into()];
    user.denied_read_paths = vec!["/secrets/user".into()];
    user.allow_network = true;

    let mut project = SandboxPolicy::workspace_write("/repo/src");
    project.additional_writable_roots = vec!["/shared".into(), "/project-only".into()];
    project.denied_read_paths = vec!["/secrets/project".into()];

    let tightened = user.tighten(&project);
    assert_eq!(tightened, project.tighten(&user));
    assert_eq!(tightened, tightened.tighten(&user));
    assert_eq!(tightened, tightened.tighten(&project));
    assert_eq!(tightened.mode, SandboxMode::WorkspaceWrite);
    assert_eq!(tightened.workspace_root.as_deref(), Some("/repo/src"));
    assert_eq!(tightened.additional_writable_roots, ["/shared"]);
    assert_eq!(
        tightened.denied_read_paths,
        ["/secrets/project", "/secrets/user"],
    );
    assert!(!tightened.allow_network);
    assert_eq!(
        tightened,
        tightened.tighten(&SandboxPolicy::danger_full_access())
    );
    for disjoint in ["/other", "/repository", "/repo/../repo/src"] {
        let other = SandboxPolicy::workspace_write(disjoint);
        let tightened = user.tighten(&other);
        assert_eq!(tightened.workspace_root, None);
        assert_eq!(tightened, tightened.tighten(&user));
    }
}

#[tokio::test]
async fn built_in_file_tools_follow_read_only_and_read_exclusions() {
    use serde_json::json;
    use vf_harness::builtin::tools::core_tools_with_sandbox_policy;
    use vf_harness::ext::ToolCtx;

    let workspace = tempfile::tempdir().unwrap();
    let root = workspace.path().canonicalize().unwrap();
    let blocked = root.join("blocked.txt");
    let open = root.join("open.txt");
    std::fs::write(&blocked, "private").unwrap();
    std::fs::write(&open, "public").unwrap();
    let ctx = ToolCtx {
        caller_env: None,
        workspace: root.clone(),
        run: RunPolicy::HOST,
        session_uid: None,
    };

    for mode in [SandboxMode::ReadOnly, SandboxMode::WorkspaceWrite] {
        let mut policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
        policy.mode = mode;
        policy
            .denied_read_paths
            .push(blocked.to_str().unwrap().into());
        let tools = core_tools_with_sandbox_policy(Some(policy));
        for (name, kwargs) in [
            ("read", json!({ "path": "blocked.txt" })),
            (
                "edit",
                json!({ "path": "blocked.txt", "old": "private", "new": "changed" }),
            ),
            (
                "write",
                json!({ "path": "blocked.txt", "content": "changed" }),
            ),
            ("read", json!({ "path": "open.txt" })),
            (
                "edit",
                json!({ "path": "open.txt", "old": "public", "new": "changed" }),
            ),
            ("write", json!({ "path": "open.txt", "content": "public" })),
        ] {
            let target = kwargs["path"].as_str().unwrap();
            let denied =
                target == "blocked.txt" || (mode == SandboxMode::ReadOnly && name != "read");
            let tool = tools.iter().find(|tool| tool.spec().name == name).unwrap();
            let out = tool.call(kwargs.clone(), &ctx).await;
            assert_eq!(out.is_error, denied, "{name} {target}: {}", out.content);
            if denied {
                let Some(vf_harness::sandbox::ToolSandbox::Denied { evidence, .. }) =
                    out.sandbox.as_deref()
                else {
                    panic!("missing denial evidence: {}", out.content);
                };
                let evidence = serde_json::to_value(evidence).unwrap();
                assert_eq!(evidence["target_hint"], root.join(target).to_str().unwrap());
                assert_eq!(evidence["denied_op"], "filesystem");
            }
        }
        assert_eq!(std::fs::read_to_string(&blocked).unwrap(), "private");
    }
}

#[tokio::test]
async fn built_in_read_and_write_share_additional_roots() {
    use serde_json::json;
    use vf_harness::builtin::tools::core_tools_with_sandbox_policy;
    use vf_harness::ext::ToolCtx;

    let workspace = tempfile::tempdir().unwrap();
    let extra = tempfile::tempdir().unwrap();
    let root = workspace.path().canonicalize().unwrap();
    let extra = extra.path().canonicalize().unwrap();
    let mut policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
    policy
        .additional_writable_roots
        .push(extra.to_str().unwrap().into());
    let tools = core_tools_with_sandbox_policy(Some(policy));
    let ctx = ToolCtx {
        caller_env: None,
        workspace: root,
        run: RunPolicy::HOST,
        session_uid: None,
    };
    let target = extra.join("file.txt");
    let write = tools
        .iter()
        .find(|tool| tool.spec().name == "write")
        .unwrap();
    let read = tools
        .iter()
        .find(|tool| tool.spec().name == "read")
        .unwrap();
    let out = write
        .call(json!({ "path": target, "content": "allowed" }), &ctx)
        .await;
    assert!(!out.is_error, "{}", out.content);
    let out = read.call(json!({ "path": target }), &ctx).await;
    assert!(!out.is_error, "{}", out.content);
    assert_eq!(out.content, "allowed");
}

#[cfg(unix)]
mod provider {
    use std::path::PathBuf;
    use std::sync::Arc;

    use serde_json::json;
    use vf_harness::builtin::tools::core_tools_with_sandbox_backend;
    use vf_harness::ext::{ToolCtx, ToolOutput};
    use vf_harness::sandbox::{
        FailureKind, ProviderBackend, ProviderLaunch, ProviderRequest, SandboxBackend,
        SandboxProvider, SandboxedCommand, ToolSandbox, default_backend, default_denied_read_paths,
    };

    use super::*;

    const KINDS: [SandboxKind; 3] = [SandboxKind::Container, SandboxKind::Ssh, SandboxKind::Vm];
    const REQUEST: &str = "touch native-fallback";
    const RUNNER: &str = r#"#!/bin/sh
if [ "${VF_HARNESS_TOKEN+x}" ] || [ "${VF_TEST_PROVIDER_INHERIT+x}" ]; then
    printf 'runner inherited host environment\n' >&2
    exit 125
fi
case "$1" in
    success)
        if IFS= read -r input; then exit 125; fi
        printf 'guest received: %s\n' "$2"
        ;;
    denial)
        printf 'touch: /guest/blocked: Permission denied\n' >&2
        exit 1
        ;;
    guest_error) exit 7 ;;
    failure)
        printf 'guest work\n' >> runner-work
        printf 'runner transport: Permission denied\n' >&2
        exit 125
        ;;
    *) exit 125 ;;
esac
"#;

    #[derive(Clone, Copy)]
    enum Reply {
        Run(&'static str),
        Reject,
        Weaken,
        NativeCommand,
        Missing,
    }

    struct Driver {
        runner: PathBuf,
        policy: SandboxPolicy,
        reply: Reply,
    }

    impl SandboxProvider for Driver {
        fn prepare(&self, request: ProviderRequest<'_>) -> Result<ProviderLaunch, SandboxError> {
            assert_eq!(request.program, Path::new("/bin/sh"));
            assert_eq!(request.args, ["-c", REQUEST]);
            assert_eq!(request.cwd, self.runner.parent().unwrap());
            assert_eq!(*request.policy, self.policy);
            let mut launch = ProviderLaunch {
                program: self.runner.clone(),
                args: vec!["success".into(), request.args[1].clone()],
                policy: request.policy.clone(),
            };
            match self.reply {
                Reply::Run(mode) => launch.args[0] = mode.into(),
                Reply::Reject => {
                    return Err(SandboxError::PolicyInvalid(
                        "the runner cannot enforce denied reads".into(),
                    ));
                }
                Reply::Weaken => launch.policy.denied_read_paths.clear(),
                Reply::NativeCommand => launch.program = request.program.to_owned(),
                Reply::Missing => launch.program.set_file_name("missing"),
            }
            Ok(launch)
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        ctx: ToolCtx,
        runner: PathBuf,
        policy: SandboxPolicy,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let workspace = dir.path().canonicalize().unwrap();
            let runner = workspace.join("runner");
            crate::support::write_executable(&runner, RUNNER, 0o700);
            let base = SandboxPolicy::workspace_write("/workspace");
            let mut overlay = SandboxPolicy::workspace_write("/other");
            overlay.denied_read_paths.push("/guest/blocked".into());
            Self {
                _dir: dir,
                ctx: ToolCtx {
                    caller_env: None,
                    workspace,
                    run: RunPolicy::HOST,
                    session_uid: None,
                },
                runner,
                policy: base.tighten(&overlay),
            }
        }

        async fn call(&self, kind: SandboxKind, reply: Reply) -> ToolOutput {
            self.call_with_policy(&self.policy, kind, reply).await
        }

        async fn call_with_policy(
            &self,
            policy: &SandboxPolicy,
            kind: SandboxKind,
            reply: Reply,
        ) -> ToolOutput {
            let backend = self.backend(policy, kind, reply);
            self.bash_with_policy(policy, Arc::new(backend)).await
        }

        fn backend(
            &self,
            policy: &SandboxPolicy,
            kind: SandboxKind,
            reply: Reply,
        ) -> ProviderBackend {
            let mut policy = policy.clone();
            policy
                .denied_read_paths
                .extend(default_denied_read_paths().unwrap());
            ProviderBackend::new(
                kind,
                Driver {
                    runner: self.runner.clone(),
                    policy,
                    reply,
                },
            )
            .unwrap()
        }

        async fn bash(&self, backend: Arc<dyn SandboxBackend>) -> ToolOutput {
            self.bash_with_policy(&self.policy, backend).await
        }

        async fn bash_with_policy(
            &self,
            policy: &SandboxPolicy,
            backend: Arc<dyn SandboxBackend>,
        ) -> ToolOutput {
            let tools = core_tools_with_sandbox_backend(Some(policy.clone()), backend);
            let bash = tools
                .iter()
                .find(|tool| tool.spec().name == "bash")
                .unwrap();
            bash.call(
                json!({ "command": REQUEST, "timeout_ms": 10000 }),
                &self.ctx,
            )
            .await
        }

        fn assert_native_command_did_not_run(&self) {
            assert!(!self.ctx.workspace.join("native-fallback").exists());
        }

        fn runner_work(&self) -> PathBuf {
            self.ctx.workspace.join("runner-work")
        }

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        fn writable_policy(&self) -> SandboxPolicy {
            let mut policy = self.policy.clone();
            policy.workspace_root = Some(self.ctx.workspace.to_str().unwrap().to_owned());
            policy
        }

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        async fn assert_native_would_run(&self, policy: &SandboxPolicy) {
            let native = self
                .bash_with_policy(policy, Arc::from(default_backend()))
                .await;
            assert!(!native.is_error, "{}", native.content);
            let marker = self.ctx.workspace.join("native-fallback");
            assert!(marker.is_file());
            std::fs::remove_file(&marker).unwrap();
        }
    }

    #[tokio::test]
    async fn each_provider_runs_with_core_stdio_and_environment() {
        const INHERIT: &str = "VF_TEST_PROVIDER_INHERIT";
        if std::env::var_os(INHERIT).is_none() {
            let output = tokio::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "provider::each_provider_runs_with_core_stdio_and_environment",
                    "--nocapture",
                ])
                .env(INHERIT, "synthetic")
                .env("VF_HARNESS_TOKEN", "synthetic")
                .output()
                .await
                .unwrap();
            assert_child_passed(&output);
            return;
        }
        let fixture = Fixture::new();
        assert_eq!(fixture.policy.workspace_root, None);
        for (kind, wire) in KINDS.into_iter().zip(["container", "ssh", "vm"]) {
            assert_eq!(serde_json::to_value(kind).unwrap(), wire);
            let output = fixture.call(kind, Reply::Run("success")).await;
            assert!(!output.is_error, "{}", output.content);
            assert!(output.sandbox.is_none());
            assert_eq!(
                output.content,
                format!("guest received: {REQUEST}\n\n[exit 0]")
            );
        }
        fixture.assert_native_command_did_not_run();
    }

    #[tokio::test]
    async fn provider_guest_error_and_denial_are_distinct() {
        let fixture = Fixture::new();
        for kind in KINDS {
            let guest_error = fixture.call(kind, Reply::Run("guest_error")).await;
            assert!(guest_error.is_error);
            assert!(guest_error.sandbox.is_none());
            assert!(guest_error.content.ends_with("[exit 7]"));
            let denied = fixture.call(kind, Reply::Run("denial")).await;
            assert!(denied.is_error);
            let Some(ToolSandbox::Denied {
                evidence,
                access: None,
                ..
            }) = denied.sandbox.as_deref()
            else {
                panic!("expected advisory denial: {denied:?}");
            };
            assert_eq!(evidence.backend, kind);
            assert_eq!(evidence.denied_op, "filesystem");
        }
        fixture.assert_native_command_did_not_run();
    }

    #[tokio::test]
    async fn provider_transport_failure_after_guest_work_is_not_retried() {
        let fixture = Fixture::new();
        let marker = fixture.runner_work();
        for kind in KINDS {
            let failure = fixture.call(kind, Reply::Run("failure")).await;
            assert!(failure.is_error);
            assert!(failure.content.contains("runner transport"));
            assert_eq!(
                failure.sandbox.as_deref(),
                Some(&ToolSandbox::Failed {
                    backend: kind,
                    error: FailureKind::RunnerCrashed
                }),
            );
            assert_eq!(std::fs::read_to_string(&marker).unwrap(), "guest work\n");
            std::fs::remove_file(&marker).unwrap();
        }
        fixture.assert_native_command_did_not_run();
    }

    #[tokio::test]
    async fn invalid_and_unavailable_providers_do_not_fall_back() {
        let fixture = Fixture::new();
        assert_eq!(fixture.policy.workspace_root, None);
        for kind in KINDS {
            for (reply, error) in [
                (Reply::Reject, FailureKind::PolicyInvalid),
                (Reply::Weaken, FailureKind::PolicyInvalid),
                (Reply::NativeCommand, FailureKind::PolicyInvalid),
                (Reply::Missing, FailureKind::Unavailable),
            ] {
                let output = fixture.call(kind, reply).await;
                assert!(output.is_error, "{}", output.content);
                assert_eq!(
                    output.sandbox.as_deref(),
                    Some(&ToolSandbox::Failed {
                        backend: kind,
                        error
                    }),
                    "{}",
                    output.content,
                );
            }
        }
        fixture.assert_native_command_did_not_run();
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn failed_providers_do_not_run_a_command_that_would_succeed_natively() {
        let fixture = Fixture::new();
        let workspace = &fixture.ctx.workspace;
        if !super::native::require_sandbox(workspace).await {
            return;
        }
        let policy = fixture.writable_policy();
        for kind in KINDS {
            for (reply, error) in [
                (Reply::Reject, FailureKind::PolicyInvalid),
                (Reply::Missing, FailureKind::Unavailable),
            ] {
                fixture.assert_native_would_run(&policy).await;

                let failure = fixture.call_with_policy(&policy, kind, reply).await;
                assert!(failure.is_error, "{}", failure.content);
                assert_eq!(
                    failure.sandbox.as_deref(),
                    Some(&ToolSandbox::Failed {
                        backend: kind,
                        error
                    }),
                );
                fixture.assert_native_command_did_not_run();
            }
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    struct MismatchedBackend;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    impl SandboxBackend for MismatchedBackend {
        fn kind(&self) -> SandboxKind {
            SandboxKind::Container
        }

        fn is_available(&self) -> bool {
            true
        }

        fn prepare(
            &self,
            program: &Path,
            args: &[String],
            cwd: &Path,
            env_clear_keys: &[&str],
            policy: &SandboxPolicy,
        ) -> Result<SandboxedCommand, SandboxError> {
            default_backend().prepare(program, args, cwd, env_clear_keys, policy)
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn core_rejects_a_backend_that_prepares_a_different_runner_kind() {
        let fixture = Fixture::new();
        if !super::native::require_sandbox(&fixture.ctx.workspace).await {
            return;
        }
        let policy = fixture.writable_policy();
        fixture.assert_native_would_run(&policy).await;
        let output = fixture
            .bash_with_policy(&policy, Arc::new(MismatchedBackend))
            .await;
        assert_eq!(
            output.sandbox.as_deref(),
            Some(&ToolSandbox::Failed {
                backend: SandboxKind::Container,
                error: FailureKind::PolicyInvalid,
            }),
        );
        assert!(
            output.content.contains("does not match"),
            "{}",
            output.content
        );
        fixture.assert_native_command_did_not_run();
    }

    struct MismatchedPolicy(ProviderBackend);

    impl SandboxBackend for MismatchedPolicy {
        fn kind(&self) -> SandboxKind {
            self.0.kind()
        }

        fn is_available(&self) -> bool {
            self.0.is_available()
        }

        fn prepare(
            &self,
            program: &Path,
            args: &[String],
            cwd: &Path,
            env_clear_keys: &[&str],
            policy: &SandboxPolicy,
        ) -> Result<SandboxedCommand, SandboxError> {
            let mut modified = policy.clone();
            modified.allow_network = true;
            self.0
                .prepare(program, args, cwd, env_clear_keys, &modified)
        }
    }

    #[tokio::test]
    async fn core_rejects_matching_provider_kind_with_different_policy() {
        let fixture = Fixture::new();
        let mut modified = fixture.policy.clone();
        modified.allow_network = true;
        let backend = MismatchedPolicy(fixture.backend(
            &modified,
            SandboxKind::Container,
            Reply::Run("failure"),
        ));
        let failure = fixture.bash(Arc::new(backend)).await;
        assert!(failure.is_error, "{}", failure.content);
        assert_eq!(
            failure.sandbox.as_deref(),
            Some(&ToolSandbox::Failed {
                backend: SandboxKind::Container,
                error: FailureKind::PolicyInvalid,
            }),
        );
        assert!(
            failure
                .content
                .contains("does not match the selected policy")
        );
        assert!(!fixture.runner_work().exists());
        fixture.assert_native_command_did_not_run();
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod native {
    use super::*;
    use serde_json::{Value, json};
    use vf_harness::builtin::tools::{core_tools, core_tools_with_sandbox_policy};
    use vf_harness::ext::{ToolCtx, ToolOutput};
    use vf_harness::sandbox::default_backend;

    async fn bash(workspace: &Path, policy: Option<SandboxPolicy>, command: &str) -> ToolOutput {
        let tools = if policy.is_none() {
            core_tools()
        } else {
            core_tools_with_sandbox_policy(policy)
        };
        let tool = tools
            .into_iter()
            .find(|tool| tool.spec().name == "bash")
            .unwrap();
        let ctx = ToolCtx {
            caller_env: None,
            workspace: workspace.to_owned(),
            run: RunPolicy::HOST,
            session_uid: None,
        };
        tool.call(json!({ "command": command, "timeout_ms": 10000 }), &ctx)
            .await
    }

    fn quote_shell(path: &Path) -> String {
        format!("'{}'", path.to_str().unwrap().replace('\'', "'\"'\"'"))
    }

    fn assert_denial(out: &ToolOutput, op: &str) -> Value {
        assert!(out.is_error, "{}", out.content);
        let Some(vf_harness::sandbox::ToolSandbox::Denied { evidence, .. }) =
            out.sandbox.as_deref()
        else {
            panic!("missing denial evidence: {}", out.content);
        };
        let evidence = serde_json::to_value(evidence).unwrap();
        assert_eq!(evidence["denied_op"], op, "{}", out.content);
        evidence
    }

    pub(super) async fn require_sandbox(workspace: &Path) -> bool {
        #[cfg(target_os = "linux")]
        match vf_harness::sandbox::linux::probe_landlock_abi() {
            Ok(abi) if abi >= 3 => {}
            unsupported => {
                let out = bash(workspace, None, "touch ran_without_sandbox").await;
                assert!(
                    out.is_error && out.content.starts_with("sandbox unavailable"),
                    "{}",
                    out.content
                );
                assert!(!workspace.join("ran_without_sandbox").exists());
                assert!(
                    std::env::var_os("VF_REQUIRE_OS_SANDBOX").is_none(),
                    "native sandbox required: {unsupported:?}"
                );
                eprintln!("native enforcement unavailable: {unsupported:?}");
                return false;
            }
        }
        let out = bash(workspace, None, "true").await;
        assert!(
            !out.is_error,
            "native sandbox failed to start: {}",
            out.content
        );
        true
    }

    #[tokio::test]
    async fn read_only_and_workspace_write_are_enforced() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = workspace.path().canonicalize().unwrap();
        if !require_sandbox(&root).await {
            return;
        }

        let workspace_policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
        let readonly = workspace_policy.tighten(&SandboxPolicy::read_only());
        let command = format!("LC_ALL=C touch {}", quote_shell(&root.join("blocked")));
        let blocked = bash(&root, Some(readonly), &command).await;
        let evidence = assert_denial(&blocked, "filesystem");
        assert_eq!(evidence["mode"], "read-only");
        assert!(!root.join("blocked").exists());

        let writable = bash(&root, None, "printf ok > ok.txt").await;
        assert!(!writable.is_error, "{}", writable.content);
        assert_eq!(std::fs::read_to_string(root.join("ok.txt")).unwrap(), "ok");

        let outside_root = outside.path().canonicalize().unwrap();
        let escape = outside_root.join("outside.txt");
        let command = format!("LC_ALL=C touch {}", quote_shell(&escape));
        let blocked = bash(&root, None, &command).await;
        let evidence = assert_denial(&blocked, "filesystem");
        assert_eq!(evidence["target_hint"], escape.to_str().unwrap());
        assert!(!escape.exists());

        let mut expanded = workspace_policy;
        expanded
            .additional_writable_roots
            .push(outside_root.to_str().unwrap().into());
        let allowed = bash(&root, Some(expanded), &command).await;
        assert!(!allowed.is_error, "{}", allowed.content);
        assert!(escape.exists());
    }

    #[tokio::test]
    async fn tightening_workspace_root_limits_native_writes() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path().canonicalize().unwrap();
        let nested = root.join("nested");
        std::fs::create_dir(&nested).unwrap();
        if !require_sandbox(&root).await {
            return;
        }

        let user = SandboxPolicy::workspace_write(root.to_str().unwrap());
        let project = SandboxPolicy::workspace_write(nested.to_str().unwrap());
        let tightened = user.tighten(&project);
        let parent_file = root.join("parent.txt");
        let nested_file = nested.join("allowed.txt");
        let parent_write = format!("LC_ALL=C touch {}", quote_shell(&parent_file));
        let before = bash(&root, Some(user), &parent_write).await;
        assert!(!before.is_error, "{}", before.content);
        std::fs::remove_file(&parent_file).unwrap();

        let denied = bash(&root, Some(tightened.clone()), &parent_write).await;
        assert_denial(&denied, "filesystem");
        assert!(!parent_file.exists());
        let child_write = format!("LC_ALL=C touch {}", quote_shell(&nested_file));
        let allowed = bash(&root, Some(tightened), &child_write).await;
        assert!(!allowed.is_error, "{}", allowed.content);
        assert!(nested_file.is_file());
    }

    #[tokio::test]
    async fn restricted_policy_never_starts_with_an_invalid_root() {
        let workspace = tempfile::tempdir().unwrap();
        let policy = SandboxPolicy::workspace_write("relative");
        let out = bash(workspace.path(), Some(policy), "touch ran").await;
        assert!(
            out.is_error && out.content.starts_with("invalid sandbox policy"),
            "{}",
            out.content
        );
        assert!(!workspace.path().join("ran").exists());

        #[cfg(target_os = "linux")]
        {
            let root = workspace.path().canonicalize().unwrap();
            let mut policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
            policy
                .denied_read_paths
                .push(root.join(".ssh").to_str().unwrap().into());
            let out = bash(workspace.path(), Some(policy), "touch ran").await;
            assert!(
                out.is_error && out.content.starts_with("invalid sandbox policy"),
                "{}",
                out.content
            );
            assert!(!workspace.path().join("ran").exists());
        }
    }

    #[tokio::test]
    async fn full_access_can_write_outside_the_workspace() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("host.txt");
        let command = format!("printf host > {}", quote_shell(&target));
        let policy = SandboxPolicy::danger_full_access();
        let out = bash(workspace.path(), Some(policy), &command).await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(std::fs::read_to_string(target).unwrap(), "host");
    }

    #[tokio::test]
    async fn default_sensitive_paths_child() {
        let Some(workspace) = std::env::var_os("VF_TEST_SANDBOX_WORKSPACE") else {
            return;
        };
        let workspace = std::path::PathBuf::from(workspace);
        let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap());
        let visible = home.join("public");
        let path = home.join(".ssh").join("test.txt");
        let args = format!("LC_ALL=C cat {}", quote_shell(&path));
        for policy in [None, Some(SandboxPolicy::read_only())] {
            let denied = bash(&workspace, policy, &args).await;
            let evidence = assert_denial(&denied, "filesystem");
            assert_eq!(evidence["target_hint"], path.to_str().unwrap());
        }

        let tools = core_tools_with_sandbox_policy(Some(SandboxPolicy::read_only()));
        let read = tools
            .iter()
            .find(|tool| tool.spec().name == "read")
            .unwrap();
        let ctx = ToolCtx {
            caller_env: None,
            workspace: home,
            run: RunPolicy::HOST,
            session_uid: None,
        };
        let denied = read.call(json!({ "path": ".ssh/test.txt" }), &ctx).await;
        let evidence = assert_denial(&denied, "filesystem");
        assert_eq!(evidence["target_hint"], path.to_str().unwrap());
        let visible = bash(&workspace, None, &format!("cat {}", quote_shell(&visible))).await;
        assert!(
            !visible.is_error && visible.content.starts_with("visible"),
            "{}",
            visible.content
        );
    }

    #[tokio::test]
    async fn default_sensitive_paths_are_denied_by_the_os() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        if !require_sandbox(&root).await {
            return;
        }
        let home = root.join("home");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(home.join(".ssh")).unwrap();
        std::fs::create_dir(&workspace).unwrap();
        std::fs::write(home.join(".ssh/test.txt"), "synthetic private file").unwrap();
        std::fs::write(home.join("public"), "visible").unwrap();
        let output = tokio::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "native::default_sensitive_paths_child",
                "--nocapture",
            ])
            .env("HOME", home)
            .env("VF_TEST_SANDBOX_WORKSPACE", workspace)
            .output()
            .await
            .unwrap();
        assert_child_passed(&output);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn workspace_temp_files_use_the_writable_root() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path().canonicalize().unwrap();
        if !require_sandbox(&root).await {
            return;
        }
        let out = bash(
            &root,
            None,
            r#"set -e; file=$(mktemp); printf '%s\n' "$file""#,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        let created = Path::new(out.content.lines().next().unwrap());
        assert_eq!(created.parent(), Some(root.as_path()));
        assert!(created.is_file());
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn seatbelt_protects_excluded_entries_and_their_ancestors() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let inner = root.join("inside");
        std::fs::create_dir(&inner).unwrap();
        let protected = inner.join("private.txt");
        std::fs::write(&protected, "protected").unwrap();
        let mut policy = SandboxPolicy::workspace_write(root.to_str().unwrap());
        policy
            .denied_read_paths
            .push(protected.to_str().unwrap().into());
        for (source, dest) in [(&protected, "moved.txt"), (&inner, "moved-dir")] {
            let dest = root.join(dest);
            let command = format!("LC_ALL=C mv {} {}", quote_shell(source), quote_shell(&dest));
            let out = bash(&root, Some(policy.clone()), &command).await;
            assert!(out.is_error, "{}", out.content);
            assert!(!dest.exists());
            assert!(protected.is_file());
        }
        let command = format!("LC_ALL=C cat {}", quote_shell(&protected));
        assert_denial(&bash(&root, Some(policy), &command).await, "filesystem");
    }

    #[test]
    fn socket_child() {
        let Ok(address) = std::env::var("VF_TEST_SANDBOX_SOCKET") else {
            return;
        };
        #[cfg(target_os = "linux")]
        std::os::unix::net::UnixStream::pair().expect("Unix IPC is available");
        if let Err(err) = std::net::TcpStream::connect(address) {
            eprintln!("TCP connect: {err}");
            std::process::exit(1);
        }
    }

    #[tokio::test]
    async fn network_policy_blocks_tcp_and_allows_explicit_network_access() {
        let workspace = tempfile::tempdir().unwrap();
        if !require_sandbox(workspace.path()).await {
            return;
        }

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let program = std::env::current_exe().unwrap();
        let args = [
            "--exact".into(),
            "native::socket_child".into(),
            "--nocapture".into(),
        ];
        let backend = default_backend();

        for allow_network in [false, true] {
            let mut policy = SandboxPolicy::read_only();
            policy.allow_network = allow_network;
            let mut cmd = backend
                .prepare(&program, &args, workspace.path(), &[], &policy)
                .unwrap()
                .into_command()
                .unwrap();
            cmd.env("VF_TEST_SANDBOX_SOCKET", &address);
            let output = cmd.output().await.unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            // The child must run its test in both cases. Without network access that test exits early.
            assert!(stdout.contains("running 1 test\n"), "{stdout}\n{stderr}");
            assert_eq!(
                (output.status.success(), stdout.contains("1 passed")),
                (allow_network, allow_network),
                "{stdout}\n{stderr}"
            );
            if !allow_network {
                let evidence = DenialEvidence::classify(
                    backend.kind(),
                    policy.mode,
                    output.status.code(),
                    &stderr,
                )
                .unwrap_or_else(|| panic!("missing network denial: {stderr}"));
                assert_eq!(evidence.denied_op, "network");
            }
        }
    }
}
