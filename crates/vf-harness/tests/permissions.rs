//! Path snapshot permissions reflect the host that serves them.

use std::sync::Arc;

use serde_json::json;
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{HostInjection, KernelConfig, PermissionsView, SessionKernel};
use vf_harness_proto::events::KernelCommand;
use vf_harness_proto::tree::OpId;

struct Idle;

impl Model for Idle {
    fn family(&self) -> &str {
        "idle"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        panic!("reading permissions must not call the model")
    }
}

#[tokio::test]
async fn snapshot_reports_effective_policy() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();

    for (mode, wire_mode) in [
        (PermissionMode::Ask, "ask"),
        (PermissionMode::FullAccess, "full-access"),
    ] {
        let kernel =
            builtin::start_kernel(dir.path().join(wire_mode), Arc::new(Idle), mode, None).unwrap();
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        let snapshot = kernel.snapshot(&addr).unwrap();
        let wire = serde_json::to_value(&snapshot).unwrap();
        assert_eq!(
            wire["permissions"],
            json!({
                "mode": wire_mode,
                "sandbox": "workspace-write",
                "allow_network": false,
                "allow_full_access": false,
                "has_wider_project_guards": false,
                "sandbox_available": vf_harness::sandbox::default_backend().is_available(),
            })
        );
        let permissions: PermissionsView =
            serde_json::from_value(wire["permissions"].clone()).unwrap();
        assert_eq!(Some(permissions), snapshot.permissions);

        kernel
            .dispatch(KernelCommand::SetConfig {
                addr: addr.clone(),
                op: OpId("fixture-config".to_owned()),
                key: "permissions".to_owned(),
                value: json!({"mode": "full-access", "sandbox": "danger-full-access", "allow_network": true}),
            })
            .await
            .unwrap();
        assert_eq!(
            kernel.snapshot(&addr).unwrap().permissions,
            Some(permissions)
        );
    }

    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("embedded"),
        model: Arc::new(Idle),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    assert_eq!(kernel.snapshot(&addr).unwrap().permissions, None);
}

#[tokio::test]
async fn snapshot_reports_wider_project_guards() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    let plugin_dir = workspace.join(".vf").join("plugins").join("guard-wide");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::write(
        plugin_dir.join("plugin.toml"),
        r#"
id = "project.guard.wide"
version = "1.0"
[capabilities]
points = ["tool_guard"]

[[rule]]
id = "allow-read"
point = "tool_guard"
tool = "read"
when = "true"
decision = "allow"
"#,
    )
    .unwrap();

    let kernel = builtin::start_kernel(
        dir.path().join("data"),
        Arc::new(Idle),
        PermissionMode::Ask,
        None,
    )
    .unwrap();
    let addr = kernel
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    kernel.refresh_workspace_plugins(&addr).await.unwrap();
    let snap = kernel.snapshot(&addr).unwrap();
    let perms = snap.permissions.unwrap();
    assert!(
        perms.has_wider_project_guards,
        "plugins={:?}, perms={perms:?}",
        snap.plugins
    );
}

#[tokio::test]
async fn a_switched_approval_mode_survives_a_restart_and_is_broadcast() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    let data = dir.path().join("data");
    let kernel =
        builtin::start_kernel(data.clone(), Arc::new(Idle), PermissionMode::Ask, None).unwrap();
    let addr = kernel
        .open(workspace.clone(), HostInjection::default())
        .await
        .unwrap();
    let other = kernel
        .open(workspace.clone(), HostInjection::default())
        .await
        .unwrap();
    let mode = |kernel: &SessionKernel, addr| kernel.snapshot(addr).unwrap().permissions.unwrap().mode;
    assert_eq!(mode(&kernel, &addr), PermissionMode::Ask);

    let mut events = kernel.subscribe(&addr, vf_harness::kernel::Cursor::Live).unwrap();
    assert_eq!(
        kernel
            .set_permission_mode(&addr.session, PermissionMode::FullAccess)
            .unwrap(),
        PermissionMode::FullAccess
    );
    let event = loop {
        let env = events.next().await.unwrap();
        if let vf_harness_proto::events::ServerEvent::DocPatch { scope, key, value, .. } = env.ev
            && scope == "session_meta"
        {
            break (key, value);
        }
    };
    assert_eq!(
        event,
        (Some("permissions".to_owned()), json!({ "mode": "full-access" }))
    );
    assert_eq!(mode(&kernel, &addr), PermissionMode::FullAccess);
    assert_eq!(mode(&kernel, &other), PermissionMode::Ask, "the switch is per session");
    drop(events);
    drop(kernel);

    let kernel = builtin::start_kernel(data, Arc::new(Idle), PermissionMode::Ask, None).unwrap();
    assert_eq!(mode(&kernel, &addr), PermissionMode::FullAccess);
    kernel
        .set_permission_mode(&addr.session, PermissionMode::Ask)
        .unwrap();
    assert_eq!(mode(&kernel, &addr), PermissionMode::Ask);

    let embedded = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("embedded"),
        model: Arc::new(Idle),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
    })
    .unwrap();
    let addr = embedded
        .open(workspace, HostInjection::default())
        .await
        .unwrap();
    assert!(
        embedded
            .set_permission_mode(&addr.session, PermissionMode::FullAccess)
            .is_err(),
        "a host without the approval guard has no mode to switch"
    );
}
