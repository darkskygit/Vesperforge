//! Exercise the installed service through a live harness and a confined stdio peer.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::oneshot;

use reqwest::{Client, Response};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use vf_harness::ext::breaker::Health;
use vf_harness::ext::reload::{PluginHost, PluginPreview};
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::{AccessToken, guard, router};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{HostInjection, KernelConfig, Secret, SessionKernel};
use vf_harness::sandbox::{
    PROVIDER_RUNNER_FAILURE_CODE, ProviderBackend, ProviderLaunch, ProviderRequest, SandboxBackend,
    SandboxError, SandboxKind, SandboxPolicy, SandboxProvider,
};
use vf_harness_proto::events::KernelCommand;
use vf_harness_proto::tree::{OpId, SessionAddr};

const BEARER: &str = "fictional-host-only";
const MANIFEST: &str = r#"
id = "charts"
version = "1"
[capabilities]
uses_services = ["metrics"]
"#;

const WORKER: &str = r#"#!/bin/sh
set -eu
[ -z "${HOME-}${VF_HARNESS_TOKEN-}" ] || exit 1
count=0
while IFS= read -r frame; do
    case "$frame" in
        *fictional-host-only*|*fictional-cookie*) exit 1 ;;
    esac
    id=$(printf '%s\n' "$frame" | sed -n 's/.*"id":\([0-9]*\),.*/\1/p')
    case "$frame" in
        *'"method":"data.get"'*'"params":{"path":"series/latest"}'*)
            count=$((count+1))
            printf '{"jsonrpc":"2.0","id":%s,"result":{"count":%s}}\n' "$id" "$count" ;;
        *'"path":"invalid"'*) printf 'malformed\n' ;;
        *'"path":"wrong-id"'*) printf '{"jsonrpc":"2.0","id":0,"result":{}}\n' ;;
        *'"path":"unexpected"'*) printf '{"jsonrpc":"2.0","id":%s,"method":"other","result":{}}\n' "$id" ;;
        *) exit 2 ;;
    esac
done
"#;

struct NoModel;

impl Model for NoModel {
    fn family(&self) -> &str {
        "unused"
    }

    fn complete<'a>(
        &'a self,
        _: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        panic!("a data read must not invoke the model")
    }
}

struct Server {
    data: TempDir,
    workspace: TempDir,
    registry: Arc<Registry>,
    kernel: SessionKernel,
    base: String,
    client: Client,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn project(workspace: &Path) {
    let directory = Path::new(".vf");
    fs::create_dir_all(workspace.join(directory)).unwrap();
    fs::write(workspace.join(directory).join("plugin.toml"), MANIFEST).unwrap();
}

impl Server {
    async fn new() -> Self {
        Self::start(None).await
    }

    async fn start(backend: Option<Arc<dyn SandboxBackend>>) -> Self {
        let data = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        project(workspace.path());
        let registry = Arc::new(Registry::new(Vec::new()));
        let config = KernelConfig {
            data_dir: data.path().to_owned(),
            registry: registry.clone(),
            model: Arc::new(NoModel),
            streams: None,
        };
        let kernel = if let Some(backend) = backend {
            let trust = TrustStore::json_file(data.path().join("plugin-trust.json")).unwrap();
            let host = PluginHost::new(Arc::new(trust), SandboxPolicy::read_only())
                .with_sandbox_backend(backend);
            SessionKernel::start_with_plugin_host(config, Arc::new(host))
        } else {
            SessionKernel::start(config)
        }
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let auth = AccessToken::new(Secret::new(BEARER.into())).unwrap();
        let app = guard(router(kernel.clone()), addr, Some(auth)).unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            data,
            workspace,
            registry,
            kernel,
            base: format!("http://{addr}"),
            client: Client::new(),
            task,
        }
    }

    fn service(&self) -> PathBuf {
        self.data.path().join("services/metrics")
    }

    fn install(&self) -> String {
        let dir = self.service();
        fs::create_dir_all(&dir).unwrap();
        let workspace = self.workspace.path().canonicalize().unwrap();
        let preview = PluginPreview::read(&workspace, Path::new(".vf")).unwrap();
        fs::write(dir.join("daemon"), WORKER).unwrap();
        fs::write(
            dir.join("service.toml"),
            format!(
                r#"sha256 = "{:x}"
[[grant]]
workspace = "{}"
plugin_id = "charts"
content_hash = "{}"
"#,
                Sha256::digest(WORKER.as_bytes()),
                workspace.display(),
                preview.content_hash
            ),
        )
        .unwrap();
        preview.content_hash
    }

    async fn open(&self, workspace: &Path) -> SessionAddr {
        self.kernel
            .open(
                workspace.canonicalize().unwrap(),
                HostInjection {
                    system_prompt: Some("fixture".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap()
    }

    async fn fork(&self, addr: &SessionAddr) -> SessionAddr {
        let branch = self
            .kernel
            .dispatch(KernelCommand::Fork {
                addr: addr.clone(),
                op: OpId("fork".into()),
                at: self.kernel.snapshot(addr).unwrap().head.unwrap(),
                name: "other".into(),
            })
            .await
            .unwrap()
            .branch
            .unwrap();
        SessionAddr {
            session: addr.session.clone(),
            branch,
        }
    }

    fn issue_url(&self, addr: &SessionAddr) -> String {
        format!(
            "{}/v1/sessions/{}/branches/{}/plugins/charts/data-token",
            self.base, addr.session, addr.branch
        )
    }

    async fn issue(&self, addr: &SessionAddr) -> Response {
        self.client
            .post(self.issue_url(addr))
            .bearer_auth(BEARER)
            .header("content-type", "application/json")
            .body("{}")
            .send()
            .await
            .unwrap()
    }

    async fn token(&self, addr: &SessionAddr) -> String {
        let response = self.issue(addr).await;
        assert_eq!(response.status(), 200);
        assert_eq!(response.headers()["cache-control"], "no-store");
        let body: Value = serde_json::from_slice(&response.bytes().await.unwrap()).unwrap();
        body["token"].as_str().unwrap().to_owned()
    }

    async fn get(&self, token: &str, path: &str) -> Response {
        self.client
            .get(format!("{}/plugin-data/{token}/{path}", self.base))
            .bearer_auth(BEARER)
            .header("cookie", "example=fictional-cookie")
            .send()
            .await
            .unwrap()
    }

    async fn assert_revoked(&self, token: &str) {
        assert_eq!(self.get(token, "series/latest").await.status(), 403);
    }

    async fn disable(&self, addr: &SessionAddr, disabled: bool) {
        self.kernel
            .dispatch(KernelCommand::Action {
                addr: addr.clone(),
                op: OpId(format!("disable-{disabled}")),
                instance: "host".into(),
                view_revision: self.kernel.view_revision(addr).unwrap(),
                action_id: "toggle_plugin_disabled".into(),
                input: json!({"plugin_id":"charts", "disabled":disabled}),
            })
            .await
            .unwrap();
    }

    async fn count(&self, token: &str) -> u64 {
        let response = self.get(token, "series/latest").await;
        assert_eq!(response.status(), 200);
        assert_eq!(response.headers()["cache-control"], "no-store");
        assert_eq!(response.headers()["x-content-type-options"], "nosniff");
        let body: Value = serde_json::from_slice(&response.bytes().await.unwrap()).unwrap();
        body["count"].as_u64().unwrap()
    }
}

#[tokio::test]
async fn a_service_reuses_its_peer_only_inside_the_authorized_session() {
    let server = Server::new().await;
    server.install();
    let first = server.open(server.workspace.path()).await;
    let second = server.open(server.workspace.path()).await;
    let other = tempfile::tempdir().unwrap();
    project(other.path());
    let untrusted = server.open(other.path()).await;
    assert_eq!(server.issue(&untrusted).await.status(), 403);

    let fork_addr = server.fork(&first).await;
    let a = server.token(&first).await;
    let b = server.token(&second).await;
    assert_ne!(a, b);
    assert_eq!(server.count(&b).await, 1);
    assert_eq!(server.count(&a).await, 1);
    assert!(
        server
            .kernel
            .snapshot(&fork_addr)
            .unwrap()
            .plugins
            .is_empty()
    );
    server
        .kernel
        .refresh_workspace_plugins(&fork_addr)
        .await
        .unwrap();
    assert_eq!(
        server.kernel.snapshot(&fork_addr).unwrap().plugins[0]["plugin_id"],
        "charts"
    );
    assert_eq!(server.count(&a).await, 2);
    let fork = server.token(&fork_addr).await;
    assert_eq!(server.count(&fork).await, 1);

    server.disable(&first, true).await;
    assert!(server.issue(&first).await.status().is_client_error());
    server.assert_revoked(&a).await;
    server.disable(&first, false).await;
    server.assert_revoked(&a).await;
    server.assert_revoked(&fork).await;
    assert_eq!(server.count(&server.token(&first).await).await, 1);
    assert_eq!(server.count(&b).await, 2);
}

#[tokio::test]
async fn registered_branches_follow_the_main_upgrade_and_reenabling_requires_a_fresh_ticket() {
    let server = Server::new().await;
    let v1 = server.install();
    let main = server.open(server.workspace.path()).await;
    let fork = server.fork(&main).await;
    server
        .kernel
        .refresh_workspace_plugins(&fork)
        .await
        .unwrap();
    let assert_registered = |hash: &str| {
        for addr in [&main, &fork] {
            let snapshot = server.kernel.snapshot(addr).unwrap();
            assert_eq!(snapshot.plugins[0]["content_hash"], hash, "{}", addr.branch);
        }
    };
    assert_registered(&v1);

    fs::write(
        server.workspace.path().join(".vf/plugin.toml"),
        MANIFEST.replace(r#"version = "1""#, r#"version = "2""#),
    )
    .unwrap();
    let v2 = server.install();
    assert_ne!(v1, v2);
    server
        .kernel
        .refresh_workspace_plugins(&main)
        .await
        .unwrap();
    assert_registered(&v2);
    let old = server.token(&main).await;
    assert_eq!(server.count(&old).await, 1);

    server.disable(&main, true).await;
    assert_eq!(server.issue(&main).await.status(), 403);
    server.disable(&main, false).await;
    assert_registered(&v2);
    server.assert_revoked(&old).await;
    let fresh = server.token(&main).await;
    assert_ne!(old, fresh);
    assert_eq!(server.count(&fresh).await, 1);
}

#[tokio::test]
async fn host_authentication_and_canonical_data_paths_are_required() {
    let server = Server::new().await;
    server.install();
    let addr = server.open(server.workspace.path()).await;
    assert_eq!(
        server
            .client
            .post(server.issue_url(&addr))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    let token = server.token(&addr).await;
    assert_eq!(
        server
            .client
            .get(format!("{}/plugin-data/{token}/series/latest", server.base))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    server.assert_revoked("unknown").await;
    // URL clients normalize dot segments before sending. Send the request target verbatim.
    let host = server.base.strip_prefix("http://").unwrap();
    for path in [
        "series/./latest",
        "series/../latest",
        "series/%2e/latest",
        "series/%2E%2e/latest",
    ] {
        let mut stream = tokio::net::TcpStream::connect(host).await.unwrap();
        let line = format!(
            "GET /plugin-data/{token}/{path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {BEARER}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(line.as_bytes()).await.unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();
        assert!(response.starts_with("HTTP/1.1 400 "), "{path}");
    }
    for path in [
        "series//latest",
        "series%2flatest",
        "series%5clatest",
        "series/latest?extra=1",
        "series/latest/",
    ] {
        assert!(
            server.get(&token, path).await.status().is_client_error(),
            "{path}"
        );
    }
    assert_eq!(server.count(&token).await, 1);
}

#[tokio::test]
async fn a_changed_binary_or_manifest_invalidates_live_access() {
    let server = Server::new().await;
    server.install();
    let addr = server.open(server.workspace.path()).await;
    let token = server.token(&addr).await;
    assert_eq!(server.count(&token).await, 1);
    fs::write(server.service().join("daemon"), "#!/bin/sh\nexit 1\n").unwrap();
    server.assert_revoked(&token).await;
    assert!(server.issue(&addr).await.status().is_client_error());
    server.install();
    let token = server.token(&addr).await;
    fs::write(
        server.workspace.path().join(".vf/plugin.toml"),
        format!("{MANIFEST}\n"),
    )
    .unwrap();
    server.assert_revoked(&token).await;
    assert!(server.issue(&addr).await.status().is_client_error());
}

#[tokio::test]
async fn only_an_installed_regular_file_can_serve_data() {
    let server = Server::new().await;
    let project_service = server.workspace.path().join(".vf/services/metrics");
    fs::create_dir_all(&project_service).unwrap();
    fs::write(project_service.join("daemon"), WORKER).unwrap();
    let addr = server.open(server.workspace.path()).await;
    assert!(server.issue(&addr).await.status().is_client_error());

    server.install();
    let entry = server.service().join("daemon");
    fs::remove_file(&entry).unwrap();
    std::os::unix::fs::symlink(project_service.join("daemon"), &entry).unwrap();
    let second = server.open(server.workspace.path()).await;
    assert!(server.issue(&second).await.status().is_client_error());
    assert_eq!(server.kernel.health().unwrap().sessions, 2);
}

#[tokio::test]
async fn reserved_provider_exits_leave_service_strikes_unchanged() {
    struct Runner(Arc<Mutex<Option<i32>>>);

    impl SandboxProvider for Runner {
        fn prepare(&self, request: ProviderRequest<'_>) -> Result<ProviderLaunch, SandboxError> {
            let code = self.0.lock().unwrap().take().expect("unexpected retry");
            Ok(ProviderLaunch {
                program: "/bin/sh".into(),
                args: vec!["-c".into(), format!("exit {code}")],
                policy: request.policy.clone(),
            })
        }
    }

    let exit = Arc::new(Mutex::new(None));
    let backend = ProviderBackend::new(SandboxKind::Container, Runner(exit.clone())).unwrap();
    let server = Server::start(Some(Arc::new(backend))).await;
    server.install();
    let workspace = server.workspace.path();
    let addr = server.open(workspace).await;
    for (code, consecutive_failures) in [
        (PROVIDER_RUNNER_FAILURE_CODE, 0),
        (PROVIDER_RUNNER_FAILURE_CODE, 0),
        (PROVIDER_RUNNER_FAILURE_CODE, 0),
        (7, 1),
        (PROVIDER_RUNNER_FAILURE_CODE, 1),
    ] {
        *exit.lock().unwrap() = Some(code);
        let token = server.token(&addr).await;
        assert_eq!(server.get(&token, "series/latest").await.status(), 502);
        server.assert_revoked(&token).await;
        assert!(exit.lock().unwrap().is_none());
        assert_eq!(
            server
                .registry
                .plugin_doc(workspace, "charts")
                .unwrap()
                .health,
            Health::Healthy {
                consecutive_failures
            }
        );
    }
}

#[tokio::test]
async fn malformed_replies_discard_the_peer_and_leave_recovery_available() {
    let server = Server::new().await;
    server.install();
    let addr = server.open(server.workspace.path()).await;
    for path in ["invalid", "wrong-id", "unexpected"] {
        let token = server.token(&addr).await;
        let failure = server.get(&token, path).await;
        assert_eq!(failure.status(), 502);
        assert!(failure.bytes().await.unwrap().is_empty());
        server.assert_revoked(&token).await;
    }
    assert_eq!(server.issue(&addr).await.status(), 403);
    let preview = PluginPreview::read(server.workspace.path(), Path::new(".vf")).unwrap();
    server
        .kernel
        .dispatch(KernelCommand::Action {
            addr: addr.clone(),
            op: OpId("recover".into()),
            instance: "host".into(),
            view_revision: server.kernel.view_revision(&addr).unwrap(),
            action_id: "retry_plugin".into(),
            input: json!({"plugin_id":"charts","content_hash":preview.content_hash}),
        })
        .await
        .unwrap();
    let next = server.token(&addr).await;
    assert_eq!(server.count(&next).await, 1);
    assert_eq!(
        server
            .client
            .get(format!("{}/recovery", server.base))
            .bearer_auth(BEARER)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
}

#[tokio::test]
async fn revoking_a_ticket_or_replacing_a_grant_invalidates_the_old_peer() {
    let server = Server::new().await;
    server.install();
    let addr = server.open(server.workspace.path()).await;
    let token = server.token(&addr).await;
    assert_eq!(server.count(&token).await, 1);
    let revoke = format!("{}/plugin-data/{token}", server.base);
    assert_eq!(
        server.client.delete(&revoke).send().await.unwrap().status(),
        401
    );
    assert_eq!(
        server
            .client
            .delete(revoke)
            .bearer_auth(BEARER)
            .send()
            .await
            .unwrap()
            .status(),
        204
    );
    server.assert_revoked(&token).await;
    let next = server.token(&addr).await;
    assert_eq!(server.count(&next).await, 1);
    let grant = server.service().join("service.toml");
    fs::rename(&grant, server.service().join("retired.toml")).unwrap();
    assert!(server.issue(&addr).await.status().is_client_error());
    server.install();
    server.assert_revoked(&next).await;
    assert_eq!(server.count(&server.token(&addr).await).await, 1);
}

#[tokio::test]
async fn a_surface_requires_a_separate_project_grant_and_cannot_reuse_it_after_revocation() {
    let server = Server::new().await;
    let workspace = server.workspace.path();
    let surfaces = workspace.join(".vf/surfaces");
    fs::create_dir(&surfaces).unwrap();
    fs::write(surfaces.join("index.html"), "<p>Chart</p>").unwrap();
    let preview = PluginPreview::read(workspace, Path::new(".vf")).unwrap();
    server.install();
    let denied = server.open(workspace).await;
    assert!(server.issue(&denied).await.status().is_client_error());
    let trust = TrustStore::json_file(server.data.path().join("plugin-trust.json")).unwrap();
    trust
        .grant(workspace, "charts", &preview.content_hash)
        .unwrap();
    let addr = server.open(workspace).await;
    let token = server.token(&addr).await;
    assert_eq!(server.count(&token).await, 1);
    trust.revoke(workspace, "charts").unwrap();
    trust
        .grant(workspace, "charts", &preview.content_hash)
        .unwrap();
    server.assert_revoked(&token).await;
    assert_eq!(server.count(&server.token(&addr).await).await, 1);
}

// This host runner reports process start and receipt of the first frame over a private pipe.
// It never executes project input. The second read keeps the exchange open until revocation.
struct Probe {
    program: PathBuf,
    pipe: PathBuf,
    preparing: Mutex<Option<oneshot::Sender<oneshot::Sender<()>>>>,
}

impl SandboxProvider for Probe {
    fn prepare(&self, request: ProviderRequest<'_>) -> Result<ProviderLaunch, SandboxError> {
        let (resume, barrier) = oneshot::channel();
        self.preparing
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .send(resume)
            .unwrap();
        barrier.blocking_recv().unwrap();
        Ok(ProviderLaunch {
            program: self.program.clone(),
            args: vec![self.pipe.to_str().unwrap().into()],
            policy: request.policy.clone(),
        })
    }
}

// exec opens the private runner before spawn returns, even if the child never gets
// scheduled to write S. The in-flight case checks that the watch observes a launch.
#[cfg(target_os = "linux")]
fn watch_launch(program: &Path) -> fs::File {
    use std::ffi::CString;
    use std::os::fd::FromRawFd;

    let path = CString::new(program.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: The path stays live through the call. The file owns the fresh descriptor.
    unsafe {
        let fd = libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC);
        assert!(fd >= 0);
        let file = fs::File::from_raw_fd(fd);
        assert!(libc::inotify_add_watch(fd, path.as_ptr(), libc::IN_OPEN) >= 0);
        file
    }
}

#[test]
fn delete_prevents_late_start_and_reaps_in_flight_peers_before_replying() {
    tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap()
        .block_on(check_delete());
}

async fn check_delete() {
    use std::io::Read;
    use std::os::unix::fs::PermissionsExt;
    use std::process::{Command, Stdio};
    use tokio::net::unix::pipe;

    for in_flight in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let program = dir.path().join("probe");
        fs::write(
            &program,
            r#"#!/bin/sh
exec 3>"$1"
printf S >&3
IFS= read -r frame || exit 1
printf R >&3
IFS= read -r frame
"#,
        )
        .unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o700)).unwrap();
        #[cfg(target_os = "linux")]
        let mut launches = watch_launch(&program);
        let pipe = dir.path().join("events");
        assert!(
            Command::new("mkfifo")
                .arg(&pipe)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .unwrap()
                .success()
        );
        // A fresh receiver waits for the runner's first write. Keep the runner as
        // the only writer so a concurrent spawn cannot inherit a fixture writer.
        let mut reader = pipe::OpenOptions::new().open_receiver(&pipe).unwrap();
        let (preparing, ready) = oneshot::channel();
        let provider = Probe {
            program,
            pipe,
            preparing: Mutex::new(Some(preparing)),
        };
        let backend = ProviderBackend::new(SandboxKind::Container, provider).unwrap();
        let server = Server::start(Some(Arc::new(backend))).await;
        server.install();
        let addr = server.open(server.workspace.path()).await;
        let token = server.token(&addr).await;
        let url = format!("{}/plugin-data/{token}", server.base);
        let request = server
            .client
            .get(format!("{url}/series/latest"))
            .bearer_auth(BEARER);
        let pending = tokio::spawn(request.send());
        let mut resume = Some(
            tokio::time::timeout(Duration::from_secs(5), ready)
                .await
                .unwrap()
                .unwrap(),
        );
        if in_flight {
            resume.take().unwrap().send(()).unwrap();
            let mut markers = [0; 2];
            tokio::time::timeout(Duration::from_secs(5), reader.read_exact(&mut markers))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(&markers, b"SR");
        }
        let mut reader = fs::File::from(reader.into_nonblocking_fd().unwrap());
        let deleted = tokio::time::timeout(
            Duration::from_secs(5),
            server.client.delete(url).bearer_auth(BEARER).send(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(deleted.status(), 204);
        let response = tokio::time::timeout(Duration::from_secs(5), pending)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), 403);
        if let Some(resume) = resume {
            resume.send(()).unwrap();
            // The only blocking thread must finish the detached preparation first.
            tokio::time::timeout(Duration::from_secs(5), tokio::task::spawn_blocking(|| ()))
                .await
                .unwrap()
                .unwrap();
        }
        #[cfg(target_os = "linux")]
        match launches.read(&mut [0; 256]) {
            Ok(n) => assert!(in_flight && n > 0, "runner opened after revocation"),
            Err(err) => assert!(!in_flight && err.kind() == std::io::ErrorKind::WouldBlock),
        }
        // A live writer yields WouldBlock here. EOF proves the runner closed its descriptor.
        assert_eq!(reader.read(&mut [0]).unwrap(), 0);
        server.assert_revoked(&token).await;
    }
}
