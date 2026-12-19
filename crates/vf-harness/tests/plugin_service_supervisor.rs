//! Service lifecycle and network boundaries exercised through real children and local peers.

#![cfg(any(target_os = "linux", target_os = "macos"))]

mod support;

use std::collections::BTreeSet;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tokio::time::{Instant, advance};
use vf_harness::builtin::net_broker::{DnsResolver, ReqwestWsNetworkConnector};
use vf_harness::ext::manifest::Manifest;
use vf_harness::ext::reload::{PluginHost, PluginPreview};
use vf_harness::ext::services::{
    NetError, NetHttpRequest, NetworkConnector, ServiceExitReason, ServiceHealth, ServiceHostCallbacks,
};
use vf_harness::ext::trust::TrustStore;
use vf_harness::ext::{BoxFuture, Registry, ToolCtx};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{HostInjection, KernelConfig, SessionKernel};
use vf_harness::sandbox::{RunPolicy, SandboxMode};
use vf_harness_proto::ext::{NetworkSpec, RpcError, RpcRequest};

const ID: &str = "fixture.service";
const MANIFEST: &str = r#"
id = "fixture.service"
version = "1"
run = ["./worker"]
[service]
autostart = true
health_interval_ms = 60000
[capabilities]
state = true
tools = [{ name = "inspect", class = "write", description = "Inspect the service.", parameters = { type = "object", properties = {} } }]
"#;

fn with_tools(tools: &str) -> String {
    let (header, _) = MANIFEST.rsplit_once("\ntools = ").unwrap();
    format!("{header}\n{tools}")
}

struct IdleModel;

impl Model for IdleModel {
    fn family(&self) -> &str { "fixture" }

    fn complete<'a>(&'a self, _: ModelRequest, _: &'a (dyn Fn(Delta) + Send + Sync))
        -> BoxFuture<'a, Result<ModelTurn, ModelError>>
    {
        Box::pin(std::future::pending())
    }
}

struct Signals(mpsc::UnboundedSender<Value>);

impl ServiceHostCallbacks for Signals {
    fn call<'a>(&'a self, _: &'a vf_harness::ext::services::ServiceKey, _: &'a str, value: Value)
        -> BoxFuture<'a, Result<Value, RpcError>>
    {
        Box::pin(async move {
            self.0.send(value).unwrap();
            Ok(json!({}))
        })
    }
}

struct Fixture {
    directory: tempfile::TempDir,
    workspace: PathBuf,
    trust: Arc<TrustStore>,
    host: Arc<PluginHost>,
    registry: Arc<Registry>,
}

impl Fixture {
    fn new(manifest: &str, script: &str, network: Arc<dyn NetworkConnector>, callbacks: Option<Arc<dyn ServiceHostCallbacks>>) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        let plugin = workspace.join(".vf");
        std::fs::create_dir_all(&plugin).unwrap();
        std::fs::write(plugin.join("plugin.toml"), manifest).unwrap();
        support::write_executable(&plugin.join("worker"), script, 0o700);
        let trust = Arc::new(TrustStore::default());
        let host = Arc::new(PluginHost::for_workspaces(trust.clone()).with_services(network, callbacks));
        let registry = Arc::new(Registry::new(Vec::new()));
        Self { directory, workspace, trust, host, registry }
    }

    fn grant(&self) {
        let preview = PluginPreview::read(&self.workspace, Path::new(".vf")).unwrap();
        self.trust.grant(&self.workspace, ID, &preview.content_hash).unwrap();
    }

    fn kernel(&self) -> SessionKernel {
        SessionKernel::start_with_plugin_host(KernelConfig {
            data_dir: self.directory.path().join("data"),
            model: Arc::new(IdleModel),
            registry: self.registry.clone(),
            streams: None,
            log_poll: None,
        }, self.host.clone()).unwrap()
    }
}

async fn running(status: &mut watch::Receiver<ServiceHealth>) -> u32 {
    let state = status.wait_for(|state| matches!(state, ServiceHealth::Running { .. })).await.unwrap();
    let ServiceHealth::Running { pgid } = *state else { unreachable!() };
    assert!(pgid > 1);
    pgid
}

fn assert_group_reaped(pgid: u32) {
    // SAFETY: The published group ID is positive. Signal zero only checks existence.
    assert_eq!(unsafe { libc::killpg(pgid.try_into().unwrap(), 0) }, -1);
    assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
}

const LIFECYCLE: &str = r#"#!/bin/sh
set -eu
[ -z "${HOME-}${VF_HARNESS_TOKEN-}" ]
reply() {
    printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$1" "$2"
}
while IFS= read -r line; do
    id=${line#*'"id":'}; id=${id%%,*}
    case "$line" in
        *'"service.init"'*) reply "$id" '{"ok":true}' ;;
        *'"service.ping"'*)
            reply "$id" '{"ok":true}'
            printf '%s\n' '{"jsonrpc":"2.0","method":"state.publish","params":{"entity_id":"health","state":"ping"}}'
            ;;
        *'"tool.call"'*'"crash":true'*) printf '%s\n' 'fixture crash' >&2; exit 29 ;;
        *'"tool.call"'*'"job":"invalid"'*) reply "$id" '{"content":"queued","task":{"service":"vf.image","idempotency_key":"fixture","endpoint_path":"/invalid","request":{}}}' ;;
        *'"tool.call"'*'"job":"image"'*) reply "$id" '{"content":"queued","task":{"service":"vf.image","idempotency_key":"fixture","endpoint_path":"/vf/v1/image-jobs","request":{}}}' ;;
        *'"tool.call"'*) reply "$id" '{"content":"ready"}' ;;
        *'"service.shutdown"'*) exit 0 ;;
    esac
done
"#;

#[tokio::test(start_paused = true)]
async fn backoff_quarantine_reload_and_shutdown_leave_zero_orphans() {
    // Real pipes wake the test while explicit advances control health and retry timers.
    let (clock, hold_clock) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || hold_clock.recv());
    let (signal, mut signals) = mpsc::unbounded_channel();
    let manifest = with_tools(r#"
tasks = ["vf.image"]
sandbox = "workspace-write"
[[capabilities.tools]]
name = "inspect"
class = "read"
description = "Inspect the service"
parameters = { type = "object", properties = { job = { type = "string" } } }
[[capabilities.tools]]
name = "operate"
class = "actuate"
description = "Operate the device."
parameters = { type = "object", properties = {} }
confirm_domains = ["lock"]
"#);
    let script = LIFECYCLE.replace("*'\"service.shutdown\"'*) exit 0 ;;", r#"
        *'"service.shutdown"'*)
            head -c 131072 /dev/zero
            head -c 131072 /dev/zero >&2
            printf '%s' "$$" > shutdown-complete
            exit 0 ;;
"#);
    let fixture = Fixture::new(&manifest, &script, Arc::new(ReqwestWsNetworkConnector::default()), Some(Arc::new(Signals(signal))));
    let kernel = fixture.kernel();
    let addr = kernel.open(fixture.workspace.clone(), HostInjection::default()).await.unwrap();
    assert!(fixture.registry.service_health(&fixture.workspace, ID).is_none());
    fixture.grant();
    kernel.refresh_workspace_plugins(&addr).await.unwrap();

    let pin = fixture.registry.pin_for_workspace(&addr, &fixture.workspace, &BTreeSet::new());
    assert!(pin.tool("operate").is_some(), "the session guard votes on published device tools");
    let inspect = pin.tool("inspect").unwrap();
    assert_eq!(inspect.spec().description, "Inspect the service");
    assert_eq!(inspect.spec().parameters, json!({"type":"object","properties":{"job":{"type":"string"}}}));
    let ctx = ToolCtx {
        caller_env: None,
        workspace: fixture.workspace.clone(),
        run: RunPolicy { access: SandboxMode::WorkspaceWrite, network: false },
        session_uid: None,
    };
    let mut status = fixture.registry.service_health(&fixture.workspace, ID).unwrap();
    let mut pgid = running(&mut status).await;
    assert_eq!(inspect.call(json!({}), &ctx).await.content, "ready");
    let (out, _, extras) = inspect.call_with_extras(json!({"job":"image"}), &ctx, None).await;
    assert_eq!(out.content, "queued");
    assert!(extras.backend_task.is_some_and(|task| task.valid()));
    let (out, _, extras) = inspect.call_with_extras(json!({"job":"invalid"}), &ctx, None).await;
    assert!(out.is_error);
    assert!(extras.backend_task.is_none());
    for delay in [1, 2, 5, 15] {
        assert!(inspect.call(json!({"crash":true}), &ctx).await.is_error);
        let state = status.wait_for(|state| matches!(state, ServiceHealth::Backoff { .. })).await.unwrap().clone();
        let ServiceHealth::Backoff { until, reason, ref stderr, .. } = state else { unreachable!() };
        assert_eq!(reason, ServiceExitReason::Exited { code: 29 });
        assert_eq!(stderr, "fixture crash");
        assert_group_reaped(pgid);
        assert_eq!(until - Instant::now(), Duration::from_secs(delay));
        advance(Duration::from_millis(delay * 1000 - 1)).await;
        assert_eq!(*status.borrow(), state);
        advance(Duration::from_millis(1)).await;
        pgid = running(&mut status).await;
    }
    assert!(inspect.call(json!({"crash":true}), &ctx).await.is_error);
    status.wait_for(|state| matches!(state, ServiceHealth::Quarantined { crash_count: 5, .. })).await.unwrap();
    advance(Duration::from_secs(300)).await;
    assert!(matches!(*status.borrow(), ServiceHealth::Quarantined { crash_count: 5, .. }));
    assert_group_reaped(pgid);
    assert!(fixture.registry.pin_for_workspace(&addr, &fixture.workspace, &BTreeSet::new()).tool("inspect").is_none());

    for action in ["retry_plugin", "reload_plugin"] {
        kernel.dispatch(vf_harness_proto::events::KernelCommand::Action {
            addr: addr.clone(),
            op: vf_harness_proto::tree::OpId(action.into()),
            instance: "host".into(),
            view_revision: kernel.view_revision(&addr).unwrap(),
            action_id: action.into(),
            input: json!({
                "plugin_id": ID,
                "content_hash": fixture.registry.plugin_doc(&fixture.workspace, ID).unwrap().content_hash
            }),
        }).await.unwrap();
        status = fixture.registry.service_health(&fixture.workspace, ID).unwrap();
        let next = running(&mut status).await;
        assert_group_reaped(pgid);
        pgid = next;
    }
    let inspect = fixture.registry.pin_for_workspace(&addr, &fixture.workspace, &BTreeSet::new()).tool("inspect").unwrap();
    assert_eq!(inspect.call(json!({}), &ctx).await.content, "ready");

    // One crash after reload and a healthy replacement show that the next delay resets.
    assert!(inspect.call(json!({"crash":true}), &ctx).await.is_error);
    status.wait_for(|state| matches!(state, ServiceHealth::Backoff { .. })).await.unwrap();
    assert_group_reaped(pgid);
    advance(Duration::from_secs(1)).await;
    running(&mut status).await;
    advance(Duration::from_secs(60)).await;
    assert_eq!(signals.recv().await.unwrap()["state"], "ping");
    assert!(inspect.call(json!({"crash":true}), &ctx).await.is_error);
    let until = status.wait_for(|state| matches!(state, ServiceHealth::Backoff { .. })).await.unwrap().clone();
    assert!(matches!(until, ServiceHealth::Backoff { until, .. } if until - Instant::now() == Duration::from_secs(1)));
    advance(Duration::from_secs(1)).await;
    pgid = running(&mut status).await;
    kernel.shutdown().await;
    assert_group_reaped(pgid);
    assert_eq!(std::fs::read_to_string(fixture.workspace.join("shutdown-complete")).unwrap(), pgid.to_string());
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

struct FixedDns(IpAddr);

impl DnsResolver for FixedDns {
    fn resolve<'a>(&'a self, _: &'a str, port: u16) -> BoxFuture<'a, std::io::Result<Vec<SocketAddr>>> {
        Box::pin(async move { Ok(vec![SocketAddr::new(self.0, port)]) })
    }
}

async fn blocked(host: &str, port: u16, ip: &str, protected: bool) -> NetError {
    let spec = NetworkSpec { endpoints: vec![format!("{host}:{port}")], ..NetworkSpec::default() };
    let broker = ReqwestWsNetworkConnector::new(Arc::new(FixedDns(ip.parse().unwrap())), protected.then_some(port));
    let session = broker.session(&spec, mpsc::channel::<RpcRequest>(1).0);
    session.http(NetHttpRequest {
        url: format!("http://{host}:{port}"), method: "GET".into(), headers: Vec::new(), body_base64: String::new(), response_to_blob: false,
    }).await.err().expect("endpoint must be rejected")
}

#[tokio::test(start_paused = true)]
async fn network_broker_blocks_dns_rebinding_self_ports_and_metadata() {
    let http = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ws = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_port = http.local_addr().unwrap().port();
    let ws_port = ws.local_addr().unwrap().port();
    for (host, ip) in [
        ("homeassistant.local", "127.0.0.1"), ("homeassistant.local", "::1"),
        ("homeassistant.local", "::ffff:127.0.0.1"), ("api.example.com", "169.254.169.254"),
        ("api.example.com", "::ffff:169.254.169.254"), ("api.example.com", "fe80::1"),
        ("api.example.com", "fd00:ec2::254"), ("api.example.com", "192.168.1.10"),
    ] {
        assert_eq!(blocked(host, http_port, ip, false).await, NetError::DnsRebindingBlocked, "{host}, {ip}");
    }
    assert_eq!(blocked("127.0.0.1", http_port, "127.0.0.1", true).await, NetError::HostEndpointProtected);

    let clock = std::sync::mpsc::channel::<()>();
    let (freeze, hold) = clock;
    let clock_guard = tokio::task::spawn_blocking(move || hold.recv());
    let http_peer = tokio::spawn(async move {
        let (mut socket, _) = http.accept().await.unwrap();
        let mut request = Vec::new();
        while !request.ends_with(b"\r\n\r\n") {
            request.push(socket.read_u8().await.unwrap());
        }
        assert!(request.starts_with(b"GET /probe HTTP/1.1\r\n"));
        socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\nhey").await.unwrap();
    });
    let ws_peer = tokio::spawn(async move {
        let (socket, _) = ws.accept().await.unwrap();
        let mut peer = tokio_tungstenite::accept_async(socket).await.unwrap();
        let frame = peer.next().await.unwrap().unwrap();
        assert_eq!(frame.to_text().unwrap(), "hello");
        peer.send(tokio_tungstenite::tungstenite::Message::Text("world".into())).await.unwrap();
        assert!(peer.next().await.unwrap().unwrap().is_close());
        peer.flush().await.unwrap();
    });
    let manifest = format!("{MANIFEST}\n[capabilities.network]\nendpoints = [\"127.0.0.1:{http_port}\", \"127.0.0.1:{ws_port}\"]\n");
    let script = BROKER.replace("HTTP_PORT", &http_port.to_string()).replace("WS_PORT", &ws_port.to_string());
    let fixture = Fixture::new(&manifest, &script, Arc::new(ReqwestWsNetworkConnector::default()), None);
    fixture.grant();
    let kernel = fixture.kernel();
    let addr = kernel.open(fixture.workspace.clone(), HostInjection::default()).await.unwrap();
    let tool = fixture.registry.pin_for_workspace(&addr, &fixture.workspace, &BTreeSet::new()).tool("inspect").unwrap();
    let output = tool.call(json!({}), &ToolCtx { caller_env: None, workspace: fixture.workspace.clone(), run: RunPolicy::HOST, session_uid: None }).await;
    let status = fixture.registry.service_health(&fixture.workspace, ID).unwrap();
    assert_eq!(output.content, "brokered", "service status: {:?}", *status.borrow());
    assert!(!output.is_error);
    http_peer.await.unwrap();
    ws_peer.await.unwrap();
    kernel.shutdown().await;
    drop(freeze);
    assert!(clock_guard.await.unwrap().is_err());
}

const BROKER: &str = r#"#!/bin/sh
set -eu
reply() {
    printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$1" "$2"
}
request() {
    printf '{"jsonrpc":"2.0","id":"broker","method":"%s","params":%s}\n' "$1" "$2"
}
while IFS= read -r line; do
    id=${line#*'"id":'}; id=${id%%,*}
    case "$line" in
        *'"service.init"'*) reply "$id" '{"ok":true}' ;;
        *'"tool.call"'*)
            perl -MSocket -e '
                my $target = sockaddr_in(shift, inet_aton("127.0.0.1"));
                exit((socket(S, PF_INET, SOCK_STREAM, 0) && connect(S, $target)) ? 1 : 0);
            ' HTTP_PORT || {
                printf '%s\n' 'network isolation probe failed' >&2
                exit 31
            }
            request net.http '{"url":"http://127.0.0.1:HTTP_PORT/probe","method":"GET"}'
            IFS= read -r frame
            case "$frame" in
                *'"body_base64":"aGV5"'*'"status":200'*) ;;
                *) printf 'HTTP result: %s\n' "$frame" >&2; exit 32 ;;
            esac
            request net.ws_open '{"url":"ws://127.0.0.1:WS_PORT/probe"}'
            IFS= read -r frame
            sid=${frame#*'"ws_id":"'}; sid=${sid%%\"*}
            request net.ws_send "{\"ws_id\":\"$sid\",\"text\":\"hello\"}"
            while IFS= read -r frame; do
                case "$frame" in *'"text":"world"'*) break ;; esac
            done
            request net.ws_close "{\"ws_id\":\"$sid\"}"
            while IFS= read -r frame; do
                case "$frame" in *'"event":"closed"'*) break ;; esac
            done
            reply "$id" '{"content":"brokered"}'
            ;;
        *'"service.shutdown"'*) exit 0 ;;
    esac
done
"#;

#[test]
fn manifest_accepts_process_tool_names_and_rejects_unsafe_service_endpoints() {
    let process = with_tools(r#"tools = ["inspect"]"#)
        .replace("[service]\nautostart = true\nhealth_interval_ms = 60000\n", "");
    let manifest = Manifest::parse(&process).unwrap();
    assert_eq!(manifest.capabilities.tools[0].name(), "inspect");
    assert_eq!(manifest.capabilities.tools[0].class(), vf_harness_proto::ext::PluginToolClass::Write);
    for endpoint in ["*.local:8123", "host:0", "host", "0.0.0.0:1", "[::]:1", "169.254.0.0/16:80", "[fe80::1]:80", "224.0.0.1:80", "64.0.0.0/2:80", "128.0.0.0/1:80", "[fc00::/6]:80"] {
        let manifest = format!("{MANIFEST}\n[capabilities.network]\nendpoints = [{endpoint:?}]");
        assert_eq!(Manifest::parse(&manifest).unwrap_err().pointer, "/capabilities/network/endpoints/0");
    }
    for (section, fields) in [
        ("network", "endpoints = [\"host:80\"]"),
        ("docs", "user = [\"notes\"]"),
        ("records", "streams = [\"metrics\"]"),
    ] {
        let declarative = format!("id = \"fixture\"\nversion = \"1\"\n[capabilities.{section}]\n{fields}");
        assert_eq!(Manifest::parse(&declarative).unwrap_err().pointer, format!("/capabilities/{section}"));
    }
    let reserved = format!("{MANIFEST}\n[capabilities.records]\nstreams = [\"_host.control\"]");
    assert_eq!(Manifest::parse(&reserved).unwrap_err().pointer, "/capabilities/records/streams");
    for tools in [
        r#"tools = ["inspect"]"#,
        r#"tools = [{ name = "inspect", class = "read", description = "Inspect." }]"#,
        r#"tools = [{ name = "inspect", class = "read", description = "  ", parameters = { type = "object" } }]"#,
        r#"tools = [{ name = "inspect", class = "read", description = "Inspect.", parameters = { type = "array" } }]"#,
    ] {
        let invalid = with_tools(tools);
        for manifest in [invalid.clone(), invalid.replace("run = [\"./worker\"]", "entry = \"worker.js\"")] {
            let error = Manifest::parse(&manifest).unwrap_err();
            assert_eq!(error.pointer, "/capabilities/tools");
            assert_eq!(error.message, "service plugin tools require a description and an object parameters schema");
        }
    }
    let js = MANIFEST.replace("run = [\"./worker\"]", "entry = \"worker.js\"");
    assert_eq!(Manifest::parse(&format!("{js}\n[capabilities.network]\nraw_sockets = true")).unwrap_err().pointer,
        "/capabilities/network/raw_sockets");
}

#[tokio::test(start_paused = true)]
async fn lazy_javascript_service_keeps_its_vm_between_calls() {
    let (clock, hold) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || hold.recv());
    let manifest = MANIFEST.replace("run = [\"./worker\"]", "entry = \"service.js\"")
        .replace("autostart = true", "autostart = false");
    let fixture = Fixture::new(&manifest, LIFECYCLE, Arc::new(ReqwestWsNetworkConnector::default()), None);
    std::fs::write(fixture.workspace.join(".vf/service.js"), r#"
let count = 0;
exports.service = ({method, id}) => {
    const result = method === "tool.call" ? {content: String(++count)} : {ok: true};
    host.send(JSON.stringify({jsonrpc: "2.0", id, result}));
};
"#).unwrap();
    fixture.grant();
    let kernel = fixture.kernel();
    let addr = kernel.open(fixture.workspace.clone(), HostInjection::default()).await.unwrap();
    let mut status = fixture.registry.service_health(&fixture.workspace, ID).unwrap();
    assert_eq!(*status.borrow(), ServiceHealth::Stopped);
    let tool = fixture.registry.pin_for_workspace(&addr, &fixture.workspace, &BTreeSet::new()).tool("inspect").unwrap();
    let ctx = ToolCtx { caller_env: None, workspace: fixture.workspace.clone(), run: RunPolicy::HOST, session_uid: None };
    assert_eq!(tool.call(json!({}), &ctx).await.content, "1");
    let pgid = running(&mut status).await;
    assert_eq!(tool.call(json!({}), &ctx).await.content, "2");
    assert_eq!(*status.borrow(), ServiceHealth::Running { pgid });
    kernel.shutdown().await;
    assert_group_reaped(pgid);
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}

#[tokio::test(start_paused = true)]
async fn stale_reset_keeps_the_old_service_and_breaker() {
    use vf_harness::ext::breaker::Health;
    let (clock, held) = std::sync::mpsc::channel::<()>();
    let clock_guard = tokio::task::spawn_blocking(move || held.recv());
    let fixture = Fixture::new(MANIFEST, LIFECYCLE, Arc::new(ReqwestWsNetworkConnector::default()), None);
    fixture.grant();
    let kernel = fixture.kernel();
    let addr = kernel.open(fixture.workspace.clone(), HostInjection::default()).await.unwrap();
    let mut state = fixture.registry.service_health(&fixture.workspace, ID).unwrap();
    let pgid = running(&mut state).await;
    let hash = fixture.registry.plugin_doc(&fixture.workspace, ID).unwrap().content_hash;
    let breaker = fixture.host.breaker_for(&fixture.workspace).unwrap();
    breaker.quarantine(ID, &hash);
    std::fs::write(fixture.workspace.join(".vf/plugin.toml"), MANIFEST.replace(r#"version = "1""#, r#"version = "2""#)).unwrap();

    let err = kernel.dispatch(vf_harness_proto::events::KernelCommand::Action {
        addr: addr.clone(), instance: "host".into(), view_revision: kernel.view_revision(&addr).unwrap(),
        op: vf_harness_proto::tree::OpId("stale-reset".into()), action_id: "retry_plugin".into(),
        input: json!({"plugin_id":ID,"content_hash":hash}),
    }).await.unwrap_err();
    assert!(err.to_string().contains("stale"));
    assert_eq!(breaker.health(ID, &hash), Health::Quarantined);
    assert_eq!(*state.borrow(), ServiceHealth::Running { pgid });
    kernel.shutdown().await;
    assert_group_reaped(pgid);
    drop(clock);
    assert!(clock_guard.await.unwrap().is_err());
}
