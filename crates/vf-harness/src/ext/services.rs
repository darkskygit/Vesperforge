//! Maintain one supervised stdio peer for each approved service.

use std::collections::{HashMap, VecDeque};
use std::{fmt, io};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::{Instant, timeout};
use tokio_util::{sync::CancellationToken, task::TaskTracker};
use vf_harness_proto::events::ServiceHealthView;
use vf_harness_proto::ext::{NetworkSpec, PluginCapabilities, RpcError, RpcId, RpcRequest, RpcResponse, ServiceSpec};
use vf_harness_proto::jobs::BackendTaskSpec;
use vf_harness_proto::limits::MAX_SERVICE_RPC_FRAME_BYTES;

use crate::jsonrpc_stdio::{FrameReadError, InboundFrame, OversizePolicy, encode_jsonl, read_jsonl_frame};

use super::proc::{Process, ProcessGroup};
use super::{BoxFuture, Tool, ToolCtx, ToolExtras, ToolOutput, ToolSpec, state::StatePatch};

const RETRY: [u64; 5] = [1, 2, 5, 15, 60];
const WINDOW: Duration = Duration::from_secs(60);
const PROBE: Duration = Duration::from_secs(5);
const TOOL_CALL: Duration = Duration::from_secs(30);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetHttpRequest {
    pub url: String,
    pub method: String,
    #[serde(default)]
    pub headers: Vec<(String, String)>,
    #[serde(default)]
    pub body_base64: String,
    #[serde(default)]
    pub response_to_blob: bool,
}

pub struct NetHttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Pin<Box<dyn Stream<Item = Result<Vec<u8>, NetError>> + Send>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WsOpenRequest {
    pub url: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum WsFrame {
    Text { text: String },
    Binary { binary_base64: String },
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum NetError {
    #[error("network_endpoint_denied")]
    EndpointDenied,
    #[error("dns_rebinding_blocked")]
    DnsRebindingBlocked,
    #[error("host_endpoint_protected")]
    HostEndpointProtected,
    #[error("network_concurrency_limit")]
    Busy,
    #[error("network_size_limit")]
    SizeLimit,
    #[error("{0}")]
    Transport(String),
}

impl NetError {
    pub(crate) fn transport(error: impl fmt::Display) -> Self {
        Self::Transport(error.to_string())
    }
}

pub trait NetworkConnector: Send + Sync {
    fn session(&self, spec: &NetworkSpec, events: mpsc::Sender<RpcRequest>) -> Box<dyn NetworkSession>;
}

pub trait NetworkSession: Send + Sync {
    fn http(&self, request: NetHttpRequest) -> BoxFuture<'_, Result<NetHttpResponse, NetError>>;
    fn ws_open(&self, request: WsOpenRequest) -> BoxFuture<'_, Result<String, NetError>>;
    fn ws_send(&self, id: &str, frame: WsFrame) -> Result<(), NetError>;
    fn ws_close(&self, id: &str) -> Result<(), NetError>;
}

#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct ServiceKey {
    pub scope_root: Option<PathBuf>,
    pub plugin_id: String,
    pub content_hash: String,
}

pub trait ServiceHostCallbacks: Send + Sync {
    fn health(&self, _key: &ServiceKey, _health: &ServiceHealth) {}

    fn call<'a>(&'a self, key: &'a ServiceKey, method: &'a str, params: Value) -> BoxFuture<'a, Result<Value, RpcError>>;

    fn http_blob<'a>(&'a self, _key: &'a ServiceKey, _response: NetHttpResponse) -> BoxFuture<'a, Result<Value, RpcError>> {
        Box::pin(async { Err(rpc_error(-32601, "service blob storage is unavailable")) })
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Caller {
    Agent,
    Ui,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ServiceHealth {
    Starting,
    Running { pgid: u32 },
    Backoff { until: Instant, crash_count: usize, reason: ServiceExitReason, stderr: String },
    Quarantined { crash_count: usize, span_s: u64, reason: ServiceExitReason, stderr: String },
    Stopped,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ServiceExitReason {
    Exited { code: i32 },
    Signaled { signal: i32 },
    HandshakeFailed,
    HealthCheckTimeout,
}

impl fmt::Display for ServiceExitReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exited { code } => write!(f, "exited with code {code}"),
            Self::Signaled { signal } => write!(f, "killed by signal {signal}"),
            Self::HandshakeFailed => f.write_str("did not answer the handshake"),
            Self::HealthCheckTimeout => f.write_str("stopped answering health checks"),
        }
    }
}

impl ServiceHealth {
    pub fn view(&self) -> ServiceHealthView {
        match self {
            Self::Starting => ServiceHealthView::Starting,
            Self::Stopped => ServiceHealthView::Stopped,
            Self::Running { .. } => ServiceHealthView::Running,
            Self::Backoff { crash_count, reason, stderr, .. } =>
                ServiceHealthView::Restarting { crash_count: *crash_count, reason: reason.to_string(), stderr: stderr.clone() },
            Self::Quarantined { crash_count, reason, stderr, span_s } =>
                ServiceHealthView::Quarantined { crash_count: *crash_count, span_s: *span_s, reason: reason.to_string(), stderr: stderr.clone() },
        }
    }
}

impl From<ExitStatus> for ServiceExitReason {
    fn from(status: ExitStatus) -> Self {
        #[cfg(unix)]
        if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) {
            return Self::Signaled { signal };
        }
        Self::Exited { code: status.code().unwrap_or(1) }
    }
}

pub struct ServiceSupervisor {
    network: Arc<dyn NetworkConnector>,
    callbacks: Option<Arc<dyn ServiceHostCallbacks>>,
    closed: CancellationToken,
    tasks: TaskTracker,
}

impl ServiceSupervisor {
    pub fn new(network: Arc<dyn NetworkConnector>, callbacks: Option<Arc<dyn ServiceHostCallbacks>>) -> Self {
        Self { network, callbacks, closed: CancellationToken::new(), tasks: TaskTracker::new() }
    }

    pub(crate) fn empty(&self, fallback: Arc<dyn ServiceHostCallbacks>) -> Self {
        Self::new(self.network.clone(), self.callbacks.clone().or(Some(fallback)))
    }

    pub(crate) async fn shutdown(&self) {
        self.closed.cancel();
        self.tasks.close();
        self.tasks.wait().await;
    }

    pub(crate) fn service(&self, process: Arc<Process>, capabilities: PluginCapabilities) -> Arc<Service> {
        let gate = process.gate();
        Arc::new(Service {
            key: ServiceKey {
                scope_root: gate.scope_root().map(Path::to_owned),
                plugin_id: gate.plugin_id.clone(),
                content_hash: gate.hash.clone(),
            },
            spec: capabilities.service.expect("service declaration"),
            process,
            capabilities,
            network: self.network.clone(),
            callbacks: self.callbacks.clone(),
            current: Mutex::default(),
            health: watch::channel(ServiceHealth::Stopped).0,
            activated: CancellationToken::new(),
            retired: CancellationToken::new(),
            shutdown: self.closed.clone(),
            tasks: self.tasks.clone(),
        })
    }
}

impl Drop for ServiceSupervisor {
    fn drop(&mut self) {
        self.closed.cancel();
    }
}

pub(crate) struct Service {
    key: ServiceKey,
    spec: ServiceSpec,
    process: Arc<Process>,
    capabilities: PluginCapabilities,
    network: Arc<dyn NetworkConnector>,
    callbacks: Option<Arc<dyn ServiceHostCallbacks>>,
    current: Mutex<Option<Active>>,
    pub(crate) health: watch::Sender<ServiceHealth>,
    activated: CancellationToken,
    retired: CancellationToken,
    shutdown: CancellationToken,
    tasks: TaskTracker,
}

#[derive(Clone)]
struct Active {
    stop: CancellationToken,
    ready: watch::Receiver<Option<Arc<Peer>>>,
}

impl Service {
    pub(crate) fn publish(self: Arc<Self>, previous: Option<Arc<Self>>, eager: bool) {
        let Ok(tracked) = self.process.gate().processes.track() else { return };
        tokio::spawn(async move {
            let _tracked = tracked;
            if let Some(previous) = previous {
                previous.retire();
                previous.activated.cancelled().await;
                previous.stop().await;
            }
            self.activated.cancel();
            self.autostart(eager);
        });
    }

    fn start(self: &Arc<Self>) -> Result<watch::Receiver<Option<Arc<Peer>>>, String> {
        let mut current = self.current.lock().unwrap();
        if self.shutdown.is_cancelled() || self.retired.is_cancelled() || !self.activated.is_cancelled() {
            return Err("service registration is inactive".into());
        }
        self.process.gate().check_enabled().map_err(|err| err.to_string())?;
        if let Some(active) = current.as_ref().filter(|active| active.ready.has_changed().is_ok()) {
            return Ok(active.ready.clone());
        }
        let scope = self.process.gate().processes.clone();
        let tracked = scope.track().map_err(|err| err.to_string())?;
        let (ready, receiver) = watch::channel(None);
        let active = Active { stop: self.retired.child_token(), ready: receiver };
        *current = Some(active.clone());
        self.set_health(ServiceHealth::Starting);
        let service = self.clone();
        let stop = active.stop.clone();
        self.tasks.spawn(async move {
            let _tracked = tracked;
            service.supervise(&scope.closed, &stop, ready).await;
        });
        Ok(active.ready)
    }

    pub(crate) fn autostart(self: &Arc<Self>, eager: bool) {
        if eager || self.spec.autostart {
            let _ = self.start();
        }
    }

    pub(crate) async fn wake(self: &Arc<Self>) {
        tokio::select! {
            _ = self.shutdown.cancelled() => (),
            _ = self.retired.cancelled() => (),
            _ = self.activated.cancelled() => self.autostart(true),
        }
    }

    pub(crate) fn retire(&self) {
        self.retired.cancel();
    }

    pub(crate) async fn stop(&self) {
        let active = self.current.lock().unwrap().clone();
        if let Some(mut active) = active {
            active.stop.cancel();
            while active.ready.changed().await.is_ok() {}
        }
    }

    fn set_health(&self, health: ServiceHealth) {
        if let Some(callbacks) = &self.callbacks { callbacks.health(&self.key, &health); }
        self.health.send_replace(health);
    }

    async fn supervise(
        &self, closed: &CancellationToken, stop: &CancellationToken, ready: watch::Sender<Option<Arc<Peer>>>,
    ) {
        let mut crashes = VecDeque::new();
        let mut retry = 0;
        loop {
            let mut reset = false;
            let result = self.run(closed, stop, &ready, &mut reset).await;
            ready.send_replace(None);
            if self.shutdown.is_cancelled() || closed.is_cancelled() || stop.is_cancelled()
                || self.process.gate().check_source().is_err()
            {
                break;
            }
            if reset {
                crashes.clear();
                retry = 0;
            }
            let now = Instant::now();
            let Err((reason, stderr)) = result else { break };
            crashes.retain(|time| now.duration_since(*time) < WINDOW);
            crashes.push_back(now);
            if crashes.len() == 5 {
                self.process.gate().quarantine();
                self.set_health(ServiceHealth::Quarantined { crash_count: 5, span_s: now.duration_since(crashes[0]).as_secs(), reason, stderr });
                return;
            }
            let until = now + Duration::from_secs(RETRY[retry]);
            retry = (retry + 1).min(RETRY.len() - 1);
            self.set_health(ServiceHealth::Backoff { until, crash_count: crashes.len(), reason, stderr });
            tokio::select! {
                _ = self.shutdown.cancelled() => break,
                _ = closed.cancelled() => break,
                _ = stop.cancelled() => break,
                _ = tokio::time::sleep_until(until) => {}
            }
        }
        self.set_health(ServiceHealth::Stopped);
    }

    async fn run(
        &self, closed: &CancellationToken, stop: &CancellationToken,
        ready: &watch::Sender<Option<Arc<Peer>>>, reset: &mut bool,
    ) -> Result<(), (ServiceExitReason, String)> {
        let handshake_failure = || (ServiceExitReason::HandshakeFailed, String::new());
        let child = tokio::select! {
            biased;
            _ = self.shutdown.cancelled() => return Ok(()),
            _ = closed.cancelled() => return Ok(()),
            _ = stop.cancelled() => return Ok(()),
            result = self.process.spawn(None) => result.map_err(|_| handshake_failure())?,
        };
        let mut group = ProcessGroup::new(child);
        let child = group.child();
        let pgid = child.id().filter(|id| *id > 1).ok_or_else(handshake_failure)?;
        let mut stdin = child.stdin.take().ok_or_else(handshake_failure)?;
        let mut stdout = BufReader::new(child.stdout.take().ok_or_else(handshake_failure)?);
        let mut stderr = child.stderr.take().ok_or_else(handshake_failure)?;
        let (writer, mut writes) = mpsc::channel(32);
        let (events, mut notifications) = mpsc::channel(32);
        let peer = Arc::new(Peer { writer, next: AtomicU64::new(1), pending: Mutex::default() });
        let network = self.capabilities.network.as_ref().map(|spec| self.network.session(spec, events));
        let mut tail: VecDeque<u8> = VecDeque::new();
        let mut exit = std::pin::pin!(super::proc::wait_for_service_exit(pgid));
        let result = {
            let drain = async {
                drain_tail(&mut stderr, &mut tail).await;
                std::future::pending::<()>().await;
            };
            let reader = self.read(&mut stdout, &peer, network.as_deref());
            let writer = async {
                loop {
                    let bytes = tokio::select! {
                        Some(bytes) = writes.recv() => bytes,
                        Some(event) = notifications.recv() => match frame(&event) {
                            Ok(bytes) => bytes,
                            Err(_) => continue,
                        },
                        else => return Ok::<_, io::Error>(()),
                    };
                    stdin.write_all(&bytes).await?;
                }
            };
            let ticks = async {
                timeout(PROBE, peer.request("service.init", json!({
                    "plugin_id": self.key.plugin_id,
                    "workspace_root": self.key.scope_root,
                    "capabilities": self.capabilities
                }))).await.ok().and_then(Result::ok).ok_or(Some(ServiceExitReason::HandshakeFailed))?;
                ready.send_replace(Some(peer.clone()));
                self.set_health(ServiceHealth::Running { pgid });
                let started = Instant::now();
                let interval = Duration::from_millis(self.spec.health_interval_ms);
                loop {
                    tokio::time::sleep(interval).await;
                    if self.process.gate().check_source().is_err() {
                        return Ok(());
                    }
                    let reply = timeout(PROBE, peer.request("service.ping", json!({}))).await
                        .map_err(|_| Some(ServiceExitReason::HealthCheckTimeout))?.map_err(|_| None)?;
                    if reply["ok"] != true {
                        return Err(None);
                    }
                    *reset |= started.elapsed() >= WINDOW;
                }
            };
            let revoke = async {
                let mut changed = self.process.gate().revoked();
                while changed.changed().await.is_ok() {
                    if !self.process.gate().active() {
                        break;
                    }
                }
            };
            tokio::select! {
                biased;
                _ = drain => unreachable!(),
                _ = self.shutdown.cancelled() => Ok(()),
                _ = closed.cancelled() => Ok(()),
                _ = stop.cancelled() => Ok(()),
                _ = revoke => Ok(()),
                _ = &mut exit => Err(None),
                _ = reader => Err(None),
                _ = writer => Err(None),
                result = ticks => result,
            }
        };
        ready.send_replace(None);
        drop(network);
        let Err(reason) = result else {
            let limit = if self.shutdown.is_cancelled() || closed.is_cancelled() { 500 } else { self.spec.graceful_stop_ms.min(3000) };
            let request = frame(&RpcRequest::new(RpcId::Num(0.into()), "service.shutdown", json!({})))
                .map_err(|_| handshake_failure())?;
            let shutdown = async {
                stdin.write_all(&request).await?;
                drop(stdin);
                exit.await
            };
            let drain = async {
                tokio::join!(
                    async { let _ = tokio::io::copy(&mut stdout, &mut tokio::io::sink()).await; },
                    drain_tail(&mut stderr, &mut tail),
                );
                std::future::pending::<()>().await;
            };
            let graceful = timeout(Duration::from_millis(limit), async {
                tokio::select! {
                    result = shutdown => result,
                    _ = drain => unreachable!(),
                }
            }).await.is_ok_and(|result| result.is_ok());
            if graceful {
                let _ = group.reap_service().await;
            } else {
                let _ = group.stop().await;
            }
            return Ok(());
        };
        let status = group.reap_service().await.ok();
        let _ = timeout(crate::builtin::tools::PROCESS_GROUP_GRACE, drain_tail(&mut stderr, &mut tail)).await;
        let reason = reason.or_else(|| status.map(ServiceExitReason::from)).unwrap_or(ServiceExitReason::HandshakeFailed);
        Err((reason, String::from_utf8_lossy(tail.make_contiguous()).trim().to_owned()))
    }

    async fn read(
        &self, stdout: &mut BufReader<tokio::process::ChildStdout>, peer: &Peer, network: Option<&dyn NetworkSession>,
    ) -> Result<(), String> {
        let mut buffer = Vec::new();
        let mut calls = futures_util::stream::FuturesUnordered::new();
        loop {
            let frame = tokio::select! {
                biased;
                Some(result) = calls.next(), if !calls.is_empty() => {
                    let reply: RpcResponse = result;
                    peer.reply(reply).await?;
                    continue;
                }
                result = read_jsonl_frame(stdout, &mut buffer, MAX_SERVICE_RPC_FRAME_BYTES, OversizePolicy::Disconnect) => result,
            };
            let bytes = match frame {
                Ok(InboundFrame::Line(bytes)) if bytes.ends_with(b"\n") => bytes,
                // The process can close stdout before its actual exit status is available.
                Err(FrameReadError::Eof) => return std::future::pending().await,
                Err(FrameReadError::Io(err)) => return Err(err.to_string()),
                _ => return Err("service frame exceeds its limit or is incomplete".into()),
            };
            let value: Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
            if value["jsonrpc"] != "2.0" {
                return Err("service frame has an invalid JSON RPC version".into());
            }
            if value.get("method").is_some() {
                let request: RpcRequest = serde_json::from_value(value).map_err(|error| error.to_string())?;
                if calls.len() < 16 {
                    calls.push(async move {
                        let reply = self.callback(network, &request.method, request.params).await;
                        match reply {
                            Ok(value) => RpcResponse::ok(request.id, value),
                            Err(error) => RpcResponse::err(request.id, error),
                        }
                    });
                } else if request.id.is_some() {
                    peer.reply(RpcResponse::err(request.id, rpc_error(-32000, "service callback limit"))).await?;
                }
            } else {
                let reply: RpcResponse = serde_json::from_value(value).map_err(|error| error.to_string())?;
                if let Some(id) = reply.id.as_ref()
                    && let Some(send) = peer.pending.lock().unwrap().remove(id)
                {
                    let _ = send.send(reply);
                }
            }
        }
    }

    async fn callback(&self, network: Option<&dyn NetworkSession>, method: &str, params: Value) -> Result<Value, RpcError> {
        let denied = || rpc_error(-32600, "service capability denied");
        self.process.gate().check_source().map_err(|_| denied())?;
        match method {
            "net.http" | "net.ws_open" | "net.ws_send" | "net.ws_close" => {
                let network = network.ok_or_else(denied)?;
                if method != "net.http" {
                    return websocket_call(network, method, params).await;
                }
                let request: NetHttpRequest = serde_json::from_value(params).map_err(|error| rpc_error(-32602, error))?;
                let blob = request.response_to_blob;
                let mut reply = network.http(request).await.map_err(|error| rpc_error(-32000, error))?;
                if blob {
                    return self.callbacks.as_ref().ok_or_else(|| rpc_error(-32601, "service blob storage is unavailable"))?
                        .http_blob(&self.key, reply).await;
                }
                let mut body = Vec::new();
                while let Some(chunk) = reply.body.next().await {
                    body.extend(chunk.map_err(|error| rpc_error(-32000, error))?);
                }
                return Ok(json!({"status":reply.status,"headers":reply.headers,"body_base64":STANDARD.encode(body)}));

            }
            "state.get" | "state.publish" if self.capabilities.state => {},
            "records.append" | "records.query" => {
                let records = self.capabilities.records.as_ref().ok_or_else(denied)?;
                let declared = |value: &Value| value["stream"].as_str()
                    .is_some_and(|stream| records.streams.iter().any(|name| name == stream));
                let allowed = if method == "records.append" {
                    params["records"].as_array().is_some_and(|batch| batch.len() <= 128 && batch.iter().all(declared))
                } else { declared(&params) };
                if !allowed { return Err(denied()); }
            }
            "docs.get" | "docs.put" | "docs.list" | "docs.delete" | "docs.batch" => {
                let docs = self.capabilities.docs.as_ref().ok_or_else(denied)?;
                let names = match params["scope"].as_str() {
                    Some("user") if self.key.scope_root.is_none() => &docs.user,
                    Some("workspace") if self.key.scope_root.is_some() && method != "docs.batch" => &docs.workspace,
                    _ => return Err(denied()),
                };
                let declared = |value: &Value| value["collection"].as_str()
                    .is_some_and(|collection| names.iter().any(|name| name == collection));
                let allowed = if method == "docs.batch" {
                    params["ops"].as_array().is_some_and(|ops| (1..=64).contains(&ops.len()) && ops.iter().all(declared))
                } else {
                    declared(&params)
                };
                if !allowed { return Err(denied()); }
            }
            "receipts.list" | "receipts.lookup" | "receipts.delete_attachments" => {},
            "vf.image.catalog" | "vf.image.plan" | "blobs.pin"
                if self.capabilities.tasks.iter().any(|task| task == "vf.image") => {}
            _ => return Err(denied()),
        }
        self.callbacks.as_ref().ok_or_else(|| rpc_error(-32601, "service data is unavailable"))?
            .call(&self.key, method, params).await
    }

    /// `session_uid` names the calling session. The host sets it, so a worker can scope its own queries to it.
    pub(crate) async fn call_tool(self: &Arc<Self>, name: &str, args: Value, caller: Caller, session_uid: Option<&str>)
        -> Result<ServiceToolReply, String>
    {
        if !self.capabilities.tools.iter().any(|tool| tool.name() == name) {
            return Err("service tool is unavailable".into());
        }
        tokio::select! {
            _ = self.retired.cancelled() => return Err("service registration is inactive".into()),
            _ = self.process.gate().processes.closed.cancelled() => return Err("service stopped".into()),
            _ = self.activated.cancelled() => {}
        }
        let mut ready = self.start()?;
        let peer = timeout(PROBE, ready.wait_for(Option::is_some)).await
            .map_err(|_| "service is not ready")?.map_err(|_| "service stopped")?
            .clone().ok_or("service stopped")?;
        let reply = timeout(TOOL_CALL, peer.request("tool.call", json!({"name":name,"args":args,"caller":caller,"session_uid":session_uid})))
            .await.map_err(|_| "tool.call timed out")??;
        serde_json::from_value(reply).map_err(|error| error.to_string())
    }
}

#[derive(Deserialize)]
pub(crate) struct ServiceToolReply {
    pub(crate) undo: Option<Value>,
    pub(crate) content: String,
    #[serde(default)]
    pub(crate) is_error: bool,
    #[serde(default)]
    attachments: Vec<vf_harness_proto::tree::ToolAttachment>,
    #[serde(default, alias = "task")]
    pub(crate) backend_task: Option<BackendTaskSpec>,
}

pub(crate) struct ServiceTool(pub Arc<Service>, pub ToolSpec);

impl ServiceTool {
    fn invoke_with_caller<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolCtx,
        caller: Caller,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)> {
        Box::pin(async move {
            let scope = ctx.workspace.canonicalize().ok();
            let result = if self.0.key.scope_root.as_ref().is_none_or(|root| Some(root) == scope.as_ref()) {
                self.0.call_tool(&self.1.name, args, caller, ctx.session_uid.as_deref()).await
            } else {
                Err("plugin tool belongs to another workspace".into())
            };
            let (output, extras) = match result {
                Ok(reply) if reply.backend_task.as_ref().is_some_and(|task| self.0.capabilities.tasks.is_empty() || !task.valid()) => {
                    (ToolOutput::error("plugin returned an undeclared or invalid backend task"), ToolExtras::default())
                }
                Ok(reply) => (ToolOutput { is_error: reply.is_error, ..ToolOutput::ok(reply.content) },
                    ToolExtras { attachments: reply.attachments, backend_task: reply.backend_task }),
                Err(error) => (ToolOutput::error(error), ToolExtras::default()),
            };
            (output, StatePatch::default(), extras)
        })
    }
}

impl Tool for ServiceTool {
    fn spec(&self) -> &ToolSpec { &self.1 }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move { self.call_with_extras(args, ctx, None).await.0 })
    }

    fn call_with_extras<'a>(&'a self, args: Value, ctx: &'a ToolCtx, _state: Option<&'a super::state::StateSnapshot>)
        -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)>
    {
        self.invoke_with_caller(args, ctx, Caller::Agent)
    }

    fn call_from_plugin_ui<'a>(&'a self, args: Value, ctx: &'a ToolCtx, _state: Option<&'a super::state::StateSnapshot>)
        -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)>
    {
        self.invoke_with_caller(args, ctx, Caller::Ui)
    }
}

async fn drain_tail(stderr: &mut tokio::process::ChildStderr, tail: &mut VecDeque<u8>) {
    let mut bytes = [0; 4096];
    while let Ok(count) = stderr.read(&mut bytes).await {
        if count == 0 { break; }
        tail.extend(bytes[..count].iter().copied().filter(|b| *b == b'\n' || !b.is_ascii_control()));
        tail.drain(..tail.len().saturating_sub(4096));
    }
}

struct Peer {
    writer: mpsc::Sender<Vec<u8>>,
    next: AtomicU64,
    pending: Mutex<HashMap<RpcId, oneshot::Sender<RpcResponse>>>,
}

struct PendingRequest<'a>(&'a Peer, RpcId);
impl Drop for PendingRequest<'_> {
    fn drop(&mut self) {
        self.0.pending.lock().unwrap().remove(&self.1);
    }
}

impl Peer {
    async fn request(&self, method: &str, params: Value) -> Result<Value, String> {
        let id = RpcId::Num(self.next.fetch_add(1, Ordering::Relaxed).into());
        let bytes = frame(&RpcRequest::new(id.clone(), method, params))?;
        let (send, response) = oneshot::channel();
        {
            let mut pending = self.pending.lock().unwrap();
            if pending.len() >= 32 { return Err("service request limit".into()); }
            pending.insert(id.clone(), send);
        }
        let _request = PendingRequest(self, id);
        self.writer.send(bytes).await.map_err(|_| "service stopped")?;
        let reply = tokio::select! {
            reply = response => reply.map_err(|_| "service stopped"),
            _ = self.writer.closed() => Err("service stopped"),
        }?;
        match (reply.result, reply.error) {
            (Some(result), None) => Ok(result),
            (None, Some(error)) => Err(error.message),
            _ => Err("invalid service reply".into()),
        }
    }

    async fn reply(&self, reply: RpcResponse) -> Result<(), String> {
        if reply.id.is_none() { return Ok(()); }
        let bytes = frame(&reply).or_else(|error| frame(&RpcResponse::err(reply.id, rpc_error(-32000, error))))?;
        self.writer.send(bytes).await.map_err(|_| "service stopped".into())
    }
}

fn frame(value: &impl Serialize) -> Result<Vec<u8>, String> {
    let bytes = encode_jsonl(value).map_err(|error| error.to_string())?;
    if bytes.len() > MAX_SERVICE_RPC_FRAME_BYTES { return Err("service frame exceeds its limit".into()); }
    Ok(bytes)
}

fn rpc_error(code: i64, error: impl fmt::Display) -> RpcError {
    RpcError { code, message: error.to_string(), data: None }
}

async fn websocket_call(network: &dyn NetworkSession, method: &str, mut params: Value) -> Result<Value, RpcError> {
    let invalid = |error: serde_json::Error| rpc_error(-32602, error);
    let result = match method {
        "net.ws_open" => network.ws_open(serde_json::from_value(params).map_err(invalid)?).await.map(|id| json!({"ws_id":id})),
        _ => {
            let id = params.as_object_mut().and_then(|params| params.remove("ws_id"))
                .and_then(|id| id.as_str().map(str::to_owned))
                .ok_or_else(|| rpc_error(-32602, "missing WebSocket id"))?;
            if method == "net.ws_send" {
                network.ws_send(&id, serde_json::from_value(params).map_err(invalid)?)
            } else {
                network.ws_close(&id)
            }.map(|()| json!({}))
        }
    };
    result.map_err(|error| rpc_error(-32000, error))
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use tokio::sync::Semaphore;
    use tokio::time::advance;

    use super::*;
    use crate::builtin::net_broker::ReqwestWsNetworkConnector;
    use crate::ext::{Registry, reload::{PluginHost, PluginPreview}, trust::TrustStore};

    struct Callbacks {
        events: mpsc::UnboundedSender<String>,
        finish_plan: Semaphore,
    }

    impl ServiceHostCallbacks for Callbacks {
        fn call<'a>(&'a self, _: &'a ServiceKey, method: &'a str, _: Value)
            -> BoxFuture<'a, Result<Value, RpcError>>
        {
            Box::pin(async move {
                self.events.send(method.to_owned()).unwrap();
                if method == "vf.image.plan" {
                    self.finish_plan.acquire().await.unwrap().forget();
                }
                Ok(json!({}))
            })
        }
    }

    struct ClockGuard(std::sync::mpsc::Sender<()>);

    impl Drop for ClockGuard {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }

    #[tokio::test]
    async fn tool_calls_outlive_health_probes_and_still_time_out() {
        let temp = tempfile::tempdir().unwrap();
        let workspace = temp.path().canonicalize().unwrap();
        let relative = Path::new(".vf");
        let plugin = workspace.join(relative);
        std::fs::create_dir(&plugin).unwrap();
        std::fs::write(plugin.join("plugin.toml"), r#"
id = "fixture.service"
version = "1"
run = ["./worker"]
[service]
autostart = true
health_interval_ms = 5000
[capabilities]
state = true
tasks = ["vf.image"]
tools = [{ name = "inspect", class = "read", description = "Plan an image.", parameters = { type = "object", properties = {} } }]
"#).unwrap();
        let worker = plugin.join("worker");
        std::fs::write(&worker, r#"#!/bin/sh
set -eu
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
        *'"tool.call"'*)
            call_id=$id
            printf '%s\n' '{"jsonrpc":"2.0","id":900,"method":"vf.image.plan","params":{}}'
            ;;
        *'"id":900,'*) reply "$call_id" '{"content":"planned"}' ;;
        *'"service.shutdown"'*) exit 0 ;;
    esac
done
"#).unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o700)).unwrap();

        let (events, mut seen) = mpsc::unbounded_channel();
        let callbacks = Arc::new(Callbacks { events, finish_plan: Semaphore::new(0) });
        let trust = Arc::new(TrustStore::default());
        let preview = PluginPreview::read(&workspace, relative).unwrap();
        trust.grant(&workspace, "fixture.service", &preview.content_hash).unwrap();
        let host = PluginHost::for_workspaces(trust)
            .with_services(Arc::new(ReqwestWsNetworkConnector::default()), Some(callbacks.clone()));
        let registry = Registry::new(Vec::new());
        registry.plugin_reload(&host, &workspace, relative).await.unwrap();
        let service = registry.workspace_service(&workspace, "fixture.service").unwrap();
        let mut health = service.health.subscribe();
        timeout(PROBE, health.wait_for(|status| status.view() == ServiceHealthView::Running))
            .await.expect("service did not reach Running").unwrap();

        // Keep the clock still while real pipes wake the runtime. The watchdog bounds
        // those waits without using wall time to decide the tool or ping deadlines.
        tokio::time::pause();
        let (release, hold_clock) = std::sync::mpsc::channel();
        let clock = ClockGuard(release);
        let (expired, mut watchdog) = oneshot::channel();
        let clock_task = tokio::task::spawn_blocking(move || {
            if hold_clock.recv_timeout(Duration::from_secs(10)).is_err() {
                let _ = expired.send(());
            }
        });

        for should_reply in [true, false] {
            let service = service.clone();
            let mut call = tokio::spawn(async move { service.call_tool("inspect", json!({}), Caller::Ui, None).await });
            tokio::select! {
                received = seen.recv() => assert_eq!(received.as_deref(), Some("vf.image.plan")),
                _ = &mut watchdog => panic!("worker did not request an image plan"),
            }
            let call_start = Instant::now();
            for _ in 0..if should_reply { 2 } else { 5 } {
                // Let the supervisor arm the next ping, then cross the timer's millisecond boundary.
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                advance(Duration::from_millis(5_001)).await;
                tokio::select! {
                    received = seen.recv() => assert_eq!(received.as_deref(), Some("state.publish")),
                    _ = &mut watchdog => panic!("worker did not report a ping"),
                }
                assert!(!health.has_changed().unwrap());
                assert_eq!(health.borrow().view(), ServiceHealthView::Running);
            }
            let expected = if should_reply {
                advance(Duration::from_secs(12).saturating_sub(call_start.elapsed())).await;
                callbacks.finish_plan.add_permits(1);
                Ok("planned".into())
            } else {
                advance(Duration::from_secs(29).saturating_sub(call_start.elapsed())).await;
                tokio::task::yield_now().await;
                assert!(!call.is_finished(), "tool call finished by 29 seconds");
                advance(Duration::from_secs(31).saturating_sub(call_start.elapsed())).await;
                for _ in 0..32 {
                    if call.is_finished() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                assert!(call.is_finished(), "tool call remained pending at 31 seconds");
                Err("tool.call timed out".into())
            };
            let result = tokio::select! {
                joined = &mut call => joined.unwrap().map(|reply| reply.content),
                _ = &mut watchdog => panic!("worker tool call did not finish"),
            };
            assert_eq!(result, expected);
            assert!(!health.has_changed().unwrap());
        }
        drop(clock);
        clock_task.await.unwrap();
        tokio::time::resume();
        host.services().shutdown().await;
    }
}
