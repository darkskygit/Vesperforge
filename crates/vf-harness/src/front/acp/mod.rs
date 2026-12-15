//! Agent Client Protocol front end over newline delimited JSON-RPC 2.0.
//!
//! It turns `session/*` requests into `KernelCommand` values and kernel events into
//! `session/update` notifications. An approval goes to the client as `session/request_permission`
//! and comes back as `Resolve`. Only protocol frames reach the output. Logs go to stderr.
//!
//! A `sessionId` names one branch: the session uid for `main`, `<uid>_<branch>` otherwise.

mod mcp;
mod protocol;
mod tools;
mod transport;

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncWrite};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinSet;
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, KernelCommand, ServerEvent,
};
use vf_harness_proto::ext::{RpcError, RpcResponse};
use vf_harness_proto::tree::OpId;

use crate::jsonrpc_stdio::{
    FrameReadError, InboundFrame, MAX_STDIO_RPC_FRAME_BYTES, OversizePolicy, read_jsonl_frame,
};
use crate::kernel::model::{Effort, ModelChoice, ModelSelection};
use crate::kernel::{Cursor, EventStream, HostInjection, HostOverlay, KernelError, SessionKernel};
use protocol::{ClientCaps, SystemPrompt, Turn, invalid, kernel_error, params};
use transport::{Inbound, METHOD_NOT_FOUND, PARSE_ERROR, Peer, SERVER_ERROR, rpc_error};

#[derive(Debug)]
struct OutboxStalled;

impl std::fmt::Display for OutboxStalled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the client stopped reading, closing the connection")
    }
}

impl std::error::Error for OutboxStalled {}

pub(super) fn outbox_stalled() -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, OutboxStalled)
}

pub fn is_outbox_stalled(err: &io::Error) -> bool {
    err.get_ref().is_some_and(|cause| cause.is::<OutboxStalled>())
}

pub(super) use transport::relay;

/// Serves one client until its input ends.
///
/// At the end of input it cancels the turns it drives, waits for their final responses, fails
/// the requests the client can no longer answer and flushes the output.
pub async fn serve<R, W>(kernel: SessionKernel, reader: R, writer: W) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send + 'static,
{
    serve_forwarded(kernel, reader, writer, None).await
}

/// Serves the process-owned ACP connection until EOF, an output error or a shutdown signal.
pub async fn serve_with_shutdown<R, W>(
    kernel: SessionKernel,
    reader: R,
    writer: W,
    shutdown: impl Future<Output = u8>,
) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send + 'static,
{
    serve_connection(kernel, reader, writer, shutdown, true, None).await
}

pub(super) async fn serve_forwarded<R, W>(
    kernel: SessionKernel,
    reader: R,
    writer: W,
    caller_env: Option<Arc<BTreeMap<String, String>>>,
) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send + 'static,
{
    serve_connection(kernel, reader, writer, std::future::pending(), false, caller_env).await
}

async fn serve_connection<R, W>(
    kernel: SessionKernel,
    reader: R,
    writer: W,
    shutdown: impl Future<Output = u8>,
    owned: bool,
    caller_env: Option<Arc<BTreeMap<String, String>>>,
) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (peer, frames) = transport::channel();
    let (output_open, output_closed) = watch::channel(());
    let mut writer_closed = output_closed.clone();
    let output = tokio::spawn(async move {
        let result = transport::write_frames(frames, writer).await;
        drop(output_open);
        result
    });
    let (input_open, input_closed) = watch::channel(());
    let (incoming, frames) = mpsc::channel(1);
    let token = kernel.shutdown_token();
    let read = async {
        let result = tokio::select! {
            biased;
            _ = shutdown => {
                kernel.begin_shutdown();
                Ok(())
            },
            _ = token.cancelled() => Ok(()),
            _ = writer_closed.changed() => Ok(()),
            result = read_frames(reader, incoming) => result,
        };
        drop(input_open);
        result
    };
    let conn = Arc::new(Conn {
        kernel: kernel.clone().without_sandbox_grants(),
        peer: peer.clone(),
        client: Mutex::new(ClientCaps::default()),
        sessions: Mutex::new(HashMap::new()),
        input_closed,
        caller_env,
    });
    let (read, ()) = tokio::join!(read, conn.serve_frames(frames, output_closed, owned));
    if let Err(err) = &read {
        eprintln!("vesperforge-harness acp: input failed: {err}");
    }
    peer.close();
    let written = match output.await {
        Ok(written) => written,
        Err(err) => Err(std::io::Error::other(err)),
    };
    if !owned {
        super::cli::persist_search_index(kernel, "acp").await;
    }
    read.and(written)
}

/// Watches for disconnect during session setup while requests still take effect in input order.
async fn read_frames<R: AsyncBufRead + Unpin>(
    mut reader: R,
    incoming: mpsc::Sender<InboundFrame>,
) -> io::Result<()> {
    let mut buffer = Vec::new();
    loop {
        let frame = match read_jsonl_frame(
            &mut reader,
            &mut buffer,
            MAX_STDIO_RPC_FRAME_BYTES + 1,
            OversizePolicy::SkipAndReport,
        ).await {
            Ok(InboundFrame::Line(line)) if line.len() > MAX_STDIO_RPC_FRAME_BYTES && !line.ends_with(b"\n") => InboundFrame::Oversize,
            Ok(InboundFrame::Line(line)) if line.trim_ascii().is_empty() => continue,
            Ok(frame) => frame,
            Err(FrameReadError::Eof) => return Ok(()),
            Err(FrameReadError::Io(err)) => return Err(err),
            Err(FrameReadError::Oversize) => unreachable!("skipping frame reader"),
        };
        if incoming.send(frame).await.is_err() {
            return Ok(());
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One branch this client opened, loaded or resumed.
struct Slot {
    id: String,
    overlay: HostOverlay,
    run: watch::Sender<Option<i64>>,
}

/// Releases the slot when a prompt ends, however it ends.
struct Owner(Arc<Slot>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.run.send_replace(None);
    }
}

/// A prompt whose run started.
struct Started {
    owner: Owner,
    events: EventStream,
    run: i64,
}

struct Conn {
    kernel: SessionKernel,
    peer: Peer,
    client: Mutex<ClientCaps>,
    sessions: Mutex<HashMap<String, Arc<Slot>>>,
    caller_env: Option<Arc<BTreeMap<String, String>>>,
    input_closed: watch::Receiver<()>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct InitParams {
    protocol_version: u64,
    #[serde(default)]
    client_capabilities: ClientCaps,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct NewParams {
    cwd: PathBuf,
    #[serde(default)]
    mcp_servers: Vec<Value>,
    #[serde(default)]
    system_prompt: Option<SystemPrompt>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AttachParams {
    session_id: String,
    #[serde(default)]
    cwd: Option<PathBuf>,
    #[serde(default)]
    mcp_servers: Vec<Value>,
    #[serde(default)]
    system_prompt: Option<SystemPrompt>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PromptParams {
    session_id: String,
    prompt: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SessionParams {
    session_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModeParams {
    session_id: String,
    mode_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConfigParams {
    session_id: String,
    config_id: String,
    value: Value,
}

fn new_op() -> OpId {
    OpId(format!("acp:{}", uuid::Uuid::new_v4().simple()))
}

async fn send_reply(peer: &Peer, id: Option<vf_harness_proto::ext::RpcId>, reply: Result<Value, RpcError>) {
    if let Some(id) = id {
        let response = match reply {
            Ok(result) => RpcResponse::ok(Some(id), result),
            Err(err) => RpcResponse::err(Some(id), err),
        };
        peer.respond(response).await;
    }
}

impl Conn {
    async fn serve_frames(
        self: &Arc<Self>,
        mut frames: mpsc::Receiver<InboundFrame>,
        mut output_closed: watch::Receiver<()>,
        owned: bool,
    ) {
        let mut handlers = JoinSet::new();
        // Install queue entries in wire order, before spawning the corresponding handlers.
        let mut tails = HashMap::<String, oneshot::Receiver<()>>::new();
        while let Some(frame) = frames.recv().await {
            if handlers.try_join_next().is_some() {
                while handlers.try_join_next().is_some() {}
                tails.retain(|_, tail| matches!(tail.try_recv(), Err(oneshot::error::TryRecvError::Empty)));
            }
            let (id, method, raw) = match frame {
                InboundFrame::Line(line) => match transport::parse(&line) {
                    Inbound::Request { id, method, params } => (Some(id), method, params),
                    Inbound::Notification { method, params } if method == "session/cancel" => (None, method, params),
                    Inbound::Notification { .. } => continue,
                    Inbound::Response(response) => {
                        self.peer.settle(response);
                        continue;
                    }
                    Inbound::Invalid(response) => {
                        let peer = self.peer.clone();
                        handlers.spawn(async move { peer.respond(response).await });
                        continue;
                    }
                },
                InboundFrame::Oversize => {
                    let err = rpc_error(PARSE_ERROR, "frame is larger than 16 MiB", None);
                    let peer = self.peer.clone();
                    handlers.spawn(async move { peer.respond(RpcResponse::err(None, err)).await });
                    continue;
                }
            };
            if method == "initialize" {
                let reply = match params(raw).and_then(|p| self.initialize(p)) {
                    Ok(result) => RpcResponse::ok(id, result),
                    Err(err) => RpcResponse::err(id, err),
                };
                if let Some(waiting) = self.peer.initialize_reply(reply) {
                    handlers.spawn(waiting);
                }
                continue;
            }
            let session = raw.get("sessionId").and_then(Value::as_str);
            let serialized = matches!(method.as_str(),
                "session/load" | "session/resume" | "session/prompt" | "session/cancel"
                    | "session/set_mode" | "session/set_config_option");
            let (after, complete) = if let Some(session) = session.filter(|_| serialized) {
                let (complete, tail) = oneshot::channel();
                (tails.insert(session.to_owned(), tail), Some(complete))
            } else {
                (None, None)
            };
            let conn = self.clone();
            handlers.spawn(async move {
                if let Some(after) = after {
                    let _ = after.await;
                }
                let result = match method.as_str() {
                    "session/prompt" => {
                        let started = conn.start_prompt(raw);
                        drop(complete);
                        match started {
                            Ok(Some(started)) => conn.finish_prompt(started).await,
                            Ok(None) => Ok(json!({"stopReason": "cancelled"})),
                            Err(err) => Err(err),
                        }
                    }
                    "session/cancel" => {
                        conn.cancel(raw);
                        Ok(json!({}))
                    }
                    _ => conn.request(&method, raw).await,
                };
                send_reply(&conn.peer, id, result).await;
            });
        }
        self.peer.fail_pending();
        self.cancel_all();
        if owned {
            self.kernel.shutdown().await;
        }
        loop {
            tokio::select! {
                biased;
                _ = output_closed.changed() => { handlers.shutdown().await; break; },
                joined = handlers.join_next() => match joined {
                    Some(Err(err)) => eprintln!("vesperforge-harness acp: request task failed: {err}"),
                    Some(Ok(())) => (),
                    None => break,
                },
            }
        }
        self.cancel_all();
    }

    async fn request(&self, method: &str, raw: Value) -> Result<Value, RpcError> {
        match method {
            "session/new" => self.new_session(params(raw)?).await,
            "session/load" => self.attach(params(raw)?, true).await,
            "session/resume" => self.attach(params(raw)?, false).await,
            "session/set_mode" => {
                let p: ModeParams = params(raw)?;
                self.set_config(&p.session_id, "mode", json!(p.mode_id))?;
                Ok(json!({}))
            }
            "session/set_config_option" => {
                let p: ConfigParams = params(raw)?;
                let selection = self.set_config(&p.session_id, &p.config_id, p.value)?;
                Ok(json!({ "configOptions": self.config_options(selection.as_ref()) }))
            }
            _ => Err(rpc_error(
                METHOD_NOT_FOUND,
                format!("method not found: {method}"),
                None,
            )),
        }
    }

    fn cancel(&self, raw: Value) {
        let Ok(p) = serde_json::from_value::<SessionParams>(raw) else { return };
        if let Ok(slot) = self.slot(&p.session_id) {
            self.cancel_run(&slot);
        }
    }

    fn initialize(&self, p: InitParams) -> Result<Value, RpcError> {
        if p.protocol_version == 0 {
            return Err(invalid("protocolVersion starts at 1"));
        }
        *lock(&self.client) = p.client_capabilities;
        // A client that asks for a newer version gets the one this agent speaks and decides.
        Ok(json!({
            "protocolVersion": p.protocol_version.min(protocol::PROTOCOL_VERSION),
            "agentCapabilities": {
                "loadSession": true,
                "promptCapabilities": { "image": true, "audio": false, "embeddedContext": true },
                "mcpCapabilities": { "http": true, "sse": false },
                "sessionCapabilities": { "resume": {}, "systemPrompt": {} },
            },
            "authMethods": [],
            "agentInfo": { "name": "vesperforge-harness", "version": env!("CARGO_PKG_VERSION") },
        }))
    }

    async fn host(
        &self,
        mcp_servers: Vec<Value>,
        prompt: Option<SystemPrompt>,
        session: &Arc<OnceLock<String>>,
    ) -> Result<(HostInjection, watch::Sender<()>), RpcError> {
        let system_prompt = protocol::system_prompt(prompt)?;
        let (owner, lifetime) = watch::channel(());
        let mut contributions =
            mcp::discover(mcp_servers, lifetime, self.input_closed.clone()).await?;
        let caps = *lock(&self.client);
        contributions.extend(tools::client_tools(caps, &self.peer, session));
        Ok((
            HostInjection {
                caller_env: self.caller_env.clone(),
                system_prompt,
                contributions,
            },
            owner,
        ))
    }

    fn insert(&self, id: String, overlay: HostOverlay) {
        let (run, _) = watch::channel(None);
        lock(&self.sessions).insert(id.clone(), Arc::new(Slot { id, overlay, run }));
    }

    fn slot(&self, id: &str) -> Result<Arc<Slot>, RpcError> {
        lock(&self.sessions)
            .get(id)
            .filter(|slot| slot.overlay.is_open())
            .cloned()
            .ok_or_else(|| {
            invalid(format!(
                "session {id} is not open on this connection, call session/new, session/load or session/resume first"
            ))
        })
    }

    async fn new_session(&self, p: NewParams) -> Result<Value, RpcError> {
        if !p.cwd.is_absolute() {
            return Err(invalid("cwd must be an absolute path"));
        }
        let session = Arc::new(OnceLock::new());
        let (host, owner) = self.host(p.mcp_servers, p.system_prompt, &session).await?;
        let (addr, overlay) = self
            .kernel
            .open_host(p.cwd, host, Some(owner))
            .await
            .map_err(|e| kernel_error(&e))?;
        let id = protocol::session_id(&addr);
        self.insert(id.clone(), overlay.expect("a scoped host has an overlay"));
        // Nothing can call a client tool before this response, so the id is always set in time.
        let _ = session.set(id.clone());
        self.kernel.ensure_dynamic_models().await;
        let selection = self
            .kernel
            .model_catalog()
            .and_then(|catalog| catalog.default_selection());
        Ok(json!({ "sessionId": id, "configOptions": self.config_options(selection.as_ref()) }))
    }

    /// `session/load` replays the committed path before it answers. `session/resume` only
    /// attaches and sends no history.
    async fn attach(&self, p: AttachParams, replay: bool) -> Result<Value, RpcError> {
        let addr = protocol::addr_of(&p.session_id)
            .ok_or_else(|| invalid(format!("malformed sessionId {}", p.session_id)))?;
        if p.cwd.as_ref().is_some_and(|cwd| !cwd.is_absolute()) {
            return Err(invalid("cwd must be an absolute path"));
        }
        let session = Arc::new(OnceLock::from(p.session_id.clone()));
        let (host, owner) = self.host(p.mcp_servers, p.system_prompt, &session).await?;
        let old = lock(&self.sessions)
            .values()
            .find(|slot| slot.overlay.addr() == &addr && slot.overlay.is_open())
            .cloned();
        if let Some(slot) = old {
            self.cancel_run(&slot);
            let _ = slot.run.subscribe().wait_for(Option::is_none).await;
        }
        let attached = self
            .kernel
            .attach_host(&addr, host, Some(owner), replay)
            .await
            .map_err(|e| kernel_error(&e))?;
        for update in protocol::history(&p.session_id, &attached.history) {
            self.peer.notify("session/update", update).await;
        }
        self.insert(
            p.session_id,
            attached.overlay.expect("a scoped host has an overlay"),
        );
        Ok(json!({ "configOptions": self.config_options(attached.selection.as_ref()) }))
    }

    fn config_options(&self, selection: Option<&ModelSelection>) -> Vec<Value> {
        protocol::config_options(self.kernel.model_catalog(), selection)
    }

    fn set_config(
        &self,
        id: &str,
        key: &str,
        value: Value,
    ) -> Result<Option<ModelSelection>, RpcError> {
        let slot = self.slot(id)?;
        if slot.run.borrow().is_some() {
            return Err(rpc_error(
                SERVER_ERROR,
                "the session already has a prompt in flight",
                Some(json!({ "kind": "busy" })),
            ));
        }
        let choice = match key {
            "model" => ModelChoice {
                model: Some(
                    value
                        .as_str()
                        .ok_or_else(|| invalid("a model ID must be a string"))?
                        .to_owned(),
                ),
                effort: None,
            },
            "thought_level" => ModelChoice {
                model: None,
                effort: Some(
                    value
                        .as_str()
                        .and_then(Effort::parse)
                        .ok_or_else(|| invalid("invalid reasoning effort"))?,
                ),
            },
            _ => {
                return self
                    .kernel
                    .set_host_config(&slot.overlay, &new_op(), key, value)
                    .map_err(|e| kernel_error(&e));
            }
        };
        self.kernel
            .set_model_selection(&slot.overlay, choice)
            .map(Some)
            .map_err(|e| kernel_error(&e))
    }

    fn cancel_run(&self, slot: &Slot) {
        let Some(run) = *slot.run.borrow() else {
            return;
        };
        match self.kernel.cancel_run(run) {
            Ok(_) | Err(KernelError::NotFound(_)) => {}
            Err(err) => eprintln!("vesperforge-harness acp: cancel {}: {err}", slot.id),
        }
    }

    fn cancel_all(&self) {
        for (_, slot) in std::mem::take(&mut *lock(&self.sessions)) {
            self.cancel_run(&slot);
            slot.overlay.close();
        }
    }

    /// Claims the session and starts the run of one prompt.
    fn start_prompt(&self, raw: Value) -> Result<Option<Started>, RpcError> {
        let p: PromptParams = params(raw)?;
        let slot = self.slot(&p.session_id)?;
        let blobs = self.kernel.blobs();
        let content = protocol::prompt_content(&p.prompt, &|bytes, mime| {
            blobs.put(bytes, mime).map_err(|err| kernel_error(&err))
        })?;
        if slot.run.borrow().is_some() {
            return Err(rpc_error(
                SERVER_ERROR,
                format!("session {} already has a prompt in flight", slot.id),
                Some(json!({ "kind": "busy" })),
            ));
        }
        let events = self
            .kernel
            .subscribe(slot.overlay.addr(), Cursor::Live)
            .map_err(|e| kernel_error(&e))?;
        // Coordinate with disconnect cleanup so it cannot miss a newly started run.
        let sessions = lock(&self.sessions);
        if !sessions.get(&p.session_id).is_some_and(|current| Arc::ptr_eq(current, &slot)) {
            return Ok(None);
        }
        let ack = self
            .kernel
            .prompt_host(&slot.overlay, new_op(), content)
            .map_err(|e| kernel_error(&e))?;
        let run = ack
            .run
            .ok_or_else(|| rpc_error(SERVER_ERROR, "the prompt started no run", None))?;
        slot.run.send_replace(Some(run));
        Ok(Some(Started {
            owner: Owner(slot),
            events,
            run,
        }))
    }

    /// Streams the turn's updates until its run ends. Then the response is `end_turn` when it is
    /// done, `cancelled` when it was cancelled or lost its branch, and an error with `data.kind`
    /// when it failed.
    async fn finish_prompt(&self, started: Started) -> Result<Value, RpcError> {
        let Started {
            owner,
            mut events,
            run,
        } = started;
        let slot = &owner.0;
        let mut turn = Turn::new(slot.id.clone());
        // Dropping the set when the turn ends forgets permission requests still open.
        let mut asks = JoinSet::new();
        loop {
            let env = tokio::select! {
                env = events.next() => env,
                Some(_) = asks.join_next(), if !asks.is_empty() => continue,
            };
            let Some(mut env) = env else {
                return Err(if turn.fold.exit(None).error.is_some_and(|(code, _)| code != "closed") {
                    turn.failure()
                } else {
                    rpc_error(SERVER_ERROR, "the event stream closed", None)
                });
            };
            if env.run != Some(run) {
                continue;
            }
            if let ServerEvent::NodeCommitted {
                session_uid, node, ..
            } = &mut env.ev
                && node.body_truncated
                && let Ok(full_body) = self.kernel.node_raw_body(session_uid, node.id)
            {
                node.body = full_body;
                node.body_truncated = false;
            }
            for update in turn.updates(run, env.seq, &env.ev) {
                self.peer.notify("session/update", update).await;
            }
            match env.ev {
                ServerEvent::ApprovalRequested {
                    approval,
                    tool,
                    args,
                    ..
                } => {
                    asks.spawn(ask(
                        self.kernel.clone(),
                        self.peer.clone(),
                        slot.id.clone(),
                        approval,
                        tool,
                        args,
                    ));
                }
                _ => {}
            }
            if turn.fold.phase().is_some() {
                if turn.fold.spawned_subtask() {
                    let usage = self.kernel.subtask_usage(slot.overlay.addr(), run)
                        .map_err(|err| kernel_error(&err))?;
                    turn.fold.add_subtask_usage([usage.input, usage.output, usage.cache_read, usage.cache_write]);
                }
                let stop = turn.fold.stop_reason().expect("the run ended").map_err(|_| turn.failure());
                if !matches!(stop, Ok("end_turn")) {
                    for update in turn.close_open() {
                        self.peer.notify("session/update", update).await;
                    }
                }
                return stop.map(|stop| turn.result(stop));
            }
        }
    }
}

/// Asks the client about one pending approval and settles it. No answer, an error or a
/// disconnect denies.
async fn ask(
    kernel: SessionKernel,
    peer: Peer,
    session: String,
    approval: ApprovalId,
    tool: String,
    args: Value,
) {
    let params = json!({
        "sessionId": session,
        "toolCall": protocol::tool_call(approval.call_node_id, &tool, &args),
        "options": protocol::permission_options(),
    });
    let decision = match peer
        .request("session/request_permission", params, None)
        .await
    {
        Ok(result) => protocol::permission_decision(&result),
        Err(_) => ApprovalDecision::Deny,
    };
    let call = approval.call_node_id;
    if let Err(err) = kernel
        .dispatch(KernelCommand::Resolve { approval, decision })
        .await
    {
        eprintln!("vesperforge-harness acp: approval of call {call}: {err}");
    }
}
