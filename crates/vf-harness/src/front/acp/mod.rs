//! Agent Client Protocol front end over newline delimited JSON-RPC 2.0.
//!
//! It turns `session/*` requests into `KernelCommand` values and kernel events into
//! `session/update` notifications. An approval goes to the client as `session/request_permission`
//! and comes back as `Resolve`. Only protocol frames reach the output. Logs go to stderr.
//!
//! A `sessionId` names one branch: the session uid for `main`, `<uid>_<branch>` otherwise.

mod protocol;
mod tools;
mod transport;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncWrite};
use tokio::task::JoinSet;
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::ext::{RpcError, RpcResponse};
use vf_harness_proto::tree::{OpId, SessionAddr};

use crate::kernel::{Cursor, EventStream, HostInjection, KernelError, SessionKernel};
use protocol::{ClientCaps, SystemPrompt, Turn, invalid, kernel_error, params};
use transport::{
    Frame, INVALID_PARAMS, Inbound, METHOD_NOT_FOUND, PARSE_ERROR, Peer, SERVER_ERROR, rpc_error,
};

/// Serves one client until its input ends.
///
/// At the end of input it cancels the turns it drives, waits for their final responses, fails
/// the requests the client can no longer answer and flushes the output.
pub async fn serve<R, W>(kernel: SessionKernel, mut reader: R, writer: W) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (peer, frames) = transport::channel();
    let output = tokio::spawn(transport::write_frames(frames, writer));
    let conn = Arc::new(Conn {
        kernel: kernel.without_sandbox_grants(),
        peer: peer.clone(),
        client: Mutex::new(ClientCaps::default()),
        sessions: Mutex::new(HashMap::new()),
    });
    let mut handlers = JoinSet::new();
    let mut buf = Vec::new();
    let read = loop {
        while handlers.try_join_next().is_some() {}
        let line = match transport::read_frame(&mut reader, &mut buf).await {
            Ok(Some(Frame::Line(line))) => line,
            Ok(Some(Frame::Oversize)) => {
                let limit = transport::MAX_FRAME_BYTES;
                let err = rpc_error(PARSE_ERROR, format!("frame exceeds {limit} bytes"), None);
                peer.respond(RpcResponse::err(None, err));
                continue;
            }
            Ok(None) => break Ok(()),
            Err(err) => break Err(err),
        };
        // Requests take effect in input order: each control request is answered before the next
        // line is read, and a prompt starts its run here, so a pipelined `session/prompt` always
        // finds the session and a `session/cancel` read after it always finds the run. Only the
        // wait for a run's end happens in its own task, which keeps cancel and client responses
        // flowing during a turn.
        match transport::parse(&line) {
            Inbound::Request { id, method, params } if method == "session/prompt" => {
                match conn.start_prompt(params).await {
                    Ok(started) => {
                        let conn = conn.clone();
                        handlers.spawn(async move {
                            let resp = match conn.finish_prompt(started).await {
                                Ok(result) => RpcResponse::ok(Some(id), result),
                                Err(err) => RpcResponse::err(Some(id), err),
                            };
                            conn.peer.respond(resp);
                        });
                    }
                    Err(err) => peer.respond(RpcResponse::err(Some(id), err)),
                }
            }
            Inbound::Request { id, method, params } => {
                let resp = match conn.request(&method, params).await {
                    Ok(result) => RpcResponse::ok(Some(id), result),
                    Err(err) => RpcResponse::err(Some(id), err),
                };
                peer.respond(resp);
            }
            Inbound::Notification { method, params } => conn.notification(&method, params).await,
            Inbound::Response(resp) => peer.settle(resp),
            Inbound::Invalid(resp) => peer.respond(resp),
        }
    };
    if let Err(err) = &read {
        eprintln!("vesperforge-harness acp: input failed: {err}");
    }
    conn.cancel_all().await;
    peer.fail_pending();
    while let Some(joined) = handlers.join_next().await {
        if let Err(err) = joined {
            eprintln!("vesperforge-harness acp: request task failed: {err}");
        }
    }
    peer.close();
    let written = match output.await {
        Ok(written) => written,
        Err(err) => Err(std::io::Error::other(err)),
    };
    read.and(written)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One branch this client opened, loaded or resumed.
struct Slot {
    addr: SessionAddr,
    id: String,
    busy: AtomicBool,
}

/// Clears `busy` when a prompt ends, however it ends.
struct Owner(Arc<Slot>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::SeqCst);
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

impl Conn {
    async fn request(&self, method: &str, raw: Value) -> Result<Value, RpcError> {
        match method {
            "initialize" => self.initialize(params(raw)?),
            "session/new" => self.new_session(params(raw)?).await,
            "session/load" => self.attach(params(raw)?, true).await,
            "session/resume" => self.attach(params(raw)?, false).await,
            "session/set_mode" => {
                let p: ModeParams = params(raw)?;
                self.set_config(&p.session_id, "mode", json!(p.mode_id))
                    .await?;
                Ok(json!({}))
            }
            "session/set_config_option" => {
                let p: ConfigParams = params(raw)?;
                self.set_config(&p.session_id, &p.config_id, p.value)
                    .await?;
                Ok(json!({ "configOptions": [] }))
            }
            _ => Err(rpc_error(
                METHOD_NOT_FOUND,
                format!("method not found: {method}"),
                None,
            )),
        }
    }

    async fn notification(&self, method: &str, raw: Value) {
        // Notifications get no response, so a malformed or unknown one is dropped.
        if method != "session/cancel" {
            return;
        }
        let Ok(p) = serde_json::from_value::<SessionParams>(raw) else {
            return;
        };
        let slot = lock(&self.sessions).get(&p.session_id).cloned();
        let Some(slot) = slot else {
            return;
        };
        if slot.busy.load(Ordering::SeqCst) {
            self.cancel_run(&slot.addr).await;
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
                "promptCapabilities": { "image": false, "audio": false, "embeddedContext": true },
                "mcpCapabilities": { "http": false, "sse": false },
                "sessionCapabilities": { "resume": {}, "systemPrompt": {} },
            },
            "authMethods": [],
            "agentInfo": { "name": "vesperforge-harness", "version": env!("CARGO_PKG_VERSION") },
        }))
    }

    /// What this client injects into a branch: its client tools and its system prompt.
    fn host(
        &self,
        mcp_servers: &[Value],
        prompt: Option<SystemPrompt>,
        session: &Arc<OnceLock<String>>,
    ) -> Result<HostInjection, RpcError> {
        if let Some(server) = mcp_servers.first() {
            let name = server.get("name").and_then(Value::as_str).unwrap_or("");
            return Err(rpc_error(
                INVALID_PARAMS,
                format!("MCP server {name} cannot be mounted: this agent has no MCP bridge"),
                Some(json!({ "lacks": "tools", "server": name, "reason": "unsupported" })),
            ));
        }
        let caps = *lock(&self.client);
        Ok(HostInjection {
            system_prompt: protocol::system_prompt(prompt)?,
            contributions: tools::client_tools(caps, &self.peer, session),
        })
    }

    fn insert(&self, addr: SessionAddr) -> String {
        let id = protocol::session_id(&addr);
        // A slot with a prompt in flight stays: replacing it would lose its cancel and its end.
        lock(&self.sessions).entry(id.clone()).or_insert_with(|| {
            Arc::new(Slot {
                addr,
                id: id.clone(),
                busy: AtomicBool::new(false),
            })
        });
        id
    }

    fn slot(&self, id: &str) -> Result<Arc<Slot>, RpcError> {
        lock(&self.sessions).get(id).cloned().ok_or_else(|| {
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
        let host = self.host(&p.mcp_servers, p.system_prompt, &session)?;
        let addr = self
            .kernel
            .open(p.cwd, host)
            .await
            .map_err(|e| kernel_error(&e))?;
        let id = self.insert(addr);
        // Nothing can call a client tool before this response, so the id is always set in time.
        let _ = session.set(id.clone());
        Ok(json!({ "sessionId": id }))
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
        let host = self.host(&p.mcp_servers, p.system_prompt, &session)?;
        self.kernel
            .attach(&addr, host)
            .await
            .map_err(|e| kernel_error(&e))?;
        if replay {
            let snap = self.kernel.snapshot(&addr).map_err(|e| kernel_error(&e))?;
            for update in protocol::history(&p.session_id, &snap.nodes) {
                self.peer.notify("session/update", update);
            }
        }
        self.insert(addr);
        Ok(json!({}))
    }

    async fn set_config(&self, id: &str, key: &str, value: Value) -> Result<(), RpcError> {
        let slot = self.slot(id)?;
        self.kernel
            .dispatch(KernelCommand::SetConfig {
                addr: slot.addr.clone(),
                op: new_op(),
                key: key.to_owned(),
                value,
            })
            .await
            .map_err(|e| kernel_error(&e))?;
        Ok(())
    }

    async fn cancel_run(&self, addr: &SessionAddr) {
        match self
            .kernel
            .dispatch(KernelCommand::Cancel { addr: addr.clone() })
            .await
        {
            // The turn already ended. Its response is on the way.
            Ok(_) | Err(KernelError::NotFound(_)) => {}
            Err(err) => eprintln!("vesperforge-harness acp: cancel {}: {err}", addr.session),
        }
    }

    async fn cancel_all(&self) {
        let busy: Vec<Arc<Slot>> = lock(&self.sessions)
            .values()
            .filter(|s| s.busy.load(Ordering::SeqCst))
            .cloned()
            .collect();
        for slot in busy {
            self.cancel_run(&slot.addr).await;
        }
    }

    /// Claims the session and starts the run of one prompt.
    async fn start_prompt(&self, raw: Value) -> Result<Started, RpcError> {
        let p: PromptParams = params(raw)?;
        let slot = self.slot(&p.session_id)?;
        let content = protocol::prompt_content(&p.prompt)?;
        if slot.busy.swap(true, Ordering::SeqCst) {
            return Err(rpc_error(
                SERVER_ERROR,
                format!("session {} already has a prompt in flight", slot.id),
                Some(json!({ "kind": "busy" })),
            ));
        }
        let owner = Owner(slot.clone());
        let events = self
            .kernel
            .subscribe(&slot.addr, Cursor::Live)
            .map_err(|e| kernel_error(&e))?;
        let ack = self
            .kernel
            .dispatch(KernelCommand::Prompt {
                addr: slot.addr.clone(),
                op: new_op(),
                content,
                expected_head: None,
                turn_key: None,
            })
            .await
            .map_err(|e| kernel_error(&e))?;
        let run = ack
            .run
            .ok_or_else(|| rpc_error(SERVER_ERROR, "the prompt started no run", None))?;
        Ok(Started { owner, events, run })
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
            let Some(env) = env else {
                return Err(rpc_error(SERVER_ERROR, "the event stream closed", None));
            };
            if env.run != Some(run) {
                continue;
            }
            for update in turn.updates(&env.ev) {
                self.peer.notify("session/update", update);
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
                ServerEvent::RunState { phase, .. } => match phase {
                    RunPhase::Done => return Ok(turn.result("end_turn")),
                    RunPhase::Aborted | RunPhase::Interrupted => {
                        for update in turn.close_open() {
                            self.peer.notify("session/update", update);
                        }
                        return Ok(turn.result("cancelled"));
                    }
                    RunPhase::Failed => {
                        for update in turn.close_open() {
                            self.peer.notify("session/update", update);
                        }
                        return Err(turn.failure());
                    }
                    RunPhase::Running | RunPhase::Parked | RunPhase::Fenced => {}
                },
                _ => {}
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
