//! Newline delimited JSON-RPC 2.0 over a byte stream.
//!
//! One writer task owns the output, and every frame is one line of UTF-8 JSON. Requests this side
//! sends get increasing numeric ids and wait for the response with the same id.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::{mpsc, oneshot};
use vf_harness_proto::ext::{RpcError, RpcId, RpcRequest, RpcResponse};

pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;
/// Application error: the request was well formed but the agent could not do it.
pub const SERVER_ERROR: i64 = -32000;
/// The session or another named resource does not exist.
pub const NOT_FOUND: i64 = -32002;

pub fn rpc_error(code: i64, message: impl Into<String>, data: Option<Value>) -> RpcError {
    RpcError {
        code,
        message: message.into(),
        data,
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One inbound line.
pub enum Inbound {
    Request {
        id: RpcId,
        method: String,
        params: Value,
    },
    Notification {
        method: String,
        params: Value,
    },
    Response(RpcResponse),
    /// A line that is no valid frame, with the error response it gets.
    Invalid(RpcResponse),
}

/// Classifies one line. It never fails: a bad line becomes `Invalid` with the standard code.
pub fn parse(line: &[u8]) -> Inbound {
    let value: Value = match serde_json::from_slice(line) {
        Ok(value) => value,
        Err(err) => {
            return Inbound::Invalid(RpcResponse::err(
                None,
                rpc_error(PARSE_ERROR, format!("parse error: {err}"), None),
            ));
        }
    };
    let id = value
        .get("id")
        .and_then(|v| serde_json::from_value::<RpcId>(v.clone()).ok());
    let invalid = |id: Option<RpcId>, why: String| {
        Inbound::Invalid(RpcResponse::err(id, rpc_error(INVALID_REQUEST, why, None)))
    };
    if !value.is_object() || value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return invalid(id, "not a JSON-RPC 2.0 object".to_owned());
    }
    if value.get("method").is_some() {
        return match serde_json::from_value::<RpcRequest>(value) {
            Ok(RpcRequest {
                id: Some(id),
                method,
                params,
                ..
            }) => Inbound::Request { id, method, params },
            Ok(RpcRequest { method, params, .. }) => Inbound::Notification { method, params },
            Err(err) => invalid(id, format!("invalid request: {err}")),
        };
    }
    // `"result": null` decodes as `None`, so only an id and at most one outcome are required.
    match serde_json::from_value::<RpcResponse>(value) {
        Ok(resp) if resp.id.is_some() && !(resp.result.is_some() && resp.error.is_some()) => {
            Inbound::Response(resp)
        }
        _ => invalid(id, "invalid response".to_owned()),
    }
}

/// Largest accepted input line. A longer line is skipped, not buffered.
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// One input line.
pub enum Frame {
    Line(Vec<u8>),
    /// A line longer than `MAX_FRAME_BYTES`. Its bytes were dropped as they arrived.
    Oversize,
}

/// Reads the next non-empty line without its line ending. `None` means end of input.
pub async fn read_frame<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> std::io::Result<Option<Frame>> {
    loop {
        buf.clear();
        let mut oversize = false;
        let mut ended = false;
        loop {
            let chunk = reader.fill_buf().await?;
            if chunk.is_empty() {
                ended = true;
                break;
            }
            let (take, done) = match chunk.iter().position(|b| *b == b'\n') {
                Some(at) => (at + 1, true),
                None => (chunk.len(), false),
            };
            if !oversize && buf.len() + take > MAX_FRAME_BYTES + 1 {
                oversize = true;
                buf.clear();
            }
            if !oversize {
                buf.extend_from_slice(&chunk[..take]);
            }
            reader.consume(take);
            if done {
                break;
            }
        }
        if oversize {
            return Ok(Some(Frame::Oversize));
        }
        let line = buf.trim_ascii();
        if !line.is_empty() {
            return Ok(Some(Frame::Line(line.to_vec())));
        }
        if ended {
            return Ok(None);
        }
    }
}

/// Writes queued frames until every sender is gone, then shuts the output down.
pub async fn write_frames<W: AsyncWrite + Unpin>(
    mut frames: mpsc::UnboundedReceiver<String>,
    mut out: W,
) -> std::io::Result<()> {
    while let Some(line) = frames.recv().await {
        out.write_all(line.as_bytes()).await?;
        out.write_all(b"\n").await?;
        out.flush().await?;
    }
    out.shutdown().await
}

type Waiter = oneshot::Sender<Result<Value, RpcError>>;

struct PeerInner {
    out: Mutex<Option<mpsc::UnboundedSender<String>>>,
    next_id: AtomicU64,
    pending: Mutex<HashMap<u64, Waiter>>,
}

/// The connected client: the only way to put a frame on the output.
#[derive(Clone)]
pub struct Peer {
    inner: Arc<PeerInner>,
}

/// A peer and the frames its writer task must drain.
pub fn channel() -> (Peer, mpsc::UnboundedReceiver<String>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let peer = Peer {
        inner: Arc::new(PeerInner {
            out: Mutex::new(Some(tx)),
            next_id: AtomicU64::new(1),
            pending: Mutex::new(HashMap::new()),
        }),
    };
    (peer, rx)
}

fn disconnected() -> RpcError {
    rpc_error(SERVER_ERROR, "the client disconnected", None)
}

/// Removes the waiter of a request whose caller stopped waiting.
struct PendingSlot<'a> {
    peer: &'a Peer,
    id: u64,
}

impl Drop for PendingSlot<'_> {
    fn drop(&mut self) {
        lock(&self.peer.inner.pending).remove(&self.id);
    }
}

impl Peer {
    fn send<T: Serialize>(&self, frame: &T) -> bool {
        let line = match serde_json::to_string(frame) {
            Ok(line) => line,
            Err(err) => {
                eprintln!("vesperforge-harness acp: could not encode a frame: {err}");
                return false;
            }
        };
        lock(&self.inner.out)
            .as_ref()
            .is_some_and(|tx| tx.send(line).is_ok())
    }

    pub fn notify(&self, method: &str, params: Value) {
        self.send(&RpcRequest::notification(method, params));
    }

    pub fn respond(&self, resp: RpcResponse) {
        self.send(&resp);
    }

    /// Sends a request whose response nobody waits for. Its late response is dropped.
    pub fn request_detached(&self, method: &str, params: Value) {
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        self.send(&RpcRequest::new(RpcId::Num(id.into()), method, params));
    }

    /// Sends a request and waits for its response. `None` waits until the response or the end
    /// of the connection. Dropping the future forgets the request.
    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Option<Duration>,
    ) -> Result<Value, RpcError> {
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        lock(&self.inner.pending).insert(id, tx);
        let _slot = PendingSlot { peer: self, id };
        if !self.send(&RpcRequest::new(RpcId::Num(id.into()), method, params)) {
            return Err(disconnected());
        }
        let reply = match timeout {
            Some(limit) => tokio::time::timeout(limit, rx).await.map_err(|_| {
                rpc_error(
                    SERVER_ERROR,
                    format!("{method} got no response within {} s", limit.as_secs()),
                    Some(json!({ "kind": "timeout" })),
                )
            })?,
            None => rx.await,
        };
        reply.unwrap_or_else(|_| Err(disconnected()))
    }

    /// Hands a response to the request that waits for it. Unknown ids are dropped.
    pub fn settle(&self, resp: RpcResponse) {
        let Some(id) = resp.id.as_ref().and_then(|id| match id {
            RpcId::Num(n) => n.as_u64(),
            RpcId::Str(_) => None,
        }) else {
            return;
        };
        let Some(waiter) = lock(&self.inner.pending).remove(&id) else {
            return;
        };
        let outcome = match resp.error {
            Some(err) => Err(err),
            None => Ok(resp.result.unwrap_or(Value::Null)),
        };
        // The caller may have stopped waiting. Then nobody needs the answer.
        let _ = waiter.send(outcome);
    }

    /// Fails every request that still waits. Its client can no longer answer.
    pub fn fail_pending(&self) {
        lock(&self.inner.pending).clear();
    }

    /// Stops all output. The writer task ends once it wrote what is queued.
    pub fn close(&self) {
        self.fail_pending();
        lock(&self.inner.out).take();
    }
}
