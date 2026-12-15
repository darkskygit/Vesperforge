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
use tokio::io::{AsyncBufRead, AsyncWrite, AsyncWriteExt};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot, watch};
use vf_harness_proto::ext::{RpcError, RpcId, RpcRequest, RpcResponse};

use crate::jsonrpc_stdio::{
    FrameReadError, InboundFrame, OversizePolicy, encode_jsonl, read_jsonl_frame,
};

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

const MAX_QUEUED_FRAMES: usize = 512;
const MAX_QUEUED_BYTES: usize = 32 * 1024 * 1024;
const OUTBOX_STALL_TIMEOUT: Duration = Duration::from_secs(30);

pub(super) enum Payload {
    Line(Vec<u8>),
    Chunks(mpsc::Receiver<Vec<u8>>),
}

type QueuedFrame = (Payload, FrameCharge);
type QueuedFrames = (mpsc::Receiver<QueuedFrame>, watch::Receiver<QueueLoad>);

#[derive(Default)]
pub(super) struct QueueLoad {
    frames: usize,
    bytes: usize,
    blocked: usize,
}

impl QueueLoad {
    fn full(&self) -> bool {
        self.frames >= MAX_QUEUED_FRAMES || self.bytes >= MAX_QUEUED_BYTES || self.blocked > 0
    }
}

pub(super) struct FrameCharge {
    bytes: OwnedSemaphorePermit,
    load: watch::Sender<QueueLoad>,
}

impl Drop for FrameCharge {
    fn drop(&mut self) {
        self.load.send_modify(|load| {
            load.frames -= 1;
            load.bytes -= self.bytes.num_permits();
        });
    }
}

#[derive(Clone)]
struct BoundedOutbox {
    frames: mpsc::Sender<QueuedFrame>,
    bytes: Arc<Semaphore>,
    pressure: watch::Sender<QueueLoad>,
}

struct Blocked<'a>(&'a watch::Sender<QueueLoad>);

impl Drop for Blocked<'_> {
    fn drop(&mut self) {
        self.0.send_modify(|count| count.blocked -= 1);
    }
}

impl BoundedOutbox {
    fn try_send(&self, line: Vec<u8>) -> Result<(), Vec<u8>> {
        if line.len() > MAX_QUEUED_BYTES {
            return Err(line);
        }
        let Ok(frame) = self.frames.try_reserve() else {
            return Err(line);
        };
        let Ok(bytes) = self.bytes.clone().try_acquire_many_owned(line.len() as u32) else {
            return Err(line);
        };
        frame.send((Payload::Line(line), self.charge(bytes)));
        Ok(())
    }

    fn charge(&self, bytes: OwnedSemaphorePermit) -> FrameCharge {
        self.pressure.send_modify(|load| {
            load.frames += 1;
            load.bytes += bytes.num_permits();
        });
        FrameCharge {
            bytes,
            load: self.pressure.clone(),
        }
    }

    fn blocked(&self) -> Blocked<'_> {
        self.pressure.send_modify(|count| count.blocked += 1);
        Blocked(&self.pressure)
    }

    async fn enqueue(&self, payload: Payload, size: usize) -> bool {
        let _blocked = self.blocked();
        let bytes = tokio::select! {
            result = self.bytes.clone().acquire_many_owned(size as u32) => {
                let Ok(bytes) = result else { return false };
                bytes
            }
            _ = self.frames.closed() => return false,
        };
        let Ok(frame) = self.frames.reserve().await else {
            return false;
        };
        frame.send((payload, self.charge(bytes)));
        true
    }

    async fn send(&self, line: Vec<u8>) -> bool {
        if line.len() <= MAX_QUEUED_BYTES {
            return match self.try_send(line) {
                Ok(()) => true,
                Err(line) => {
                    let size = line.len();
                    self.enqueue(Payload::Line(line), size).await
                }
            };
        }

        // Once a large frame starts, dropping its caller must not interrupt the line.
        let out = self.clone();
        tokio::spawn(async move { out.send_large(line).await })
            .await
            .unwrap_or(false)
    }

    async fn send_large(&self, line: Vec<u8>) -> bool {
        // Keep a single position and reserve the byte budget while streaming a large frame.
        let (chunks, input) = mpsc::channel(1);
        if !self.enqueue(Payload::Chunks(input), MAX_QUEUED_BYTES).await {
            return false;
        }
        for part in line.chunks(64 * 1024) {
            if let Err(err) = chunks.try_send(part.to_vec()) {
                let _blocked = self.blocked();
                if chunks.send(err.into_inner()).await.is_err() {
                    return false;
                }
            }
        }
        true
    }
}

/// Waits 30 seconds only while the outbox is full and the write makes no progress.
async fn write_step<T>(
    step: impl Future<Output = std::io::Result<T>>,
    pressure: &mut watch::Receiver<QueueLoad>,
) -> std::io::Result<T> {
    tokio::pin!(step);
    loop {
        let waiting = tokio::select! {
            biased;
            result = &mut step => return result,
            waiting = pressure.wait_for(QueueLoad::full) => waiting.is_ok(),
        };
        if !waiting {
            return step.await;
        }
        let stalled = tokio::time::timeout(OUTBOX_STALL_TIMEOUT, async {
            tokio::select! {
                biased;
                result = &mut step => Some(result),
                _ = pressure.wait_for(|load| !load.full()) => None,
            }
        })
        .await
        .map_err(|_| super::outbox_stalled())?;
        if let Some(result) = stalled {
            return result;
        }
    }
}

async fn write_bytes(
    out: &mut (impl AsyncWrite + Unpin),
    mut remaining: &[u8],
    pressure: &mut watch::Receiver<QueueLoad>,
) -> std::io::Result<()> {
    while !remaining.is_empty() {
        let count = write_step(out.write(remaining), pressure).await?;
        if count == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        remaining = &remaining[count..];
    }
    Ok(())
}

pub async fn write_frames<W: AsyncWrite + Unpin>(
    (mut frames, mut pressure): QueuedFrames,
    mut out: W,
) -> std::io::Result<()> {
    while let Some((payload, _bytes)) = frames.recv().await {
        match payload {
            Payload::Line(line) => write_bytes(&mut out, &line, &mut pressure).await?,
            Payload::Chunks(mut chunks) => {
                while let Some(part) = chunks.recv().await {
                    write_bytes(&mut out, &part, &mut pressure).await?;
                }
            }
        }
        write_step(out.flush(), &mut pressure).await?;
    }
    out.shutdown().await
}

type Waiter = oneshot::Sender<Result<Value, RpcError>>;

struct PeerInner {
    out: Mutex<Option<BoundedOutbox>>,
    detached: Mutex<Option<oneshot::Receiver<()>>>,
    next_id: AtomicU64,
    pending: Mutex<HashMap<u64, Waiter>>,
}

/// The connected client: the only way to put a frame on the output.
#[derive(Clone)]
pub struct Peer {
    inner: Arc<PeerInner>,
}

fn outbox() -> (BoundedOutbox, QueuedFrames) {
    let (frames, rx) = mpsc::channel(MAX_QUEUED_FRAMES);
    let (pressure, watching) = watch::channel(QueueLoad::default());
    (
        BoundedOutbox {
            frames,
            pressure,
            bytes: Arc::new(Semaphore::new(MAX_QUEUED_BYTES)),
        },
        (rx, watching),
    )
}

/// Forwards complete lines from the trusted local daemon through the same outbox.
pub(in crate::front) async fn relay(
    mut input: impl AsyncBufRead + Unpin,
    output: impl AsyncWrite + Unpin,
) -> std::io::Result<()> {
    let (out, frames) = outbox();
    let read = async move {
        let mut buffer = Vec::new();
        loop {
            match read_jsonl_frame(
                &mut input,
                &mut buffer,
                usize::MAX,
                OversizePolicy::Disconnect,
            )
            .await
            {
                Ok(InboundFrame::Line(line)) => {
                    if !out.send(line).await {
                        return Ok(());
                    }
                }
                Ok(InboundFrame::Oversize) => unreachable!(),
                Err(FrameReadError::Eof) => return Ok(()),
                Err(FrameReadError::Io(err)) => return Err(err),
                Err(FrameReadError::Oversize) => unreachable!(),
            }
        }
    };
    tokio::try_join!(read, write_frames(frames, output)).map(|_| ())
}

/// A peer and the frames its writer task must drain.
pub fn channel() -> (Peer, QueuedFrames) {
    let (tx, frames) = outbox();
    let peer = Peer {
        inner: Arc::new(PeerInner {
            out: Mutex::new(Some(tx)),
            detached: Mutex::new(None),
            next_id: AtomicU64::new(1),
            pending: Mutex::new(HashMap::new()),
        }),
    };
    (peer, frames)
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
    fn encode(frame: &impl Serialize) -> Option<Vec<u8>> {
        match encode_jsonl(frame) {
            Ok(line) => Some(line),
            Err(err) => {
                eprintln!("vesperforge-harness acp: could not encode a frame: {err}");
                None
            }
        }
    }

    async fn send(&self, frame: &impl Serialize) -> bool {
        let Some(line) = Self::encode(frame) else {
            return false;
        };
        let out = lock(&self.inner.out).clone();
        let Some(out) = out else { return false };
        out.send(line).await
    }

    pub async fn notify(&self, method: &str, params: Value) {
        self.send(&RpcRequest::notification(method, params)).await;
    }

    /// Queues the initialize response before another request can take effect.
    pub fn initialize_reply(&self, resp: RpcResponse) -> Option<impl Future<Output = ()> + use<>> {
        let line = Self::encode(&resp)?;
        let out = lock(&self.inner.out).clone()?;
        let line = out.try_send(line).err()?;
        Some(async move {
            out.send(line).await;
        })
    }

    pub async fn respond(&self, resp: RpcResponse) {
        self.send(&resp).await;
    }

    /// Enqueues cleanup from a destructor. If it has to wait, keep cleanup requests ordered.
    pub fn request_detached(&self, method: &str, params: Value) {
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        let Some(line) = Self::encode(&RpcRequest::new(RpcId::Num(id.into()), method, params))
        else {
            return;
        };
        let Some(out) = lock(&self.inner.out).clone() else {
            return;
        };
        let mut tail = lock(&self.inner.detached);
        let previous = tail.take().and_then(|mut pending| {
            matches!(pending.try_recv(), Err(oneshot::error::TryRecvError::Empty))
                .then_some(pending)
        });
        let line = if previous.is_none() {
            match out.try_send(line) {
                Ok(()) => return,
                Err(line) => line,
            }
        } else {
            line
        };
        let (done, waiting) = oneshot::channel();
        *tail = Some(waiting);
        tokio::spawn(async move {
            if let Some(previous) = previous {
                let _ = previous.await;
            }
            out.send(line).await;
            let _ = done.send(());
        });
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
        if !self
            .send(&RpcRequest::new(RpcId::Num(id.into()), method, params))
            .await
        {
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

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    #[tokio::test(start_paused = true)]
    async fn a_frame_larger_than_the_byte_budget_keeps_its_place_on_the_wire() {
        let (peer, frames) = channel();
        let outbox = lock(&peer.inner.out).clone().unwrap();
        let (writer, mut reader) = tokio::io::duplex(64 * 1024);
        let writing = tokio::spawn(write_frames(frames, writer));
        let len = MAX_QUEUED_BYTES + 10;
        let send = async move {
            let mut line = vec![b'x'; len];
            line[len - 1] = b'\n';
            assert!(outbox.send(line).await);
            assert!(outbox.send(b"next\n".to_vec()).await);
            peer.close();
        };
        let receive = async {
            let mut all = Vec::new();
            reader.read_to_end(&mut all).await.unwrap();
            assert!(all[..len - 1].iter().all(|byte| *byte == b'x'));
            assert_eq!(&all[len - 1..], b"\nnext\n");
        };
        tokio::join!(send, receive);
        writing.await.unwrap().unwrap();
    }
}
