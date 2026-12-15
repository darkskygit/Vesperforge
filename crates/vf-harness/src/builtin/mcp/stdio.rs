use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{ChildStderr, ChildStdout, Command};
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot, watch};

use crate::jsonrpc_stdio::{FrameReadError, InboundFrame, OversizePolicy, encode_jsonl, read_jsonl_frame};

use super::*;
use crate::builtin::tools::{CREDENTIAL_ENV, PROCESS_GROUP_GRACE, ProcessGroup};

#[derive(Deserialize)]
pub(super) struct Config {
    command: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default, deserialize_with = "secret_env")]
    env: BTreeMap<String, Secret>,
    cwd: Option<PathBuf>,
}

fn secret_env<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<String, Secret>, D::Error> {
    Ok(BTreeMap::<String, String>::deserialize(d)?
        .into_iter()
        .map(|(key, value)| (key, Secret::new(value)))
        .collect())
}

impl Config {
    fn spawn(&self) -> McpResult<tokio::process::Child> {
        let mut command = Command::new(&self.command);
        command
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        if let Some(cwd) = &self.cwd {
            command.current_dir(crate::kernel::home::expand_tilde(cwd)?);
        }
        for name in CREDENTIAL_ENV {
            command.env_remove(name);
        }
        command.envs(self.env.iter().map(|(key, value)| (key, value.expose())));
        command
            .spawn()
            .map_err(|err| format!("could not start MCP process ({})", err.kind()).into())
    }

    fn secrets(&self) -> Vec<Cow<'_, str>> {
        let credentials = self.env.iter().filter(|(name, value)| is_credential(name, value.expose()));
        escaped_secrets(credentials.map(|(_, value)| Cow::Borrowed(value.expose())).collect())
    }
}

pub(super) struct StdioClient {
    config: Arc<Config>,
    owner: watch::Receiver<()>,
    connection: AsyncMutex<Option<(Arc<Pipe>, bool)>>,
}

impl StdioClient {
    pub(super) fn new(config: Config, owner: watch::Receiver<()>) -> Self {
        Self {
            config: Arc::new(config),
            owner,
            connection: AsyncMutex::new(None),
        }
    }

    pub(super) fn secrets(&self) -> Vec<Cow<'_, str>> {
        self.config.secrets()
    }

    async fn connect(&self) -> McpResult<Arc<Pipe>> {
        let mut connection = self.connection.lock().await;
        if self.owner.has_changed().is_err() {
            return Err("MCP host closed".into());
        }
        if let Some((pipe, true)) = connection.as_ref()
            && !pipe.output.is_closed()
        {
            return Ok(pipe.clone());
        }
        if let Some((old, _)) = connection.as_ref() {
            old.close().await;
        }
        let pipe = Arc::new(Pipe::spawn(self.config.clone(), self.owner.clone())?);
        *connection = Some((pipe.clone(), false));
        let initialized = tokio::time::timeout(config::STDIO_DISCOVERY, async {
            let result = pipe.request("initialize", initialize_params(), &self.config).await?;
            protocol_version(&result, &HeaderMap::new())?;
            pipe.send(json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}))
                .await
        })
        .await
        .unwrap_or_else(|_| Err("MCP initialize timed out".into()));
        if let Err(err) = initialized {
            connection.take();
            pipe.close().await;
            return Err(err);
        }
        *connection = Some((pipe.clone(), true));
        Ok(pipe)
    }

    pub(super) async fn request(&self, method: &'static str, params: Value) -> McpResult<Value> {
        let pipe = self.connect().await?;
        tokio::time::timeout(TOOL_CALL_TIMEOUT, pipe.request(method, params, &self.config))
            .await
            .map_err(|_| "MCP request timed out")?
    }

    pub(super) async fn shutdown(&self) {
        if let Some((pipe, _)) = self.connection.lock().await.take() {
            pipe.close().await;
        }
    }
}

type Waiters = Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>;
const CLOSED: &str = "MCP process closed before the response";

struct Pipe {
    output: mpsc::Sender<Value>,
    pending: Waiters,
    next_id: AtomicU64,
    stop: watch::Sender<()>,
    stderr: watch::Receiver<String>,
}

impl Pipe {
    fn spawn(config: Arc<Config>, mut owner: watch::Receiver<()>) -> McpResult<Self> {
        let mut child = config.spawn()?;
        let mut group = ProcessGroup(child.id());
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let (output, mut outgoing) = mpsc::channel::<Value>(64);
        let pending = Waiters::default();
        let waiters = pending.clone();
        let replies = output.downgrade();
        let (stop, mut closing) = watch::channel(());
        let (tail, stderr_tail_rx) = watch::channel(String::new());
        tokio::spawn(async move {
            let diagnostics = tokio::spawn(async move {
                tail.send_replace(stderr_tail(stderr, &config).await);
            });
            let (mut exited, requested_close) = {
                let write = async move {
                    while let Some(message) = outgoing.recv().await {
                        let bytes = encode_jsonl(&message)?;
                        stdin.write_all(&bytes).await?;
                    }
                    Ok::<_, io::Error>(())
                };
                tokio::select! {
                    biased;
                    _ = closing.changed() => (false, true),
                    _ = owner.changed() => (false, true),
                    _ = read(stdout, &replies, &waiters) => (false, false),
                    _ = write => (false, false),
                    result = child.wait() => (result.is_ok(), false),
                }
            };
            waiters.lock().unwrap_or_else(PoisonError::into_inner).clear();
            if requested_close {
                // Closing stdin lets the server reap its children before we signal the group.
                exited = tokio::time::timeout(PROCESS_GROUP_GRACE, child.wait())
                    .await
                    .is_ok_and(|result| result.is_ok());
            }
            if exited {
                // The child's group ID is no longer owned once wait reaps it.
                group.0.take();
            } else {
                group.terminate(&mut child).await;
            }
            // The child may have passed stderr to a process outside its group.
            if !diagnostics.is_finished() {
                diagnostics.abort();
            }
            let _ = diagnostics.await;
        });
        Ok(Self {
            output,
            pending,
            next_id: AtomicU64::new(1),
            stop,
            stderr: stderr_tail_rx,
        })
    }

    async fn send(&self, value: Value) -> McpResult<()> {
        self.output.send(value).await.map_err(|_| self.closed_error())
    }

    async fn request(&self, method: &str, params: Value, config: &Config) -> McpResult<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id, tx);
        let pending = Pending { pipe: self, id };
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
            .await?;
        let message = rx.await.map_err(|_| self.closed_error())?;
        drop(pending);
        rpc_result(message, id, &|error| {
            let code = error["code"].as_i64().unwrap_or_default();
            let text = error["message"].as_str().unwrap_or_default();
            let safe = redact(text, &config.secrets());
            let message: String = safe.chars().filter(|c| !c.is_control()).take(MAX_ERROR_CHARS).collect();
            format!("MCP JSON-RPC error {code}: {message}").into()
        })
        .ok_or("unexpected JSON-RPC response id")?
    }

    fn closed_error(&self) -> Cow<'static, str> {
        let tail = self.stderr.borrow();
        let last = tail.trim().lines().next_back().unwrap_or_default();
        if last.is_empty() || last.chars().any(char::is_control) {
            return CLOSED.into();
        }
        let text: String = last.chars().take(MAX_ERROR_CHARS).collect();
        format!("{CLOSED}: {text}").into()
    }

    async fn close(&self) {
        let _ = self.stop.send(());
        self.stop.closed().await;
    }
}

struct Pending<'a> {
    pipe: &'a Pipe,
    id: u64,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if self
            .pipe
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.id)
            .is_some()
        {
            let _ = self
                .pipe
                .output
                .try_send(json!({"jsonrpc":"2.0","method":"notifications/cancelled",
                "params":{"requestId":self.id}}));
        }
    }
}

async fn read(stdout: ChildStdout, replies: &mpsc::WeakSender<Value>, waiters: &Waiters) -> io::Result<()> {
    let mut reader = BufReader::new(stdout);
    let mut buffer = Vec::new();
    loop {
        let InboundFrame::Line(line) = (match read_jsonl_frame(
            &mut reader, &mut buffer, MAX_FRAME_BYTES + 1, OversizePolicy::Disconnect,
        ).await {
            Ok(frame) => frame,
            Err(FrameReadError::Eof) => return Ok(()),
            Err(FrameReadError::Io(err)) => return Err(err),
            Err(FrameReadError::Oversize) => return Err(io::ErrorKind::InvalidData.into()),
        }) else { unreachable!("strict frame reader") };
        if line.last() != Some(&b'\n') {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let message: Value = serde_json::from_slice(&line)?;
        if let Some(id) = message.get("id") {
            if message.get("method").is_some() {
                if let Some(output) = replies.upgrade() {
                    output
                        .try_send(json!({"jsonrpc":"2.0","id":id,"error":{
                            "code":-32601,"message":"method not found"
                        }}))
                        .map_err(|_| io::ErrorKind::BrokenPipe)?;
                }
            } else if let Some(id) = id.as_u64()
                && let Some(waiter) = waiters.lock().unwrap_or_else(PoisonError::into_inner).remove(&id)
            {
                let _ = waiter.send(message);
            }
        }
    }
}

async fn stderr_tail(mut stderr: ChildStderr, config: &Config) -> String {
    const TAIL: usize = 4096;
    let mut bytes = [0; TAIL];
    let mut raw = Vec::new();
    let mut clipped = false;
    while let Ok(n @ 1..) = stderr.read(&mut bytes).await {
        raw.extend_from_slice(&bytes[..n]);
        let excess = raw.len().saturating_sub(TAIL);
        clipped |= excess != 0;
        raw.drain(..excess);
    }
    // Discard a partial first line so a cut through a credential cannot expose its suffix.
    let start = if clipped {
        raw.iter().position(|b| *b == b'\n').map_or(raw.len(), |i| i + 1)
    } else {
        0
    };
    let text = String::from_utf8_lossy(&raw[start..]);
    let safe = redact(&text, &config.secrets());
    let start = safe.ceil_char_boundary(safe.len().saturating_sub(TAIL));
    safe[start..].to_owned()
}
