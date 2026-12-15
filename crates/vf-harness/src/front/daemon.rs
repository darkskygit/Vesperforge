//! Local forwarding to the kernel owned by serve.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, ErrorKind};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::json;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::net::{UnixListener, UnixStream};
use tokio_util::sync::CancellationToken;

use crate::kernel::{
    SessionKernel,
    db::WRITE_LOCK_PROTOCOL,
    lock::{FileLock, try_lock_file},
};

use super::{acp, cli};

const SOCKET: &str = "daemon.sock";
const HELLO_LIMIT: usize = 512 * 1024;
const FRAME_LIMIT: usize = 32 * 1024 * 1024;

#[derive(Clone, Default, Deserialize, Serialize)]
pub struct InstanceOptions {
    pub explicit_base_url: Option<String>,
    pub explicit_protocol: Option<String>,
    pub explicit_models: Option<Vec<String>>,
    pub explicit_mcp_config: Option<PathBuf>,
    pub explicit_no_memory: Option<bool>,
}

impl InstanceOptions {
    fn mismatch(&self, active: &Self) -> Option<&'static str> {
        [
            (
                self.explicit_base_url
                    .as_ref()
                    .is_some_and(|v| Some(v) != active.explicit_base_url.as_ref()),
                "--base-url",
            ),
            (
                self.explicit_protocol
                    .as_ref()
                    .is_some_and(|v| Some(v) != active.explicit_protocol.as_ref()),
                "--protocol",
            ),
            (
                self.explicit_models
                    .as_ref()
                    .is_some_and(|v| Some(v) != active.explicit_models.as_ref()),
                "--model",
            ),
            (
                self.explicit_mcp_config
                    .as_ref()
                    .is_some_and(|v| Some(v) != active.explicit_mcp_config.as_ref()),
                "--mcp-config",
            ),
            (
                self.explicit_no_memory
                    .is_some_and(|v| Some(v) != active.explicit_no_memory),
                "--no-memory",
            ),
        ]
        .into_iter()
        .find_map(|(differs, flag)| differs.then_some(flag))
    }
}

#[derive(Clone, Copy, Deserialize, Serialize)]
pub enum Mode {
    Acp,
    Run,
}

#[derive(Deserialize, Serialize)]
struct DaemonHello {
    write_lock_protocol: i64,
    #[serde(flatten)]
    explicit: InstanceOptions,
    caller_env: BTreeMap<String, String>,
    mode: Mode,
}

#[derive(Deserialize, Serialize)]
enum HandshakeAck {
    Accepted,
    Mismatch { flag: String },
}

#[derive(Deserialize, Serialize)]
struct RunRequest {
    args: cli::RunArgs,
    cwd: PathBuf,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "t", rename_all = "lowercase")]
enum RunFrame {
    Out { d: String },
    Err { d: String },
    Exit { code: u8 },
    Cancel { code: u8 },
}

pub struct Daemon {
    listener: UnixListener,
    path: PathBuf,
    _lock: FileLock,
}

impl Daemon {
    pub fn bind(data_dir: &Path) -> io::Result<Self> {
        let locks = data_dir.join("locks");
        let lock = try_lock_file(&locks.join("daemon.lock"), false)?.ok_or_else(|| {
            io::Error::new(
                ErrorKind::AddrInUse,
                "a serve daemon already uses this data directory",
            )
        })?;
        let path = locks.join(SOCKET);
        unlink(&path)?;
        // The directory keeps the socket private while bind and chmod are in progress.
        let staging = locks.join(".d");
        match fs::DirBuilder::new().mode(0o700).create(&staging) {
            Ok(()) => (),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                fs::remove_dir_all(&staging)?;
                fs::DirBuilder::new().mode(0o700).create(&staging)?;
            }
            Err(err) => return Err(err),
        }
        let temp = staging.join(format!("{SOCKET}.{}.tmp", std::process::id()));
        let bound = (|| {
            let listener = UnixListener::bind(&temp)?;
            fs::set_permissions(&temp, fs::Permissions::from_mode(0o600))?;
            fs::rename(&temp, &path)?;
            Ok(Self {
                listener,
                path,
                _lock: lock,
            })
        })();
        let _ = fs::remove_dir_all(staging);
        bound
    }

    pub async fn accept(
        self,
        kernel: SessionKernel,
        active: InstanceOptions,
        stop: CancellationToken,
    ) {
        let active = Arc::new(active);
        let mut connections = tokio::task::JoinSet::new();
        loop {
            tokio::select! {
                () = stop.cancelled() => break,
                _ = connections.join_next(), if !connections.is_empty() => (),
                socket = self.listener.accept() => match socket {
                    Ok((stream, _)) => {
                        let (kernel, active, stop) = (kernel.clone(), active.clone(), stop.clone());
                        connections.spawn(async move {
                            if let Err(err) = connection(stream, kernel, &active, stop).await
                                && !matches!(err.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset | ErrorKind::UnexpectedEof)
                            {
                                eprintln!("vesperforge-harness serve: daemon connection: {err}");
                            }
                        });
                    }
                    Err(err) => {
                        eprintln!("vesperforge-harness serve: daemon accept: {err}");
                        break;
                    }
                }
            }
        }
        drop(self);
        while connections.join_next().await.is_some() {}
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        if let Err(err) = unlink(&self.path) {
            eprintln!("vesperforge-harness serve: remove daemon socket: {err}");
        }
    }
}

fn unlink(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

async fn read<T: DeserializeOwned>(
    reader: &mut (impl AsyncBufRead + Unpin),
    limit: usize,
) -> io::Result<T> {
    let mut data = Vec::new();
    reader
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut data)
        .await?;
    if data.len() > limit {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "daemon frame exceeds its limit",
        ));
    }
    if data.last() != Some(&b'\n') {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "daemon frame ended early",
        ));
    }
    serde_json::from_slice(&data).map_err(|err| {
        io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "invalid daemon frame at line {} column {}",
                err.line(),
                err.column()
            ),
        )
    })
}

fn encode(frame: &impl Serialize) -> io::Result<Vec<u8>> {
    let mut data = serde_json::to_vec(frame)?;
    data.push(b'\n');
    Ok(data)
}

async fn send(writer: &mut (impl AsyncWrite + Unpin), frame: &impl Serialize) -> io::Result<()> {
    writer.write_all(&encode(frame)?).await
}

fn check_peer(stream: &UnixStream, uid: u32) -> io::Result<()> {
    if stream.peer_cred()?.uid() == uid {
        Ok(())
    } else {
        Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "daemon peer UID differs",
        ))
    }
}

async fn connection(
    stream: UnixStream,
    kernel: SessionKernel,
    active: &InstanceOptions,
    stop: CancellationToken,
) -> io::Result<()> {
    check_peer(&stream, unsafe { libc::geteuid() })?;
    let (input, mut output) = stream.into_split();
    let mut input = BufReader::new(input);
    let mut hello: DaemonHello = tokio::select! {
        () = stop.cancelled() => return Ok(()),
        hello = read(&mut input, HELLO_LIMIT) => hello?,
    };
    let mismatch = if hello.write_lock_protocol != WRITE_LOCK_PROTOCOL {
        Some("write lock protocol")
    } else {
        hello.explicit.mismatch(active)
    };
    if let Some(flag) = mismatch {
        return send(&mut output, &HandshakeAck::Mismatch { flag: flag.into() }).await;
    }
    hello
        .caller_env
        .retain(|k, v| !k.is_empty() && !k.contains(['=', '\0']) && !v.contains('\0'));
    let caller_env = Some(Arc::new(hello.caller_env));
    send(&mut output, &HandshakeAck::Accepted).await?;
    match hello.mode {
        Mode::Acp => acp::serve_forwarded(kernel, input, output, caller_env).await,
        Mode::Run => {
            let request: RunRequest = tokio::select! {
                () = stop.cancelled() => return Ok(()),
                request = read(&mut input, FRAME_LIMIT) => request?,
            };
            if !request.cwd.is_absolute()
                || request
                    .args
                    .workspace
                    .as_ref()
                    .is_some_and(|p| !p.is_absolute())
            {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    "daemon workspace must be absolute",
                ));
            }
            let cancel = async {
                match read(&mut input, HELLO_LIMIT).await {
                    Ok(RunFrame::Cancel {
                        code: code @ (130 | 143),
                    }) => code,
                    _ => 1,
                }
            };
            let code = cli::run_to(
                kernel,
                request.args,
                FrameOutput(&mut output),
                cancel,
                Some(request.cwd),
                caller_env,
            )
            .await;
            send(&mut output, &RunFrame::Exit { code }).await
        }
    }
}

struct FrameOutput<'a, W>(&'a mut W);

impl<W: AsyncWrite + Unpin> cli::RunOutput for FrameOutput<'_, W> {
    async fn write(&mut self, to_err: bool, text: &str) {
        let d = text.to_owned();
        let frame = if to_err {
            RunFrame::Err { d }
        } else {
            RunFrame::Out { d }
        };
        let _ = send(self.0, &frame).await;
    }
}

pub async fn connect(
    data_dir: &Path,
    explicit: InstanceOptions,
    mode: Mode,
) -> io::Result<Option<BufReader<UnixStream>>> {
    let mut stream = match UnixStream::connect(data_dir.join("locks").join(SOCKET)).await {
        Ok(stream) => stream,
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::NotFound | ErrorKind::ConnectionRefused
            ) =>
        {
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    check_peer(&stream, unsafe { libc::geteuid() })?;
    let caller_env = std::env::vars_os()
        .map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
        .collect::<Option<_>>();
    let Some(caller_env) = caller_env else {
        eprintln!(
            "vesperforge-harness: running in-process because the caller environment is not UTF-8"
        );
        return Ok(None);
    };
    let hello = DaemonHello {
        write_lock_protocol: WRITE_LOCK_PROTOCOL,
        explicit,
        caller_env,
        mode,
    };
    let payload = encode(&hello)?;
    if payload.len() > HELLO_LIMIT {
        eprintln!(
            "vesperforge-harness: running in-process because the daemon hello exceeds 512 KiB"
        );
        return Ok(None);
    }
    stream.write_all(&payload).await?;
    let mut stream = BufReader::new(stream);
    match read(&mut stream, HELLO_LIMIT).await? {
        HandshakeAck::Accepted => Ok(Some(stream)),
        HandshakeAck::Mismatch { flag } => {
            eprintln!(
                "vesperforge-harness: running in-process because {flag} differs from the active serve daemon"
            );
            Ok(None)
        }
    }
}

pub async fn run(
    mut stream: BufReader<UnixStream>,
    mut args: cli::RunArgs,
    shutdown: impl Future<Output = u8>,
) -> u8 {
    let cwd = match std::env::current_dir() {
        Ok(cwd) => cwd,
        Err(err) => {
            eprintln!("vesperforge-harness run: current directory: {err}");
            return 2;
        }
    };
    if let Some(workspace) = &mut args.workspace
        && !workspace.is_absolute()
    {
        *workspace = cwd.join(&workspace);
    }
    let as_json = args.json;
    let request = RunRequest { args, cwd };
    let mut out = tokio::io::stdout();
    let mut err = tokio::io::stderr();
    let result = async {
        send(stream.get_mut(), &request).await?;
        let (input, mut output) = tokio::io::split(stream);
        let mut input = BufReader::new(input);
        let receive = async {
            let mut finished = None;
            loop {
                match read(&mut input, FRAME_LIMIT).await? {
                    RunFrame::Out { d } if as_json && d.contains("\"type\":\"run_finished\"") => {
                        finished = Some(d)
                    }
                    RunFrame::Out { d } => {
                        out.write_all(d.as_bytes()).await?;
                        out.flush().await?;
                    }
                    RunFrame::Err { d } => {
                        err.write_all(d.as_bytes()).await?;
                        err.flush().await?;
                    }
                    RunFrame::Exit { code } => {
                        if let Some(line) = finished {
                            out.write_all(line.as_bytes()).await?;
                            out.flush().await?;
                        }
                        return Ok::<_, io::Error>(code);
                    }
                    RunFrame::Cancel { .. } => {
                        return Err(io::Error::other("unexpected daemon frame"));
                    }
                }
            }
        };
        tokio::pin!(receive);
        tokio::select! {
            result = &mut receive => result,
            code = shutdown => {
                let _ = send(&mut output, &RunFrame::Cancel { code }).await;
                receive.await
            }
        }
    }
    .await;
    match result {
        Ok(code) => code,
        Err(_) => {
            let message = "the serve daemon disconnected before the run finished";
            if as_json {
                let line = json!({"type":"run_finished", "status":"failed", "exit_code":1,
                    "error":{"code":"daemon_disconnected", "message":message}});
                let _ = out.write_all(format!("{line}\n").as_bytes()).await;
                let _ = out.flush().await;
            } else {
                eprintln!("vesperforge-harness run: {message}");
            }
            1
        }
    }
}

pub async fn bridge_acp(
    stream: BufReader<UnixStream>,
    mut input: impl AsyncRead + Unpin,
    mut output: impl AsyncWrite + Unpin,
    shutdown: impl Future<Output = u8>,
) -> io::Result<()> {
    let (mut from_daemon, mut to_daemon) = tokio::io::split(stream);
    let input = async {
        tokio::select! {
            result = tokio::io::copy(&mut input, &mut to_daemon) => { result?; },
            _ = shutdown => (),
        }
        to_daemon.shutdown().await
    };
    let output = async {
        tokio::io::copy(&mut from_daemon, &mut output).await?;
        output.flush().await
    };
    tokio::pin!(output);
    tokio::select! {
        result = &mut output => result,
        result = input => {
            result?;
            output.await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn socket_credentials_reject_a_different_uid() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("p.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let ((server, _), client) =
            tokio::try_join!(listener.accept(), UnixStream::connect(&sock)).unwrap();
        let uid = unsafe { libc::geteuid() };
        for peer in [&server, &client] {
            check_peer(peer, uid).unwrap();
            assert_eq!(
                check_peer(peer, uid ^ 1).unwrap_err().kind(),
                ErrorKind::PermissionDenied
            );
        }
    }
}
