//! Local forwarding to the kernel owned by serve.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, ErrorKind, Write};
use std::net::SocketAddr;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::net::{UnixListener, UnixStream};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::builtin::tools::CREDENTIAL_ENV;
use crate::kernel::{
    SessionKernel,
    db::WRITE_LOCK_PROTOCOL,
    lock::{FileLock, try_lock_file},
};

use super::{acp, cli};

const SOCKET: &str = "daemon.sock";
const SOCKET_POINTER: &str = "daemon.sock.path";
const SERVE_INFO: &str = "serve.json";
const HELLO_LIMIT: usize = 512 * 1024;
const FRAME_LIMIT: usize = 32 * 1024 * 1024;

#[derive(Clone, Default, Deserialize, Serialize)]
pub struct InstanceOptions {
    pub explicit_base_url: Option<String>,
    pub explicit_protocol: Option<String>,
    pub explicit_models: Option<Vec<String>>,
    pub explicit_mcp_config: Option<PathBuf>,
    pub explicit_no_memory: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_fingerprint: Option<String>,
}

impl InstanceOptions {
    pub fn api_key_fingerprint() -> Option<String> {
        let key = std::env::var("VF_HARNESS_API_KEY").ok()?;
        if key.is_empty() {
            return None;
        }
        let mut hash = Sha256::new();
        hash.update(b"vf-api-key-v1:");
        hash.update(key);
        Some(format!("{:x}", hash.finalize()))
    }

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
            (
                self.api_key_fingerprint
                    .as_ref()
                    .is_some_and(|v| Some(v) != active.api_key_fingerprint.as_ref()),
                "VF_HARNESS_API_KEY",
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

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
struct ServeInfo {
    pid: u32,
    listen_url: String,
    bind_addr: String,
    auth_required: bool,
    write_lock_protocol: i64,
}

pub struct Daemon {
    listener: UnixListener,
    locks_dir: PathBuf,
    path: PathBuf,
    pointer: Option<PathBuf>,
    serve_info_path: Option<PathBuf>,
    _fallback_dir: Option<SocketDir>,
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
        let pointer = locks.join(SOCKET_POINTER);
        unlink(&path)?;
        let staging = locks.join(".d");
        let temp = staging.join(format!("s.{}", std::process::id()));
        if !fits_sun_path(&path) || !fits_sun_path(&temp) {
            let dir = SocketDir::create()?;
            let path = dir.0.join("d.sock");
            let listener = bind_private(&dir.0.join("s.tmp"), &path)?;
            publish_socket_pointer(&locks, &pointer, &path)?;
            return Ok(Self {
                listener,
                locks_dir: locks,
                path,
                pointer: Some(pointer),
                serve_info_path: None,
                _fallback_dir: Some(dir),
                _lock: lock,
            });
        }

        unlink(&pointer)?;
        // The directory keeps the socket private while bind and chmod are in progress.
        match fs::DirBuilder::new().mode(0o700).create(&staging) {
            Ok(()) => (),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                fs::remove_dir_all(&staging)?;
                fs::DirBuilder::new().mode(0o700).create(&staging)?;
            }
            Err(err) => return Err(err),
        }
        let bound = bind_private(&temp, &path);
        let _ = fs::remove_dir_all(staging);
        Ok(Self {
            listener: bound?,
            locks_dir: locks,
            path,
            pointer: None,
            serve_info_path: None,
            _fallback_dir: None,
            _lock: lock,
        })
    }

    pub fn publish_http(&mut self, bound_addr: SocketAddr, auth_required: bool) -> io::Result<()> {
        let listen_url = normalize_listen_url(bound_addr);
        let info = ServeInfo {
            pid: std::process::id(),
            listen_url,
            bind_addr: bound_addr.to_string(),
            auth_required,
            write_lock_protocol: WRITE_LOCK_PROTOCOL,
        };
        let payload = serde_json::to_vec(&info)
            .map_err(|err| io::Error::new(ErrorKind::InvalidData, err))?;
        let target = self.locks_dir.join(SERVE_INFO);
        let temp = self
            .locks_dir
            .join(format!(".serve-{}.json", Uuid::new_v4().simple()));
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)?;
        let result = (|| {
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            file.write_all(&payload)?;
            fs::rename(&temp, &target)
        })();
        if result.is_err() {
            let _ = unlink(&temp);
            return result;
        }
        self.serve_info_path = Some(target);
        Ok(())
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
        if let Some(serve_info) = &self.serve_info_path
            && let Err(err) = unlink(serve_info)
        {
            eprintln!("vesperforge-harness serve: remove serve info: {err}");
        }
        if let Some(pointer) = &self.pointer
            && let Err(err) = unlink(pointer)
        {
            eprintln!("vesperforge-harness serve: remove daemon socket pointer: {err}");
        }
        if let Err(err) = unlink(&self.path) {
            eprintln!("vesperforge-harness serve: remove daemon socket: {err}");
        }
    }
}

fn normalize_listen_url(bound_addr: SocketAddr) -> String {
    if bound_addr.ip().is_unspecified() {
        match bound_addr {
            SocketAddr::V4(v4) => format!("http://127.0.0.1:{}", v4.port()),
            SocketAddr::V6(v6) => format!("http://[::1]:{}", v6.port()),
        }
    } else {
        format!("http://{bound_addr}")
    }
}

struct SocketDir(PathBuf);

impl SocketDir {
    fn create() -> io::Result<Self> {
        let path = Path::new("/tmp").join(format!("vf-d-{}", Uuid::new_v4().simple()));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        let dir = Self(path);
        fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o700))?;
        Ok(dir)
    }
}

impl Drop for SocketDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            eprintln!("vesperforge-harness serve: remove private socket directory: {err}");
        }
    }
}

fn publish_socket_pointer(locks: &Path, pointer: &Path, target: &Path) -> io::Result<()> {
    let temp = locks.join(format!(".socket-path-{}", Uuid::new_v4().simple()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)?;
    let result = (|| {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.write_all(target.as_os_str().as_bytes())?;
        fs::rename(&temp, pointer)
    })();
    if result.is_err() {
        let _ = unlink(&temp);
    }
    result
}

fn sun_path_limit() -> usize {
    // A zeroed sockaddr_un is valid. Leave a byte for the path terminator.
    let address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    address.sun_path.len() - 1
}

fn fits_sun_path(path: &Path) -> bool {
    path.as_os_str().as_encoded_bytes().len() <= sun_path_limit()
}

fn bind_private(temp: &Path, path: &Path) -> io::Result<UnixListener> {
    let listener = UnixListener::bind(temp)?;
    fs::set_permissions(temp, fs::Permissions::from_mode(0o600))?;
    fs::rename(temp, path)?;
    Ok(listener)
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
        Some("the harness version")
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

async fn connect_socket(data_dir: &Path) -> io::Result<Option<UnixStream>> {
    let locks = data_dir.join("locks");
    let native = locks.join(SOCKET);
    if fits_sun_path(&native) {
        match UnixStream::connect(&native).await {
            Ok(stream) => return Ok(Some(stream)),
            Err(err) if err.kind() == ErrorKind::ConnectionRefused => return Ok(None),
            Err(err) if err.kind() == ErrorKind::NotFound => (),
            Err(err) => return Err(err),
        }
    }

    let bytes = match fs::read(locks.join(SOCKET_POINTER)) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    let target = Path::new(OsStr::from_bytes(&bytes));
    let invalid_pointer =
        || io::Error::new(ErrorKind::PermissionDenied, "invalid daemon socket pointer");
    if !target.is_absolute() || !fits_sun_path(target) || bytes.contains(&0) {
        return Err(invalid_pointer());
    }
    let parent = target.parent().ok_or_else(invalid_pointer)?;
    let metadata = match fs::symlink_metadata(parent) {
        Ok(metadata) => metadata,
        // The daemon may have removed its private directory after we read the pointer.
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    if metadata.is_symlink()
        || !metadata.is_dir()
        || metadata.uid() != unsafe { libc::geteuid() }
        || metadata.mode() & 0o777 != 0o700
    {
        return Err(invalid_pointer());
    }

    match UnixStream::connect(target).await {
        Ok(stream) => Ok(Some(stream)),
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::NotFound | ErrorKind::ConnectionRefused
            ) =>
        {
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

pub async fn connect(
    data_dir: &Path,
    mut explicit: InstanceOptions,
    mode: Mode,
    local_flag: Option<&str>,
) -> io::Result<Option<BufReader<UnixStream>>> {
    let Some(mut stream) = connect_socket(data_dir).await? else {
        return Ok(None);
    };
    check_peer(&stream, unsafe { libc::geteuid() })?;
    if let Some(flag) = local_flag {
        eprintln!("vesperforge-harness: running in-process because {flag} applies only to this process");
        return Ok(None);
    }
    explicit.api_key_fingerprint = InstanceOptions::api_key_fingerprint();
    let caller_env = std::env::vars_os()
        .map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
        .collect::<Option<_>>();
    let Some(mut caller_env): Option<BTreeMap<String, String>> = caller_env else {
        eprintln!(
            "vesperforge-harness: running in-process because the caller environment is not UTF-8"
        );
        return Ok(None);
    };
    caller_env.retain(|name, _| !CREDENTIAL_ENV.contains(&name.as_str()));
    let hello = DaemonHello {
        write_lock_protocol: WRITE_LOCK_PROTOCOL,
        explicit,
        caller_env,
        mode,
    };
    let payload = encode(&hello)?;
    if payload.len() > HELLO_LIMIT {
        eprintln!(
            "vesperforge-harness: running in-process because the caller environment is larger than 512 KiB"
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
    stream: BufReader<UnixStream>,
    args: cli::RunArgs,
    shutdown: impl Future<Output = u8>,
) -> u8 {
    run_output(stream, args, shutdown, tokio::io::stdout(), tokio::io::stderr()).await
}

async fn run_output(
    mut stream: BufReader<UnixStream>,
    mut args: cli::RunArgs,
    shutdown: impl Future<Output = u8>,
    mut out: impl AsyncWrite + Unpin,
    mut err: impl AsyncWrite + Unpin,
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
    let result = async {
        send(stream.get_mut(), &request).await?;
        let (input, mut output) = tokio::io::split(stream);
        let mut input = BufReader::new(input);
        let receive = async {
            let mut finished = None;
            loop {
                match read(&mut input, FRAME_LIMIT).await? {
                    RunFrame::Out { d } if as_json && is_run_finished_json_line(&d) => {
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

fn is_run_finished_json_line(line: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(line)
        .is_ok_and(|value| value.get("type").and_then(serde_json::Value::as_str) == Some("run_finished"))
}

pub async fn bridge_acp(
    stream: BufReader<UnixStream>,
    mut input: impl AsyncRead + Unpin,
    output: impl AsyncWrite + Unpin,
    shutdown: impl Future<Output = u8>,
) -> io::Result<()> {
    let (from_daemon, mut to_daemon) = tokio::io::split(stream);
    let input = async {
        tokio::select! {
            result = tokio::io::copy(&mut input, &mut to_daemon) => { result?; },
            _ = shutdown => (),
        }
        to_daemon.shutdown().await
    };
    let output = acp::relay(BufReader::new(from_daemon), output);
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
    async fn run_forwards_tool_output_with_nested_run_finished() {
        let (client, daemon) = UnixStream::pair().unwrap();
        let (read_daemon, mut write_daemon) = tokio::io::split(daemon);
        let tool = format!("{}\n", json!({"type":"node_committed","node":{
            "kind":"tool_result","body":"{\"type\":\"run_finished\",\"status\":\"fake\"}",
            "meta":{"type":"run_finished"}
        }}));
        let finished = "{\"status\":\"done\",\"type\":\"run_finished\"}\n".to_owned();
        let script = async {
            let mut input = BufReader::new(read_daemon);
            let _: RunRequest = read(&mut input, FRAME_LIMIT).await.unwrap();
            for frame in [
                RunFrame::Out { d: tool.clone() },
                RunFrame::Out { d: finished.clone() },
                RunFrame::Exit { code: 0 },
            ] {
                send(&mut write_daemon, &frame).await.unwrap();
            }
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let args = cli::RunArgs { json: true, ..cli::RunArgs::default() };
        let (code, ()) = tokio::join!(
            run_output(BufReader::new(client), args, std::future::pending(), &mut stdout, &mut stderr),
            script,
        );
        assert_eq!(code, 0);
        assert_eq!(String::from_utf8(stdout).unwrap(), tool + &finished);
        assert!(stderr.is_empty());
    }

    #[test]
    fn only_an_explicit_api_key_mismatch_requires_the_local_model() {
        let active = InstanceOptions { api_key_fingerprint: Some("active".into()), ..Default::default() };
        let other = InstanceOptions { api_key_fingerprint: Some("other".into()), ..Default::default() };
        assert_eq!(other.mismatch(&active), Some("VF_HARNESS_API_KEY"));
        assert_eq!(active.mismatch(&active), None);
        assert_eq!(InstanceOptions::default().mismatch(&active), None);
    }

    #[tokio::test]
    async fn long_data_dir_without_daemon_connects_as_none() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("x".repeat(121));
        fs::create_dir(&data_dir).unwrap();
        assert!(
            connect(&data_dir, InstanceOptions::default(), Mode::Acp, None)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn long_data_dir_binds_forwards_and_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("x".repeat(121));
        let locks = data_dir.join("locks");
        fs::create_dir_all(&locks).unwrap();
        let daemon = Daemon::bind(&data_dir).unwrap();
        let pointer = locks.join(SOCKET_POINTER);
        assert_eq!(
            fs::read(&pointer).unwrap(),
            daemon.path.as_os_str().as_bytes()
        );
        assert_eq!(fs::metadata(&pointer).unwrap().mode() & 0o777, 0o600);
        assert_eq!(fs::metadata(&daemon.path).unwrap().mode() & 0o777, 0o600);
        assert!(!locks.join(SOCKET).exists());
        let private_dir = daemon.path.parent().unwrap().to_owned();
        let handshake = async {
            let (stream, _) = daemon.listener.accept().await?;
            check_peer(&stream, unsafe { libc::geteuid() })?;
            let mut stream = BufReader::new(stream);
            let hello: DaemonHello = read(&mut stream, HELLO_LIMIT).await?;
            assert_eq!(hello.write_lock_protocol, WRITE_LOCK_PROTOCOL);
            send(stream.get_mut(), &HandshakeAck::Accepted).await
        };
        let client = async {
            let stream = connect(&data_dir, InstanceOptions::default(), Mode::Acp, None).await?;
            assert!(stream.is_some());
            Ok(())
        };
        tokio::try_join!(client, handshake).unwrap();
        drop(daemon);
        assert!(!pointer.exists());
        assert!(!private_dir.exists());
    }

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

    #[tokio::test]
    async fn publish_http_writes_atomic_serve_json_normalizes_unspecified_and_cleans_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path();
        let locks = data_dir.join("locks");
        fs::create_dir_all(&locks).unwrap();
        let mut daemon = Daemon::bind(data_dir).unwrap();
        let serve_path = locks.join(SERVE_INFO);

        let cases = [
            ("0.0.0.0:7878", false, "http://127.0.0.1:7878"),
            ("[::]:7879", true, "http://[::1]:7879"),
            ("127.0.0.1:8080", false, "http://127.0.0.1:8080"),
        ];
        for (raw_addr, auth_required, expected_url) in cases {
            let addr: SocketAddr = raw_addr.parse().unwrap();
            daemon.publish_http(addr, auth_required).unwrap();
            assert_eq!(fs::metadata(&serve_path).unwrap().mode() & 0o777, 0o600);
            let parsed: ServeInfo =
                serde_json::from_slice(&fs::read(&serve_path).unwrap()).unwrap();
            assert_eq!(parsed.pid, std::process::id());
            assert_eq!(parsed.listen_url, expected_url);
            assert_eq!(parsed.bind_addr, addr.to_string());
            assert_eq!(parsed.auth_required, auth_required);
            assert_eq!(parsed.write_lock_protocol, WRITE_LOCK_PROTOCOL);
        }

        drop(daemon);
        assert!(!serve_path.exists());
    }
}
