//! Built-in `read`, `edit`, `write` and `bash`.

use std::collections::VecDeque;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt};
use vf_harness_proto::tree::ExecClass;

use crate::ext::{BoxFuture, Tool, ToolCtx, ToolOutput, ToolSpec};
use crate::sandbox::{
    DenialEvidence, FailureKind, FileAccess, PROVIDER_RUNNER_FAILURE_CODE, SandboxBackend,
    SandboxError, SandboxKind, SandboxMode, SandboxPolicy, ToolSandbox, default_backend,
    effective_run_policy, prepare_command, resolve_existing_or_lexical, with_default_denials,
    writable_roots,
};

/// Environment variables that carry harness credentials. `bash` never passes them on.
pub const CREDENTIAL_ENV: [&str; 4] = [
    "VF_HARNESS_API_KEY",
    "VF_HARNESS_TOKEN",
    "VF_SERVE_TOKEN",
    "VF_SERVE_API_KEY",
];

/// Bytes kept from each output stream of a child process: half from the start and half from the
/// end. The rest is read and dropped, so a chatty child never fills its pipe and never grows the
/// harness memory.
const STREAM_LIMIT: usize = 256 * 1024;

/// Largest file a confined file operation reads. A bigger file fails instead of being cut,
/// because `edit` writes back what it read.
const FILE_LIMIT: usize = 16 * 1024 * 1024;

/// Lines `read` returns when the call sets no `limit`.
const READ_LINES: usize = 500;
/// Bytes `read` returns when the call sets no `limit`.
const READ_BYTES: usize = 32 * 1024;
/// Bytes `read` returns when the call sets a `limit`.
const READ_LIMIT_BYTES: usize = 64 * 1024;

/// Output of one child stream, bounded to `limit` bytes.
pub(crate) struct Capture {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total: u64,
    limit: usize,
}

impl Capture {
    fn push(&mut self, bytes: &[u8]) {
        self.total += bytes.len() as u64;
        let half = self.limit / 2;
        let take = half.saturating_sub(self.head.len()).min(bytes.len());
        self.head.extend_from_slice(&bytes[..take]);
        self.tail.extend(&bytes[take..]);
        let excess = self.tail.len().saturating_sub(self.limit - half);
        self.tail.drain(..excess);
    }

    /// Bytes read but not kept.
    fn dropped(&self) -> u64 {
        self.total - (self.head.len() + self.tail.len()) as u64
    }

    /// The whole output, or its start and end around a `[truncated N bytes]` line.
    fn text(mut self) -> String {
        let dropped = self.dropped();
        if dropped == 0 {
            // Uncut output decodes as one piece, so no character splits at the half mark.
            self.head.extend(self.tail);
            return String::from_utf8_lossy(&self.head).into_owned();
        }
        let mut text = String::from_utf8_lossy(&self.head).into_owned();
        text.push_str(&format!("\n[truncated {dropped} bytes]\n"));
        let tail: Vec<u8> = self.tail.into();
        text.push_str(&String::from_utf8_lossy(&tail));
        text
    }
}

/// Callback for live command output chunks (`ExecOutputDelta`).
pub(crate) type OutputSink = Arc<dyn Fn(String) + Send + Sync>;

/// Time window for coalescing live output bursts.
const COALESCE_WINDOW: Duration = Duration::from_millis(80);
/// Byte threshold that triggers an early coalesced flush.
const COALESCE_FLUSH_BYTES: usize = 4 * 1024;
/// Line threshold that triggers an early coalesced flush.
const COALESCE_FLUSH_LINES: usize = 32;
/// Hard ceiling for one emitted `ExecOutputDelta` chunk.
const COALESCE_MAX_CHUNK_BYTES: usize = 8 * 1024;

struct CoalesceState {
    buf: String,
    lines: usize,
    last_emit: Option<std::time::Instant>,
    timer_armed: bool,
}

/// Coalesces high-frequency live output into bounded chunks so chatty commands cannot flood the
/// shared broadcast channel. Emits the leading chunk after an idle period immediately, then
/// batches bursts by 80ms / 4 KiB / 32 lines (capped at 8 KiB per chunk) and flushes on EOF.
pub(crate) struct CoalescingSink {
    state: std::sync::Mutex<CoalesceState>,
    emit: OutputSink,
}

impl CoalescingSink {
    pub(crate) fn new(emit: OutputSink) -> Arc<Self> {
        Arc::new(Self {
            state: std::sync::Mutex::new(CoalesceState {
                buf: String::new(),
                lines: 0,
                last_emit: None,
                timer_armed: false,
            }),
            emit,
        })
    }

    pub(crate) fn push(self: &Arc<Self>, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        let mut to_emit = Vec::new();
        let mut arm_timer = false;
        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.buf.push_str(chunk);
            st.lines += chunk.matches('\n').count();
            let leading_edge = st
                .last_emit
                .is_none_or(|at| at.elapsed() >= COALESCE_WINDOW);
            if leading_edge
                || st.buf.len() >= COALESCE_FLUSH_BYTES
                || st.lines >= COALESCE_FLUSH_LINES
            {
                drain_bounded(&mut st.buf, &mut to_emit);
                st.lines = 0;
                st.last_emit = Some(std::time::Instant::now());
            } else if !st.timer_armed {
                st.timer_armed = true;
                arm_timer = true;
            }
        }
        for piece in to_emit {
            (self.emit)(piece);
        }
        if arm_timer {
            let weak = Arc::downgrade(self);
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    tokio::time::sleep(COALESCE_WINDOW).await;
                    if let Some(sink) = weak.upgrade() {
                        sink.flush_timer();
                    }
                });
            }
        }
    }

    fn flush_timer(&self) {
        let mut to_emit = Vec::new();
        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.timer_armed = false;
            if !st.buf.is_empty() {
                drain_bounded(&mut st.buf, &mut to_emit);
                st.lines = 0;
                st.last_emit = Some(std::time::Instant::now());
            }
        }
        for piece in to_emit {
            (self.emit)(piece);
        }
    }

    pub(crate) fn flush(&self) {
        let mut to_emit = Vec::new();
        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !st.buf.is_empty() {
                drain_bounded(&mut st.buf, &mut to_emit);
                st.lines = 0;
                st.last_emit = Some(std::time::Instant::now());
            }
        }
        for piece in to_emit {
            (self.emit)(piece);
        }
    }
}

fn drain_bounded(buf: &mut String, out: &mut Vec<String>) {
    let text = std::mem::take(buf);
    let mut rest = text.as_str();
    while !rest.is_empty() {
        if rest.len() <= COALESCE_MAX_CHUNK_BYTES {
            out.push(rest.to_owned());
            break;
        }
        let mut split = COALESCE_MAX_CHUNK_BYTES;
        while split > 0 && !rest.is_char_boundary(split) {
            split -= 1;
        }
        if split == 0 {
            split = rest.chars().next().map_or(rest.len(), char::len_utf8);
        }
        if let Some(head) = rest.get(..split) {
            out.push(head.to_owned());
        }
        rest = rest.get(split..).unwrap_or("");
    }
}

tokio::task_local! {
    pub(crate) static OUTPUT_SINK: OutputSink;
}

pub(crate) const PROCESS_GROUP_GRACE: Duration = Duration::from_millis(250);

#[cfg(unix)]
pub(crate) fn signal_process_group(pgid: u32, signal: libc::c_int) -> bool {
    let Some(pgid) = i32::try_from(pgid).ok().filter(|&id| id > 1) else {
        return false;
    };
    // SAFETY: killpg takes a positive group ID. Callers verify ownership before signalling.
    (unsafe { libc::killpg(pgid, signal) }) == 0
}

/// Sends SIGKILL to an owned process group.
pub(crate) fn kill_process_group(pgid: u32) {
    #[cfg(unix)]
    signal_process_group(pgid, libc::SIGKILL);
    #[cfg(not(unix))]
    let _ = pgid;
}

/// Gives the group time to stop after SIGTERM. The caller keeps the leader unreaped
/// throughout the grace period, so the OS cannot recycle the group ID.
pub(crate) async fn terminate_process_group(pgid: u32, grace: Duration) {
    #[cfg(unix)]
    terminate_with_grace(grace, |signal| signal_process_group(pgid, signal)).await;
    #[cfg(not(unix))]
    let _ = (pgid, grace);
}

#[cfg(unix)]
async fn terminate_with_grace(grace: Duration, mut signal: impl FnMut(libc::c_int) -> bool) {
    if signal(libc::SIGTERM) {
        tokio::time::sleep(grace).await;
        signal(libc::SIGKILL);
    }
}

/// Reads `stream` to its end, keeps at most `limit` bytes in `Capture`, and pushes line-buffered
/// UTF-8 chunks to `on_chunk` as soon as bytes arrive.
pub(crate) async fn stream_pipe(
    stream: Option<impl AsyncRead + Unpin>,
    limit: usize,
    on_chunk: Option<&OutputSink>,
) -> std::io::Result<Capture> {
    let mut capture = Capture {
        head: Vec::new(),
        tail: VecDeque::new(),
        total: 0,
        limit,
    };
    let Some(mut stream) = stream else {
        return Ok(capture);
    };
    let mut buf = vec![0u8; 16 * 1024];
    let mut pending_utf8: Vec<u8> = Vec::new();
    let emit_text = |text: &str, sink: &OutputSink| {
        if text.is_empty() {
            return;
        }
        let mut start = 0usize;
        for (idx, _) in text.match_indices('\n') {
            let end = idx + 1;
            if let Some(line) = text.get(start..end) {
                sink(line.to_owned());
            }
            start = end;
        }
        if let Some(rest) = text.get(start..)
            && !rest.is_empty()
        {
            sink(rest.to_owned());
        }
    };
    loop {
        let n = stream.read(&mut buf).await?;
        if n == 0 {
            if let Some(sink) = on_chunk
                && !pending_utf8.is_empty()
            {
                let text = String::from_utf8_lossy(&pending_utf8);
                emit_text(&text, sink);
                pending_utf8.clear();
            }
            return Ok(capture);
        }
        let chunk = &buf[..n];
        capture.push(chunk);
        if let Some(sink) = on_chunk {
            pending_utf8.extend_from_slice(chunk);
            loop {
                match std::str::from_utf8(&pending_utf8) {
                    Ok(valid) => {
                        emit_text(valid, sink);
                        pending_utf8.clear();
                        break;
                    }
                    Err(err) => {
                        let valid_len = err.valid_up_to();
                        if valid_len > 0
                            && let Ok(valid) = std::str::from_utf8(&pending_utf8[..valid_len])
                        {
                            emit_text(valid, sink);
                        }
                        if let Some(bad_len) = err.error_len() {
                            sink("\u{FFFD}".to_owned());
                            pending_utf8.drain(..valid_len + bad_len);
                        } else {
                            // Incomplete multi-byte UTF-8 sequence at end of read. Wait for next read.
                            pending_utf8.drain(..valid_len);
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Exit status and bounded output of a child whose stdout and stderr are piped.
struct Finished {
    status: std::process::ExitStatus,
    stdout: Capture,
    stderr: Capture,
}

#[cfg(unix)]
pub(crate) async fn wait_for_group_leader(pgid: u32) -> std::io::Result<()> {
    tokio::task::spawn_blocking(move || {
        let mut info = std::mem::MaybeUninit::<libc::siginfo_t>::uninit();
        loop {
            // SAFETY: waitid writes to info on success. WNOWAIT leaves reaping to Child::wait.
            if unsafe {
                libc::waitid(libc::P_PID, pgid as libc::id_t, info.as_mut_ptr(),
                    libc::WEXITED | libc::WNOWAIT)
            } == 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }).await.map_err(std::io::Error::other)?
}

/// Waits for `child` while both pipes drain at once, so neither can fill up and stall it.
async fn finish(
    child: &mut tokio::process::Child,
    stdout_limit: usize,
    group: Option<&mut ProcessGroup>,
    cleanup_native: bool,
    on_chunk: Option<&OutputSink>,
) -> std::io::Result<Finished> {
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let wait = async {
        let mut group = group;
        #[cfg(unix)]
        if cleanup_native && let Some(group) = group.as_deref_mut() && let Some(pgid) = group.0 {
            wait_for_group_leader(pgid).await?;
            // The leader exited on its own. Clean up native helpers before reaping it.
            drop(ProcessGroup(group.0.take()));
        }
        #[cfg(not(unix))]
        let _ = cleanup_native;
        let status = child.wait().await?;
        if let Some(group) = group {
            group.0 = None;
        }
        Ok::<_, std::io::Error>(status)
    };
    let (stdout, stderr, status) = tokio::join!(
        stream_pipe(stdout, stdout_limit, on_chunk),
        stream_pipe(stderr, STREAM_LIMIT, on_chunk),
        wait,
    );
    Ok(Finished {
        status: status?,
        stdout: stdout?,
        stderr: stderr?,
    })
}

pub fn core_tools() -> Vec<Arc<dyn Tool>> {
    core_tools_with_sandbox_policy(None)
}

/// Registers core tools with an optional policy supplied by trusted host configuration.
pub fn core_tools_with_sandbox_policy(policy: Option<SandboxPolicy>) -> Vec<Arc<dyn Tool>> {
    core_tools_with_sandbox_backend(policy, Arc::from(default_backend()))
}

/// Registers core tools with a shell backend selected by trusted host configuration.
pub fn core_tools_with_sandbox_backend(
    policy: Option<SandboxPolicy>,
    backend: Arc<dyn SandboxBackend>,
) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(Read(
            spec(
                "read",
                "Read a UTF-8 file in the workspace. Without `offset` and `limit` it returns at most \
                 500 lines and 32 KiB, and a last line names the `offset` that reads on. Pass \
                 `offset` and `limit` to read a range of lines.",
                ExecClass::Read,
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "offset": { "type": "integer", "minimum": 1, "description": "first line, 1 based" },
                        "limit": { "type": "integer", "minimum": 1, "description": "most lines to read" }
                    },
                    "required": ["path"]
                }),
            ),
            policy.clone(),
        )),
        Arc::new(super::search::Search::new(false, policy.clone())),
        Arc::new(super::search::Search::new(true, policy.clone())),
        Arc::new(Edit(
            spec(
                "edit",
                "Replace one exact unique occurrence of `old` with `new` in a file.",
                ExecClass::FsWrite,
                json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" }, "old": { "type": "string" }, "new": { "type": "string" } },
                    "required": ["path", "old", "new"]
                }),
            ),
            policy.clone(),
        )),
        Arc::new(Write(
            spec(
                "write",
                "Create or overwrite a file in the workspace.",
                ExecClass::FsWrite,
                json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" }, "content": { "type": "string" } },
                    "required": ["path", "content"]
                }),
            ),
            policy.clone(),
        )),
        Arc::new(BashTool {
            spec: spec(
                "bash",
                "Run a shell command in the workspace.",
                ExecClass::Shell,
                json!({
                    "type": "object",
                    "properties": { "command": { "type": "string" }, "timeout_ms": { "type": "integer" } },
                    "required": ["command"]
                }),
            ),
            backend,
            policy,
        }),
    ]
}

pub(super) fn spec(name: &str, description: &str, class: ExecClass, parameters: Value) -> ToolSpec {
    ToolSpec {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters,
        class,
    }
}

fn arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, ToolOutput> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ToolOutput::error(format!("missing string argument `{key}`")))
}

/// Lines a `read` call asks for: the first line, 1 based, and the most lines to return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadWindow {
    offset: usize,
    limit: Option<usize>,
}

impl ReadWindow {
    fn parse(args: &Value) -> Result<Self, ToolOutput> {
        let positive = |key: &str| match args.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .filter(|&n| n >= 1)
                .map(|n| Some(usize::try_from(n).unwrap_or(usize::MAX)))
                .ok_or_else(|| ToolOutput::error(format!("{key} must be >= 1"))),
        };
        Ok(Self {
            offset: positive("offset")?.unwrap_or(1),
            limit: positive("limit")?,
        })
    }

    /// The lines of `text` in this window, cut to whole lines within the byte budget. A first
    /// line over the budget is cut at a character boundary. A last line says how to read on
    /// whenever the result leaves out part of the file after `offset`.
    fn apply(self, text: &str) -> Result<String, ToolOutput> {
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let total = lines.len();
        if self.offset > total.max(1) {
            return Err(ToolOutput::error(format!(
                "offset {} exceeds file length ({total} lines)",
                self.offset
            )));
        }
        let (max_lines, max_bytes) = match self.limit {
            Some(limit) => (limit, READ_LIMIT_BYTES),
            None => (READ_LINES, READ_BYTES),
        };
        let first = self.offset - 1;
        let mut end = first;
        let mut bytes = 0;
        while end < total && end - first < max_lines && bytes + lines[end].len() <= max_bytes {
            bytes += lines[end].len();
            end += 1;
        }
        if end == total {
            return Ok(lines[first..].concat());
        }
        if end == first {
            let line = lines[first];
            let cut = line.floor_char_boundary(max_bytes);
            return Ok(format!(
                "{}\n[Showing the first {cut} of {} bytes of line {}. Read the rest of this line with bash.]",
                &line[..cut],
                line.len(),
                self.offset
            ));
        }
        // Every line before the last one ends with a newline, so the hint starts its own line.
        let mut out = lines[first..end].concat();
        let bound = if end - first < max_lines {
            format!(" within the {max_bytes} byte limit")
        } else {
            String::new()
        };
        out.push_str(&format!(
            "[Showing lines {}-{end} of {total}{bound}. Pass offset={} to read more.]",
            self.offset,
            end + 1
        ));
        Ok(out)
    }
}

/// Resolves `raw` inside the workspace. `..` that leaves the workspace is refused. So is any
/// existing ancestor whose real path leaves it through a symlink, and any symlink whose target
/// does not exist yet, because writing through it would create a file outside the workspace.
pub fn resolve(workspace: &Path, raw: &str) -> Result<PathBuf, ToolOutput> {
    let root = workspace
        .canonicalize()
        .map_err(|e| ToolOutput::error(format!("workspace: {e}")))?;
    let joined = root.join(raw);
    let mut clean = PathBuf::new();
    for part in joined.components() {
        match part {
            Component::ParentDir => {
                if !clean.pop() {
                    return Err(ToolOutput::error(format!(
                        "path {raw} leaves the workspace"
                    )));
                }
            }
            Component::CurDir => {}
            other => clean.push(other),
        }
    }
    if !clean.starts_with(&root) {
        return Err(ToolOutput::error(format!(
            "path {raw} leaves the workspace"
        )));
    }
    let mut probe = clean.as_path();
    loop {
        match probe.canonicalize() {
            Ok(real) => {
                if !real.starts_with(&root) {
                    return Err(ToolOutput::error(format!(
                        "path {raw} leaves the workspace through a link"
                    )));
                }
                break;
            }
            Err(_) => {
                let dangling = std::fs::symlink_metadata(probe)
                    .is_ok_and(|meta| meta.file_type().is_symlink());
                if dangling {
                    return Err(ToolOutput::error(format!(
                        "path {raw} goes through a link whose target does not exist"
                    )));
                }
            }
        }
        match probe.parent() {
            Some(parent) => probe = parent,
            None => break,
        }
    }
    Ok(clean)
}

pub(super) fn effective_policy(
    policy: Option<&SandboxPolicy>,
    ctx: &ToolCtx,
) -> Result<SandboxPolicy, SandboxError> {
    with_default_denials(&effective_run_policy(policy, ctx.run, &ctx.workspace)?)
}

fn sandbox_failure(
    backend: SandboxKind,
    error: FailureKind,
    reason: impl Into<String>,
) -> ToolOutput {
    ToolOutput {
        sandbox: Some(Box::new(ToolSandbox::Failed { backend, error })),
        ..ToolOutput::error(reason)
    }
}

fn policy_error(err: SandboxError) -> ToolOutput {
    backend_policy_error(default_backend().kind(), err)
}

fn backend_policy_error(kind: SandboxKind, err: SandboxError) -> ToolOutput {
    let error = err.failure_kind();
    let backend = if !kind.is_provider() && error == FailureKind::Unavailable {
        SandboxKind::Unavailable
    } else {
        kind
    };
    sandbox_failure(backend, error, err.to_string())
}

fn filesystem_denial(policy: &SandboxPolicy, path: &Path, write: bool, reason: &str) -> ToolOutput {
    let evidence = DenialEvidence {
        backend: default_backend().kind(),
        mode: policy.mode,
        denied_op: "filesystem".into(),
        target_hint: Some(path.to_string_lossy().into_owned()),
        exit_code: None,
        stderr_excerpt: String::new(),
    };
    ToolOutput {
        sandbox: Some(Box::new(ToolSandbox::Denied {
            policy: policy.clone(),
            evidence,
            access: Some(if write {
                FileAccess::Write
            } else {
                FileAccess::Read
            }),
        })),
        ..ToolOutput::error(reason)
    }
}

pub(super) fn resolve_for_tool(
    ctx: &ToolCtx,
    raw: &str,
    policy: Option<&SandboxPolicy>,
    write: bool,
) -> Result<PathBuf, ToolOutput> {
    let policy = effective_policy(policy, ctx).map_err(policy_error)?;
    let workspace = ctx
        .workspace
        .canonicalize()
        .map_err(|err| ToolOutput::error(format!("workspace: {err}")))?;
    let target = workspace.join(raw);
    if write && policy.mode == SandboxMode::ReadOnly {
        return Err(filesystem_denial(
            &policy,
            &target,
            write,
            "sandbox policy is read-only",
        ));
    }

    let mut roots = if policy.mode == SandboxMode::WorkspaceWrite {
        writable_roots(&policy).map_err(policy_error)?
    } else {
        vec![workspace.clone()]
    };
    if !write && !roots.contains(&workspace) {
        roots.push(workspace);
    }
    let target_str = target
        .to_str()
        .ok_or_else(|| ToolOutput::error("target path must be UTF-8"))?;
    let path = roots
        .iter()
        .find_map(|root| resolve(root, target_str).ok())
        .ok_or_else(|| {
            filesystem_denial(
                &policy,
                &target,
                write,
                "target is outside the permitted roots",
            )
        })?;

    if !policy.denied_read_paths.is_empty() {
        let (lexical, canonical) = resolve_existing_or_lexical(&path).map_err(policy_error)?;
        for denied in &policy.denied_read_paths {
            let (denied_lexical, denied_canonical) =
                resolve_existing_or_lexical(Path::new(denied)).map_err(policy_error)?;
            if [&lexical, &canonical].into_iter().any(|path| {
                path.starts_with(&denied_lexical) || path.starts_with(&denied_canonical)
            }) {
                return Err(filesystem_denial(
                    &policy,
                    &path,
                    write,
                    "target is denied by sandbox policy",
                ));
            }
        }
    }
    Ok(path)
}

fn with_path(mut out: ToolOutput, path: &Path) -> ToolOutput {
    out.file_path = Some(path.to_string_lossy().into_owned());
    out
}

/// Refuses pipes, sockets and devices, which can block without end. A directory passes, so the
/// caller reports the error of the operating system.
fn check_file_type(meta: &std::fs::Metadata) -> std::io::Result<()> {
    if meta.is_file() || meta.is_dir() {
        return Ok(());
    }
    Err(std::io::Error::other("expected a regular file"))
}

/// Opens a file without waiting for the other end of a pipe. It follows links, because
/// `resolve_for_tool` has checked where they lead.
fn open_file(path: &Path, options: &mut std::fs::OpenOptions) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    // Opening a pipe or a device can disturb the process that uses it, so check the type first.
    // The check after the open covers a file that changed in between.
    if let Ok(meta) = std::fs::metadata(path) {
        check_file_type(&meta)?;
    }
    let file = options.open(path).map_err(|err| match err.raw_os_error() {
        // A pipe without a reader refuses a nonblocking writer.
        #[cfg(unix)]
        Some(libc::ENXIO) => std::io::Error::other("expected a regular file"),
        _ => err,
    })?;
    check_file_type(&file.metadata()?)?;
    Ok(file)
}

async fn read_file(path: &Path) -> std::io::Result<String> {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || {
        let file = open_file(&path, std::fs::File::options().read(true))?;
        std::io::read_to_string(file)
    })
    .await
    .map_err(std::io::Error::other)?
}

async fn write_file(path: &Path, content: String) -> std::io::Result<()> {
    use std::io::Write;

    let path = path.to_owned();
    tokio::task::spawn_blocking(move || {
        let mut options = std::fs::File::options();
        // `open_file` checks the file type before the truncation below.
        options.write(true).create(true).truncate(false);
        let mut file = open_file(&path, &mut options)?;
        file.set_len(0)?;
        file.write_all(content.as_bytes())
    })
    .await
    .map_err(std::io::Error::other)?
}

struct Read(ToolSpec, Option<SandboxPolicy>);

impl Tool for Read {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let (path, window) = match arg(&args, "path")
                .and_then(|raw| resolve_for_tool(ctx, raw, self.1.as_ref(), false))
                .and_then(|path| Ok((path, ReadWindow::parse(&args)?)))
            {
                Ok(pair) => pair,
                Err(out) => return out,
            };
            match read_file(&path).await {
                Ok(text) => window.apply(&text).map_or_else(|out| out, ToolOutput::ok),
                Err(err) => ToolOutput::error(format!("read {}: {err}", path.display())),
            }
        })
    }
}

struct Write(ToolSpec, Option<SandboxPolicy>);

impl Tool for Write {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn file_write_target(&self, args: &Value, ctx: &ToolCtx) -> Option<PathBuf> {
        let raw = arg(args, "path").ok()?;
        resolve_for_tool(ctx, raw, self.1.as_ref(), true).ok()
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let (path, content) = match arg(&args, "path")
                .and_then(|raw| resolve_for_tool(ctx, raw, self.1.as_ref(), true))
                .and_then(|p| Ok((p, arg(&args, "content")?)))
            {
                Ok(pair) => pair,
                Err(out) => return out,
            };
            if let Some(parent) = path.parent()
                && let Err(err) = tokio::fs::create_dir_all(parent).await
            {
                return with_path(
                    ToolOutput::error(format!("create {}: {err}", parent.display())),
                    &path,
                );
            }
            let out = match write_file(&path, content.to_owned()).await {
                Ok(()) => ToolOutput::ok(format!("wrote {} bytes", content.len())),
                Err(err) => ToolOutput::error(format!("write {}: {err}", path.display())),
            };
            with_path(out, &path)
        })
    }
}

struct Edit(ToolSpec, Option<SandboxPolicy>);

impl Tool for Edit {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn file_write_target(&self, args: &Value, ctx: &ToolCtx) -> Option<PathBuf> {
        let raw = arg(args, "path").ok()?;
        resolve_for_tool(ctx, raw, self.1.as_ref(), true).ok()
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let parsed = arg(&args, "path")
                .and_then(|raw| resolve_for_tool(ctx, raw, self.1.as_ref(), true))
                .and_then(|p| Ok((p, arg(&args, "old")?, arg(&args, "new")?)));
            let (path, old, new) = match parsed {
                Ok(triple) => triple,
                Err(out) => return out,
            };
            if old.is_empty() {
                return ToolOutput::error("`old` is empty");
            }
            let text: String = match read_file(&path).await {
                Ok(text) => text,
                Err(err) => return ToolOutput::error(format!("read {}: {err}", path.display())),
            };
            let out = match text.matches(old).count() {
                1 => match write_file(&path, text.replacen(old, new, 1)).await {
                    Ok(()) => ToolOutput::ok("edited 1 occurrence"),
                    Err(err) => ToolOutput::error(format!("write {}: {err}", path.display())),
                },
                0 => ToolOutput::error("`old` was not found"),
                n => ToolOutput::error(format!("`old` occurs {n} times, it must be unique")),
            };
            with_path(out, &path)
        })
    }
}

/// Run only the built-in file operation under a scoped exception.
pub(crate) async fn run_file_once(
    name: &str,
    args: &Value,
    workspace: &Path,
    policy: &SandboxPolicy,
    target: &Path,
    exact_read: bool,
) -> ToolOutput {
    let result = async {
        let payload = match name {
            "read" => {
                let window = ReadWindow::parse(args)?;
                let text = confined_file(workspace, policy, target, None, exact_read).await?;
                return window.apply(&text);
            }
            "write" => arg(args, "content")?.to_owned(),
            "edit" => {
                let old = arg(args, "old")?;
                let new = arg(args, "new")?;
                if old.is_empty() {
                    return Err(ToolOutput::error("`old` is empty"));
                }
                let text = confined_file(workspace, policy, target, None, false).await?;
                let count = text.matches(old).count();
                if count != 1 {
                    return Err(ToolOutput::error(format!(
                        "`old` occurs {count} times, it must be unique"
                    )));
                }
                text.replacen(old, new, 1)
            }
            _ => return Err(ToolOutput::error("tool cannot use a file exception")),
        };
        confined_file(workspace, policy, target, Some(payload.as_bytes()), false).await?;
        Ok(if name == "edit" {
            "edited 1 occurrence".to_owned()
        } else {
            format!("wrote {} bytes", payload.len())
        })
    }
    .await;
    match result {
        Ok(content) if name == "read" => ToolOutput::ok(content),
        Ok(content) => with_path(ToolOutput::ok(content), target),
        Err(out) => out,
    }
}

async fn confined_file(
    workspace: &Path,
    policy: &SandboxPolicy,
    target: &Path,
    input: Option<&[u8]>,
    exact_read: bool,
) -> Result<String, ToolOutput> {
    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;

    let target = target
        .to_str()
        .ok_or_else(|| ToolOutput::error("target path must be UTF-8"))?;
    if let Ok(meta) = tokio::fs::metadata(target).await {
        let verb = if input.is_some() { "write" } else { "read" };
        check_file_type(&meta)
            .map_err(|err| ToolOutput::error(format!("{verb} {target}: {err}")))?;
    }
    let command = if input.is_some() {
        r#"exec /bin/cat > "$1""#
    } else {
        r#"exec /bin/cat "$1""#
    };
    let args = [
        "-c".to_owned(),
        command.to_owned(),
        "vf-file".to_owned(),
        target.to_owned(),
    ];
    let program = Path::new("/bin/sh");
    let backend = default_backend();
    let prepared = if exact_read {
        crate::sandbox::prepare_exact_read(
            program,
            &args,
            workspace,
            &CREDENTIAL_ENV,
            policy,
            Path::new(target),
        )
    } else {
        backend.prepare(program, &args, workspace, &CREDENTIAL_ENV, policy)
    };
    let runner_failure =
        |message: String| sandbox_failure(backend.kind(), FailureKind::RunnerCrashed, message);
    let mut command = prepared
        .and_then(|prepared| prepared.into_command())
        .map_err(policy_error)?;
    command.env_clear().env("PATH", "/usr/bin:/bin");
    if input.is_some() {
        command.stdin(Stdio::piped());
    }
    let mut child = command
        .spawn()
        .map_err(|err| runner_failure(format!("start confined file tool: {err}")))?;
    drop(command);
    let stdin = child.stdin.take();
    let send = async move {
        if let (Some(mut stdin), Some(input)) = (stdin, input) {
            stdin.write_all(input).await?;
        }
        Ok::<(), std::io::Error>(())
    };
    // One byte over the limit is enough to tell an oversized file apart.
    let (sent, output) = tokio::join!(send, finish(&mut child, FILE_LIMIT + 1, None, false, None));
    let output =
        output.map_err(|err| runner_failure(format!("wait for confined file tool: {err}")))?;
    if !output.status.success() {
        let stderr = output.stderr.text();
        if backend.kind() == SandboxKind::Seatbelt && stderr.starts_with("sandbox-exec:") {
            return Err(runner_failure(stderr));
        }
        return Err(ToolOutput::error(stderr));
    }
    sent.map_err(|err| runner_failure(format!("send confined file tool input: {err}")))?;
    if output.stdout.total > FILE_LIMIT as u64 {
        return Err(ToolOutput::error(format!(
            "file is larger than {FILE_LIMIT} bytes"
        )));
    }
    let mut stdout = output.stdout.head;
    stdout.extend(output.stdout.tail);
    String::from_utf8(stdout).map_err(|err| ToolOutput::error(err.to_string()))
}

struct BashTool {
    spec: ToolSpec,
    backend: Arc<dyn SandboxBackend>,
    policy: Option<SandboxPolicy>,
}

/// Kills the command's process group on drop while a group ID is set.
pub(super) struct ProcessGroup(pub(super) Option<u32>);

impl ProcessGroup {
    pub(super) async fn terminate(&mut self, child: &mut tokio::process::Child) {
        if let Some(pgid) = self.0 {
            terminate_process_group(pgid, PROCESS_GROUP_GRACE).await;
            self.0 = None;
        }
        #[cfg(not(unix))]
        let _ = child.start_kill();
        let _ = child.wait().await;
    }
}

impl Drop for ProcessGroup {
    fn drop(&mut self) {
        if let Some(pgid) = self.0 {
            kill_process_group(pgid);
        }
    }
}

/// Collects a launched sandbox command under the core output and time limits.
pub(crate) async fn collect_command(
    mut child: tokio::process::Child,
    timeout_ms: Option<u64>,
    kind: SandboxKind,
    policy: SandboxPolicy,
) -> ToolOutput {
    let mut group = ProcessGroup(child.id());
    let sink = OUTPUT_SINK.try_with(Clone::clone).ok();
    let output = finish(&mut child, STREAM_LIMIT, Some(&mut group), !kind.is_provider(), sink.as_ref());
    let waited = match timeout_ms {
        Some(ms) => match tokio::time::timeout(Duration::from_millis(ms), output).await {
            Ok(waited) => waited,
            Err(_) => {
                group.terminate(&mut child).await;
                return ToolOutput::error(format!("timed out after {ms} ms"));
            }
        },
        None => output.await,
    };
    match waited {
        Ok(output) => {
            let mut text = output.stdout.text();
            let stderr = output.stderr.text();
            if !stderr.is_empty() {
                text.push_str("\n[stderr]\n");
                text.push_str(&stderr);
            }
            let exit_code = output.status.code();
            let provider_failed = kind.is_provider()
                && exit_code.is_none_or(|code| code == PROVIDER_RUNNER_FAILURE_CODE);
            let seatbelt_failed = !output.status.success()
                && policy.mode != SandboxMode::DangerFullAccess
                && kind == SandboxKind::Seatbelt
                && stderr.starts_with("sandbox-exec:");
            if provider_failed || seatbelt_failed {
                let reason = stderr.lines().next().unwrap_or("sandbox runner exited");
                return sandbox_failure(kind, FailureKind::RunnerCrashed, reason);
            }
            let sandbox = DenialEvidence::classify(kind, policy.mode, exit_code, &stderr)
                .map(|evidence| ToolSandbox::Denied {
                    policy,
                    evidence,
                    access: None,
                })
                .map(Box::new);
            let code = exit_code.map_or_else(|| "signal".to_owned(), |c| c.to_string());
            text.push_str(&format!("\n[exit {code}]"));
            ToolOutput {
                content: text,
                is_error: !output.status.success(),
                file_path: None,
                sandbox,
            }
        }
        Err(err) => sandbox_failure(kind, FailureKind::RunnerCrashed, format!("wait: {err}")),
    }
}

impl Tool for BashTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn sandbox_config(
        &self,
    ) -> Option<(Option<SandboxPolicy>, Arc<dyn SandboxBackend>)> {
        Some((self.policy.clone(), self.backend.clone()))
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async move {
            let command = match arg(&args, "command") {
                Ok(command) => command,
                Err(out) => return out,
            };
            let kind = self.backend.kind();
            let policy = match effective_policy(self.policy.as_ref(), ctx) {
                Ok(policy) => policy,
                Err(err) => return backend_policy_error(kind, err),
            };
            let args_for_shell = ["-c".into(), command.into()];
            let mut cmd = match prepare_command(
                self.backend.as_ref(),
                Path::new("/bin/sh"),
                &args_for_shell,
                &ctx.workspace,
                &CREDENTIAL_ENV,
                &policy,
            )
            .and_then(|prepared| prepared.into_command_with_env(ctx.caller_env.as_deref()))
            {
                Ok(cmd) => cmd,
                // A read-only call never falls back to an unconfined shell.
                Err(err) if policy.mode == SandboxMode::ReadOnly => {
                    let mut out = backend_policy_error(kind, err);
                    out.content.push_str(". The read-only shell needs a sandbox. Use the read tool instead.");
                    return out;
                }
                Err(err) => return backend_policy_error(kind, err),
            };
            if policy.mode == SandboxMode::ReadOnly {
                // Git then reads status without taking the index lock it cannot write.
                cmd.env("GIT_OPTIONAL_LOCKS", "0");
            }
            let child = match cmd.spawn() {
                Ok(child) => child,
                Err(err) if kind.is_provider() || policy.mode != SandboxMode::DangerFullAccess => {
                    return sandbox_failure(
                        kind,
                        FailureKind::RunnerCrashed,
                        format!("start confined shell: {err}"),
                    );
                }
                Err(err) => return ToolOutput::error(format!("spawn: {err}")),
            };
            drop(cmd);
            let timeout_ms = args.get("timeout_ms").and_then(Value::as_u64);
            collect_command(child, timeout_ms, kind, policy).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::RunPolicy;

    fn tool(name: &str) -> Arc<dyn Tool> {
        match core_tools().into_iter().find(|t| t.spec().name == name) {
            Some(tool) => tool,
            None => panic!("missing tool {name}"),
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn process_group_receives_term_before_kill_with_a_grace_period() {
        for exists in [true, false] {
            let start = tokio::time::Instant::now();
            let mut sent = Vec::new();
            terminate_with_grace(PROCESS_GROUP_GRACE, |signal| {
                sent.push((signal, start.elapsed()));
                exists
            }).await;
            let mut expected = vec![(libc::SIGTERM, Duration::ZERO)];
            if exists {
                expected.push((libc::SIGKILL, PROCESS_GROUP_GRACE));
            }
            assert_eq!(sent, expected);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn finish_disarms_the_supplied_group_after_wait() {
        for disarm in [true, false] {
            let mut child = tokio::process::Command::new("/bin/sh")
                .args(["-c", "printf output"])
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            // Observe only the guard's state. Its destructor sends a signal when armed.
            let mut group = std::mem::ManuallyDrop::new(ProcessGroup(child.id()));
            let original_group = group.0;
            assert!(original_group.is_some());
            let provider_group = disarm.then_some(&mut *group);
            let output = finish(&mut child, STREAM_LIMIT, provider_group, false, None)
                .await
                .unwrap();
            assert!(output.status.success());
            assert_eq!(output.stdout.text(), "output");
            assert_eq!(group.0, if disarm { None } else { original_group });
        }
    }

    #[tokio::test]
    async fn core_tools_write_edit_read_bash_inside_workspace() {
        let dir = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(err) => panic!("tempdir: {err}"),
        };
        let ctx = ToolCtx {
            caller_env: None,
            workspace: dir.path().to_path_buf(),
            run: RunPolicy::HOST,
            session_uid: None,
        };
        let out = tool("write")
            .call(json!({ "path": "a/b.txt", "content": "hello world" }), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        let out = tool("edit")
            .call(
                json!({ "path": "a/b.txt", "old": "world", "new": "there" }),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        let out = tool("read").call(json!({ "path": "a/b.txt" }), &ctx).await;
        assert_eq!(out.content, "hello there");
        let out = tool("read")
            .call(json!({ "path": "../outside" }), &ctx)
            .await;
        assert!(out.is_error);
        // SAFETY: the variable is only read by the child spawned below.
        unsafe { std::env::set_var("VF_HARNESS_API_KEY", "sk-fictional") };
        let out = tool("bash").call(json!({ "command": "printf %s \"${VF_HARNESS_API_KEY:-unset}\"; cat; echo err >&2" }), &ctx).await;
        assert!(out.content.starts_with("unset"), "{}", out.content);
        assert!(out.content.contains("[stderr]\nerr"), "{}", out.content);
        assert!(out.content.ends_with("[exit 0]"), "{}", out.content);
        let out = tool("bash")
            .call(json!({ "command": "exit 3" }), &ctx)
            .await;
        assert!(out.is_error);
    }

    #[test]
    fn read_window_rejects_offset_and_limit_below_one() {
        let cases = [
            (json!({}), Ok((1, None))),
            (json!({ "offset": null, "limit": null }), Ok((1, None))),
            (json!({ "offset": 3, "limit": 2 }), Ok((3, Some(2)))),
            (json!({ "offset": 0 }), Err("offset must be >= 1")),
            (json!({ "offset": -4 }), Err("offset must be >= 1")),
            (json!({ "offset": "2" }), Err("offset must be >= 1")),
            (json!({ "limit": 0 }), Err("limit must be >= 1")),
            (json!({ "limit": -1 }), Err("limit must be >= 1")),
            (json!({ "limit": 1.5 }), Err("limit must be >= 1")),
        ];
        for (args, want) in cases {
            let got = ReadWindow::parse(&args)
                .map(|w| (w.offset, w.limit))
                .map_err(|out| out.content);
            assert_eq!(got, want.map_err(str::to_owned), "{args}");
        }
    }

    #[test]
    fn read_window_pages_lines_and_cuts_long_lines_on_char_boundaries() {
        let numbered = |range: std::ops::RangeInclusive<usize>| -> String {
            range.map(|n| format!("{n}\n")).collect()
        };
        let long = numbered(1..=2340);
        let wide = "x".repeat(100) + "\n";
        let wide_file = wide.repeat(400);
        let short = numbered(1..=120);
        let han = "\u{4e2d}".repeat(READ_BYTES);
        let window = |offset, limit| ReadWindow { offset, limit };
        let cases: Vec<(&str, ReadWindow, &str, Result<String, String>)> = vec![
            (
                "small file whole",
                window(1, None),
                "a\nb",
                Ok("a\nb".into()),
            ),
            ("empty file", window(1, None), "", Ok(String::new())),
            (
                "default 500 lines",
                window(1, None),
                &long,
                Ok(numbered(1..=500)
                    + "[Showing lines 1-500 of 2340. Pass offset=501 to read more.]"),
            ),
            (
                "explicit page",
                window(501, Some(3)),
                &long,
                Ok(numbered(501..=503)
                    + "[Showing lines 501-503 of 2340. Pass offset=504 to read more.]"),
            ),
            (
                "last partial page",
                window(2339, Some(10)),
                &long,
                Ok(numbered(2339..=2340)),
            ),
            (
                "offset alone reads to the end",
                window(2, None),
                "a\nb\nc",
                Ok("b\nc".into()),
            ),
            (
                "one line page",
                window(1, Some(1)),
                "a\nb",
                Ok("a\n[Showing lines 1-1 of 2. Pass offset=2 to read more.]".into()),
            ),
            (
                "offset past the end",
                window(500, None),
                &short,
                Err("offset 500 exceeds file length (120 lines)".into()),
            ),
            (
                "default byte limit",
                window(1, None),
                &wide_file,
                Ok(wide.repeat(324)
                    + "[Showing lines 1-324 of 400 within the 32768 byte limit. Pass offset=325 to read more.]"),
            ),
            (
                "explicit byte limit",
                window(1, Some(1000)),
                &wide_file,
                Ok(wide.repeat(400)),
            ),
            (
                "multibyte line over the default limit",
                window(1, None),
                &han,
                Ok("\u{4e2d}".repeat(10922)
                    + "\n[Showing the first 32766 of 98304 bytes of line 1. Read the rest of this line with bash.]"),
            ),
            (
                "multibyte line over the explicit limit",
                window(1, Some(1)),
                &han,
                Ok("\u{4e2d}".repeat(21845)
                    + "\n[Showing the first 65535 of 98304 bytes of line 1. Read the rest of this line with bash.]"),
            ),
        ];
        for (name, window, text, want) in cases {
            let got = window.apply(text).map_err(|out| out.content);
            assert_eq!(got, want, "{name}");
        }
    }

    #[tokio::test]
    async fn read_tool_takes_offset_and_limit_on_both_file_paths() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().canonicalize().unwrap();
        let file = workspace.join("lines.txt");
        std::fs::write(&file, "one\ntwo\nthree\n").unwrap();
        let ctx = ToolCtx {
            caller_env: None,
            workspace: workspace.clone(),
            run: RunPolicy::HOST,
            session_uid: None,
        };
        let policy =
            with_default_denials(&SandboxPolicy::workspace_write(workspace.to_str().unwrap()))
                .unwrap();
        let want = "two\n[Showing lines 2-2 of 3. Pass offset=3 to read more.]";
        let out = tool("read")
            .call(
                json!({ "path": "lines.txt", "offset": 2, "limit": 1 }),
                &ctx,
            )
            .await;
        assert_eq!((out.is_error, out.content.as_str()), (false, want));
        let args = json!({ "offset": 2, "limit": 1 });
        let out = run_file_once("read", &args, &workspace, &policy, &file, false).await;
        assert_eq!((out.is_error, out.content.as_str()), (false, want));
        let out = tool("read")
            .call(json!({ "path": "lines.txt", "limit": 0 }), &ctx)
            .await;
        assert_eq!(
            (out.is_error, out.content.as_str()),
            (true, "limit must be >= 1")
        );
        let args = json!({ "offset": 9 });
        let out = run_file_once("read", &args, &workspace, &policy, &file, false).await;
        assert_eq!(
            (out.is_error, out.content.as_str()),
            (true, "offset 9 exceeds file length (3 lines)")
        );
    }

    #[test]
    fn capture_keeps_start_and_end_and_counts_what_it_drops() {
        let cases: [(&[&str], usize, &str); 5] = [
            (&["abc"], 8, "abc"),
            // The half mark falls inside the three bytes of the middle character.
            (&["a\u{4e2d}b"], 6, "a\u{4e2d}b"),
            (&["abcd", "efgh"], 8, "abcdefgh"),
            (&["abcdefghij"], 4, "ab\n[truncated 6 bytes]\nij"),
            (&["ab", "cdef", "ghij"], 5, "ab\n[truncated 5 bytes]\nhij"),
        ];
        for (chunks, limit, want) in cases {
            let mut capture = Capture {
                head: Vec::new(),
                tail: VecDeque::new(),
                total: 0,
                limit,
            };
            for chunk in chunks {
                capture.push(chunk.as_bytes());
            }
            assert!(capture.head.len() + capture.tail.len() <= limit);
            assert_eq!(capture.text(), want, "{chunks:?} limit {limit}");
        }
    }

    #[tokio::test]
    async fn bash_drains_and_truncates_output_far_over_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolCtx {
            caller_env: None,
            workspace: dir.path().to_path_buf(),
            run: RunPolicy::HOST,
            session_uid: None,
        };
        // 8 MiB on each stream. Without concurrent draining the child blocks on a full pipe.
        let out = tool("bash")
            .call(
                json!({
                    "command": "yes o | head -c 8388608; yes e | head -c 8388608 >&2",
                    "timeout_ms": 60000
                }),
                &ctx,
            )
            .await;
        let start: String = out.content.chars().take(200).collect();
        assert!(!out.is_error, "{start}");
        assert!(out.content.ends_with("[exit 0]"));
        let dropped = 8 * 1024 * 1024 - STREAM_LIMIT;
        let marker = format!("\n[truncated {dropped} bytes]\n");
        assert_eq!(out.content.matches(&marker).count(), 2);
        assert!(out.content.len() <= 2 * STREAM_LIMIT + 2 * marker.len() + 64);
        let (stdout, stderr) = out.content.split_once("\n[stderr]\n").unwrap();
        assert!(stdout.starts_with("o\no\n") && stdout.ends_with("o\n"));
        assert!(stderr.starts_with("e\ne\n"));
    }

    #[tokio::test]
    async fn confined_read_refuses_a_file_over_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().canonicalize().unwrap();
        let policy =
            with_default_denials(&SandboxPolicy::workspace_write(workspace.to_str().unwrap()))
                .unwrap();
        let fits = workspace.join("fits.txt");
        let large = workspace.join("large.txt");
        std::fs::write(&fits, vec![b'a'; 1024]).unwrap();
        std::fs::write(&large, vec![b'a'; FILE_LIMIT + 1]).unwrap();
        let out = run_file_once("read", &json!({}), &workspace, &policy, &fits, false).await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content.len(), 1024);
        let out = run_file_once("read", &json!({}), &workspace, &policy, &large, false).await;
        assert!(out.is_error);
        assert_eq!(
            out.content,
            format!("file is larger than {FILE_LIMIT} bytes")
        );
    }

    /// A workspace with the pipe `pipe`, which no process has open, and the link `pipe-link` to it.
    #[cfg(unix)]
    fn pipe_workspace() -> (tempfile::TempDir, ToolCtx) {
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().canonicalize().unwrap();
        let pipe = workspace.join("pipe");
        let raw = std::ffi::CString::new(pipe.as_os_str().as_bytes()).unwrap();
        // SAFETY: The path is a live C string.
        assert_eq!(unsafe { libc::mkfifo(raw.as_ptr(), 0o600) }, 0);
        std::os::unix::fs::symlink(&pipe, workspace.join("pipe-link")).unwrap();
        let ctx = ToolCtx {
            caller_env: None,
            workspace,
            run: RunPolicy::HOST,
            session_uid: None,
        };
        (dir, ctx)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_tools_refuse_a_pipe_and_a_link_to_it() {
        let (_dir, ctx) = pipe_workspace();
        for name in ["read", "edit", "write"] {
            for path in ["pipe", "pipe-link"] {
                let args = json!({ "path": path, "old": "a", "new": "b", "content": "x" });
                let out = tool(name).call(args, &ctx).await;
                assert!(out.is_error, "{name} {path}: {}", out.content);
                assert!(
                    out.content.ends_with("expected a regular file"),
                    "{name} {path}: {}",
                    out.content
                );
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_sends_nothing_to_a_pipe_with_a_reader() {
        use std::io::Read;
        use std::os::unix::fs::OpenOptionsExt;
        let (_dir, ctx) = pipe_workspace();
        let mut reader = std::fs::File::options()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(ctx.workspace.join("pipe"))
            .unwrap();
        let out = tool("write")
            .call(json!({ "path": "pipe", "content": "x" }), &ctx)
            .await;
        assert!(out.is_error, "{}", out.content);
        assert!(
            out.content.ends_with("expected a regular file"),
            "{}",
            out.content
        );
        assert_eq!(reader.read(&mut [0u8; 1]).unwrap(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn confined_file_tools_refuse_a_pipe() {
        let (_dir, ctx) = pipe_workspace();
        let policy = with_default_denials(&SandboxPolicy::workspace_write(
            ctx.workspace.to_str().unwrap(),
        ))
        .unwrap();
        let pipe = ctx.workspace.join("pipe");
        let args = json!({ "old": "a", "new": "b", "content": "x" });
        for name in ["read", "edit", "write"] {
            let out = run_file_once(name, &args, &ctx.workspace, &policy, &pipe, false).await;
            assert!(out.is_error, "{name}: {}", out.content);
            assert!(
                out.content.ends_with("expected a regular file"),
                "{name}: {}",
                out.content
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_tools_follow_a_link_to_a_regular_file() {
        let (_dir, ctx) = pipe_workspace();
        let file = ctx.workspace.join("file.txt");
        let link = ctx.workspace.join("link_ok");
        std::fs::write(&file, "one").unwrap();
        std::os::unix::fs::symlink(&file, &link).unwrap();
        for (name, args, want) in [
            ("read", json!({ "path": "link_ok" }), "one"),
            (
                "edit",
                json!({ "path": "link_ok", "old": "one", "new": "three" }),
                "three",
            ),
            // Shorter than the text before it, so a missing truncation shows.
            (
                "write",
                json!({ "path": "link_ok", "content": "two" }),
                "two",
            ),
        ] {
            let out = tool(name).call(args, &ctx).await;
            assert!(!out.is_error, "{name}: {}", out.content);
            assert_eq!(std::fs::read_to_string(&file).unwrap(), want, "{name}");
        }
        assert!(link.symlink_metadata().unwrap().is_symlink());
        let out = tool("read").call(json!({ "path": "link_ok" }), &ctx).await;
        assert_eq!(out.content, "two");
    }

    #[tokio::test]
    async fn file_tools_report_system_errors_for_unreadable_paths() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().canonicalize().unwrap();
        std::fs::create_dir(workspace.join("dir")).unwrap();
        std::fs::write(workspace.join("binary"), [0xff, 0xfe]).unwrap();
        let ctx = ToolCtx {
            caller_env: None,
            workspace: workspace.clone(),
            run: RunPolicy::HOST,
            session_uid: None,
        };
        for path in ["dir", "missing", "binary"] {
            let target = workspace.join(path);
            let err = std::fs::read_to_string(&target).unwrap_err();
            let want = format!("read {}: {err}", target.display());
            for name in ["read", "edit"] {
                let args = json!({ "path": path, "old": "a", "new": "b" });
                let out = tool(name).call(args, &ctx).await;
                assert!(out.is_error, "{name} {path}");
                assert_eq!(out.content, want, "{name}");
            }
        }
        let target = workspace.join("dir");
        let err = std::fs::write(&target, "x").unwrap_err();
        let out = tool("write")
            .call(json!({ "path": "dir", "content": "x" }), &ctx)
            .await;
        assert!(out.is_error);
        assert_eq!(out.content, format!("write {}: {err}", target.display()));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dangling_symlink_cannot_write_outside_workspace() {
        let outside = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let target = outside.path().join("pwned.txt");
        std::os::unix::fs::symlink(&target, dir.path().join("evil")).unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("out")).unwrap();
        let ctx = ToolCtx {
            caller_env: None,
            workspace: dir.path().to_path_buf(),
            run: RunPolicy::HOST,
            session_uid: None,
        };
        for path in ["evil", "out/new.txt"] {
            let out = tool("write")
                .call(json!({ "path": path, "content": "x" }), &ctx)
                .await;
            assert!(out.is_error, "{path}: {}", out.content);
        }
        assert!(!target.exists());
        assert!(!outside.path().join("new.txt").exists());
        assert!(resolve(dir.path(), "inner/./new.txt").is_ok());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_kills_background_grandchildren_when_the_call_ends() {
        let dir = tempfile::tempdir().unwrap();
        for fifo in ["hold", "done"] {
            let made = std::process::Command::new("mkfifo")
                .arg(dir.path().join(fifo))
                .status()
                .unwrap();
            assert!(made.success());
        }
        // The background process blocks on `hold`, which never gets a writer, and is the only
        // writer of `done` once the shell lets go of it. So `done` reads to its end exactly when
        // that process has exited. The shell sends the reader its byte before it starts that
        // process.
        let done = read_fifo_to_end(dir.path().join("done"));
        let ctx = ToolCtx {
            caller_env: None,
            workspace: dir.path().to_path_buf(),
            run: RunPolicy::HOST,
            session_uid: None,
        };
        let out = tool("bash")
            .call(
                json!({ "command": "exec 3>done; printf x >&3; cat hold >/dev/null 2>&1 & exec 3>&-; echo $!" }),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        struct PidGuard(Option<i32>);
        impl Drop for PidGuard {
            fn drop(&mut self) {
                if let Some(pid) = self.0.filter(|&id| id > 1) {
                    // SAFETY: `pid` is the background child captured by the test, guarded to > 1.
                    unsafe { libc::kill(pid, libc::SIGKILL) };
                }
            }
        }
        let pid = out.content.lines().next().unwrap().trim().to_owned();
        let mut guard = PidGuard(pid.parse::<i32>().ok());
        let rest = tokio::time::timeout(Duration::from_secs(30), done)
            .await
            .unwrap_or_else(|_| panic!("background process {pid} survived the call"))
            .unwrap()
            .unwrap();
        guard.0 = None;
        assert!(rest.is_empty());
    }

    /// Reads `fifo` on a blocking thread and sends what follows its first byte once every writer
    /// has closed it. The writer under test sends that byte right after it opens the fifo. The
    /// read end opens beside a writer of its own before this returns, so no `open` on either
    /// side waits for the other end, and that writer closes once the byte arrives. A nonblocking
    /// reader opened first lets that writer open without waiting.
    #[cfg(unix)]
    fn read_fifo_to_end(fifo: PathBuf) -> tokio::sync::oneshot::Receiver<std::io::Result<Vec<u8>>> {
        use std::io::Read;
        use std::os::unix::fs::OpenOptionsExt;
        let (tx, rx) = tokio::sync::oneshot::channel();
        let opened = (|| {
            let probe = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&fifo)?;
            let held = std::fs::OpenOptions::new().write(true).open(&fifo)?;
            let reader = std::fs::File::open(&fifo)?;
            drop(probe);
            Ok((reader, held))
        })();
        std::thread::spawn(move || {
            let read = opened.and_then(|(mut reader, held): (std::fs::File, std::fs::File)| {
                reader.read_exact(&mut [0u8; 1])?;
                drop(held);
                let mut rest = Vec::new();
                reader.read_to_end(&mut rest).map(|_| rest)
            });
            let _ = tx.send(read);
        });
        rx
    }
}
