//! Headless front end: one prompt, one run, one exit code. Stdout carries the answer, or one
//! JSON event per line with `--format json`, and stderr tool names and errors. Nobody can answer
//! the run, so an approval it asks for denies the call, cancels the run and exits with `3`.

use std::collections::BTreeMap;
use std::sync::Arc;
use serde::{Deserialize, Serialize};

use std::io::{IsTerminal, Read};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncWrite, AsyncWriteExt};
use tokio::time::Instant;
use vf_harness_proto::events::{ContentPart, ServerEvent};
use vf_harness_proto::fold::{RunFold, RunUpdate};
use vf_harness_proto::tree::{NodeKind, OpId, SessionAddr};

use crate::builtin::guard::PermissionMode;
use crate::kernel::model::{Effort, ModelCatalog, ModelChoice};
use crate::kernel::{Cursor, EventStream, HostInjection, HostOverlay, KernelError, PathSnapshot, SessionKernel};

/// The longest prompt read from stdin, in bytes.
pub const MAX_STDIN_PROMPT: usize = 4 << 20;
/// How long a cancelled run may take to close before the front end stops waiting.
const DRAIN: Duration = Duration::from_secs(5);

/// Resolves with 130 on SIGINT and 143 on SIGTERM. A second signal ends the process at once.
#[cfg(unix)]
pub fn shutdown_signal() -> std::io::Result<impl Future<Output = u8>> {
    use tokio::signal::unix::{SignalKind, signal};
    let (mut int, mut term) = (signal(SignalKind::interrupt())?, signal(SignalKind::terminate())?);
    Ok(async move {
        let code = tokio::select! { _ = int.recv() => 130, _ = term.recv() => 143 };
        tokio::spawn(async move {
            std::process::exit(tokio::select! { _ = int.recv() => 130, _ = term.recv() => 143 })
        });
        code
    })
}

#[cfg(not(unix))]
pub fn shutdown_signal() -> std::io::Result<impl Future<Output = u8>> {
    Ok(async {
        let _ = tokio::signal::ctrl_c().await;
        130
    })
}

/// Saves the final search checkpoint and reports errors on stderr.
pub async fn persist_search_index(kernel: SessionKernel, host: &str) {
    let result = tokio::task::spawn_blocking(move || kernel.persist_search_index()).await;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(err)) => eprintln!("vesperforge-harness {host}: persist search index: {err}"),
        Err(err) => eprintln!("vesperforge-harness {host}: persist search index: {err}"),
    }
}

/// A new session, `<uid>` (its active branch) or `<uid>_<branch>`, or the latest session
/// outside a team that works in the workspace.
#[derive(Default, Deserialize, Serialize)]
pub enum Target {
    #[default]
    New,
    Resume(String),
    Continue,
}

#[derive(Default, Deserialize, Serialize)]
pub struct RunArgs {
    /// `-C`, which a resumed session must work in. `None` is the current directory.
    pub workspace: Option<PathBuf>,
    pub target: Target,
    pub prompt: String,
    pub model: Option<String>,
    pub effort: Option<Effort>,
    /// An explicit mode, which replaces the mode of a resumed session.
    pub permission: Option<PermissionMode>,
    pub json: bool,
    pub max_turns: Option<NonZeroUsize>,
    pub timeout: Option<Duration>,
}

/// The prompt of the `PROMPT` argument. `-`, or no argument when stdin is not a terminal, reads
/// up to `MAX_STDIN_PROMPT` bytes of UTF-8 from stdin. Any other argument never reads stdin, so
/// a parent that leaves stdin open cannot block the run.
pub fn read_prompt(arg: Option<String>) -> Result<String, String> {
    let prompt = match arg {
        Some(prompt) if prompt != "-" => prompt,
        None if std::io::stdin().is_terminal() => return Err("give a PROMPT or pipe one".into()),
        _ => {
            let (mut bytes, limit) = (Vec::new(), MAX_STDIN_PROMPT as u64 + 1);
            let read = std::io::stdin().lock().take(limit).read_to_end(&mut bytes);
            read.map_err(|err| format!("stdin: {err}"))?;
            if bytes.len() > MAX_STDIN_PROMPT {
                return Err("the prompt on stdin is longer than 4 MiB".into());
            }
            String::from_utf8(bytes).map_err(|_| "the prompt on stdin is not UTF-8")?
        }
    };
    if prompt.trim().is_empty() { Err("the prompt is empty".into()) } else { Ok(prompt) }
}

/// An exit code with the code and message of its error.
#[derive(Clone)]
struct Failure(u8, String, String);

impl From<KernelError> for Failure {
    fn from(err: KernelError) -> Self {
        Self(if matches!(err, KernelError::Invalid(_)) { 2 } else { 1 }, err.code().into(), err.to_string())
    }
}

fn invalid(message: &str) -> Failure {
    Failure(2, "invalid".into(), message.into())
}

/// What `run_finished` reports.
#[derive(Default)]
struct End {
    text: String,
    usage: Option<[u64; 4]>,
    error: Option<Failure>,
}

pub(super) trait RunOutput {
    async fn write(&mut self, to_err: bool, bytes: &str);
}

impl<O: AsyncWrite + Unpin, E: AsyncWrite + Unpin> RunOutput for (O, E) {
    async fn write(&mut self, to_err: bool, text: &str) {
        let _ = if to_err {
            self.1.write_all(text.as_bytes()).await.and(self.1.flush().await)
        } else {
            self.0.write_all(text.as_bytes()).await.and(self.0.flush().await)
        };
    }
}

struct Output<T> {
    target: T,
    json: bool,
    /// A segment committed, so the next text starts on its own line.
    split: bool,
    line_start: bool,
}

impl<T: RunOutput> Output<T> {
    /// A closed stdout or stderr must not keep the run from closing cleanly.
    async fn write(&mut self, to_err: bool, text: &str) {
        self.target.write(to_err, text).await;
    }

    async fn answer(&mut self, text: &str) {
        if !text.is_empty() {
            if std::mem::take(&mut self.split) && !self.line_start { self.write(false, "\n").await; }
            self.write(false, text).await;
            self.line_start = text.ends_with('\n');
        }
    }

    async fn finish(&mut self, run: Option<(&SessionAddr, i64)>, status: &str, end: End) -> u8 {
        let code = end.error.as_ref().map_or(0, |fail| fail.0);
        if self.json {
            let usage = end.usage.map(|[input, output, cache_read, cache_write]| {
                json!({"input": input, "output": output, "cache_read": cache_read, "cache_write": cache_write})
            });
            let mut line = json!({"type": "run_finished", "status": status, "exit_code": code, "text": end.text, "usage": usage});
            if let Some((addr, run)) = run {
                (line["session_uid"], line["branch_id"], line["run_id"]) = (json!(addr.session), json!(addr.branch), json!(run));
            }
            if let Some(Failure(_, kind, message)) = end.error {
                line["error"] = json!({"code": kind, "message": message});
            }
            self.write(false, &format!("{line}\n")).await;
        } else {
            if !self.line_start { self.write(false, "\n").await; }
            if let Some(Failure(_, kind, message)) = end.error {
                self.write(true, &format!("vesperforge-harness run: {kind}: {message}\n")).await;
            }
        }
        code
    }
}

/// Runs `args.prompt` to its end and returns the exit code. `shutdown` resolves with the exit
/// code of a signal, which cancels the run.
pub async fn run<O, E>(kernel: SessionKernel, args: RunArgs, out: O, err: E, shutdown: impl Future<Output = u8>) -> u8
where
    O: AsyncWrite + Unpin,
    E: AsyncWrite + Unpin,
{
    run_to(kernel, args, (out, err), shutdown, None, None).await
}

pub(super) async fn run_to(
    kernel: SessionKernel,
    args: RunArgs,
    target: impl RunOutput,
    shutdown: impl Future<Output = u8>,
    cwd: Option<PathBuf>,
    caller_env: Option<Arc<BTreeMap<String, String>>>,
) -> u8 {
    let kernel = kernel.with_host_capabilities(crate::kernel::HostCapabilities::HEADLESS_CLI);
    let (split, line_start) = (false, true);
    let mut io = Output { target, json: args.json, split, line_start };
    let forwarded = caller_env.is_some();
    tokio::pin!(shutdown);
    let opened = tokio::select! {
        opened = open(&kernel, &args, cwd, caller_env) => opened,
        code = &mut shutdown => return io.finish(None, "aborted", End {
            error: Some(Failure(code, "aborted".into(), "a signal stopped the run".into())),
            ..End::default()
        }).await,
    };
    let (overlay, started) = match opened {
        Ok(opened) => opened,
        Err(fail) => return io.finish(None, "failed", End { error: Some(fail), ..End::default() }).await,
    };
    let code = drive(&kernel, &args, overlay.addr().clone(), started, &mut io, shutdown, forwarded).await;
    if let Err(err) = kernel.stop_all_jobs(&overlay.addr().session).await {
        io.write(true, &format!("vesperforge-harness run: stop jobs: {err}\n")).await;
    }
    overlay.close();
    persist_search_index(kernel, "run").await;
    code
}

/// The workspace, the branch state before the prompt, its events and the run.
type Started = (PathBuf, PathSnapshot, EventStream, i64);

/// Opens a session or attaches to the one the run continues, then starts the run.
async fn open(
    kernel: &SessionKernel,
    args: &RunArgs,
    cwd: Option<PathBuf>,
    caller_env: Option<Arc<BTreeMap<String, String>>>,
) -> Result<(HostOverlay, Started), Failure> {
    let raw = args.workspace.clone().or(cwd).map_or_else(std::env::current_dir, Ok);
    let raw = raw.map_err(|err| invalid(&format!("current directory: {err}")))?;
    let workspace = kernel.validate_workspace(&raw).map_err(Failure::from);
    kernel.ensure_dynamic_models().await;
    let (owner, _) = tokio::sync::watch::channel(());
    let spec = match &args.target {
        Target::New => None,
        Target::Resume(spec) => Some(spec.clone()),
        Target::Continue => Some(kernel.latest_solo_session_in_workspace(&workspace.clone()?)?.ok_or_else(|| {
            Failure(1, "not_found".into(), "no session to continue in this workspace".into())
        })?),
    };
    let (overlay, workspace) = match spec {
        None => {
            let workspace = workspace?;
            let host = HostInjection { caller_env, ..HostInjection::default() };
            let (addr, overlay) = kernel.open_host(workspace.clone(), host, Some(owner)).await?;
            if let Some(mode) = args.permission {
                kernel.set_permission_mode(&addr.session, kernel.honest_mode(mode))?;
            }
            select(kernel, &addr, args)?;
            (overlay, workspace)
        }
        Some(spec) => {
            let target = kernel.resolve_resume_target(&spec)?;
            let workspace = args.workspace.as_ref().map(|_| workspace).transpose()?;
            if workspace.is_some_and(|ws| ws != target.workspace && Some(&ws) != target.source.as_ref()) {
                return Err(invalid("the session works in another workspace"));
            }
            if let Some(mode) = args.permission {
                kernel.set_permission_mode(&target.addr.session, kernel.honest_mode(mode))?;
            }
            select(kernel, &target.addr, args)?;
            let host = HostInjection { caller_env, ..HostInjection::default() };
            (kernel.attach_host(&target.addr, host, Some(owner), false).await?.overlay, target.workspace)
        }
    };
    let overlay = overlay.expect("a scoped host has an overlay");
    let (snapshot, events) = (kernel.snapshot(overlay.addr())?, kernel.subscribe_with_mode(overlay.addr(), Cursor::Live, vf_harness_proto::events::PayloadMode::Full)?);
    let op = OpId(format!("cli:{}", uuid::Uuid::new_v4().simple()));
    let content = vec![ContentPart::Text { text: args.prompt.clone() }];
    let ack = kernel.prompt_host_with_limit(&overlay, op, content, args.max_turns)?;
    let run = ack.run.ok_or_else(|| Failure(1, "conflict".into(), "the prompt started no run".into()))?;
    Ok((overlay, (workspace, snapshot, events, run)))
}

/// Records an explicit model or effort on an idle branch. A launch model the catalog does not
/// publish is the only model, so only an effort needs a public catalog.
fn select(kernel: &SessionKernel, addr: &SessionAddr, args: &RunArgs) -> Result<(), Failure> {
    let public = kernel.model_catalog().is_some_and(ModelCatalog::is_public);
    if public && (args.model.is_some() || args.effort.is_some()) {
        kernel.select_branch_model(addr, ModelChoice { model: args.model.clone(), effort: args.effort })?;
    } else if args.effort.is_some() {
        return Err(invalid("--effort needs a model the endpoint lists"));
    }
    Ok(())
}

async fn drive(
    kernel: &SessionKernel,
    args: &RunArgs,
    addr: SessionAddr,
    (workspace, snapshot, mut events, run): Started,
    io: &mut Output<impl RunOutput>,
    shutdown: impl Future<Output = u8>,
    forwarded: bool,
) -> u8 {
    if io.json {
        let mut line = json!({"type": "run_started", "session_uid": addr.session, "branch_id": addr.branch,
            "run_id": run, "workspace": workspace, "permission_mode": snapshot.permissions.map(|p| p.mode)});
        // A model the catalog does not publish may be a local path, which never leaves the host.
        let public = kernel.model_catalog().is_some_and(ModelCatalog::is_public);
        if let Some(selection) = snapshot.selection.filter(|_| public) {
            (line["model"], line["effort"]) = (json!(selection.model), json!(selection.effort));
        }
        io.write(false, &format!("{line}\n")).await;
    }
    let (mut stop, mut fold, mut end) = (None::<u8>, RunFold::default(), End::default());
    let timer = tokio::time::sleep(args.timeout.unwrap_or(DRAIN));
    tokio::pin!(timer, shutdown);
    // The first stop cancels the run and leaves it `DRAIN` to close.
    let cancel = |code: u8, stop: &mut Option<u8>| {
        *stop = Some(code);
        let _ = kernel.cancel_run(run);
        Instant::now() + DRAIN
    };
    while fold.phase().is_none() {
        let env = tokio::select! {
            env = events.next() => env,
            () = &mut timer, if args.timeout.is_some() || stop.is_some() => match stop {
                Some(_) => break,
                None => { timer.as_mut().reset(cancel(124, &mut stop)); continue }
            },
            code = &mut shutdown, if stop.is_none() => {
                if forwarded {
                    timer.as_mut().reset(cancel(code, &mut stop));
                } else {
                    stop = Some(code);
                    kernel.begin_shutdown();
                    timer.as_mut().reset(Instant::now() + DRAIN);
                }
                continue;
            }
        };
        let Some(env) = env else {
            if stop.is_none() {
                kernel.cancel_run_and_wait(run).await;
            }
            break;
        };
        if env.run != Some(run) { continue; }
        let update = fold.observe(run, env.seq, &env.ev);
        let stale_delta = matches!(
            env.ev,
            ServerEvent::TokenDelta { .. }
                | ServerEvent::ReasoningDelta { .. }
                | ServerEvent::ToolCallDraft { .. }
        ) && matches!(update, RunUpdate::None);
        if io.json && !stale_delta {
            io.write(false, &format!("{}\n", serde_json::to_string(&env.ev).unwrap_or_default())).await;
        }
        if let RunUpdate::Text(text, retry) = update && !io.json {
            io.split |= retry;
            io.answer(text).await;
        }
        match env.ev {
            ServerEvent::Error { code, .. } if code == "node_body_unavailable" => {
                kernel.cancel_run_and_wait(run).await;
                stop = None;
                break;
            }
            ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::Assistant => {
                io.split = true;
                end.text = node.body;
            }
            ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::ToolCall && !io.json => {
                let tool = node.meta.as_ref().and_then(|m| m.get("tool")).and_then(Value::as_str);
                io.write(true, &format!("[tool] {}\n", tool.unwrap_or_default())).await;
            }
            // The driver records the denial in the same transaction as the request.
            ServerEvent::ApprovalRequested { .. } if stop.is_none() => {
                timer.as_mut().reset(cancel(3, &mut stop))
            }
            _ => {}
        }
    }
    if fold.phase().is_some() && fold.spawned_subtask() {
        match kernel.subtask_usage(&addr, run) {
            Ok(usage) => fold.add_subtask_usage([usage.input, usage.output, usage.cache_read, usage.cache_write]),
            Err(err) => eprintln!("vesperforge-harness run: cannot read subtask usage: {err}"),
        }
    }
    let exit = fold.exit(stop);
    end.usage = fold.usage();
    end.error = exit.error.map(|(kind, message)| Failure(exit.code, kind.into(), message.into()));
    let status = exit.status;
    io.finish(Some((&addr, run)), status, end).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ext::{BoxFuture, Registry};
    use crate::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
    use crate::kernel::{KernelConfig, db};
    use std::sync::Arc;
    use vf_harness_proto::events::{Envelope, RunPhase};

    struct UnusedModel;

    impl Model for UnusedModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            panic!("the replay fixture must not call a model")
        }
    }

    #[tokio::test(start_paused = true)]
    async fn higher_epoch_separates_retry_output_and_drops_late_deltas() {
        let fixture = tempfile::tempdir().unwrap();
        let data_dir = fixture.path().join("data");
        let workspace = fixture.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        let workspace = workspace.canonicalize().unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: data_dir.clone(),
            model: Arc::new(UnusedModel),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        let snapshot = kernel.snapshot(&addr).unwrap();
        let db = db::open(&data_dir.join("harness.sqlite")).unwrap();
        let run = 10;
        let state = |epoch, phase| ServerEvent::RunState {
            session_uid: addr.session.clone(),
            branch_id: addr.branch.clone(),
            run_id: run,
            epoch,
            phase,
            turn_key: None,
            resume_turn_key: None,
        };
        let delta = |epoch, delta: &str| ServerEvent::TokenDelta {
            session_uid: addr.session.clone(),
            branch_id: addr.branch.clone(),
            run_id: run,
            epoch,
            delta: delta.to_owned(),
        };
        let commit: ServerEvent = serde_json::from_value(json!({
            "type": "node_committed", "session_uid": addr.session, "branch_id": addr.branch,
            "node": {
                "id": 3, "session_uid": addr.session, "kind": "assistant", "body": "Complete answer",
                "created_ms": 1
            }
        }))
        .unwrap();

        for (case, first_retry_delta) in [None, Some("Complete")].into_iter().enumerate() {
            let cursor: i64 = db
                .query_row("SELECT COALESCE(MAX(seq), 0) FROM change_log", [], |row| {
                    row.get(0)
                })
                .unwrap();
            let mut events = vec![
                state(1, RunPhase::Running),
                delta(1, "Half a draft"),
                state(2, RunPhase::Running),
                delta(1, " late"),
            ];
            events.extend(first_retry_delta.map(|text| delta(2, text)));
            events.extend([commit.clone(), state(2, RunPhase::Done)]);
            // Replay a fixed event sequence through the same subscription and driver as the CLI.
            for (index, ev) in events.into_iter().enumerate() {
                let env = Envelope {
                    addr: addr.clone(),
                    run: Some(run),
                    seq: None,
                    ev,
                };
                db.execute(
                    "INSERT INTO change_log (session_id, op_id, payload_json)
                     SELECT id, ?2, ?3 FROM session WHERE uid = ?1",
                    rusqlite::params![
                        addr.session,
                        format!("fixture:{case}:{index}"),
                        serde_json::to_string(&env).unwrap()
                    ],
                )
                .unwrap();
            }
            let events = kernel
                .subscribe(&addr, Cursor::After(u64::try_from(cursor).unwrap()))
                .unwrap();
            let mut io = Output {
                target: (Vec::new(), Vec::new()),
                json: false,
                split: false,
                line_start: true,
            };
            let code = drive(
                &kernel,
                &RunArgs::default(),
                addr.clone(),
                (workspace.clone(), snapshot.clone(), events, run),
                &mut io,
                std::future::pending(),
                false,
            )
            .await;
            assert_eq!(code, 0);
            assert_eq!(io.target.0, b"Half a draft\nComplete answer\n");
            assert!(io.target.1.is_empty());
        }
    }
}
