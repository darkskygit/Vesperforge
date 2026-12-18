//! `vesperforge-harness`: one binary, four modes.
//!
//! `serve` runs the HTTP front end, `acp` the stdio front end, `run` one headless prompt and
//! `js-worker` the plugin worker.
//! Stdout belongs to the protocol of the mode. Logs go to stderr.

use std::ffi::OsString;
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use vf_harness::builtin::{
    self,
    guard::PermissionMode,
    llm::AdapterModel,
    mcp::McpConfig,
};
use vf_harness::front::cli::{self, Target};
use vf_harness::front::daemon::{self, Daemon, InstanceOptions, Mode};
use vf_harness::front::web::AccessToken;
use vf_harness::kernel::model::Effort;
use vf_harness::kernel::{KernelConfig, Secret, SessionKernel};

const USAGE: &str = "usage: vesperforge-harness <serve | acp | js-worker> [options]
       vesperforge-harness run [options] [--] [PROMPT]
       vesperforge-harness --version

serve, acp and run options:
  --data-dir DIR            database and lock directory (default ~/.vesperforge/state/harness)
  --mcp-config FILE         trusted MCP configuration (default ~/.vesperforge/mcp.json)
  --base-url URL            model endpoint (default http://127.0.0.1:8080/v1)
  --model NAME              model ID (optional, repeat for pinned selectable IDs, once for run)
  --protocol NAME           responses, chat, anthropic or gemini (default responses)
  --permission-mode MODE    plan, ask, sandbox-auto or full-access (default sandbox-auto)
  --no-memory               disable project memory tools and prompt snapshots
  --streams N               model steps of team runs that run at once, shared fairly between
                            teams (default unbounded, for a backend that batches concurrent
                            streams)

serve and acp options:
  --max-model-calls N       model calls per run tree before a final summary (default unbounded)
  --max-tool-calls N        tool calls per run tree (default unbounded)

serve options:
  --listen ADDR             listen address (default 127.0.0.1:7878)
  --web-dir DIR             override the bundled web shell with this directory
  --default-workspace DIR   fallback workspace directory (default ~/.vesperforge/workspace)
  --service                 always use --default-workspace for default session cwd

run options:
  -C, --workspace DIR       workspace directory (default the current directory)
  --effort LEVEL            reasoning effort of the model
  --resume SESSION          continue the session <uid> or the branch <uid>_<branch>
  --continue                continue the latest session of the workspace
  --format FORMAT           text or json (default text)
  --max-turns N             model calls of the run, 1 to 256
  --timeout SECS            cancel the run after SECS seconds

run reads PROMPT from stdin when PROMPT is - or absent and stdin is not a terminal. It exits
with 0 when done, 1 on failure, 2 on bad input, 3 when a call needs approval, 4 at --max-turns,
5 when another client stops the run, 124 at --timeout and 130 or 143 on SIGINT or SIGTERM.
js-worker --timeout-ms MS [--max-interrupt-polls N] -- ENTRY runs a classic plugin script over stdio JSON-RPC.
acp speaks the Agent Client Protocol on stdin and stdout.
The model API key is read from VF_HARNESS_API_KEY.
With VF_HARNESS_TOKEN, API clients send Authorization: Bearer <token> and browsers sign in.
Without a token, serve listens only on a loopback address.";

/// Buffer between the stdio threads and the `acp` front end.
const PIPE_BYTES: usize = 64 * 1024;

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let Some(mode) = args.next() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let rest: Vec<OsString> = args.collect();
    match mode.to_str() {
        Some(name @ ("serve" | "acp" | "run")) => match Args::parse(rest, name) {
            Ok(args) if name == "serve" => serve(args),
            Ok(args) if name == "run" => run(args),
            Ok(args) => acp(args),
            Err(msg) => {
                eprintln!("vesperforge-harness {name}: {msg}\n\n{USAGE}");
                ExitCode::from(2)
            }
        },
        Some("--version") if rest.is_empty() => {
            println!("vesperforge-harness {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("js-worker") => js_worker(&rest),
        Some("help" | "-h" | "--help") => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn js_worker(args: &[OsString]) -> ExitCode {
    let mut timeout: Option<u64> = None;
    let mut max_interrupt_polls = vf_harness::js_worker::DEFAULT_MAX_INTERRUPT_POLLS;
    let mut iter = args.iter();
    let mut entry: Option<&OsString> = None;
    while let Some(arg) = iter.next() {
        if arg == "--" {
            entry = iter.next();
            if iter.next().is_some() {
                entry = None;
            }
            break;
        }
        match arg.to_str() {
            Some("--timeout-ms") => {
                timeout = iter
                    .next()
                    .and_then(|v| v.to_str())
                    .and_then(|v| v.parse::<u64>().ok())
                    .filter(|v| (1..=10_000).contains(v));
                if timeout.is_none() {
                    eprintln!(
                        "js-worker expects --timeout-ms between 1 and 10000 followed by -- ENTRY"
                    );
                    return ExitCode::from(2);
                }
            }
            Some("--max-interrupt-polls") => {
                let Some(polls) = iter
                    .next()
                    .and_then(|v| v.to_str())
                    .and_then(|v| v.parse::<u64>().ok())
                    .filter(|&v| v >= 1)
                else {
                    eprintln!("js-worker expects --max-interrupt-polls >= 1");
                    return ExitCode::from(2);
                };
                max_interrupt_polls = polls;
            }
            _ => {
                eprintln!(
                    "usage: vesperforge-harness js-worker --timeout-ms MS [--max-interrupt-polls N] -- ENTRY"
                );
                return ExitCode::from(2);
            }
        }
    }
    let (Some(timeout), Some(entry)) = (timeout, entry) else {
        eprintln!(
            "js-worker expects --timeout-ms between 1 and 10000 followed by -- ENTRY"
        );
        return ExitCode::from(2);
    };
    let result = vf_harness::js_worker::run(
        std::io::stdin().lock(),
        std::io::stdout().lock(),
        std::io::stderr().lock(),
        std::fs::File::open(entry),
        std::time::Duration::from_millis(timeout),
        max_interrupt_polls,
    );
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("js-worker: {err}");
            ExitCode::FAILURE
        }
    }
}

struct Args {
    listen: String,
    web_dir: Option<PathBuf>,
    data_dir: PathBuf,
    default_workspace: Option<PathBuf>,
    service: bool,
    base_url: String,
    models: Vec<String>,
    protocol: String,
    permission: PermissionMode,
    memory: bool,
    streams: Option<NonZeroUsize>,
    max_model_calls: Option<usize>,
    max_tool_calls: Option<usize>,
    mcp_config: Option<PathBuf>,
    mcp: McpConfig,
    explicit: InstanceOptions,
    run: cli::RunArgs,
    prompt: Option<String>,
}

impl Args {
    fn parse(args: Vec<OsString>, mode: &str) -> Result<Self, String> {
        let (serve, run) = (mode == "serve", mode == "run");
        let mut listen = "127.0.0.1:7878".to_owned();
        let mut web_dir = None;
        let mut data_dir = None;
        let mut default_workspace = None;
        let mut service = false;
        let mut base_url = None;
        let mut models = Vec::new();
        let mut protocol = None;
        let mut permission = PermissionMode::SandboxAuto;
        let mut memory = true;
        let mut streams = None;
        let (mut max_model_calls, mut max_tool_calls) = (None, None);
        let mut mcp_config = None;
        let (mut cli, mut prompt) = (cli::RunArgs::default(), None);
        let mut iter = args.into_iter();
        while let Some(flag) = iter.next() {
            let flag = flag
                .into_string()
                .map_err(|f| format!("invalid argument {f:?}"))?;
            let mut value = || {
                iter.next()
                    .ok_or_else(|| format!("{flag} needs a value"))?
                    .into_string()
                    .map_err(|v| format!("invalid value {v:?} for {flag}"))
            };
            match flag.as_str() {
                "--listen" if serve => listen = value()?,
                "--web-dir" if serve => web_dir = Some(PathBuf::from(value()?)),
                "--default-workspace" if serve => {
                    let expanded = vf_harness::kernel::home::expand_tilde(&PathBuf::from(value()?))?;
                    default_workspace = Some(expanded);
                }
                "--service" if serve => service = true,
                "--data-dir" => {
                    let expanded = vf_harness::kernel::home::expand_tilde(&PathBuf::from(value()?))?;
                    data_dir = Some(expanded);
                }
                "--mcp-config" => mcp_config = Some(PathBuf::from(value()?)),
                "--base-url" => base_url = Some(value()?),
                "--model" if run && !models.is_empty() => {
                    return Err("--model may appear once with run".to_owned());
                }
                "--model" => {
                    let model = iter
                        .next()
                        .ok_or("--model needs a value")?
                        .into_string()
                        .map_err(|_| "--model must be valid UTF-8")?;
                    models.push(model);
                }
                "--protocol" => protocol = Some(value()?),
                "--permission-mode" => {
                    let name = value()?;
                    permission = PermissionMode::parse(&name)
                        .ok_or_else(|| format!("unknown permission mode {name}"))?;
                    cli.permission = Some(permission);
                }
                "-C" | "--workspace" if run => {
                    let dir = vf_harness::kernel::home::expand_tilde(&PathBuf::from(value()?))?;
                    cli.workspace = Some(dir);
                }
                "--effort" if run => {
                    let name = value()?;
                    cli.effort = Some(Effort::parse(&name).ok_or(format!("unknown effort {name}"))?);
                }
                "--resume" | "--continue" if run && !matches!(cli.target, Target::New) => {
                    return Err("--resume and --continue exclude each other".to_owned());
                }
                "--resume" if run => cli.target = Target::Resume(value()?),
                "--continue" if run => cli.target = Target::Continue,
                "--format" if run => {
                    cli.json = match value()?.as_str() {
                        "text" => false,
                        "json" => true,
                        other => return Err(format!("unknown format {other}")),
                    };
                }
                "--max-model-calls" | "--max-tool-calls" if !run => {
                    let count = value()?.parse::<usize>()
                        .map_err(|_| format!("{flag} needs a nonnegative count"))?;
                    if flag == "--max-model-calls" {
                        max_model_calls = Some(count);
                    } else {
                        max_tool_calls = Some(count);
                    }
                }
                "--max-turns" if run => {
                    let n = value()?.parse::<NonZeroUsize>().ok().filter(|n| n.get() <= 256);
                    cli.max_turns = Some(n.ok_or("--max-turns needs a count from 1 to 256")?);
                }
                "--timeout" if run => {
                    let secs = value()?.parse::<u64>().ok().filter(|&s| s >= 1);
                    let secs = secs.ok_or("--timeout needs whole seconds of at least 1")?;
                    cli.timeout = Some(Duration::from_secs(secs));
                }
                "--" if run => {
                    let text = iter.next().ok_or("-- needs a PROMPT")?;
                    let text = text.into_string().map_err(|_| "PROMPT must be valid UTF-8")?;
                    if prompt.replace(text).is_some() || iter.next().is_some() {
                        return Err("run takes one PROMPT".to_owned());
                    }
                }
                text if run && (text == "-" || !text.starts_with('-')) => {
                    if prompt.replace(text.to_owned()).is_some() {
                        return Err("run takes one PROMPT".to_owned());
                    }
                }
                "--no-memory" => memory = false,
                "--streams" => {
                    streams = Some(
                        value()?
                            .parse::<NonZeroUsize>()
                            .map_err(|_| "--streams needs a positive count")?,
                    );
                }
                other => return Err(format!("unknown option {other}")),
            }
        }
        let data_dir = match data_dir {
            Some(dir) => dir,
            None => vf_harness::kernel::home::default_data_dir()?,
        };
        let default_workspace = match default_workspace {
            Some(dir) => Some(dir),
            None => vf_harness::kernel::home::default_workspace_dir().ok(),
        };
        if models.is_empty() && matches!(protocol.as_deref(), Some("anthropic" | "gemini")) {
            return Err("--model is required for anthropic and gemini protocols".to_owned());
        }
        let model = models.first().cloned();
        let mcp_config = mcp_config.map(|path| {
            vf_harness::kernel::home::expand_tilde(&path).and_then(|path|
                std::path::absolute(path).map_err(|err| err.to_string()))
        }).transpose()?;
        let explicit = InstanceOptions {
            explicit_base_url: base_url.clone(),
            explicit_protocol: protocol.clone(),
            explicit_models: (!models.is_empty()).then(|| models.clone()),
            explicit_mcp_config: mcp_config.clone(),
            explicit_no_memory: (!memory).then_some(true),
            api_key_fingerprint: None,
        };
        Ok(Self {
            listen,
            web_dir,
            data_dir,
            default_workspace,
            service,
            base_url: base_url
                .unwrap_or_else(|| vf_harness::kernel::home::DEFAULT_BASE_URL.to_owned()),
            models,
            protocol: protocol.unwrap_or_else(|| "responses".to_owned()),
            permission,
            memory,
            streams,
            max_model_calls,
            max_tool_calls,
            mcp: McpConfig::load(mcp_config.as_deref())?,
            mcp_config,
            explicit,
            run: cli::RunArgs {
                model: model.filter(|_| run),
                ..cli
            },
            prompt,
        })
    }

    /// Starts the kernel with the built-in tools and the model endpoint.
    async fn kernel(
        self,
        start_global_plugins: bool,
    ) -> Result<(SessionKernel, String, Option<PathBuf>, bool), String> {
        if !self.data_dir.join("harness.sqlite").exists()
            && let Some(legacy) = vf_harness::kernel::home::legacy_sqlite_path()
            && legacy.exists()
        {
            eprintln!(
                "vesperforge-harness: existing database found at {}. The default data directory is now {}. Pass --data-dir to keep using it.",
                legacy.display(),
                self.data_dir.display()
            );
        }
        let protocol = AdapterModel::protocol(&self.protocol)
            .ok_or_else(|| format!("unknown protocol {}", self.protocol))?;
        let api_key = Secret::new(std::env::var("VF_HARNESS_API_KEY").unwrap_or_default());
        let model_endpoint = url::Url::parse(&self.base_url).ok();
        let model = AdapterModel::new(
            protocol,
            self.base_url,
            self.models,
            api_key,
            reqwest::Client::new(),
        )?;
        let (registry, mcp) = self
            .mcp
            .install(builtin::core_contributions_with_memory(
                self.permission,
                self.memory,
            ))
            .await;
        let kernel = SessionKernel::start_with_permission_mode(
            KernelConfig {
                data_dir: self.data_dir,
                model: Arc::new(model),
                registry: Arc::new(registry),
                streams: self.streams,
                log_poll: None,
            },
            Some(self.permission),
        );
        match kernel {
            Ok(kernel) => {
                kernel.enable_builtin_plugins();
                if let Some(endpoint) = model_endpoint {
                    kernel.protect_plugin_model_endpoint(&endpoint).await;
                }
                let kernel = kernel.with_mcp(mcp).with_loop_budget(self.max_model_calls, self.max_tool_calls);
                if start_global_plugins && let Err(error) = kernel.ensure_global_plugins().await {
                    eprintln!("vesperforge-harness: load global plugins: {error}");
                }
                Ok((kernel, self.listen, self.default_workspace, self.service))
            }

            Err(err) => {
                mcp.shutdown().await;
                Err(err.to_string())
            }
        }
    }
}

fn runtime(mode: &str) -> Option<tokio::runtime::Runtime> {
    match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => Some(rt),
        Err(err) => {
            eprintln!("vesperforge-harness {mode}: runtime: {err}");
            None
        }
    }
}

/// Runs the ACP front end on stdin and stdout. Two threads move the bytes because blocking
/// stdio reads must not hold a runtime worker. Stdout carries protocol frames only.
fn acp(args: Args) -> ExitCode {
    let Some(runtime) = runtime("acp") else {
        return ExitCode::FAILURE;
    };
    let (input, mut feed) = tokio::io::duplex(PIPE_BYTES);
    let (output, mut drain) = tokio::io::duplex(PIPE_BYTES);
    let handle = runtime.handle().clone();
    // The reader thread may stay blocked in `read` after the front end ends. Process exit ends it.
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let mut buf = vec![0u8; PIPE_BYTES];
        loop {
            let n = match stdin.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) => {
                    eprintln!("vesperforge-harness acp: stdin: {err}");
                    break;
                }
            };
            if handle.block_on(feed.write_all(&buf[..n])).is_err() {
                break;
            }
        }
    });
    let handle = runtime.handle().clone();
    let writer = std::thread::spawn(move || {
        let mut stdout = std::io::stdout().lock();
        let mut buf = vec![0u8; PIPE_BYTES];
        loop {
            let n = match handle.block_on(drain.read(&mut buf)) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            if let Err(err) = stdout.write_all(&buf[..n]).and_then(|()| stdout.flush()) {
                eprintln!("vesperforge-harness acp: stdout: {err}");
                break;
            }
        }
    });
    let (code, stalled) = runtime.block_on(async move {
        let shutdown = match cli::shutdown_signal() {
            Ok(shutdown) => shutdown,
            Err(err) => {
                eprintln!("vesperforge-harness acp: signals: {err}");
                return (ExitCode::FAILURE, false);
            }
        };
        // Explicit process budgets and ACP permissions belong to the local kernel.
        let local_flag = if args.run.permission.is_some() {
            Some("--permission-mode")
        } else if args.max_model_calls.is_some() {
            Some("--max-model-calls")
        } else if args.max_tool_calls.is_some() {
            Some("--max-tool-calls")
        } else if args.streams.is_some() {
            Some("--streams")
        } else {
            None
        };
        match daemon::connect(&args.data_dir, args.explicit.clone(), Mode::Acp, local_flag).await {
            Ok(Some(stream)) => {
                return acp_exit(daemon::bridge_acp(stream, input, output, shutdown).await, true, |msg| eprintln!("{msg}"));
            }
            Ok(None) => (),
            Err(err) => {
                eprintln!("vesperforge-harness acp: daemon: {err}");
                return (ExitCode::FAILURE, false);
            }
        }
        let kernel = match args.kernel(true).await {
            Ok((kernel, ..)) => kernel,
            Err(msg) => {
                eprintln!("vesperforge-harness acp: {msg}");
                return (ExitCode::FAILURE, false);
            }
        };
        let reader = tokio::io::BufReader::new(input);
        let result = vf_harness::front::acp::serve_with_shutdown(kernel.clone(), reader, output, shutdown).await;
        kernel.shutdown().await;
        acp_exit(result, false, |msg| eprintln!("{msg}"))
    });
    // The writer normally drains its pipe. A stalled writer can still be blocked in stdout.
    if !stalled && writer.join().is_err() {
        eprintln!("vesperforge-harness acp: stdout thread panicked");
    }
    runtime.shutdown_background();
    code
}

fn acp_exit(result: std::io::Result<()>, forwarded: bool, report: impl FnOnce(String)) -> (ExitCode, bool) {
    let Err(err) = result else { return (ExitCode::SUCCESS, false) };
    let stalled = vf_harness::front::acp::is_outbox_stalled(&err);
    let context = if forwarded && !stalled { "daemon: " } else { "" };
    report(format!("vesperforge-harness acp: {context}{err}"));
    (ExitCode::FAILURE, stalled)
}

/// Runs one prompt without a person.
fn run(mut args: Args) -> ExitCode {
    let prompt = match cli::read_prompt(args.prompt.take()) {
        Ok(prompt) => prompt,
        Err(msg) => {
            eprintln!("vesperforge-harness run: {msg}");
            return ExitCode::from(2);
        }
    };
    let Some(runtime) = runtime("run") else {
        return ExitCode::FAILURE;
    };
    let run = cli::RunArgs { prompt, ..std::mem::take(&mut args.run) };
    let code = runtime.block_on(async move {
        let shutdown = match cli::shutdown_signal() {
            Ok(signal) => signal,
            Err(err) => {
                eprintln!("vesperforge-harness run: signals: {err}");
                return ExitCode::FAILURE;
            }
        };
        let local_flag = args.streams.is_some().then_some("--streams");
        match daemon::connect(&args.data_dir, args.explicit.clone(), Mode::Run, local_flag).await {
            Ok(Some(stream)) => return ExitCode::from(daemon::run(stream, run, shutdown).await),
            Ok(None) => (),
            Err(err) => {
                eprintln!("vesperforge-harness run: daemon: {err}");
                return ExitCode::FAILURE;
            }
        }
        let started = args.kernel(true).await.map(|(kernel, ..)| (shutdown, kernel));
        match started {
            Ok((shutdown, kernel)) => {
                let (out, err) = (tokio::io::stdout(), tokio::io::stderr());
                let code = cli::run(kernel.clone(), run, out, err, shutdown).await;
                kernel.shutdown().await;
                ExitCode::from(code)
            }
            Err(msg) => {
                eprintln!("vesperforge-harness run: {msg}");
                ExitCode::FAILURE
            }
        }
    });
    runtime.shutdown_background();
    code
}

/// The inbound bearer token from `VF_HARNESS_TOKEN`, if set. Errors name the variable only.
fn access_token() -> Result<Option<AccessToken>, String> {
    match std::env::var("VF_HARNESS_TOKEN") {
        Ok(token) => AccessToken::new(Secret::new(token))
            .map(Some)
            .map_err(|err| format!("VF_HARNESS_TOKEN: {err}")),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err("VF_HARNESS_TOKEN is not valid UTF-8".to_owned())
        }
    }
}

fn serve(args: Args) -> ExitCode {
    let token = match access_token() {
        Ok(token) => token,
        Err(msg) => {
            eprintln!("vesperforge-harness serve: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let Some(runtime) = runtime("serve") else {
        return ExitCode::FAILURE;
    };
    let code = runtime.block_on(async move {
        let shutdown = match cli::shutdown_signal() {
            Ok(shutdown) => shutdown,
            Err(err) => {
                eprintln!("vesperforge-harness serve: signals: {err}");
                return ExitCode::FAILURE;
            }
        };
        let web_dir = args.web_dir.clone();
        let data_dir = args.data_dir.clone();
        let active = InstanceOptions {
            explicit_base_url: Some(args.base_url.clone()),
            explicit_protocol: Some(args.protocol.clone()),
            explicit_models: Some(args.models.clone()),
            explicit_mcp_config: args.mcp_config.clone().or_else(||
                vf_harness::kernel::home::resolve_vesperforge_home().map(|path| path.join("mcp.json"))),
            explicit_no_memory: Some(!args.memory),
            api_key_fingerprint: InstanceOptions::api_key_fingerprint(),
        };
        let (kernel, listen, default_workspace, service) = match args.kernel(false).await {
            Ok(started) => started,
            Err(msg) => {
                eprintln!("vesperforge-harness serve: {msg}");
                return ExitCode::FAILURE;
            }
        };
        let result = async {
            let listener = match tokio::net::TcpListener::bind(&listen).await {
                Ok(listener) => listener,
                Err(err) => {
                    eprintln!("vesperforge-harness serve: bind {}: {err}", listen);
                    return ExitCode::FAILURE;
                }
            };
            let auth_required = token.is_some();
            // The policy checks the address the socket really got, after name resolution. A refused
            // listener is dropped before it accepts a connection.
            let app = listener
                .local_addr()
                .map_err(|err| format!("bind {listen}: {err}"))
                .and_then(|addr| {
                    kernel.protect_plugin_listener(addr);
                    let app = vf_harness::front::web::serve_router(
                        kernel.clone(),
                        web_dir,
                        default_workspace,
                        service,
                    );
                    vf_harness::front::web::guard(app, addr, token).map(|app| (addr, app))
                });
            let (addr, app) = match app {
                Ok(bound) => bound,
                Err(msg) => {
                    eprintln!("vesperforge-harness serve: {msg}");
                    return ExitCode::FAILURE;
                }
            };
            let mut daemon = match Daemon::bind(&data_dir) {
                Ok(daemon) => daemon,
                Err(err) => {
                    eprintln!("vesperforge-harness serve: daemon: {err}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(err) = daemon.publish_http(addr, auth_required) {
                eprintln!("vesperforge-harness serve: publish serve info: {err}");
                return ExitCode::FAILURE;
            }
            if let Err(error) = kernel.ensure_global_plugins().await {
                eprintln!("vesperforge-harness: load global plugins: {error}");
            }
            let daemon_stop = tokio_util::sync::CancellationToken::new();
            let stop = daemon_stop.clone();
            let accept = tokio::spawn(daemon.accept(kernel.clone(), active, stop));
            eprintln!("vesperforge-harness: listening on http://{addr}");
            let (draining, started) = tokio::sync::oneshot::channel();
            let shutdown_kernel = kernel.clone();
            let stop = daemon_stop.clone();
            let server = axum::serve(listener, app).with_graceful_shutdown(async move {
                shutdown.await;
                shutdown_kernel.begin_shutdown();
                stop.cancel();
                let _ = draining.send(());
            });
            let drain_deadline = async {
                let _ = started.await;
                // Bound the HTTP drain for clients that leave a request incomplete.
                tokio::time::sleep(Duration::from_secs(5)).await;
            };
            let result = tokio::select! {
                result = server => result,
                () = drain_deadline => Ok(()),
            };
            daemon_stop.cancel();
            kernel.shutdown().await;
            let mut accept = accept;
            if tokio::time::timeout(Duration::from_secs(5), &mut accept).await.is_err() {
                accept.abort();
                let _ = accept.await;
            }
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("vesperforge-harness serve: {err}");
                    ExitCode::FAILURE
                }
            }
        }.await;
        kernel.shutdown().await;
        result
    });
    runtime.shutdown_background();
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn acp_stall_reports_the_same_error_and_skips_the_writer_join_in_both_modes() {
        for forwarded in [false, true] {
            let (client, mut daemon) = tokio::net::UnixStream::pair().unwrap();
            let (_client_input, input) = tokio::io::duplex(32);
            let (output, _client_output) = tokio::io::duplex(32);
            daemon.write_all(b"x\n".repeat(600).as_slice()).await.unwrap();
            let err = daemon::bridge_acp(tokio::io::BufReader::new(client), input, output, std::future::pending())
                .await.unwrap_err();
            let mut stderr = String::new();
            let (code, skip_join) = acp_exit(Err(err), forwarded, |message| stderr = message);
            assert_eq!(code, ExitCode::FAILURE);
            assert!(skip_join);
            assert_eq!(stderr, "vesperforge-harness acp: the client stopped reading, closing the connection");
        }
    }

    #[test]
    fn zero_arg_serve_uses_home_defaults_and_dynamic_catalog() {
        let args = Args::parse(Vec::new(), "serve").expect("zero-arg serve parses");
        assert_eq!(args.base_url, vf_harness::kernel::home::DEFAULT_BASE_URL);
        assert!(args.models.is_empty());
        assert!(!args.service);
        assert!(
            args.data_dir.ends_with(PathBuf::from("state").join("harness")),
            "unexpected data_dir: {}",
            args.data_dir.display()
        );
        assert!(
            args.default_workspace
                .as_ref()
                .is_some_and(|dir| dir.ends_with("workspace")),
            "unexpected default_workspace: {:?}",
            args.default_workspace
        );
    }

    #[test]
    fn serve_parses_service_and_default_workspace_flags() {
        let raw = vec![
            OsString::from("--service"),
            OsString::from("--default-workspace"),
            OsString::from("/tmp/custom-ws"),
            OsString::from("--data-dir"),
            OsString::from("/tmp/custom-data"),
        ];
        let args = Args::parse(raw, "serve").expect("serve flags parse");
        assert!(args.service);
        assert_eq!(args.default_workspace, Some(PathBuf::from("/tmp/custom-ws")));
        assert_eq!(args.data_dir, PathBuf::from("/tmp/custom-data"));
    }

    #[test]
    fn acp_rejects_serve_only_flags() {
        assert!(Args::parse(vec![OsString::from("--service")], "acp").is_err());
        assert!(
            Args::parse(
                vec![
                    OsString::from("--default-workspace"),
                    OsString::from("/tmp/ws"),
                ],
                "acp"
            )
            .is_err()
        );
    }

    #[test]
    fn non_openai_protocols_require_explicit_model() {
        for protocol in ["anthropic", "gemini"] {
            let err = Args::parse(
                vec![OsString::from("--protocol"), OsString::from(protocol)],
                "serve",
            )
            .err()
            .expect("expected missing --model error");
            assert!(err.contains("--model is required"), "{protocol}: {err}");
        }
    }
}
