//! `vesperforge-harness`: one binary, three modes.
//!
//! `serve` runs the HTTP front end, `acp` the stdio front end and `js-worker` the plugin worker.
//! Stdout belongs to the protocol of the mode. Logs go to stderr.

use std::ffi::OsString;
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use vf_harness::builtin::{self, guard::PermissionMode, llm::AdapterModel};
use vf_harness::front::web::AccessToken;
use vf_harness::kernel::{Secret, SessionKernel};

const USAGE: &str = "usage: vesperforge-harness <serve | acp | js-worker> [options]
       vesperforge-harness --version

serve and acp options:
  --data-dir DIR            database and lock directory (default ~/.vf)
  --base-url URL            model endpoint, such as a local vesperforge-serve (required)
  --model NAME              model ID (required, repeat for selectable IDs, the first is the default)
  --protocol NAME           responses, chat, anthropic or gemini (default responses)
  --permission-mode MODE    plan, ask or full-access (default ask)
  --streams N               model steps of team runs that run at once, shared fairly between
                            teams (default unbounded, for a backend that batches concurrent
                            streams)

serve options:
  --listen ADDR             listen address (default 127.0.0.1:7878)
  --web-dir DIR             override the bundled web shell with this directory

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
        Some(name @ ("serve" | "acp")) => match Args::parse(rest, name == "serve") {
            Ok(args) if name == "serve" => serve(args),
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
    base_url: String,
    models: Vec<String>,
    protocol: String,
    permission: PermissionMode,
    streams: Option<NonZeroUsize>,
}

impl Args {
    fn parse(args: Vec<OsString>, serve: bool) -> Result<Self, String> {
        let mut listen = "127.0.0.1:7878".to_owned();
        let mut web_dir = None;
        let mut data_dir = None;
        let mut base_url = None;
        let mut models = Vec::new();
        let mut protocol = "responses".to_owned();
        let mut permission = PermissionMode::Ask;
        let mut streams = None;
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
                "--data-dir" => data_dir = Some(PathBuf::from(value()?)),
                "--base-url" => base_url = Some(value()?),
                "--model" => {
                    let model = iter
                        .next()
                        .ok_or("--model needs a value")?
                        .into_string()
                        .map_err(|_| "--model must be valid UTF-8")?;
                    models.push(model);
                }
                "--protocol" => protocol = value()?,
                "--permission-mode" => {
                    let name = value()?;
                    permission = PermissionMode::parse(&name)
                        .ok_or_else(|| format!("unknown permission mode {name}"))?;
                }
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
            None => {
                PathBuf::from(std::env::var_os("HOME").ok_or("HOME is not set, pass --data-dir")?)
                    .join(".vf")
            }
        };
        if models.is_empty() {
            return Err("--model is required".to_owned());
        }
        Ok(Self {
            listen,
            web_dir,
            data_dir,
            base_url: base_url.ok_or("--base-url is required")?,
            models,
            protocol,
            permission,
            streams,
        })
    }

    /// Starts the kernel with the built-in tools and the model endpoint.
    fn kernel(self) -> Result<(SessionKernel, String), String> {
        let protocol = AdapterModel::protocol(&self.protocol)
            .ok_or_else(|| format!("unknown protocol {}", self.protocol))?;
        let api_key = Secret::new(std::env::var("VF_HARNESS_API_KEY").unwrap_or_default());
        let model = AdapterModel::new(
            protocol,
            self.base_url,
            self.models,
            api_key,
            reqwest::Client::new(),
        )?;
        let kernel = builtin::start_kernel(
            self.data_dir,
            Arc::new(model),
            self.permission,
            self.streams,
        )
        .map_err(|err| err.to_string())?;
        Ok((kernel, self.listen))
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
    let code = runtime.block_on(async move {
        let kernel = match args.kernel() {
            Ok((kernel, _)) => kernel,
            Err(msg) => {
                eprintln!("vesperforge-harness acp: {msg}");
                return ExitCode::FAILURE;
            }
        };
        let reader = tokio::io::BufReader::new(input);
        match vf_harness::front::acp::serve(kernel, reader, output).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("vesperforge-harness acp: {err}");
                ExitCode::FAILURE
            }
        }
    });
    // The front end dropped its output, so the writer thread drains what is left and ends.
    if writer.join().is_err() {
        eprintln!("vesperforge-harness acp: stdout thread panicked");
    }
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
    runtime.block_on(async move {
        let web_dir = args.web_dir.clone();
        let (kernel, listen) = match args.kernel() {
            Ok(started) => started,
            Err(msg) => {
                eprintln!("vesperforge-harness serve: {msg}");
                return ExitCode::FAILURE;
            }
        };
        let listener = match tokio::net::TcpListener::bind(&listen).await {
            Ok(listener) => listener,
            Err(err) => {
                eprintln!("vesperforge-harness serve: bind {}: {err}", listen);
                return ExitCode::FAILURE;
            }
        };
        // The policy checks the address the socket really got, after name resolution. A refused
        // listener is dropped before it accepts a connection.
        let app = listener
            .local_addr()
            .map_err(|err| format!("bind {listen}: {err}"))
            .and_then(|addr| {
                let app = vf_harness::front::web::serve_router(kernel, web_dir);
                vf_harness::front::web::guard(app, addr, token).map(|app| (addr, app))
            });
        let (addr, app) = match app {
            Ok(bound) => bound,
            Err(msg) => {
                eprintln!("vesperforge-harness serve: {msg}");
                return ExitCode::FAILURE;
            }
        };
        eprintln!("vesperforge-harness: listening on http://{addr}");
        let shutdown = async {
            // A failed signal hook leaves only process termination as the way out, which is safe.
            let _ = tokio::signal::ctrl_c().await;
        };
        match axum::serve(listener, app)
            .with_graceful_shutdown(shutdown)
            .await
        {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("vesperforge-harness serve: {err}");
                ExitCode::FAILURE
            }
        }
    })
}
