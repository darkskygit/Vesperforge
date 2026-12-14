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
use vf_harness::builtin::{
    self,
    guard::PermissionMode,
    llm::AdapterModel,
    mcp::{McpConfig, McpHandle},
};
use vf_harness::front::web::AccessToken;
use vf_harness::kernel::{KernelConfig, Secret, SessionKernel};

const USAGE: &str = "usage: vesperforge-harness <serve | acp | js-worker> [options]
       vesperforge-harness --version

serve and acp options:
  --data-dir DIR            database and lock directory (default ~/.vesperforge/state/harness)
  --mcp-config FILE         trusted MCP configuration (default ~/.vesperforge/mcp.json)
  --base-url URL            model endpoint (default http://127.0.0.1:8080/v1)
  --model NAME              model ID (optional, repeat for pinned selectable IDs)
  --protocol NAME           responses, chat, anthropic or gemini (default responses)
  --permission-mode MODE    plan, ask, sandbox-auto or full-access (default sandbox-auto)
  --streams N               model steps of team runs that run at once, shared fairly between
                            teams (default unbounded, for a backend that batches concurrent
                            streams)

serve options:
  --listen ADDR             listen address (default 127.0.0.1:7878)
  --web-dir DIR             override the bundled web shell with this directory
  --default-workspace DIR   fallback workspace directory (default ~/.vesperforge/workspace)
  --service                 always use --default-workspace for default session cwd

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
    default_workspace: Option<PathBuf>,
    service: bool,
    base_url: String,
    models: Vec<String>,
    protocol: String,
    permission: PermissionMode,
    streams: Option<NonZeroUsize>,
    mcp: McpConfig,
}

impl Args {
    fn parse(args: Vec<OsString>, serve: bool) -> Result<Self, String> {
        let mut listen = "127.0.0.1:7878".to_owned();
        let mut web_dir = None;
        let mut data_dir = None;
        let mut default_workspace = None;
        let mut service = false;
        let mut base_url = None;
        let mut models = Vec::new();
        let mut protocol = "responses".to_owned();
        let mut permission = PermissionMode::SandboxAuto;
        let mut streams = None;
        let mut mcp_config = None;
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
            None => vf_harness::kernel::home::default_data_dir()?,
        };
        let default_workspace = match default_workspace {
            Some(dir) => Some(dir),
            None => vf_harness::kernel::home::default_workspace_dir().ok(),
        };
        if models.is_empty() && matches!(protocol.as_str(), "anthropic" | "gemini") {
            return Err("--model is required for anthropic and gemini protocols".to_owned());
        }
        Ok(Self {
            listen,
            web_dir,
            data_dir,
            default_workspace,
            service,
            base_url: base_url
                .unwrap_or_else(|| vf_harness::kernel::home::DEFAULT_BASE_URL.to_owned()),
            models,
            protocol,
            permission,
            streams,
            mcp: McpConfig::load(mcp_config.as_deref())?,
        })
    }

    /// Starts the kernel with the built-in tools and the model endpoint.
    async fn kernel(
        self,
    ) -> Result<(SessionKernel, McpHandle, String, Option<PathBuf>, bool), String> {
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
        let model = AdapterModel::new(
            protocol,
            self.base_url,
            self.models,
            api_key,
            reqwest::Client::new(),
        )?;
        let (registry, mcp) = self
            .mcp
            .install(builtin::core_contributions(self.permission))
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
            Ok(kernel) => Ok((
                kernel,
                mcp,
                self.listen,
                self.default_workspace,
                self.service,
            )),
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
    let code = runtime.block_on(async move {
        let (kernel, mcp) = match args.kernel().await {
            Ok((kernel, mcp, _, _, _)) => (kernel, mcp),
            Err(msg) => {
                eprintln!("vesperforge-harness acp: {msg}");
                return ExitCode::FAILURE;
            }
        };
        let reader = tokio::io::BufReader::new(input);
        let result = vf_harness::front::acp::serve(kernel, reader, output).await;
        mcp.shutdown().await;
        match result {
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
        let (kernel, mcp, listen, default_workspace, service) = match args.kernel().await {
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
            // The policy checks the address the socket really got, after name resolution. A refused
            // listener is dropped before it accepts a connection.
            let app = listener
                .local_addr()
                .map_err(|err| format!("bind {listen}: {err}"))
                .and_then(|addr| {
                    let app = vf_harness::front::web::serve_router(
                        kernel,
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
        }.await;
        mcp.shutdown().await;
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_arg_serve_uses_home_defaults_and_dynamic_catalog() {
        let args = Args::parse(Vec::new(), true).expect("zero-arg serve parses");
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
        let args = Args::parse(raw, true).expect("serve flags parse");
        assert!(args.service);
        assert_eq!(args.default_workspace, Some(PathBuf::from("/tmp/custom-ws")));
        assert_eq!(args.data_dir, PathBuf::from("/tmp/custom-data"));
    }

    #[test]
    fn acp_rejects_serve_only_flags() {
        assert!(Args::parse(vec![OsString::from("--service")], false).is_err());
        assert!(
            Args::parse(
                vec![
                    OsString::from("--default-workspace"),
                    OsString::from("/tmp/ws"),
                ],
                false
            )
            .is_err()
        );
    }

    #[test]
    fn non_openai_protocols_require_explicit_model() {
        for protocol in ["anthropic", "gemini"] {
            let err = Args::parse(
                vec![OsString::from("--protocol"), OsString::from(protocol)],
                true,
            )
            .err()
            .expect("expected missing --model error");
            assert!(err.contains("--model is required"), "{protocol}: {err}");
        }
    }
}
