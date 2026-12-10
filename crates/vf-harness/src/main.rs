//! `vesperforge-harness`: one binary, three modes.
//!
//! `serve` runs the HTTP front end, `acp` the stdio front end and `js-worker` the plugin worker.
//! Stdout belongs to the protocol of the mode. Logs go to stderr.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use vf_harness::builtin::{self, guard::PermissionMode, llm::AdapterModel};
use vf_harness::ext::Registry;
use vf_harness::kernel::{KernelConfig, Secret, SessionKernel};

const USAGE: &str = "usage: vesperforge-harness <serve | acp | js-worker> [options]

serve options:
  --listen ADDR             listen address (default 127.0.0.1:7878)
  --data-dir DIR            database and lock directory (default ~/.vf)
  --base-url URL            model endpoint, such as a local vesperforge-serve (required)
  --model NAME              model id sent to the endpoint (required)
  --protocol NAME           responses, chat, anthropic or gemini (default responses)
  --permission-mode MODE    ask or full-access (default ask)

The model API key is read from VF_HARNESS_API_KEY.";

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let Some(mode) = args.next() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let rest: Vec<OsString> = args.collect();
    match mode.to_str() {
        Some("serve") => match ServeArgs::parse(rest) {
            Ok(args) => serve(args),
            Err(msg) => {
                eprintln!("vesperforge-harness serve: {msg}\n\n{USAGE}");
                ExitCode::from(2)
            }
        },
        Some("acp") => vf_harness::front::acp::run(),
        Some("js-worker") => {
            eprintln!(
                "vesperforge-harness js-worker: this build does not include the plugin worker"
            );
            ExitCode::from(3)
        }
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

struct ServeArgs {
    listen: String,
    data_dir: PathBuf,
    base_url: String,
    model: String,
    protocol: String,
    permission: PermissionMode,
}

impl ServeArgs {
    fn parse(args: Vec<OsString>) -> Result<Self, String> {
        let mut listen = "127.0.0.1:7878".to_owned();
        let mut data_dir = None;
        let mut base_url = None;
        let mut model = None;
        let mut protocol = "responses".to_owned();
        let mut permission = PermissionMode::Ask;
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
                "--listen" => listen = value()?,
                "--data-dir" => data_dir = Some(PathBuf::from(value()?)),
                "--base-url" => base_url = Some(value()?),
                "--model" => model = Some(value()?),
                "--protocol" => protocol = value()?,
                "--permission-mode" => {
                    permission = match value()?.as_str() {
                        "ask" => PermissionMode::Ask,
                        "full-access" => PermissionMode::FullAccess,
                        other => return Err(format!("unknown permission mode {other}")),
                    }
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
        Ok(Self {
            listen,
            data_dir,
            base_url: base_url.ok_or("--base-url is required")?,
            model: model.ok_or("--model is required")?,
            protocol,
            permission,
        })
    }
}

fn serve(args: ServeArgs) -> ExitCode {
    let Some(protocol) = AdapterModel::protocol(&args.protocol) else {
        eprintln!(
            "vesperforge-harness serve: unknown protocol {}",
            args.protocol
        );
        return ExitCode::from(2);
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("vesperforge-harness serve: runtime: {err}");
            return ExitCode::FAILURE;
        }
    };
    runtime.block_on(async move {
        let api_key = Secret::new(std::env::var("VF_HARNESS_API_KEY").unwrap_or_default());
        let model = AdapterModel {
            protocol,
            base_url: args.base_url,
            model: args.model,
            api_key,
            client: reqwest::Client::new(),
        };
        let registry = Arc::new(Registry::new(builtin::core_contributions(args.permission)));
        let kernel = match SessionKernel::start(KernelConfig {
            data_dir: args.data_dir,
            model: Arc::new(model),
            registry,
        }) {
            Ok(kernel) => kernel,
            Err(err) => {
                eprintln!("vesperforge-harness serve: {err}");
                return ExitCode::FAILURE;
            }
        };
        let listener = match tokio::net::TcpListener::bind(&args.listen).await {
            Ok(listener) => listener,
            Err(err) => {
                eprintln!("vesperforge-harness serve: bind {}: {err}", args.listen);
                return ExitCode::FAILURE;
            }
        };
        eprintln!("vesperforge-harness: listening on http://{}", args.listen);
        let shutdown = async {
            // A failed signal hook leaves only process termination as the way out, which is safe.
            let _ = tokio::signal::ctrl_c().await;
        };
        match axum::serve(listener, vf_harness::front::web::router(kernel))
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
