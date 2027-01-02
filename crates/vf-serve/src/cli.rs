use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    future::Future,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    os::unix::ffi::OsStrExt,
    path::PathBuf,
    process::ExitCode,
    sync::Arc,
    time::Duration,
};

use crate::{
    App,
    admission::AdmissionConfig,
    backend::{Fault, ImageEngineBackend, TextEngineBackend},
    config::{Config, ModelEntryConfig, ModelKindConfig},
    coordinator::Coordinator,
    governor::DualGateBudget,
    native::{
        NativeImages, NativeModelLoader, NativeMultiText, NativeText, NoImages,
        NoText, host_total_bytes, open_context_store,
    },
    registry::{ModelKind, ModelRegistry},
};
use vesperforge::bench_memory::host_available_bytes;

const USAGE: &str = "Usage: vesperforge serve [--config PATH | --model PATH] [OPTIONS]

Without --config or --model, reads $VESPERFORGE_HOME/vesperforge.toml
(default ~/.vesperforge/vesperforge.toml) and creates it on first use.

  -m, --model PATH                     Serve one checkpoint without a config file
      --kind KIND                      text, moss-image, anima, krea2, h3-image or upscale
      --model-id ID                    Override the name derived from the model path
      --listen ADDR                    Set the listening IP and port
      --host IP                        Override the listening IP
      --port PORT                      Override the listening port
      --bearer-token-env ENV           Read the token from ENV
      --precision MODE                 auto, exact, fast or veryfast
      --draft-model PATH               Load an external DFlash2 draft model directory
      --draft-quant T                  DFlash2 weight layout: q4, q8 or bf16 (default: q4)
      --no-preload                     Defer model loading until the first request in model mode
      --database PATH                  Set the SQLite path
      --context-cache DIR              Set the cache directory
      --context-cache-max-gib N        Enable cache collection above N GiB
      --context-cache-memory-gib N     Keep up to N GiB of snapshots in memory without
                                       --context-cache (0 turns it off)
  -h, --help                           Print help
  -V, --version                        Print the version";

type StartupResult<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Default)]
struct Options {
    config: Option<PathBuf>,
    model: Option<PathBuf>,
    model_id: Option<String>,
    model_entry: ModelEntryConfig,
    no_preload: bool,
    listen: Option<SocketAddr>,
    host: Option<IpAddr>,
    port: Option<u16>,
    token_env: Option<String>,
    database: Option<PathBuf>,
    context_dir: Option<PathBuf>,
    context_max_bytes: Option<u64>,
    context_memory_bytes: Option<u64>,
    model_only_option: Option<String>,
}

enum Command {
    Serve(Box<Options>),
    Help,
    Version,
}

fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let mut opts = Options::default();
    while let Some(arg) = args.next() {
        let bytes = arg.as_bytes();
        let (name, inline) = match bytes.iter().position(|&byte| byte == b'=') {
            Some(index) => (&bytes[..index], Some(OsStr::from_bytes(&bytes[index + 1..]))),
            None => (bytes, None),
        };
        let flag = std::str::from_utf8(name).map_err(|_| "Option names must be UTF-8")?;
        let mut value = || {
            inline
                .map(OsStr::to_owned)
                .or_else(|| args.next().filter(|value| !value.as_bytes().starts_with(b"-")))
                .filter(|value| !value.is_empty())
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        let mut text = || {
            value()?.into_string().map_err(|_| format!("{flag} requires UTF-8 text"))
        };
        match flag {
            "-h" | "--help" if inline.is_none() => return Ok(Command::Help),
            "-V" | "--version" if inline.is_none() => return Ok(Command::Version),
            "--config" => opts.config = Some(value()?.into()),
            "-m" | "--model" => opts.model = Some(value()?.into()),
            "--listen" => {
                opts.listen = Some(text()?.parse().map_err(|_| "--listen requires an IP address and port")?);
            }
            "--host" => {
                let host = text()?;
                opts.host = Some(if host.eq_ignore_ascii_case("localhost") {
                    IpAddr::V4(Ipv4Addr::LOCALHOST)
                } else {
                    host.parse().map_err(|_| "--host requires an IP address or localhost")?
                });
            }
            "--port" => {
                opts.port = Some(text()?.parse().map_err(|_| "--port requires a number from 0 to 65535")?);
            }
            "--bearer-token-env" => opts.token_env = Some(text()?),
            "--context-cache" => opts.context_dir = Some(value()?.into()),
            "--context-cache-max-gib" => {
                opts.context_max_bytes = Some(text()?.parse::<u64>().ok()
                    .and_then(|gib| gib.checked_mul(1 << 30))
                    .ok_or("--context-cache-max-gib requires a whole number of GiB that fits in u64 bytes")?);
            }
            "--context-cache-memory-gib" => {
                opts.context_memory_bytes = Some(text()?.parse::<u64>().ok()
                    .and_then(|gib| gib.checked_mul(1 << 30))
                    .ok_or("--context-cache-memory-gib requires a whole number of GiB that fits in u64 bytes")?);
            }
            "--model-id" => {
                opts.model_only_option = Some(flag.into());
                opts.model_id = Some(text()?);
            }
            "--kind" => {
                opts.model_only_option = Some(flag.into());
                opts.model_entry.kind = match text()?.as_str() {
                    "text" => ModelKindConfig::Text,
                    "moss-image" => ModelKindConfig::MossImage,
                    "anima" => ModelKindConfig::Anima,
                    "krea2" => ModelKindConfig::Krea2,
                    "h3-image" => ModelKindConfig::H3Image,
                    "upscale" => ModelKindConfig::Upscale,
                    _ => return Err("--kind must be text, moss-image, anima, krea2, h3-image or upscale".into()),
                };
            }
            "--precision" => {
                opts.model_only_option = Some(flag.into());
                opts.model_entry.precision = text()?.parse()?;
            }
            "--draft-model" => {
                opts.model_only_option = Some(flag.into());
                opts.model_entry.draft_model = Some(value()?.into());
            }
            "--draft-quant" => {
                opts.model_only_option = Some(flag.into());
                opts.model_entry.draft_quant = Some(text()?.parse()?);
            }
            "--no-preload" if inline.is_none() => {
                opts.model_only_option = Some(flag.into());
                opts.no_preload = true;
            }
            "--database" => opts.database = Some(value()?.into()),
            _ => return Err(format!("Unknown option {flag}. See --help.")),
        }
    }
    if opts.model.is_some() && opts.config.is_some() {
        return Err("--model and --config are mutually exclusive".into());
    }
    if opts.model.is_none() && let Some(flag) = &opts.model_only_option {
        return Err(format!("{flag} requires --model"));
    }
    if opts.model_entry.draft_quant.is_some() && opts.model_entry.draft_model.is_none() {
        return Err("--draft-quant requires --draft-model".into());
    }
    Ok(Command::Serve(Box::new(opts)))
}

impl Options {
    fn into_config(mut self) -> StartupResult<(Config, bool)> {
        let expand_opt = |path: Option<PathBuf>| -> StartupResult<Option<PathBuf>> {
            path.map(|p| vesperforge::paths::expand_tilde(&p))
                .transpose()
                .map_err(Into::into)
        };
        self.model = expand_opt(self.model)?;
        self.config = expand_opt(self.config)?;
        self.database = expand_opt(self.database)?;
        self.context_dir = expand_opt(self.context_dir)?;
        self.model_entry.draft_model = expand_opt(self.model_entry.draft_model)?;
        self.model_entry.quant_cache_dir = expand_opt(self.model_entry.quant_cache_dir)?;

        let implicit_preload = self.model.is_some() && !self.no_preload;
        let mut config = if let Some(path) = self.model {
            let id = match self.model_id {
                Some(id) => id,
                None => {
                    let name = if path.is_dir() {
                        path.file_name().map(OsStr::to_owned).or_else(|| {
                            path.canonicalize().ok()?.file_name().map(OsStr::to_owned)
                        })
                    } else {
                        path.file_stem().map(OsStr::to_owned)
                    };
                    name.and_then(|name| name.into_string().ok()).ok_or_else(|| {
                        format!("Cannot derive a model id from {}. Set --model-id.", path.display())
                    })?
                }
            };
            let database = match self.database {
                Some(path) => path,
                None => default_database()?,
            };
            let mut entry = self.model_entry;
            entry.path = Some(path);
            Config { database, models: BTreeMap::from([(id, entry)]), ..Config::default() }
        } else {
            let path = match self.config {
                Some(path) => path,
                None => default_config()?,
            };
            Config::load(&path, self.database)?
        };
        if let Some(listen) = self.listen {
            config.listen = listen;
        }
        if let Some(ip) = self.host {
            config.listen.set_ip(ip);
        }
        if let Some(port) = self.port {
            config.listen.set_port(port);
        }
        if self.token_env.is_some() {
            config.bearer_token_env = self.token_env;
        }
        if self.context_dir.is_some() {
            config.context_store_dir = self.context_dir;
        }
        if self.context_max_bytes.is_some() {
            config.context_store_max_bytes = self.context_max_bytes;
        }
        if self.context_memory_bytes.is_some() {
            config.context_memory_max_bytes = self.context_memory_bytes;
        }
        Ok((config, implicit_preload))
    }
}

/// The configuration in the home directory, written with the home layout on first use.
fn default_config() -> StartupResult<PathBuf> {
    let home = vesperforge::paths::vesperforge_home()?;
    if Config::init_home(&home)? {
        eprintln!(
            "vesperforge serve: created {}. Put checkpoints in {} and add them to it.",
            home.join(vesperforge::paths::CONFIG_FILE).display(),
            home.join("models").display(),
        );
        if let Some(old) = std::env::var_os("HOME")
            .map(|user| PathBuf::from(user).join("Library/Application Support/vesperforge"))
            .filter(|old| old.is_dir())
        {
            eprintln!(
                "vesperforge serve: to keep stored responses, move {} to {}.",
                old.join("serve.sqlite").display(),
                default_database()?.display(),
            );
        }
    }
    Ok(home.join(vesperforge::paths::CONFIG_FILE))
}

fn default_database() -> StartupResult<PathBuf> {
    Ok(vesperforge::paths::default_state_dir()?.join("serve.sqlite"))
}

fn should_auto_preload(spec: &crate::registry::ModelSpec, budget: &DualGateBudget) -> bool {
    if spec.kind != ModelKind::Text {
        return false;
    }
    let (wired, peak) = spec.static_preload_memory();
    wired <= budget.metal_cap_bytes && peak <= budget.policy_cap_bytes
}

fn resolve_dual_gate_budget(
    host_total_bytes: u64,
    config: &Config,
    recommended_max_working_set: u64,
) -> DualGateBudget {
    let mut budget = DualGateBudget::for_host_memory(host_total_bytes);
    budget.max_active_lanes = config.max_active_lanes;
    match config.metal_cap_bytes {
        Some(bytes) => budget.metal_cap_bytes = bytes,
        None => budget.clamp_metal_cap(recommended_max_working_set),
    }
    if let Some(bytes) = config.policy_cap_bytes {
        budget.policy_cap_bytes = bytes;
    }
    if let Some(bytes) = config.os_reserve_bytes {
        budget.os_reserve_bytes = bytes;
    }
    budget
}

/// Run the server command with the arguments following `vesperforge serve`.
///
/// Serving owns a Tokio runtime and blocks the calling thread until shutdown.
pub fn run_cli(args: impl IntoIterator<Item = OsString>) -> ExitCode {
    let command = match parse_args(args) {
        Ok(command) => command,
        Err(err) => {
            eprintln!("vesperforge serve: {err}");
            return ExitCode::from(2);
        }
    };
    let result = match command {
        Command::Help => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Command::Version => {
            println!("vesperforge serve {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Command::Serve(opts) => tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(Box::<dyn std::error::Error>::from)
            .and_then(|runtime| runtime.block_on(serve(*opts))),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("vesperforge serve: {err}");
            ExitCode::FAILURE
        }
    }
}

async fn serve(opts: Options) -> StartupResult<()> {
    let (config, implicit_preload) = opts.into_config()?;
    let token = config
        .bearer_token_env
        .as_deref()
        .map(|name| std::env::var(name).map_err(|err| format!("Cannot read {name}: {err}")))
        .transpose()?;
    config.validate(token.as_deref()).map_err(fault)?;

    let recommended_max_working_set =
        vesperforge::bench_memory::wired_limits().map_or(0, |limits| limits[0]);
    let budget = resolve_dual_gate_budget(
        host_total_bytes()?,
        &config,
        recommended_max_working_set,
    );

    let mut registry = ModelRegistry::from_config(&config).map_err(fault)?;

    let context_store = open_context_store(
        config.context_store_dir.as_deref(),
        config.ephemeral_cold_encrypted,
        config.context_memory_max_bytes.unwrap_or_else(|| {
            vesperforge::context_store::memory::default_limit_bytes(host_total_bytes().unwrap_or(0))
        }),
    )
    .map_err(fault)?;

    let mut image_models = Vec::new();
    let mut upscale_models = BTreeMap::new();
    let mut text_models = BTreeMap::new();
    let initial_specs: Vec<_> = registry.specs().cloned().collect();
    for spec in initial_specs {
        let entry = &config.models[&spec.id];
        match spec.kind {
            ModelKind::Text => {
                let text_cfg = entry.to_text_model_config(&spec.id).map_err(fault)?;
                let loaded = NativeText::load_with_cache_limit(
                    text_cfg,
                    Some(budget.policy_cap_bytes),
                    Some(budget.metal_cap_bytes),
                    config.max_active_lanes,
                    config.mlx_cache_limit_bytes,
                )
                .map_err(fault)?;
                let mut updated = (*spec).clone();
                loaded.apply_preflight(&mut updated);
                registry.insert_or_replace(updated);
                text_models.insert(spec.id.clone(), Arc::new(loaded));
            }
            ModelKind::Image => image_models.push(spec),
            ModelKind::Upscale => {
                let lane_memory = spec.image_lane_memory(crate::registry::ResidencyMode::ResidentDit);
                upscale_models.insert(spec.id.clone(), (spec.path.clone(), lane_memory));
            }
        }
    }
    let auto_preload_spec = implicit_preload.then(|| registry.specs().next().cloned()).flatten();
    if let Some(spec) = auto_preload_spec {
        if should_auto_preload(&spec, &budget) {
            let mut updated = (*spec).clone();
            updated.preload = true;
            registry.insert_or_replace(updated);
        } else if spec.kind == ModelKind::Text {
            let (wired, peak) = spec.static_preload_memory();
            eprintln!(
                "vesperforge serve: skipping auto-preload for `{}` (needs wired {} / peak {}, budget wired {} / peak {})",
                spec.id, wired, peak, budget.metal_cap_bytes, budget.policy_cap_bytes,
            );
        }
    }
    registry.validate_static_budgets(&budget).map_err(fault)?;

    let native_working_set_bytes = Some(recommended_max_working_set);
    let native_images = if !image_models.is_empty() || !upscale_models.is_empty() {
        let mut images = NativeImages::from_catalog(
            BTreeMap::new(),
            upscale_models,
            config.metal_cap_bytes,
            config.mlx_cache_limit_bytes,
        )
        .map_err(fault)?;
        images.set_native_working_set_bytes(native_working_set_bytes);
        for spec in image_models {
            let entry = &config.models[&spec.id];
            if matches!(spec.family.as_str(), "anima" | "krea2" | "h3-image") {
                images.add_staged_model(&spec, entry, &budget).map_err(fault)?;
            } else {
                images.add_moss_model(&spec, entry, &budget).map_err(fault)?;
            }
        }
        let images = Arc::new(images);
        images.configure_budget(budget, registry.specs().map(|spec| spec.as_ref()));
        Some(images)
    } else {
        None
    };
    let images: Arc<dyn ImageEngineBackend> = match &native_images {
        Some(native) => native.clone(),
        None => Arc::new(NoImages),
    };
    let wait = Duration::from_millis(config.device_max_wait_ms);
    let arbiter = vesperforge::governor::WiredLimitArbiter::global();
    arbiter
        .configure(config.metal_cap_bytes, config.mlx_cache_limit_bytes)
        .map_err(std::io::Error::other)?;

    let shared_registry = Arc::new(registry.clone());
    let multi_text = (!text_models.is_empty()).then(|| {
        Arc::new(NativeMultiText::new(
            text_models,
            config.metal_cap_bytes,
            config.mlx_cache_limit_bytes,
            config.max_active_lanes,
        ))
    });
    let (text, device): (Arc<dyn TextEngineBackend>, _) = if !registry.is_empty() {
        let admission_cfg = AdmissionConfig {
            budget,
            max_queued: config.max_queued,
            max_queue_bytes: config.max_queue_bytes,
            max_stall_ms: config.max_stall_seconds.saturating_mul(1000),
            native_working_set_bytes,
        };
        let loader = Arc::new(NativeModelLoader::new(multi_text.clone(), native_images));
        let device = Coordinator::with_multi_model(
            admission_cfg,
            wait,
            host_available_bytes,
            config.text_options(),
            registry,
            loader,
        )?;
        let text: Arc<dyn TextEngineBackend> = match multi_text {
            Some(multi) => multi,
            None => Arc::new(NoText),
        };
        (text, device)
    } else {
        (
            Arc::new(NoText),
            Coordinator::new(budget, wait, host_available_bytes)?,
        )
    };

    let listen = config.listen;
    let drain = Duration::from_secs(config.drain_seconds);
    if default_database().is_ok_and(|default| default == config.database)
        && let Some(state) = config.database.parent()
    {
        vesperforge::paths::prepare_state_dir(state)?;
    }
    let app = App::with_context_and_registry(
        config,
        token.as_deref(),
        text,
        images,
        device,
        context_store,
        Some(shared_registry),
    )
    .await
    .map_err(fault)?;
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let mut interrupt =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
    let listener = tokio::net::TcpListener::bind(listen).await
        .map_err(|err| format!("Cannot listen on {listen}: {err}"))?;
    eprintln!("Listening on {}", listener.local_addr()?);
    let maintenance = {
        let app = app.clone();
        tokio::spawn(async move { app.maintenance().await })
    };
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
    let server = axum::serve(listener, app.router()).with_graceful_shutdown(async {
        let _ = stop_rx.await;
    });
    let mut served = Box::pin(std::future::IntoFuture::into_future(server));
    let early = tokio::select! {
        result = &mut served => Some(result),
        _ = termination_signal(&mut term, &mut interrupt) => None,
    };
    app.begin_shutdown();
    let _ = stop_tx.send(());
    let abort = app.abort_token();
    let cleanup = async move {
        let server_result = match early {
            Some(result) => result,
            None => served.as_mut().await,
        };
        drop(served);
        app.drained().await;
        maintenance.await?;
        let app = Arc::try_unwrap(app).map_err(|_| "Server work remained after draining")?;
        // Device teardown may wait for an unfinished model load. Keep signals and the
        // deadline active until that thread has joined and the MLX limits are restored.
        tokio::task::spawn_blocking(move || {
            drop(app);
            arbiter.restore_initial().map_err(std::io::Error::other)
        }).await??;
        server_result?;
        Ok(())
    };
    match finish_drain(drain, cleanup, termination_signal(&mut term, &mut interrupt)).await {
        Drain::Finished(result) => result,
        Drain::Deadline => {
            abort.cancel();
            eprintln!("vesperforge serve: Graceful shutdown timed out");
            std::process::exit(1);
        }
        Drain::SecondSignal(signal) => {
            abort.cancel();
            std::process::exit(128 + signal);
        }
    }
}

async fn termination_signal(
    term: &mut tokio::signal::unix::Signal,
    interrupt: &mut tokio::signal::unix::Signal,
) -> i32 {
    tokio::select! {
        _ = term.recv() => libc::SIGTERM,
        _ = interrupt.recv() => libc::SIGINT,
    }
}

enum Drain<T> {
    Finished(T),
    Deadline,
    SecondSignal(i32),
}

async fn finish_drain<T>(
    limit: Duration,
    cleanup: impl Future<Output = T>,
    second_signal: impl Future<Output = i32>,
) -> Drain<T> {
    tokio::select! {
        biased;
        signal = second_signal => Drain::SecondSignal(signal),
        _ = tokio::time::sleep(limit) => Drain::Deadline,
        result = cleanup => Drain::Finished(result),
    }
}

fn fault(error: Fault) -> std::io::Error {
    std::io::Error::other(format!("{}: {}", error.code, error.message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::{pending, ready};

    #[tokio::test]
    async fn drain_waits_for_cleanup_within_the_deadline() {
        assert!(matches!(
            finish_drain(Duration::from_secs(30), ready(42), pending()).await,
            Drain::Finished(42)
        ));
    }

    #[tokio::test]
    async fn drain_ends_on_a_second_signal_or_at_the_deadline() {
        assert!(matches!(
            finish_drain(Duration::from_secs(30), pending::<()>(), ready(libc::SIGINT)).await,
            Drain::SecondSignal(libc::SIGINT)
        ));
        assert!(matches!(
            finish_drain(Duration::ZERO, pending::<()>(), pending()).await,
            Drain::Deadline
        ));
    }

    #[test]
    fn single_model_mode_preloads_by_default_and_honors_no_preload() {
        let Command::Serve(opts) = parse_args(["--model", "/tmp/inkling2"].map(OsString::from)).unwrap() else {
            panic!("expected serve command");
        };
        let (config, implicit_preload) = opts.into_config().unwrap();
        assert!(implicit_preload);
        assert_eq!(config.models["inkling2"].preload, None);

        let Command::Serve(opts) = parse_args(["--model", "/tmp/inkling2", "--no-preload"].map(OsString::from)).unwrap() else {
            panic!("expected serve command");
        };
        let (config, implicit_preload) = opts.into_config().unwrap();
        assert!(!implicit_preload);
        assert_eq!(config.models["inkling2"].preload, None);

        let err = parse_args(["--no-preload"].map(OsString::from)).err().unwrap();
        assert_eq!(err, "--no-preload requires --model");
    }

    #[test]
    fn parse_args_accepts_auto_exact_fast_and_veryfast_precision() {
        for (raw, expected) in [
            ("auto", vesperforge::precision::PrecisionMode::Auto),
            ("exact", vesperforge::precision::PrecisionMode::Exact),
            ("fast", vesperforge::precision::PrecisionMode::Fast),
            ("veryfast", vesperforge::precision::PrecisionMode::VeryFast),
        ] {
            let Command::Serve(opts) =
                parse_args(["--model", "/tmp/inkling2", "--precision", raw].map(OsString::from)).unwrap()
            else {
                panic!("expected serve command");
            };
            assert_eq!(opts.model_entry.precision, expected);
        }
        assert!(parse_args(["--model", "/tmp/inkling2", "--precision", "lossy"].map(OsString::from)).is_err());
    }

    #[test]
    fn auto_preload_only_enables_single_text_models_that_fit_static_budget() {
        let gib = 1u64 << 30;
        let ample = DualGateBudget::for_host_memory(64 * gib);
        let tiny_vm = DualGateBudget::for_host_memory(7 * gib);

        let temp = tempfile::tempdir().unwrap();
        let make_spec = |kind: ModelKind, wired: u64, peak: u64| {
            let entry = ModelEntryConfig {
                path: Some(temp.path().to_path_buf()),
                kind: match kind {
                    ModelKind::Text => ModelKindConfig::Text,
                    ModelKind::Image => ModelKindConfig::MossImage,
                    ModelKind::Upscale => ModelKindConfig::Upscale,
                },
                ..Default::default()
            };
            let mut spec = crate::registry::ModelSpec::from_config_entry("m", &entry, &Config::default()).unwrap();
            spec.kind = kind;
            spec.full_wired_bytes = wired;
            spec.full_peak_bytes = peak;
            spec.min_wired_bytes = wired;
            spec.min_peak_bytes = peak;
            spec.load_peak_wired_bytes = wired;
            spec.load_peak_bytes = peak;
            spec
        };

        assert!(!should_auto_preload(&make_spec(ModelKind::Upscale, 128 << 20, 256 << 20), &ample));
        assert!(!should_auto_preload(&make_spec(ModelKind::Image, 128 << 20, 256 << 20), &ample));
        assert!(should_auto_preload(&make_spec(ModelKind::Text, 4 * gib, 6 * gib), &ample));
        assert!(!should_auto_preload(&make_spec(ModelKind::Text, 4 * gib, 6 * gib), &tiny_vm));
    }

    #[test]
    fn parse_args_accepts_and_validates_draft_model_and_quant() {
        let Command::Serve(opts) = parse_args(
            [
                "--model", "/tmp/target",
                "--draft-model", "/tmp/draft",
                "--draft-quant", "q4",
            ]
            .map(OsString::from),
        )
        .unwrap() else {
            panic!("expected serve command");
        };
        let (config, _) = opts.into_config().unwrap();
        let entry = &config.models["target"];
        assert_eq!(entry.draft_model, Some(PathBuf::from("/tmp/draft")));
        assert_eq!(entry.draft_quant, Some(vesperforge::dflash2::DraftQuant::Q4));

        assert_eq!(
            parse_args(["--draft-model", "/tmp/draft"].map(OsString::from)).err().unwrap(),
            "--draft-model requires --model"
        );
        assert_eq!(
            parse_args(["--model", "/tmp/target", "--draft-quant", "q8"].map(OsString::from))
                .err()
                .unwrap(),
            "--draft-quant requires --draft-model"
        );
        assert!(
            parse_args(
                ["--model", "/tmp/target", "--draft-model", "/tmp/draft", "--draft-quant", "fp16"]
                    .map(OsString::from)
            )
            .is_err()
        );

        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        let Command::Serve(opts) = parse_args(
            [
                "--model", "~/models/qwen27",
                "--draft-model", "~/models/dflash2",
                "--database", "~/state/serve.sqlite",
                "--context-cache", "~/cache/context",
            ]
            .map(OsString::from),
        )
        .unwrap() else {
            panic!("expected serve command");
        };
        let (config, _) = opts.into_config().unwrap();
        let entry = &config.models["qwen27"];
        assert_eq!(entry.path, Some(home.join("models/qwen27")));
        assert_eq!(entry.draft_model, Some(home.join("models/dflash2")));
        assert_eq!(config.database, home.join("state/serve.sqlite"));
        assert_eq!(config.context_store_dir, Some(home.join("cache/context")));
    }

    #[test]
    fn resolve_dual_gate_budget_clamps_default_metal_cap_and_preserves_explicit_override() {
        let gib = 1u64 << 30;
        let working_set_64g = 55_662_788_608_u64;
        let cases = [
            (64 * gib, None, working_set_64g, working_set_64g, 56 * gib, 8 * gib),
            (64 * gib, None, 0, 52 * gib, 56 * gib, 8 * gib),
            (64 * gib, None, 60 * gib, 52 * gib, 56 * gib, 8 * gib),
            (256 * gib, None, 240 * gib, 236 * gib, 240 * gib, 16 * gib),
            (64 * gib, Some(58 * gib), working_set_64g, 58 * gib, 56 * gib, 8 * gib),
            (64 * gib, Some(40 * gib), working_set_64g, 40 * gib, 56 * gib, 8 * gib),
        ];
        for (host, explicit_metal_cap, recommended, expected_metal, expected_policy, expected_reserve) in cases {
            let config = Config {
                metal_cap_bytes: explicit_metal_cap,
                ..Config::default()
            };
            let budget = resolve_dual_gate_budget(host, &config, recommended);
            assert_eq!(budget.metal_cap_bytes, expected_metal);
            assert_eq!(budget.policy_cap_bytes, expected_policy);
            assert_eq!(budget.os_reserve_bytes, expected_reserve);
            if explicit_metal_cap.is_none() && recommended > 0 {
                assert!(budget.metal_cap_bytes <= recommended);
            }
        }
    }
}
