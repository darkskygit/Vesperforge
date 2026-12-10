use std::{collections::BTreeMap, future::Future, path::Path, sync::Arc, time::Duration};

use vf_serve::{
    App,
    admission::AdmissionConfig,
    backend::{Fault, ImageEngineBackend, TextEngineBackend},
    config::Config,
    coordinator::Coordinator,
    governor::DualGateBudget,
    native::{
        NativeImages, NativeModelLoader, NativeMultiText, NativeText, NoImages,
        NoText, host_available_bytes, host_total_bytes, open_context_store,
    },
    registry::{ModelKind, ModelRegistry},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let path = match args.as_slice() {
        [] => Path::new("vesperforge.toml"),
        [flag, path] if flag == "--config" => Path::new(path),
        [flag] if flag == "--version" || flag == "-V" => {
            println!("vesperforge-serve {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        [flag] if flag == "--help" || flag == "-h" => {
            println!("Usage: vesperforge-serve [--config PATH]");
            return Ok(());
        }
        _ => return Err("Usage: vesperforge-serve [--config PATH]".into()),
    };
    let config = Config::load(path)?;
    let token = config
        .bearer_token_env
        .as_deref()
        .map(std::env::var)
        .transpose()?;
    let mut budget = DualGateBudget::for_host_memory(host_total_bytes()?);
    budget.max_active_lanes = config.max_active_lanes;
    if let Some(bytes) = config.metal_cap_bytes {
        budget.metal_cap_bytes = bytes;
    }
    if let Some(bytes) = config.policy_cap_bytes {
        budget.policy_cap_bytes = bytes;
    }
    if let Some(bytes) = config.os_reserve_bytes {
        budget.os_reserve_bytes = bytes;
    }

    config.validate(token.as_deref()).map_err(fault)?;
    let mut registry = ModelRegistry::from_config(&config).map_err(fault)?;

    let context_store = open_context_store(
        config.context_store_dir.as_deref(),
        config.ephemeral_cold_encrypted,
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
                let loaded = NativeText::load_with_limits(
                    text_cfg,
                    Some(budget.policy_cap_bytes),
                    Some(budget.metal_cap_bytes),
                    config.max_active_lanes,
                )
                .map_err(fault)?;
                let mut updated = (*spec).clone();
                loaded.apply_preflight(&mut updated);
                registry.insert_or_replace(updated);
                text_models.insert(spec.id.clone(), Arc::new(loaded));
            }
            ModelKind::Image => image_models.push(spec),
            ModelKind::Upscale => {
                let lane_memory = spec.image_lane_memory(vf_serve::registry::ResidencyMode::ResidentDit);
                upscale_models.insert(spec.id.clone(), (spec.path.clone(), lane_memory));
            }
        }
    }
    registry.validate_static_budgets(&budget).map_err(fault)?;

    let native_images = if !image_models.is_empty() || !upscale_models.is_empty() {
        let mut images = NativeImages::from_catalog(
            BTreeMap::new(),
            upscale_models,
            config.metal_cap_bytes,
            config.mlx_cache_limit_bytes,
        )
        .map_err(fault)?;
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
    let listener = tokio::net::TcpListener::bind(listen).await?;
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
            eprintln!("Graceful shutdown timed out");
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
}
