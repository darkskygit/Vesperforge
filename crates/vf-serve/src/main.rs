use std::{path::Path, sync::Arc, time::Duration};

use vf_serve::{
    App,
    backend::{Fault, ImageEngineBackend, TextEngineBackend},
    config::Config,
    coordinator::Coordinator,
    governor::DualGateBudget,
    native::{
        NativeImages, NativeText, NoImages, NoText, host_available_bytes, host_total_bytes,
        open_context_store,
    },
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let path = match args.as_slice() {
        [] => Path::new("vesperforge.toml"),
        [flag, path] if flag == "--config" => Path::new(path),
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
    let context_store = open_context_store(
        config.context_store_dir.as_deref(),
        config.ephemeral_cold_encrypted,
    )
    .map_err(fault)?;
    let images: Arc<dyn ImageEngineBackend> =
        if config.image_model.is_some() || !config.upscale_models.is_empty() {
            Arc::new(
                NativeImages::load(config.image_model.clone(), config.upscale_models.clone())
                    .map_err(fault)?,
            )
        } else {
            Arc::new(NoImages)
        };
    let wait = Duration::from_millis(config.device_max_wait_ms);
    let arbiter = vesperforge::governor::WiredLimitArbiter::global();
    arbiter
        .configure(config.metal_cap_bytes, config.mlx_cache_limit_bytes)
        .map_err(std::io::Error::other)?;
    let (text, device): (Arc<dyn TextEngineBackend>, _) = match config.text_model.clone() {
        Some(model) => {
            let wired = config.metal_cap_bytes;
            let cache = config.mlx_cache_limit_bytes;
            let lanes = config.max_active_lanes;
            let text = Arc::new(
                NativeText::load_with_limits(
                    model,
                    Some(budget.policy_cap_bytes),
                    Some(budget.metal_cap_bytes),
                    lanes,
                )
                .map_err(fault)?,
            );
            let init = text.clone();
            let device = Coordinator::with_text(
                budget,
                wait,
                host_available_bytes,
                text.resident_memory(),
                text.startup_preflight_memory(),
                config.text_options(),
                move || init.start_device(wired, cache, lanes),
            )?;
            (text, device)
        }
        None => (Arc::new(NoText), Coordinator::new(budget, wait, host_available_bytes)?),
    };
    let listen = config.listen;
    let drain = Duration::from_secs(config.drain_seconds);
    let app = App::with_context(config, token.as_deref(), text, images, device, context_store)
        .await
        .map_err(fault)?;
    let outcome: std::result::Result<(), Box<dyn std::error::Error>> = async {
        let maintenance = {
            let app = app.clone();
            tokio::spawn(async move { app.maintenance().await })
        };
        let listener = tokio::net::TcpListener::bind(listen).await?;
        eprintln!("Listening on {}", listener.local_addr()?);
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
        let server = axum::serve(listener, app.router()).with_graceful_shutdown(async {
            let _ = stop_rx.await;
        });
        let served = std::future::IntoFuture::into_future(server);
        tokio::pin!(served);
        let early = tokio::select! {
            result = &mut served => Some(result),
            _ = term.recv() => None,
            _ = interrupt.recv() => None,
        };
        app.begin_shutdown();
        let _ = stop_tx.send(());
        match early {
            Some(result) => {
                let _ = tokio::time::timeout(drain, async {
                    let _ = tokio::join!(app.drained(), maintenance);
                })
                .await;
                result?;
            }
            None => {
                tokio::time::timeout(drain, async {
                    let (result, _, _) = tokio::join!(served, app.drained(), maintenance);
                    result
                })
                .await
                .map_err(|_| "Graceful shutdown timed out")??;
            }
        }
        Ok(())
    }
    .await;
    drop(app);
    let _ = arbiter.restore_initial();
    outcome
}

fn fault(error: Fault) -> std::io::Error {
    std::io::Error::other(format!("{}: {}", error.code, error.message))
}
