use std::{collections::BTreeMap, path::Path, sync::Arc, time::Duration};

use vf_serve::{
    App,
    admission::AdmissionConfig,
    backend::{Fault, ImageEngineBackend, TextEngineBackend},
    config::Config,
    coordinator::Coordinator,
    governor::DualGateBudget,
    native::{
        CatalogImageEntry, NativeImages, NativeModelLoader, NativeMultiText, NativeText, NoImages,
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

    let mut image_models = BTreeMap::new();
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
                // Backfill family-accurate preflight estimates and streamable table bytes
                // into the registry before static pinned/preload budget validation.
                let full = loaded.resident_memory();
                let min = loaded.minimum_resident_memory();
                let load_peak = loaded.startup_preflight_memory();
                let mut updated = (*spec).clone();
                updated.max_position_embeddings = loaded.max_position_embeddings();
                updated.full_wired_bytes = full.wired;
                updated.full_peak_bytes = full.peak;
                updated.min_wired_bytes = min.wired;
                updated.min_peak_bytes = min.peak;
                updated.load_peak_wired_bytes = load_peak.wired.max(full.wired);
                updated.load_peak_bytes = load_peak.peak.max(full.peak);
                updated.l1_reclaimable_bytes = loaded.streamable_table_bytes();
                updated.lane_base_bytes = loaded.lane_base_bytes();
                updated.lane_bytes_per_token = loaded.lane_bytes_per_token();
                registry.insert_or_replace(updated);
                text_models.insert(spec.id.clone(), Arc::new(loaded));
            }
            ModelKind::Image => {
                let mut img_cfg = entry.to_image_model_config(&spec.id).map_err(fault)?;
                if entry.lane_wired_bytes.is_none() {
                    img_cfg.lane_wired_bytes = spec.full_wired_bytes;
                }
                if entry.lane_peak_bytes.is_none() {
                    img_cfg.lane_peak_bytes = spec.full_peak_bytes;
                }
                let residency = spec.effective_residency_mode(&budget);
                let lane_memory = spec.image_lane_memory(residency);
                image_models.insert(
                    spec.id.clone(),
                    CatalogImageEntry {
                        config: img_cfg,
                        precision: spec.precision,
                        residency,
                        lane_memory,
                    },
                );
            }
            ModelKind::Upscale => {
                let lane_memory = spec.image_lane_memory(vf_serve::registry::ResidencyMode::ResidentDit);
                upscale_models.insert(spec.id.clone(), (spec.path.clone(), lane_memory));
            }
        }
    }
    registry.validate_static_budgets(&budget).map_err(fault)?;

    let native_images = if !image_models.is_empty() || !upscale_models.is_empty() {
        let images = Arc::new(
            NativeImages::from_catalog(
                image_models,
                upscale_models,
                config.metal_cap_bytes,
                config.mlx_cache_limit_bytes,
            )
            .map_err(fault)?,
        );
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
    let outcome: std::result::Result<(), Box<dyn std::error::Error>> = async {
        let maintenance = {
            let app = app.clone();
            tokio::spawn(async move { app.maintenance().await })
        };
        let listener = tokio::net::TcpListener::bind(listen).await?;
        eprintln!("Listening on {}", listener.local_addr()?);
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        let mut interrupt =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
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
