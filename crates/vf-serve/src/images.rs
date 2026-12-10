use std::{collections::HashMap, sync::Arc};

use axum::{
    Json,
    body::Body,
    extract::{FromRequest, Multipart, Path, Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::{Engine, engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD}};
use serde_json::{Value, json};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::{
    App,
    backend::{
        Asset, Fault, ImageDevice, ImageJob, ImageRun, ImageStageOutput, PreparedImage,
        PreparedPipeline, PreparedStage, Result,
    },
    coordinator::{CancelOnDrop, Lease, PendingAdmission, Work},
    governor::WorkClass,
    protocol::ImageSizeSpec,
    store::now,
    text_api::invalid,
};

#[derive(Clone, Copy)]
enum Route {
    Job,
    Generation,
    Edit,
    Upscale,
}

struct ImageWork {
    start: Option<Box<dyn FnOnce() -> Result<Box<dyn ImageRun>> + Send>>,
    run: Option<Box<dyn ImageRun>>,
    token: CancellationToken,
    started: Option<oneshot::Sender<()>>,
    output: Option<oneshot::Sender<Result<Asset>>>,
}

impl Work for ImageWork {
    fn class(&self) -> WorkClass {
        WorkClass::ImageBlockGroup
    }
    fn runnable(&self) -> bool {
        true
    }

    fn cancelled(&self) -> bool {
        self.token.is_cancelled()
    }
    fn advance(&mut self) -> bool {
        let result = if self.token.is_cancelled() {
            if let Some(run) = self.run.as_mut() {
                run.cancel();
            }
            Err(Fault::new(
                "request_cancelled",
                "The image job was cancelled",
            ))
        } else {
            if let Some(sender) = self.started.take() {
                let _ = sender.send(());
            }
            let result = (|| {
                if let Some(start) = self.start.take() {
                    self.run = Some(start()?);
                }
                self.run.as_mut().unwrap().advance()
            })();
            match result {
                Ok(None) => return false,
                Ok(Some(asset)) => Ok(asset),
                Err(fault) => Err(fault),
            }
        };
        if let Some(sender) = self.output.take() {
            let _ = sender.send(result);
        }
        true
    }
}

struct DeviceImageWork {
    model_id: String,
    load_if_single: Option<Box<dyn FnOnce() -> Result<Box<dyn ImageDevice>> + Send>>,
    start: Option<Box<dyn FnOnce(&mut dyn ImageDevice) -> Result<Box<dyn ImageRun>> + Send>>,
    run: Option<Box<dyn ImageRun>>,
    token: CancellationToken,
    started: Option<oneshot::Sender<()>>,
    output: Option<oneshot::Sender<Result<ImageStageOutput>>>,
    pending: Option<(
        oneshot::Sender<Result<ImageStageOutput>>,
        Result<ImageStageOutput>,
    )>,
}

impl Work for DeviceImageWork {
    fn class(&self) -> WorkClass {
        WorkClass::ImageBlockGroup
    }

    fn runnable(&self) -> bool {
        true
    }

    fn cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    fn l1_sync_model(&self) -> Option<&str> {
        Some(&self.model_id)
    }

    fn abort_with(&mut self, fault: Fault) {
        self.run.take();
        if let Some(sender) = self.output.take() {
            self.pending = Some((sender, Err(fault)));
        } else if let Some((_, ref mut res)) = self.pending {
            *res = Err(fault);
        }
    }

    fn advance(&mut self) -> bool {
        if let Some(sender) = self.output.take() {
            self.pending = Some((
                sender,
                Err(Fault::new(
                    "device_unavailable",
                    "Image device context is unavailable",
                )),
            ));
        }
        true
    }

    fn advance_with(&mut self, images: &mut std::collections::BTreeMap<String, Box<dyn ImageDevice>>) -> bool {
        let result = if self.token.is_cancelled() {
            if let Some(run) = self.run.as_mut() {
                run.cancel();
            }
            self.run.take();
            Err(Fault::new(
                "request_cancelled",
                "The image job was cancelled",
            ))
        } else {
            if let Some(sender) = self.started.take() {
                let _ = sender.send(());
            }
            let result = (|| {
                if let Some(start) = self.start.take() {
                    if !images.contains_key(&self.model_id)
                        && let Some(load) = self.load_if_single.take()
                    {
                        let dev = load()?;
                        images.insert(self.model_id.clone(), dev);
                    }
                    let Some(dev) = images.get_mut(&self.model_id) else {
                        return Err(Fault::new(
                            "device_unavailable",
                            format!("Image model `{}` is not resident", self.model_id),
                        ));
                    };
                    self.run = Some(start(dev.as_mut())?);
                }
                self.run.as_mut().unwrap().advance_stage()
            })();
            match result {
                Ok(None) => return false,
                Ok(Some(out)) => {
                    self.run.take();
                    Ok(out)
                }
                Err(fault) => {
                    self.run.take();
                    Err(fault)
                }
            }
        };
        if let Some(sender) = self.output.take() {
            self.pending = Some((sender, result));
        }
        true
    }
}

impl Drop for DeviceImageWork {
    fn drop(&mut self) {
        if let Some((sender, result)) = self.pending.take() {
            let _ = sender.send(result);
        } else if let Some(sender) = self.output.take() {
            let _ = sender.send(Err(Fault::new(
                "request_cancelled",
                "The image job was cancelled",
            )));
        }
    }
}

struct Registered {
    app: Arc<App>,
    id: String,
}
impl Drop for Registered {
    fn drop(&mut self) {
        self.app.jobs.lock().unwrap().remove(&self.id);
    }
}

enum Stage1Reservation {
    Multi(PendingAdmission),
    Single(Lease),
}

async fn reserve_stage1(
    app: &App,
    model_id: String,
    memory: crate::backend::Memory,
    aging_at_ms: Option<u64>,
    cancel: &CancellationToken,
) -> Result<Stage1Reservation> {
    let use_multi = app.device.is_multi_model()
        && app
            .registry
            .as_ref()
            .is_some_and(|reg| reg.get(&model_id).is_some());
    if use_multi {
        Ok(Stage1Reservation::Multi(
            app.device
                .enqueue_model(model_id, memory, 0, aging_at_ms, cancel.clone())
                .await?,
        ))
    } else {
        Ok(Stage1Reservation::Single(app.device.reserve_text(memory)?))
    }
}

async fn run_device_stage(
    app: &App,
    stage: PreparedStage,
    pre_reserved: Option<Stage1Reservation>,
    aging_at_ms: Option<u64>,
    cancel: &CancellationToken,
    started: Option<oneshot::Sender<()>>,
) -> Result<ImageStageOutput> {
    if cancel.is_cancelled() {
        return Err(Fault::new(
            "request_cancelled",
            "The image job was cancelled",
        ));
    }
    let (gpu_tx, gpu_rx) = oneshot::channel();
    let token = cancel.clone();
    let model_id = stage.model_id;
    let memory = stage.memory;
    let load_if_single = stage.load_if_single;
    let start = stage.start;
    let lease = match pre_reserved {
        Some(Stage1Reservation::Multi(pending)) => pending.wait().await?,
        Some(Stage1Reservation::Single(lease)) => lease,
        None => {
            let use_multi = app.device.is_multi_model()
                && app
                    .registry
                    .as_ref()
                    .is_some_and(|reg| reg.get(&model_id).is_some());
            if use_multi {
                app.device
                    .admit_model(model_id.clone(), memory, 0, aging_at_ms, cancel.clone())
                    .await?
            } else {
                app.device.reserve_text(memory)?
            }
        }
    };
    app.device.submit_with_lease(lease, move || {
        Box::new(DeviceImageWork {
            model_id,
            load_if_single,
            start: Some(start),
            run: None,
            token,
            started,
            output: Some(gpu_tx),
            pending: None,
        })
    })?;
    gpu_rx.await.unwrap_or_else(|_| Err(Fault::internal()))
}

async fn run_pipeline(
    app: &App,
    pipeline: PreparedPipeline,
    pre_reserved: Stage1Reservation,
    submitted_at_ms: u64,
    cancel: &CancellationToken,
    started: oneshot::Sender<()>,
) -> Result<Asset> {
    let (handoff_guard, stage1_reserved) = match app.try_acquire_handoff(pipeline.handoff_bytes) {
        Ok(guard) => (guard, Some(pre_reserved)),
        Err(fault) if fault.code == "queue_full" => {
            // Release any queued/granted stage-1 slot before blocking on `HandoffPool`
            // so in-flight stage-2 upscale jobs can never deadlock waiting for a lane.
            drop(pre_reserved);
            (app.acquire_handoff(pipeline.handoff_bytes, cancel).await?, None)
        }
        Err(fault) => return Err(fault),
    };
    let after_gen_keep = pipeline
        .upscale_stages
        .iter()
        .map(|s| s.max_following_handoff_bytes)
        .max()
        .unwrap_or(0);
    let stage1 = run_device_stage(
        app,
        pipeline.gen_stage,
        stage1_reserved,
        Some(submitted_at_ms),
        cancel,
        Some(started),
    )
    .await?;
    let mut frame = match stage1 {
        ImageStageOutput::Handoff(frame) => frame,
        ImageStageOutput::Asset(asset) => return Ok(asset),
    };
    handoff_guard.advance_stage(frame.byte_len(), after_gen_keep)?;
    let total = pipeline.upscale_stages.len();
    let max_after_stage: Vec<usize> = (0..total)
        .map(|idx| {
            pipeline.upscale_stages[idx + 1..]
                .iter()
                .map(|s| s.max_following_handoff_bytes)
                .max()
                .unwrap_or(0)
        })
        .collect();
    for (idx, up) in pipeline.upscale_stages.into_iter().enumerate() {
        let is_last = idx + 1 == total;
        let current_frame = frame;
        let stage = PreparedStage {
            model_id: up.model_id,
            memory: up.memory,
            load_if_single: up.load_if_single,
            start: Box::new(move |dev| (up.start)(dev, current_frame, is_last)),
        };
        let out = run_device_stage(app, stage, None, Some(submitted_at_ms), cancel, None).await?;
        match out {
            ImageStageOutput::Asset(asset) => return Ok(asset),
            ImageStageOutput::Handoff(next) => {
                frame = next;
                handoff_guard.advance_stage(frame.byte_len(), max_after_stage[idx])?;
            }
        }
    }
    Err(Fault::internal())
}

async fn submit(
    app: Arc<App>,
    job: ImageJob,
    cancel: CancellationToken,
    token_hash: Option<[u8; 32]>,
) -> Result<(String, oneshot::Receiver<Result<Asset>>)> {
    let id = crate::id("img");
    let submitted_at_ms = app.device.elapsed_ms();
    let backend = app.images.clone();
    let admission = app
        .preparations
        .clone()
        .try_acquire_owned()
        .map_err(|_| Fault::new("lane_limit", "The preparation queue is full"))?;
    if let ImageJob::Generate { model, .. } = &job
        && app.registry.as_ref().is_some_and(|registry| registry.get(model).is_some())
    {
        app.device.refresh_image_checkpoint(model.clone()).await?;
    }
    let input = job.clone();
    let tracked = app.tasks.token();
    let prepared = tokio::task::spawn_blocking(move || {
        let _tracked = tracked;
        let _admission = admission;
        backend.prepare_on_device(input)
    })
    .await
    .map_err(|_| Fault::internal())??;
    if cancel.is_cancelled() {
        return Err(Fault::new(
            "request_cancelled",
            "The image job was cancelled",
        ));
    }
    if let PreparedImage::GenThenUpscale(pipeline) = &prepared {
        let max_bytes = app.handoff.lock().unwrap().max_bytes();
        if pipeline.handoff_bytes > max_bytes {
            return Err(Fault::new(
                "request_too_large",
                "The handoff frame exceeds handoff_max_bytes",
            ));
        }
    }
    let model_checks: Vec<_> = if app.device.is_multi_model() {
        match &prepared {
            PreparedImage::Device(stage) => app
                .registry
                .as_ref()
                .is_some_and(|reg| reg.get(&stage.model_id).is_some())
                .then(|| vec![(stage.model_id.clone(), stage.memory)])
                .unwrap_or_default(),
            PreparedImage::GenThenUpscale(pipeline) => std::iter::once((
                pipeline.gen_stage.model_id.clone(),
                pipeline.gen_stage.memory,
            ))
            .chain(
                pipeline
                    .upscale_stages
                    .iter()
                    .map(|up| (up.model_id.clone(), up.memory)),
            )
            .filter(|(id, _)| {
                app.registry
                    .as_ref()
                    .is_some_and(|reg| reg.get(id).is_some())
            })
            .collect(),
            PreparedImage::Standalone(_) => Vec::new(),
        }
    } else {
        Vec::new()
    };
    for (id, mem) in model_checks {
        app.device.validate_model_request(id, mem).await?;
    }
    enum QueuedPrepared {
        Standalone(crate::backend::Prepared<dyn ImageRun>, Lease),
        Device(PreparedStage, Stage1Reservation),
        GenThenUpscale(PreparedPipeline, Stage1Reservation),
    }
    let queued = match prepared {
        PreparedImage::Standalone(prepared) => {
            let lease = app.device.reserve_text(prepared.memory)?;
            QueuedPrepared::Standalone(prepared, lease)
        }
        PreparedImage::Device(stage) => {
            let stage_id = stage.model_id.clone();
            let stage_mem = stage.memory;
            let reserved = reserve_stage1(&app, stage_id, stage_mem, None, &cancel).await?;
            QueuedPrepared::Device(stage, reserved)
        }
        PreparedImage::GenThenUpscale(pipeline) => {
            let stage_id = pipeline.gen_stage.model_id.clone();
            let stage_mem = pipeline.gen_stage.memory;
            let reserved =
                reserve_stage1(&app, stage_id, stage_mem, Some(submitted_at_ms), &cancel).await?;
            QueuedPrepared::GenThenUpscale(pipeline, reserved)
        }
    };
    let (admit_tx, admit_rx) = oneshot::channel();
    let (out_tx, out_rx) = oneshot::channel();
    let id_worker = id.clone();
    let tasks = app.tasks.clone();
    tasks.spawn(async move {
        let id = id_worker;
        let ttl = app.config.image_ttl();
        if let Err(fault) = app.store.create_job(id.clone(), job, ttl).await {
            let _ = admit_tx.send(Err(fault));
            return;
        }
        app.jobs.lock().unwrap().insert(id.clone(), cancel.clone());
        let _registered = Registered {
            app: app.clone(),
            id: id.clone(),
        };
        let (start_tx, start_rx) = oneshot::channel();
        let token = cancel.clone();
        let result = match queued {
            QueuedPrepared::Standalone(prepared, lease) => {
                let (gpu_tx, gpu_rx) = oneshot::channel();
                let outcome = app.device.submit_with_lease(lease, move || {
                    Box::new(ImageWork {
                        start: Some(prepared.start),
                        run: None,
                        token,
                        started: Some(start_tx),
                        output: Some(gpu_tx),
                    })
                });
                if let Err(fault) = outcome {
                    let _ = app
                        .store
                        .job_transition(id, "failed", Some(fault.code.into()), ttl)
                        .await;
                    let _ = admit_tx.send(Err(fault));
                    return;
                }
                if admit_tx.send(Ok(())).is_err() {
                    cancel.cancel();
                }
                if start_rx.await.is_ok() {
                    let _ = app
                        .store
                        .job_transition(id.clone(), "running", None, ttl)
                        .await;
                }
                gpu_rx.await.unwrap_or_else(|_| Err(Fault::internal()))
            }
            QueuedPrepared::Device(stage, reserved) => {
                if admit_tx.send(Ok(())).is_err() {
                    cancel.cancel();
                }
                let id_for_status = id.clone();
                let store_for_status = app.store.clone();
                let status_task = tokio::spawn(async move {
                    if start_rx.await.is_ok() {
                        let _ = store_for_status
                            .job_transition(id_for_status, "running", None, ttl)
                            .await;
                    }
                });
                let stage_res =
                    run_device_stage(&app, stage, Some(reserved), None, &cancel, Some(start_tx))
                        .await;
                let _ = status_task.await;
                stage_res.and_then(|out| match out {
                    ImageStageOutput::Asset(asset) => Ok(asset),
                    ImageStageOutput::Handoff(_) => Err(Fault::internal()),
                })
            }
            QueuedPrepared::GenThenUpscale(pipeline, reserved) => {
                if admit_tx.send(Ok(())).is_err() {
                    cancel.cancel();
                }
                let id_for_status = id.clone();
                let store_for_status = app.store.clone();
                let status_task = tokio::spawn(async move {
                    if start_rx.await.is_ok() {
                        let _ = store_for_status
                            .job_transition(id_for_status, "running", None, ttl)
                            .await;
                    }
                });
                let pipe_res =
                    run_pipeline(&app, pipeline, reserved, submitted_at_ms, &cancel, start_tx)
                        .await;
                let _ = status_task.await;
                pipe_res
            }
        };
        let result = if cancel.is_cancelled() {
            let _ = app.store.job_transition(id, "cancelled", None, ttl).await;
            Err(Fault::new(
                "request_cancelled",
                "The image job was cancelled",
            ))
        } else {
            match result {
                Ok(asset)
                    if asset.bytes.len() <= app.config.max_asset_bytes
                        && matches!(
                            asset.media_type,
                            "image/png" | "image/jpeg" | "image/webp"
                        ) =>
                {
                    let record = Asset {
                        media_type: asset.media_type,
                        bytes: asset.bytes.clone(),
                    };
                    match app
                        .store
                        .finish_job(id.clone(), record, ttl, cancel.clone(), token_hash)
                        .await
                    {
                        Ok(true) => Ok(asset),
                        Ok(false) => Err(Fault::new(
                            "request_cancelled",
                            "The image job was cancelled",
                        )),
                        Err(fault) => {
                            let _ = app
                                .store
                                .job_transition(id, "failed", Some(fault.code.into()), ttl)
                                .await;
                            Err(fault)
                        }
                    }
                }
                result => {
                    let fault = result.err().unwrap_or_else(|| {
                        Fault::new(
                            "invalid_asset",
                            "The image backend returned an invalid asset",
                        )
                    });
                    let _ = app
                        .store
                        .job_transition(id, "failed", Some(fault.code.into()), ttl)
                        .await;
                    Err(fault)
                }
            }
        };
        let _ = out_tx.send(result);
    });
    admit_rx.await.map_err(|_| Fault::internal())??;
    Ok((id, out_rx))
}

async fn read_payload(app: &Arc<App>, req: Request, route: Route) -> Result<Value> {
    let multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("multipart/form-data"));
    if !multipart {
        return Json::<Value>::from_request(req, app)
            .await
            .map(|r| r.0)
            .map_err(crate::json_rejection);
    }
    if !matches!(route, Route::Edit | Route::Upscale) {
        return Err(invalid("Use a JSON object for this route"));
    }
    let mut parts = Multipart::from_request(req, app)
        .await
        .map_err(|_| invalid("Invalid multipart body"))?;
    let mut values = serde_json::Map::new();
    while let Some(part) = parts
        .next_field()
        .await
        .map_err(|_| invalid("Invalid multipart field"))?
    {
        let name = part
            .name()
            .ok_or_else(|| invalid("Multipart fields require names"))?
            .to_owned();
        let name: String = match name.as_str() {
            "image" if matches!(route, Route::Edit) => "base".into(),
            name => name.into(),
        };
        if values.contains_key(&name) {
            return Err(invalid("Duplicate multipart field"));
        }
        let value = if matches!(name.as_str(), "base" | "image" | "mask" | "input") {
            let mime = part
                .content_type()
                .unwrap_or("application/octet-stream")
                .to_owned();
            let bytes = part
                .bytes()
                .await
                .map_err(|_| invalid("Invalid image field"))?;
            json!(format!("data:{mime};base64,{}", STANDARD.encode(bytes)))
        } else {
            let text = part
                .text()
                .await
                .map_err(|_| invalid("Invalid multipart text field"))?;
            match name.as_str() {
                "n" | "scale" | "seed" | "strength" | "tile_size" | "steps" | "cfg" => serde_json::from_str(&text)
                    .map_err(|_| invalid("Expected a numeric multipart field"))?,
                "references" | "controls" | "loras" | "post_processors" => {
                    serde_json::from_str(&text)
                        .map_err(|_| invalid("Expected a JSON multipart field"))?
                }
                _ => json!(text),
            }
        };
        values.insert(name, value);
    }
    Ok(Value::Object(values))
}

fn optional_string(value: &Value) -> Result<Option<String>> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) if !text.is_empty() => Ok(Some(text.clone())),
        _ => Err(invalid("Expected nonempty image or string value")),
    }
}

fn resolve_image_model(app: &App, role: &str, requested: Option<String>, fallback: &str) -> Result<String> {
    if let Some(registry) = app.registry.as_deref() {
        return Ok(registry.resolve_for_role(role, requested.as_deref())?.id.clone());
    }
    Ok(requested.unwrap_or_else(|| fallback.into()))
}

fn normalize(app: &App, value: Value, route: Route) -> Result<ImageJob> {
    if !value.is_object() {
        return Err(invalid("Expected a JSON object"));
    }
    if !value["n"].is_null() && value["n"].as_u64() != Some(1) {
        return Err(invalid("One output per image job is supported"));
    }
    if ["output", "output_path", "dump_stages", "dump_stages_dir", "noise", "noise_file", "noise_path", "sigmas"]
        .into_iter().any(|key| !value[key].is_null())
    {
        return Err(invalid("Image requests cannot specify file output, noise files or a custom sigma schedule"));
    }
    let operation = value["operation"].as_str().unwrap_or("generate");
    if matches!(route, Route::Job) && !matches!(operation, "generate" | "upscale") {
        return Err(invalid("Unsupported image job operation"));
    }
    if matches!(route, Route::Upscale) || (matches!(route, Route::Job) && operation == "upscale") {
        let model = resolve_image_model(
            app,
            "upscale",
            optional_string(&value["model"])?,
            "real_esrgan_x4_plus",
        )?;
        return Ok(ImageJob::Upscale {
            model,
            input: optional_string(&value["input"])?
                .or(optional_string(&value["image"])?)
                .ok_or_else(|| invalid("Upscale requires an input image"))?,
            scale: serde_json::from_value(value["scale"].clone())
                .map_err(|_| invalid("Invalid scale"))?,
            tile_size: serde_json::from_value(value["tile_size"].clone())
                .map_err(|_| invalid("Invalid tile_size"))?,
        });
    }
    let base = optional_string(&value["base"])?.or(optional_string(&value["image"])?);
    let mask = optional_string(&value["mask"])?;
    if base.is_none() && (matches!(route, Route::Edit) || mask.is_some()) {
        return Err(invalid("An edit or mask requires a base image"));
    }
    let size = match &value["size"] {
        Value::Null => ImageSizeSpec::Exact {
            width: 1024,
            height: 1024,
        },
        Value::String(size) => {
            let (width, height) = size
                .split_once('x')
                .ok_or_else(|| invalid("Size must be WIDTHxHEIGHT"))?;
            ImageSizeSpec::Exact {
                width: width.parse().map_err(|_| invalid("Invalid width"))?,
                height: height.parse().map_err(|_| invalid("Invalid height"))?,
            }
        }
        value => {
            serde_json::from_value(value.clone()).map_err(|_| invalid("Invalid image size"))?
        }
    };
    match size {
        ImageSizeSpec::Exact { width, height } if width == 0 || height == 0 => {
            return Err(invalid("Dimensions must be positive"));
        }
        ImageSizeSpec::MaxArea { max_pixels: 0 } => {
            return Err(invalid("Image area must be positive"));
        }
        ImageSizeSpec::AspectPreset { num, den, max_side }
            if num == 0 || den == 0 || max_side == 0 =>
        {
            return Err(invalid("Aspect dimensions must be positive"));
        }
        _ => {}
    }
    let strength: Option<f32> = serde_json::from_value(value["strength"].clone())
        .map_err(|_| invalid("Invalid strength"))?;
    if strength.is_some_and(|n| !(0.0..=1.0).contains(&n)) {
        return Err(invalid("Strength must be between zero and one"));
    }
    let model = resolve_image_model(
        app,
        "image",
        optional_string(&value["model"])?,
        "moss-image",
    )?;
    Ok(ImageJob::Generate {
        model,
        prompt: optional_string(&value["prompt"])?
            .ok_or_else(|| invalid("A prompt is required"))?,
        negative_prompt: optional_string(&value["negative_prompt"])?,
        size,
        base,
        mask,
        strength,
        controls: serde_json::from_value::<Option<Vec<Value>>>(value["controls"].clone())
            .map_err(|_| invalid("Invalid controls"))?
            .unwrap_or_default(),
        references: serde_json::from_value::<Option<Vec<String>>>(value["references"].clone())
            .map_err(|_| invalid("Invalid references"))?
            .unwrap_or_default(),
        loras: serde_json::from_value::<Option<Vec<_>>>(value["loras"].clone())
            .map_err(|_| invalid("Invalid loras"))?
            .unwrap_or_default(),
        post_processors: serde_json::from_value::<Option<Vec<_>>>(
            value["post_processors"].clone(),
        )
        .map_err(|_| invalid("Invalid post_processors"))?
        .unwrap_or_default(),
        seed: Some(serde_json::from_value::<Option<u64>>(value["seed"].clone())
            .map_err(|_| invalid("Invalid seed"))?
            .unwrap_or_else(crate::random_seed)),
        options: serde_json::from_value(value)
            .map_err(|_| invalid("Invalid steps, cfg or sampler"))?,
    })
}

fn image_url_base(app: &App, req: &Request) -> Result<String> {
    if let Some(base) = &app.public_base_url {
        return Ok(base.clone());
    }
    let invalid_host = || invalid("The request has an invalid Host authority");
    let mut hosts = req.headers().get_all(header::HOST).iter();
    let host = hosts.next().map(|value| value.to_str().map_err(|_| invalid_host())).transpose()?;
    if hosts.next().is_some() {
        return Err(invalid_host());
    }
    let authority = req.uri().authority().map(|authority| authority.as_str());
    if [host, authority].into_iter().flatten().any(|value| !crate::config::valid_authority(value))
        || matches!((host, authority), (Some(host), Some(authority)) if !host.eq_ignore_ascii_case(authority))
    {
        return Err(invalid_host());
    }
    Ok(format!("http://{}", authority.or(host).map_or_else(|| app.config.listen.to_string(), str::to_owned)))
}

fn asset_token() -> String {
    let mut bytes = [0; 32];
    bytes[..16].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    bytes[16..].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    URL_SAFE_NO_PAD.encode(bytes)
}

async fn synchronous(app: Arc<App>, req: Request, route: Route) -> Result<Response> {
    let base = image_url_base(&app, &req);
    let value = read_payload(&app, req, route).await?;
    let url = match value.get("response_format") {
        None | Some(Value::Null) => None,
        Some(format) if format == "b64_json" => None,
        Some(format) if format == "url" => Some((base?, asset_token())),
        _ => return Err(invalid("Unsupported response_format")),
    };
    let token_hash = url.as_ref().map(|(_, token)| crate::hash(token));
    let job = normalize(&app, value, route)?;
    let guard = CancelOnDrop(app.abort_inflight.child_token());
    let (id, output) = submit(app, job, guard.0.clone(), token_hash).await?;
    let asset = output.await.map_err(|_| Fault::internal())??;
    let item = if let Some((base, token)) = url {
        json!({"url":format!("{base}/vf/v1/assets/{id}?token={token}")})
    } else {
        json!({"b64_json":STANDARD.encode(asset.bytes)})
    };
    Ok(Json(json!({"created":now(),"data":[item]})).into_response())
}

pub(crate) async fn generation(State(app): State<Arc<App>>, req: Request) -> Result<Response> {
    synchronous(app, req, Route::Generation).await
}

pub(crate) async fn edit(State(app): State<Arc<App>>, req: Request) -> Result<Response> {
    synchronous(app, req, Route::Edit).await
}

pub(crate) async fn upscale(State(app): State<Arc<App>>, req: Request) -> Result<Response> {
    synchronous(app, req, Route::Upscale).await
}

pub(crate) async fn create(State(app): State<Arc<App>>, req: Request) -> Result<Response> {
    let job = normalize(&app, read_payload(&app, req, Route::Job).await?, Route::Job)?;
    let (id, _) = submit(app.clone(), job, app.abort_inflight.child_token(), None).await?;
    Ok((
        StatusCode::ACCEPTED,
        [(header::LOCATION, format!("/vf/v1/image-jobs/{id}"))],
        Json(json!({"id":id,"status":"queued"})),
    )
        .into_response())
}

pub(crate) async fn get(State(app): State<Arc<App>>, Path(id): Path<String>) -> Result<Response> {
    Ok(Json(app.store.job(id).await?).into_response())
}

pub(crate) async fn cancel(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Response> {
    // Signal before waiting on SQLite. A dropped DELETE cannot strand device work.
    if let Some(token) = app.jobs.lock().unwrap().get(&id) {
        token.cancel();
    }
    // The conditional terminal write leaves an already completed asset intact.
    app.store
        .job_transition(id.clone(), "cancelled", None, app.config.image_ttl())
        .await?;
    Ok(Json(app.store.job(id).await?).into_response())
}

pub(crate) async fn asset(State(app): State<Arc<App>>, Path(id): Path<String>) -> Result<Response> {
    let (media_type, bytes) = app.store.asset(id).await?;
    Response::builder()
        .header(header::CONTENT_TYPE, media_type)
        .header(header::CACHE_CONTROL, "private, no-store")
        .header(header::REFERRER_POLICY, "no-referrer")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(Body::from(bytes))
        .map_err(|_| Fault::internal())
}

pub(crate) type Jobs = std::sync::Mutex<HashMap<String, CancellationToken>>;
