use std::{
    collections::HashMap,
    sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}},
    },
    time::Instant,
};

use axum::{
    Json,
    body::Body,
    extract::{FromRequest, Multipart, Path, Query, Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::{Engine, engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD}};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::{
    App,
    backend::{
        Asset, Fault, ImageDetails, ImageDevice, ImageIssue, ImageJob, ImageRun, ImageStage,
        ImageStageOutput, Memory, PreparedImage,
        PreparedPipeline, PreparedStage, Result,
    },
    coordinator::{CancelOnDrop, Lease, PendingAdmission, Work},
    governor::WorkClass,
    protocol::ImageSizeSpec,
    store::{Idempotency, now},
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
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    token: CancellationToken,
    active: Arc<ActiveImageJob>,
    started: Option<oneshot::Sender<Instant>>,
    output: Option<oneshot::Sender<Result<Asset>>>,
    pending: Option<(oneshot::Sender<Result<Asset>>, Result<Asset>)>,
}

impl Work for ImageWork {
    fn class(&self) -> WorkClass {
        WorkClass::ImageBlockGroup
    }
    fn runnable(&self) -> bool {
        true
    }
    fn waiting_io(&self) -> bool {
        !self.token.is_cancelled() && self.run.as_ref().is_some_and(|run| run.waiting_io())
    }
    fn set_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        if let Some(run) = self.run.as_mut() {
            run.set_wake(wake.clone());
        }
        self.wake = Some(wake);
    }

    fn cancelled(&self) -> bool {
        self.token.is_cancelled()
    }
    fn advance(&mut self) -> bool {
        let result = if self.token.is_cancelled() {
            if let Some(run) = self.run.as_mut() {
                run.abort();
            }
            self.run.take();
            Err(Fault::new(
                "request_cancelled",
                "The image job was cancelled",
            ))
        } else {
            if let Some(sender) = self.started.take() {
                let _ = sender.send(Instant::now());
            }
            let result = (|| {
                if let Some(start) = self.start.take() {
                    self.active.set_stage(ImageStage::LoadingModel);
                    let mut run = start()?;
                    if let Some(wake) = self.wake.clone() {
                        run.set_wake(wake);
                    }
                    self.run = Some(run);
                }
                let run = self.run.as_mut().unwrap();
                let result = run.advance();
                self.active.update(run.as_ref());
                result
            })();
            match result {
                Ok(None) => return false,
                Ok(Some(asset)) => {
                    self.run.take();
                    Ok(asset)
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

impl Drop for ImageWork {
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

struct DeviceImageWork {
    model_id: String,
    load_if_single: Option<Box<dyn FnOnce() -> Result<Box<dyn ImageDevice>> + Send>>,
    start: Option<Box<dyn FnOnce(&mut dyn ImageDevice) -> Result<Box<dyn ImageRun>> + Send>>,
    run: Option<Box<dyn ImageRun>>,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    token: CancellationToken,
    active: Arc<ActiveImageJob>,
    started: Option<oneshot::Sender<Instant>>,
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

    fn waiting_io(&self) -> bool {
        !self.token.is_cancelled() && self.run.as_ref().is_some_and(|run| run.waiting_io())
    }

    fn set_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        if let Some(run) = self.run.as_mut() {
            run.set_wake(wake.clone());
        }
        self.wake = Some(wake);
    }

    fn cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    fn l1_sync_model(&self) -> Option<&str> {
        Some(&self.model_id)
    }

    fn abort_with(&mut self, fault: Fault) {
        if let Some(run) = self.run.as_mut() {
            run.abort();
        }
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
                run.abort();
            }
            self.run.take();
            Err(Fault::new(
                "request_cancelled",
                "The image job was cancelled",
            ))
        } else {
            if let Some(sender) = self.started.take() {
                let _ = sender.send(Instant::now());
            }
            let result = (|| {
                if let Some(start) = self.start.take() {
                    if self.active.stage() != ImageStage::Upscaling {
                        self.active.set_stage(ImageStage::LoadingModel);
                    }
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
                    if self.active.stage() != ImageStage::Upscaling {
                        self.active.set_stage(ImageStage::EncodingPrompt);
                    }
                    let mut run = start(dev.as_mut())?;
                    if let Some(wake) = self.wake.clone() {
                        run.set_wake(wake);
                    }
                    self.run = Some(run);
                }
                let run = self.run.as_mut().unwrap();
                let result = run.advance_stage();
                self.active.update(run.as_ref());
                result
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
        self.app.jobs.entries.lock().unwrap().remove(&self.id);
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
    active: Arc<ActiveImageJob>,
    started: Option<oneshot::Sender<Instant>>,
) -> Result<ImageStageOutput> {
    let cancel = &active.cancel;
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
            wake: None,
            token,
            active,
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
    active: Arc<ActiveImageJob>,
    started: oneshot::Sender<Instant>,
) -> Result<Asset> {
    let cancel = &active.cancel;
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
        active.clone(),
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
    active.set_stage(ImageStage::Upscaling);
    for (idx, up) in pipeline.upscale_stages.into_iter().enumerate() {
        let is_last = idx + 1 == total;
        let current_frame = frame;
        let stage = PreparedStage {
            model_id: up.model_id,
            memory: up.memory,
            load_if_single: up.load_if_single,
            start: Box::new(move |dev| (up.start)(dev, current_frame, is_last)),
        };
        let out = run_device_stage(app, stage, None, Some(submitted_at_ms), active.clone(), None,
        ).await?;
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

/// The model and lane memory of each device stage. A standalone run has no model.
fn stages<'a>(app: &App, prepared: &'a PreparedImage) -> Result<Vec<(Option<&'a str>, Memory)>> {
    Ok(match prepared {
        PreparedImage::Standalone(prepared) => vec![(None, prepared.memory)],
        PreparedImage::Device(stage) => vec![(Some(stage.model_id.as_str()), stage.memory)],
        PreparedImage::GenThenUpscale(pipeline) => {
            if pipeline.handoff_bytes > app.handoff.lock().unwrap().max_bytes() {
                return Err(Fault::new(
                    "request_too_large", "The handoff frame exceeds handoff_max_bytes",
                ).at("/post_processors"));
            }
            let first = &pipeline.gen_stage;
            std::iter::once((Some(first.model_id.as_str()), first.memory))
                .chain(pipeline.upscale_stages.iter().map(|up| (Some(up.model_id.as_str()), up.memory)))
                .collect()
        }
    })
}

/// Check a stage that no admission engine owns against the configured budget.
fn check_configured_budget(app: &App, memory: Memory) -> Result<()> {
    if app.config.metal_cap_bytes.is_some_and(|cap| memory.wired > cap)
        || app.config.policy_cap_bytes.is_some_and(|cap| memory.peak > cap)
    {
        return Err(Fault::new(
            "request_too_large_for_model", "The image job exceeds the configured memory budget",
        ).at("/model"));
    }
    Ok(())
}

fn check_not_cancelled(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(Fault::new("request_cancelled", "The image job was cancelled"));
    }
    Ok(())
}

/// Prepare a job for admission. The device thread takes over a changed checkpoint first and
/// then checks each stage, so both calls wait for the running device step.
async fn prepare(
    app: &Arc<App>,
    job: ImageJob,
    cancel: &CancellationToken,
) -> Result<(PreparedImage, ImageDetails)> {
    let registered = |id: &str| app.registry.as_ref().is_some_and(|registry| registry.get(id).is_some());
    let model = job_model(&job);
    if registered(model) {
        app.device.refresh_image_checkpoint(model.to_owned(), cancel).await?;
    }
    let admission = app.acquire_preparation(cancel).await?;
    let backend = app.images.clone();
    let tracked = app.tasks.token();
    let cancel_flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
    let watcher_flag = cancel_flag.clone();
    let watcher_cancel = cancel.clone();
    let watcher = tokio::spawn(async move {
        watcher_cancel.cancelled().await;
        watcher_flag.store(true, Release);
    });
    struct CancelFlagGuard {
        cancel_flag: Arc<AtomicBool>,
        watcher: tokio::task::JoinHandle<()>,
        completed: bool,
    }
    impl Drop for CancelFlagGuard {
        fn drop(&mut self) {
            if !self.completed {
                self.cancel_flag.store(true, Release);
            }
            self.watcher.abort();
        }
    }
    let mut guard = CancelFlagGuard {
        cancel_flag: cancel_flag.clone(),
        watcher,
        completed: false,
    };
    let worker_cancel = cancel_flag.clone();
    let prepared_result = tokio::task::spawn_blocking(move || {
        let _tracked = tracked;
        let _admission = admission;
        backend.prepare_with_details_cancellable(job, Some(worker_cancel))
    })
    .await
    .map_err(|_| Fault::internal())?;
    guard.completed = true;
    drop(guard);
    let (prepared, mut details) = prepared_result?;
    if cancel_flag.load(Acquire) {
        return Err(Fault::new("request_cancelled", "The image job was cancelled"));
    }
    for (id, memory) in stages(app, &prepared)? {
        match id.filter(|id| registered(id)) {
            Some(id) => app.device.validate_model_request(id.to_owned(), memory, cancel).await
                .map_err(|fault| fault.at("/model"))?,
            None => check_configured_budget(app, memory)?,
        }
    }
    if details.effective["weights_digest"].is_null()
        && let Some(digest) = details.effective["model"].as_str().and_then(|model| app.device.weights_digest(model))
    {
        details.effective["weights_digest"] = json!(digest);
    }
    check_not_cancelled(cancel)?;
    Ok((prepared, details))
}

/// Validate a job and estimate its memory without the device thread, so a running device step
/// never delays the answer. It reads the published request envelopes and the files on disk and
/// changes no model state.
async fn preview(
    app: &Arc<App>,
    job: ImageJob,
    cancel: &CancellationToken,
) -> Result<(ImageDetails, Memory)> {
    let admission = app.acquire_preparation(cancel).await?;
    let tracked = app.tasks.token();
    let worker = app.clone();
    let report = tokio::task::spawn_blocking(move || {
        let _tracked = tracked;
        let _admission = admission;
        preview_blocking(&worker, job)
    })
    .await
    .map_err(|_| Fault::internal())??;
    check_not_cancelled(cancel)?;
    Ok(report)
}

fn preview_blocking(app: &App, job: ImageJob) -> Result<(ImageDetails, Memory)> {
    let mut catalog = app.registry.as_deref().zip(app.device.request_envelopes()?)
        .map(|(registry, envelopes)| (registry, envelopes.as_ref().clone()));
    let model = job_model(&job).to_owned();
    let seed_omitted = matches!(job, ImageJob::Generate { seed: None, .. });
    let changed = match &mut catalog {
        Some((registry, envelopes)) => envelopes.refresh_from_disk(registry, &model)?,
        None => false,
    };
    let changed = catalog.as_ref().filter(|_| changed)
        .and_then(|(_, envelopes)| Some((envelopes.get(&model)?.spec.as_ref(), &envelopes.budget)));
    let (prepared, mut details) = app.images.plan(job, changed)?;
    if seed_omitted && let Some(effective) = details.effective.as_object_mut() {
        effective.remove("seed");
    }
    let mut estimate = Memory::default();
    for (id, memory) in stages(app, &prepared)? {
        let mut total = memory;
        if let Some((registry, envelopes)) = &mut catalog
            && let Some(id) = id.filter(|id| envelopes.get(id).is_some())
        {
            if id != model {
                envelopes.refresh_from_disk(registry, id).map_err(|fault| fault.at("/model"))?;
            }
            let envelope = envelopes.get(id).unwrap();
            let spec = &envelope.spec;
            total = spec.request_lane_memory(memory);
            envelopes.check(id, total).map_err(|denied| denied.fault.at("/model"))?;
            if !envelope.staged() {
                total = Memory {
                    wired: spec.full_wired_bytes.saturating_add(total.wired),
                    peak: spec.full_peak_bytes.saturating_add(total.peak),
                }.max(spec.load_peak_memory());
            }
        } else {
            check_configured_budget(app, memory)?;
        }
        estimate = estimate.max(total);
    }
    if details.effective["weights_digest"].is_null()
        && let Some((_, envelopes)) = &catalog
        && let Some(envelope) = details.effective["model"].as_str().and_then(|id| envelopes.get(id))
    {
        details.effective["weights_digest"] = json!(envelope.spec.weights_digest);
    }
    Ok((details, estimate))
}

fn job_model(job: &ImageJob) -> &str {
    match job {
        ImageJob::Generate { model, .. } | ImageJob::Upscale { model, .. } => model,
    }
}

enum QueuedPrepared {
    Standalone(crate::backend::Prepared<dyn ImageRun>, Lease),
    Device(PreparedStage, Stage1Reservation),
    GenThenUpscale(PreparedPipeline, Stage1Reservation),
}

async fn reserve(
    app: &App,
    prepared: PreparedImage,
    submitted_at_ms: u64,
    cancel: &CancellationToken,
) -> Result<QueuedPrepared> {
    Ok(match prepared {
        PreparedImage::Standalone(prepared) => {
            let lease = app.device.reserve_text(prepared.memory)?;
            QueuedPrepared::Standalone(prepared, lease)
        }
        PreparedImage::Device(stage) => {
            let reserved = reserve_stage1(app, stage.model_id.clone(), stage.memory, None, cancel).await?;
            QueuedPrepared::Device(stage, reserved)
        }
        PreparedImage::GenThenUpscale(pipeline) => {
            let stage = &pipeline.gen_stage;
            let reserved = reserve_stage1(
                app, stage.model_id.clone(), stage.memory, Some(submitted_at_ms), cancel,
            ).await?;
            QueuedPrepared::GenThenUpscale(pipeline, reserved)
        }
    })
}

async fn submit(
    app: Arc<App>,
    mut job: ImageJob,
    cancel: CancellationToken,
    token_hash: Option<[u8; 32]>,
    key: Option<Idempotency>,
) -> Result<(String, Option<oneshot::Receiver<Result<Asset>>>)> {
    let submitted_at = Instant::now();
    let submitted_at_ms = app.device.elapsed_ms();
    if let ImageJob::Generate { seed, .. } = &mut job {
        seed.get_or_insert_with(crate::random_seed);
    }
    let (prepared, details) = match prepare(&app, job.clone(), &cancel).await {
        Ok(prepared) => prepared,
        Err(fault) => {
            if let Some(key) = key
                && let Some(id) = app.store.job_for_key(key).await?
            {
                return Ok((id, None));
            }
            return Err(fault);
        }
    };
    let id = crate::id("img");
    let (admit_tx, admit_rx) = oneshot::channel();
    let (out_tx, out_rx) = oneshot::channel();
    let tasks = app.tasks.clone();
    let worker_id = id.clone();
    tasks.spawn(async move {
        let id = worker_id;
        let ttl = app.config.image_ttl();
        let active = app.jobs.register(id.clone(), cancel.clone(), &details);
        let _registered = Registered { app: app.clone(), id: id.clone(),
        };
        let has_key = key.is_some();
        let queued = async {
            if !has_key {
                let queued = reserve(&app, prepared, submitted_at_ms, &cancel).await?;
                app.store.create_job(id.clone(), job, ttl, None).await?;
                return Ok(Ok(queued));
            }
            if let Some(existing) = app.store.create_job(id.clone(), job, ttl, key).await? {
                return Ok(Err(existing));
            }
            reserve(&app, prepared, submitted_at_ms, &cancel).await.map(Ok)
        };
        let queued = match queued.await {
            Ok(Ok(queued)) => queued,
            Ok(Err(existing)) => {
                let _ = admit_tx.send(Ok(Some(existing)));
                return;
            }
            Err(fault) => {
                if has_key {
                    let _ = app.store.job_transition(id, "failed", Some(fault.code.into()), ttl).await;
                }
                let _ = admit_tx.send(Err(fault));
                return;
            }
        };
        let (start_tx, start_rx) = oneshot::channel::<Instant>();
        let status_app = app.clone();
        let status_id = id.clone();
        let status_task = tokio::spawn(async move {
            let Ok(started_at) = start_rx.await else { return 0 };
            let _ = status_app.store.job_transition(status_id, "running", None, ttl).await;
            started_at.duration_since(submitted_at).as_millis() as u64
        });
        let result = match queued {
            QueuedPrepared::Standalone(prepared, lease) => {
                let (gpu_tx, gpu_rx) = oneshot::channel();
                let token = cancel.clone();
                let outcome = app.device.submit_with_lease(lease, move || {
                    Box::new(ImageWork {
                        start: Some(prepared.start),
                        run: None,
                        wake: None,
                        token,
                        active,
                        started: Some(start_tx),
                        output: Some(gpu_tx),
                        pending: None,
                    })
                });
                if let Err(fault) = outcome {
                    let _ = app.store.job_transition(id, "failed", Some(fault.code.into()), ttl).await;
                    let _ = admit_tx.send(Err(fault));
                    return;
                }
                if admit_tx.send(Ok(None)).is_err() && !has_key {
                    cancel.cancel();
                }
                gpu_rx.await.unwrap_or_else(|_| Err(Fault::internal()))
            }
            QueuedPrepared::Device(stage, reserved) => {
                if admit_tx.send(Ok(None)).is_err() && !has_key {
                    cancel.cancel();
                }
                run_device_stage(&app, stage, Some(reserved), None, active, Some(start_tx)).await
                    .and_then(|out| match out {
                        ImageStageOutput::Asset(asset) => Ok(asset),
                        ImageStageOutput::Handoff(_) => Err(Fault::internal()),
                    })
            }
            QueuedPrepared::GenThenUpscale(pipeline, reserved) => {
                if admit_tx.send(Ok(None)).is_err() && !has_key {
                    cancel.cancel();
                }
                run_pipeline(&app, pipeline, reserved, submitted_at_ms, active, start_tx).await
            }
        };
        let queued_ms = status_task.await.unwrap_or_default();
        let result = if cancel.is_cancelled() {
            let _ = app.store.job_transition(id, "cancelled", None, ttl).await;
            Err(Fault::new("request_cancelled", "The image job was cancelled",
            ))
        } else {
            match result {
                Ok(asset) if asset.bytes.len() <= app.config.max_asset_bytes
                    && matches!(asset.media_type, "image/png" | "image/jpeg" | "image/webp") =>
                {
                    let elapsed_ms = submitted_at.elapsed().as_millis() as u64;
                    let result = image_result(details, &asset, elapsed_ms, queued_ms);
                    let record = Asset { media_type: asset.media_type, bytes: asset.bytes.clone(),
                    };
                    match app.store.finish_job(id.clone(), record, result, ttl, cancel, token_hash).await {
                        Ok(true) => Ok(asset),
                        Ok(false) => Err(Fault::new("request_cancelled", "The image job was cancelled",
                        )),
                        Err(fault) => {
                            let _ = app.store.job_transition(id, "failed", Some(fault.code.into()), ttl).await;
                            Err(fault)
                        }
                    }
                }
                result => {
                    let fault = result.err().unwrap_or_else(|| {
                        Fault::new(
                        "invalid_asset", "The image backend returned an invalid asset",
                    )
                    });
                    let _ = app.store.job_transition(id, "failed", Some(fault.code.into()), ttl).await;
                    Err(fault)
                }
            }
        };
        let _ = out_tx.send(result);
    });
    let existing = admit_rx.await.map_err(|_| Fault::internal())??;
    Ok(match existing {
        Some(id) => (id, None),
        None => (id, Some(out_rx)),
    })
}

fn image_result(details: ImageDetails, asset: &Asset, elapsed_ms: u64, queued_ms: u64) -> Value {
    // Native jobs return PNG. Read the output dimensions after any post-processors.
    let dimensions = asset.bytes.get(..24).filter(|bytes| bytes.starts_with(b"\x89PNG\r\n\x1a\n") && &bytes[12..16] == b"IHDR").map(|bytes| {
            (
        u32::from_be_bytes(bytes[16..20].try_into().unwrap()),
        u32::from_be_bytes(bytes[20..24].try_into().unwrap()),
    )
        });
    json!({
        "width": dimensions.map_or_else(|| details.effective["width"].clone(), |d| json!(d.0)),
        "height": dimensions.map_or_else(|| details.effective["height"].clone(), |d| json!(d.1)),
        "seed": details.effective["seed"],
        "weights_digest": details.effective["weights_digest"],
        "effective": details.effective,
        "loras": details.loras,
        "elapsed_ms": elapsed_ms,
        "queued_ms": queued_ms,
        "warnings": details.warnings,
    })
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
        return Ok(registry.resolve_for_role(role, requested.as_deref()).map_err(|fault| fault.at("/model"))?.id.clone());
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
    let operation = if value["operation"].is_null() {
        Some("generate")
    } else {
        value["operation"].as_str()
    };
    if matches!(route, Route::Job) && !matches!(operation, Some("generate" | "upscale")) {
        return Err(invalid("Unsupported image job operation").at("/operation"));
    }
    if matches!(route, Route::Upscale) || (matches!(route, Route::Job) && operation == Some("upscale")) {
        let model = resolve_image_model(
            app,
            "upscale",
            optional_string(&value["model"]).map_err(|fault| fault.at("/model"))?,
            "real_esrgan_x4_plus",
        )?;
        return Ok(ImageJob::Upscale {
            model,
            input: optional_string(&value["input"]).map_err(|fault| fault.at("/input"))?
                .or(optional_string(&value["image"]).map_err(|fault| fault.at("/image"))?)
                .ok_or_else(|| invalid("Upscale requires an input image").at("/input"))?,
            scale: serde_json::from_value(value["scale"].clone())
                .map_err(|_| invalid("Invalid scale").at("/scale"))?,
            tile_size: serde_json::from_value(value["tile_size"].clone())
                .map_err(|_| invalid("Invalid tile_size").at("/tile_size"))?,
        });
    }
    let base = optional_string(&value["base"]).map_err(|fault| fault.at("/base"))?.or(optional_string(&value["image"]).map_err(|fault| fault.at("/image"))?);
    let mask = optional_string(&value["mask"]).map_err(|fault| fault.at("/mask"))?;
    if base.is_none() && (matches!(route, Route::Edit) || mask.is_some()) {
        return Err(invalid("An edit or mask requires a base image").at("/base"));
    }
    let size = match &value["size"] {
        Value::String(size) if size != "auto" => {
            let (width, height) = size
                .split_once('x')
                .ok_or_else(|| invalid("Size must be WIDTHxHEIGHT").at("/size"))?;
            ImageSizeSpec::Exact {
                width: width.parse().map_err(|_| invalid("Invalid width").at("/size"))?,
                height: height.parse().map_err(|_| invalid("Invalid height").at("/size"))?,
            }
        }
        Value::Null | Value::String(_) => ImageSizeSpec::Exact {
            width: 1024,
            height: 1024,
        },
        value => serde_json::from_value(value.clone()).map_err(|_| invalid("Invalid image size").at("/size"))?,
    };
    match size {
        ImageSizeSpec::Exact { width, height } if width == 0 || height == 0 => {
            return Err(invalid("Dimensions must be positive").at("/size"));
        }
        ImageSizeSpec::MaxArea { max_pixels: 0 } => {
            return Err(invalid("Image area must be positive").at("/size"));
        }
        ImageSizeSpec::AspectPreset { num, den, max_side }
            if num == 0 || den == 0 || max_side == 0 =>
        {
            return Err(invalid("Aspect dimensions must be positive").at("/size"));
        }
        _ => {}
    }
    let strength: Option<f32> = serde_json::from_value(value["strength"].clone())
        .map_err(|_| invalid("Invalid strength").at("/strength"))?;
    if strength.is_some_and(|n| !(0.0..=1.0).contains(&n)) {
        return Err(invalid("Strength must be between zero and one").at("/strength"));
    }
    let model = resolve_image_model(
        app,
        "image",
        optional_string(&value["model"]).map_err(|fault| fault.at("/model"))?,
        "moss-image",
    )?;
    Ok(ImageJob::Generate {
        model,
        prompt: optional_string(&value["prompt"]).map_err(|fault| fault.at("/prompt"))?
            .ok_or_else(|| invalid("A prompt is required").at("/prompt"))?,
        negative_prompt: optional_string(&value["negative_prompt"]).map_err(|fault| fault.at("/negative_prompt"))?,
        size,
        base,
        mask,
        strength,
        controls: serde_json::from_value::<Option<Vec<Value>>>(value["controls"].clone())
            .map_err(|_| invalid("Invalid controls").at("/controls"))?
            .unwrap_or_default(),
        references: serde_json::from_value::<Option<Vec<String>>>(value["references"].clone())
            .map_err(|_| invalid("Invalid references").at("/references"))?
            .unwrap_or_default(),
        loras: serde_json::from_value::<Option<Vec<_>>>(value["loras"].clone())
            .map_err(|_| invalid("Invalid loras").at("/loras"))?
            .unwrap_or_default(),
        post_processors: serde_json::from_value::<Option<Vec<_>>>(
            value["post_processors"].clone())
        .map_err(|_| invalid("Invalid post_processors").at("/post_processors"))?
        .unwrap_or_default(),
        seed: serde_json::from_value(value["seed"].clone())
            .map_err(|_| invalid("Invalid seed").at("/seed"))?,
        options: crate::backend::GenerationOptions {
            steps: serde_json::from_value(value["steps"].clone())
                .map_err(|_| invalid("Invalid steps").at("/steps"))?,
            cfg: serde_json::from_value(value["cfg"].clone())
                .map_err(|_| invalid("Invalid cfg").at("/cfg"))?,
            sampler: serde_json::from_value(value["sampler"].clone())
                .map_err(|_| invalid("Invalid sampler").at("/sampler"))?,
            precision: match &value["precision"] {
                Value::Null => None,
                Value::String(precision) => {
                    Some(precision.parse().map_err(|error: String| invalid(error).at("/precision"))?)
                }
                _ => return Err(invalid("Image precision must be a string").at("/precision")),
            },
        },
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
    let (id, output) = submit(app, job, guard.0.clone(), token_hash, None).await?;
    let asset = output.ok_or_else(Fault::internal)?.await.map_err(|_| Fault::internal())??;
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

fn job_request(app: &App, value: Value) -> Result<(ImageJob, Option<Idempotency>)> {
    let key = value.get("idempotency_key").filter(|value| !value.is_null())
        .map(|key| {
            key.as_str().filter(|key| {
                (1..=128).contains(&key.len()) && key.bytes().all(|b| (b' '..=b'~').contains(&b))
            }).map(str::to_owned).ok_or_else(|| {
                invalid("Idempotency key must contain 1 to 128 printable ASCII characters")
                    .at("/idempotency_key")
            })
        }).transpose()?;
    let job = normalize(app, value, Route::Job)?;
    let key = key.map(|key| {
        let mut canonical = serde_json::to_value(&job).map_err(|_| Fault::internal())?;
        canonical.sort_all_objects();
        Ok((key, Sha256::digest(canonical.to_string()).into()))
    }).transpose()?;
    Ok((job, key))
}

pub(crate) async fn plan(State(app): State<Arc<App>>, req: Request) -> Result<Json<Value>> {
    let report = match job_request(&app, read_payload(&app, req, Route::Job).await?) {
        Ok((job, _)) => preview(&app, job, &app.abort_inflight.child_token()).await,
        Err(fault) => Err(fault),
    };
    Ok(Json(match report {
        Ok((details, memory)) => json!({
            "valid": true,
            "effective": details.effective,
            "estimated_memory": {"wired_bytes": memory.wired, "peak_bytes": memory.peak},
            "issues": details.warnings,
        }),
        Err(fault) => json!({
            "valid": false, "effective": null, "estimated_memory": null,
            "issues": [ImageIssue { pointer: fault.pointer, severity: "error",
                code: fault.code, message: fault.message, kept_byte_len: None }],
        }),
    }))
}

#[derive(Deserialize)]
pub(crate) struct LoraQuery {
    model: Option<String>,
}

pub(crate) async fn loras(
    State(app): State<Arc<App>>, Query(query): Query<LoraQuery>,
) -> Result<Json<Value>> {
    let backend = app.images.clone();
    let listing = tokio::task::spawn_blocking(move || backend.loras(query.model.as_deref()))
        .await.map_err(|_| Fault::internal())?;
    Ok(Json(json!({"object": "list", "data": listing.data, "complete": listing.complete})))
}

pub(crate) async fn create(State(app): State<Arc<App>>, req: Request) -> Result<Response> {
    let (job, key) = job_request(&app, read_payload(&app, req, Route::Job).await?)?;
    let existing = match &key {
        Some(key) => app.store.job_for_key(key.clone()).await?,
        None => None,
    };
    let (id, status) = if let Some(id) = existing {
        let status = app.store.job(id.clone()).await?.status;
        (id, status)
    } else {
        struct DisarmCancelOnDrop(Option<CancellationToken>);
        impl Drop for DisarmCancelOnDrop {
            fn drop(&mut self) {
                if let Some(token) = self.0.take() {
                    token.cancel();
                }
            }
        }
        let cancel = app.abort_inflight.child_token();
        let mut guard = DisarmCancelOnDrop(Some(cancel.clone()));
        let (id, output) = submit(app.clone(), job, cancel, None, key).await?;
        guard.0 = None;
        let status = if output.is_some() { "queued".into() } else { app.store.job(id.clone()).await?.status };
        (id, status)
    };
    Ok((
        StatusCode::ACCEPTED,
        [(header::LOCATION, format!("/vf/v1/image-jobs/{id}"))],
        Json(json!({"id":id,"status":status})),
    ).into_response())
}

pub(crate) async fn get(State(app): State<Arc<App>>, Path(id): Path<String>) -> Result<Response> {
    let record = app.store.job(id.clone()).await?;
    let running = matches!(record.status.as_str(), "queued" | "running");
    let mut value = serde_json::to_value(record).map_err(|_| Fault::internal())?;
    if running && let Some(progress) = app.jobs.progress(&id) {
        value["progress"] = progress;
    }
    Ok(Json(value).into_response())
}

pub(crate) async fn cancel(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Response> {
    // Signal before waiting on SQLite. A dropped DELETE cannot strand device work.
    if let Some(job) = app.jobs.entries.lock().unwrap().get(&id) {
        job.cancel.cancel();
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

#[derive(Default)]
pub(crate) struct Jobs {
    entries: Mutex<HashMap<String, Arc<ActiveImageJob>>>,
    next_seq: AtomicU64,
}

struct ActiveImageJob {
    cancel: CancellationToken,
    stage: AtomicU8,
    step: AtomicU32,
    total_steps: AtomicU32,
    submitted_seq: u64,
}

impl ActiveImageJob {
    fn stage(&self) -> ImageStage {
        match self.stage.load(Relaxed) {
            0 => ImageStage::Queued,
            1 => ImageStage::LoadingModel,
            2 => ImageStage::EncodingPrompt,
            3 => ImageStage::Denoising,
            4 => ImageStage::DecodingVae,
            _ => ImageStage::Upscaling,
        }
    }

    fn set_stage(&self, stage: ImageStage) {
        if self.stage() != stage {
            self.stage.store(stage as u8, Relaxed);
        }
    }

    fn update(&self, run: &dyn ImageRun) {
        self.set_stage(run.stage());
        if let Some((step, total)) = run.step_progress() {
            if self.total_steps.load(Relaxed) != total {
                self.total_steps.store(total, Relaxed);
            }
            if step > self.step.load(Relaxed) {
                self.step.store(step, Relaxed);
            }
        }
    }
}

impl Jobs {
    fn register(&self, id: String, cancel: CancellationToken, details: &ImageDetails,
    ) -> Arc<ActiveImageJob> {
        let mut entries = self.entries.lock().unwrap();
        let job = Arc::new(ActiveImageJob {
            cancel,
            stage: AtomicU8::new(ImageStage::Queued as u8),
            step: AtomicU32::new(0),
            total_steps: AtomicU32::new(details.effective["steps"].as_u64().unwrap_or(0) as u32),
            submitted_seq: self.next_seq.fetch_add(1, Relaxed),
        });
        entries.insert(id, job.clone());
        job
    }

    fn progress(&self, id: &str) -> Option<Value> {
        let entries = self.entries.lock().unwrap();
        let job = entries.get(id)?;
        let stage = job.stage();
        let queue_position = (stage == ImageStage::Queued).then(|| {
            1 + entries.values().filter(|other| {
                other.submitted_seq < job.submitted_seq
                    && other.stage() == ImageStage::Queued && !other.cancel.is_cancelled()
            }).count()
        });
        Some(json!({
            "stage": stage,
            "step": job.step.load(Relaxed),
            "total_steps": job.total_steps.load(Relaxed),
            "queue_position": queue_position,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        path::Path as FilePath,
        sync::{atomic::AtomicUsize, mpsc},
        time::Duration,
    };

    use super::*;
    use crate::{
        admission::AdmissionConfig,
        backend::NoContextStore,
        config::Config,
        coordinator::{Coordinator, LoadStep, ModelLoader, ShardLoader, TextOptions},
        governor::DualGateBudget,
        registry::{ModelRegistry, ModelSpec},
    };

    const CAP: u64 = 1 << 30;

    struct GatedImages {
        loads: Arc<AtomicUsize>,
        entered: tokio::sync::mpsc::UnboundedSender<()>,
        release: Arc<Mutex<mpsc::Receiver<()>>>,
    }

    struct GatedRun {
        entered: tokio::sync::mpsc::UnboundedSender<()>,
        release: Arc<Mutex<mpsc::Receiver<()>>>,
    }

    impl ImageRun for GatedRun {
        fn advance(&mut self) -> Result<Option<Asset>> {
            let _ = self.entered.send(());
            self.release.lock().unwrap().recv()
                .map_err(|_| Fault::new("request_cancelled", "The test stopped the image job"))?;
            Ok(None)
        }
    }

    struct IdleImage;

    impl ImageDevice for IdleImage {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    impl ShardLoader for IdleImage {
        fn advance(&mut self) -> Result<LoadStep> {
            Ok(LoadStep::ReadyImage { device: Box::new(IdleImage), resident_wired: 0, resident_peak: 0 })
        }
    }

    impl ModelLoader for GatedImages {
        fn start_load(&self, _: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            self.loads.fetch_add(1, Relaxed);
            Ok(Box::new(IdleImage))
        }
    }

    impl crate::backend::ImageEngineBackend for GatedImages {
        fn prepare(&self, _: ImageJob) -> Result<crate::backend::Prepared<dyn ImageRun>> {
            unreachable!("every job runs on a registered model")
        }

        fn prepare_on_device(&self, job: ImageJob) -> Result<PreparedImage> {
            let ImageJob::Generate { model, prompt, .. } = job else { unreachable!() };
            let bytes = if prompt == "large" { CAP + 1 } else { 1 << 20 };
            let (entered, release) = (self.entered.clone(), self.release.clone());
            Ok(PreparedImage::Device(PreparedStage {
                model_id: model,
                memory: Memory { wired: bytes, peak: bytes },
                load_if_single: None,
                start: Box::new(move |_| Ok(Box::new(GatedRun { entered, release }))),
            }))
        }
    }

    fn request(model: &str, prompt: &str) -> Request {
        Request::post("/")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"model": model, "prompt": prompt}).to_string()))
            .unwrap()
    }

    fn write_weights(path: &FilePath, bytes: u64) {
        let next = path.with_extension("next");
        std::fs::File::create(&next).unwrap().set_len(bytes).unwrap();
        std::fs::rename(next, path).unwrap();
    }

    struct IdleText;

    impl crate::backend::TextEngineBackend for IdleText {
        fn models(&self) -> Vec<crate::backend::Model> {
            vec![crate::backend::Model { id: "text".into(), max_position_embeddings: 1024 }]
        }

        fn checkpoint_revision(&self, _: &str) -> Option<u64> {
            Some(1)
        }

        fn prepare(&self, _: crate::backend::TextRequest) -> Result<crate::backend::PreparedText> {
            unreachable!("the test cancels every text request first")
        }
    }

    /// The paused clock advances only when every task waits and no blocking worker runs. A call
    /// that waits for the blocked device thread therefore reaches this limit at once.
    const LIMIT: Duration = Duration::from_secs(5);

    /// A server whose job on `busy` holds the device thread inside one image step.
    struct BlockedDevice {
        /// Ends one step per message and every step once dropped. It drops before `app`, which
        /// joins the device thread.
        release: mpsc::Sender<()>,
        app: Arc<App>,
        loads: Arc<AtomicUsize>,
        steps: tokio::sync::mpsc::UnboundedReceiver<()>,
        root: std::path::PathBuf,
        _directory: tempfile::TempDir,
    }

    impl BlockedDevice {
        async fn start(max_queued: usize) -> Self {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path().canonicalize().unwrap();
            let text = root.join("text");
            std::fs::create_dir(&text).unwrap();
            std::fs::write(text.join("config.json"), "{}").unwrap();
            let mut settings = format!(
                "database = {:?}\nmax_preparations = 2\n[models.text]\nkind = 'text'\npath = {text:?}\n",
                root.join("jobs.sqlite"),
            );
            for id in ["busy", "cold"] {
                let weights = root.join(format!("{id}.safetensors"));
                write_weights(&weights, 64 << 20);
                settings.push_str(&format!(
                    "[models.{id}]\nkind = 'moss-image'\nresidency_mode = 'staged'\npath = {weights:?}\ntransformer = {weights:?}\n",
                ));
            }
            let config = Config::parse_toml(&settings).unwrap_or_else(|fault| panic!("{}", fault.message));
            let registry = ModelRegistry::from_config(&config).unwrap();
            let (entered, mut steps) = tokio::sync::mpsc::unbounded_channel();
            let (release, gate) = mpsc::channel();
            let loads = Arc::new(AtomicUsize::new(0));
            let images = Arc::new(GatedImages {
                loads: loads.clone(), entered, release: Arc::new(Mutex::new(gate)),
            });
            let device = Coordinator::with_multi_model(
                AdmissionConfig {
                    budget: DualGateBudget {
                        metal_cap_bytes: CAP, policy_cap_bytes: CAP, os_reserve_bytes: 0, max_active_lanes: 1,
                    },
                    max_queued, max_queue_bytes: 1024, max_stall_ms: 1000,
                    native_working_set_bytes: None,
                },
                Duration::from_secs(1), || CAP * 2,
                TextOptions { stall_limit: Duration::from_secs(1) },
                registry.clone(), images.clone(),
            ).unwrap().with_memory_pressure_sampler(|| 0);
            let app = App::with_context_and_registry(
                config, None, Arc::new(IdleText), images, device, Arc::new(NoContextStore), Some(Arc::new(registry)),
            ).await.unwrap();
            let running = create(State(app.clone()), request("busy", "test")).await.unwrap();
            assert_eq!(running.status(), StatusCode::ACCEPTED);
            steps.recv().await.unwrap();
            assert_eq!(app.device.device_queue(), (0, max_queued));
            Self { app, loads, steps, release, root, _directory: directory }
        }

        fn replace_weights(&self, id: &str) {
            write_weights(&self.root.join(format!("{id}.safetensors")), 128 << 20);
        }

        fn digest(&self, id: &str) -> String {
            self.app.device.weights_digest(id).unwrap()
        }
    }

    #[test]
    fn absent_precision_keeps_the_hashed_request_shape() {
        use vesperforge::precision::ImagePrecision;
        let mut options = crate::backend::GenerationOptions { steps: Some(50), ..Default::default() };
        assert_eq!(json!(options), json!({"steps": 50, "cfg": null, "sampler": null}));
        options.precision = Some(ImagePrecision::VeryFast);
        assert_eq!(json!(options)["precision"], "veryfast");
    }

    #[tokio::test(start_paused = true)]
    async fn plans_answer_while_a_running_image_step_blocks_the_device_thread() {
        let mut server = BlockedDevice::start(8).await;
        let app = server.app.clone();
        let cancel = CancellationToken::new();
        assert!(tokio::time::timeout(LIMIT, app.device.refresh_image_checkpoint("cold".into(), &cancel)).await.is_err());
        let mut submissions: Vec<_> = (0..=app.config.max_preparations)
            .map(|_| Box::pin(create(State(app.clone()), request("cold", "test"))))
            .collect();
        for submission in &mut submissions {
            assert!(futures_util::poll!(submission).is_pending());
        }
        // The abandoned refresh and three submissions wait for the device, not for a permit.
        assert_eq!(app.device.device_queue(), (4, 4));
        assert_eq!(app.preparations.available_permits(), app.config.max_preparations);

        let served = ["busy", "cold"].map(|id| server.digest(id));
        for changed in [false, true] {
            if changed {
                server.replace_weights("busy");
                server.replace_weights("cold");
            }
            for (id, served) in ["busy", "cold"].iter().zip(&served) {
                let plan = |prompt| tokio::time::timeout(LIMIT, plan(State(app.clone()), request(id, prompt)));
                let Json(report) = plan("test").await.expect("a plan waited for the device thread").unwrap();
                assert_eq!(report["valid"], true, "{report}");
                assert!(report["effective"].get("seed").is_none(), "{report}");
                // A running model keeps its checkpoint. A cold model plans with the files on disk.
                assert_eq!(report["effective"]["weights_digest"] == json!(served), !changed || *id == "busy");
                let Json(report) = plan("large").await.expect("a plan waited for the device thread").unwrap();
                assert_eq!(report["valid"], false, "{report}");
                assert_eq!(report["issues"][0]["code"], "request_too_large_for_model");
                assert_eq!(report["issues"][0]["pointer"], "/model");
                assert_eq!(&server.digest(id), served);
            }
        }
        assert!(server.steps.try_recv().is_err(), "the first step still holds the device thread");
        assert_eq!(server.loads.load(Relaxed), 1);
        assert_eq!(app.device.device_queue(), (4, 4));
        let Json(planned) = plan(State(app.clone()), request("cold", "test")).await.unwrap();

        drop(server.release);
        for submission in submissions {
            assert_eq!(submission.await.unwrap().status(), StatusCode::ACCEPTED);
        }
        assert_eq!(json!(app.device.weights_digest("cold")), planned["effective"]["weights_digest"]);
    }

    #[tokio::test(start_paused = true)]
    async fn cancelled_device_checks_return_at_once_and_the_device_skips_them() {
        let mut server = BlockedDevice::start(2).await;
        let app = server.app.clone();
        let job = || job_request(&app, json!({"model": "cold", "prompt": "test"})).unwrap().0;
        let text = |cancel: &CancellationToken| {
            let request = serde_json::from_value(json!({"model": "text", "input": "test"})).unwrap();
            crate::text_api::start(app.clone(), request, None, cancel.clone(), None)
        };

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let image = tokio::time::timeout(LIMIT, prepare(&app, job(), &cancelled)).await;
        assert_eq!(image.expect("a cancelled job waited").err().unwrap().code, "request_cancelled");
        let chat = tokio::time::timeout(LIMIT, text(&cancelled)).await;
        assert_eq!(chat.expect("a cancelled response waited").err().unwrap().code, "request_cancelled");
        assert_eq!(app.device.device_queue(), (0, 2), "a cancelled request sends nothing");

        let cancel = CancellationToken::new();
        let mut image = Box::pin(prepare(&app, job(), &cancel));
        let mut chat = Box::pin(text(&cancel));
        let mut late_image = Box::pin(prepare(&app, job(), &cancel));
        let mut late_chat = Box::pin(text(&cancel));
        assert!(futures_util::poll!(&mut image).is_pending());
        assert!(futures_util::poll!(&mut chat).is_pending());
        assert!(futures_util::poll!(&mut late_image).is_pending());
        assert!(futures_util::poll!(&mut late_chat).is_pending());
        assert_eq!(app.device.device_queue(), (2, 0), "later checks wait outside the device queue");
        assert_eq!(app.preparations.available_permits(), app.config.max_preparations);

        cancel.cancel();
        for image in [image, late_image] {
            let fault = tokio::time::timeout(LIMIT, image).await.expect("a cancelled job waited").err().unwrap();
            assert_eq!(fault.code, "request_cancelled");
        }
        for chat in [chat, late_chat] {
            let fault = tokio::time::timeout(LIMIT, chat).await.expect("a cancelled response waited").err().unwrap();
            assert_eq!(fault.code, "request_cancelled");
        }
        // The abandoned messages keep their permits, so new clients cannot grow the queue.
        assert_eq!(app.device.device_queue(), (2, 0));
        let live = CancellationToken::new();
        let mut refresh = Box::pin(app.device.refresh_image_checkpoint("cold".into(), &live));
        assert!(futures_util::poll!(&mut refresh).is_pending());
        assert_eq!(app.device.device_queue(), (2, 0));
        let Json(report) = tokio::time::timeout(LIMIT, plan(State(app.clone()), request("cold", "test")))
            .await.expect("a plan waited for a check permit").unwrap();
        assert_eq!(report["valid"], true, "{report}");

        let served = ["cold", "text"].map(|id| server.digest(id));
        server.replace_weights("cold");
        std::fs::write(server.root.join("text/config.json"), r#"{"replaced": true}"#).unwrap();
        // The device empties its queue between two steps. A processed check would publish a new digest.
        server.release.send(()).unwrap();
        server.steps.recv().await.unwrap();
        assert_eq!(app.device.device_queue(), (0, 1), "the live refresh took one of the two permits");
        assert_eq!(["cold", "text"].map(|id| server.digest(id)), served);

        assert!(futures_util::poll!(&mut refresh).is_pending());
        assert_eq!(app.device.device_queue(), (1, 1));
        server.release.send(()).unwrap();
        server.steps.recv().await.unwrap();
        refresh.await.unwrap();
        assert_ne!(server.digest("cold"), served[0]);
        assert_eq!(server.digest("text"), served[1]);
        assert_eq!(app.device.device_queue(), (0, 2));
    }

    #[tokio::test]
    async fn cancelled_blocking_prepare_propagates_cancel_and_returns_permit() {
        struct CancellablePrepareImages {
            entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
            saw_cancel: Arc<AtomicBool>,
        }
        impl crate::backend::ImageEngineBackend for CancellablePrepareImages {
            fn prepare(&self, _: ImageJob) -> Result<crate::backend::Prepared<dyn ImageRun>> {
                Err(Fault::internal())
            }
            fn prepare_with_details_cancellable(
                &self,
                _: ImageJob,
                cancel: Option<Arc<AtomicBool>>,
            ) -> Result<(PreparedImage, ImageDetails)> {
                let flag = cancel.expect("prepare must forward a cancel flag");
                if let Some(tx) = self.entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                while !flag.load(Acquire) {
                    std::thread::yield_now();
                }
                self.saw_cancel.store(true, Release);
                Err(Fault::new("request_cancelled", "The image job was cancelled"))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.database = dir.path().join("jobs.sqlite");
        config.max_preparations = 2;
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let images = Arc::new(CancellablePrepareImages {
            entered: Mutex::new(Some(entered_tx)),
            saw_cancel: saw_cancel.clone(),
        });
        let device = Coordinator::new(
            DualGateBudget {
                metal_cap_bytes: 1 << 30,
                policy_cap_bytes: 1 << 30,
                os_reserve_bytes: 0,
                max_active_lanes: 1,
            },
            Duration::from_secs(1),
            || 2 << 30,
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let app = App::with_context_and_registry(
            config,
            None,
            Arc::new(IdleText),
            images,
            device,
            Arc::new(NoContextStore),
            None,
        )
        .await
        .unwrap();
        let initial_permits = app.preparations.available_permits();
        let job = ImageJob::Generate {
            model: "h3".into(),
            prompt: "test".into(),
            negative_prompt: None,
            size: ImageSizeSpec::Exact {
                width: 64,
                height: 64,
            },
            base: None,
            mask: None,
            strength: None,
            controls: Vec::new(),
            references: Vec::new(),
            loras: Vec::new(),
            post_processors: Vec::new(),
            seed: Some(7),
            options: crate::backend::GenerationOptions::default(),
        };
        let cancel = CancellationToken::new();
        let app_task = app.clone();
        let cancel_task = cancel.clone();
        let handle = tokio::spawn(async move { prepare(&app_task, job, &cancel_task).await });

        entered_rx.await.unwrap();
        assert_eq!(app.preparations.available_permits(), initial_permits - 1);

        cancel.cancel();
        let result = handle.await.unwrap();
        let fault = match result {
            Ok(_) => panic!("expected request_cancelled"),
            Err(fault) => fault,
        };
        assert_eq!(fault.code, "request_cancelled");
        assert!(saw_cancel.load(Acquire));
        assert_eq!(app.preparations.available_permits(), initial_permits);
    }
}
