use std::{collections::HashMap, sync::Arc};

use axum::{
    Json,
    body::Body,
    extract::{FromRequest, Multipart, Path, Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::{
    App,
    backend::{Asset, Fault, ImageJob, ImageRun, Result},
    coordinator::{CancelOnDrop, Work},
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

struct Registered {
    app: Arc<App>,
    id: String,
}
impl Drop for Registered {
    fn drop(&mut self) {
        self.app.jobs.lock().unwrap().remove(&self.id);
    }
}

async fn submit(
    app: Arc<App>,
    job: ImageJob,
    cancel: CancellationToken,
) -> Result<(String, oneshot::Receiver<Result<Asset>>)> {
    if app.shutdown.is_cancelled() {
        return Err(Fault::new("device_unavailable", "The server is draining"));
    }
    let id = crate::id("img");
    let backend = app.images.clone();
    let admission = app
        .preparations
        .clone()
        .try_acquire_owned()
        .map_err(|_| Fault::new("lane_limit", "The preparation queue is full"))?;
    let input = job.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        let _admission = admission;
        backend.prepare(input)
    })
    .await
    .map_err(|_| Fault::internal())??;
    if cancel.is_cancelled() {
        return Err(Fault::new(
            "request_cancelled",
            "The image job was cancelled",
        ));
    }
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
        let (gpu_tx, gpu_rx) = oneshot::channel();
        let token = cancel.clone();
        let outcome = app.device.submit(prepared.memory, move || {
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
        let result = gpu_rx.await.unwrap_or_else(|_| Err(Fault::internal()));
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
                        .finish_job(id.clone(), record, ttl, cancel.clone())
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
                "n" | "scale" | "seed" | "strength" | "tile_size" => serde_json::from_str(&text)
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
        seed: serde_json::from_value(value["seed"].clone()).map_err(|_| invalid("Invalid seed"))?,
    })
}

async fn synchronous(app: Arc<App>, req: Request, route: Route) -> Result<Response> {
    let value = read_payload(&app, req, route).await?;
    let as_url = match value["response_format"].as_str() {
        None | Some("b64_json") => false,
        Some("url") => true,
        _ => return Err(invalid("Unsupported response_format")),
    };
    let job = normalize(&app, value, route)?;
    let guard = CancelOnDrop(app.shutdown.child_token());
    let (id, output) = submit(app, job, guard.0.clone()).await?;
    let asset = output.await.map_err(|_| Fault::internal())??;
    let item = if as_url {
        json!({"url":format!("/vf/v1/assets/{id}")})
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
    let (id, _) = submit(app.clone(), job, app.shutdown.child_token()).await?;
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
        .body(Body::from(bytes))
        .map_err(|_| Fault::internal())
}

pub(crate) type Jobs = std::sync::Mutex<HashMap<String, CancellationToken>>;
