//! Transport, metadata and device coordination for Vesperforge.

pub use vesperforge::{governor, protocol};
pub mod admission;
pub mod backend;
pub mod config;
pub mod coordinator;
pub mod moss_cond_cache;
pub mod native;
pub mod registry;
pub mod store;

mod cli;
mod images;
mod socket;
mod text_api;

pub use cli::run_cli;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, MatchedPath, Path, Query, Request, State, rejection::JsonRejection},
    http::{HeaderValue, Method, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;
use subtle::ConstantTimeEq;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};
use tokio_util::{sync::CancellationToken, task::TaskTracker};

use admission::HandoffPool;
use backend::{
    ContextScope, ContextStoreBackend, Fault, FaultStage, ImageEngineBackend, NoContextStore,
    Result, TextEngineBackend,
};
use config::Config;
use coordinator::Coordinator;
use store::Store;

pub struct App {
    config: Config,
    public_base_url: Option<String>,
    started_at: i64,
    text: Arc<dyn TextEngineBackend>,
    images: Arc<dyn ImageEngineBackend>,
    context_store: Arc<dyn ContextStoreBackend>,
    store: Store,
    pub device: Coordinator,
    pub registry: Option<Arc<registry::ModelRegistry>>,
    pub handoff: Arc<Mutex<HandoffPool>>,
    handoff_notify: Arc<Notify>,
    next_handoff_id: AtomicU64,
    auth: Option<[u8; 32]>,
    draining: CancellationToken,
    abort_inflight: CancellationToken,
    tasks: TaskTracker,
    sockets: Arc<Semaphore>,
    preparations: Arc<Semaphore>,
    /// Cache probes run beside real requests under their own limit and never queue.
    probes: Arc<Semaphore>,
    jobs: images::Jobs,
}

impl App {
    pub async fn new(
        config: Config,
        token: Option<&str>,
        text: Arc<dyn TextEngineBackend>,
        images: Arc<dyn ImageEngineBackend>,
        device: Coordinator,
    ) -> Result<Arc<Self>> {
        Self::with_context(
            config,
            token,
            text,
            images,
            device,
            Arc::new(NoContextStore),
        )
        .await
    }

    pub async fn with_context(
        config: Config,
        token: Option<&str>,
        text: Arc<dyn TextEngineBackend>,
        images: Arc<dyn ImageEngineBackend>,
        device: Coordinator,
        context_store: Arc<dyn ContextStoreBackend>,
    ) -> Result<Arc<Self>> {
        let registry = (!config.models.is_empty())
            .then(|| registry::ModelRegistry::from_config(&config).map(Arc::new))
            .transpose()?;
        Self::with_context_and_registry(
            config,
            token,
            text,
            images,
            device,
            context_store,
            registry,
        )
        .await
    }

    pub async fn with_context_and_registry(
        config: Config,
        token: Option<&str>,
        text: Arc<dyn TextEngineBackend>,
        images: Arc<dyn ImageEngineBackend>,
        device: Coordinator,
        context_store: Arc<dyn ContextStoreBackend>,
        registry: Option<Arc<registry::ModelRegistry>>,
    ) -> Result<Arc<Self>> {
        config.validate(token)?;
        let store = Store::open(&config.database).await?;
        let handoff = Arc::new(Mutex::new(HandoffPool::new(config.handoff_max_bytes)));
        Ok(Arc::new(Self {
            sockets: Arc::new(Semaphore::new(config.max_connections)),
            preparations: Arc::new(Semaphore::new(config.max_preparations)),
            probes: Arc::new(Semaphore::new(config.max_preparations)),
            public_base_url: config.normalized_public_base()?,
            started_at: store::now(),
            config,
            text,
            images,
            context_store,
            device,
            registry,
            handoff,
            handoff_notify: Arc::new(Notify::new()),
            next_handoff_id: AtomicU64::new(0),
            store,
            auth: token.map(hash),
            draining: CancellationToken::new(),
            abort_inflight: CancellationToken::new(),
            tasks: TaskTracker::new(),
            jobs: Default::default(),
        }))
    }

    pub fn router(self: &Arc<Self>) -> Router {
        let api = Router::new()
            .route(
                "/v1/responses",
                post(text_api::responses).get(socket::upgrade),
            )
            .route("/v1/chat/completions", post(text_api::chat))
            .route("/vf/v1/cache/probe", post(text_api::cache_probe))
            .route("/v1/models", get(models))
            .route("/v1/models/{id}", get(model))
            .route("/v1/responses/{id}", get(text_api::retrieve).delete(text_api::delete))
            .route("/vf/v1/models/{id}/load", post(control_load))
            .route("/vf/v1/models/{id}/unload", post(control_unload))
            .route("/v1/realtime", get(realtime))
            .route("/v1/images/generations", post(images::generation))
            .route("/v1/images/edits", post(images::edit))
            .route("/vf/v1/images/upscale", post(images::upscale))
            .route("/vf/v1/image-jobs", post(images::create))
            .route("/vf/v1/image-jobs/plan", post(images::plan))
            .route("/vf/v1/loras", get(images::loras))
            .route(
                "/vf/v1/image-jobs/{id}",
                get(images::get).delete(images::cancel),
            )
            .route("/vf/v1/assets/{id}", get(images::asset))
            .route("/metrics", get(metrics))
            .route_layer(middleware::from_fn_with_state(self.clone(), authorize))
            .layer(DefaultBodyLimit::max(self.config.max_request_bytes));
        Router::new()
            .merge(api)
            .route("/health", get(live))
            .route("/healthz", get(live))
            .route("/readyz", get(ready))
            .layer(middleware::from_fn_with_state(self.clone(), cors))
            .with_state(self.clone())
    }

    pub fn begin_shutdown(&self) {
        self.draining.cancel();
        self.tasks.close();
    }

    pub fn abort_token(&self) -> CancellationToken {
        self.abort_inflight.clone()
    }

    pub async fn drained(&self) {
        self.tasks.wait().await;
        while self.device.active_lanes() != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    pub async fn maintenance(&self) {
        let mut tick = tokio::time::interval(Duration::from_secs(60));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                biased;
                _ = self.draining.cancelled() => break,
                _ = tick.tick() => {
                    if let Err(err) = self.store.purge().await { eprintln!("{}", err.code); }
                    if let Some(max_bytes) = self.config.context_store_max_bytes {
                        let store = Arc::clone(&self.context_store);
                        match tokio::task::spawn_blocking(move || store.collect_gc(max_bytes)).await {
                            Ok(Ok(())) => {}
                            Ok(Err(err)) => eprintln!("vesperforge serve: {}", err.message),
                            Err(err) => eprintln!("vesperforge serve: Context store maintenance failed: {err}"),
                        }
                    }
                }
            }
        }
    }

    /// Take a permit for host preparation. Never hold it while waiting for the device thread,
    /// or a long device step delays requests that need only host work.
    pub(crate) async fn acquire_preparation(
        &self,
        cancel: &CancellationToken,
    ) -> Result<OwnedSemaphorePermit> {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(Fault::new("request_cancelled", "The request was cancelled")),
            permit = self.preparations.clone().acquire_owned() => {
                permit.map_err(|_| {
                    Fault::new("device_unavailable", "The server is draining").with_retry(
                        true,
                        Some(5),
                        FaultStage::ServerDraining,
                    )
                })
            }
        }
    }

    pub(crate) fn try_acquire_handoff(&self, bytes: usize) -> Result<HandoffGuard> {
        let job_id = self.next_handoff_id.fetch_add(1, Ordering::Relaxed) + 1;
        self.handoff.lock().unwrap().try_acquire(job_id, bytes)?;
        Ok(HandoffGuard {
            job_id,
            pool: Arc::clone(&self.handoff),
            notify: Arc::clone(&self.handoff_notify),
        })
    }

    pub(crate) async fn acquire_handoff(
        &self,
        bytes: usize,
        cancel: &CancellationToken,
    ) -> Result<HandoffGuard> {
        let job_id = self.next_handoff_id.fetch_add(1, Ordering::Relaxed) + 1;
        loop {
            let notified = self.handoff_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let outcome = self.handoff.lock().unwrap().try_acquire(job_id, bytes);
            match outcome {
                Ok(()) => {
                    return Ok(HandoffGuard {
                        job_id,
                        pool: Arc::clone(&self.handoff),
                        notify: Arc::clone(&self.handoff_notify),
                    });
                }
                Err(fault) if fault.code == "queue_full" => {
                    if cancel.is_cancelled() {
                        return Err(Fault::new("request_cancelled", "The image job was cancelled"));
                    }
                    tokio::select! {
                        _ = cancel.cancelled() => {
                            return Err(Fault::new("request_cancelled", "The image job was cancelled"));
                        }
                        _ = notified => {}
                    }
                }
                Err(fault) => return Err(fault),
            }
        }
    }
}

pub(crate) struct HandoffGuard {
    job_id: u64,
    pool: Arc<Mutex<HandoffPool>>,
    notify: Arc<Notify>,
}

impl HandoffGuard {
    pub(crate) fn advance_stage(&self, actual_bytes: usize, keep_at_least: usize) -> Result<()> {
        let mut pool = self.pool.lock().unwrap();
        let max = pool.max_bytes();
        let reserved = pool.reserved_bytes(self.job_id);
        if actual_bytes > max || actual_bytes > reserved {
            return Err(Fault::new(
                "request_too_large",
                "The handoff frame exceeds reserved handoff_max_bytes",
            ));
        }
        let target = actual_bytes.max(keep_at_least).min(reserved);
        let freed = pool.shrink(self.job_id, target);
        if freed > 0 {
            self.notify.notify_waiters();
        }
        Ok(())
    }
}

impl Drop for HandoffGuard {
    fn drop(&mut self) {
        let freed = self.pool.lock().unwrap().release(self.job_id);
        if freed > 0 {
            self.notify.notify_waiters();
        }
    }
}

pub(crate) struct EphemeralScope(Arc<dyn ContextStoreBackend>, ContextScope);

impl EphemeralScope {
    fn new(app: &App) -> Self {
        Self(
            app.context_store.clone(),
            ContextScope::Ephemeral(id("ctx")),
        )
    }
}

impl Drop for EphemeralScope {
    fn drop(&mut self) {
        self.0.release_scope(&self.1);
    }
}

fn hash(value: &str) -> [u8; 32] {
    Sha256::digest(value.as_bytes()).into()
}

fn loopback_origin(origin: &HeaderValue) -> bool {
    let Ok(uri) = origin.to_str().unwrap_or_default().parse::<Uri>() else {
        return false;
    };
    matches!(uri.scheme_str(), Some("http" | "https"))
        && uri.host().is_some_and(|host| {
            host.eq_ignore_ascii_case("localhost")
                || host.trim_matches(['[', ']']).parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        })
        && uri.path_and_query().is_none_or(|part| part.as_str() == "/")
}

async fn cors(State(app): State<Arc<App>>, req: Request, next: Next) -> Response {
    let request_origin = req.headers().get(header::ORIGIN);
    let origin = match request_origin {
        Some(_) if app.auth.is_some() => Some(HeaderValue::from_static("*")),
        Some(origin) if loopback_origin(origin) => Some(origin.clone()),
        Some(_) => {
            let mut response = StatusCode::FORBIDDEN.into_response();
            response.headers_mut().append(header::VARY, HeaderValue::from_static("Origin"));
            return response;
        }
        None => None,
    };
    let preflight = req.method() == Method::OPTIONS
        && request_origin.is_some()
        && req.headers().contains_key(header::ACCESS_CONTROL_REQUEST_METHOD);
    let requested_headers = preflight
        .then(|| req.headers().get(header::ACCESS_CONTROL_REQUEST_HEADERS).cloned())
        .flatten();
    let mut response = if preflight {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let headers = response.headers_mut();
    headers.append(header::VARY, HeaderValue::from_static("Origin"));
    if let Some(origin) = origin {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        if preflight {
            headers.insert(header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, HEAD, POST, DELETE, OPTIONS"));
            headers.append(header::VARY, HeaderValue::from_static("Access-Control-Request-Headers"));
            headers.insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                requested_headers.unwrap_or_else(|| HeaderValue::from_static("Authorization, Content-Type, Accept, X-API-Key")),
            );
        } else {
            headers.insert(header::ACCESS_CONTROL_EXPOSE_HEADERS,
                HeaderValue::from_static("Retry-After, Location"));
        }
    }
    response
}

fn asset_capability(req: &Request) -> Option<(String, [u8; 32])> {
    if !matches!(*req.method(), Method::GET | Method::HEAD)
        || !req.extensions().get::<MatchedPath>().is_some_and(|path| path.as_str() == "/vf/v1/assets/{id}")
    {
        return None;
    }
    let id = req.uri().path().strip_prefix("/vf/v1/assets/")?;
    let query = req.uri().query()?;
    let mut tokens = query.split('&').filter_map(|field| field.strip_prefix("token="));
    let token = tokens.next()?;
    if tokens.next().is_some() || token.len() != 43
        || !token.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return None;
    }
    Some((id.to_owned(), hash(token)))
}

async fn authorize(State(app): State<Arc<App>>, req: Request, next: Next) -> Response {
    if let Some(expected) = app.auth {
        let bearer = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, token)| token.trim());
        let api_key = req.headers().get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .map(str::trim);
        let valid_token = |token: &str| bool::from(expected.ct_eq(&hash(token)));
        let valid_key = bearer.is_some_and(valid_token) | api_key.is_some_and(valid_token);
        let capability = (!valid_key
            && !req.headers().contains_key(header::AUTHORIZATION)
            && !req.headers().contains_key("x-api-key"))
            .then(|| asset_capability(&req)).flatten();
        let valid_capability = match capability {
            Some((id, hash)) => app.store.authorizes_asset(id, hash).await.unwrap_or(false),
            None => false,
        };
        if !valid_key && !valid_capability {
            let mut response =
                Fault::new("invalid_api_key", "A valid bearer token or API key is required").into_response();
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, "Bearer".parse().unwrap());
            return response;
        }
    }
    if app.draining.is_cancelled() {
        return Fault::new("device_unavailable", "The server is draining")
            .with_retry(true, Some(5), FaultStage::ServerDraining)
            .into_response();
    }
    next.run(req).await
}

fn model_objects(app: &App) -> Vec<serde_json::Value> {
    if app.device.is_multi_model() {
        return app
            .device
            .model_snapshots()
            .into_iter()
            .map(|snap| {
                let mut obj = json!({
                    "id": snap.id,
                    "object": "model",
                    "created": app.started_at,
                    "owned_by": "local",
                    "kind": snap.kind,
                    "capabilities": {
                        "chat": snap.kind == registry::ModelKind::Text,
                        "image_generation": snap.kind == registry::ModelKind::Image,
                        "upscale": snap.kind == registry::ModelKind::Upscale,
                    },
                    "input_modalities": if snap.kind == registry::ModelKind::Text {
                        app.text.input_modalities(&snap.id)
                    } else {
                        vec!["text"]
                    },
                    "family": snap.family,
                    "state": snap.state,
                    "residency_tier": snap.residency_tier,
                    "pinned": snap.pinned,
                    "draining_for_evict": snap.draining_for_evict,
                    "resident_wired_bytes": snap.resident_wired_bytes,
                    "resident_peak_bytes": snap.resident_peak_bytes,
                    "measurement": snap.measurement,
                    "active_lanes": snap.active_lanes,
                    "queued_requests": snap.queued_requests,
                    "generation": snap.generation,
                    "last_used_unix_ms": snap.last_used_unix_ms,
                    "load_count": snap.load_count,
                    "evict_count": snap.evict_count,
                    "max_position_embeddings": snap.max_position_embeddings,
                });
                match snap.kind {
                    registry::ModelKind::Image => {
                        obj["image_capabilities"] = app.images.image_capabilities(
                            &snap.id, &snap.family, &snap.weights_digest,
                        );
                    }
                    registry::ModelKind::Upscale => {
                        obj["image_capabilities"] = json!({
                            "operations": ["upscale"], "weights_digest": snap.weights_digest,
                        });
                    }
                    registry::ModelKind::Text => {}
                }
                if let Some(pct) = snap.load_progress_pct {
                    obj["load_progress_pct"] = json!(pct);
                }
                if let Some(bytes) = snap.estimated_wired_bytes {
                    obj["estimated_wired_bytes"] = json!(bytes);
                }
                obj
            })
            .collect();
    }
    app.text
        .models()
        .into_iter()
        .map(|model| {
            let (resident, measurement) = app.text.resident_memory(&model.id);
            json!({
                "id": model.id,
                "object": "model",
                "created": app.started_at,
                "owned_by": "local",
                "kind": "text",
                "capabilities": {"chat":true,"image_generation":false,"upscale":false},
                "input_modalities": app.text.input_modalities(&model.id),
                "family": "text",
                "state": "loaded",
                "residency_tier": "l0_full",
                "pinned": false,
                "draining_for_evict": false,
                "resident_wired_bytes": resident.wired,
                "resident_peak_bytes": resident.peak,
                "measurement": measurement,
                "active_lanes": app.device.active_lanes(),
                "queued_requests": 0,
                "generation": 1,
                "last_used_unix_ms": 0,
                "load_count": 1,
                "evict_count": 0,
                "max_position_embeddings": model.max_position_embeddings,
            })
        })
        .collect()
}

fn arbiter_limits_bytes() -> (u64, u64) {
    let (wired_limit, cache_limit) = vesperforge::governor::WiredLimitArbiter::global().current_limits();
    (wired_limit.unwrap_or(0), cache_limit.unwrap_or(0))
}

async fn models(State(app): State<Arc<App>>) -> Json<serde_json::Value> {
    let (wired_limit_bytes, _) = arbiter_limits_bytes();
    Json(json!({
        "object": "list",
        "wired_limit_bytes": wired_limit_bytes,
        "data": model_objects(&app),
    }))
}

async fn model(State(app): State<Arc<App>>, Path(id): Path<String>) -> Result<Json<serde_json::Value>> {
    model_objects(&app).into_iter().find(|model| model["id"] == id).map(Json)
        .ok_or_else(|| Fault::new("model_not_found", "The model is unavailable"))
}

#[derive(Deserialize, Default)]
struct UnloadQuery {
    #[serde(default)]
    drain: bool,
}

async fn control_load(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>> {
    let snap = app.device.control_load(id).await?;
    Ok(Json(serde_json::to_value(snap).map_err(|_| Fault::internal())?))
}

async fn control_unload(
    State(app): State<Arc<App>>,
    Path(id): Path<String>,
    Query(query): Query<UnloadQuery>,
) -> Result<Json<serde_json::Value>> {
    let snap = app.device.control_unload(id, query.drain).await?;
    Ok(Json(serde_json::to_value(snap).map_err(|_| Fault::internal())?))
}

async fn realtime() -> Fault {
    Fault::new(
        "unsupported_realtime",
        "Use the Responses WebSocket endpoint",
    )
}

async fn live() -> StatusCode {
    StatusCode::OK
}

async fn ready(State(app): State<Arc<App>>) -> StatusCode {
    let models_ready = if app.device.is_multi_model() {
        app.device.models_ready()
    } else {
        !app.text.models().is_empty() || app.images.available()
    };
    if !app.draining.is_cancelled() && app.device.ready() && app.store.ready() && models_ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn metrics(State(app): State<Arc<App>>) -> impl IntoResponse {
    use std::fmt::Write as _;
    let [decode, prefill, image, load_shard] = app.device.ticks();
    let mut out = format!(
        "# TYPE vf_active_lanes gauge\nvf_active_lanes {}\n\
         # TYPE vf_device_ticks_total counter\n\
         vf_device_ticks_total{{class=\"text_decode\"}} {decode}\n\
         vf_device_ticks_total{{class=\"text_prefill\"}} {prefill}\n\
         vf_device_ticks_total{{class=\"image\"}} {image}\n\
         vf_device_ticks_total{{class=\"model_load_shard\"}} {load_shard}\n",
        app.device.active_lanes()
    );
    let arbiter = vesperforge::governor::WiredLimitArbiter::global();
    let (wired_limit, cache_limit) = arbiter_limits_bytes();
    let (handoff_used, handoff_max) = {
        let pool = app.handoff.lock().unwrap();
        (pool.used_bytes(), pool.max_bytes())
    };
    let _ = writeln!(
        out,
        "# TYPE vf_arbiter_wired_limit_bytes gauge\nvf_arbiter_wired_limit_bytes {}\n\
         # TYPE vf_arbiter_cache_limit_bytes gauge\nvf_arbiter_cache_limit_bytes {}\n\
         # TYPE vf_arbiter_active_slots gauge\nvf_arbiter_active_slots {}\n\
         # TYPE vf_handoff_used_bytes gauge\nvf_handoff_used_bytes {}\n\
         # TYPE vf_handoff_max_bytes gauge\nvf_handoff_max_bytes {}",
        wired_limit,
        cache_limit,
        arbiter.active_slot_count(),
        handoff_used,
        handoff_max,
    );
    let (os_available, shortfall) = app.device.host_memory();
    let shortfall = shortfall.unwrap_or_default();
    let _ = writeln!(
        out,
        "# TYPE vf_os_available_bytes gauge\nvf_os_available_bytes {os_available}\n\
         # TYPE vf_admission_shortfall_bytes gauge\n\
         vf_admission_shortfall_bytes{{gate=\"wired\"}} {}\n\
         vf_admission_shortfall_bytes{{gate=\"peak\"}} {}\n\
         vf_admission_shortfall_bytes{{gate=\"os\"}} {}\n\
         # TYPE vf_admission_shortfall_os_available_bytes gauge\n\
         vf_admission_shortfall_os_available_bytes {}",
        shortfall.wired,
        shortfall.peak,
        shortfall.os,
        shortfall.os_available,
    );
    let memory = vesperforge::context_store::memory::stats_all();
    let _ = writeln!(
        out,
        "# TYPE vf_context_memory_bytes gauge\nvf_context_memory_bytes {}\n\
         # TYPE vf_context_memory_limit_bytes gauge\nvf_context_memory_limit_bytes {}\n\
         # TYPE vf_context_memory_records gauge\nvf_context_memory_records {}\n\
         # TYPE vf_context_memory_hits_total counter\nvf_context_memory_hits_total {}\n\
         # TYPE vf_context_memory_evictions_total counter\nvf_context_memory_evictions_total {}",
        memory.bytes,
        memory.limit_bytes,
        memory.records,
        memory.hits,
        memory.evictions,
    );
    let snapshots = app.device.model_snapshots();
    if !snapshots.is_empty() {
        out.push_str(
            "# TYPE vf_model_resident_wired_bytes gauge\n\
             # TYPE vf_model_resident_peak_bytes gauge\n\
             # TYPE vf_model_active_lanes gauge\n\
             # TYPE vf_model_queued_requests gauge\n\
             # TYPE vf_model_loads_total counter\n\
             # TYPE vf_model_evictions_total counter\n",
        );
        for snap in snapshots {
            let id = snap.id.replace('"', "\\\"");
            let state = snap.state.replace('"', "\\\"");
            let _ = writeln!(
                out,
                "vf_model_resident_wired_bytes{{model=\"{id}\",state=\"{state}\"}} {}\n\
                 vf_model_resident_peak_bytes{{model=\"{id}\",state=\"{state}\"}} {}\n\
                 vf_model_active_lanes{{model=\"{id}\"}} {}\n\
                 vf_model_queued_requests{{model=\"{id}\"}} {}\n\
                 vf_model_loads_total{{model=\"{id}\"}} {}\n\
                 vf_model_evictions_total{{model=\"{id}\"}} {}",
                snap.resident_wired_bytes,
                snap.resident_peak_bytes,
                snap.active_lanes,
                snap.queued_requests,
                snap.load_count,
                snap.evict_count,
            );
        }
    }
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        out,
    )
}

const MAX_JS_SAFE_INTEGER: u64 = (1u64 << 53) - 1;

pub(crate) fn random_seed() -> u64 {
    loop {
        let (left, right) = uuid::Uuid::new_v4().as_u64_pair();
        // The UUID version and variant occupy disjoint bit positions in the two halves.
        // Mask to 53 bits so JSON clients and plugin receipts keep every seed exact.
        let seed = (left ^ right) & MAX_JS_SAFE_INTEGER;
        if seed != 0 {
            return seed;
        }
    }
}

pub(crate) fn id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

impl Fault {
    pub(crate) fn status(&self) -> StatusCode {
        fault_status(self.code).unwrap_or(StatusCode::BAD_REQUEST)
    }
}

fn fault_status(code: &str) -> Option<StatusCode> {
    Some(match code {
        "invalid_api_key" => StatusCode::UNAUTHORIZED,
        "lane_limit" | "queue_full" => StatusCode::TOO_MANY_REQUESTS,
        "memory_pressure" | "device_unavailable" | "storage_unavailable" | "queue_timeout"
        | "load_timeout" | "unload_failed" | "estimate_unavailable" | "pinned_budget_exceeded" => StatusCode::SERVICE_UNAVAILABLE,
        "model_too_large" | "request_too_large_for_model" => StatusCode::UNPROCESSABLE_ENTITY,
        "request_too_large" => StatusCode::PAYLOAD_TOO_LARGE,
        "model_not_found" | "response_not_found" | "asset_not_found" | "job_not_found" => StatusCode::NOT_FOUND,
        "websocket_disabled" | "upgrade_required" => StatusCode::UPGRADE_REQUIRED,
        "request_cancelled" | "model_busy" | "pinned_capacity" | "idempotency_key_conflict" => {
            StatusCode::CONFLICT
        }
        "internal_error" | "invalid_asset" | "output_parse_error" | "grammar_violation"
        | "engine_contract" => StatusCode::INTERNAL_SERVER_ERROR,
        "unsupported_realtime" | "unsupported_backend" => StatusCode::NOT_IMPLEMENTED,
        "invalid_request" | "invalid_config" | "previous_response_not_found" | "context_length_exceeded" | "client_stalled"
        | "event_credit_exceeded" | "model_kind_mismatch" | "unsupported_capability"
        | "unsupported_background" | "unsupported_event" | "unsupported_interrupt_mode"
        | "unsupported_named_stream" | "unsupported_steer" => StatusCode::BAD_REQUEST,
        _ => return None,
    })
}

impl IntoResponse for Fault {
    fn into_response(self) -> Response {
        fault_response(
            self.code,
            &self.message,
            &self.pointer,
            self.status(),
            self.retryable,
            self.retry_after_seconds,
            self.stage,
        )
    }
}

fn default_overload_metadata(code: &str) -> (bool, Option<u64>, FaultStage) {
    match code {
        "lane_limit" | "queue_full" => (true, Some(1), FaultStage::QueueFull),
        "memory_pressure" | "storage_unavailable" => (true, Some(1), FaultStage::RuntimeExecution),
        "queue_timeout" => (true, Some(5), FaultStage::QueueWait),
        "load_timeout" => (true, Some(5), FaultStage::ModelLoad),
        "device_unavailable" => (false, None, FaultStage::DeviceFault),
        "estimate_unavailable" => (false, None, FaultStage::AdmissionPreflight),
        "pinned_budget_exceeded" => (false, None, FaultStage::L3Exhausted),
        "unload_failed" => (false, None, FaultStage::UnloadBarrier),
        _ => (false, None, FaultStage::RuntimeExecution),
    }
}

fn resolve_overload_metadata(
    code: &str,
    status: StatusCode,
    retryable: Option<bool>,
    retry_after_seconds: Option<u64>,
    stage: Option<FaultStage>,
) -> Option<(bool, Option<u64>, FaultStage)> {
    if !matches!(
        status,
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
    ) {
        return None;
    }
    let (default_retryable, default_retry_after, default_stage) = default_overload_metadata(code);
    let retryable = retryable.unwrap_or(default_retryable);
    let retry_after = if retryable {
        retry_after_seconds.or(default_retry_after).or(Some(1))
    } else {
        None
    };
    let stage = stage.unwrap_or(default_stage);
    Some((retryable, retry_after, stage))
}

pub(crate) fn fault_error_object(
    code: &str,
    message: &str,
    pointer: &str,
    status: StatusCode,
    retryable: Option<bool>,
    retry_after_seconds: Option<u64>,
    stage: Option<FaultStage>,
) -> (serde_json::Value, Option<u64>) {
    let kind = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    let mut error = json!({"code": code, "message": message, "type": kind});
    if !pointer.is_empty() {
        error["param"] = json!(pointer);
    }
    let retry_after = if let Some((retryable, retry_after, stage)) =
        resolve_overload_metadata(code, status, retryable, retry_after_seconds, stage)
    {
        let obj = error.as_object_mut().expect("error json is an object");
        obj.insert("retryable".into(), json!(retryable));
        obj.insert("retry_after_seconds".into(), json!(retry_after));
        obj.insert("stage".into(), json!(stage));
        retry_after
    } else {
        None
    };
    (error, retry_after)
}

fn terminal_fault_response(error: &serde_json::Value) -> Response {
    let code = error["code"].as_str().unwrap_or_default();
    let (code, status) = fault_status(code)
        .map_or(("internal_error", StatusCode::INTERNAL_SERVER_ERROR), |status| (code, status));
    let message = error["message"]
        .as_str()
        .unwrap_or("The server could not complete the operation");
    let retryable = error.get("retryable").and_then(serde_json::Value::as_bool);
    let retry_after_seconds = error
        .get("retry_after_seconds")
        .and_then(serde_json::Value::as_u64);
    let stage = error
        .get("stage")
        .and_then(|value| serde_json::from_value::<FaultStage>(value.clone()).ok());
    let pointer = error["param"].as_str().unwrap_or_default();
    fault_response(code, message, pointer, status, retryable, retry_after_seconds, stage)
}

fn fault_response(
    code: &str,
    message: &str,
    pointer: &str,
    status: StatusCode,
    retryable: Option<bool>,
    retry_after_seconds: Option<u64>,
    stage: Option<FaultStage>,
) -> Response {
    let (error, retry_after) =
        fault_error_object(code, message, pointer, status, retryable, retry_after_seconds, stage);
    let mut response = (status, Json(json!({"error": error}))).into_response();
    if let Some(secs) = retry_after
        && let Ok(value) = HeaderValue::from_str(&secs.to_string())
    {
        response.headers_mut().insert(header::RETRY_AFTER, value);
    }
    response
}

pub(crate) fn json_rejection(error: JsonRejection) -> Fault {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        Fault::new(
            "request_too_large",
            "The request body exceeds the configured byte limit",
        )
    } else {
        text_api::invalid("Expected a valid JSON request body")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn preparation_waits_for_capacity_and_can_be_cancelled() {
        let dir = tempfile::tempdir().unwrap();
        let device = Coordinator::new(
            governor::DualGateBudget::for_host_memory(64 << 30),
            Duration::from_secs(1),
            || 64 << 30,
        ).unwrap();
        let config = Config { database: dir.path().join("preparation.db"), ..Config::default() };
        let app = App::new(config, None, Arc::new(native::NoText), Arc::new(native::NoImages), device)
            .await.unwrap();
        let cancel = CancellationToken::new();
        let mut occupied = Vec::new();
        for _ in 0..app.config.max_preparations {
            occupied.push(app.acquire_preparation(&cancel).await.unwrap());
        }
        let waiting_cancel = CancellationToken::new();
        let mut waiting = std::pin::pin!(app.acquire_preparation(&waiting_cancel));
        let mut next = std::pin::pin!(app.acquire_preparation(&cancel));
        assert!(futures_util::poll!(&mut waiting).is_pending());
        assert!(futures_util::poll!(&mut next).is_pending());
        waiting_cancel.cancel();
        assert_eq!(waiting.await.unwrap_err().code, "request_cancelled");
        drop(occupied.pop());
        assert!(next.await.is_ok());
    }

    #[tokio::test]
    async fn maintenance_passes_the_context_limit_to_a_blocking_worker() {
        struct Probe(Mutex<Option<tokio::sync::oneshot::Sender<(u64, std::thread::ThreadId)>>>);
        impl ContextStoreBackend for Probe {
            fn contains_tip(&self, _: &ContextScope, _: &[u8; 32]) -> bool {
                false
            }
            fn release_scope(&self, _: &ContextScope) {}
            fn collect_gc(&self, bytes: u64) -> Result<()> {
                if let Some(tx) = self.0.lock().unwrap().take() {
                    let _ = tx.send((bytes, std::thread::current().id()));
                }
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let device = Coordinator::new(
            governor::DualGateBudget::for_host_memory(64 << 30),
            Duration::from_secs(1),
            || 64 << 30,
        ).unwrap();
        let limit = 1 << 30;
        let config = Config {
            database: dir.path().join("maintenance.db"),
            context_store_max_bytes: Some(limit),
            ..Config::default()
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        let app = App::with_context(
            config, None, Arc::new(native::NoText), Arc::new(native::NoImages),
            device, Arc::new(Probe(Mutex::new(Some(tx)))),
        ).await.unwrap();
        let task = {
            let app = Arc::clone(&app);
            tokio::spawn(async move { app.maintenance().await })
        };
        let (bytes, worker) = tokio::time::timeout(Duration::from_secs(5), rx).await.unwrap().unwrap();
        assert_eq!(bytes, limit);
        assert_ne!(worker, std::thread::current().id());
        app.begin_shutdown();
        task.await.unwrap();
    }

    #[test]
    fn random_seed_is_nonzero_and_js_safe() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1_000 {
            let s = random_seed();
            assert!((1..=MAX_JS_SAFE_INTEGER).contains(&s), "seed out of JS safe range: {s}");
            seen.insert(s);
        }
        assert!(seen.len() > 1, "random_seed produced only a single distinct value");
    }

    #[test]
    fn unauthenticated_cors_recognizes_only_loopback_web_origins() {
        for origin in ["http://localhost:3000", "http://127.0.0.2", "https://[::1]:8443"] {
            assert!(loopback_origin(&origin.parse().unwrap()), "{origin}");
        }
        for origin in ["https://chat.example.com", "https://localhost.example.com", "null"] {
            assert!(!loopback_origin(&origin.parse().unwrap()), "{origin}");
        }
    }
}
