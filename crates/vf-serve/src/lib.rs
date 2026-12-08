//! Transport, metadata and device coordination for Vesperforge.

pub use vesperforge::{governor, protocol};
pub mod backend;
pub mod config;
pub mod coordinator;
pub mod moss_cond_cache;
pub mod native;
pub mod store;

mod images;
mod socket;
mod text_api;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Request, State, rejection::JsonRejection},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::Duration;
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
use tokio_util::{sync::CancellationToken, task::TaskTracker};

use backend::{
    ContextScope, ContextStoreBackend, Fault, ImageEngineBackend, NoContextStore, Result,
    TextEngineBackend,
};
use config::Config;
use coordinator::Coordinator;
use store::Store;

pub struct App {
    config: Config,
    text: Arc<dyn TextEngineBackend>,
    images: Arc<dyn ImageEngineBackend>,
    context_store: Arc<dyn ContextStoreBackend>,
    store: Store,
    pub device: Coordinator,
    auth: Option<[u8; 32]>,
    shutdown: CancellationToken,
    tasks: TaskTracker,
    sockets: Arc<Semaphore>,
    preparations: Arc<Semaphore>,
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
        config.validate(token)?;
        let store = Store::open(&config.database).await?;
        Ok(Arc::new(Self {
            sockets: Arc::new(Semaphore::new(config.max_connections)),
            preparations: Arc::new(Semaphore::new(config.max_preparations)),
            config,
            text,
            images,
            context_store,
            device,
            store,
            auth: token.map(hash),
            shutdown: CancellationToken::new(),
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
            .route("/v1/models", get(models))
            .route("/v1/realtime", get(realtime))
            .route("/v1/images/generations", post(images::generation))
            .route("/v1/images/edits", post(images::edit))
            .route("/vf/v1/images/upscale", post(images::upscale))
            .route("/vf/v1/image-jobs", post(images::create))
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
            .route("/healthz", get(|| async { StatusCode::OK }))
            .route("/readyz", get(ready))
            .with_state(self.clone())
    }

    pub fn begin_shutdown(&self) {
        self.shutdown.cancel();
        self.tasks.close();
    }

    pub async fn drained(&self) {
        self.tasks.wait().await;
        while self.device.active_lanes() != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    pub async fn maintenance(&self) {
        let mut tick = tokio::time::interval(Duration::from_secs(60));
        loop {
            tokio::select! {
                _ = self.shutdown.cancelled() => break,
                _ = tick.tick() => {
                    if let Err(err) = self.store.purge().await { eprintln!("{}", err.code); }
                }
            }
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

async fn authorize(State(app): State<Arc<App>>, req: Request, next: Next) -> Response {
    if let Some(expected) = app.auth {
        let actual = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, token)| hash(token));
        if !actual.is_some_and(|actual| bool::from(expected.ct_eq(&actual))) {
            let mut response =
                Fault::new("invalid_api_key", "A valid bearer token is required").into_response();
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, "Bearer".parse().unwrap());
            return response;
        }
    }
    if app.shutdown.is_cancelled() {
        return Fault::new("device_unavailable", "The server is draining").into_response();
    }
    next.run(req).await
}

async fn models(State(app): State<Arc<App>>) -> Json<serde_json::Value> {
    let list: Vec<_> = app
        .text
        .models()
        .into_iter()
        .map(|model| {
            json!({"id":model.id,"object":"model","created":0,"owned_by":"local",
            "max_position_embeddings":model.max_position_embeddings})
        })
        .collect();
    Json(json!({"object":"list","data":list}))
}

async fn realtime() -> Fault {
    Fault::new(
        "unsupported_realtime",
        "Use the Responses WebSocket endpoint",
    )
}

async fn ready(State(app): State<Arc<App>>) -> StatusCode {
    if !app.shutdown.is_cancelled()
        && app.device.ready()
        && app.store.ready()
        && (!app.text.models().is_empty() || app.images.available())
    {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn metrics(State(app): State<Arc<App>>) -> impl IntoResponse {
    let [decode, prefill, image] = app.device.ticks();
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        format!(
            "# TYPE vf_active_lanes gauge\nvf_active_lanes {}\n# TYPE vf_device_ticks_total counter\n\
         vf_device_ticks_total{{class=\"text_decode\"}} {decode}\n\
         vf_device_ticks_total{{class=\"text_prefill\"}} {prefill}\n\
         vf_device_ticks_total{{class=\"image\"}} {image}\n",
            app.device.active_lanes()
        ),
    )
}

pub(crate) fn id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

impl Fault {
    pub(crate) fn status(&self) -> StatusCode {
        match self.code {
            "invalid_api_key" => StatusCode::UNAUTHORIZED,
            "lane_limit" | "queue_full" => StatusCode::TOO_MANY_REQUESTS,
            "memory_pressure" | "device_unavailable" | "storage_unavailable" => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            "request_too_large" => StatusCode::PAYLOAD_TOO_LARGE,
            "model_not_found"
            | "previous_response_not_found"
            | "asset_not_found"
            | "job_not_found" => StatusCode::NOT_FOUND,
            "websocket_disabled" | "upgrade_required" => StatusCode::UPGRADE_REQUIRED,
            "request_cancelled" => StatusCode::CONFLICT,
            "internal_error" | "invalid_asset" => StatusCode::INTERNAL_SERVER_ERROR,
            "unsupported_realtime" | "unsupported_backend" => StatusCode::NOT_IMPLEMENTED,
            _ => StatusCode::BAD_REQUEST,
        }
    }
}

impl IntoResponse for Fault {
    fn into_response(self) -> Response {
        let status = self.status();
        let kind = if status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let mut response = (
            status,
            Json(json!({"error":{"code":self.code,"message":self.message,"type":kind}})),
        )
            .into_response();
        if matches!(
            status,
            StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
        ) {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, "1".parse().unwrap());
        }
        response
    }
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
