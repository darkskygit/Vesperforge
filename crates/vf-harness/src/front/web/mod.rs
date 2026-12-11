//! Thin HTTP front end: POST commands, Server-Sent Events, blobs and the zero-Wasm recovery page.
//! It keeps no state. Everything it shows comes from the kernel. A loopback listener is open to
//! local clients. Any other listener requires a bearer token on every route.

mod assets;
mod recovery;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Instant;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use vf_harness_proto::events::{ActionResponse, KernelCommand};
use vf_harness_proto::rollback::{
    FileRollbackDiffRequest, FileRollbackPreflight, FileRollbackUndoPreflight,
};
use vf_harness_proto::tree::SessionAddr;

use crate::kernel::{Cursor, HostInjection, KernelError, Secret, SessionKernel};

/// Largest accepted upload.
const MAX_BLOB_BYTES: usize = 64 * 1024 * 1024;

/// Types a browser may render inline. Every other type, HTML and SVG included, is served as an
/// opaque download so stored bytes never run as script on this origin.
const INLINE_TYPES: [&str; 4] = ["image/png", "image/jpeg", "image/webp", "image/gif"];

#[derive(Clone)]
struct AppState {
    kernel: SessionKernel,
    started: Instant,
    web_dir: Option<PathBuf>,
    recovery_nonces: std::sync::Arc<std::sync::Mutex<recovery::Nonces>>,
}

/// Bearer token that a listener asks of every request. It keeps only the SHA-256 of the token,
/// so neither a log line nor a memory dump of the server shows the token itself.
#[derive(Clone)]
pub struct AccessToken([u8; 32]);

impl AccessToken {
    /// Refuses an empty token.
    pub fn new(token: Secret) -> Result<Self, String> {
        if token.expose().is_empty() {
            return Err("the access token is empty".to_owned());
        }
        Ok(Self(Sha256::digest(token.expose().as_bytes()).into()))
    }

    /// Compares in time that depends on neither the token nor the presented value.
    fn admits(&self, presented: &[u8]) -> bool {
        let digest = Sha256::digest(presented);
        let diff = self
            .0
            .iter()
            .zip(digest.iter())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b));
        std::hint::black_box(diff) == 0
    }
}

/// Puts the access policy of a listener bound to `addr` on `app`. With a token every route asks
/// for `Authorization: Bearer <token>`. Without one only a loopback address may serve, because
/// the routes run prompts, settle approvals and read the workspace.
pub fn guard(app: Router, addr: SocketAddr, token: Option<AccessToken>) -> Result<Router, String> {
    match token {
        Some(token) => Ok(app.layer(middleware::from_fn_with_state(token, require_token))),
        None if addr.ip().is_loopback() => Ok(app),
        None => Err(format!(
            "{addr} is not a loopback address. Set VF_HARNESS_TOKEN to serve on it"
        )),
    }
}

async fn require_token(State(token): State<AccessToken>, request: Request, next: Next) -> Response {
    let admitted = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "))
        .is_some_and(|presented| token.admits(presented));
    if admitted {
        return next.run(request).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, "Bearer")],
        Json(json!({ "code": "unauthorized", "message": "missing or wrong bearer token" })),
    )
        .into_response()
}

/// Builds the router without static web shell assets.
pub fn router(kernel: SessionKernel) -> Router {
    router_with_web_dir(kernel, None)
}

/// Builds the router with optional static web shell asset hosting from `web_dir`.
pub fn router_with_web_dir(kernel: SessionKernel, web_dir: Option<PathBuf>) -> Router {
    let has_web_dir = web_dir.is_some();
    let state = AppState {
        kernel,
        started: Instant::now(),
        web_dir,
        recovery_nonces: Default::default(),
    };
    let mut app = Router::new()
        .route("/recovery", get(recovery::page))
        .route("/recovery/theme.css", get(recovery::theme))
        .route("/recovery/diagnostics", get(recovery::diagnostics))
        .route("/recovery/stage-layout/reset", post(recovery::reset_layout))
        .route(
            "/v1/sessions/{session}/branches/{branch}/rollback/preflight",
            get(rollback_preflight),
        )
        .route(
            "/v1/sessions/{session}/branches/{branch}/rollback/diff",
            get(rollback_diff),
        )
        .route(
            "/v1/sessions/{session}/branches/{branch}/rollback/undo-preflight",
            get(rollback_undo_preflight),
        )
        .route("/v1/sessions", post(open_session))
        .route("/v1/commands", post(command))
        .route("/v1/sessions/{session}/branches/{branch}", get(snapshot))
        .route(
            "/v1/sessions/{session}/branches/{branch}/events",
            get(events),
        )
        .route(
            "/blob",
            post(put_blob).layer(DefaultBodyLimit::max(MAX_BLOB_BYTES)),
        )
        .route("/blob/{hash}", get(get_blob));
    if has_web_dir {
        app = app.merge(assets::routes());
    }
    app.with_state(state)
}

fn error(err: KernelError) -> Response {
    let status = match err {
        KernelError::NotFound(_) => StatusCode::NOT_FOUND,
        KernelError::Busy(_) | KernelError::Stale(_) | KernelError::Conflict(_) => {
            StatusCode::CONFLICT
        }
        KernelError::Invalid(_) => StatusCode::BAD_REQUEST,
        KernelError::Rejected { code, .. } => match code {
            "layout_unknown" | "layout_ineligible" => StatusCode::BAD_REQUEST,
            _ => StatusCode::CONFLICT,
        },
        KernelError::Unsupported(_) => StatusCode::NOT_IMPLEMENTED,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (
        status,
        Json(json!({ "code": err.code(), "message": err.to_string() })),
    )
        .into_response()
}

#[derive(Deserialize)]
struct OpenBody {
    cwd: String,
    #[serde(default)]
    system_prompt: Option<String>,
}

async fn open_session(State(state): State<AppState>, Json(body): Json<OpenBody>) -> Response {
    if body.cwd.trim().is_empty() {
        return error(KernelError::Invalid("cwd must not be empty".to_owned()));
    }
    let cwd = match std::path::absolute(PathBuf::from(&body.cwd)) {
        Ok(path) => path,
        Err(err) => return error(KernelError::Invalid(format!("invalid cwd: {err}"))),
    };
    let host = HostInjection {
        system_prompt: body.system_prompt,
        contributions: Vec::new(),
    };
    match state.kernel.open(cwd, host).await {
        Ok(addr) => Json(addr).into_response(),
        Err(err) => error(err),
    }
}

async fn command(State(state): State<AppState>, Json(cmd): Json<KernelCommand>) -> Response {
    if let KernelCommand::Action {
        addr,
        op,
        view_revision,
        ..
    } = &cmd
    {
        let addr = addr.clone();
        let op_id = op.0.clone();
        let reported_revision = *view_revision;
        let response = match state.kernel.dispatch(cmd).await {
            Ok(_) => ActionResponse::Accepted {
                op_id,
                rev: state
                    .kernel
                    .view_revision(&addr)
                    .unwrap_or(reported_revision),
            },
            Err(err) => ActionResponse::Rejected {
                code: err.code().to_owned(),
                message: err.to_string(),
            },
        };
        return Json(response).into_response();
    }
    match state.kernel.dispatch(cmd).await {
        Ok(ack) if ack.result.is_some() => Json(ack.result).into_response(),
        Ok(ack) => Json(ack).into_response(),
        Err(err) => error(err),
    }
}

async fn rollback_query<T: serde::Serialize + Send + 'static>(
    query: impl FnOnce() -> Result<T, KernelError> + Send + 'static,
) -> Response {
    match tokio::task::spawn_blocking(query).await {
        Ok(Ok(result)) => Json(result).into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
}

async fn rollback_preflight(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
    Query(query): Query<FileRollbackPreflight>,
) -> Response {
    rollback_query(move || {
        state
            .kernel
            .rollback_preflight(&SessionAddr { session, branch }, query)
    })
    .await
}

async fn rollback_diff(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
    Query(query): Query<FileRollbackDiffRequest>,
) -> Response {
    rollback_query(move || {
        state
            .kernel
            .rollback_diff(&SessionAddr { session, branch }, query)
    })
    .await
}

async fn rollback_undo_preflight(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
    Query(query): Query<FileRollbackUndoPreflight>,
) -> Response {
    rollback_query(move || {
        state
            .kernel
            .rollback_undo_preflight(&SessionAddr { session, branch }, query)
    })
    .await
}

async fn snapshot(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
) -> Response {
    let addr = SessionAddr { session, branch };
    if let Err(err) = state.kernel.refresh_workspace_plugins(&addr).await {
        return error(err);
    }
    match state.kernel.snapshot(&addr) {
        Ok(snap) => Json(snap).into_response(),
        Err(err) => error(err),
    }
}

#[derive(Deserialize)]
struct EventsQuery {
    after: Option<u64>,
}

async fn events(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
    Query(query): Query<EventsQuery>,
    headers: HeaderMap,
) -> Response {
    let resume = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let cursor = match resume.or(query.after) {
        Some(seq) => Cursor::After(seq),
        None => Cursor::Live,
    };
    let stream = match state
        .kernel
        .subscribe(&SessionAddr { session, branch }, cursor)
    {
        Ok(stream) => stream,
        Err(err) => return error(err),
    };
    let body = futures_util::stream::unfold(stream, |mut stream| async move {
        let env = stream.next().await?;
        let mut event = Event::default().data(serde_json::to_string(&env).unwrap_or_default());
        if let Some(seq) = env.seq {
            event = event.id(seq.to_string());
        }
        Some((Ok::<Event, Infallible>(event), stream))
    });
    Sse::new(body)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn put_blob(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let mime = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .to_owned();
    match state.kernel.blobs().put(&body, &mime) {
        Ok(hash) => Json(json!({ "hash": hash })).into_response(),
        Err(err) => error(err),
    }
}

async fn get_blob(State(state): State<AppState>, Path(hash): Path<String>) -> Response {
    match state.kernel.blobs().get(&hash) {
        Ok(Some((bytes, mime))) => {
            let inline = INLINE_TYPES.contains(&mime.as_str());
            let content_type = if inline {
                mime
            } else {
                "application/octet-stream".to_owned()
            };
            let disposition = if inline { "inline" } else { "attachment" };
            (
                [
                    (header::CONTENT_TYPE, content_type),
                    (header::CONTENT_DISPOSITION, disposition.to_owned()),
                    (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_owned()),
                    (
                        header::CONTENT_SECURITY_POLICY,
                        "default-src 'none'; sandbox".to_owned(),
                    ),
                    (
                        header::CACHE_CONTROL,
                        "private, max-age=31536000, immutable".to_owned(),
                    ),
                ],
                bytes,
            )
                .into_response()
        }
        Ok(None) => error(KernelError::NotFound(format!("blob {hash}"))),
        Err(err) => error(err),
    }
}
