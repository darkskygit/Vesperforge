//! Thin HTTP front end: POST commands, Server-Sent Events, blobs and the zero-Wasm recovery page.
//! It owns short-lived browser tickets. A loopback listener is open to
//! local clients. Any other listener requires a bearer token on every route.

mod assets;
mod plugin_data;
mod recovery;
mod surface;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Instant;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Form, OriginalUri, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Json, Response};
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
    web_assets: assets::Source,
    data_tickets: plugin_data::Tickets,
    recovery_nonces: std::sync::Arc<std::sync::Mutex<recovery::Nonces>>,
}

/// Bearer token that a listener asks of every request. It keeps only the SHA-256 of the token,
/// so neither a log line nor a memory dump of the server shows the token itself.
#[derive(Clone)]
pub struct AccessToken {
    bearer: [u8; 32],
    cookie: String,
    surface_key: [u8; 32],
}

impl AccessToken {
    /// Refuses an empty token.
    pub fn new(token: Secret) -> Result<Self, String> {
        if token.expose().is_empty() {
            return Err("the access token is empty".to_owned());
        }
        let bearer = Sha256::digest(token.expose().as_bytes()).into();
        let mut cookie = Sha256::new();
        cookie.update(b"vf-harness browser session\0");
        cookie.update(token.expose().as_bytes());
        let mut surface_key = Sha256::new();
        surface_key.update(b"vf-harness surface key\0");
        surface_key.update(token.expose().as_bytes());
        Ok(Self {
            bearer,
            surface_key: surface_key.finalize().into(),
            cookie: format!("{:x}", cookie.finalize()),
        })
    }

    /// Compares in time that depends on neither the token nor the presented value.
    fn admits(&self, presented: &[u8]) -> bool {
        let digest = Sha256::digest(presented);
        constant_time_eq(&self.bearer, &digest)
    }

    fn admits_cookie(&self, headers: &HeaderMap) -> bool {
        headers
            .get_all(header::COOKIE)
            .iter()
            .filter_map(|value| value.to_str().ok())
            .flat_map(|value| value.split(';'))
            .filter_map(|pair| pair.trim().strip_prefix("vf_session="))
            .any(|cookie| constant_time_eq(self.cookie.as_bytes(), cookie.as_bytes()))
    }
}

fn constant_time_eq(expected: &[u8], presented: &[u8]) -> bool {
    let diff = expected
        .iter()
        .enumerate()
        .fold(expected.len() ^ presented.len(), |diff, (i, byte)| {
            diff | usize::from(byte ^ presented.get(i).copied().unwrap_or(0))
        });
    std::hint::black_box(diff) == 0
}

#[derive(Deserialize)]
struct LoginForm {
    token: String,
    #[serde(default)]
    next: String,
}

fn login_page(next: &str, invalid: bool) -> Response {
    let message = if invalid {
        "<p>Invalid access token.</p>"
    } else {
        ""
    };
    (StatusCode::UNAUTHORIZED, [(header::CACHE_CONTROL, "no-store")], Html(format!(
        r#"<!doctype html><html lang="en"><meta charset="utf-8"><title>Harness sign in</title><h1>Sign in</h1>{message}
<form method="post" action="/auth/token"><input type="hidden" name="next" value="{}"><label>Access token <input name="token" type="password" required autofocus></label><button>Sign in</button></form></html>"#,
        recovery::escape(next)
    ))).into_response()
}

async fn login(
    State(token): State<AccessToken>,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
    Form(form): Form<LoginForm>,
) -> Response {
    if !recovery::same_origin(&uri, &headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let next = if form.next.starts_with('/')
        && !form.next.starts_with("//")
        && !form.next.contains('\\')
        && !form.next.chars().any(char::is_control)
    {
        form.next.as_str()
    } else {
        "/"
    };
    if !token.admits(form.token.as_bytes()) {
        return login_page(next, true);
    }
    let secure = if uri.scheme_str() == Some("https")
        || headers
            .get(header::ORIGIN)
            .is_some_and(|origin| origin.as_bytes().starts_with(b"https://"))
    {
        "; Secure"
    } else {
        ""
    };
    (
        StatusCode::SEE_OTHER,
        [
            (header::LOCATION, next.to_owned()),
            (header::CACHE_CONTROL, "no-store".to_owned()),
            (
                header::SET_COOKIE,
                format!(
                    "vf_session={}; HttpOnly; SameSite=Strict; Path=/{secure}",
                    token.cookie
                ),
            ),
        ],
    )
        .into_response()
}

/// Protects the router with bearer or browser session authentication. Without a token
/// only a loopback address may serve, because
/// the routes run prompts, settle approvals and read the workspace.
pub fn guard(app: Router, addr: SocketAddr, token: Option<AccessToken>) -> Result<Router, String> {
    match token {
        Some(token) => Ok(app
            .layer(middleware::from_fn_with_state(token.clone(), require_token))
            .merge(
                Router::new()
                    .route("/auth/token", post(login))
                    .with_state(token),
            )),
        None if addr.ip().is_loopback() => Ok(app),
        None => Err(format!(
            "{addr} is not a loopback address. Set VF_HARNESS_TOKEN to serve on it"
        )),
    }
}

async fn require_token(
    State(token): State<AccessToken>,
    mut request: Request,
    next: Next,
) -> Response {
    if request
        .extensions()
        .get::<axum::extract::MatchedPath>()
        .is_some_and(|path| path.as_str() == surface::ASSET_ROUTE)
    {
        request.extensions_mut().insert(token);
        return next.run(request).await;
    }
    let admitted = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "))
        .is_some_and(|presented| token.admits(presented));
    if admitted {
        request.extensions_mut().insert(token);
        return next.run(request).await;
    }
    if token.admits_cookie(request.headers()) {
        if !request.method().is_safe() && !recovery::same_origin(request.uri(), request.headers()) {
            return StatusCode::FORBIDDEN.into_response();
        }
        request.extensions_mut().insert(token);
        return next.run(request).await;
    }
    if request.method() == axum::http::Method::GET
        && request
            .headers()
            .get(header::ACCEPT)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| {
                value
                    .split(',')
                    .any(|mime| mime.trim().split(';').next() == Some("text/html"))
            })
    {
        return login_page(
            request
                .uri()
                .path_and_query()
                .map_or("/", |url| url.as_str()),
            false,
        );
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
    router_with_assets(
        kernel,
        web_dir.map_or(assets::Source::Disabled, assets::Source::Directory),
    )
}

/// Builds the CLI router. An explicit directory takes precedence over the embedded shell.
pub fn serve_router(kernel: SessionKernel, web_dir: Option<PathBuf>) -> Router {
    if web_dir.is_some() {
        return router_with_web_dir(kernel, web_dir);
    }
    #[cfg(feature = "embed-web")]
    let source = assets::Source::Embedded;
    #[cfg(not(feature = "embed-web"))]
    let source = assets::Source::Disabled;
    router_with_assets(kernel, source)
}

fn router_with_assets(kernel: SessionKernel, web_assets: assets::Source) -> Router {
    let serve_assets = !matches!(web_assets, assets::Source::Disabled);
    let state = AppState {
        kernel,
        started: Instant::now(),
        web_assets,
        recovery_nonces: Default::default(),
        data_tickets: Default::default(),
    };
    let mut app = Router::new()
        .route("/recovery", get(recovery::page))
        .route("/recovery/theme.css", get(recovery::theme))
        .route("/recovery/diagnostics", get(recovery::diagnostics))
        .route("/recovery/stage-layout/reset", post(recovery::reset_layout))
        .route(
            "/recovery/plugins/disable-all",
            post(recovery::disable_plugins),
        )
        .merge(surface::routes())
        .merge(plugin_data::routes())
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
    if serve_assets {
        app = app.merge(assets::routes());
    }
    app.with_state(state)
}

fn error(err: KernelError) -> Response {
    let status = error_status(&err);
    (
        status,
        Json(json!({ "code": err.code(), "message": err.to_string() })),
    )
        .into_response()
}

fn error_status(err: &KernelError) -> StatusCode {
    match err {
        KernelError::NotFound(_) => StatusCode::NOT_FOUND,
        KernelError::Busy(_)
        | KernelError::Stale(_)
        | KernelError::StaleView { .. }
        | KernelError::Conflict(_)
        | KernelError::HostActionFailed(_) => StatusCode::CONFLICT,
        KernelError::Invalid(_) => StatusCode::BAD_REQUEST,
        KernelError::Rejected { code, .. } => match *code {
            "surface_forbidden" => StatusCode::FORBIDDEN,
            "layout_unknown" | "layout_ineligible" => StatusCode::BAD_REQUEST,
            _ => StatusCode::CONFLICT,
        },
        KernelError::Unsupported(_) => StatusCode::NOT_IMPLEMENTED,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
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
    if let KernelCommand::Action { op, .. } = &cmd {
        let op_id = op.0.clone();
        let (status, response) = match state.kernel.dispatch(cmd).await {
            Ok(ack) => (
                StatusCode::OK,
                ActionResponse::Accepted {
                    op_id,
                    rev: ack.seq.unwrap_or_default() + 1,
                },
            ),
            Err(KernelError::StaleView { expected, current }) => (
                StatusCode::CONFLICT,
                ActionResponse::StaleView {
                    expected_revision: expected,
                    current_revision: current,
                },
            ),
            Err(err) => (
                error_status(&err),
                ActionResponse::Rejected {
                    code: err.code().to_owned(),
                    message: err.to_string(),
                },
            ),
        };
        return (status, Json(response)).into_response();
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
    if let Err(err) = state.kernel.restore_host_overlay(&addr) {
        return error(err);
    }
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
