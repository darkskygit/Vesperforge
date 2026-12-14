//! Thin HTTP front end: POST commands, Server-Sent Events, blobs and the zero-Wasm recovery page.
//! It owns short-lived browser tickets. A listener without a token only accepts
//! loopback connections.

mod assets;
mod plugin_data;
mod recovery;
mod session;
mod surface;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Form, OriginalUri, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{delete, get, patch, post};
use axum::{Extension, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use vf_harness_proto::events::{ActionResponse, BtwFrame, BtwRequest, KernelCommand};
use vf_harness_proto::rollback::{
    FileRollbackDiffRequest, FileRollbackPreflight, FileRollbackUndoPreflight,
};
use vf_harness_proto::review::{ReviewFindingUpdate, ReviewRequest};
use vf_harness_proto::search::SearchQuery;
use vf_harness_proto::tree::SessionAddr;
use vf_harness_proto::workspace::{
    ApplyPatchRequest, ApplyPatchResult, RevertDiffRequest, UndoRevertRequest,
};

use self::session::{AuthSource, COOKIE_NAME, Sessions};
use crate::kernel::model::{ContextProbeQuery, Delta};
use crate::kernel::sessions::{SessionQuery, SessionUpdate};
use crate::kernel::{Cursor, HostInjection, KernelError, PathSnapshot, Secret, SessionKernel};

/// Largest accepted upload.
const MAX_BLOB_BYTES: usize = 64 * 1024 * 1024;
/// Largest accepted context probe JSON body.
const MAX_PROBE_BODY_BYTES: usize = 16 * 1024;
/// Maximum concurrent read-only context probes served by one web router.
const MAX_CONCURRENT_PROBES: usize = 8;
/// Largest accepted side question JSON body.
const MAX_BTW_BODY_BYTES: usize = 64 * 1024;
/// Largest accepted review JSON body.
const MAX_REVIEW_BODY_BYTES: usize = 16 * 1024;
/// Maximum concurrent side questions served by one web router.
const MAX_CONCURRENT_BTW: usize = 4;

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
    probe_slots: std::sync::Arc<tokio::sync::Semaphore>,
    btw_slots: std::sync::Arc<tokio::sync::Semaphore>,
}

/// Bearer token that a listener asks of every request. It keeps only the SHA-256 of the token,
/// so neither a log line nor a memory dump of the server shows the token itself.
#[derive(Clone)]
pub struct AccessToken {
    bearer: [u8; 32],
    surface_key: [u8; 32],
}

impl AccessToken {
    /// Refuses an empty token.
    pub fn new(token: Secret) -> Result<Self, String> {
        if token.expose().is_empty() {
            return Err("the access token is empty".to_owned());
        }
        let bearer = Sha256::digest(token.expose().as_bytes()).into();
        let mut surface_key = Sha256::new();
        surface_key.update(b"vf-harness surface key\0");
        surface_key.update(token.expose().as_bytes());
        Ok(Self {
            bearer,
            surface_key: surface_key.finalize().into(),
        })
    }

    /// Compares in time that depends on neither the token nor the presented value.
    fn admits(&self, presented: &[u8]) -> bool {
        let digest = Sha256::digest(presented);
        constant_time_eq(&self.bearer, &digest)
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

#[derive(Clone)]
struct Authentication {
    token: AccessToken,
    sessions: Sessions,
}

async fn login(
    State(auth): State<Authentication>,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
    form: Result<Form<LoginForm>, axum::extract::rejection::FormRejection>,
) -> Response {
    if !recovery::same_origin(&uri, &headers) {
        return auth_status(StatusCode::FORBIDDEN);
    }
    let Ok(Form(form)) = form else {
        return auth_status(StatusCode::FORBIDDEN);
    };
    let next = if form.next.starts_with('/')
        && !form.next.starts_with("//")
        && !form.next.contains('\\')
        && !form.next.chars().any(char::is_control)
    {
        form.next.as_str()
    } else {
        "/"
    };
    if !auth.token.admits(form.token.as_bytes()) {
        return login_page(next, true);
    }
    match auth.sessions.issue(&headers) {
        Ok(ticket) => cookie_redirect(next, Some(&ticket), &uri, &headers),
        Err(status) => auth_status(status),
    }
}

fn auth_status(status: StatusCode) -> Response {
    if status == StatusCode::UNAUTHORIZED {
        return (
            status,
            [
                (header::WWW_AUTHENTICATE, "Bearer"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            Json(json!({ "code": "unauthorized", "message": "missing or wrong bearer token" })),
        )
            .into_response();
    }
    (status, [(header::CACHE_CONTROL, "no-store")]).into_response()
}

fn cookie_redirect(next: &str, ticket: Option<&str>, uri: &Uri, headers: &HeaderMap) -> Response {
    let secure = if uri.scheme_str() == Some("https")
        || headers
            .get(header::ORIGIN)
            .is_some_and(|origin| origin.as_bytes().starts_with(b"https://"))
    {
        "; Secure"
    } else {
        ""
    };
    let value = ticket.unwrap_or_default();
    let expiry = if ticket.is_none() { "; Max-Age=0" } else { "" };
    (
        StatusCode::SEE_OTHER,
        [
            (header::LOCATION, next.to_owned()),
            (header::CACHE_CONTROL, "no-store".to_owned()),
            (
                header::SET_COOKIE,
                format!("{COOKIE_NAME}={value}; HttpOnly; SameSite=Strict; Path=/{secure}{expiry}"),
            ),
        ],
    )
        .into_response()
}

#[derive(Deserialize)]
struct LogoutQuery {
    #[serde(default)]
    app: bool,
}

async fn logout(
    Extension(sessions): Extension<Sessions>,
    Extension(source): Extension<AuthSource>,
    OriginalUri(uri): OriginalUri,
    Query(query): Query<LogoutQuery>,
    headers: HeaderMap,
) -> Response {
    if !recovery::same_origin(&uri, &headers) {
        return auth_status(StatusCode::FORBIDDEN);
    }
    if query.app && !source.can_sign_out() {
        return auth_status(StatusCode::UNAUTHORIZED);
    }
    let next = if query.app { "/" } else { "/recovery" };
    match sessions.revoke(&headers) {
        Ok(()) => cookie_redirect(next, None, &uri, &headers),
        Err(status) => auth_status(status),
    }
}

/// Protects the router with bearer or browser session authentication. Without a token
/// only a loopback address may serve, because
/// the routes run prompts, settle approvals and read the workspace.
pub fn guard(app: Router, addr: SocketAddr, token: Option<AccessToken>) -> Result<Router, String> {
    match token {
        Some(token) => {
            let auth = Authentication {
                token,
                sessions: Sessions::default(),
            };
            Ok(app
                .route("/auth/logout", post(logout))
                .layer(middleware::from_fn_with_state(auth.clone(), require_token))
                .merge(
                    Router::new()
                        .route("/auth/token", post(login))
                        .with_state(auth),
                ))
        }
        None if addr.ip().is_loopback() => Ok(app),
        None => Err(format!(
            "{addr} is not a loopback address. Set VF_HARNESS_TOKEN to serve on it"
        )),
    }
}

async fn require_token(
    State(auth): State<Authentication>,
    mut request: Request,
    next: Next,
) -> Response {
    if request
        .extensions()
        .get::<axum::extract::MatchedPath>()
        .is_some_and(|path| path.as_str() == surface::ASSET_ROUTE)
    {
        request.extensions_mut().insert(auth.token);
        return next.run(request).await;
    }
    let bearer = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "))
        .is_some_and(|presented| auth.token.admits(presented));
    let source = if bearer {
        Some(AuthSource::Bearer)
    } else {
        match auth.sessions.verify(request.headers()) {
            Ok(Some(lease)) => {
                if !request.method().is_safe()
                    && !recovery::same_origin(request.uri(), request.headers())
                {
                    return auth_status(StatusCode::FORBIDDEN);
                }
                Some(AuthSource::Browser(lease))
            }
            Ok(None) => None,
            Err(status) => return auth_status(status),
        }
    };
    if let Some(source) = source {
        let extensions = request.extensions_mut();
        extensions.insert(auth.token);
        extensions.insert(auth.sessions);
        extensions.insert(source);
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
    auth_status(StatusCode::UNAUTHORIZED)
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
        probe_slots: std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_PROBES)),
        btw_slots: std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_BTW)),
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
        .route(
            "/recovery/sessions/revoke-all",
            post(recovery::revoke_sessions),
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
        .route("/v1/sessions", get(list_sessions).post(open_session))
        .route("/v1/sessions/{session}", patch(update_session))
        .route("/v1/sessions/{session}/diff", get(session_diff))
        .route(
            "/v1/sessions/{session}/diff/revert-hunk",
            post(revert_session_diff),
        )
        .route(
            "/v1/sessions/{session}/diff/undo-revert",
            post(undo_session_diff_revert),
        )
        .route(
            "/v1/sessions/{session}/worktree",
            get(session_worktree).delete(remove_session_worktree),
        )
        .route(
            "/v1/sessions/{session}/worktree/apply",
            post(apply_session_worktree),
        )
        .route("/v1/sessions/{session}/permissions", post(set_permissions))
        .route(
            "/v1/sessions/{session}/jobs/{job_id}/stop",
            post(stop_session_job),
        )
        .route("/v1/sessions/{session}/jobs/stop", post(stop_all_session_jobs))
        .route("/v1/sessions/{session}/files", get(session_files))
        .route("/v1/sessions/{session}/skills", get(session_skills))
        .route(
            "/v1/sessions/{session}/approvals/{id}",
            delete(revoke_session_rule),
        )
        .route(
            "/v1/sessions/{session}/approvals/{id}/restore",
            post(restore_session_rule),
        )
        .route("/v1/commands", post(command))
        .route("/v1/sessions/{session}/branches/{branch}", get(snapshot))
        .route(
            "/v1/sessions/{session}/branches/{branch}/events",
            get(events),
        )
        .route(
            "/v1/sessions/{session}/branches/{branch}/context/probe",
            post(context_probe).layer(DefaultBodyLimit::max(MAX_PROBE_BODY_BYTES)),
        )
        .route(
            "/v1/sessions/{session}/branches/{branch}/btw",
            post(btw).layer(DefaultBodyLimit::max(MAX_BTW_BODY_BYTES)),
        )
        .route(
            "/v1/sessions/{session}/branches/{branch}/review",
            get(review)
                .post(start_review)
                .layer(DefaultBodyLimit::max(MAX_REVIEW_BODY_BYTES)),
        )
        .route(
            "/v1/sessions/{session}/branches/{branch}/review/{review}/cancel",
            post(cancel_review),
        )
        .route(
            "/v1/sessions/{session}/branches/{branch}/review/findings/{finding}",
            patch(update_review_finding).layer(DefaultBodyLimit::max(MAX_REVIEW_BODY_BYTES)),
        )
        .route("/v1/search", get(search))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}/warm", post(warm_model))
        .route("/v1/models/{id}/evict", post(evict_model))
        .route("/v1/teams/{team}", get(team_snapshot))
        .route("/v1/teams/{team}/events", get(team_events))
        .route(
            "/v1/teams/{team}/members/{session}/patch",
            get(team_member_patch),
        )
        .route(
            "/v1/teams/{team}/members/{session}/apply-patch",
            post(apply_team_member_patch),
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
            "rate_limit" => StatusCode::TOO_MANY_REQUESTS,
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
    /// Opens the session in an isolated worktree of `cwd` instead of `cwd` itself.
    #[serde(default)]
    worktree: bool,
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
    let opened = if body.worktree {
        state.kernel.open_isolated(cwd, host).await
    } else {
        state.kernel.open(cwd, host).await
    };
    match opened {
        Ok(addr) => Json(addr).into_response(),
        Err(err) => error(err),
    }
}

async fn list_sessions(
    State(state): State<AppState>,
    query: Result<Query<SessionQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    blocking_query(move || state.kernel.list_sessions(&query)).await
}

/// Changes only the title and the archive flag. Any other field, a path or a grant among them,
/// fails the request.
async fn update_session(
    State(state): State<AppState>,
    Path(session): Path<String>,
    body: Result<Json<SessionUpdate>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(update) = match body {
        Ok(body) => body,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    blocking_query(move || state.kernel.update_session(&session, update)).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PermissionsUpdate {
    mode: crate::builtin::guard::PermissionMode,
}

async fn set_permissions(
    State(state): State<AppState>,
    Path(session): Path<String>,
    body: Result<Json<PermissionsUpdate>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(update) = match body {
        Ok(body) => body,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    blocking_query(move || {
        state
            .kernel
            .set_permission_mode(&session, update.mode)
            .map(|mode| json!({ "mode": mode }))
    })
    .await
}

/// Most paths one `@file` query returns.
const MAX_FILE_RESULTS: usize = 100;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileQuery {
    #[serde(default)]
    q: String,
    limit: Option<usize>,
}

/// Workspace files that match `q`, best first, for `@file` completion.
async fn session_files(
    State(state): State<AppState>,
    Path(session): Path<String>,
    query: Result<Query<FileQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let limit = query
        .limit
        .unwrap_or(MAX_FILE_RESULTS)
        .clamp(1, MAX_FILE_RESULTS);
    blocking_query(move || {
        let workspace = state.kernel.session_workspace(&session)?;
        let files = crate::builtin::rules_skills::files(&workspace, &query.q, limit);
        Ok(json!({ "files": files }))
    })
    .await
}

/// Revokes one session approval. Returns the approvals left in force.
async fn revoke_session_rule(
    State(state): State<AppState>,
    Path((session, id)): Path<(String, String)>,
) -> Response {
    blocking_query(move || {
        let rules = state.kernel.revoke_session_rule(&session, &id)?;
        Ok(json!({ "session_rules": rules }))
    })
    .await
}

/// Puts back a session approval that was revoked. Returns the approvals in force.
async fn restore_session_rule(
    State(state): State<AppState>,
    Path((session, id)): Path<(String, String)>,
) -> Response {
    blocking_query(move || {
        let rules = state.kernel.restore_session_rule(&session, &id)?;
        Ok(json!({ "session_rules": rules }))
    })
    .await
}

/// Skills of the session's workspace, for `/` completion.
async fn session_skills(State(state): State<AppState>, Path(session): Path<String>) -> Response {
    blocking_query(move || {
        let workspace = state.kernel.session_workspace(&session)?;
        Ok(json!({ "skills": crate::builtin::rules_skills::skills(&workspace) }))
    })
    .await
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

async fn blocking_query<T: serde::Serialize + Send + 'static>(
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
    blocking_query(move || {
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
    blocking_query(move || {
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
    blocking_query(move || {
        state
            .kernel
            .rollback_undo_preflight(&SessionAddr { session, branch }, query)
    })
    .await
}

#[derive(Serialize)]
struct WebSnapshot {
    #[serde(flatten)]
    path: PathSnapshot,
    can_sign_out: bool,
}

async fn snapshot(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
    auth: Option<Extension<AuthSource>>,
) -> Response {
    let addr = SessionAddr { session, branch };
    if let Err(err) = state.kernel.restore_host_overlay(&addr) {
        return error(err);
    }
    if let Err(err) = state.kernel.refresh_workspace_plugins(&addr).await {
        return error(err);
    }
    match state.kernel.snapshot(&addr) {
        Ok(path) => (
            [(header::CACHE_CONTROL, "no-store")],
            Json(WebSnapshot {
                path,
                can_sign_out: auth.is_some_and(|Extension(source)| source.can_sign_out()),
            }),
        )
            .into_response(),
        Err(err) => error(err),
    }
}

async fn context_probe(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
    body: Bytes,
) -> Response {
    let query = if body.is_empty() {
        ContextProbeQuery::default()
    } else {
        match serde_json::from_slice::<ContextProbeQuery>(&body) {
            Ok(query) => query,
            Err(err) => {
                return error(KernelError::Invalid(format!(
                    "invalid probe request: {err}"
                )));
            }
        }
    };
    let Ok(_permit) = state.probe_slots.clone().try_acquire_owned() else {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::CACHE_CONTROL, "no-store")],
            Json(json!({
                "code": "rate_limit",
                "message": "too many concurrent context probes",
            })),
        )
            .into_response();
    };
    let addr = SessionAddr { session, branch };
    match state.kernel.probe_context(&addr, query).await {
        Ok(probe) => ([(header::CACHE_CONTROL, "no-store")], Json(probe)).into_response(),
        Err(err) => error(err),
    }
}

/// Asks the model backend to load one catalog model. A backend without a load control answers
/// `200` with `supported: false`, so a client can hide its warm action. A load request that the
/// backend refused or did not answer is `502` with `status: failed`.
/// Answers a side question about a branch as a stream of `BtwFrame` events. The answer is never
/// written. Closing the connection drops the model stream.
async fn btw(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
    body: Result<Json<BtwRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(request) = match body {
        Ok(body) => body,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let Ok(permit) = state.btw_slots.clone().try_acquire_owned() else {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::CACHE_CONTROL, "no-store")],
            Json(json!({
                "code": "rate_limit",
                "message": "too many concurrent side questions",
            })),
        )
            .into_response();
    };
    let addr = SessionAddr { session, branch };
    let kernel = state.kernel.clone();
    let prepared = tokio::task::spawn_blocking(move || kernel.prepare_btw(&addr, &request)).await;
    let call = match prepared {
        Ok(Ok(call)) => call,
        Ok(Err(err)) => return error(err),
        Err(err) => return error(KernelError::Io(std::io::Error::other(err))),
    };
    let anchor = call.anchor_node_id;
    let started = BtwFrame::Started {
        anchor_node_id: anchor,
        model: call.model.clone(),
    };
    let (frames, received) = tokio::sync::mpsc::unbounded_channel();
    let kernel = state.kernel.clone();
    let run: std::pin::Pin<Box<dyn std::future::Future<Output = BtwFrame> + Send>> =
        Box::pin(async move {
            let sink = move |delta: Delta| {
                let frame = match delta {
                    Delta::Text(delta) => BtwFrame::TokenDelta { delta },
                    Delta::Reasoning(delta) => BtwFrame::ReasoningDelta { delta },
                    Delta::Progress(_) => return,
                };
                let _ = frames.send(frame);
            };
            match kernel.run_btw(call, &sink).await {
                Ok(turn) => BtwFrame::Done {
                    anchor_node_id: anchor,
                    text: turn.text,
                    cached_tokens: turn.usage.cache_read,
                    output_tokens: turn.usage.output,
                },
                Err(err) => BtwFrame::Error {
                    code: err.code().to_owned(),
                    message: err.to_string(),
                },
            }
        });
    let stream = BtwStream {
        started: Some(started),
        received,
        run: Some(run),
        last: None,
        _permit: permit,
    };
    let body = futures_util::stream::unfold(stream, |mut stream| async move {
        let frame = stream.next().await?;
        let event = Event::default().data(serde_json::to_string(&frame).unwrap_or_default());
        Some((Ok::<Event, Infallible>(event), stream))
    });
    (
        [(header::CACHE_CONTROL, "no-store")],
        Sse::new(body).keep_alive(KeepAlive::default()),
    )
        .into_response()
}

/// Frames of one side question: `Started`, the deltas in order, then `Done` or `Error`.
struct BtwStream {
    started: Option<BtwFrame>,
    received: tokio::sync::mpsc::UnboundedReceiver<BtwFrame>,
    run: Option<std::pin::Pin<Box<dyn std::future::Future<Output = BtwFrame> + Send>>>,
    last: Option<BtwFrame>,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl BtwStream {
    async fn next(&mut self) -> Option<BtwFrame> {
        if let Some(frame) = self.started.take() {
            return Some(frame);
        }
        if let Some(run) = self.run.as_mut() {
            let last = tokio::select! {
                biased;
                Some(frame) = self.received.recv() => return Some(frame),
                last = run => last,
            };
            self.run = None;
            self.last = Some(last);
        }
        // The model call ended and dropped its sender, so the deltas left are all buffered.
        match self.received.try_recv() {
            Ok(frame) => Some(frame),
            Err(_) => self.last.take(),
        }
    }
}

/// Starts a review of the branch's workspace changes and answers at once. The review reports on
/// the branch's `/events` stream with `review_updated`. The body is empty or `{"focus"}`.
async fn start_review(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
    body: Bytes,
) -> Response {
    let request: ReviewRequest = if body.iter().all(u8::is_ascii_whitespace) {
        ReviewRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(request) => request,
            Err(err) => {
                return error(KernelError::Invalid(format!(
                    "invalid review request: {err}"
                )));
            }
        }
    };
    let addr = SessionAddr { session, branch };
    // A session read cold must see its plugins before its guards vote on review tools.
    let _ = state.kernel.refresh_workspace_plugins(&addr).await;
    blocking_query(move || state.kernel.start_review(&addr, request)).await
}

/// The latest review of the branch, as `{"review": ReviewView | null}`. A client that missed the
/// last `review_updated` event reads it here.
async fn review(
    State(state): State<AppState>,
    Path((session, branch)): Path<(String, String)>,
) -> Response {
    let addr = SessionAddr { session, branch };
    let kernel = state.kernel.clone();
    match tokio::task::spawn_blocking(move || kernel.review(&addr)).await {
        Ok(Ok(review)) => (
            [(header::CACHE_CONTROL, "no-store")],
            Json(json!({ "review": review })),
        )
            .into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
}

/// Cancels a running review. Its findings stay, and cancelling an ended review changes nothing.
async fn cancel_review(
    State(state): State<AppState>,
    Path((session, branch, review)): Path<(String, String, String)>,
) -> Response {
    let addr = SessionAddr { session, branch };
    blocking_query(move || state.kernel.cancel_review(&addr, &review)).await
}

/// Sets the status of one finding of the branch's review.
async fn update_review_finding(
    State(state): State<AppState>,
    Path((session, branch, finding)): Path<(String, String, String)>,
    body: Bytes,
) -> Response {
    let update: ReviewFindingUpdate = match serde_json::from_slice(&body) {
        Ok(update) => update,
        Err(err) => {
            return error(KernelError::Invalid(format!(
                "invalid finding update: {err}"
            )));
        }
    };
    let addr = SessionAddr { session, branch };
    blocking_query(move || state.kernel.set_review_finding(&addr, &finding, update.status)).await
}

/// Searches session titles and conversation text across sessions.
async fn search(
    State(state): State<AppState>,
    query: Result<Query<SearchQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    blocking_query(move || state.kernel.search(&query)).await
}

async fn warm_model(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let outcome = state.kernel.warm_model(&id).await;
    let status = if outcome.status == "failed" {
        StatusCode::BAD_GATEWAY
    } else {
        StatusCode::OK
    };
    (status, [(header::CACHE_CONTROL, "no-store")], Json(outcome)).into_response()
}

async fn list_models(State(state): State<AppState>) -> Response {
    let view = state.kernel.refresh_models().await;
    ([(header::CACHE_CONTROL, "no-store")], Json(view)).into_response()
}

async fn evict_model(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (outcome, view) = state.kernel.evict_model(&id).await;
    let status = if outcome.status == "failed" {
        StatusCode::BAD_GATEWAY
    } else {
        StatusCode::OK
    };
    let body = json!({
        "supported": outcome.supported,
        "status": outcome.status,
        "models": view.models,
        "wired_limit_bytes": view.wired_limit_bytes,
    });
    (status, [(header::CACHE_CONTROL, "no-store")], Json(body)).into_response()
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
    auth: Option<Extension<AuthSource>>,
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
    let lease = match auth {
        Some(Extension(AuthSource::Browser(lease))) => Some(lease),
        Some(Extension(AuthSource::Bearer)) | None => None,
    };
    let body =
        futures_util::stream::unfold((stream, lease), |(mut stream, mut lease)| async move {
            let next_event = async {
                let env = stream.next().await?;
                let mut event =
                    Event::default().data(serde_json::to_string(&env).unwrap_or_default());
                if let Some(seq) = env.seq {
                    event = event.id(seq.to_string());
                }
                Some(event)
            };
            let event = match lease.as_mut() {
                Some(lease) => lease.next(next_event).await?,
                None => next_event.await?,
            };
            Some((Ok::<Event, Infallible>(event), (stream, lease)))
        });
    Sse::new(body)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// The changes in a session's workspace against its base, for the changes view.
async fn session_diff(State(state): State<AppState>, Path(session): Path<String>) -> Response {
    blocking_query(move || state.kernel.session_diff(&session)).await
}

/// Atomically reverts one file or one hunk in a session's workspace and returns the updated diff.
async fn revert_session_diff(
    State(state): State<AppState>,
    Path(session): Path<String>,
    body: Bytes,
) -> Response {
    let request: RevertDiffRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => {
            return error(KernelError::Invalid(format!(
                "invalid revert request: {err}"
            )));
        }
    };
    match state.kernel.revert_session_diff(&session, request).await {
        Ok(result) => (
            StatusCode::OK,
            [(header::CACHE_CONTROL, "no-store")],
            Json(result),
        )
            .into_response(),
        Err(err) => error(err),
    }
}

/// Restores the single-slot in-memory snapshot captured before the last diff revert.
async fn undo_session_diff_revert(
    State(state): State<AppState>,
    Path(session): Path<String>,
    body: Bytes,
) -> Response {
    let request: UndoRevertRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => {
            return error(KernelError::Invalid(format!(
                "invalid undo revert request: {err}"
            )));
        }
    };
    match state
        .kernel
        .undo_session_diff_revert(&session, &request.undo_id)
        .await
    {
        Ok(result) => (
            StatusCode::OK,
            [(header::CACHE_CONTROL, "no-store")],
            Json(result),
        )
            .into_response(),
        Err(err) => error(err),
    }
}

/// The isolated workspace a session works in.
async fn session_worktree(State(state): State<AppState>, Path(session): Path<String>) -> Response {
    blocking_query(move || state.kernel.session_worktree(&session)).await
}

/// Removes the session's own isolated workspace.
async fn remove_session_worktree(
    State(state): State<AppState>,
    Path(session): Path<String>,
) -> Response {
    blocking_query(move || {
        state
            .kernel
            .remove_session_worktree(&session)
            .map(|()| json!({ "removed": true }))
    })
    .await
}

/// Stops one managed background job of `session` (idempotent).
async fn stop_session_job(
    State(state): State<AppState>,
    Path((session, job_id)): Path<(String, String)>,
) -> Response {
    match state.kernel.stop_job(&session, &job_id).await {
        Ok(job) => ([(header::CACHE_CONTROL, "no-store")], Json(job)).into_response(),
        Err(err) => error(err),
    }
}

/// Stops all live managed background jobs of `session` (idempotent).
async fn stop_all_session_jobs(
    State(state): State<AppState>,
    Path(session): Path<String>,
) -> Response {
    match state.kernel.stop_all_jobs(&session).await {
        Ok(jobs) => ([(header::CACHE_CONTROL, "no-store")], Json(json!({ "jobs": jobs })))
            .into_response(),
        Err(err) => error(err),
    }
}

/// Reads an optional `ApplyPatchRequest`. An empty body applies.
fn apply_request(body: &[u8]) -> Result<ApplyPatchRequest, Response> {
    if body.is_empty() {
        return Ok(ApplyPatchRequest::default());
    }
    serde_json::from_slice(body)
        .map_err(|err| error(KernelError::Invalid(format!("invalid apply request: {err}"))))
}

/// A patch that applied, or a dry run that would apply, is `200`. A refusal is `409` with the
/// conflicting files, and nothing was written.
fn apply_response(result: Result<ApplyPatchResult, KernelError>) -> Response {
    match result {
        Ok(result) => {
            let status = if result.applied
                || (result.dry_run && result.conflicts.is_empty() && result.message.is_empty()) {
                StatusCode::OK
            } else {
                StatusCode::CONFLICT
            };
            (status, [(header::CACHE_CONTROL, "no-store")], Json(result)).into_response()
        }
        Err(err) => error(err),
    }
}

/// Applies a member's patch to the team's shared workspace, or only checks it.
async fn apply_team_member_patch(
    State(state): State<AppState>,
    Path((team, session)): Path<(i64, String)>,
    body: Bytes,
) -> Response {
    let request = match apply_request(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    apply_response(
        state
            .kernel
            .apply_team_member_patch(team, &session, request.dry_run)
            .await,
    )
}

/// Applies a session's own worktree patch to the workspace it came from, or only checks it.
async fn apply_session_worktree(
    State(state): State<AppState>,
    Path(session): Path<String>,
    body: Bytes,
) -> Response {
    let request = match apply_request(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    apply_response(
        state
            .kernel
            .apply_session_worktree(&session, request.dry_run)
            .await,
    )
}

/// Exports a team member's workspace copy patch against its base as a unified diff.
async fn team_member_patch(
    State(state): State<AppState>,
    Path((team, session)): Path<(i64, String)>,
) -> Response {
    match tokio::task::spawn_blocking(move || state.kernel.export_team_member_patch(team, &session))
        .await
    {
        Ok(Ok(patch)) => (
            [
                (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            patch,
        )
            .into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
}

/// The read-only view of one team for its lead's page. It holds committed posts and states only.
async fn team_snapshot(State(state): State<AppState>, Path(team): Path<i64>) -> Response {
    match tokio::task::spawn_blocking(move || state.kernel.team_snapshot(team)).await {
        Ok(Ok(view)) => ([(header::CACHE_CONTROL, "no-store")], Json(view)).into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
}

/// The events of one team after `after`, or after `Last-Event-ID` on a reconnect. An event
/// names ids and states only, so a reader takes bodies from the snapshot. A revoked browser
/// session closes the stream.
async fn team_events(
    State(state): State<AppState>,
    Path(team): Path<i64>,
    Query(query): Query<EventsQuery>,
    headers: HeaderMap,
    auth: Option<Extension<AuthSource>>,
) -> Response {
    let resume = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let stream = match state
        .kernel
        .subscribe_team(team, resume.or(query.after).unwrap_or_default())
    {
        Ok(stream) => stream,
        Err(err) => return error(err),
    };
    let lease = match auth {
        Some(Extension(AuthSource::Browser(lease))) => Some(lease),
        Some(Extension(AuthSource::Bearer)) | None => None,
    };
    let body =
        futures_util::stream::unfold((stream, lease), |(mut stream, mut lease)| async move {
            let next_event = async {
                let event = stream.next().await?;
                Some(
                    Event::default()
                        .id(event.seq.to_string())
                        .data(serde_json::to_string(&event).unwrap_or_default()),
                )
            };
            let event = match lease.as_mut() {
                Some(lease) => lease.next(next_event).await?,
                None => next_event.await?,
            };
            Some((Ok::<Event, Infallible>(event), (stream, lease)))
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
