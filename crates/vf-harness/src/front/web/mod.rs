//! Thin HTTP front end: POST commands, Server-Sent Events, blobs and the zero-Wasm recovery page.
//! It owns short-lived browser tickets. A listener without a token only accepts
//! loopback connections.

mod assets;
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
use axum::routing::{delete, get, patch, post, put};
use axum::{Extension, Router};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use vf_harness_proto::session::{FsDirEntry, FsDirsResponse};
use vf_harness_proto::events::{ActionResponse, BtwFrame, BtwRequest, KernelCommand};
use vf_harness_proto::rollback::{
    FileRollbackDiffRequest, FileRollbackPreflight, FileRollbackUndoPreflight,
};
use vf_harness_proto::review::{ReviewFindingUpdate, ReviewRequest};
use vf_harness_proto::search::SearchQuery;
use vf_harness_proto::tree::{ReceiptQuery, SessionAddr, TreeNavigatePlacement, TreeNavigateRequest};
use vf_harness_proto::workspace::{
    ApplyPatchRequest, ApplyPatchResult, RevertDiffRequest, UndoRevertRequest,
};

use self::session::{AuthSource, COOKIE_NAME, Sessions};
use crate::kernel::model::{ContextProbeQuery, Delta};
use crate::kernel::sessions::{SessionQuery, SessionUpdate};
use crate::kernel::{Cursor, HostInjection, KernelError, Secret, SessionKernel, plugin_tasks};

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
    default_workspace: Option<PathBuf>,
    service_mode: bool,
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
    router_with_options(
        kernel,
        web_dir,
        crate::kernel::home::default_workspace_dir().ok(),
        false,
    )
}

/// Builds the router with explicit web assets, fallback workspace and service-mode policy.
pub fn router_with_options(
    kernel: SessionKernel,
    web_dir: Option<PathBuf>,
    default_workspace: Option<PathBuf>,
    service_mode: bool,
) -> Router {
    router_with_assets(
        kernel,
        web_dir.map_or(assets::Source::Disabled, assets::Source::Directory),
        default_workspace,
        service_mode,
    )
}

/// Builds the CLI router. An explicit directory takes precedence over the embedded shell.
pub fn serve_router(
    kernel: SessionKernel,
    web_dir: Option<PathBuf>,
    default_workspace: Option<PathBuf>,
    service_mode: bool,
) -> Router {
    if web_dir.is_some() {
        return router_with_options(kernel, web_dir, default_workspace, service_mode);
    }
    #[cfg(feature = "embed-web")]
    let source = assets::Source::Embedded;
    #[cfg(not(feature = "embed-web"))]
    let source = assets::Source::Disabled;
    router_with_assets(kernel, source, default_workspace, service_mode)
}

fn router_with_assets(
    kernel: SessionKernel,
    web_assets: assets::Source,
    default_workspace: Option<PathBuf>,
    service_mode: bool,
) -> Router {
    let serve_assets = !matches!(web_assets, assets::Source::Disabled);
    let state = AppState {
        kernel,
        started: Instant::now(),
        web_assets,
        default_workspace,
        service_mode,
        recovery_nonces: Default::default(),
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
        .route("/v1/sessions/{session}/tree", get(session_tree))
        .route("/v1/sessions/{session}/tree/preview", get(tree_preview))
        .route("/v1/sessions/{session}/tree/navigate", post(navigate_tree))
        .route("/v1/sessions/{session}/nodes/{node}/label", put(label_node))
        .route("/v1/sessions/{session}/nodes/{node}/raw", get(node_raw_body))
        .route("/v1/sessions/{session}/turns/{turn_node_id}", get(session_turn_detail))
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
        .route("/v1/settings", get(settings).post(update_settings))
        .route("/v1/plugins/events", get(global_plugin_events))
        .route("/v1/plugins/{plugin}/view-state", get(global_plugin_view_state))
        .route("/v1/plugins/{plugin}/receipts", get(global_plugin_receipts))
        .route("/v1/plugins/{plugin}/ui-call", post(global_plugin_ui_call))
        .route("/v1/plugins/{plugin}/tasks", post(submit_plugin_task))
        .route("/v1/plugins/{plugin}/tasks/{task_id}/cancel", post(cancel_plugin_task))
        .route("/v1/plugins/{plugin}/reload", post(reload_global_plugin))
        .route("/v1/sessions/{session}/plugins/{plugin}/view-state", get(plugin_view_state))
        .route("/v1/sessions/{session}/plugins/{plugin}/receipts", get(plugin_view_receipts))
        .route("/v1/sessions/{session}/plugins/{plugin}/ui-call", post(plugin_ui_call))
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
            "/v1/sessions/{session}/branches/{branch}/turns/{turn_node_id}",
            get(turn_detail),
        )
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
        .route("/v1/fs/dirs", get(list_fs_dirs))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}/warm", post(warm_model))
        .route("/v1/models/{id}/evict", post(evict_model))
        .route("/v1/teams", post(create_team))
        .route("/v1/teams/{team}", get(team_snapshot))
        .route("/v1/teams/{team}/events", get(team_events))
        .route(
            "/v1/teams/{team}/members/{session}/retire",
            post(retire_team_member),
        )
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
            "rate_limit" | "queue_full" => StatusCode::TOO_MANY_REQUESTS,
            _ => StatusCode::CONFLICT,
        },
        KernelError::Unsupported(_) => StatusCode::NOT_IMPLEMENTED,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

#[derive(Deserialize)]
struct OpenBody {
    #[serde(default)]
    cwd: String,
    #[serde(default)]
    system_prompt: Option<String>,
    /// Opens the session in an isolated worktree of `cwd` instead of `cwd` itself.
    #[serde(default)]
    worktree: bool,
}

async fn open_session(State(state): State<AppState>, Json(body): Json<OpenBody>) -> Response {
    let raw = body.cwd.trim();
    let cwd = if raw.is_empty() || raw == "." {
        let current = (!state.service_mode)
            .then(|| std::env::current_dir().ok())
            .flatten()
            .filter(|dir| state.kernel.validate_workspace(dir).is_ok());
        match current {
            Some(dir) => dir,
            None => {
                let Some(default_ws) = state.default_workspace.clone() else {
                    return error(KernelError::Invalid(
                        "no default workspace is configured".to_owned(),
                    ));
                };
                if let Err(err) = std::fs::create_dir_all(&default_ws) {
                    return error(KernelError::Io(err));
                }
                default_ws
            }
        }
    } else {
        let expanded = match crate::kernel::home::expand_tilde(std::path::Path::new(raw)) {
            Ok(path) => path,
            Err(msg) => return error(KernelError::Invalid(msg)),
        };
        match std::path::absolute(expanded) {
            Ok(path) => path,
            Err(err) => return error(KernelError::Invalid(format!("invalid cwd: {err}"))),
        }
    };
    let host = HostInjection {
        caller_env: None,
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

/// Changes the title, the archive flag or the workspace directory of an empty session.
async fn update_session(
    State(state): State<AppState>,
    Path(session): Path<String>,
    body: Result<Json<SessionUpdate>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(update) = match body {
        Ok(body) => body,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let switched_cwd = update.cwd.is_some();
    let kernel = state.kernel.clone();
    let uid = session.clone();
    match tokio::task::spawn_blocking(move || kernel.update_session(&uid, update)).await {
        Ok(Ok(summary)) => {
            if switched_cwd {
                let _ = state
                    .kernel
                    .refresh_workspace_plugins(&SessionAddr {
                        session,
                        branch: "main".to_owned(),
                    })
                    .await;
            }
            Json(summary).into_response()
        }
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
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

async fn settings(State(state): State<AppState>, auth: Option<Extension<AuthSource>>) -> Response {
    let mut host = state.kernel.host_settings();
    host["service_mode"] = json!(state.service_mode);
    host["auth_enabled"] = json!(auth.is_some());
    host["can_sign_out"] = json!(auth.is_some_and(|Extension(source)| source.can_sign_out()));
    let (mcp_servers, mcp_config_path) = state.kernel.mcp_settings();
    match state.kernel.global_plugin_settings().await {
        Ok(global_plugins) => no_store(json!({"host": host, "global_plugins": global_plugins,
            "mcp_servers": mcp_servers, "mcp_config_path": mcp_config_path})),
        Err(err) => error(err),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SettingsUpdate {
    plugin_id: String,
    enabled: Option<bool>,
}

async fn update_settings(State(state): State<AppState>, Json(update): Json<SettingsUpdate>) -> Response {
    match state.kernel.configure_global_plugin(&update.plugin_id, update.enabled).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(err) => error(err),
    }
}

async fn reload_global_plugin(State(state): State<AppState>, Path(plugin): Path<String>,
    OriginalUri(uri): OriginalUri, headers: HeaderMap,
) -> Response {
    if (headers.contains_key(header::ORIGIN) || headers.contains_key("sec-fetch-site"))
        && !recovery::same_origin(&uri, &headers)
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    match state.kernel.configure_global_plugin(&plugin, None).await {
        Ok(()) => StatusCode::OK.into_response(),
        Err(err) => error(err),
    }
}

fn no_store(data: impl serde::Serialize) -> Response {
    ([(header::CACHE_CONTROL, "no-store")], Json(data)).into_response()
}

async fn global_plugin_view_state(State(state): State<AppState>, Path(plugin): Path<String>) -> Response {
    match state.kernel.global_plugin_view_state(&plugin).await {
        Ok(view) => no_store(view),
        Err(err) => error(err),
    }
}

async fn global_plugin_receipts(State(state): State<AppState>, Path(plugin): Path<String>,
    OriginalUri(uri): OriginalUri, Query(query): Query<ReceiptQuery>,
) -> Response {
    let session = url::form_urlencoded::parse(uri.query().unwrap_or_default().as_bytes())
        .find_map(|(key, value)| (key == "session").then_some(value));
    match state.kernel.global_plugin_receipts(&plugin, query, session.as_deref()).await {
        Ok(receipts) => no_store(receipts),
        Err(err) => error(err),
    }
}

async fn global_plugin_ui_call(State(state): State<AppState>, Path(plugin): Path<String>,
    Json(call): Json<crate::kernel::plugin_views::UiCall>,
) -> Response {
    plugin_ui_response(state.kernel.global_plugin_ui_call(plugin, call).await)
}

async fn submit_plugin_task(State(state): State<AppState>, Path(plugin): Path<String>, Json(call): Json<plugin_tasks::SubmitTask>) -> Response {
    plugin_ui_response(state.kernel.submit_plugin_task(&plugin, call).await)
}

async fn cancel_plugin_task(State(state): State<AppState>, Path((plugin, task)): Path<(String, String)>, Json(target): Json<plugin_tasks::CancelTask>) -> Response {
    plugin_ui_response(state.kernel.cancel_plugin_task(&plugin, &task, target.slot_id.as_deref()))
}

async fn plugin_view_state(State(state): State<AppState>, Path((session, plugin)): Path<(String, String)>) -> Response {
    match state.kernel.plugin_view_state(&session, &plugin).await {
        Ok(view) => ([(header::CACHE_CONTROL, "no-store")], Json(view)).into_response(),
        Err(err) => error(err),
    }
}

async fn plugin_ui_call(State(state): State<AppState>, Path((session, plugin)): Path<(String, String)>,
    Json(call): Json<crate::kernel::plugin_views::UiCall>,
) -> Response {
    plugin_ui_response(state.kernel.plugin_ui_call(session, plugin, call).await)
}

fn plugin_ui_response(result: Result<serde_json::Value, KernelError>) -> Response {
    match result {
        Ok(reply) => (match reply["code"].as_str() {
            Some("confirm_required") => StatusCode::CONFLICT,
            Some("backend_task_requires_run") => StatusCode::UNPROCESSABLE_ENTITY,
            _ => StatusCode::OK,
        }, Json(reply)).into_response(),
        Err(err) => error(err),
    }
}

async fn plugin_view_receipts(State(state): State<AppState>, Path((session, plugin)): Path<(String, String)>,
    Query(query): Query<ReceiptQuery>,
) -> Response {
    match state.kernel.plugin_view_receipts(&session, &plugin, query).await {
        Ok(receipts) => ([(header::CACHE_CONTROL, "no-store")], Json(receipts)).into_response(),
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
        Ok(mut path) => {
            path.can_sign_out = Some(auth.is_some_and(|Extension(source)| source.can_sign_out()));
            ([(header::CACHE_CONTROL, "no-store")], Json(path)).into_response()
        }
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
    state.kernel.ensure_dynamic_models().await;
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
    let shutdown = state.kernel.shutdown_token();
    let body = futures_util::stream::unfold((stream, shutdown), |(mut stream, shutdown)| async move {
        let frame = tokio::select! {
            biased;
            _ = shutdown.cancelled() => return None,
            frame = stream.next() => frame?,
        };
        let event = Event::default().data(serde_json::to_string(&frame).unwrap_or_default());
        Some((Ok::<Event, Infallible>(event), (stream, shutdown)))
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
    state.kernel.ensure_dynamic_models().await;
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FsDirsQuery {
    #[serde(default)]
    prefix: String,
    #[serde(default)]
    limit: Option<usize>,
}

/// Read-only directory completion for workspace selection. Never calls `stat`, `realpath` or
/// `read_dir` on regular child directories so listing `$HOME` on macOS triggers no folder privacy
/// prompts.
async fn list_fs_dirs(
    State(state): State<AppState>,
    query: Result<Query<FsDirsQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let limit = query.limit.unwrap_or(20).clamp(1, 50);
    let raw_prefix = if query.prefix.is_empty() {
        "~/"
    } else {
        query.prefix.as_str()
    };
    let home = crate::kernel::home::user_home();
    let expanded = if raw_prefix == "~" {
        let Some(home_dir) = &home else {
            return error(KernelError::Invalid(
                "HOME is not set to an absolute path".to_owned(),
            ));
        };
        home_dir.to_string_lossy().into_owned()
    } else if let Some(rest) = raw_prefix.strip_prefix("~/") {
        let Some(home_dir) = &home else {
            return error(KernelError::Invalid(
                "HOME is not set to an absolute path".to_owned(),
            ));
        };
        format!(
            "{}/{rest}",
            home_dir.to_string_lossy().trim_end_matches('/')
        )
    } else {
        raw_prefix.to_owned()
    };
    if !std::path::Path::new(&expanded).is_absolute() {
        return error(KernelError::Invalid(
            "prefix must be an absolute path".to_owned(),
        ));
    }
    let (parent_dir, name_prefix) = if expanded.ends_with('/') {
        (PathBuf::from(&expanded), String::new())
    } else if let Some((parent, name)) = expanded.rsplit_once('/') {
        let parent_dir = if parent.is_empty() {
            PathBuf::from("/")
        } else {
            PathBuf::from(parent)
        };
        (parent_dir, name.to_owned())
    } else {
        return error(KernelError::Invalid(
            "prefix must be an absolute path".to_owned(),
        ));
    };

    let kernel = state.kernel.clone();
    let result = tokio::task::spawn_blocking(move || -> FsDirsResponse {
        let Ok(parent_canon) = std::fs::canonicalize(&parent_dir) else {
            return FsDirsResponse {
                dirs: Vec::new(),
                has_more: false,
            };
        };
        let entries = match std::fs::read_dir(&parent_canon) {
            Ok(entries) => entries,
            Err(_) => {
                return FsDirsResponse {
                    dirs: Vec::new(),
                    has_more: false,
                };
            }
        };
        let home_canon = home
            .as_deref()
            .and_then(|dir| std::fs::canonicalize(dir).ok());
        let data_canon = kernel
            .data_dir()
            .ok()
            .map(|dir| std::fs::canonicalize(&dir).unwrap_or(dir));
        let vf_home_canon = kernel
            .vesperforge_home()
            .map(|dir| std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));
        let blocked_internal: Vec<PathBuf> = vf_home_canon
            .as_ref()
            .map(|vf_home| {
                ["state", "models", "cache", "logs"]
                    .into_iter()
                    .map(|reserved| {
                        let candidate = vf_home.join(reserved);
                        std::fs::canonicalize(&candidate).unwrap_or(candidate)
                    })
                    .collect()
            })
            .unwrap_or_default();

        let classify = |canon: &std::path::Path| -> Option<bool> {
            if let Some(data) = &data_canon
                && canon.starts_with(data)
            {
                return None;
            }
            if blocked_internal.iter().any(|blocked| canon.starts_with(blocked)) {
                return None;
            }
            let traversable_ancestor = canon.parent().is_none()
                || home_canon.as_deref() == Some(canon)
                || vf_home_canon.as_deref() == Some(canon)
                || data_canon
                    .as_deref()
                    .is_some_and(|data| data.starts_with(canon));
            Some(!traversable_ancestor)
        };

        let show_hidden = name_prefix.starts_with('.');
        let prefix_lower = name_prefix.to_ascii_lowercase();
        let mut dirs = Vec::new();
        for entry in entries {
            let Ok(entry) = entry else {
                continue;
            };
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if name.starts_with('.') && !show_hidden {
                continue;
            }
            if !name.to_ascii_lowercase().starts_with(&prefix_lower) {
                continue;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let canon = if file_type.is_dir() {
                parent_canon.join(&name)
            } else if file_type.is_symlink() {
                let path = entry.path();
                if !std::fs::metadata(&path).is_ok_and(|meta| meta.is_dir()) {
                    continue;
                }
                let Ok(target) = std::fs::canonicalize(&path) else {
                    continue;
                };
                target
            } else {
                continue;
            };
            let Some(selectable) = classify(&canon) else {
                continue;
            };
            let display = match &home_canon {
                Some(hc) => match canon.strip_prefix(hc) {
                    Ok(rel) if !rel.as_os_str().is_empty() => format!("~/{}", rel.display()),
                    Ok(_) => "~".to_owned(),
                    Err(_) => canon.to_string_lossy().into_owned(),
                },
                None => canon.to_string_lossy().into_owned(),
            };
            dirs.push(FsDirEntry {
                path: canon.to_string_lossy().into_owned(),
                display,
                selectable,
            });
        }
        dirs.sort_by(|a, b| {
            a.display
                .to_ascii_lowercase()
                .cmp(&b.display.to_ascii_lowercase())
                .then_with(|| a.display.cmp(&b.display))
        });
        let has_more = dirs.len() > limit;
        dirs.truncate(limit);
        FsDirsResponse { dirs, has_more }
    })
    .await;

    match result {
        Ok(resp) => ([(header::CACHE_CONTROL, "no-store")], Json(resp)).into_response(),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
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
    let mut body = json!({
        "supported": outcome.supported,
        "status": outcome.status,
        "models": view.models,
        "wired_limit_bytes": view.wired_limit_bytes,
        "reachable": view.reachable,
    });
    if let Some(err) = view.error {
        body["error"] = json!(err);
    }
    if let Some(dir) = view.models_dir {
        body["models_dir"] = json!(dir);
    }
    if let Some(endpoint) = view.endpoint {
        body["endpoint"] = json!(endpoint);
    }
    if let Some(config_path) = view.config_path {
        body["config_path"] = json!(config_path);
    }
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
    let shutdown = state.kernel.shutdown_token();
    let body = futures_util::stream::unfold(
        (stream, lease, shutdown),
        |(mut stream, mut lease, shutdown)| async move {
            let next_event = async {
                let env = stream.next().await?;
                let mut event =
                    Event::default().data(serde_json::to_string(&env).unwrap_or_default());
                if let Some(seq) = env.seq {
                    event = event.id(seq.to_string());
                }
                Some(event)
            };
            let event = tokio::select! {
                biased;
                _ = shutdown.cancelled() => return None,
                event = async {
                    match lease.as_mut() {
                        Some(lease) => lease.next(next_event).await,
                        None => next_event.await,
                    }
                } => event?,
            };
            Some((Ok::<Event, Infallible>(event), (stream, lease, shutdown)))
        },
    );
    Sse::new(body)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn global_plugin_events(
    State(state): State<AppState>,
    auth: Option<Extension<AuthSource>>,
) -> Response {
    let stream = state.kernel.subscribe_global_plugins();
    let lease = match auth {
        Some(Extension(AuthSource::Browser(lease))) => Some(lease),
        Some(Extension(AuthSource::Bearer)) | None => None,
    };
    let shutdown = state.kernel.shutdown_token();
    let body = futures_util::stream::unfold(
        (stream, lease, shutdown),
        |(mut stream, mut lease, shutdown)| async move {
            let next_event = async {
                let patch = stream.next().await?;
                Some(Event::default().data(serde_json::to_string(&*patch).unwrap_or_default()))
            };
            let event = tokio::select! {
                biased;
                _ = shutdown.cancelled() => return None,
                event = async {
                    match lease.as_mut() {
                        Some(lease) => lease.next(next_event).await,
                        None => next_event.await,
                    }
                } => event?,
            };
            Some((Ok::<Event, Infallible>(event), (stream, lease, shutdown)))
        },
    );
    Sse::new(body)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// The changes in a session's workspace against its base, for the changes view.
async fn session_diff(State(state): State<AppState>, Path(session): Path<String>) -> Response {
    blocking_query(move || state.kernel.session_diff(&session)).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionTreeQuery {
    #[serde(default)]
    branch: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

/// Full causal tree skeleton for a solo session. Rejects team sessions with 409 `member_session`.
async fn session_tree(
    State(state): State<AppState>,
    Path(session): Path<String>,
    query: Result<Query<SessionTreeQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let limit = query.limit.unwrap_or(500);
    let kernel = state.kernel.clone();
    match tokio::task::spawn_blocking(move || {
        kernel.session_tree(&session, query.branch.as_deref(), limit)
    })
    .await
    {
        Ok(Ok(tree)) => ([(header::CACHE_CONTROL, "no-store")], Json(tree)).into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TreePreviewQuery {
    target: i64,
    #[serde(default)]
    placement: TreeNavigatePlacement,
    #[serde(default)]
    branch: Option<String>,
}

/// Read-only preview for navigating to any target node in a solo session tree.
async fn tree_preview(
    State(state): State<AppState>,
    Path(session): Path<String>,
    query: Result<Query<TreePreviewQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let kernel = state.kernel.clone();
    match tokio::task::spawn_blocking(move || {
        kernel.tree_preview(
            &session,
            query.branch.as_deref(),
            query.target,
            query.placement,
        )
    })
    .await
    {
        Ok(Ok(preview)) => ([(header::CACHE_CONTROL, "no-store")], Json(preview)).into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TreeNavigateQuery {
    #[serde(default)]
    branch: Option<String>,
}

/// Navigates a solo session tree by rewinding in place or forking, with optional abandoned summary.
async fn navigate_tree(
    State(state): State<AppState>,
    Path(session): Path<String>,
    query: Result<Query<TreeNavigateQuery>, axum::extract::rejection::QueryRejection>,
    body: Result<Json<TreeNavigateRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let Json(req) = match body {
        Ok(body) => body,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    match state
        .kernel
        .navigate_tree(&session, query.branch.as_deref(), req)
        .await
    {
        Ok(result) => ([(header::CACHE_CONTROL, "no-store")], Json(result)).into_response(),
        Err(err) => error(err),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LabelNodeBody {
    #[serde(default)]
    label: Option<String>,
}

/// Sets or clears a bookmark label on a session node without modifying the immutable node row.
async fn label_node(
    State(state): State<AppState>,
    Path((session, node)): Path<(String, i64)>,
    body: Result<Json<LabelNodeBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(body) = match body {
        Ok(body) => body,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    blocking_query(move || state.kernel.label_node(&session, node, body.label.as_deref())).await
}

/// Streams the raw untruncated body of a node as `text/plain; charset=utf-8` without JSON wrapping.
async fn node_raw_body(
    State(state): State<AppState>,
    Path((session, node)): Path<(String, i64)>,
) -> Response {
    let kernel = state.kernel.clone();
    match tokio::task::spawn_blocking(move || kernel.node_raw_body(&session, node)).await {
        Ok(Ok(body)) => (
            [
                (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            body,
        )
            .into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TurnDetailQuery {
    #[serde(default)]
    tip: Option<i64>,
    #[serde(default)]
    branch: Option<String>,
}

/// On-demand full detail view for any turn in a session, walking upward from `tip` when provided.
async fn session_turn_detail(
    State(state): State<AppState>,
    Path((session, turn_node_id)): Path<(String, i64)>,
    query: Result<Query<TurnDetailQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let kernel = state.kernel.clone();
    match tokio::task::spawn_blocking(move || {
        kernel.session_turn_detail(
            &session,
            query.branch.as_deref(),
            turn_node_id,
            query.tip,
        )
    })
    .await
    {
        Ok(Ok(detail)) => ([(header::CACHE_CONTROL, "no-store")], Json(detail)).into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
}

/// On-demand full detail view for one turn on a branch, including historical file diffs.
async fn turn_detail(
    State(state): State<AppState>,
    Path((session, branch, turn_node_id)): Path<(String, String, i64)>,
    query: Result<Query<TurnDetailQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let Query(query) = match query {
        Ok(query) => query,
        Err(err) => return error(KernelError::Invalid(err.body_text())),
    };
    let addr = SessionAddr { session, branch };
    let kernel = state.kernel.clone();
    match tokio::task::spawn_blocking(move || kernel.turn_detail(&addr, turn_node_id, query.tip))
        .await
    {
        Ok(Ok(detail)) => ([(header::CACHE_CONTROL, "no-store")], Json(detail)).into_response(),
        Ok(Err(err)) => error(err),
        Err(err) => error(KernelError::Io(std::io::Error::other(err))),
    }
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

#[derive(Deserialize)]
struct CreateTeamBody {
    op: vf_harness_proto::tree::OpId,
    workspace: String,
    preset: vf_harness_proto::events::TeamPreset,
    brief: String,
    selection: Option<vf_harness_proto::models::ModelSelection>,
    session_uid: Option<String>,
    #[serde(default)]
    attachments: Vec<vf_harness_proto::events::ContentPart>,
}

async fn create_team(State(state): State<AppState>, Json(body): Json<CreateTeamBody>) -> Response {
    command(
        State(state),
        Json(KernelCommand::CreateTeam {
            op: body.op,
            workspace: body.workspace,
            preset: body.preset,
            brief: body.brief,
            selection: body.selection,
            session_uid: body.session_uid,
            attachments: body.attachments,
        }),
    )
    .await
}

async fn retire_team_member(
    State(state): State<AppState>,
    Path((team, session)): Path<(i64, String)>,
    body: Bytes,
) -> Response {
    #[derive(Default, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RetireRequest {
        #[serde(default)]
        apply_first: bool,
    }
    let request: RetireRequest = if body.is_empty() {
        RetireRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(request) => request,
            Err(err) => {
                return error(KernelError::Invalid(format!(
                    "invalid retire request: {err}"
                )));
            }
        }
    };
    match state
        .kernel
        .retire_team_member(team, &session, request.apply_first)
        .await
    {
        Ok(ack) => ([(header::CACHE_CONTROL, "no-store")], Json(ack)).into_response(),
        Err(err) => error(err),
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
    let shutdown = state.kernel.shutdown_token();
    let body = futures_util::stream::unfold(
        (stream, lease, shutdown),
        |(mut stream, mut lease, shutdown)| async move {
            let next_event = async {
                let event = stream.next().await?;
                let frame =
                    Event::default().data(serde_json::to_string(&event).unwrap_or_default());
                Some(if event.seq() == 0 {
                    frame
                } else {
                    frame.id(event.seq().to_string())
                })
            };
            let event = tokio::select! {
                biased;
                _ = shutdown.cancelled() => return None,
                event = async {
                    match lease.as_mut() {
                        Some(lease) => lease.next(next_event).await,
                        None => next_event.await,
                    }
                } => event?,
            };
            Some((Ok::<Event, Infallible>(event), (stream, lease, shutdown)))
        },
    );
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

#[derive(Deserialize)]
struct BlobQuery {
    max_edge: Option<u32>,
}

async fn get_blob(State(state): State<AppState>, Path(hash): Path<String>, Query(query): Query<BlobQuery>) -> Response {
    let blobs = state.kernel.blobs();
    let result = match query.max_edge {
        Some(edge) => match blobs.variant(&hash, edge) {
            Ok(Some(image)) => Ok(Some((image, "stored"))),
            Ok(None) => blobs.get(&hash).map(|image| image.map(|data| (data, "original"))),
            Err(err) => Err(err),
        },
        None => blobs.get(&hash).map(|image| image.map(|data| (data, "original"))),
    };
    match result {
        Ok(Some(((bytes, mime), variant))) => {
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
                        if query.max_edge.is_none() { "private, max-age=31536000, immutable" } else { "private, no-cache" }.to_owned(),
                    ),
                    (header::HeaderName::from_static("x-vf-blob-variant"), variant.to_owned()),
                ],
                bytes,
            )
                .into_response()
        }
        Ok(None) => error(KernelError::NotFound(format!("blob {hash}"))),
        Err(err) => error(err),
    }
}
