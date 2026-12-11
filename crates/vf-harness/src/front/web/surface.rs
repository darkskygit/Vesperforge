//! Serve a separately authenticated asset tree to an opaque-origin plugin frame.

use axum::extract::{Extension, OriginalUri, Path, Query, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::{Router, routing::get};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{AccessToken, AppState, constant_time_eq, error};
use crate::kernel::KernelError;

pub(super) const ASSET_ROUTE: &str = "/surfaces/{session}/{ticket}/{id}/{*path}";

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/plugins/{id}/surfaces/{*path}", get(entry))
        .route(ASSET_ROUTE, get(asset))
}

#[derive(Deserialize)]
struct SurfaceQuery {
    session: Option<String>,
}

fn valid_scope(session: &str, id: &str) -> bool {
    uuid::Uuid::parse_str(session).is_ok_and(|uid| uid.to_string() == session)
        && !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
        && !matches!(id, "." | "..")
}

fn ticket(token: Option<&AccessToken>, session: &str, id: &str) -> String {
    let Some(token) = token else {
        return "local".to_owned();
    };
    let mut hash = Sha256::new();
    hash.update(b"vf-harness surface ticket\0");
    hash.update(token.surface_key);
    hash.update(session);
    hash.update(b"\0");
    hash.update(id);
    format!("{:x}", hash.finalize())
}

fn prefix(session: &str, ticket: &str, id: &str) -> String {
    format!("/surfaces/{session}/{ticket}/{id}/")
}

fn encode_path(path: &str) -> String {
    let mut encoded = String::new();
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || b"-_.~/".contains(&byte) {
            encoded.push(char::from(byte));
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

async fn entry(
    State(state): State<AppState>,
    token: Option<Extension<AccessToken>>,
    Path((id, path)): Path<(String, String)>,
    Query(query): Query<SurfaceQuery>,
) -> Response {
    let Some(session) = query.session.filter(|session| valid_scope(session, &id)) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let scope = ticket(token.as_deref(), &session, &id);
    let location = format!("{}{}", prefix(&session, &scope, &id), encode_path(&path));
    match read(state, session, id, path).await {
        Ok(_) => (
            StatusCode::FOUND,
            [
                (header::LOCATION, location.as_str()),
                (header::CACHE_CONTROL, "no-store"),
                (header::REFERRER_POLICY, "no-referrer"),
            ],
        )
            .into_response(),
        Err(err) => error(err),
    }
}

fn origin(uri: &Uri, headers: &HeaderMap) -> Option<String> {
    let authority = uri
        .authority()
        .map(|value| value.as_str())
        .or_else(|| headers.get(header::HOST)?.to_str().ok())?;
    if !authority
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || b".-:[]".contains(&byte))
    {
        return None;
    }
    let authority = authority.parse::<axum::http::uri::Authority>().ok()?;
    let scheme = uri
        .scheme_str()
        .or_else(|| headers.get("x-forwarded-proto")?.to_str().ok())
        .unwrap_or("http");
    matches!(scheme, "http" | "https").then(|| format!("{scheme}://{authority}"))
}

fn policy(uri: &Uri, headers: &HeaderMap, scope: &str) -> String {
    let source =
        origin(uri, headers).map_or_else(String::new, |origin| format!(" {origin}{scope}"));
    format!(
        "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline' blob:{source}; style-src 'unsafe-inline' blob:{source}; img-src data: blob:{source}; font-src data: blob:{source}; base-uri 'none'; form-action 'none';"
    )
}

async fn asset(
    State(state): State<AppState>,
    token: Option<Extension<AccessToken>>,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
    Path((session, scope, id, path)): Path<(String, String, String, String)>,
) -> Response {
    if !valid_scope(&session, &id)
        || !constant_time_eq(
            ticket(token.as_deref(), &session, &id).as_bytes(),
            scope.as_bytes(),
        )
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let csp = policy(&uri, &headers, &prefix(&session, &scope, &id));
    match read(state, session, id, path).await {
        Ok((bytes, mime)) => (
            [
                (header::CONTENT_TYPE, mime),
                (header::CONTENT_SECURITY_POLICY, csp.as_str()),
                (header::ACCESS_CONTROL_ALLOW_ORIGIN, "*"),
                (header::REFERRER_POLICY, "no-referrer"),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            bytes,
        )
            .into_response(),
        Err(err) => error(err),
    }
}

async fn read(
    state: AppState,
    session: String,
    id: String,
    path: String,
) -> Result<(Vec<u8>, &'static str), KernelError> {
    tokio::task::spawn_blocking(move || state.kernel.plugin_surface(&session, &id, &path))
        .await
        .map_err(|err| KernelError::Io(std::io::Error::other(err)))?
}
