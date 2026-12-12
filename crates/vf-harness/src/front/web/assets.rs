//! Strict allowlisted static file serving for the Phase 0 web shell.

use std::path::Path;

use axum::Router;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;

use super::AppState;

const INDEX_CSP: &str = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; frame-src 'self'; object-src 'none'; base-uri 'none'";

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/", get(index))
        .route("/index.html", get(index))
        .route("/boot.js", get(boot_js))
        .route("/assets/{name}", get(asset))
        .route("/pkg/{name}", get(pkg))
}

async fn index(State(state): State<AppState>) -> Response {
    serve_file(
        state.web_dir.as_deref(),
        "index.html",
        "text/html; charset=utf-8",
        true,
    )
    .await
}

async fn boot_js(State(state): State<AppState>) -> Response {
    serve_file(
        state.web_dir.as_deref(),
        "boot.js",
        "text/javascript; charset=utf-8",
        false,
    )
    .await
}

async fn asset(State(state): State<AppState>, AxumPath(name): AxumPath<String>) -> Response {
    if !is_safe_name(&name) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let (rel, mime) = match name.as_str() {
        "recovery-theme.css" => ("assets/recovery-theme.css", "text/css; charset=utf-8"),
        "theme-tokens.json" => (
            "assets/theme-tokens.json",
            "application/json; charset=utf-8",
        ),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    serve_file(state.web_dir.as_deref(), rel, mime, false).await
}

async fn pkg(State(state): State<AppState>, AxumPath(name): AxumPath<String>) -> Response {
    if !is_safe_name(&name) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let (rel, mime) = match name.as_str() {
        "vf_web.js" => ("pkg/vf_web.js", "text/javascript; charset=utf-8"),
        "vf_web_bg.wasm" => ("pkg/vf_web_bg.wasm", "application/wasm"),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    serve_file(state.web_dir.as_deref(), rel, mime, false).await
}

fn is_safe_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.contains('\0')
}

async fn serve_file(
    web_dir: Option<&Path>,
    rel: &str,
    content_type: &'static str,
    with_csp: bool,
) -> Response {
    let Some(web_dir) = web_dir else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(canonical_web_dir) = tokio::fs::canonicalize(web_dir).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let candidate = canonical_web_dir.join(rel);
    let Ok(real) = tokio::fs::canonicalize(&candidate).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !real.starts_with(&canonical_web_dir) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let Ok(meta) = tokio::fs::metadata(&real).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !meta.is_file() {
        return StatusCode::NOT_FOUND.into_response();
    }
    let Ok(bytes) = tokio::fs::read(&real).await else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    if with_csp {
        headers.insert(
            header::CONTENT_SECURITY_POLICY,
            HeaderValue::from_static(INDEX_CSP),
        );
    }
    (headers, bytes).into_response()
}
