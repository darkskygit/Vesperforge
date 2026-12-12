//! Strict allowlisted static file serving for the web shell.

use std::path::{Path, PathBuf};
#[cfg(feature = "embed-web")]
use std::sync::OnceLock;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
#[cfg(feature = "embed-web")]
use sha2::{Digest, Sha256};

use super::AppState;

const INDEX_CSP: &str = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; frame-src 'self'; object-src 'none'; base-uri 'none'";

#[derive(Clone)]
pub(super) enum Source {
    Disabled,
    Directory(PathBuf),
    #[cfg(feature = "embed-web")]
    Embedded,
}

struct Asset {
    path: &'static str,
    mime: &'static str,
    #[cfg(feature = "embed-web")]
    bytes: &'static [u8],
    #[cfg(feature = "embed-web")]
    etag: OnceLock<HeaderValue>,
}

macro_rules! asset {
    ($name:ident, $path:literal, $mime:literal $(, $check:ident)?) => {
        static $name: Asset = Asset {
            path: $path,
            mime: $mime,
            #[cfg(feature = "embed-web")]
            bytes: {
                let bytes = include_bytes!(concat!(env!("VF_HARNESS_EMBED_WEB_DIR"), "/", $path));
                assert!(!bytes.is_empty(), concat!($path, " is empty"));
                $($check(bytes);)?
                bytes
            },
            #[cfg(feature = "embed-web")]
            etag: OnceLock::new(),
        };
    };
}

asset!(INDEX, "index.html", "text/html; charset=utf-8");
asset!(BOOT, "boot.js", "text/javascript; charset=utf-8");
asset!(
    THEME,
    "assets/recovery-theme.css",
    "text/css; charset=utf-8"
);
asset!(
    TOKENS,
    "assets/theme-tokens.json",
    "application/json; charset=utf-8"
);
asset!(WEB_JS, "pkg/vf_web.js", "text/javascript; charset=utf-8");
asset!(WASM, "pkg/vf_web_bg.wasm", "application/wasm", check_wasm);

#[cfg(feature = "embed-web")]
const fn check_wasm(bytes: &[u8]) {
    let header = b"\0asm\x01\0\0\0";
    assert!(bytes.len() >= header.len(), "truncated Wasm header");
    let mut i = 0;
    while i < header.len() {
        assert!(bytes[i] == header[i], "invalid Wasm header");
        i += 1;
    }
}

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/", get(index))
        .route("/index.html", get(index))
        .route("/boot.js", get(boot_js))
        .route("/assets/{name}", get(asset))
        .route("/pkg/{name}", get(pkg))
}

async fn index(State(state): State<AppState>, headers: HeaderMap) -> Response {
    serve_file(&state.web_assets, &INDEX, &headers).await
}

async fn boot_js(State(state): State<AppState>, headers: HeaderMap) -> Response {
    serve_file(&state.web_assets, &BOOT, &headers).await
}

async fn asset(
    State(state): State<AppState>,
    AxumPath(name): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    if !is_safe_name(&name) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let asset = match name.as_str() {
        "recovery-theme.css" => &THEME,
        "theme-tokens.json" => &TOKENS,
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    serve_file(&state.web_assets, asset, &headers).await
}

async fn pkg(
    State(state): State<AppState>,
    AxumPath(name): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    if !is_safe_name(&name) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let asset = match name.as_str() {
        "vf_web.js" => &WEB_JS,
        "vf_web_bg.wasm" => &WASM,
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    serve_file(&state.web_assets, asset, &headers).await
}

fn is_safe_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.contains('\0')
}

async fn serve_file(source: &Source, asset: &Asset, _request_headers: &HeaderMap) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(asset.mime));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    if asset.path == INDEX.path {
        headers.insert(
            header::CONTENT_SECURITY_POLICY,
            HeaderValue::from_static(INDEX_CSP),
        );
    }

    match source {
        Source::Disabled => StatusCode::NOT_FOUND.into_response(),
        Source::Directory(dir) => match read_file(dir, asset.path).await {
            Some(bytes) => (headers, bytes).into_response(),
            None => StatusCode::NOT_FOUND.into_response(),
        },
        #[cfg(feature = "embed-web")]
        Source::Embedded => {
            let etag = asset.etag.get_or_init(|| {
                HeaderValue::from_str(&format!("\"{:x}\"", Sha256::digest(asset.bytes)))
                    .expect("quoted SHA-256 is a valid header")
            });
            headers.insert(header::ETAG, etag.clone());
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            if matches_etag(_request_headers, etag) {
                return (StatusCode::NOT_MODIFIED, headers).into_response();
            }
            (headers, Bytes::from_static(asset.bytes)).into_response()
        }
    }
}

#[cfg(feature = "embed-web")]
fn matches_etag(headers: &HeaderMap, etag: &HeaderValue) -> bool {
    headers.get_all(header::IF_NONE_MATCH).iter().any(|value| {
        let value = value.as_bytes().trim_ascii();
        if value == b"*" {
            return true;
        }
        // A comma inside a quoted entity tag is part of that tag.
        let mut quoted = false;
        value
            .split(|byte| {
                if *byte == b'"' {
                    quoted = !quoted;
                }
                *byte == b',' && !quoted
            })
            .any(|tag| {
                let tag = tag.trim_ascii();
                tag.strip_prefix(b"W/").unwrap_or(tag) == etag.as_bytes()
            })
    })
}

async fn read_file(web_dir: &Path, rel: &str) -> Option<Bytes> {
    let canonical_web_dir = tokio::fs::canonicalize(web_dir).await.ok()?;
    let real = tokio::fs::canonicalize(canonical_web_dir.join(rel))
        .await
        .ok()?;
    if !real.starts_with(&canonical_web_dir) || !tokio::fs::metadata(&real).await.ok()?.is_file() {
        return None;
    }
    tokio::fs::read(real).await.ok().map(Bytes::from)
}
