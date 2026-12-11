//! Static `/recovery` page. Plain HTML and CSS, no script and no Wasm, so it works when every
//! plugin and the app shell are broken.

use std::collections::VecDeque;
use std::sync::PoisonError;
use std::time::{Duration, Instant};

use axum::extract::{Form, OriginalUri, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{Html, IntoResponse, Response};

use serde::Deserialize;
use vf_harness_proto::layout::StageLayoutRef;

use super::{AppState, error};

const NONCE_TTL: Duration = Duration::from_secs(600);
const MAX_NONCES: usize = 1024;

#[derive(Default)]
pub(super) struct Nonces(VecDeque<(String, Instant)>);

impl Nonces {
    fn issue(&mut self, now: Instant) -> String {
        while self.0.front().is_some_and(|(_, issued)| {
            self.0.len() >= MAX_NONCES || now.duration_since(*issued) >= NONCE_TTL
        }) {
            self.0.pop_front();
        }
        let nonce = uuid::Uuid::new_v4().simple().to_string();
        self.0.push_back((nonce.clone(), now));
        nonce
    }

    fn consume(&mut self, nonce: &str, now: Instant) -> bool {
        let Some(index) = self.0.iter().position(|(id, _)| id == nonce) else {
            return false;
        };
        self.0
            .remove(index)
            .is_some_and(|(_, issued)| now.duration_since(issued) < NONCE_TTL)
    }
}

const THEME: &str = include_str!("../../../assets/recovery-theme.css");

const STYLE: &str = r#"
body { margin: 0; background: var(--background); color: var(--foreground); font: var(--text-base)/1.5 var(--font-sans); }
.bar { height: var(--ring0-bar-height); display: flex; align-items: center; gap: 16px; padding: 0 12px;
       background: var(--ring0-bar); color: var(--ring0-bar-foreground); border-bottom: 1px solid var(--ring0-bar-border); }
.bar .title { flex: 1; font-weight: 600; }
.bar a { color: var(--ring0-bar-foreground); }
main { max-width: 880px; margin: 0 auto; padding: 24px; }
h1 { font-size: 20px; font-weight: 600; margin: 0 0 4px; }
.muted { color: var(--muted-foreground); }
section { background: var(--card); color: var(--card-foreground); border: 1px solid var(--border);
          border-radius: calc(var(--radius) + 2px); padding: 16px; margin-top: 16px; }
section h2 { font-size: 16px; font-weight: 600; margin: 0 0 8px; }
.row { display: flex; gap: 16px; }
.row .label { width: 120px; color: var(--muted-foreground); }
.ok { color: var(--status-success); }
.err { color: var(--status-error); }
button { font: inherit; padding: 6px 12px; border-radius: var(--radius); border: 1px solid var(--primary);
         background: var(--primary); color: var(--primary-foreground); cursor: pointer; }
a:focus-visible, button:focus-visible { outline: 2px solid var(--ring); outline-offset: 2px; }
"#;

fn uptime(secs: u64) -> String {
    let (h, m) = (secs / 3600, (secs % 3600) / 60);
    if h > 0 {
        format!("{h} h {m} m")
    } else {
        format!("{m} m {} s", secs % 60)
    }
}

pub(super) async fn page(State(state): State<AppState>) -> Response {
    let version = env!("CARGO_PKG_VERSION");
    let up = uptime(state.started.elapsed().as_secs());
    let database = match state.kernel.health() {
        Ok(h) => format!(
            r#"<span class="ok">ok</span> <span class="muted">{} journal, {} sessions, {} running turns</span>"#,
            h.journal_mode, h.sessions, h.active_runs
        ),
        Err(err) => format!(
            r#"<span class="err">error</span> <span class="muted">{}</span>"#,
            escape(&err.to_string())
        ),
    };
    let layouts = stage_layouts(&state);
    let html = Html(format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Harness recovery</title>
<link rel="stylesheet" href="/recovery/theme.css">
<style>{STYLE}</style>
</head>
<body>
<div class="bar"><span class="title">Harness recovery</span><a href="/">Open app</a><a href="/?safe=1">Safe app</a></div>
<main>
<h1>Recovery</h1>
<p class="muted">Core is running. Plugins are not loaded on this page.</p>
<section>
<h2>Status</h2>
<div class="row"><span class="label">Core</span><span><span class="ok">running</span> <span class="muted">v{version}, uptime {up}</span></span></div>
<div class="row"><span class="label">Database</span><span>{database}</span></div>
<div class="row"><span class="label">Plugins</span><span class="muted">No plugins installed. Nothing to recover.</span></div>
</section>
<section>
<h2>Safe mode</h2>
<p>Open the app with every plugin UI contribution ignored.</p>
<form method="get" action="/"><input type="hidden" name="safe" value="1"><button type="submit">Open in safe mode</button></form>
</section>
{layouts}
<section>
<h2>Diagnostics</h2>
<form method="get" action="/recovery/diagnostics"><button type="submit">Download diagnostics</button></form>
</section>
</main>
</body>
</html>
"#
    ));
    ([(header::CACHE_CONTROL, "no-store")], html).into_response()
}

fn layout_form(row_id: &str, nonce: &str, title: &str) -> String {
    format!(
        r#"<form method="post" action="/recovery/stage-layout/reset"><input type="hidden" name="row_id" value="{row_id}"><input type="hidden" name="nonce" value="{nonce}"><button type="submit">{title}</button></form>"#
    )
}

fn stage_layouts(state: &AppState) -> String {
    let content = match state.kernel.saved_stage_layouts() {
        Ok(rows) if rows.is_empty() => "<p>No saved stage layouts.</p>".to_owned(),
        Ok(rows) => {
            let nonce = state
                .recovery_nonces
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .issue(Instant::now());
            let mut content = String::new();
            for row in rows {
                let plugin = match &row.layout {
                    StageLayoutRef::Builtin { .. } => String::new(),
                    StageLayoutRef::Plugin { plugin_id, .. } => {
                        format!("<span>{}</span>", escape(plugin_id))
                    }
                };
                content.push_str(&format!(
                    r#"<div class="row"><span>{}</span><span>{}</span>{plugin}{}</div>"#,
                    escape(&row.workspace_root),
                    escape(&row.title),
                    layout_form(&row.id.to_string(), &nonce, "Reset")
                ));
            }
            content.push_str(&layout_form("all", &nonce, "Reset all"));
            content
        }
        Err(err) => format!(r#"<p class="err">{}</p>"#, escape(&err.to_string())),
    };
    format!("<section><h2>Stage layouts</h2>{content}</section>")
}

#[derive(Deserialize)]
pub(super) struct ResetForm {
    row_id: String,
    nonce: String,
}

fn same_origin(uri: &Uri, headers: &HeaderMap) -> bool {
    if let Some(site) = headers.get("sec-fetch-site") {
        return site.as_bytes() == b"same-origin";
    }
    let authority = uri
        .authority()
        .map(|authority| authority.as_str())
        .or_else(|| {
            headers
                .get(header::HOST)
                .and_then(|host| host.to_str().ok())
        });
    let (Some(authority), Some(origin)) = (authority, headers.get(header::ORIGIN)) else {
        return false;
    };
    let expected = format!("{}://{authority}", uri.scheme_str().unwrap_or("http"));
    origin.as_bytes() == expected.as_bytes()
}

pub(super) async fn reset_layout(
    State(state): State<AppState>,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
    form: Result<Form<ResetForm>, axum::extract::rejection::FormRejection>,
) -> Response {
    let forbidden = || StatusCode::FORBIDDEN.into_response();
    let Ok(Form(form)) = form else {
        return forbidden();
    };
    if !same_origin(&uri, &headers)
        || !state
            .recovery_nonces
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .consume(&form.nonce, Instant::now())
    {
        return forbidden();
    }
    let id = if form.row_id == "all" {
        None
    } else {
        let Ok(id) = form.row_id.parse::<i64>() else {
            return forbidden();
        };
        if id <= 0 {
            return forbidden();
        }
        Some(id)
    };
    match state.kernel.reset_stage_layouts(id) {
        Ok(()) => (StatusCode::SEE_OTHER, [(header::LOCATION, "/recovery")]).into_response(),
        Err(err) => error(err),
    }
}

pub(super) async fn theme() -> Response {
    ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], THEME).into_response()
}

pub(super) async fn diagnostics(State(state): State<AppState>) -> Response {
    let health = match state.kernel.health() {
        Ok(h) => format!(
            "journal_mode={}\nsessions={}\nactive_runs={}\n",
            h.journal_mode, h.sessions, h.active_runs
        ),
        Err(err) => format!("database_error={err}\n"),
    };
    let body = format!(
        "version={}\nuptime_s={}\nowner={}\n{health}",
        env!("CARGO_PKG_VERSION"),
        state.started.elapsed().as_secs(),
        state.kernel.owner()
    );
    (
        [
            (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"harness-diagnostics.txt\"",
            ),
        ],
        body,
    )
        .into_response()
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::{MAX_NONCES, NONCE_TTL, Nonces};
    use std::time::{Duration, Instant};

    #[test]
    fn nonce_expires_after_ten_minutes_and_can_only_be_consumed_once() {
        let start = Instant::now();
        let mut nonces = Nonces::default();
        let valid = nonces.issue(start);
        let expired = nonces.issue(start);
        assert!(nonces.consume(&valid, start + NONCE_TTL - Duration::from_secs(1)));
        assert!(!nonces.consume(&valid, start + NONCE_TTL - Duration::from_secs(1)));
        assert!(!nonces.consume(&expired, start + NONCE_TTL));
    }

    #[test]
    fn nonce_capacity_evicts_the_first_issued_entry() {
        let now = Instant::now();
        let mut nonces = Nonces::default();
        let first = nonces.issue(now);
        for _ in 0..MAX_NONCES - 1 {
            nonces.issue(now);
        }
        let last = nonces.issue(now);
        assert_eq!(nonces.0.len(), MAX_NONCES);
        assert!(!nonces.consume(&first, now));
        assert!(nonces.consume(&last, now));
    }
}
