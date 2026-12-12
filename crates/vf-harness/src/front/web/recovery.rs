//! Static `/recovery` page. Plain HTML and CSS, no script and no Wasm, so it works when every
//! plugin and the app shell are broken.

use std::collections::VecDeque;
use std::sync::PoisonError;
use std::time::{Duration, Instant};

use axum::Extension;
use axum::extract::{Form, OriginalUri, Query, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{Html, IntoResponse, Response};

use serde::Deserialize;
use serde_json::Value;
use vf_harness_proto::layout::StageLayoutRef;

use super::session::{AuthSource, Identity, Sessions};
use super::{AppState, auth_status, cookie_redirect, error};

const NONCE_TTL: Duration = Duration::from_secs(600);
const MAX_NONCES: usize = 1024;

#[derive(Clone, Copy, Eq, PartialEq)]
enum Purpose {
    Layout,
    Plugins,
    Sessions(Identity),
}

struct Nonce {
    value: String,
    issued: Instant,
    purpose: Purpose,
}

#[derive(Default)]
pub(super) struct Nonces(VecDeque<Nonce>);

impl Nonces {
    fn issue(&mut self, purpose: Purpose, now: Instant) -> String {
        while self.0.front().is_some_and(|entry| {
            self.0.len() >= MAX_NONCES || now.duration_since(entry.issued) >= NONCE_TTL
        }) {
            self.0.pop_front();
        }
        let value = uuid::Uuid::new_v4().simple().to_string();
        self.0.push_back(Nonce {
            value: value.clone(),
            issued: now,
            purpose,
        });
        value
    }

    fn consume(&mut self, value: &str, purpose: Purpose, now: Instant) -> bool {
        let Some(index) = self
            .0
            .iter()
            .position(|entry| entry.value == value && entry.purpose == purpose)
        else {
            return false;
        };
        self.0
            .remove(index)
            .is_some_and(|entry| now.duration_since(entry.issued) < NONCE_TTL)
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
section li code { overflow-wrap: anywhere; }
.breaker-log { margin: 0; overflow-x: auto; }
.breaker-log code { font-family: var(--font-mono); }
.row { display: flex; gap: 16px; }
.row .label { width: 120px; color: var(--muted-foreground); }
.ok { color: var(--status-success); }
.err { color: var(--status-error); }
button { font: inherit; padding: 6px 12px; border-radius: var(--radius); border: 1px solid var(--primary);
         background: var(--primary); color: var(--primary-foreground); cursor: pointer; }
a:focus-visible, button:focus-visible, .breaker-log:focus-visible { outline: 2px solid var(--ring); outline-offset: 2px; }
"#;

fn uptime(secs: u64) -> String {
    let (h, m) = (secs / 3600, (secs % 3600) / 60);
    if h > 0 {
        format!("{h} h {m} m")
    } else {
        format!("{m} m {} s", secs % 60)
    }
}

#[derive(Default, Deserialize)]
pub(super) struct Target {
    session: Option<String>,
    branch: Option<String>,
}

impl Target {
    fn fields(&self) -> impl Iterator<Item = (&'static str, &str)> {
        [
            ("session", self.session.as_deref()),
            ("branch", self.branch.as_deref()),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((key, value?)))
    }

    fn url(&self, path: &str) -> String {
        let mut url = path.to_owned();
        for (key, value) in self.fields() {
            url.push(if url.contains('?') { '&' } else { '?' });
            url.push_str(key);
            url.push('=');
            for byte in value.bytes() {
                if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
                    url.push(char::from(byte));
                } else {
                    url.push_str(&format!("%{byte:02X}"));
                }
            }
        }
        url
    }

    fn inputs(&self) -> String {
        self.fields()
            .map(|(key, value)| {
                format!(
                    r#"<input type="hidden" name="{key}" value="{}">"#,
                    escape(value)
                )
            })
            .collect()
    }
}

fn issue_nonce(state: &AppState, purpose: Purpose) -> String {
    state
        .recovery_nonces
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .issue(purpose, Instant::now())
}

fn valid_form(
    nonces: &std::sync::Mutex<Nonces>,
    uri: &Uri,
    headers: &HeaderMap,
    nonce: &str,
    purpose: Purpose,
    now: Instant,
) -> bool {
    same_origin(uri, headers)
        && nonces
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .consume(nonce, purpose, now)
}

fn browser_sessions(state: &AppState, auth: Option<Extension<AuthSource>>) -> String {
    let Some(Extension(source)) = auth else {
        return String::new();
    };
    let sign_out = if matches!(source, AuthSource::Browser(_)) {
        r#"<form method="post" action="/auth/logout"><button type="submit">Sign out</button></form>"#
    } else {
        ""
    };
    let nonce = issue_nonce(state, Purpose::Sessions(source.identity()));
    format!(
        r#"<section>
<h2>Browser sessions</h2>
{sign_out}
<p>Revoke all sessions to make every browser sign in again. Workspaces and conversations are kept.</p>
<form method="post" action="/recovery/sessions/revoke-all"><input type="hidden" name="nonce" value="{nonce}"><button type="submit">Revoke all sessions</button></form>
</section>"#
    )
}

pub(super) async fn page(
    State(state): State<AppState>,
    Query(target): Query<Target>,
    auth: Option<Extension<AuthSource>>,
) -> Response {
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
    let sessions = browser_sessions(&state, auth);
    let layouts = stage_layouts(&state, &target);
    let (projects, breaker_log) = project_plugin_sections(&state, &target);
    let open_app = escape(&target.url("/"));
    let safe_app = escape(&target.url("/?safe=1"));
    let session_inputs = target.inputs();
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
<div class="bar"><span class="title">Harness recovery</span><a href="{open_app}">Open app</a><a href="{safe_app}">Safe app</a></div>
<main>
<h1>Recovery</h1>
<p class="muted">Core is running. Plugins are not loaded on this page.</p>
<section>
<h2>Status</h2>
<div class="row"><span class="label">Core</span><span><span class="ok">running</span> <span class="muted">v{version}, uptime {up}</span></span></div>
<div class="row"><span class="label">Database</span><span>{database}</span></div>
</section>
{sessions}
{projects}
{breaker_log}
<section>
<h2>Safe mode</h2>
<p>Open the app with every plugin UI contribution ignored.</p>
<form method="get" action="/"><input type="hidden" name="safe" value="1">{session_inputs}<button type="submit">Open in safe mode</button></form>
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

fn project_plugin_sections(state: &AppState, target: &Target) -> (String, String) {
    let address = state
        .kernel
        .recovery_address(target.session.as_deref(), target.branch.as_deref());
    let breaker_log = match &address {
        Ok(Some(addr)) => match state.kernel.recovery_theme_log(addr) {
            Ok(entries) => render_breaker_log(&entries),
            Err(_) => r#"<section><h2>Breaker log</h2><p class="err">Theme diagnostic history could not be read.</p></section>"#.to_owned(),
        },
        _ => String::new(),
    };
    let content = (|| {
        let Some(addr) = address? else {
            return Ok("<p>No project plugins installed.</p>".to_owned());
        };
        let entries = state.kernel.recovery_plugins(&addr)?;
        if entries.is_empty() {
            return Ok("<p>No project plugins installed.</p>".to_owned());
        }
        let mut content = String::from("<ul>");
        for entry in entries {
            content.push_str(&project_plugin(&entry));
        }
        let target = Target { session: Some(addr.session), branch: target.branch.clone() };
        let action = escape(&target.url("/recovery/plugins/disable-all"));
        let nonce = issue_nonce(state, Purpose::Plugins);
        content.push_str(&format!(r#"</ul><form method="post" action="{action}"><input type="hidden" name="nonce" value="{nonce}"><button type="submit">Disable all project plugins</button></form>"#));
        Ok::<_, crate::kernel::KernelError>(content)
    })().unwrap_or_else(|err| format!(r#"<p class="err">{}</p>"#, escape(&err.to_string())));
    (
        format!("<section><h2>Project plugins</h2>{content}</section>"),
        breaker_log,
    )
}

fn project_plugin(entry: &Value) -> String {
    let id = escape(entry["plugin_id"].as_str().unwrap_or_default());
    let diagnostic = &entry["diagnostic"];
    let status = if !diagnostic.is_null() {
        format!(
            "{} {}",
            escape(diagnostic["pointer"].as_str().unwrap_or_default()),
            escape(diagnostic["message"].as_str().unwrap_or_default())
        )
    } else if entry["disabled"].as_bool() == Some(true) {
        "Disabled for this session".to_owned()
    } else if entry["needs_trust"].as_bool() == Some(true) {
        "Awaiting trust".to_owned()
    } else {
        "Available".to_owned()
    };
    let theme_diagnostics: String = entry["theme_diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|diagnostic| {
            let code = escape(diagnostic["code"].as_str()?);
            let token = escape(diagnostic["token"].as_str()?);
            let theme = escape(diagnostic["theme"].as_str()?);
            Some(format!(
                "<li>{code} for <code>{token}</code> in the {theme} theme</li>"
            ))
        })
        .collect();
    let mut row = format!(r#"<li>{id} <span class="muted">{status}</span>"#);
    if !theme_diagnostics.is_empty() {
        row.push_str(&format!(r#"<ul class="muted">{theme_diagnostics}</ul>"#));
    }
    row.push_str("</li>");
    row
}

fn render_breaker_log(entries: &[Value]) -> String {
    let rows: String = entries
        .iter()
        .filter_map(|entry| {
            let time = escape(entry["time"].as_str()?);
            let plugin_id = escape(entry["plugin_id"].as_str()?);
            let hash: String = entry["content_hash"].as_str()?.chars().take(8).collect();
            let hash = escape(&hash);
            let code = escape(entry["code"].as_str()?);
            let token = escape(entry["token"].as_str()?);
            let theme = escape(entry["theme"].as_str()?);
            Some(format!(
                "{time}  {plugin_id}  {hash}  theme self check (informational)  {code}  {token}  {theme}\n"
            ))
        })
        .collect();
    if rows.is_empty() {
        return String::new();
    }
    format!(
        r#"<section aria-labelledby="breaker-log-title"><h2 id="breaker-log-title">Breaker log</h2><pre class="breaker-log" tabindex="0" aria-labelledby="breaker-log-title"><code>{rows}</code></pre></section>"#
    )
}

fn layout_form(target: &Target, row_id: &str, nonce: &str, title: &str) -> String {
    let action = escape(&target.url("/recovery/stage-layout/reset"));
    format!(
        r#"<form method="post" action="{action}"><input type="hidden" name="row_id" value="{row_id}"><input type="hidden" name="nonce" value="{nonce}"><button type="submit">{title}</button></form>"#
    )
}

fn stage_layouts(state: &AppState, target: &Target) -> String {
    let content = match state.kernel.saved_stage_layouts() {
        Ok(rows) if rows.is_empty() => "<p>No saved stage layouts.</p>".to_owned(),
        Ok(rows) => {
            let nonce = issue_nonce(state, Purpose::Layout);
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
                    layout_form(target, &row.id.to_string(), &nonce, "Reset")
                ));
            }
            content.push_str(&layout_form(target, "all", &nonce, "Reset all"));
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

pub(super) fn same_origin(uri: &Uri, headers: &HeaderMap) -> bool {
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
    Query(target): Query<Target>,
    headers: HeaderMap,
    form: Result<Form<ResetForm>, axum::extract::rejection::FormRejection>,
) -> Response {
    let forbidden = || StatusCode::FORBIDDEN.into_response();
    let Ok(Form(form)) = form else {
        return forbidden();
    };
    if !valid_form(
        &state.recovery_nonces,
        &uri,
        &headers,
        &form.nonce,
        Purpose::Layout,
        Instant::now(),
    ) {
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
        Ok(()) => redirect(&target),
        Err(err) => error(err),
    }
}

#[derive(Deserialize)]
pub(super) struct NonceForm {
    nonce: String,
}

pub(super) async fn disable_plugins(
    State(state): State<AppState>,
    OriginalUri(uri): OriginalUri,
    Query(target): Query<Target>,
    headers: HeaderMap,
    form: Result<Form<NonceForm>, axum::extract::rejection::FormRejection>,
) -> Response {
    let Ok(Form(form)) = form else {
        return StatusCode::FORBIDDEN.into_response();
    };
    if !valid_form(
        &state.recovery_nonces,
        &uri,
        &headers,
        &form.nonce,
        Purpose::Plugins,
        Instant::now(),
    ) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let result = (|| {
        if let Some(addr) = state
            .kernel
            .recovery_address(target.session.as_deref(), target.branch.as_deref())?
        {
            state.kernel.disable_project_plugins(&addr)?;
        }
        Ok(())
    })();
    match result {
        Ok(()) => redirect(&target),
        Err(err) => error(err),
    }
}

pub(super) async fn revoke_sessions(
    State(state): State<AppState>,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
    sessions: Option<Extension<Sessions>>,
    auth: Option<Extension<AuthSource>>,
    form: Result<Form<NonceForm>, axum::extract::rejection::FormRejection>,
) -> Response {
    let (Some(Extension(sessions)), Some(Extension(source))) = (sessions, auth) else {
        return auth_status(StatusCode::NOT_FOUND);
    };
    let Ok(Form(form)) = form else {
        return auth_status(StatusCode::FORBIDDEN);
    };
    let identity = source.identity();
    if !valid_form(
        &state.recovery_nonces,
        &uri,
        &headers,
        &form.nonce,
        Purpose::Sessions(identity),
        Instant::now(),
    ) {
        return auth_status(StatusCode::FORBIDDEN);
    }
    match sessions.revoke_all(identity) {
        Ok(()) => cookie_redirect("/recovery", None, &uri, &headers),
        Err(status) => auth_status(status),
    }
}

fn redirect(target: &Target) -> Response {
    (
        StatusCode::SEE_OTHER,
        [(header::LOCATION, target.url("/recovery"))],
    )
        .into_response()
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

pub(super) fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn plugin_theme_diagnostics_escape_fields_and_omit_request_values() {
        let row = project_plugin(&json!({
            "plugin_id": "fixture",
            "disabled": true,
            "needs_trust": true,
            "theme_diagnostics": [
                {"code": "invalid<color>", "token": "text&\"", "theme": "<dark>", "requested": "PRIVATE_VALUE"},
                {"code": "unknown_token", "token": "border", "theme": "light", "applied": "PRIVATE_VALUE"},
                {"code": "incomplete", "theme": "light"},
            ],
        }));
        assert_eq!(
            row,
            concat!(
                r#"<li>fixture <span class="muted">Disabled for this session</span><ul class="muted">"#,
                "<li>invalid&lt;color&gt; for <code>text&amp;&quot;</code> in the &lt;dark&gt; theme</li>",
                "<li>unknown_token for <code>border</code> in the light theme</li></ul></li>",
            )
        );
    }

    #[test]
    fn absent_or_empty_theme_diagnostics_preserve_the_plugin_row() {
        for entry in [
            json!({"plugin_id": "fixture", "needs_trust": true}),
            json!({"plugin_id": "fixture", "needs_trust": true, "theme_diagnostics": []}),
        ] {
            assert_eq!(
                project_plugin(&entry),
                r#"<li>fixture <span class="muted">Awaiting trust</span></li>"#
            );
        }
    }

    #[test]
    fn breaker_log_escapes_fields_and_keeps_history_order() {
        let rendered = render_breaker_log(&[
            json!({
                "time": "00:00:01<",
                "plugin_id": "retired&",
                "content_hash": "é1234<&7remainder",
                "code": "unknown<token>",
                "token": "text\"",
                "theme": "<dark>",
                "requested": "PRIVATE_VALUE",
            }),
            json!({
                "time": "23:59:59",
                "plugin_id": "retired",
                "content_hash": "1234567890",
                "code": "invalid_color",
                "token": "background",
                "theme": "light",
            }),
        ]);
        assert_eq!(
            rendered,
            concat!(
                r#"<section aria-labelledby="breaker-log-title"><h2 id="breaker-log-title">Breaker log</h2>"#,
                r#"<pre class="breaker-log" tabindex="0" aria-labelledby="breaker-log-title"><code>"#,
                "00:00:01&lt;  retired&amp;  é1234&lt;&amp;7  theme self check (informational)  unknown&lt;token&gt;  text&quot;  &lt;dark&gt;\n",
                "23:59:59  retired  12345678  theme self check (informational)  invalid_color  background  light\n",
                "</code></pre></section>",
            )
        );
        assert!(render_breaker_log(&[]).is_empty());
    }

    #[test]
    fn nonce_expires_after_ten_minutes_and_can_only_be_consumed_once() {
        let start = Instant::now();
        let mut nonces = Nonces::default();
        let valid = nonces.issue(Purpose::Layout, start);
        let expired = nonces.issue(Purpose::Layout, start);
        assert!(nonces.consume(
            &valid,
            Purpose::Layout,
            start + NONCE_TTL - Duration::from_secs(1)
        ));
        assert!(!nonces.consume(
            &valid,
            Purpose::Layout,
            start + NONCE_TTL - Duration::from_secs(1)
        ));
        assert!(!nonces.consume(&expired, Purpose::Layout, start + NONCE_TTL));
    }

    #[test]
    fn nonce_capacity_evicts_the_first_issued_entry() {
        let now = Instant::now();
        let mut nonces = Nonces::default();
        let first = nonces.issue(Purpose::Plugins, now);
        for _ in 0..MAX_NONCES - 1 {
            nonces.issue(Purpose::Plugins, now);
        }
        let last = nonces.issue(Purpose::Plugins, now);
        assert_eq!(nonces.0.len(), MAX_NONCES);
        assert!(!nonces.consume(&first, Purpose::Plugins, now));
        assert!(nonces.consume(&last, Purpose::Plugins, now));
    }
    #[test]
    fn session_nonce_requires_matching_purpose_and_identity_after_same_origin() {
        let sessions = Sessions::default();
        let mut cookie = HeaderMap::new();
        let ticket = sessions.issue(&cookie).unwrap();
        cookie.insert(
            header::COOKIE,
            format!("vf_session={ticket}").parse().unwrap(),
        );
        let browser = AuthSource::Browser(sessions.verify(&cookie).unwrap().unwrap());
        let purpose = Purpose::Sessions(browser.identity());
        let now = Instant::now();
        let mut nonces = Nonces::default();
        let nonce = nonces.issue(purpose, now);
        let nonces = std::sync::Mutex::new(nonces);
        let uri = "/recovery/sessions/revoke-all".parse().unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("sec-fetch-site", "cross-site".parse().unwrap());
        assert!(!valid_form(&nonces, &uri, &headers, &nonce, purpose, now));
        headers.insert("sec-fetch-site", "same-origin".parse().unwrap());
        for wrong in [
            Purpose::Layout,
            Purpose::Plugins,
            Purpose::Sessions(Identity::Bearer),
        ] {
            assert!(!valid_form(&nonces, &uri, &headers, &nonce, wrong, now));
        }
        assert!(valid_form(&nonces, &uri, &headers, &nonce, purpose, now));
        assert!(!valid_form(&nonces, &uri, &headers, &nonce, purpose, now));
    }
}
