//! Static `/recovery` page. Plain HTML and CSS, no script and no Wasm, so it works when every
//! plugin and the app shell are broken.

use axum::extract::State;
use axum::http::header;
use axum::response::{Html, IntoResponse, Response};

use super::AppState;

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

pub(super) async fn page(State(state): State<AppState>) -> Html<String> {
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
    Html(format!(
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
<section>
<h2>Diagnostics</h2>
<form method="get" action="/recovery/diagnostics"><button type="submit">Download diagnostics</button></form>
</section>
</main>
</body>
</html>
"#
    ))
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
