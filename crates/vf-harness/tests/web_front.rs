//! HTTP front end: recovery page, blobs, commands, snapshot and the event stream.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::{AccessToken, guard, router};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{KernelConfig, Secret, SessionKernel};

struct Echo;

impl Model for Echo {
    fn family(&self) -> &str {
        "echo"
    }

    fn complete<'a>(
        &'a self,
        _req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            sink(Delta::Text("hi there".to_owned()));
            Ok(ModelTurn {
                text: "hi there".to_owned(),
                ..ModelTurn::default()
            })
        })
    }
}

async fn post_json(client: &reqwest::Client, url: String, body: Value) -> reqwest::Response {
    client
        .post(url)
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn web_front_serves_recovery_blobs_commands_and_events() {
    let dir = tempfile::tempdir().unwrap();
    let model = Arc::new(RecordingModel::default());
    let registry = Arc::new(Registry::new(builtin::core_contributions(
        PermissionMode::Ask,
    )));
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().to_path_buf(),
        model: model.clone(),
        registry,
    })
    .unwrap();
    let base = serve_router(router(kernel)).await;
    let client = reqwest::Client::new();

    let page = client.get(format!("{base}/recovery")).send().await.unwrap();
    assert_eq!(page.status(), 200);
    assert!(
        page.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/html")
    );
    let html = page.text().await.unwrap();
    assert!(html.contains("<form") && html.contains("/recovery/theme.css"));
    assert!(!html.contains("<script") && !html.contains(".wasm"));
    let css = client
        .get(format!("{base}/recovery/theme.css"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(css.contains("--primary") && css.contains("--ring0-bar-height"));

    let png = b"\x89PNG\r\n\x1a\nfictional image bytes".to_vec();
    let put = client
        .post(format!("{base}/blob"))
        .header("content-type", "image/png")
        .body(png.clone())
        .send()
        .await
        .unwrap();
    let hash = put.text().await.unwrap();
    let hash: Value = serde_json::from_str(&hash).unwrap();
    let hash = hash["hash"].as_str().unwrap().to_owned();
    let got = client
        .get(format!("{base}/blob/{hash}"))
        .send()
        .await
        .unwrap();
    assert_eq!(got.status(), 200);
    assert_eq!(
        got.headers()["cache-control"],
        "private, max-age=31536000, immutable"
    );
    assert_eq!(got.headers()["content-type"], "image/png");
    assert_eq!(got.headers()["content-disposition"], "inline");
    assert_eq!(got.headers()["x-content-type-options"], "nosniff");
    assert_eq!(got.bytes().await.unwrap().to_vec(), png);

    for (mime, body) in [
        ("text/html", "<script>alert(1)</script>"),
        ("image/svg+xml", "<svg onload=\"alert(1)\"/>"),
        ("application/javascript", "alert(1)"),
    ] {
        let put = client
            .post(format!("{base}/blob"))
            .header("content-type", mime)
            .body(body)
            .send()
            .await
            .unwrap();
        let hash: Value = serde_json::from_str(&put.text().await.unwrap()).unwrap();
        let got = client
            .get(format!("{base}/blob/{}", hash["hash"].as_str().unwrap()))
            .send()
            .await
            .unwrap();
        let headers = got.headers();
        assert_eq!(
            headers["content-type"], "application/octet-stream",
            "{mime}"
        );
        assert_eq!(headers["content-disposition"], "attachment", "{mime}");
        assert_eq!(headers["x-content-type-options"], "nosniff", "{mime}");
        assert_eq!(
            headers["content-security-policy"], "default-src 'none'; sandbox",
            "{mime}"
        );
    }
    assert_eq!(
        client
            .get(format!("{base}/blob/{}", "ab".repeat(32)))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );

    let addr: Value = serde_json::from_str(
        &post_json(
            &client,
            format!("{base}/v1/sessions"),
            json!({ "cwd": dir.path() }),
        )
        .await
        .text()
        .await
        .unwrap(),
    )
    .unwrap();
    let (session, branch) = (
        addr["session"].as_str().unwrap().to_owned(),
        addr["branch"].as_str().unwrap().to_owned(),
    );
    let cmd = json!({
        "type": "prompt",
        "addr": addr,
        "op": "op-1",
        "content": [{ "type": "text", "text": "hello" }, { "type": "blob", "hash": hash, "mime": "image/png" }]
    });
    let ack = post_json(&client, format!("{base}/v1/commands"), cmd).await;
    assert_eq!(ack.status(), 200);

    let mut events = client
        .get(format!(
            "{base}/v1/sessions/{session}/branches/{branch}/events?after=0"
        ))
        .send()
        .await
        .unwrap();
    assert!(
        events.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let mut seen = String::new();
    tokio::time::timeout(Duration::from_secs(30), async {
        while !seen.contains(r#""phase":"done""#) {
            let chunk = events.chunk().await.unwrap().expect("event stream ended");
            seen.push_str(&String::from_utf8_lossy(&chunk));
        }
    })
    .await
    .expect("run did not finish");
    assert!(seen.contains(r#""type":"node_committed""#) && seen.contains("id: "));

    let snap = web_snapshot(&client, &base, &addr).await;
    let nodes = snap["nodes"].as_array().unwrap();
    assert_eq!(nodes[0]["blobs"][0]["content_hash"], json!(hash));
    assert_eq!(nodes.last().unwrap()["body"], "recorded");
    assert_eq!(model.0.lock().unwrap().len(), 1);

    let compact = json!({ "type": "compact", "addr": addr, "op": "op-2" });
    let url = format!("{base}/v1/commands");
    let response = post_json(&client, url.clone(), compact.clone()).await;
    let receipt = json_response(response).await;
    assert_eq!(receipt["duplicate"], false);
    assert_eq!(receipt["branch"], addr["branch"]);
    assert!(receipt["seq"].as_u64().unwrap() > snap["last_seq"].as_u64().unwrap());

    let compacted = web_snapshot(&client, &base, &addr).await;
    let compacted_nodes = compacted["nodes"].as_array().unwrap();
    assert_eq!(compacted_nodes.len(), nodes.len() + 1);
    assert_eq!(&compacted_nodes[..nodes.len()], nodes.as_slice());
    let summary = compacted_nodes.last().unwrap();
    assert_eq!(summary["kind"], "compaction");
    assert_eq!(summary["body"], "hello\nrecorded");
    assert_eq!(summary["meta"]["plugin_id"], "core.compact");
    assert_eq!(summary["meta"]["covered_through"], snap["head"]);
    assert_eq!(summary["parent_id"], snap["head"]);
    assert_eq!(summary["id"], compacted["head"]);
    assert_eq!(summary["id"], receipt["node"]);

    let replay = json_response(post_json(&client, url, compact).await).await;
    let mut expected_replay = receipt;
    expected_replay["duplicate"] = json!(true);
    assert_eq!(replay, expected_replay);
    assert_eq!(web_snapshot(&client, &base, &addr).await, compacted);

    let empty_base = serve_router(router(web_kernel(dir.path(), model.clone()))).await;
    let unsupported = post_json(
        &client,
        format!("{empty_base}/v1/commands"),
        json!({ "type": "compact", "addr": addr, "op": "op-3" }),
    )
    .await;
    assert_eq!(unsupported.status(), 501);
    let error: Value = serde_json::from_str(&unsupported.text().await.unwrap()).unwrap();
    assert_eq!(error["code"], "unsupported");
    assert_eq!(web_snapshot(&client, &empty_base, &addr).await, compacted);
    assert_eq!(model.0.lock().unwrap().len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn off_loopback_listener_needs_a_token_and_every_route_checks_it() {
    let dir = tempfile::tempdir().unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().to_path_buf(),
        model: Arc::new(Echo),
        registry: Arc::new(Registry::new(Vec::new())),
    })
    .unwrap();
    const TOKEN: &str = "fictional-token-0000";
    let token = || AccessToken::new(Secret::new(TOKEN.to_owned())).unwrap();
    assert!(AccessToken::new(Secret::new(String::new())).is_err());
    for (addr, with_token, serves) in [
        ("127.0.0.1:7878", false, true),
        ("[::1]:7878", false, true),
        ("0.0.0.0:7878", false, false),
        ("[::]:7878", false, false),
        ("192.0.2.7:7878", false, false),
        ("0.0.0.0:7878", true, true),
        ("127.0.0.1:7878", true, true),
    ] {
        let addr = addr.parse().unwrap();
        let guarded = guard(router(kernel.clone()), addr, with_token.then(token));
        assert_eq!(guarded.is_ok(), serves, "{addr} token {with_token}");
        if let Err(msg) = guarded {
            assert!(msg.contains("VF_HARNESS_TOKEN"), "{msg}");
        }
    }

    let client = reqwest::Client::new();
    let open_base = {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = guard(router(kernel.clone()), addr, None).unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await });
        format!("http://{addr}")
    };
    let page = client
        .get(format!("{open_base}/recovery"))
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 200, "loopback without a token stays open");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = guard(
        router(kernel.clone()),
        "0.0.0.0:7878".parse().unwrap(),
        Some(token()),
    )
    .unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });
    let routes = [
        ("GET", "/recovery"),
        ("GET", "/recovery/theme.css"),
        ("GET", "/recovery/diagnostics"),
        ("POST", "/v1/sessions"),
        ("POST", "/v1/commands"),
        ("GET", "/v1/sessions/s/branches/main"),
        ("GET", "/v1/sessions/s/branches/main/events"),
        ("POST", "/blob"),
        ("GET", "/blob/00"),
    ];
    let wrong = [
        None,
        Some("Bearer fictional-token-0001".to_owned()),
        Some("Bearer fictional-token".to_owned()),
        Some(format!("Basic {TOKEN}")),
        Some(format!("bearer{TOKEN}")),
    ];
    for (method, path) in routes {
        for auth in &wrong {
            let mut request = client.request(method.parse().unwrap(), format!("{base}{path}"));
            if let Some(auth) = auth {
                request = request.header("authorization", auth);
            }
            let response = request.send().await.unwrap();
            assert_eq!(response.status(), 401, "{method} {path} with {auth:?}");
            assert_eq!(response.headers()["www-authenticate"], "Bearer");
            let body = response.text().await.unwrap();
            assert!(!body.contains(TOKEN), "{body}");
        }
    }
    let bearer = format!("Bearer {TOKEN}");
    let page = client
        .get(format!("{base}/recovery"))
        .header("authorization", &bearer)
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 200);
    let opened = client
        .post(format!("{base}/v1/sessions"))
        .header("authorization", &bearer)
        .header("content-type", "application/json")
        .body(json!({ "cwd": dir.path() }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(opened.status(), 200);
    let addr: Value = serde_json::from_str(&opened.text().await.unwrap()).unwrap();
    let snapshot = client
        .get(format!(
            "{base}/v1/sessions/{}/branches/main",
            addr["session"].as_str().unwrap()
        ))
        .header("authorization", &bearer)
        .send()
        .await
        .unwrap();
    assert_eq!(snapshot.status(), 200);
}

#[cfg(unix)]
const SURFACE_MANIFEST: &str = r#"
id = "demo-surface"
version = "1.0"
capabilities = ["L0", "L4"]

[[section]]
key = "demo.instructions"
text = "Fictional plugin instructions."

[[view]]
id = "panel"
title = "Surface"
spec = { slot = { slot = "sidebar_right" }, root = { kind = "surface", surface_id = "panel", entrypoint = "/plugins/demo-surface/surfaces/panel.html" } }
"#;

async fn serve_router(app: axum::Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    base
}

fn web_kernel(data: &std::path::Path, model: Arc<dyn Model>) -> SessionKernel {
    SessionKernel::start(KernelConfig {
        data_dir: data.to_path_buf(),
        model,
        registry: Arc::new(Registry::new(Vec::new())),
    })
    .unwrap()
}

async fn json_response(response: reqwest::Response) -> Value {
    let status = response.status();
    let text = response.text().await.unwrap();
    assert!(status.is_success(), "{status}: {text}");
    serde_json::from_str(&text).unwrap()
}

async fn web_snapshot(client: &reqwest::Client, base: &str, addr: &Value) -> Value {
    json_response(
        client
            .get(format!(
                "{base}/v1/sessions/{}/branches/{}",
                addr["session"].as_str().unwrap(),
                addr["branch"].as_str().unwrap()
            ))
            .send()
            .await
            .unwrap(),
    )
    .await
}

#[tokio::test]
async fn recovery_preserves_theme_diagnostics_after_the_plugin_changes() {
    use std::fs;
    use vf_harness::kernel::Cursor;
    use vf_harness_proto::events::ServerEvent;

    fn breaker_log(html: &str) -> &str {
        let (_, after_title) = html.split_once(">Breaker log</h2>").unwrap();
        let (section, _) = after_title.split_once("</section>").unwrap();
        let (_, body) = section.split_once("<code>").unwrap();
        body.split_once("</code>").unwrap().0
    }

    let data = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let manifest = workspace.path().join(".vf/plugin.toml");
    let malformed = workspace
        .path()
        .join(".vf/plugins/malformed-theme/plugin.toml");
    fs::create_dir_all(malformed.parent().unwrap()).unwrap();
    fs::write(
        &manifest,
        r##"id = "demo-theme"
version = "1"
[theme.colors]
fixture-token = "#123456"
"##,
    )
    .unwrap();

    let client = reqwest::Client::new();
    let kernel = web_kernel(data.path(), Arc::new(Echo));
    let base = serve_router(router(kernel.clone())).await;
    let addr = json_response(
        post_json(
            &client,
            format!("{base}/v1/sessions"),
            json!({"cwd": workspace.path()}),
        )
        .await,
    )
    .await;
    let session_addr = serde_json::from_value(addr.clone()).unwrap();
    let initial = web_snapshot(&client, &base, &addr).await;
    let plugin = &initial["plugins"][0];
    assert_eq!(plugin["plugin_id"], "demo-theme");
    assert!(plugin["diagnostic"].is_null());
    let old_hash = plugin["content_hash"].as_str().unwrap();
    let initial_seq = initial["last_seq"].as_u64().unwrap();
    let action = json_response(
        post_json(
            &client,
            format!("{base}/v1/commands"),
            json!({
                "type": "action", "addr": addr, "instance": "host", "op": "reload-demo-theme",
                "view_revision": initial["view_revision"], "action_id": "reload_plugin",
                "input": {"plugin_id": "demo-theme", "content_hash": old_hash},
            }),
        )
        .await,
    )
    .await;
    assert_eq!(action["status"], "accepted");

    let mut events = kernel
        .subscribe(&session_addr, Cursor::After(initial_seq))
        .unwrap();
    let reloaded = tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(event) = events.next().await {
            if let ServerEvent::DocPatch {
                scope,
                plugin_id,
                value,
                ..
            } = event.ev
                && scope == "plugin_reload"
                && plugin_id == "demo-theme"
                && value["status"] == "succeeded"
            {
                return value;
            }
        }
        panic!("event stream ended before the theme reloaded");
    })
    .await
    .unwrap();
    assert_eq!(reloaded["content_hash"], old_hash);
    assert_eq!(
        reloaded["theme_diagnostics"],
        json!([
            {"code": "unknown_token", "token": "fixture-token", "theme": "light"},
            {"code": "unknown_token", "token": "fixture-token", "theme": "dark"},
        ])
    );

    fs::write(
        &malformed,
        r##"id = "malformed-theme"
version = "1"
[theme.colors]
"<fixture&>" = "#123456"
"##,
    )
    .unwrap();
    let recovery = format!(
        "{base}/recovery?session={}&branch={}",
        addr["session"].as_str().unwrap(),
        addr["branch"].as_str().unwrap()
    );
    let get_recovery = || async {
        let before = kernel.snapshot(&session_addr).unwrap().last_seq;
        let response = client.get(&recovery).send().await.unwrap();
        assert_eq!(response.status(), 200);
        assert!(
            response.headers()["content-type"]
                .to_str()
                .unwrap()
                .starts_with("text/html")
        );
        let html = response.text().await.unwrap();
        assert!(html.contains("/theme/colors/&lt;fixture&amp;&gt;"));
        assert!(
            !html.contains("<fixture&>") && !html.contains("<script") && !html.contains(".wasm")
        );
        assert_eq!(kernel.snapshot(&session_addr).unwrap().last_seq, before);
        html
    };

    let original_html = get_recovery().await;
    let history = breaker_log(&original_html);
    let short_hash = old_hash.get(..8).unwrap();
    assert_eq!(history.lines().count(), 2, "{history}");
    for theme in ["light", "dark"] {
        let expected = format!(
            "  demo-theme  {short_hash}  theme self check (informational)  unknown_token  fixture-token  {theme}\n"
        );
        assert_eq!(history.matches(&expected).count(), 1, "{history}");
    }
    assert_eq!(breaker_log(&get_recovery().await), history);

    fs::write(&manifest, "id = \"demo-theme\"\nversion = \"2\"\n").unwrap();
    let current = web_snapshot(&client, &base, &addr).await;
    let active = current["plugins"]
        .as_array()
        .unwrap()
        .iter()
        .find(|plugin| plugin["plugin_id"] == "demo-theme")
        .unwrap();
    assert_ne!(active["content_hash"].as_str().unwrap(), old_hash);
    assert_eq!(breaker_log(&get_recovery().await), history);

    fs::remove_file(manifest).unwrap();
    let removed = web_snapshot(&client, &base, &addr).await;
    assert!(
        removed["plugins"]
            .as_array()
            .unwrap()
            .iter()
            .all(|plugin| plugin["plugin_id"] != "demo-theme")
    );
    assert_eq!(breaker_log(&get_recovery().await), history);
}

#[cfg(unix)]
#[tokio::test]
async fn trusted_surface_and_session_disable_share_the_durable_workspace_policy() {
    use std::fs;
    let data = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let workspace_alias = data.path().join("workspace-link");
    std::os::unix::fs::symlink(workspace.path(), &workspace_alias).unwrap();
    let dir = workspace.path().join(".vf/plugins/demo-surface");
    let surfaces = dir.join("surfaces");
    fs::create_dir_all(&surfaces).unwrap();
    fs::write(dir.join("plugin.toml"), SURFACE_MANIFEST).unwrap();
    fs::write(surfaces.join("panel.html"), "<p>approved surface</p>").unwrap();
    fs::write(dir.join("outside.html"), "<p>outside surfaces</p>").unwrap();
    std::os::unix::fs::symlink(dir.join("outside.html"), surfaces.join("link.html")).unwrap();

    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let kernel = web_kernel(data.path(), Arc::new(Echo));
    let base = serve_router(router(kernel)).await;
    let other_kernel = web_kernel(data.path(), Arc::new(Echo));
    let other = serve_router(router(other_kernel.clone())).await;
    let addr = json_response(
        post_json(
            &client,
            format!("{base}/v1/sessions"),
            json!({"cwd": workspace_alias, "system_prompt": "Workspace fixture"}),
        )
        .await,
    )
    .await;
    let session = addr["session"].as_str().unwrap();
    let surface = |path: &str| format!("/plugins/demo-surface/surfaces/{path}?session={session}");
    let get = |base: &str, path: &str| client.get(format!("{base}{}", surface(path))).send();
    let snap = web_snapshot(&client, &base, &addr).await;
    let plugin = &snap["plugins"][0];
    assert_eq!(plugin["plugin_id"], "demo-surface", "{plugin}");
    assert_eq!(plugin["needs_trust"], true, "{plugin}");
    assert_eq!(get(&base, "panel.html").await.unwrap().status(), 403);
    let action = |op: &str, rev: &Value, action_id: &str, input: Value| {
        json!({
            "type": "action", "addr": addr, "instance": "host", "op": op,
            "view_revision": rev, "action_id": action_id, "input": input,
        })
    };
    let trust = action(
        "trust",
        &snap["view_revision"],
        "trust_plugin",
        json!({"plugin_id": "demo-surface", "content_hash": snap["plugins"][0]["content_hash"]}),
    );
    json_response(post_json(&client, format!("{base}/v1/commands"), trust).await).await;
    let redirect = get(&other, "panel.html").await.unwrap();
    assert_eq!(redirect.status(), 302);
    let asset_path = redirect.headers()["location"].to_str().unwrap().to_owned();
    assert_eq!(
        asset_path,
        format!("/surfaces/{session}/local/demo-surface/panel.html")
    );
    let page = client
        .get(format!("{other}{asset_path}"))
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 200);
    let csp = page.headers()["content-security-policy"].to_str().unwrap();
    assert!(csp.starts_with("sandbox allow-scripts; default-src 'none';"));
    assert!(csp.contains(&format!("{other}/surfaces/{session}/local/demo-surface/")));
    assert_eq!(page.headers()["access-control-allow-origin"], "*");
    assert_eq!(page.headers()["x-content-type-options"], "nosniff");
    assert_eq!(page.headers()["cache-control"], "no-store");
    assert_eq!(page.headers()["content-type"], "text/html; charset=utf-8");
    assert_eq!(page.text().await.unwrap(), "<p>approved surface</p>");
    for path in [
        "link.html",
        "%2E%2E%2Foutside.html",
        "%2Fpanel.html",
        "plugin.toml",
    ] {
        assert!(
            matches!(get(&base, path).await.unwrap().status().as_u16(), 403 | 404),
            "{path}"
        );
    }
    let token = "surface-route-test";
    let protected = serve_router(
        guard(
            router(other_kernel.clone()),
            "127.0.0.1:0".parse().unwrap(),
            Some(AccessToken::new(Secret::new(token.to_owned())).unwrap()),
        )
        .unwrap(),
    )
    .await;
    let redirected = client
        .get(format!("{protected}{}", surface("panel.html")))
        .bearer_auth(token)
        .send()
        .await
        .unwrap();
    assert_eq!(redirected.status(), 302);
    let ticket_path = redirected.headers()["location"].to_str().unwrap();
    let ticket = ticket_path.split('/').nth(3).unwrap();
    assert_ne!(ticket, "local");
    assert_eq!(
        client
            .get(format!("{protected}{ticket_path}"))
            .header("origin", "null")
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let wrong_path = ticket_path.replace("/demo-surface/", "/different-plugin/");
    assert_eq!(
        client
            .get(format!("{protected}{wrong_path}"))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    for path in ["/recovery", "/blob/abcd", "/v1/sessions/x/branches/main"] {
        assert_eq!(
            client
                .get(format!("{protected}{path}"))
                .bearer_auth(ticket)
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
    }

    fs::write(surfaces.join("panel.html"), "<p>changed surface</p>").unwrap();
    assert_eq!(get(&base, "panel.html").await.unwrap().status(), 403);
    let changed = web_snapshot(&client, &base, &addr).await;
    assert_eq!(changed["plugins"][0]["needs_trust"], true);
    assert_eq!(changed["plugins"][0]["previous_trust"]["adds"], json!([]));
    assert_eq!(
        changed["plugins"][0]["previous_trust"]["removes"],
        json!([])
    );
    fs::write(surfaces.join("panel.html"), "<p>approved surface</p>").unwrap();
    let before_disable = web_snapshot(&client, &base, &addr).await;

    let disable = action(
        "disable",
        &before_disable["view_revision"],
        "toggle_plugin_disabled",
        json!({"plugin_id": "demo-surface", "disabled": true}),
    );
    let first =
        json_response(post_json(&client, format!("{base}/v1/commands"), disable.clone()).await)
            .await;
    assert_eq!(get(&other, "panel.html").await.unwrap().status(), 403);
    assert_eq!(
        client
            .get(format!("{other}{asset_path}"))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    let snap_other = web_snapshot(&client, &other, &addr).await;
    assert_eq!(snap_other["plugins"][0]["disabled"], true);
    let stale = action(
        "stale",
        &before_disable["view_revision"],
        "toggle_plugin_disabled",
        json!({"plugin_id": "demo-surface", "disabled": false}),
    );
    let rejected = post_json(&client, format!("{other}/v1/commands"), stale).await;
    assert_eq!(rejected.status(), 409);
    assert_eq!(
        serde_json::from_str::<Value>(&rejected.text().await.unwrap()).unwrap()["status"],
        "stale_view"
    );

    let enable = action(
        "enable",
        &snap_other["view_revision"],
        "toggle_plugin_disabled",
        json!({"plugin_id": "demo-surface", "disabled": false}),
    );
    json_response(post_json(&client, format!("{other}/v1/commands"), enable).await).await;
    let session_addr = serde_json::from_value(addr.clone()).unwrap();
    assert!(
        other_kernel
            .pin_workspace(&session_addr)
            .unwrap()
            .sections()
            .iter()
            .any(|(key, _)| key == "demo.instructions")
    );
    let replay =
        json_response(post_json(&client, format!("{other}/v1/commands"), disable.clone()).await)
            .await;
    assert_eq!(replay, first);
    assert_eq!(get(&base, "panel.html").await.unwrap().status(), 302);
    let mut conflict = disable;
    conflict["input"]["disabled"] = json!(false);
    let rejected = post_json(&client, format!("{other}/v1/commands"), conflict).await;
    assert_eq!(rejected.status(), 409);
    assert_eq!(
        serde_json::from_str::<Value>(&rejected.text().await.unwrap()).unwrap()["code"],
        "conflict"
    );

    let snap = web_snapshot(&client, &base, &addr).await;
    let fork = json_response(post_json(&client, format!("{base}/v1/commands"),
        json!({"type": "fork", "addr": addr, "op": "fork", "at": snap["head"], "name": "Recovery"})).await).await;
    let branch = fork["branch"].as_str().unwrap();
    let query = format!("session={session}&branch={branch}");
    let recovery = format!("{base}/recovery?{query}");
    let page = client
        .get(&recovery)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(page.contains("demo-surface"));
    assert!(page.contains(&format!("href=\"/?session={session}&amp;branch={branch}\"")));
    assert!(page.contains(&format!(
        "href=\"/?safe=1&amp;session={session}&amp;branch={branch}\""
    )));
    let nonce = page
        .split("name=\"nonce\" value=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    let post = |site: &str, nonce: &str| {
        client
            .post(format!("{base}/recovery/plugins/disable-all?{query}"))
            .header("sec-fetch-site", site)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(format!("nonce={nonce}"))
            .send()
    };
    assert_eq!(post("same-origin", "wrong").await.unwrap().status(), 403);
    assert_eq!(post("cross-site", nonce).await.unwrap().status(), 403);
    let response = post("same-origin", nonce).await.unwrap();
    assert_eq!(response.status(), 303);
    assert_eq!(
        response.headers()["location"].to_str().unwrap(),
        format!("/recovery?{query}")
    );
    assert_eq!(get(&other, "panel.html").await.unwrap().status(), 403);
    assert_eq!(post("same-origin", nonce).await.unwrap().status(), 403);

    fs::write(
        dir.join("plugin.toml"),
        SURFACE_MANIFEST.replace("title = \"Surface\"\n", ""),
    )
    .unwrap();
    let snap = web_snapshot(&client, &base, &addr).await;
    assert_eq!(snap["plugins"][0]["diagnostic"]["pointer"], "/view/0/title");
    assert_eq!(snap["plugins"][0]["content_hash"], "");
    let page = client
        .get(recovery)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(page.contains("/view/0/title"));
}

#[cfg(unix)]
#[tokio::test]
async fn corrected_manifest_reloads_by_its_diagnostic_directory() {
    let data = tempfile::tempdir().unwrap();
    let plugins = data.path().join(".vf/plugins");
    let manifest = plugins.join("placeholder/plugin.toml");
    std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    let good = r#"id = "real-id"
version = "1"
[[view]]
id = "panel"
title = "Panel"
spec = { slot = { slot = "sidebar_right" }, root = { kind = "text", value = "Fixed" } }
"#;
    std::fs::write(&manifest, good.replace("title = \"Panel\"\n", "")).unwrap();
    let kernel = web_kernel(data.path(), Arc::new(Echo));
    let addr = kernel
        .open(data.path().to_path_buf(), Default::default())
        .await
        .unwrap();
    let bad = kernel.snapshot(&addr).unwrap();
    assert_eq!(bad.plugins[0]["plugin_id"], "placeholder");
    assert_eq!(bad.plugins[0]["disabled"], false);
    assert_eq!(bad.plugins[0]["diagnostic"]["pointer"], "/view/0/title");
    std::fs::write(manifest, good).unwrap();
    let app = serve_router(router(kernel.clone())).await;
    let client = reqwest::Client::new();
    json_response(
        post_json(
            &client,
            format!("{app}/v1/commands"),
            json!({
                "type": "action", "addr": addr, "instance": "host", "op": "reload-repaired",
                "view_revision": bad.view_revision, "action_id": "reload_plugin",
                "input": {"plugin_id": "placeholder", "content_hash": ""},
            }),
        )
        .await,
    )
    .await;
    let repaired = kernel.snapshot(&addr).unwrap();
    assert_eq!(repaired.plugins.len(), 1);
    assert_eq!(repaired.plugins[0]["plugin_id"], "real-id");
    assert!(repaired.plugins[0]["diagnostic"].is_null());
}

#[derive(Default)]
struct RecordingModel(std::sync::Mutex<Vec<ModelRequest>>);

impl Model for RecordingModel {
    fn family(&self) -> &str {
        "recording"
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        self.0.lock().unwrap().push(req);
        Box::pin(async move {
            sink(Delta::Text("recorded".to_owned()));
            Ok(ModelTurn {
                text: "recorded".to_owned(),
                ..ModelTurn::default()
            })
        })
    }
}

#[tokio::test]
async fn http_restart_restores_the_system_prompt_without_appending_configuration() {
    let data = tempfile::tempdir().unwrap();
    let client = reqwest::Client::new();
    let original = serve_router(router(web_kernel(data.path(), Arc::new(Echo)))).await;
    let addr = json_response(
        post_json(
            &client,
            format!("{original}/v1/sessions"),
            json!({"cwd": data.path(), "system_prompt": "Follow the fictional fixture."}),
        )
        .await,
    )
    .await;
    let session = addr["session"].as_str().unwrap();
    let original_snap = web_snapshot(&client, &original, &addr).await;

    for (i, load_snapshot) in [true, false].into_iter().enumerate() {
        let model = Arc::new(RecordingModel::default());
        let kernel = web_kernel(data.path(), model.clone());
        let base = serve_router(router(kernel.clone())).await;
        if load_snapshot {
            let snap = web_snapshot(&client, &base, &addr).await;
            assert_eq!(snap["nodes"], original_snap["nodes"]);
        }
        let stream_addr = serde_json::from_value(addr.clone()).unwrap();
        let mut events = kernel
            .subscribe(&stream_addr, vf_harness::kernel::Cursor::Live)
            .unwrap();
        let response = post_json(
            &client,
            format!("{base}/v1/commands"),
            json!({
                "type": "prompt", "addr": addr, "op": format!("prompt-{i}"),
                "content": [{"type": "text", "text": "Hello"}],
            }),
        )
        .await;
        assert_eq!(response.status(), 200);
        tokio::time::timeout(Duration::from_secs(5), async {
            use vf_harness_proto::events::{RunPhase, ServerEvent};
            while let Some(env) = events.next().await {
                match env.ev {
                    ServerEvent::RunState {
                        phase: RunPhase::Done,
                        ..
                    } => return,
                    ServerEvent::Error { .. }
                    | ServerEvent::RunState {
                        phase:
                            RunPhase::Aborted
                            | RunPhase::Interrupted
                            | RunPhase::Failed
                            | RunPhase::Fenced,
                        ..
                    } => panic!("resumed turn failed: {:?}", env.ev),
                    _ => {}
                }
            }
            panic!("turn stream ended before completion");
        })
        .await
        .unwrap();
        let request = &model.0.lock().unwrap()[0];
        assert!(request.messages.iter().any(|message| matches!(message,
            vf_harness::kernel::model::Message::System { text } if text == "Follow the fictional fixture."
        )));
        let snapshot = kernel.snapshot(&stream_addr).unwrap();
        assert_eq!(
            snapshot
                .nodes
                .iter()
                .filter(|node| node.kind == vf_harness_proto::tree::NodeKind::Config)
                .count(),
            1,
            "{session}"
        );
    }
}

#[tokio::test]
async fn browser_authentication_uses_a_derived_cookie_for_recovery_and_events() {
    let data = tempfile::tempdir().unwrap();
    let kernel = web_kernel(data.path(), Arc::new(Echo));
    let addr = kernel
        .open(data.path().to_path_buf(), Default::default())
        .await
        .unwrap();
    let token = "fictional-browser-token";
    let app = guard(
        router(kernel),
        "127.0.0.1:0".parse().unwrap(),
        Some(AccessToken::new(Secret::new(token.to_owned())).unwrap()),
    )
    .unwrap();
    let base = serve_router(app).await;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let page = client
        .get(format!("{base}/recovery"))
        .header("accept", "text/html")
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 401);
    assert!(
        page.text()
            .await
            .unwrap()
            .contains("action=\"/auth/token\"")
    );
    let login = |site: &str, value: &str| {
        client
            .post(format!("{base}/auth/token"))
            .header("sec-fetch-site", site)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(format!("token={value}&next=%2Frecovery"))
            .send()
    };
    assert_eq!(login("cross-site", token).await.unwrap().status(), 403);
    assert_eq!(login("same-origin", "wrong").await.unwrap().status(), 401);
    let response = login("same-origin", token).await.unwrap();
    assert_eq!(response.status(), 303);
    assert_eq!(response.headers()["location"], "/recovery");
    let cookie = response.headers()["set-cookie"].to_str().unwrap();
    assert!(cookie.contains("HttpOnly; SameSite=Strict; Path=/") && !cookie.contains(token));
    let cookie = cookie.split(';').next().unwrap();
    for path in [
        "/recovery".to_owned(),
        format!("/v1/sessions/{}/branches/main/events", addr.session),
    ] {
        assert_eq!(
            client
                .get(format!("{base}{path}"))
                .header("cookie", cookie)
                .send()
                .await
                .unwrap()
                .status(),
            200
        );
    }
}

#[tokio::test]
async fn host_command_validation_and_replay_use_the_original_revision_and_input() {
    let data = tempfile::tempdir().unwrap();
    let kernel = web_kernel(data.path(), Arc::new(Echo));
    let addr = kernel
        .open(data.path().to_path_buf(), Default::default())
        .await
        .unwrap();
    let other = tempfile::tempdir().unwrap();
    let other_addr = kernel
        .open(other.path().to_path_buf(), Default::default())
        .await
        .unwrap();
    let app = serve_router(router(kernel.clone())).await;
    let client = reqwest::Client::new();
    let url = format!("{app}/v1/commands");
    let rev = kernel.view_revision(&addr).unwrap();
    let command = |op, instance, action, revision, input| {
        json!({
            "type": "action", "addr": addr, "instance": instance, "op": op,
            "view_revision": revision, "action_id": action, "input": input,
        })
    };
    let submit = |body| post_json(&client, url.clone(), body);
    let assert_error = |response: reqwest::Response, status: u16, code: &'static str| async move {
        assert_eq!(response.status(), status);
        let data: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(data["code"], code);
    };

    let rejected = command("unknown", "host", "nonexistent", rev, json!({"extra":1}));
    let failed = submit(rejected.clone()).await;
    assert_error(failed, 409, "host_action_failed").await;
    for (action, input, status, code) in [
        (
            "mark_tool_skipped",
            json!({"call_node_id":"text"}),
            400,
            "invalid",
        ),
        (
            "sandbox_keep_denied",
            json!({"call_node_id":10}),
            409,
            "host_action_failed",
        ),
        (
            "sandbox_allow_once",
            json!({"call_node_id":10,"grant":{"adds":[]}}),
            409,
            "host_action_failed",
        ),
        (
            "trust_plugin",
            json!({"plugin_id":"missing","content_hash":"hash"}),
            409,
            "host_action_failed",
        ),
        (
            "reload_plugin",
            json!({"plugin_id":"missing","content_hash":""}),
            409,
            "host_action_failed",
        ),
    ] {
        assert_error(
            submit(command(action, "host", action, rev, input)).await,
            status,
            code,
        )
        .await;
    }
    assert_error(
        submit(command(
            "plugin",
            "sample",
            "cancel_plugin_trust",
            rev,
            json!({}),
        ))
        .await,
        501,
        "unsupported",
    )
    .await;

    let cancel = command(
        "cancel",
        "host",
        "cancel_plugin_trust",
        rev,
        json!({"plugin_id":"sample","content_hash":"hash","op_id":"original"}),
    );
    assert_eq!(submit(cancel.clone()).await.status(), 200);
    let mut independent = cancel.clone();
    independent["addr"] = json!(other_addr);
    independent["view_revision"] = json!(kernel.view_revision(&other_addr).unwrap());
    assert_eq!(submit(independent).await.status(), 200);
    assert!(kernel.view_revision(&addr).unwrap() > rev);
    assert_eq!(submit(cancel.clone()).await.status(), 200);
    assert_error(submit(rejected).await, 409, "host_action_failed").await;

    let mut conflict = cancel.clone();
    conflict["input"]["extra"] = json!("changed");
    assert_error(submit(conflict).await, 409, "conflict").await;
    let mut stale = cancel;
    stale["op"] = json!("new-op");
    let response = submit(stale).await;
    assert_eq!(response.status(), 409);
    let reply: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    assert_eq!(reply["status"], "stale_view");
    assert_eq!(reply["expected_revision"], rev);
    assert_eq!(
        reply["current_revision"],
        kernel.view_revision(&addr).unwrap()
    );
}
