//! HTTP front end: recovery page, blobs, commands, snapshot and the event stream.

use std::sync::Arc;

use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::front::web::{AccessToken, guard, router, router_with_web_dir};
use vf_harness::kernel::model::{Delta, Message, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{KernelConfig, Secret, SessionKernel};
use vf_harness_proto::events::{Envelope, RunPhase, ServerEvent};

mod support;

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

fn run_finished(event: &ServerEvent) -> bool {
    match event {
        ServerEvent::RunState { phase, .. } if *phase != RunPhase::Running => {
            assert_eq!(*phase, RunPhase::Done);
            true
        }
        ServerEvent::Error { .. } => panic!("run failed: {event:?}"),
        _ => false,
    }
}

#[tokio::test]
async fn web_front_serves_recovery_blobs_commands_and_events() {
    let dir = tempfile::tempdir().unwrap();
    let model = Arc::new(RecordingModel::default());
    let registry = Arc::new(Registry::new(builtin::core_contributions(
        PermissionMode::Ask,
    )));
    let ws = dir.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: model.clone(),
        registry,
        streams: None,
        log_poll: None,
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
    assert!(
        css.contains("--accent:")
            && css.contains("--ring0-surface:")
            && css.contains("--host-island-height")
    );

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
            json!({ "cwd": ws }),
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
    let mut body = Vec::new();
    let (mut offset, mut saw_id, mut saw_node) = (0, false, false);
    'sse: loop {
        let chunk = events.chunk().await.unwrap().expect("event stream ended");
        body.extend_from_slice(&chunk);
        while let Some(end) = body[offset..].iter().position(|&byte| byte == b'\n') {
            let line = &body[offset..offset + end];
            offset += end + 1;
            saw_id |= line.starts_with(b"id: ");
            if let Some(data) = line.strip_prefix(b"data: ") {
                let env: Envelope = serde_json::from_slice(data).unwrap();
                saw_node |= matches!(&env.ev, ServerEvent::NodeCommitted { .. });
                if run_finished(&env.ev) {
                    break 'sse;
                }
            }
        }
    }
    assert!(saw_node && saw_id);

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
    assert_eq!(summary["body"], handoff_note());
    assert_eq!(
        model.0.lock().unwrap().len(),
        2,
        "the model wrote the handoff note"
    );
    assert!(model.0.lock().unwrap()[1].disable_tool_calls);
    assert!(model.0.lock().unwrap()[1].ephemeral_store);
    assert_eq!(summary["meta"]["covered_through"], snap["head"]);
    assert_eq!(summary["parent_id"], snap["head"]);
    assert_eq!(summary["id"], compacted["head"]);
    assert_eq!(summary["id"], receipt["node"]);

    let replay = json_response(post_json(&client, url, compact).await).await;
    let mut expected_replay = receipt;
    expected_replay["duplicate"] = json!(true);
    assert_eq!(replay, expected_replay);
    assert_eq!(web_snapshot(&client, &base, &addr).await, compacted);

    // A model that writes no usable note fails the handoff and changes nothing.
    let echo_base = serve_router(router(web_kernel(&dir.path().join("data"), Arc::new(Echo)))).await;
    let refused = post_json(
        &client,
        format!("{echo_base}/v1/commands"),
        json!({ "type": "compact", "addr": addr, "op": "op-3" }),
    )
    .await;
    assert_eq!(refused.status(), 500);
    let error: Value = serde_json::from_str(&refused.text().await.unwrap()).unwrap();
    assert_eq!(error["code"], "model");
    assert_eq!(web_snapshot(&client, &echo_base, &addr).await, compacted);
    assert_eq!(model.0.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn off_loopback_listener_needs_a_token_and_every_route_checks_it() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("workspace");
    std::fs::create_dir_all(&ws).unwrap();
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().join("data"),
        model: Arc::new(Echo),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
        log_poll: None,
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
    let html = page.text().await.unwrap();
    assert!(!html.contains("Sign out") && !html.contains("Revoke all sessions"));
    for path in ["/auth/logout", "/recovery/sessions/revoke-all"] {
        assert_eq!(
            client
                .post(format!("{open_base}{path}"))
                .send()
                .await
                .unwrap()
                .status(),
            404
        );
    }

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
        .body(json!({ "cwd": ws }).to_string())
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
[capabilities]
slots = ["page"]

[[section]]
key = "demo.instructions"
text = "Fictional plugin instructions."

[[view]]
id = "panel"
title = "Surface"
kind = "canvas"
entrypoint = "surfaces/panel.html"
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
        streams: None,
        log_poll: None,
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
        .split_once(r#"action="/recovery/plugins/disable-all"#)
        .unwrap()
        .1
        .split_once("name=\"nonce\" value=\"")
        .unwrap()
        .1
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

[capabilities]
slots = ["page"]

[[view]]
id = "panel"
title = "Panel"
spec = { sections = [{ kind = "section", title = "Fixed" }] }
"#;
    std::fs::write(&manifest, good.replace("title = \"Panel\"\n", "")).unwrap();
    let store = tempfile::tempdir().unwrap();
    let kernel = web_kernel(store.path(), Arc::new(Echo));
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

fn handoff_note() -> String {
    vf_harness::kernel::handoff::SECTIONS
        .iter()
        .map(|title| format!("## {title}\nNone\n"))
        .collect()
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
        // A handoff request asks for a note with every section.
        let handoff = matches!(req.messages.last(), Some(Message::User { text, .. }) if text.contains("## Do not redo"));
        self.0.lock().unwrap().push(req);
        Box::pin(async move {
            if handoff {
                return Ok(ModelTurn {
                    text: handoff_note(),
                    ..ModelTurn::default()
                });
            }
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
    let ws = tempfile::tempdir().unwrap();
    let original = serve_router(router(web_kernel(data.path(), Arc::new(Echo)))).await;
    let addr = json_response(
        post_json(
            &client,
            format!("{original}/v1/sessions"),
            json!({"cwd": ws.path(), "system_prompt": "Follow the fictional fixture."}),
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
        while !run_finished(&events.next().await.expect("resumed turn stream ended").ev) {}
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

const BROWSER_TOKEN: &str = "fictional-browser-token";
const REVOKE_SESSIONS: &str = "/recovery/sessions/revoke-all";

async fn protected_browser_listener(kernel: SessionKernel) -> String {
    serve_router(
        guard(
            router(kernel),
            "127.0.0.1:0".parse().unwrap(),
            Some(AccessToken::new(Secret::new(BROWSER_TOKEN.to_owned())).unwrap()),
        )
        .unwrap(),
    )
    .await
}

fn browser_client() -> reqwest::Client {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
}

fn browser_form(
    client: &reqwest::Client,
    base: &str,
    path: &str,
    body: String,
) -> reqwest::RequestBuilder {
    client
        .post(format!("{base}{path}"))
        .header("content-type", "application/x-www-form-urlencoded")
        .body(body)
}

fn login_form(
    client: &reqwest::Client,
    base: &str,
    token: &str,
    next: &str,
) -> reqwest::RequestBuilder {
    browser_form(
        client,
        base,
        "/auth/token",
        format!("token={token}&next={next}"),
    )
}

fn login_cookie(response: reqwest::Response, next: &str) -> String {
    assert_eq!(response.status(), 303);
    assert_eq!(response.headers()["location"], next);
    assert_eq!(response.headers()["cache-control"], "no-store");
    let set_cookie = response.headers()["set-cookie"].to_str().unwrap();
    let (cookie, attributes) = set_cookie.split_once(';').unwrap();
    assert!(matches!(
        attributes,
        " HttpOnly; SameSite=Strict; Path=/" | " HttpOnly; SameSite=Strict; Path=/; Secure"
    ));
    let ticket = cookie.strip_prefix("vf_session=").unwrap();
    assert_eq!(ticket.len(), 64);
    assert!(
        ticket
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    );
    assert!(!set_cookie.contains(BROWSER_TOKEN));
    cookie.to_owned()
}

async fn browser_login(client: &reqwest::Client, base: &str) -> String {
    login_cookie(
        login_form(client, base, BROWSER_TOKEN, "%2Frecovery")
            .header("origin", base)
            .send()
            .await
            .unwrap(),
        "/recovery",
    )
}

async fn recovery_html(request: reqwest::RequestBuilder) -> String {
    let response = request.send().await.unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["cache-control"], "no-store");
    let html = response.text().await.unwrap();
    assert!(!html.contains("<script") && !html.contains(BROWSER_TOKEN));
    html
}

fn session_nonce(html: &str) -> &str {
    html.split_once(&format!(r#"action="{REVOKE_SESSIONS}""#))
        .unwrap()
        .1
        .split_once("</form>")
        .unwrap()
        .0
        .split_once(r#"name="nonce" value=""#)
        .unwrap()
        .1
        .split_once('"')
        .unwrap()
        .0
}

fn assert_cleared(response: reqwest::Response, next: &str, secure: bool) {
    assert_eq!(response.status(), 303);
    assert_eq!(response.headers()["location"], next);
    assert_eq!(response.headers()["cache-control"], "no-store");
    let secure = if secure { "; Secure" } else { "" };
    assert_eq!(
        response.headers()["set-cookie"].to_str().unwrap(),
        format!("vf_session=; HttpOnly; SameSite=Strict; Path=/{secure}; Max-Age=0")
    );
}

#[tokio::test]
async fn browser_authentication_and_logout_preserve_listener_local_tickets() {
    use sha2::{Digest, Sha256};

    let data = tempfile::tempdir().unwrap();
    let kernel = web_kernel(data.path(), Arc::new(Echo));
    let base = protected_browser_listener(kernel.clone()).await;
    let independent = protected_browser_listener(kernel).await;
    let client = browser_client();
    let other_client = browser_client();
    let recover = format!("{base}/recovery");
    let page = client
        .get(&recover)
        .header("accept", "text/html")
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 401);
    let page = page.text().await.unwrap();
    assert!(page.contains("action=\"/auth/token\"") && !page.contains(BROWSER_TOKEN));
    for (site, token, status) in [
        ("cross-site", BROWSER_TOKEN, 403),
        ("same-origin", "wrong", 401),
    ] {
        let failure = login_form(&client, &base, token, "%2Frecovery")
            .header("sec-fetch-site", site)
            .send()
            .await
            .unwrap();
        assert_eq!(failure.status(), status);
        assert!(!failure.headers().contains_key("set-cookie"));
        assert_eq!(failure.headers()["cache-control"], "no-store");
    }
    let first = browser_login(&client, &base).await;
    let second = browser_login(&other_client, &base).await;
    assert_ne!(first, second);
    let html = recovery_html(client.get(&recover).header("cookie", &first)).await;
    assert!(
        html.contains("Sign out") && html.contains("Revoke all sessions") && !html.contains(&first)
    );
    let bearer_page = recovery_html(
        client
            .get(&recover)
            .bearer_auth(BROWSER_TOKEN)
            .header("cookie", &first),
    )
    .await;
    assert!(!bearer_page.contains("Sign out") && bearer_page.contains("Revoke all sessions"));

    let mut legacy = Sha256::new();
    legacy.update(b"vf-harness browser session\0");
    legacy.update(BROWSER_TOKEN.as_bytes());
    let old = format!("vf_session={:x}", legacy.finalize());
    for cookies in [
        vec!["vf_session=bad".to_owned()],
        vec![format!("vf_session={}", "A".repeat(64))],
        vec![format!("vf_session={}", "z".repeat(64))],
        vec![format!("{first}; {first}")],
        vec![first.clone(), first.clone()],
        vec![first.clone(), "vf_session".to_owned()],
        vec![old],
    ] {
        let mut request = client.get(&recover);
        for cookie in cookies {
            request = request.header("cookie", cookie);
        }
        let denied = request.send().await.unwrap();
        assert_eq!(denied.status(), 401);
        assert!(!denied.headers().contains_key("set-cookie"));
    }
    assert_eq!(
        client
            .get(&recover)
            .bearer_auth(BROWSER_TOKEN)
            .header("cookie", "vf_session=bad")
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{independent}/recovery"))
            .header("cookie", &first)
            .send()
            .await
            .unwrap()
            .status(),
        401
    );

    for next in [
        "%2F%2Fevil.example",
        "https%3A%2F%2Fevil.example",
        "%2F%5Cevil.example",
        "%2F%0A",
    ] {
        login_cookie(
            login_form(&client, &base, BROWSER_TOKEN, next)
                .header("origin", &base)
                .send()
                .await
                .unwrap(),
            "/",
        );
    }

    let wrong_relogin = login_form(&client, &base, "wrong", "%2Frecovery")
        .header("origin", &base)
        .header("cookie", &first)
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_relogin.status(), 401);
    assert!(!wrong_relogin.headers().contains_key("set-cookie"));
    assert_eq!(
        client
            .get(&recover)
            .header("cookie", &first)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let secure_origin = base.replacen("http://", "https://", 1);
    let response = login_form(&client, &base, BROWSER_TOKEN, "%2Frecovery")
        .header("sec-fetch-site", "same-origin")
        .header("origin", &secure_origin)
        .header("cookie", &first)
        .send()
        .await
        .unwrap();
    assert!(
        response.headers()["set-cookie"]
            .to_str()
            .unwrap()
            .ends_with("; Secure")
    );
    let replacement = login_cookie(response, "/recovery");
    assert_ne!(replacement, first);
    assert_eq!(
        client
            .get(&recover)
            .header("cookie", &first)
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .get(&recover)
            .header("cookie", &replacement)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(&recover)
            .header("cookie", &second)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let logout = |site| {
        client
            .post(format!("{base}/auth/logout"))
            .header("sec-fetch-site", site)
            .header("origin", &secure_origin)
            .bearer_auth(BROWSER_TOKEN)
    };
    assert_eq!(logout("same-origin").send().await.unwrap().status(), 401);
    assert_eq!(
        logout("cross-site")
            .header("cookie", &replacement)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_cleared(
        logout("same-origin")
            .header("cookie", &replacement)
            .send()
            .await
            .unwrap(),
        "/recovery",
        true,
    );
    assert_eq!(
        client
            .get(&recover)
            .header("cookie", &replacement)
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .get(&recover)
            .header("cookie", &second)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
}

#[tokio::test]
async fn logout_capability_in_the_snapshot_depends_on_the_browser_lease() {
    let data = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let kernel = web_kernel(store.path(), Arc::new(Echo));
    let addr = kernel
        .open(data.path().to_path_buf(), Default::default())
        .await
        .unwrap();
    let protected = protected_browser_listener(kernel.clone()).await;
    let open = serve_router(router(kernel)).await;
    let client = browser_client();
    let cookie = browser_login(&client, &protected).await;
    let path = format!("/v1/sessions/{}/branches/{}", addr.session, addr.branch);

    for (base, bearer, expected) in [
        (&protected, false, true),
        (&protected, true, false),
        (&open, false, false),
    ] {
        let mut request = client
            .get(format!("{base}{path}"))
            .header("cookie", &cookie);
        if bearer {
            request = request.bearer_auth(BROWSER_TOKEN);
        }
        let response = request.send().await.unwrap();
        assert_eq!(response.headers()["cache-control"], "no-store");
        let snapshot = json_response(response).await;
        assert_eq!(snapshot["addr"], json!(addr));
        assert_eq!(snapshot["can_sign_out"], expected);
    }
}

async fn assert_event(stream: &mut reqwest::Response, marker: &str) {
    assert_eq!(stream.status(), 200);
    let mut body = Vec::new();
    while let Some(bytes) = stream.chunk().await.unwrap() {
        body.extend_from_slice(&bytes);
        if String::from_utf8_lossy(&body).contains(marker) {
            return;
        }
    }
    panic!("event stream ended before {marker}");
}

async fn assert_event_stream_closed(stream: &mut reqwest::Response) {
    // Frames already written before the revocation may still be in flight.
    while stream.chunk().await.unwrap().is_some() {}
}

#[tokio::test]
async fn logout_and_full_revocation_close_only_the_affected_event_streams() {
    use vf_harness_proto::events::KernelCommand;
    use vf_harness_proto::tree::OpId;

    let data = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let kernel = web_kernel(store.path(), Arc::new(Echo));
    let addr = kernel
        .open(data.path().to_path_buf(), Default::default())
        .await
        .unwrap();
    let base = serve_router(
        guard(
            router_with_web_dir(kernel.clone(), Some(data.path().to_path_buf())),
            "127.0.0.1:0".parse().unwrap(),
            Some(AccessToken::new(Secret::new(BROWSER_TOKEN.to_owned())).unwrap()),
        )
        .unwrap(),
    )
    .await;
    let client = browser_client();
    let first = browser_login(&client, &base).await;
    let second = browser_login(&client, &base).await;
    let events = format!(
        "{base}/v1/sessions/{}/branches/{}/events",
        addr.session, addr.branch
    );
    let recover = format!("{base}/recovery");
    let mut stream_a = client
        .get(&events)
        .header("cookie", &first)
        .send()
        .await
        .unwrap();
    let mut stream_b = client
        .get(&events)
        .header("cookie", &second)
        .send()
        .await
        .unwrap();
    let mut bearer = client
        .get(&events)
        .bearer_auth(BROWSER_TOKEN)
        .header("cookie", &first)
        .send()
        .await
        .unwrap();
    assert_eq!(stream_a.status(), 200);
    assert_eq!(stream_b.status(), 200);
    assert_eq!(bearer.status(), 200);

    let emit = |marker: &str| {
        kernel.dispatch(KernelCommand::SetConfig {
            addr: addr.clone(),
            op: OpId(marker.to_owned()),
            key: "sample".to_owned(),
            value: json!(marker),
        })
    };
    let app_logout = || client.post(format!("{base}/auth/logout?app=true"));
    for (request, expected) in [
        (app_logout().header("origin", &base), 401),
        (
            app_logout()
                .header("origin", &base)
                .header("cookie", &first)
                .bearer_auth(BROWSER_TOKEN),
            401,
        ),
        (
            app_logout()
                .header("sec-fetch-site", "cross-site")
                .header("cookie", &first),
            403,
        ),
    ] {
        let response = request.send().await.unwrap();
        assert_eq!(response.status(), expected);
        assert!(!response.headers().contains_key("set-cookie"));
    }
    let logout = app_logout()
        .header("cookie", &first)
        .header("sec-fetch-site", "same-origin")
        .send()
        .await
        .unwrap();
    let sign_in = format!("{base}{}", logout.headers()["location"].to_str().unwrap());
    assert_cleared(logout, "/", false);
    let page = client
        .get(sign_in)
        .header("accept", "text/html")
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 401);
    let html = page.text().await.unwrap();
    assert!(html.contains(r#"action="/auth/token""#));
    assert!(html.contains(r#"name="next" value="/""#));
    assert_event_stream_closed(&mut stream_a).await;
    assert_eq!(
        client
            .get(&events)
            .header("cookie", &first)
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    emit("after-sign-out").await.unwrap();
    tokio::join!(
        assert_event(&mut stream_b, "after-sign-out"),
        assert_event(&mut bearer, "after-sign-out")
    );

    let new_first = browser_login(&client, &base).await;
    let mut stream_a = client
        .get(&events)
        .header("cookie", &new_first)
        .send()
        .await
        .unwrap();
    assert_eq!(stream_a.status(), 200);
    let html = recovery_html(client.get(&recover).header("cookie", &second)).await;
    let nonce = session_nonce(&html);
    let revoke = |value: &str, cookie: &str| {
        browser_form(&client, &base, REVOKE_SESSIONS, format!("nonce={value}"))
            .header("cookie", cookie)
    };
    assert_eq!(
        revoke(nonce, &second)
            .header("sec-fetch-site", "cross-site")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        revoke(nonce, &new_first)
            .header("origin", &base)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        revoke("wrong", &second)
            .header("origin", &base)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        client
            .post(format!("{base}{REVOKE_SESSIONS}"))
            .header("origin", &base)
            .header("cookie", &second)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        browser_form(&client, &base, REVOKE_SESSIONS, format!("nonce={nonce}"))
            .bearer_auth(BROWSER_TOKEN)
            .header("origin", &base)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_cleared(
        revoke(nonce, &second)
            .header("origin", &base)
            .send()
            .await
            .unwrap(),
        "/recovery",
        false,
    );

    tokio::join!(
        assert_event_stream_closed(&mut stream_a),
        assert_event_stream_closed(&mut stream_b)
    );
    for old in [&new_first, &second] {
        assert_eq!(
            client
                .get(&recover)
                .header("cookie", old)
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
        assert_eq!(
            client
                .get(&events)
                .header("cookie", old)
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
    }
    emit("after-revoke-all").await.unwrap();
    assert_event(&mut bearer, "after-revoke-all").await;
    let bearer_html = recovery_html(client.get(&recover).bearer_auth(BROWSER_TOKEN)).await;
    let fresh = browser_login(&client, &base).await;
    assert_eq!(
        client
            .get(&recover)
            .header("cookie", &fresh)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        revoke(nonce, &fresh)
            .header("origin", &base)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    let root_nonce = session_nonce(&bearer_html);
    let revoke_as_root = |site| {
        browser_form(
            &client,
            &base,
            REVOKE_SESSIONS,
            format!("nonce={root_nonce}"),
        )
        .header("sec-fetch-site", site)
        .bearer_auth(BROWSER_TOKEN)
    };
    assert_eq!(
        revoke_as_root("cross-site").send().await.unwrap().status(),
        403
    );
    assert_cleared(
        revoke_as_root("same-origin").send().await.unwrap(),
        "/recovery",
        false,
    );
    assert_eq!(
        revoke_as_root("same-origin").send().await.unwrap().status(),
        403
    );
    assert_eq!(
        client
            .get(&recover)
            .header("cookie", &fresh)
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .get(&recover)
            .bearer_auth(BROWSER_TOKEN)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
}

#[tokio::test]
async fn host_command_validation_and_replay_use_the_original_revision_and_input() {
    let data = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let kernel = web_kernel(store.path(), Arc::new(Echo));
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
            "toggle_plugin_disabled",
            json!({"plugin_id":"missing","disabled":"text"}),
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

#[tokio::test]
async fn reserved_prompt_key_is_rejected_and_snapshot_detects_a_new_plugin_entry() {
    let data = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let plugin = workspace.path().join(".vf/plugins/entry");
    std::fs::create_dir_all(&plugin).unwrap();
    std::fs::write(
        plugin.join("plugin.toml"),
        "id = \"repo.entry\"\nversion = \"1\"\nrun = [\"./worker\"]\n",
    ).unwrap();
    let base = serve_router(router(web_kernel(data.path(), Arc::new(Echo)))).await;
    let client = reqwest::Client::new();
    let addr = json_response(post_json(&client, format!("{base}/v1/sessions"), json!({
        "cwd": workspace.path(),
    })).await).await;
    let failed = post_json(&client, format!("{base}/v1/commands"), json!({
        "type": "prompt", "addr": addr, "op": "fixture-reserved",
        "content": [{"type":"text", "text":"hello"}],
        "turn_key": " branch_summary ",
    })).await;
    assert_eq!(failed.status(), 400);
    let error: Value = serde_json::from_str(&failed.text().await.unwrap()).unwrap();
    assert_eq!(error["code"], "invalid_input");
    assert_eq!(error["message"], "turn_key \"branch_summary\" is reserved for branch summary runs");
    let missing = web_snapshot(&client, &base, &addr).await;
    assert!(missing["plugins"][0]["diagnostic"].is_object());
    let unchanged = web_snapshot(&client, &base, &addr).await;
    assert_eq!(unchanged["last_seq"], missing["last_seq"]);
    let worker = plugin.join("worker");
    let script = r#"#!/bin/sh
IFS= read -r request || exit 1
printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"capabilities":{"points":[],"tools":[]},"tools":[]}}'
"#;
    support::write_executable(&worker, script, 0o755);
    let found = web_snapshot(&client, &base, &addr).await;
    assert_eq!(found["plugins"][0]["plugin_id"], "repo.entry");
    assert_eq!(found["plugins"][0]["needs_trust"], true);
    assert_eq!(found["plugins"][0]["content_hash"].as_str().unwrap().len(), 64);
    json_response(post_json(&client, format!("{base}/v1/commands"), json!({
        "type": "action", "addr": addr, "op": "trust-entry", "instance": "host",
        "view_revision": found["view_revision"], "action_id": "trust_plugin",
        "input": {"plugin_id":"repo.entry", "content_hash":found["plugins"][0]["content_hash"]},
    })).await).await;
    let trusted = web_snapshot(&client, &base, &addr).await;
    assert_eq!(trusted["plugins"][0]["needs_trust"], false);
    let hash = &trusted["plugins"][0]["content_hash"];
    assert_eq!(hash, &found["plugins"][0]["content_hash"]);
    support::write_executable(&worker, &format!("{script}# Change the trusted entry.\n"), 0o755);
    let changed = web_snapshot(&client, &base, &addr).await;
    assert_ne!(&changed["plugins"][0]["content_hash"], hash);
    assert_eq!(changed["plugins"][0]["needs_trust"], true);
}

#[tokio::test]
async fn web_team_post_to_lead_never_waits_for_approval_or_a_question() {
    use vf_harness::ext::{Contribution, GuardInput, Item, ToolGuard};
    use vf_harness::kernel::{Cursor, HostInjection};
    use vf_harness::kernel::model::ToolCallReq;
    use vf_harness_proto::events::{RunPhase, ServerEvent};
    use vf_harness_proto::ext::{Origin, ToolDecision};
    use vf_harness_proto::tree::NodeKind;

    struct AskRead;
    impl ToolGuard for AskRead {
        fn decide(&self, input: &GuardInput<'_>) -> Result<ToolDecision, String> {
            Ok(if input.tool == "read" { ToolDecision::AskHuman } else { ToolDecision::Allow })
        }
    }
    struct Lead;
    impl Model for Lead {
        fn family(&self) -> &str { "fixture" }
        fn complete<'a>(&'a self, request: ModelRequest, _: &'a (dyn Fn(Delta) + Send + Sync))
            -> BoxFuture<'a, Result<ModelTurn, ModelError>>
        {
            Box::pin(async move {
                let tool_calls = if matches!(request.messages.last(),
                    Some(Message::User { text, .. }) if text.contains("check the guard"))
                {
                    [
                        ("ask_user", json!({"question":"Continue?"})),
                        ("read", json!({"path":"fixture.txt"})),
                    ].into_iter().map(|(tool, args)| ToolCallReq {
                        call_id: tool.into(), name: tool.into(), args, thought: None,
                    }).collect()
                } else {
                    Vec::new()
                };
                Ok(ModelTurn { text: "settled".into(), tool_calls, ..ModelTurn::default() })
            })
        }
    }
    let data = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let mut items = builtin::core_contributions(PermissionMode::Ask);
    items.push(Contribution {
        origin: Origin::UserGlobal, plugin_id: "fixture.guard".into(), order: 0,
        item: Item::Guard(Arc::new(AskRead)),
    });
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: data.path().to_path_buf(), model: Arc::new(Lead),
        registry: Arc::new(Registry::new(items)), streams: None, log_poll: None,
    }).unwrap();
    let lead = kernel.open(workspace.path().to_path_buf(), HostInjection::default()).await.unwrap();
    let mut events = kernel.subscribe(&lead, Cursor::Live).unwrap();
    let base = serve_router(router(kernel.clone())).await;
    let client = reqwest::Client::new();
    let ack = json_response(post_json(&client, format!("{base}/v1/commands"), json!({
        "type":"create_team", "op":"create", "workspace":workspace.path(),
        "preset":"workspace_write", "brief":"get ready", "session_uid":lead.session,
    })).await).await;
    let team = ack["team"].as_i64().unwrap();
    let mut wait_for_done = async || {
        loop {
            let event = events.next().await.unwrap();
            match event.ev {
                ServerEvent::ApprovalRequested { .. } | ServerEvent::UserQuestionRequested { .. } => {
                    panic!("team lead parked for human input");
                }
                ServerEvent::RunState { phase: RunPhase::Done, .. } => break,
                ServerEvent::RunState { phase: RunPhase::Failed | RunPhase::Parked, .. } => {
                    panic!("team lead did not finish");
                }
                _ => (),
            }
        }
    };
    wait_for_done().await;
    json_response(post_json(&client, format!("{base}/v1/commands"), json!({
        "type":"post", "op":"ask", "team":team, "targets":["lead"], "body":"check the guard",
    })).await).await;
    wait_for_done().await;
    let view = kernel.snapshot(&lead).unwrap();
    for (id, reason) in [("ask_user", "ask_user"), ("read", "a team run cannot ask for approval")] {
        let node = view.nodes.iter().find(|node|
            node.kind == NodeKind::ToolResult && node.call_id.as_deref() == Some(id)
        ).unwrap();
        assert!(node.body.contains(reason), "{node:?}");
        assert_eq!(node.meta.as_ref().unwrap()["is_error"], true);
    }
}

#[cfg(unix)]
const PANEL_MANIFEST: &str = r#"
id = "SCOPE-panel"
version = "1"
run = ["./worker"]
[service]
autostart = false
[capabilities]
state = true
[[capabilities.tools]]
name = "SCOPE_publish"
description = "Publish the panel level."
parameters = { type = "object", properties = {} }
class = "read"
"#;

#[cfg(unix)]
const PANEL_WORKER: &str = r#"#!/bin/sh
set -eu
while IFS= read -r line; do
    id=${line#*'"id":'}; id=${id%%,*}
    result='{"ok":true}'
    case "$line" in
        *'"service.shutdown"'*) exit 0 ;;
        *'_publish"'*)
            printf '{"jsonrpc":"2.0","method":"state.publish","params":{"entity_id":"panel","state":{"level":7}}}\n'
            result='{"content":"published"}'
            ;;
    esac
    printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$id" "$result"
done
"#;

#[cfg(unix)]
fn write_panel_plugin(dir: &std::path::Path, scope: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("plugin.toml"), PANEL_MANIFEST.replace("SCOPE", scope)).unwrap();
    support::write_executable(&dir.join("worker"), PANEL_WORKER, 0o700);
}

/// Reads whole event stream frames until one carries live state. Each frame is one bare JSON patch.
#[cfg(unix)]
async fn next_live_state_patches(stream: &mut reqwest::Response) -> Vec<Value> {
    let mut body = String::new();
    let mut patches: Vec<Value> = Vec::new();
    loop {
        let bytes = stream.chunk().await.unwrap().expect("event stream ended before the patch");
        body.push_str(std::str::from_utf8(&bytes).unwrap());
        while let Some((frame, rest)) = body.split_once("\n\n") {
            // A line that starts with a colon keeps the connection alive.
            if !frame.starts_with(':') {
                let data = frame.strip_prefix("data: ").unwrap_or_else(|| panic!("unexpected frame {frame:?}"));
                let patch: Value = serde_json::from_str(data).unwrap();
                assert!(patch["plugin_id"].is_string(), "the frame must hold the bare patch: {patch}");
                patches.push(patch);
            }
            body = rest.to_owned();
        }
        if patches.iter().any(|patch| patch.get("live_state").is_some()) {
            return patches;
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn global_plugin_events_enforces_auth_streams_patches_and_closes_on_revocation() {
    use vf_harness::ext::{reload::{PluginHost, PluginPreview}, trust::TrustStore};
    use vf_harness::kernel::Cursor;
    use vf_harness_proto::{events::PluginViewPatch, ext::SandboxPolicy};

    // The kernel finds global plugins under `VESPERFORGE_HOME`, so the test runs in a child process
    // with its own home.
    const CHILD: &str = "VF_TEST_GLOBAL_PLUGIN_EVENTS_HOME";
    let Some(home) = std::env::var_os(CHILD).map(std::path::PathBuf::from) else {
        let dir = tempfile::tempdir().unwrap();
        let output = tokio::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "global_plugin_events_enforces_auth_streams_patches_and_closes_on_revocation", "--nocapture"])
            .env(CHILD, dir.path())
            .env("VESPERFORGE_HOME", dir.path())
            .kill_on_drop(true)
            .output()
            .await
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        // A name that matches no test also exits with success.
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    };
    let (store, workspace) = (home.join("data"), home.join("project"));
    std::fs::create_dir_all(&store).unwrap();
    write_panel_plugin(&home.join("plugins/global-panel"), "global");
    write_panel_plugin(&workspace.join(".vf"), "workspace");
    let trust = TrustStore::json_file(store.join("plugin-trust.json")).unwrap();
    let preview = PluginPreview::read(&workspace, std::path::Path::new(".vf")).unwrap();
    trust.grant(&workspace, "workspace-panel", &preview.content_hash).unwrap();
    let kernel = SessionKernel::start_with_plugin_host(
        KernelConfig {
            data_dir: store,
            model: Arc::new(Echo),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        },
        Arc::new(PluginHost::new(Arc::new(trust), SandboxPolicy::danger_full_access())),
    )
    .unwrap();
    let addr = kernel.open(workspace, Default::default()).await.unwrap();
    let base = serve_router(
        guard(
            router_with_web_dir(kernel.clone(), Some(home.clone())),
            "127.0.0.1:0".parse().unwrap(),
            Some(AccessToken::new(Secret::new(BROWSER_TOKEN.to_owned())).unwrap()),
        )
        .unwrap(),
    )
    .await;
    let client = browser_client();
    let events_url = format!("{base}/v1/plugins/events");

    // Unauthenticated request returns 401.
    let unauth = client.get(&events_url).send().await.unwrap();
    assert_eq!(unauth.status(), 401);

    // Authenticated browser session receives live global plugin patches.
    let cookie = browser_login(&client, &base).await;
    let mut stream = client
        .get(&events_url)
        .header("cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(stream.status(), 200);
    assert!(
        stream
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.starts_with("text/event-stream"))
    );

    let publish = |scope: &str| {
        let tool = format!("{scope}_publish");
        serde_json::from_value(json!({"tool": tool, "op_id": scope, "args": {}})).unwrap()
    };
    // The session stream delivers the workspace patch, so it left the kernel before the global one.
    let mut session = kernel.subscribe(&addr, Cursor::Live).unwrap();
    let reply = kernel
        .plugin_ui_call(addr.session.clone(), "workspace-panel".into(), publish("workspace"))
        .await
        .unwrap();
    assert_eq!(reply["is_error"], false, "{reply}");
    loop {
        let event = session.next().await.expect("session event stream ended");
        if matches!(&event.ev, ServerEvent::PluginViewPatch(patch)
            if patch.plugin_id == "workspace-panel" && !patch.live_state.is_empty())
        {
            break;
        }
    }
    let reply = kernel
        .global_plugin_ui_call("global-panel".into(), publish("global"))
        .await
        .unwrap();
    assert_eq!(reply["is_error"], false, "{reply}");
    let patches = next_live_state_patches(&mut stream).await;
    for patch in &patches {
        assert_eq!(patch["plugin_id"], "global-panel", "a workspace patch reached the global stream");
        // The patch is the whole payload: no envelope around it and no empty fields in it.
        let typed: PluginViewPatch = serde_json::from_value(patch.clone()).unwrap();
        assert_eq!(&serde_json::to_value(typed).unwrap(), patch);
    }
    let patch = patches.last().unwrap();
    assert_eq!(patch["live_state"], json!({"panel": {"level": 7}}));
    assert!(patch["live_state_seq"].as_u64().is_some_and(|seq| seq > 0), "{patch}");

    // Revoking the browser lease closes the stream immediately.
    let logout = client
        .post(format!("{base}/auth/logout?app=true"))
        .header("cookie", &cookie)
        .header("sec-fetch-site", "same-origin")
        .send()
        .await
        .unwrap();
    assert_cleared(logout, "/", false);
    assert_event_stream_closed(&mut stream).await;
    kernel.shutdown().await;
}
