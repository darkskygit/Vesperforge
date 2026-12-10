//! HTTP front end: recovery page, blobs, commands, snapshot and the event stream.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use vf_harness::builtin::{self, guard::PermissionMode};
use vf_harness::ext::{BoxFuture, Registry};
use vf_harness::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
use vf_harness::kernel::{KernelConfig, SessionKernel};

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
    let registry = Arc::new(Registry::new(builtin::core_contributions(
        PermissionMode::Ask,
    )));
    let kernel = SessionKernel::start(KernelConfig {
        data_dir: dir.path().to_path_buf(),
        model: Arc::new(Echo),
        registry,
    })
    .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(
        async move { axum::serve(listener, vf_harness::front::web::router(kernel)).await },
    );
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

    let snap: Value = serde_json::from_str(
        &client
            .get(format!("{base}/v1/sessions/{session}/branches/{branch}"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
    )
    .unwrap();
    let nodes = snap["nodes"].as_array().unwrap();
    assert_eq!(nodes[0]["blobs"][0]["content_hash"], json!(hash));
    assert_eq!(nodes.last().unwrap()["body"], json!("hi there"));

    let compact = json!({ "type": "compact", "addr": { "session": session, "branch": branch }, "op": "op-2" });
    assert_eq!(
        post_json(&client, format!("{base}/v1/commands"), compact)
            .await
            .status(),
        501
    );
}
