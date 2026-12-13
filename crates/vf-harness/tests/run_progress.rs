//! Run progress from a `vesperforge-serve` style endpoint to the kernel event stream, and the
//! warm route of the web front end.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness::builtin::llm::AdapterModel;
use vf_harness::ext::Registry;
use vf_harness::front::web::router;
use vf_harness::kernel::{Cursor, EventStream, HostInjection, KernelConfig, Secret, SessionKernel};
use vf_harness_proto::events::{
    ContentPart, KernelCommand, RunPhase, RunProgressStage, ServerEvent,
};
use vf_harness_proto::tree::OpId;

/// Answer of a resident model that reports how far it read the prompt.
const PREFILL_STREAM: &str = concat!(
    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n",
    "event: response.vf.progress\ndata: {\"type\":\"response.vf.progress\",\"stage\":\"prefilling\",\"completed\":64000,\"total\":140000}\n\n",
    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"a dot\"}\n\n",
    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":140000,\"output_tokens\":2,\"total_tokens\":140002}}}\n\n",
);

/// Answer of an endpoint that reports no progress at all.
const PLAIN_STREAM: &str = concat!(
    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_2\",\"status\":\"in_progress\"}}\n\n",
    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"a dot\"}\n\n",
    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_2\",\"status\":\"completed\",\"usage\":{\"input_tokens\":3,\"output_tokens\":2,\"total_tokens\":5}}}\n\n",
);

#[derive(Clone)]
struct Upstream {
    /// Model snapshot served at `GET /v1/models/m`, or `None` for a 404.
    snapshot: Option<Value>,
    /// Set by the first snapshot read. Every response waits for it when present.
    loaded: Option<Arc<watch::Sender<bool>>>,
    stream: &'static str,
}

async fn snapshot(State(up): State<Upstream>) -> axum::response::Response {
    match &up.snapshot {
        Some(snapshot) => {
            if let Some(loaded) = &up.loaded {
                loaded.send_replace(true);
            }
            axum::Json(snapshot.clone()).into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn responses(State(up): State<Upstream>) -> impl IntoResponse {
    if let Some(loaded) = &up.loaded {
        let _ = loaded.subscribe().wait_for(|seen| *seen).await;
    }
    ([(CONTENT_TYPE, "text/event-stream")], up.stream)
}

async fn load(State(up): State<Upstream>) -> axum::response::Response {
    match &up.snapshot {
        Some(snapshot) => axum::Json(snapshot.clone()).into_response(),
        None => (
            StatusCode::BAD_REQUEST,
            axum::Json(
                json!({"error": {"code": "unsupported_capability", "message": "no catalog"}}),
            ),
        )
            .into_response(),
    }
}

async fn serve(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    base
}

async fn kernel_for(up: Upstream, dir: &std::path::Path) -> SessionKernel {
    let app = Router::new()
        .route("/v1/models/m", get(snapshot))
        .route("/v1/responses", post(responses))
        .route("/vf/v1/models/m/load", post(load))
        .with_state(up);
    let base = serve(app).await;
    let model = AdapterModel::new(
        AdapterModel::protocol("responses").unwrap(),
        format!("{base}/v1"),
        vec!["m".to_owned()],
        Secret::new(String::new()),
        reqwest::Client::new(),
    )
    .unwrap();
    SessionKernel::start(KernelConfig {
        data_dir: dir.to_path_buf(),
        model: Arc::new(model),
        registry: Arc::new(Registry::new(Vec::new())),
        streams: None,
    })
    .unwrap()
}

type Stage = (RunProgressStage, Option<u64>, Option<u64>, Option<f32>);

/// Runs one prompt and returns every progress event of the run in order.
async fn progress_of_one_prompt(kernel: &SessionKernel, dir: &std::path::Path) -> Vec<Stage> {
    let addr = kernel
        .open(dir.to_path_buf(), HostInjection::default())
        .await
        .unwrap();
    let mut events: EventStream = kernel.subscribe(&addr, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("p1".to_owned()),
            content: vec![ContentPart::Text {
                text: "hi".to_owned(),
            }],
            expected_head: None,
            turn_key: None,
        })
        .await
        .unwrap();
    let mut stages = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let env = events.next().await.expect("event stream closed");
            match env.ev {
                ServerEvent::RunProgress {
                    stage,
                    completed,
                    total,
                    percent,
                    ..
                } => stages.push((stage, completed, total, percent)),
                ServerEvent::RunState { phase, .. } if phase == RunPhase::Done => return,
                _ => {}
            }
        }
    })
    .await
    .expect("the run did not finish");
    stages
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reported_load_and_prefill_progress_reach_the_event_stream() {
    use RunProgressStage::{Decoding, LoadingWeights, Prefilling};
    let dir = tempfile::tempdir().unwrap();
    let kernel = kernel_for(
        Upstream {
            snapshot: Some(json!({"id": "m", "state": "loading", "load_progress_pct": 74})),
            loaded: Some(Arc::new(watch::channel(false).0)),
            stream: PREFILL_STREAM,
        },
        dir.path(),
    )
    .await;
    assert_eq!(
        progress_of_one_prompt(&kernel, dir.path()).await,
        vec![
            (Prefilling, None, None, None),
            (LoadingWeights, None, None, Some(74.0)),
            (Prefilling, None, None, None),
            (Prefilling, Some(64_000), Some(140_000), None),
            (Decoding, None, None, None),
        ]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_endpoint_without_progress_reports_only_the_stages_the_kernel_saw() {
    use RunProgressStage::{Decoding, Prefilling};
    let dir = tempfile::tempdir().unwrap();
    let kernel = kernel_for(
        Upstream {
            snapshot: None,
            loaded: None,
            stream: PLAIN_STREAM,
        },
        dir.path(),
    )
    .await;
    assert_eq!(
        progress_of_one_prompt(&kernel, dir.path()).await,
        vec![(Prefilling, None, None, None), (Decoding, None, None, None)]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_proxies_the_load_control_and_reports_unsupported_backends() {
    let cases = [
        (
            Some(json!({"id": "m", "state": "loading", "load_progress_pct": 12.5})),
            "m",
            200,
            json!({"supported": true, "status": "loading", "load_progress_pct": 12.5}),
        ),
        (
            Some(json!({"id": "m", "state": "loaded"})),
            "m",
            200,
            json!({"supported": true, "status": "loaded"}),
        ),
        (
            None,
            "m",
            200,
            json!({"supported": false, "status": "unsupported"}),
        ),
        (
            Some(json!({"id": "m", "state": "loaded"})),
            "other",
            200,
            json!({"supported": false, "status": "unsupported"}),
        ),
    ];
    for (snapshot, id, status, body) in cases {
        let dir = tempfile::tempdir().unwrap();
        let kernel = kernel_for(
            Upstream {
                snapshot,
                loaded: None,
                stream: PLAIN_STREAM,
            },
            dir.path(),
        )
        .await;
        let base = serve(router(kernel)).await;
        let response = reqwest::Client::new()
            .post(format!("{base}/v1/models/{id}/warm"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), status, "{id}");
        let text = response.text().await.unwrap();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), body, "{id}");
    }
}
