use std::{
    convert::Infallible,
    path::Path,
    sync::{Arc, Mutex},
};

use axum::{
    Json, Router, ServiceExt,
    body::{Body, to_bytes},
    extract::{Path as RoutePath, State},
    http::{Request, StatusCode},
    response::Response,
    routing::{get, post},
};
use rusqlite::params;
use serde_json::{Value, json};
use vf_harness::{
    builtin::{self, guard::PermissionMode},
    ext::{
        BoxFuture, Contribution, Item, Origin, Registry, Tool, ToolCtx, ToolExtras, ToolOutput,
        ToolSpec,
        state::{StatePatch, StateSnapshot},
    },
    kernel::{
        Cursor, EventStream, HostInjection, KernelConfig, SessionKernel, db,
        jobs::{BackendError, BackendImage, BackendJob, ImageAction, ImageBackend},
        model::{Delta, Model, ModelError, ModelRequest, ModelTurn, ToolCallReq},
    },
};
use vf_harness_proto::{
    events::{ContentPart, KernelCommand, RunPhase, RunProgressStage, ServerEvent},
    jobs::{BackendTaskSpec, IMAGE_JOBS_PATH},
    tree::{ExecClass, NodeKind, OpId, ReceiptQuery, SessionAddr},
};

async fn route<S>(mut service: S, request: Request<Body>) -> Response
where
    S: ServiceExt<Request<Body>, Response = Response, Error = Infallible>,
{
    service.call(request).await.unwrap()
}

#[derive(Default)]
struct StubState {
    requests: Mutex<Vec<(String, String)>>,
    model_images: Mutex<Vec<Vec<u8>>>,
    check_arrived: tokio::sync::Notify,
    release_check: tokio::sync::Notify,
}

#[derive(Clone)]
struct Stub {
    router: Router,
    state: Arc<StubState>,
    catalog: Arc<vf_harness::kernel::model::ModelCatalog>,
}

fn stub() -> (Stub, Arc<StubState>) {
    let state = Arc::new(StubState::default());
    let catalog = vf_harness::kernel::model::ModelCatalog::dynamic();
    catalog.update_dynamic(
        vec![vf_harness_proto::session::ModelOption {
            id: "vision-a".into(),
            efforts: Vec::new(),
            status: vf_harness_proto::models::ModelStatus {
                input_modalities: Some(vec!["text".into(), "image".into()]),
                ..Default::default()
            },
        }],
        Some("vision-a".into()),
    );
    let catalog = Arc::new(catalog);
    let router = Router::new()
        .route(IMAGE_JOBS_PATH, post(|State(state): State<Arc<StubState>>, Json(body): Json<Value>| async move {
            let key = body["idempotency_key"].as_str().unwrap();
            let prompt = body["prompt"].as_str().unwrap();
            state.requests.lock().unwrap().push(("submit".into(), key.into()));
            let body = match prompt {
                "completed" => json!({"id": prompt, "status": "completed"}),
                "restarted" => json!({"id": prompt, "status": "failed", "error": "server_restarted"}),
                _ => json!({"id": prompt, "status": "queued"}),
            };
            (StatusCode::ACCEPTED, Json(body))
        }))
        .route("/vf/v1/image-jobs/{id}", get(|State(state): State<Arc<StubState>>, RoutePath(id): RoutePath<String>| async move {
            if id == "race" {
                state.check_arrived.notify_one();
                state.release_check.notified().await;
            }
            let mut events = state.requests.lock().unwrap();
            let checked = events.iter().any(|(method, value)| method == "check" && value == &id);
            events.push(("check".into(), id.clone()));
            let body = match id.as_str() {
                "offline" => return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({}))),
                "restarted" => json!({"id": id, "status": "failed", "error": "server_restarted"}),
                "cancel" => json!({"id": id, "status": "running", "progress": {"stage": "denoising", "step": 1, "total_steps": 3}}),
                "large" | "oversized" => json!({"id": id, "status": "completed", "asset_id": "asset", "result": {
                    "seed": 7, "note": "r".repeat(256 * 1024 - if id == "large" { 32 } else { 0 }),
                }}),
                "race" | "completed" => json!({"id": id, "status": "completed", "asset_id": "asset", "result": {
                    "width": 1024, "height": 768, "seed": 7, "effective": {"steps": 21},
                    "elapsed_ms": 320, "warnings": [{"message": "The prompt was trimmed."}]
                }}),
                _ if checked => json!({"id": id, "status": "completed", "asset_id": "asset", "result": {"seed": 7}}),
                _ => json!({"id": id, "status": "running", "progress": {"stage": "denoising", "step": 1, "total_steps": 3, "queue_position": 0}}),
            };
            (StatusCode::OK, Json(body))
        }).delete(|State(state): State<Arc<StubState>>, RoutePath(id): RoutePath<String>| async move {
            state.requests.lock().unwrap().push(("cancel".into(), id.clone()));
            if id == "completed" {
                (StatusCode::OK, Json(json!({"id": id, "status": "completed"})))
            } else {
                (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"id": id})))
            }
        }))
        .route("/vf/v1/assets/{id}", get(|| async { ([("content-type", "image/png")], "image bytes") }))
        .with_state(state.clone());
    (Stub { router, state: state.clone(), catalog }, state)
}

impl ImageBackend for Stub {
    fn endpoint(&self) -> &str {
        "loopback-fixture"
    }

    fn job<'a>(
        &'a self,
        action: ImageAction<'a>,
    ) -> BoxFuture<'a, Result<BackendJob, BackendError>> {
        Box::pin(async move {
            let (method, uri, body) = match action {
                ImageAction::Submit(body) => {
                    ("POST", IMAGE_JOBS_PATH.into(), Body::from(body.to_string()))
                }
                ImageAction::Check(id) => ("GET", format!("{IMAGE_JOBS_PATH}/{id}"), Body::empty()),
                ImageAction::Cancel(id) => {
                    ("DELETE", format!("{IMAGE_JOBS_PATH}/{id}"), Body::empty())
                }
            };
            let request = Request::builder()
                .method(method)
                .uri(uri)
                .header("content-type", "application/json")
                .body(body)
                .unwrap();
            let response = route(self.router.clone(), request).await;
            if response.status().is_server_error() {
                return Err(BackendError::Retry);
            }
            let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            Ok(serde_json::from_slice(&bytes).unwrap())
        })
    }

    fn asset<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<BackendImage, BackendError>> {
        Box::pin(async move {
            let request = Request::builder()
                .uri(format!("/vf/v1/assets/{id}"))
                .body(Body::empty())
                .unwrap();
            let response = route(self.router.clone(), request).await;
            Ok(BackendImage {
                mime: response.headers()["content-type"].to_str().unwrap().into(),
                bytes: to_bytes(response.into_body(), 16_384)
                    .await
                    .unwrap()
                    .to_vec(),
            })
        })
    }
}

impl Model for Stub {
    fn family(&self) -> &str {
        "fixture"
    }
    fn catalog(&self) -> Option<&vf_harness::kernel::model::ModelCatalog> {
        Some(self.catalog.as_ref())
    }
    fn model_metadata(&self) -> BoxFuture<'_, Option<vf_harness::kernel::model::ModelMetadata>> {
        Box::pin(async {
            let mut models = std::collections::BTreeMap::new();
            models.insert(
                "vision-a".into(),
                vf_harness_proto::models::ModelStatus {
                    input_modalities: Some(vec!["text".into(), "image".into()]),
                    ..Default::default()
                },
            );
            Some(vf_harness::kernel::model::ModelMetadata {
                windows: std::collections::BTreeMap::from([("vision-a".into(), Some(128_000))]),
                status: vf_harness_proto::models::ModelCatalogStatus {
                    models,
                    ..Default::default()
                },
            })
        })
    }
    fn identity(
        &self,
        _: Option<&vf_harness_proto::models::ModelSelection>,
    ) -> Option<vf_harness::kernel::model::ModelIdentity> {
        Some(vf_harness::kernel::model::ModelIdentity {
            provider: "fixture".into(),
            protocol: "fixture".into(),
            model: "vision-a".into(),
        })
    }
    fn image_backend(&self) -> Option<Box<dyn ImageBackend + '_>> {
        Some(Box::new(self.clone()))
    }

    fn complete<'a>(
        &'a self,
        request: ModelRequest,
        _: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
        Box::pin(async move {
            for message in &request.messages {
                if let vf_harness::kernel::model::Message::User { images, .. } = message {
                    for image in images {
                        self.state.model_images.lock().unwrap().push(image.data.to_vec());
                    }
                }
            }
            let text = request
                .messages
                .iter()
                .rev()
                .find_map(|message| match message {
                    vf_harness::kernel::model::Message::User { text, images, .. } if images.is_empty() => Some(text.as_str()),
                    _ => None,
                })
                .unwrap();
            let last_user_pos = request
                .messages
                .iter()
                .rposition(|message| matches!(
                    message,
                    vf_harness::kernel::model::Message::User { images, .. } if images.is_empty()
                ))
                .unwrap_or(0);
            let done_slice = if text.starts_with("look:") {
                &request.messages[last_user_pos..]
            } else {
                &request.messages[..]
            };
            if done_slice.iter().any(|message| {
                matches!(
                    message,
                    vf_harness::kernel::model::Message::ToolResult { .. }
                )
            }) {
                return Ok(ModelTurn {
                    text: "done".into(),
                    ..Default::default()
                });
            }
            if let Some(blob_hash) = text.strip_prefix("look:") {
                return Ok(ModelTurn {
                    tool_calls: vec![ToolCallReq {
                        call_id: "look-call".into(),
                        name: "look_image".into(),
                        args: json!({"blob_hash": blob_hash}),
                        thought: None,
                    }],
                    ..Default::default()
                });
            }
            Ok(ModelTurn {
                tool_calls: vec![ToolCallReq {
                    call_id: "image-call".into(),
                    name: "generate_image".into(),
                    args: json!({"prompt": text}),
                    thought: None,
                }],
                ..Default::default()
            })
        })
    }
}

/// Three byte characters fill the provenance limit to its last two bytes.
fn large_provenance() -> Value {
    json!({"text": "雪".repeat((256 * 1024 - 11) / 3)})
}

fn recipe(name: &str) -> Value {
    json!({"recipe_name": name, "text": name.repeat(4096)})
}

struct ImageTool(ToolSpec);

impl Tool for ImageTool {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::ok("image requested") })
    }

    fn call_with_extras<'a>(
        &'a self,
        args: Value,
        _: &'a ToolCtx,
        _: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)> {
        Box::pin(async move {
            if args["prompt"].as_str() == Some("invalid") {
                return (ToolOutput::error("invalid prompt"), StatePatch::default(), ToolExtras::default());
            }
            let item = |label: Option<&str>, prompt: &str, provenance| vf_harness_proto::jobs::VfImageItem {
                label: label.map(Into::into), request: json!({"prompt": prompt}), input_blob: None, provenance, display: None,
            };
            let items = match args["prompt"].as_str() {
                Some("partial") => vec![item(Some("Cell 1"), "completed", Value::Null), item(Some("Cell 2"), "restarted", Value::Null)],
                Some("large") => vec![item(None, "large", large_provenance())],
                Some("provenance-too-large") => vec![item(None, "completed", json!({"text": "p".repeat(256 * 1024)}))],
                Some("batch-too-large") => vec![item(None, "completed", large_provenance()); 16],
                Some("twins") => vec![item(None, "completed", recipe("A")), item(None, "completed", recipe("B"))],
                Some("recipe-c") => vec![item(None, "completed", recipe("C"))],
                Some("display-non-object") => vec![vf_harness_proto::jobs::VfImageItem {
                    label: None, request: json!({"prompt": "completed"}), input_blob: None, provenance: Value::Null,
                    display: Some(json!("not-an-object")),
                }],
                Some("display-too-large") => vec![vf_harness_proto::jobs::VfImageItem {
                    label: None, request: json!({"prompt": "completed"}), input_blob: None, provenance: Value::Null,
                    display: Some(json!({"pad": "x".repeat(1025)})),
                }],
                _ => vec![vf_harness_proto::jobs::VfImageItem {
                    label: None, request: args, input_blob: None, provenance: Value::Null, display: None,
                }],
            };
            (
                ToolOutput::ok("image requested"),
                StatePatch::default(),
                ToolExtras {
                    attachments: Vec::new(),
                    backend_task: Some(BackendTaskSpec::VfImage {
                        idempotency_key: "image-request".into(),
                        endpoint_path: IMAGE_JOBS_PATH.into(),
                        items,
                        summary_header: None,
                    }),
                },
            )
        })
    }
}

struct LookTool(ToolSpec);

impl Tool for LookTool {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::ok("looked") })
    }

    fn call_with_extras<'a>(
        &'a self,
        args: Value,
        _: &'a ToolCtx,
        _: Option<&'a StateSnapshot>,
    ) -> BoxFuture<'a, (ToolOutput, StatePatch, ToolExtras)> {
        Box::pin(async move {
            let blob_hash = args["blob_hash"].as_str().unwrap_or_default().to_string();
            (
                ToolOutput::ok("Inspected #1"),
                StatePatch::default(),
                ToolExtras {
                    attachments: vec![vf_harness_proto::tree::ToolAttachment {
                        blob_hash,
                        mime: "image/png".into(),
                        audience: vf_harness_proto::tree::AttachmentAudience::ModelOnly,
                        meta: None,
                        summary: None,
                    }],
                    backend_task: None,
                },
            )
        })
    }
}

fn start(path: &Path, stub: Stub) -> SessionKernel {
    let mut items = builtin::core_contributions_with_memory(PermissionMode::FullAccess, false);
    items.push(Contribution { origin: Origin::UserGlobal, plugin_id: "image".into(), order: 0,
        item: Item::Tool(Arc::new(ImageTool(ToolSpec { name: "generate_image".into(),
            description: "Generate an image".into(),
            parameters: json!({"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}),
            class: ExecClass::Plugin,
        }))),
    });
    items.push(Contribution { origin: Origin::UserGlobal, plugin_id: "image".into(), order: 1,
        item: Item::Tool(Arc::new(LookTool(ToolSpec { name: "look_image".into(),
            description: "Inspect an image".into(),
            parameters: json!({"type": "object", "properties": {"blob_hash": {"type": "string"}}, "required": ["blob_hash"]}),
            class: ExecClass::Plugin,
        }))),
    });
    SessionKernel::start(KernelConfig {
        data_dir: path.join("data"),
        model: Arc::new(stub),
        registry: Arc::new(Registry::new(items)),
        streams: None,
        log_poll: None,
    })
    .unwrap()
}

async fn new_session(kernel: &SessionKernel, dir: &Path) -> SessionAddr {
    std::fs::create_dir_all(dir).unwrap();
    kernel
        .open(dir.to_path_buf(), HostInjection::default())
        .await
        .unwrap()
}

async fn begin(kernel: &SessionKernel, addr: &SessionAddr, prompt: &str) -> EventStream {
    let stream = kernel.subscribe(addr, Cursor::Live).unwrap();
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId(format!("image-test-{prompt}")),
            content: vec![ContentPart::Text {
                text: prompt.into(),
            }],
            expected_head: None,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    stream
}

async fn wait_for(events: &mut EventStream, condition: impl Fn(&ServerEvent) -> bool) {
    loop {
        let event = events
            .next()
            .await
            .expect("image task event stream closed")
            .ev;
        if condition(&event) {
            return;
        }
    }
}

fn query() -> ReceiptQuery {
    ReceiptQuery {
        before_ms: None, before_task_id: None, include_global: false,
        before_node_id: None,
        tool_name: Some("generate_image".into()),
        status: None,
        pinned_only: false, with_attachments: false,
        limit: 100,
        session_uid: None,
    }
}

#[tokio::test(start_paused = true)]
async fn image_jobs_emit_progress_store_assets_and_forward_cancel() {
    let dir = tempfile::tempdir().unwrap();
    let (server, state) = stub();
    let kernel = start(dir.path(), server);
    let addr = new_session(&kernel, &dir.path().join("one")).await;
    let mut events = begin(&kernel, &addr, "success").await;
    wait_for(&mut events, |event| {
        matches!(
            event,
            ServerEvent::RunProgress {
                stage: RunProgressStage::WaitingJob { .. },
                completed: Some(1),
                total: Some(3),
                ..
            }
        )
    })
    .await;
    wait_for(&mut events, |event| {
        matches!(
            event,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        )
    })
    .await;

    let receipt = kernel
        .plugin_receipts("image", &query())
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(receipt.status, "done");
    let image = &receipt.attachments[0];
    assert_eq!(image.meta, Some(json!({"ordinal":1,"result":{"seed":7},"provenance":null})));
    assert_eq!(
        kernel.blobs().get(&image.blob_hash).unwrap().unwrap().0,
        b"image bytes"
    );
    assert!(
        kernel
            .plugin_receipts("other", &query())
            .unwrap()
            .is_empty()
    );

    let second = new_session(&kernel, &dir.path().join("two")).await;
    let mut events = begin(&kernel, &second, "cancel").await;
    wait_for(&mut events, |event| {
        matches!(
            event,
            ServerEvent::RunProgress {
                stage: RunProgressStage::WaitingJob { .. },
                ..
            }
        )
    })
    .await;
    kernel
        .dispatch(KernelCommand::Cancel { addr: second })
        .await
        .unwrap();
    wait_for(&mut events, |event| {
        matches!(
            event,
            ServerEvent::RunState {
                phase: RunPhase::Aborted,
                ..
            }
        )
    })
    .await;
    assert_eq!(
        state
            .requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(method, id)| method == "cancel" && id == "cancel")
            .count(),
        1
    );
    let newest = kernel
        .plugin_receipts(
            "image",
            &ReceiptQuery {
                limit: 1,
                ..query()
            },
        )
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(newest.status, "failed");
    let older = kernel
        .plugin_receipts(
            "image",
            &ReceiptQuery {
                before_ms: Some(newest.created_ms),
                before_node_id: Some(newest.call_node_id),
                limit: 1,
                ..query()
            },
        )
        .unwrap();
    assert_eq!(older, [receipt]);
}

#[tokio::test(start_paused = true)]
async fn completed_submit_ack_loads_result_and_asset_by_job_id() {
    let dir = tempfile::tempdir().unwrap();
    let (server, state) = stub();
    let kernel = start(dir.path(), server);
    let addr = new_session(&kernel, &dir.path().join("workspace")).await;
    let mut events = begin(&kernel, &addr, "completed").await;
    wait_for(&mut events, |event| {
        matches!(
            event,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        )
    })
    .await;
    let receipts = kernel.plugin_receipts("image", &query()).unwrap();
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].status, "done");
    let image = &receipts[0].attachments[0];
    assert_eq!(image.meta.as_ref().unwrap()["result"]["seed"], 7);
    let snapshot = kernel.snapshot(&addr).unwrap();
    let result = snapshot
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult)
        .unwrap();
    assert_eq!(
        result.body,
        format!(
            "Image generated. 1024x768, seed 7, 21 steps, 320 ms, asset asset (blob {}), The prompt was trimmed.\n#1 seed 7",
            &image.blob_hash[..12],
        )
    );
    assert_eq!(
        kernel.blobs().get(&image.blob_hash).unwrap().unwrap().0,
        b"image bytes"
    );
    let requests = state.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].0, "submit");
    assert_eq!(requests[1], ("check".into(), "completed".into()));
}

#[tokio::test(start_paused = true)]
async fn failed_submit_ack_records_the_restarted_service_once() {
    let dir = tempfile::tempdir().unwrap();
    let (server, state) = stub();
    let kernel = start(dir.path(), server);
    let addr = new_session(&kernel, &dir.path().join("workspace")).await;
    let mut events = begin(&kernel, &addr, "restarted").await;
    wait_for(&mut events, |event| {
        matches!(
            event,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        )
    })
    .await;
    let receipts = kernel.plugin_receipts("image", &query()).unwrap();
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].status, "failed");
    assert!(receipts[0].attachments.is_empty());
    let snapshot = kernel.snapshot(&addr).unwrap();
    let result = snapshot
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::ToolResult)
        .unwrap();
    assert_eq!(
        result.body,
        "Image generation stopped because the image service restarted."
    );
    let requests = state.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].0, "submit");
    assert_eq!(requests[1], ("check".into(), "restarted".into()));
}

#[tokio::test(start_paused = true)]
async fn unreachable_service_stops_after_twelve_consecutive_retries() {
    let dir = tempfile::tempdir().unwrap();
    let (server, state) = stub();
    let kernel = start(dir.path(), server);
    let addr = new_session(&kernel, &dir.path().join("workspace")).await;
    let mut events = begin(&kernel, &addr, "offline").await;
    wait_for(&mut events, |event| {
        matches!(
            event,
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            }
        )
    })
    .await;
    let receipts = kernel.plugin_receipts("image", &query()).unwrap();
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].status, "failed");
    let snapshot = kernel.snapshot(&addr).unwrap();
    assert!(
        snapshot
            .nodes
            .iter()
            .any(|node| node.kind == NodeKind::ToolResult
                && node.body == "image service unreachable")
    );
    assert_eq!(
        state
            .requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(method, _)| method == "check")
            .count(),
        12
    );
}

fn seed_interrupted_task(
    dir: &Path,
    addr: &SessionAddr,
    remote_id: Option<&str>,
    cancelled: bool,
) -> i64 {
    seed_interrupted_batch(dir, addr, remote_id, cancelled, json!({"idempotency_key": "persisted-key", "prompt": "completed"}))
}

fn seed_interrupted_batch(
    dir: &Path,
    addr: &SessionAddr,
    remote_id: Option<&str>,
    cancelled: bool,
    request: Value,
) -> i64 {
    let mut conn = db::open(&dir.join("data/harness.sqlite")).unwrap();
    db::write_tx(&mut conn, |tx| {
        let session: i64 = tx.query_row("SELECT id FROM session WHERE uid=?1", [&addr.session], |row| row.get(0))?;
        tx.execute("INSERT INTO node(session_id,kind,call_id,meta_json,created_ms)
            VALUES (?1,'tool_call','prior','{\"tool\":\"other\"}',1)", [session])?;
        let prior = tx.last_insert_rowid();
        tx.execute("INSERT INTO node(session_id,parent_id,kind,call_id,meta_json,created_ms)
            VALUES (?1,?2,'tool_call','recovered','{\"tool\":\"generate_image\"}',1)", params![session, prior])?;
        let call = tx.last_insert_rowid();
        tx.execute("INSERT INTO node(session_id,parent_id,kind,call_node_id,call_id,body,created_ms)
            VALUES (?1,?2,'tool_result',?3,'prior','prior result',1)", params![session, call, prior])?;
        let head = tx.last_insert_rowid();
        tx.execute("UPDATE branch SET head_node_id=?3 WHERE session_id=?1 AND id=?2", params![session, addr.branch, head])?;
        tx.execute("INSERT INTO run(session_id,branch_id,owner,epoch,tail_node_id,status,updated_ms,lock_protocol)
            VALUES (?1,?2,'former-host',1,?3,'running',1,?4)", params![session, addr.branch, head, db::WRITE_LOCK_PROTOCOL])?;
        let run = tx.last_insert_rowid();
        tx.execute("INSERT INTO exec(call_node_id,run_id,class,state,lock_protocol) VALUES (?1,?2,'plugin','intent',?3)",
            params![call, run, db::WRITE_LOCK_PROTOCOL])?;
        tx.execute("INSERT INTO backend_task VALUES (?1,?2,'former-host','image','loopback-fixture',?3,?4,?5,1)",
            params![call, run, request.to_string(), remote_id, cancelled])?;
        Ok(head)
    }).unwrap()
}

#[tokio::test(start_paused = true)]
async fn restarting_a_multi_tool_turn_appends_after_the_prior_result() {
    for (remote_id, cancelled, expected) in [
        (
            Some("restarted"),
            false,
            "Image generation stopped because the image service restarted.",
        ),
        (None, false, "Image generated."),
        (Some("completed"), true, "Image generated."),
        (None, true, "image task cancelled"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (server, state) = stub();
        let kernel = start(dir.path(), server.clone());
        let addr = new_session(&kernel, &dir.path().join("workspace")).await;
        let after = kernel.snapshot(&addr).unwrap().last_seq;
        drop(kernel);
        let former_head = seed_interrupted_task(dir.path(), &addr, remote_id, cancelled);

        let kernel = start(dir.path(), server);
        let mut events = kernel.subscribe(&addr, Cursor::After(after)).unwrap();
        wait_for(&mut events, |event| {
            matches!(event, ServerEvent::NodeCommitted { node, .. }
            if node.kind == NodeKind::ToolResult && node.body.starts_with(expected))
        })
        .await;
        let rows = kernel.plugin_receipts("image", &query()).unwrap();
        assert_eq!(rows.len(), 1);
        let snapshot = kernel.snapshot(&addr).unwrap();
        let results = snapshot
            .nodes
            .iter()
            .filter(|node| node.kind == NodeKind::ToolResult)
            .collect::<Vec<_>>();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].body, "prior result");
        assert_eq!(results[1].parent_id, Some(former_head));
        assert_eq!(snapshot.head, Some(results[1].id));
        assert!(snapshot.run.is_none());

        let requests = state.requests.lock().unwrap();
        match remote_id {
            Some(id) if cancelled => {
                assert_eq!(
                    requests.as_slice(),
                    &[("cancel".into(), id.into()), ("check".into(), id.into())]
                );
                assert_eq!(rows[0].attachments[0].meta.as_ref().unwrap()["result"]["seed"], 7);
            }
            Some(id) => assert_eq!(requests.as_slice(), &[("check".into(), id.into())]),
            None if cancelled => assert!(requests.is_empty()),
            None => {
                assert_eq!(
                    requests.as_slice(),
                    &[
                        ("submit".into(), "persisted-key".into()),
                        ("check".into(), "completed".into())
                    ]
                );
                assert_eq!(rows[0].attachments[0].meta.as_ref().unwrap()["result"]["seed"], 7);
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn resuming_a_conversation_skips_the_pending_recovery_without_a_second_result() {
    let dir = tempfile::tempdir().unwrap();
    let (server, state) = stub();
    let kernel = start(dir.path(), server.clone());
    let addr = new_session(&kernel, &dir.path().join("workspace")).await;
    let after = kernel.snapshot(&addr).unwrap().last_seq;
    drop(kernel);
    seed_interrupted_task(dir.path(), &addr, Some("race"), false);

    let kernel = start(dir.path(), server);
    let mut events = kernel.subscribe(&addr, Cursor::After(after)).unwrap();
    state.check_arrived.notified().await;
    kernel
        .dispatch(KernelCommand::Prompt {
            addr: addr.clone(),
            op: OpId("resume-image".into()),
            content: vec![ContentPart::Text {
                text: "Continue".into(),
            }],
            expected_head: kernel.snapshot(&addr).unwrap().head,
            turn_key: None,
            plan_implement: false,
        })
        .await
        .unwrap();
    let conn = db::open(&dir.path().join("data/harness.sqlite")).unwrap();
    let cancelled: bool = conn
        .query_row("SELECT cancel FROM backend_task", [], |row| row.get(0))
        .unwrap();
    assert!(cancelled);

    state.release_check.notify_one();
    let (mut recovered_job_ended, mut new_run_ended) = (false, false);
    while !recovered_job_ended || !new_run_ended {
        match events
            .next()
            .await
            .expect("image task event stream closed")
            .ev
        {
            ServerEvent::JobUpdated { job, .. } if job.ended_ms.is_some() => {
                recovered_job_ended = true
            }
            ServerEvent::RunState {
                phase: RunPhase::Done,
                ..
            } => new_run_ended = true,
            _ => {}
        }
    }
    let snapshot = kernel.snapshot(&addr).unwrap();
    let recovered = snapshot
        .nodes
        .iter()
        .filter(|node| {
            node.call_id.as_deref() == Some("recovered")
                && matches!(
                    node.kind,
                    NodeKind::ToolResult | NodeKind::SkippedToolResult
                )
        })
        .collect::<Vec<_>>();
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].kind, NodeKind::SkippedToolResult);
    assert!(
        kernel
            .plugin_receipts("image", &query())
            .unwrap()
            .is_empty()
    );
    let pending: u32 = conn
        .query_row("SELECT count(*) FROM backend_task", [], |row| row.get(0))
        .unwrap();
    assert_eq!(pending, 0);
}

async fn run_to_done(kernel: &SessionKernel, addr: &SessionAddr, prompt: &str) {
    let mut events = begin(kernel, addr, prompt).await;
    wait_for(&mut events, |event| matches!(event, ServerEvent::RunState { phase: RunPhase::Done, .. })).await;
}

fn image_result(kernel: &SessionKernel, addr: &SessionAddr, call_id: &str) -> vf_harness_proto::tree::Node {
    kernel.snapshot(addr).unwrap().nodes.into_iter()
        .find(|node| node.kind == NodeKind::ToolResult && node.call_id.as_deref() == Some(call_id))
        .unwrap()
}

/// The first cell of a two cell batch finishes and the second fails. The failed result keeps the
/// finished image, its ordinal and its receipt on the live path and after a restart.
#[tokio::test(start_paused = true)]
async fn a_failed_batch_keeps_its_finished_images_on_live_and_recovered_commits() {
    for recovered in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let (server, _) = stub();
        let mut kernel = start(dir.path(), server.clone());
        let addr = new_session(&kernel, &dir.path().join("workspace")).await;
        let call_id = if recovered {
            let after = kernel.snapshot(&addr).unwrap().last_seq;
            drop(kernel);
            seed_interrupted_batch(dir.path(), &addr, None, false, json!({"items": [
                {"label": "Cell 1", "request": {"prompt": "completed", "idempotency_key": "cell-1"}},
                {"label": "Cell 2", "request": {"prompt": "restarted", "idempotency_key": "cell-2"}},
            ], "summary_header": null, "outputs": []}));
            kernel = start(dir.path(), server);
            let mut events = kernel.subscribe(&addr, Cursor::After(after)).unwrap();
            wait_for(&mut events, |event| matches!(event, ServerEvent::NodeCommitted { node, .. }
                if node.kind == NodeKind::ToolResult && node.call_id.as_deref() == Some("recovered"))).await;
            "recovered"
        } else {
            run_to_done(&kernel, &addr, "partial").await;
            "image-call"
        };
        let result = image_result(&kernel, &addr, call_id);
        let meta = result.meta.as_ref().unwrap();
        assert_eq!((meta["is_error"].clone(), meta["status"].clone()), (json!(true), json!("failed")), "{recovered}");
        assert_eq!(result.body, "#1 seed 7 · Cell 1\nImage generation stopped because the image service restarted.");
        assert_eq!(meta["attachment_meta"]["attachment:000"]["ordinal"], 1, "{recovered}");
        assert_eq!(result.blobs.len(), 1, "{recovered}");
        let receipts = kernel.plugin_receipts("image", &ReceiptQuery { tool_name: None, ..query() }).unwrap();
        let [receipt] = receipts.as_slice() else { panic!("{recovered}: {receipts:?}") };
        assert_eq!(receipt.status, "failed");
        assert_eq!(receipt.attachments.len(), 1);
        assert_eq!(receipt.attachments[0].blob_hash, result.blobs[0].content_hash);
        assert_eq!(receipt.attachments[0].meta.as_ref().unwrap()["ordinal"], 1);
        assert_eq!(receipt.summary["task"], json!({
            "total": 2,
            "done": 1,
            "cancelled": false,
            "error": "Image generation stopped because the image service restarted.",
        }), "{recovered}");
    }
}

#[tokio::test(start_paused = true)]
async fn backend_task_receipts_record_generic_task_summary_for_all_outcomes() {
    let dir = tempfile::tempdir().unwrap();
    let (server, _) = stub();
    let kernel = start(dir.path(), server);

    // 1. Successful batch records done == total and omits error.
    let ok_addr = new_session(&kernel, &dir.path().join("ok")).await;
    run_to_done(&kernel, &ok_addr, "completed").await;
    let ok = kernel.plugin_receipts("image", &ReceiptQuery { limit: 1, ..query() }).unwrap().pop().unwrap();
    assert_eq!(ok.summary["task"], json!({"total": 1, "done": 1, "cancelled": false}));

    // 2. Partial failure batch records done < total with error.
    let partial_addr = new_session(&kernel, &dir.path().join("partial")).await;
    run_to_done(&kernel, &partial_addr, "partial").await;
    let partial = kernel.plugin_receipts("image", &ReceiptQuery { limit: 1, ..query() }).unwrap().pop().unwrap();
    assert_eq!(partial.summary["task"], json!({
        "total": 2, "done": 1, "cancelled": false,
        "error": "Image generation stopped because the image service restarted.",
    }));

    // 3. Zero-output failure records done == 0 with error.
    let zero_addr = new_session(&kernel, &dir.path().join("zero")).await;
    run_to_done(&kernel, &zero_addr, "restarted").await;
    let zero = kernel.plugin_receipts("image", &ReceiptQuery { limit: 1, ..query() }).unwrap().pop().unwrap();
    assert_eq!(zero.summary["task"], json!({
        "total": 1, "done": 0, "cancelled": false,
        "error": "Image generation stopped because the image service restarted.",
    }));

    // 4. User-cancelled batch records cancelled == true and omits error.
    let cancel_addr = new_session(&kernel, &dir.path().join("cancel")).await;
    let mut events = begin(&kernel, &cancel_addr, "cancel").await;
    wait_for(&mut events, |event| matches!(event, ServerEvent::RunProgress { stage: RunProgressStage::WaitingJob { .. }, .. })).await;
    kernel.dispatch(KernelCommand::Cancel { addr: cancel_addr.clone() }).await.unwrap();
    wait_for(&mut events, |event| matches!(event, ServerEvent::RunState { phase: RunPhase::Aborted, .. })).await;
    let cancelled = kernel.plugin_receipts("image", &ReceiptQuery { limit: 1, ..query() }).unwrap().pop().unwrap();
    assert_eq!(cancelled.summary["task"], json!({"total": 1, "done": 0, "cancelled": true}));

    // 5. Validation error without a backend_task omits summary.task.
    let invalid_addr = new_session(&kernel, &dir.path().join("invalid")).await;
    run_to_done(&kernel, &invalid_addr, "invalid").await;
    let invalid = kernel.plugin_receipts("image", &ReceiptQuery { limit: 1, ..query() }).unwrap().pop().unwrap();
    assert_eq!(invalid.status, "failed");
    assert!(invalid.summary.get("task").is_none(), "{:?}", invalid.summary);
}

/// A full provenance with a full result stores its image and keeps its result node small. A refused result
/// spends no ordinal.
#[tokio::test(start_paused = true)]
async fn image_metadata_fits_the_result_and_provenance_limits_without_spending_ordinals() {
    let dir = tempfile::tempdir().unwrap();
    let (server, _) = stub();
    let kernel = start(dir.path(), server);
    let refused = new_session(&kernel, &dir.path().join("refused")).await;
    run_to_done(&kernel, &refused, "oversized").await;
    let result = image_result(&kernel, &refused, "image-call");
    assert_eq!(result.body, "image result metadata exceeds 256 KiB");
    assert!(result.blobs.is_empty());

    let stored = new_session(&kernel, &dir.path().join("stored")).await;
    run_to_done(&kernel, &stored, "large").await;
    let result = image_result(&kernel, &stored, "image-call");
    assert_eq!(result.meta.as_ref().unwrap()["is_error"], false, "{}", result.body);
    assert_eq!(result.blobs.len(), 1);
    let receipt = kernel.plugin_receipts("image", &ReceiptQuery { limit: 1, ..query() }).unwrap().pop().unwrap();
    let meta = receipt.attachments[0].meta.as_ref().unwrap();
    assert_eq!(meta["ordinal"], 1, "the refused image spent no ordinal");
    assert_eq!(meta["provenance"], large_provenance());
    assert_eq!(meta["result"]["note"].as_str().unwrap().len(), 256 * 1024 - 32);
    let node_meta = result.meta.unwrap();
    assert_eq!(node_meta["attachment_meta"], json!({"attachment:000": {"ordinal": 1}}));
    assert!(node_meta.to_string().len() < 1024, "{node_meta}");

    // An archive carries the metadata, and the imported node is as small as the source.
    let archive = kernel.export_session(&stored.session).unwrap();
    let imported = kernel.import_session(dir.path().join("stored"), &archive).unwrap();
    let copy = image_result(&kernel, &imported, "image-call");
    assert_eq!(copy.meta.unwrap()["attachment_meta"], node_meta["attachment_meta"]);
    let db = rusqlite::Connection::open(dir.path().join("data/harness.sqlite")).unwrap();
    let copied: String = db.query_row("SELECT meta_json FROM node_blob_meta WHERE node_id=?1", [copy.id], |row| row.get(0)).unwrap();
    assert_eq!(&serde_json::from_str::<Value>(&copied).unwrap(), meta);

    // Metadata without an ordinal leaves nothing in the imported node.
    db.execute("UPDATE node_blob_meta SET meta_json='{\"note\":1}' WHERE node_id=?1", [result.id]).unwrap();
    let archive = kernel.export_session(&stored.session).unwrap();
    let imported = kernel.import_session(dir.path().join("stored"), &archive).unwrap();
    let copy = image_result(&kernel, &imported, "image-call");
    assert!(copy.meta.unwrap().get("attachment_meta").is_none());
    let copied: String = db.query_row("SELECT meta_json FROM node_blob_meta WHERE node_id=?1", [copy.id], |row| row.get(0)).unwrap();
    assert_eq!(copied, r#"{"note":1}"#);
}

#[tokio::test(start_paused = true)]
async fn oversized_provenance_and_batches_never_reach_the_image_service() {
    let dir = tempfile::tempdir().unwrap();
    let (server, state) = stub();
    let kernel = start(dir.path(), server);
    for (prompt, message) in [
        ("provenance-too-large", "image provenance exceeds 256 KiB"),
        ("batch-too-large", "image batch exceeds 4 MiB"),
    ] {
        let addr = new_session(&kernel, &dir.path().join(prompt)).await;
        run_to_done(&kernel, &addr, prompt).await;
        let result = image_result(&kernel, &addr, "image-call");
        assert_eq!(result.meta.as_ref().unwrap()["is_error"], true);
        assert_eq!(result.body, message);
    }
    assert!(state.requests.lock().unwrap().is_empty());
}

/// The service returns the same bytes for each request, so every image has one content hash.
#[tokio::test(start_paused = true)]
async fn equal_images_keep_the_provenance_of_their_own_recipe() {
    let dir = tempfile::tempdir().unwrap();
    let (server, _) = stub();
    let kernel = start(dir.path(), server);
    for prompt in ["twins", "recipe-c"] {
        let addr = new_session(&kernel, &dir.path().join(prompt)).await;
        run_to_done(&kernel, &addr, prompt).await;
    }
    let receipts = kernel.plugin_receipts("image", &query()).unwrap();
    let images: Vec<_> = receipts.iter().rev().flat_map(|receipt| &receipt.attachments).collect();
    assert_eq!(images.len(), 3);
    for (image, name) in images.iter().zip(["A", "B", "C"]) {
        assert_eq!(image.blob_hash, images[0].blob_hash);
        assert_eq!(image.meta.as_ref().unwrap()["provenance"], recipe(name));
    }
}

#[tokio::test(start_paused = true)]
async fn invalid_display_metadata_is_rejected_before_running_backend_task() {
    let dir = tempfile::tempdir().unwrap();
    let (server, state) = stub();
    let kernel = start(dir.path(), server);

    let bad_type = new_session(&kernel, &dir.path().join("bad-type")).await;
    run_to_done(&kernel, &bad_type, "display-non-object").await;
    let result = image_result(&kernel, &bad_type, "image-call");
    assert_eq!(result.meta.as_ref().unwrap()["is_error"], true);
    assert!(result.body.contains("JSON object"), "{}", result.body);

    let too_large = new_session(&kernel, &dir.path().join("too-large")).await;
    run_to_done(&kernel, &too_large, "display-too-large").await;
    let result = image_result(&kernel, &too_large, "image-call");
    assert_eq!(result.meta.as_ref().unwrap()["is_error"], true);
    assert!(result.body.contains("1 KiB"), "{}", result.body);

    assert!(state.requests.lock().unwrap().is_empty());
}

#[tokio::test(start_paused = true)]
async fn model_only_tool_attachment_stays_out_of_media_receipts_and_user_stream() {
    let dir = tempfile::tempdir().unwrap();
    let (server, state) = stub();
    let kernel = start(dir.path(), server);
    let addr = new_session(&kernel, &dir.path().join("workspace")).await;

    run_to_done(&kernel, &addr, "completed").await;
    let media_query = ReceiptQuery { with_attachments: true, tool_name: None, ..query() };
    let receipts_before = kernel.plugin_receipts("image", &media_query).unwrap();
    assert_eq!(receipts_before.len(), 1);
    assert_eq!(receipts_before[0].attachments.len(), 1);
    let blob_hash = receipts_before[0].attachments[0].blob_hash.clone();
    assert_eq!(receipts_before[0].attachments[0].meta.as_ref().unwrap()["ordinal"], 1);

    let mut look_events = begin(&kernel, &addr, &format!("look:{blob_hash}")).await;
    let mut media_patches = Vec::new();
    loop {
        let ev = look_events.next().await.expect("event stream open").ev;
        if let ServerEvent::PluginViewPatch(patch) = &ev
            && !patch.media_receipts.is_empty()
        {
            media_patches.push(patch.media_receipts.clone());
        }
        if matches!(ev, ServerEvent::RunState { phase: RunPhase::Done, .. }) {
            break;
        }
    }
    assert!(media_patches.is_empty(), "ModelOnly attachment must not broadcast media_receipts patches");

    // 1. receipts.media count, attachment count and #1 ownership stay unchanged.
    let receipts_after = kernel.plugin_receipts("image", &media_query).unwrap();
    assert_eq!(receipts_after.len(), receipts_before.len());
    assert_eq!(receipts_after[0].attachments.len(), 1);
    assert_eq!(receipts_after[0].attachments[0].blob_hash, blob_hash);
    assert_eq!(receipts_after[0].attachments[0].meta.as_ref().unwrap()["ordinal"], 1);

    // 2. User-facing snapshot (include_model_only=false) hides the ModelOnly attachment.
    let look_result = image_result(&kernel, &addr, "look-call");
    assert_eq!(look_result.meta.as_ref().unwrap()["is_error"], false, "{}", look_result.body);
    assert!(look_result.blobs.is_empty());

    // 3. The model path receives the ModelOnly image bytes.
    let seen = state.model_images.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0], b"image bytes");
}
