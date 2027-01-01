//! End-to-end integration tests for `vf_serve::native::{NativeContextStore, NativeImages}`
//! running over real HTTP/WebSocket loopback and Apple MLX / Metal GPU execution.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::{SinkExt, StreamExt};
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Message, client::IntoClientRequest},
};
use vesperforge::{
    context_store::{
        BlockKey, KeyDomain,
        key::ATTENTION_TOKENS,
        ring::{CaptureTicket, Enqueue, WriteBehindRing},
        segment::PAGE_BYTES,
    },
    image_job::{EncodeFormat, ImageFrame},
    protocol::{
        ReplaySeg, ReplaySegKind, SemanticEvent as E, StopReason, UpscaleModelKind,
    },
    upscale::{
        Arch, arch_of,
        pth::{self, DType, synth},
        synthetic_checkpoint,
    },
};
use vesperforge::{
    precision::{Plan, PrecisionMode},
    text_engine::{LaneSpec, Opened, Readout, SessionOpen},
};
use vf_serve::{
    App,
    backend::{
        ContextScope, ContextStoreBackend, Fault, LaneBudget, Memory, Model, PreparedText, Result,
        TextEngineBackend, TextRequest, TextRun, TextStep,
    },
    config::Config,
    coordinator::{Coordinator, TextOptions},
    governor::DualGateBudget,
    native::{NativeContextStore, NativeImages},
};

mod support;

fn gradient_png(w: u32, h: u32, alpha: bool) -> Vec<u8> {
    let c = if alpha { 4 } else { 3 };
    let mut px = Vec::with_capacity((w * h * c) as usize);
    for y in 0..h {
        for x in 0..w {
            px.push((x * 255 / w.max(1)) as u8);
            px.push((y * 255 / h.max(1)) as u8);
            px.push(((x * 7 + y * 13) % 256) as u8);
            if alpha {
                px.push(if (x / 6 + y / 6) % 2 == 0 { 255 } else { 96 });
            }
        }
    }
    let frame = if alpha {
        ImageFrame::from_rgba8(w, h, px).unwrap()
    } else {
        ImageFrame::from_rgb8(w, h, px).unwrap()
    };
    frame.encode(EncodeFormat::Png, 1.0).unwrap()
}

struct ContextProbeBackend {
    store: Arc<NativeContextStore>,
    ring: Arc<WriteBehindRing>,
    tip_hits: Arc<Mutex<Vec<(ContextScope, bool)>>>,
    captured_tips: Arc<Mutex<Vec<(ContextScope, [u8; 32])>>>,
}

impl TextEngineBackend for ContextProbeBackend {
    fn models(&self) -> Vec<Model> {
        vec![Model {
            id: "ctx-probe".into(),
            max_position_embeddings: 1_048_576,
        }]
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        if let Some(last) = request.history.last()
            && let Some(tip) = last.tip
        {
            let hit = request.context_store.contains_tip(&request.scope, &tip);
            self.tip_hits
                .lock()
                .unwrap()
                .push((request.scope.clone(), hit));
        }

        let domain = KeyDomain {
            weights: [0x11; 32],
            precision_plan: b"lossless",
            dialect: b"qwen4",
        };
        let mut tokens = [0_u32; ATTENTION_TOKENS as usize];
        for (idx, b) in request.id.bytes().enumerate() {
            tokens[idx % tokens.len()] = u32::from(b);
        }
        let record_id = domain.attention(None, ATTENTION_TOKENS, &tokens, &[]).unwrap();
        let payload = vec![0xA5_u8; PAGE_BYTES * 2];
        let ticket = CaptureTicket::default();
        match &request.scope {
            ContextScope::Durable => {
                let res = self.ring.try_enqueue(record_id, &payload, &ticket);
                assert!(matches!(res, Enqueue::Queued), "unexpected enqueue: {res:?}");
            }
            ContextScope::Ephemeral(scope_id) => {
                let eph = self.store.scope_ephemeral(scope_id)?;
                let res = self
                    .ring
                    .try_enqueue_ephemeral(&eph, record_id, &payload, &ticket);
                assert!(matches!(res, Enqueue::Queued), "unexpected eph enqueue: {res:?}");
            }
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !ticket.durable() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for F_NOCACHE write-behind durability"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        self.captured_tips
            .lock()
            .unwrap()
            .push((request.scope.clone(), record_id.key.0));

        Ok(PreparedText {

            vision_bytes: 0,
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: vec![1; 256],
                    context: None,
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Auto,
                    plan: Plan::EXACT,
                    mtp: false, dflash2: false,
                    qsa_paging: Default::default(),
                    snapshots: None, media: Vec::new() },
                readout: Readout { spec: request.sampling, mask: None },
                limit: 1,
            },
            budget: LaneBudget { base: 64 << 20, per_token: 1 << 10, step_tokens: 16, max_tokens: 257, growth_peak_per_token: 0, deepseek41: None, qsa_paged: None },
            run: Box::new(SingleStepRun { id: request.id, tip: record_id.key.0 }),
        })
    }
}

struct SingleStepRun {
    id: String,
    tip: [u8; 32],
}

impl TextRun for SingleStepRun {
    fn accept(&mut self, _: u32) -> Result<TextStep> {
        unreachable!("the response ends with its first token")
    }

    fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
        Ok(TextStep::Finished {
            events: vec![
                E::ResponseStarted {
                    response_id: self.id.clone(),
                    input_tokens: 256,
                    cached_tokens: 0,
                },
                E::OutputTextDelta {
                    item_index: 0,
                    text: "ok".into(),
                },
            ],
            terminal: E::Completed {
                output_tokens: 1,
                stop_reason: StopReason::EndTurn,
                replay_segments: vec![ReplaySeg {
                    kind: ReplaySegKind::Content,
                    token_ids: vec![42],
                    item_hash: [7; 32],
                }],
                tip_block_key: Some(self.tip),
            },
        })
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        Err(fault)
    }

    fn interrupt(&mut self) -> E {
        E::Interrupted {
            output_tokens: 0,
            rolled_back_to_turn_start: true,
        }
    }
}

fn count_ephemeral_segments(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            s.starts_with("ephemeral-") && s.ends_with(".seg")
        })
        .count()
}

#[tokio::test]
async fn native_context_store_and_native_images_end_to_end_over_loopback() {
    let dir = tempfile::tempdir().unwrap();
    let ctx_dir = dir.path().join("context-cache");
    let weights_dir = dir.path().join("weights");
    std::fs::create_dir_all(&weights_dir).unwrap();

    // 1. Write synthetic Real-ESRGAN x4v3 (.safetensors) & Real-CUGAN 2x (legacy 1001 .pth).
    let esrgan_path = weights_dir.join("realesr-general-x4v3.safetensors");
    let esrgan_ckpt =
        synthetic_checkpoint(arch_of(UpscaleModelKind::RealEsrganGeneralX4V3), 17, DType::F16);
    std::fs::write(
        &esrgan_path,
        pth::write_safetensors(&esrgan_ckpt, &Default::default()),
    )
    .unwrap();

    let cugan_path = weights_dir.join("up2x-latest-no-denoise.pth");
    let cugan_ckpt = synthetic_checkpoint(Arch::Cugan { scale: 2, pro: false }, 23, DType::F16);
    std::fs::write(
        &cugan_path,
        synth::torch_legacy(&synth::specs_of(&cugan_ckpt), false),
    )
    .unwrap();

    let mut upscale_models = BTreeMap::new();
    upscale_models.insert("real_esrgan_general_x4_v3".into(), esrgan_path);
    upscale_models.insert("real_cugan_2x".into(), cugan_path);
    let native_images = Arc::new(NativeImages::load(None, upscale_models).unwrap());

    // 2. Open NativeContextStore with encrypted ephemeral spill enabled.
    let native_ctx = Arc::new(NativeContextStore::open(&ctx_dir, true).unwrap());
    let ring = Arc::new(
        WriteBehindRing::with_capacity(native_ctx.durable().clone(), 16 * 1024 * 1024).unwrap(),
    );
    let tip_hits = Arc::new(Mutex::new(Vec::new()));
    let captured_tips = Arc::new(Mutex::new(Vec::new()));
    let text_backend = Arc::new(ContextProbeBackend {
        store: native_ctx.clone(),
        ring: ring.clone(),
        tip_hits: tip_hits.clone(),
        captured_tips: captured_tips.clone(),
    });

    let budget = DualGateBudget {
        metal_cap_bytes: 16 << 30,
        policy_cap_bytes: 24 << 30,
        os_reserve_bytes: 1 << 30,
        max_active_lanes: 8,
    };
    let device =
        Coordinator::with_text(
            budget,
            Duration::from_millis(200),
            || 16 << 30,
            Memory::default(),
            Memory::default(),
            TextOptions { stall_limit: Duration::from_secs(30) },
            || Ok(Box::new(support::Mock::new().0)),
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
    let config = Config {
        database: dir.path().join("serve.db"),
        websocket: true,
        ..Config::default()
    };
    let app = App::with_context(
        config,
        Some("native-e2e-token"),
        text_backend,
        native_images,
        device,
        native_ctx.clone(),
    )
    .await
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap();

    // 3. Durable HTTP /v1/responses chain hits NativeContextStore durable .seg!
    let r1: Value = client
        .post(format!("{base}/v1/responses"))
        .bearer_auth("native-e2e-token")
        .json(&json!({"model": "ctx-probe", "input": "turn-1"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r1["status"], "completed");

    let r2: Value = client
        .post(format!("{base}/v1/responses"))
        .bearer_auth("native-e2e-token")
        .json(&json!({
            "model": "ctx-probe",
            "input": "turn-2",
            "previous_response_id": r1["id"],
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r2["status"], "completed");
    assert_eq!(
        tip_hits.lock().unwrap().as_slice(),
        &[(ContextScope::Durable, true)]
    );
    assert!(!native_ctx.contains_tip(&ContextScope::Durable, &[0xFF; 32]));

    // 4. WebSocket store:false chain creates encrypted ephemeral-*.seg, hits on turn 2,
    //    and unlinks ciphertext + drops keys immediately upon WebSocket disconnect!
    let mut ws_req = format!("ws{}/v1/responses", &base[4..])
        .into_client_request()
        .unwrap();
    ws_req
        .headers_mut()
        .insert("Authorization", "Bearer native-e2e-token".parse().unwrap());
    let (mut ws, _) = connect_async(ws_req).await.unwrap();

    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "ctx-probe",
            "input": "eph-1",
            "store": false,
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut ws_resp_1_id = String::new();
    while let Some(Ok(Message::Text(txt))) = ws.next().await {
        let ev: Value = serde_json::from_str(&txt).unwrap();
        if ev["type"] == "response.completed" {
            ws_resp_1_id = ev["response"]["id"].as_str().unwrap().to_owned();
            break;
        }
    }
    assert!(!ws_resp_1_id.is_empty());
    assert_eq!(
        count_ephemeral_segments(&ctx_dir),
        1,
        "encrypted ephemeral-*.seg must exist while WS scope is open"
    );

    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "ctx-probe",
            "input": "eph-2",
            "previous_response_id": ws_resp_1_id,
            "store": false,
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    while let Some(Ok(Message::Text(txt))) = ws.next().await {
        let ev: Value = serde_json::from_str(&txt).unwrap();
        if ev["type"] == "response.completed" {
            break;
        }
    }
    let eph_scope = {
        let hits = tip_hits.lock().unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits[1].1, "ephemeral tip must hit while WS is connected");
        hits[1].0.clone()
    };
    let eph_tip = captured_tips
        .lock()
        .unwrap()
        .iter()
        .find(|(s, _)| *s == eph_scope)
        .map(|(_, t)| *t)
        .unwrap();
    assert!(native_ctx.durable().restore(BlockKey(eph_tip)).unwrap().is_none());

    ws.close(None).await.unwrap();
    drop(ws);
    tokio::time::timeout(Duration::from_secs(5), async {
        while count_ephemeral_segments(&ctx_dir) != 0
            || native_ctx.contains_tip(&eph_scope, &eph_tip)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("ephemeral-*.seg must be unlinked and invalidated after WS disconnect");

    // 5. Synchronous HTTP super-resolution via NativeImages (Real-ESRGAN x4v3 on Apple GPU).
    let rgb_png = gradient_png(36, 24, false);
    let sr_resp: Value = client
        .post(format!("{base}/vf/v1/images/upscale"))
        .bearer_auth("native-e2e-token")
        .json(&json!({
            "model": "real_esrgan_general_x4_v3",
            "input": format!("data:image/png;base64,{}", STANDARD.encode(&rgb_png)),
            "scale": 4,
            "tile_size": 20,
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let sr_bytes = STANDARD
        .decode(sr_resp["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    let sr_frame = ImageFrame::decode(&sr_bytes).unwrap();
    assert_eq!((sr_frame.width(), sr_frame.height(), sr_frame.channels()), (144, 96, 3));

    // 6. Asynchronous /vf/v1/image-jobs upscale with Real-CUGAN 2x RGBA + /vf/v1/assets/{id}.
    let rgba_png = gradient_png(30, 18, true);
    let job_created = client
        .post(format!("{base}/vf/v1/image-jobs"))
        .bearer_auth("native-e2e-token")
        .json(&json!({
            "operation": "upscale",
            "model": "real_cugan_2x",
            "input": format!("data:image/png;base64,{}", STANDARD.encode(&rgba_png)),
            "scale": 2,
            "tile_size": 24,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(job_created.status(), StatusCode::ACCEPTED);
    let job_body: Value = job_created.json().await.unwrap();
    let job_id = job_body["id"].as_str().unwrap().to_owned();

    let done_job = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let status: Value = client
                .get(format!("{base}/vf/v1/image-jobs/{job_id}"))
                .bearer_auth("native-e2e-token")
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if status["status"] == "completed" {
                return status;
            }
            assert_ne!(status["status"], "failed", "image job failed: {status}");
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .unwrap();
    let asset_id = done_job["asset_id"].as_str().unwrap();
    let asset_bytes = client
        .get(format!("{base}/vf/v1/assets/{asset_id}"))
        .bearer_auth("native-e2e-token")
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let cugan_frame = ImageFrame::decode(&asset_bytes).unwrap();
    assert_eq!(
        (cugan_frame.width(), cugan_frame.height(), cugan_frame.channels()),
        (60, 36, 4)
    );

    // 7. Reject mismatched scale and unconfigured synthesis backend cleanly.
    let bad_scale = client
        .post(format!("{base}/vf/v1/images/upscale"))
        .bearer_auth("native-e2e-token")
        .json(&json!({
            "model": "real_cugan_2x",
            "input": format!("data:image/png;base64,{}", STANDARD.encode(&rgb_png)),
            "scale": 4,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_scale.status(), StatusCode::BAD_REQUEST);

    let no_synth = client
        .post(format!("{base}/v1/images/generations"))
        .bearer_auth("native-e2e-token")
        .json(&json!({
            "model": "moss-image",
            "prompt": "harbor",
            "size": "1024x1024",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(no_synth.status(), StatusCode::NOT_IMPLEMENTED);

    drop(ring);
    app.begin_shutdown();
    server.abort();
}

struct TextServer {
    base: String,
    app: Arc<App>,
    server: tokio::task::JoinHandle<()>,
}

/// A server over the real checkpoint, with or without a context store in `context`.
async fn text_server(checkpoint: &std::path::Path, database: &std::path::Path, context: Option<&std::path::Path>)
    -> TextServer {
    let text = Arc::new(
        vf_serve::native::NativeText::load(vf_serve::config::TextModelConfig {
            id: "text".into(),
            checkpoint: checkpoint.to_path_buf(),
            lane_base_bytes: Some(1 << 30),
            lane_bytes_per_token: Some(1 << 20),
            lane_reserve_tokens: 4096,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        })
        .unwrap(),
    );
    let init = text.clone();
    let budget = DualGateBudget {
        metal_cap_bytes: 512 << 30,
        policy_cap_bytes: 512 << 30,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let device = Coordinator::with_text(
        budget,
        Duration::from_millis(200),
        || 512 << 30,
        text.resident_memory(),
        text.minimum_resident_memory(),
        TextOptions { stall_limit: Duration::from_secs(30) },
        move || init.start_device(None, None, 4),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let config = Config { database: database.to_path_buf(), websocket: true, ..Config::default() };
    let store = vf_serve::native::open_context_store(context, true, 0).unwrap();
    let app = App::with_context(config, Some("native-e2e-token"), text, Arc::new(vf_serve::native::NoImages),
        device, store)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    TextServer { base, app, server }
}

impl TextServer {
    async fn respond(&self, body: Value) -> Value {
        Client::new()
            .post(format!("{}/v1/responses", self.base))
            .bearer_auth("native-e2e-token")
            .json(&body)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap()
    }

    /// Drop every in-memory session, the device thread and the context store (its writer
    /// drains the queued records to disk first).
    async fn stop(self) {
        self.app.begin_shutdown();
        self.server.abort();
        let _ = self.server.await;
        self.app.drained().await;
        drop(self.app);
    }
}

fn cached(response: &Value) -> u64 {
    response["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap()
}

fn strip_item_ids(output: &Value) -> Value {
    let mut items = output.as_array().unwrap().clone();
    for item in &mut items {
        if let Some(obj) = item.as_object_mut() {
            obj.remove("id");
        }
    }
    Value::Array(items)
}

/// Needs a real checkpoint in `VESPERFORGE_TEST_TEXT_MODEL` (the loader accepts only the
/// real model geometry). Turn 1 writes its prompt snapshot. A new server without any live
/// session restores turn 2's history from the `.seg` files alone, prefills only the rest and
/// answers with the same tokens as a server without a context store. A `store: false`
/// WebSocket chain restores from its encrypted temporary segments the same way.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires external weights"]
async fn native_text_restores_history_from_disk_after_restart() {
    let checkpoint = std::env::var_os("VESPERFORGE_TEST_TEXT_MODEL")
        .expect("set VESPERFORGE_TEST_TEXT_MODEL to a checkpoint directory");
    let checkpoint = std::path::PathBuf::from(checkpoint);
    let dir = tempfile::tempdir().unwrap();
    let database = dir.path().join("serve.db");
    let context = dir.path().join("context");
    let long: String = (0..2500).map(|i| format!("Entry {i} has value {}. ", i * 7 % 13)).collect();
    let first = json!({"model": "text", "input": long, "max_output_tokens": 8, "temperature": 0});

    let server = text_server(&checkpoint, &database, Some(&context)).await;
    let r1 = server.respond(first.clone()).await;
    assert!(matches!(r1["status"].as_str(), Some("completed" | "incomplete")), "{r1}");
    assert_eq!(cached(&r1), 0);
    server.stop().await;
    assert!(std::fs::read_dir(&context).unwrap().any(|entry| {
        entry.unwrap().file_name().to_string_lossy().starts_with("context-")
    }));

    let second = json!({
        "model": "text", "input": "Which value does entry 5 have?", "previous_response_id": r1["id"],
        "max_output_tokens": 16, "temperature": 0,
    });
    let server = text_server(&checkpoint, &database, Some(&context)).await;
    let restored = server.respond(second.clone()).await;
    server.stop().await;
    let server = text_server(&checkpoint, &database, None).await;
    let reference = server.respond(second).await;

    assert!(matches!(restored["status"].as_str(), Some("completed" | "incomplete")), "{restored}");
    assert_eq!(strip_item_ids(&restored["output"]), strip_item_ids(&reference["output"]));
    assert_eq!(restored["usage"]["input_tokens"], reference["usage"]["input_tokens"]);
    assert_eq!(cached(&reference), 0);
    let input = restored["usage"]["input_tokens"].as_u64().unwrap();
    assert!(cached(&restored) > 0 && cached(&restored) < input, "restored {} of {input}", cached(&restored));

    // The same chain over one WebSocket with store:false in a fresh empty context directory,
    // proving turn 2 restores exclusively from encrypted ephemeral-*.seg segments.
    server.stop().await;
    let ws_context = dir.path().join("context-ws");
    let server = text_server(&checkpoint, &database, Some(&ws_context)).await;
    let mut request = format!("ws{}/v1/responses", &server.base[4..]).into_client_request().unwrap();
    request.headers_mut().insert("Authorization", "Bearer native-e2e-token".parse().unwrap());
    let (mut ws, _) = connect_async(request).await.unwrap();
    let mut completed = Vec::new();
    for body in [
        json!({"type": "response.create", "model": "text", "input": long, "store": false,
               "max_output_tokens": 8, "temperature": 0}),
        json!({"type": "response.create", "model": "text", "input": "Which value does entry 5 have?",
               "store": false, "max_output_tokens": 16, "temperature": 0}),
    ] {
        let mut body = body;
        if let Some(previous) = completed.last() {
            body["previous_response_id"] = json!(previous_id(previous));
        }
        ws.send(Message::Text(body.to_string().into())).await.unwrap();
        loop {
            let Message::Text(text) = ws.next().await.unwrap().unwrap() else { continue };
            let event: Value = serde_json::from_str(&text).unwrap();
            if matches!(event["type"].as_str(), Some("response.completed" | "response.incomplete")) {
                completed.push(event["response"].clone());
                break;
            }
            assert_ne!(event["type"], "response.failed", "{event}");
        }
    }
    assert_eq!(strip_item_ids(&completed[1]["output"]), strip_item_ids(&reference["output"]));
    assert!(cached(&completed[1]) > 0, "ephemeral ws restored 0 of {}", completed[1]["usage"]);
    assert!(count_ephemeral_segments(&ws_context) > 0);
    assert!(!std::fs::read_dir(&ws_context).unwrap().any(|entry| {
        entry.unwrap().file_name().to_string_lossy().starts_with("context-")
    }));
    ws.close(None).await.unwrap();
    server.stop().await;
}

fn previous_id(response: &Value) -> String {
    response["id"].as_str().unwrap().to_owned()
}
