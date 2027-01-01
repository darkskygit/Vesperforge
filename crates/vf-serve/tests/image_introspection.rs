use std::{
    fs::{self, File},
    os::{
        fd::AsRawFd,
        unix::fs::{PermissionsExt, symlink},
    },
    path::Path,
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use reqwest::{Client, StatusCode};
use rusqlite::Connection;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::{net::TcpListener, sync::mpsc as async_mpsc, task::JoinHandle};
use vf_serve::{
    App,
    admission::AdmissionConfig,
    backend::{
        Asset, Fault, ImageEngineBackend, ImageJob, ImageRun, ImageStage, Memory, NoContextStore,
        Prepared, Result,
    },
    config::{Config, ImageModelConfig},
    coordinator::{Coordinator, TextOptions},
    governor::DualGateBudget,
    native::{NativeImages, NoText},
    registry::ModelRegistry,
};

const JOBS: &str = "/vf/v1/image-jobs";
const GIB: u64 = 1 << 30;

fn budget() -> DualGateBudget {
    DualGateBudget {
        metal_cap_bytes: 64 * GIB,
        policy_cap_bytes: 64 * GIB,
        os_reserve_bytes: 8 * GIB,
        max_active_lanes: 4,
    }
}

async fn listen(app: &Arc<App>) -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    (
        base,
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() }),
    )
}

async fn get(client: &Client, base: &str, path: &str) -> Value {
    client
        .get(format!("{base}{path}"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap()
}

async fn plan(client: &Client, base: &str, body: Value) -> Value {
    client
        .post(format!("{base}{JOBS}/plan"))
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

fn job_count(path: &Path) -> i64 {
    Connection::open(path)
        .unwrap()
        .query_row("SELECT count(*) FROM image_jobs", [], |row| row.get(0))
        .unwrap()
}

async fn stop(app: Arc<App>, server: JoinHandle<()>) {
    app.begin_shutdown();
    server.abort();
    let _ = server.await;
    app.drained().await;
}

#[tokio::test]
async fn catalog_and_plan_use_native_capabilities_without_running_a_model() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let db = root.join("jobs.sqlite");
    let adapters = root.join("adapters");
    let tokenizer = root.join("tokenizer.json");
    let up = root.join("up.safetensors");
    fs::create_dir(&adapters).unwrap();
    fs::write(&up, "synthetic checkpoint").unwrap();
    fs::write(
        &tokenizer,
        json!({
            "version": "1.0",
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "vocab": {"[UNK]":0,"test":1}, "unk_token":"[UNK]"}
        })
        .to_string(),
    )
    .unwrap();
    let header = br#"{"__metadata__":{"trigger_words":"grain, film"}}"#;
    let mut adapter = (header.len() as u64).to_le_bytes().to_vec();
    adapter.extend_from_slice(header);
    fs::write(adapters.join("z.safetensors"), &adapter).unwrap();
    fs::write(adapters.join("a.safetensors"), &adapter).unwrap();
    fs::write(adapters.join("readme.txt"), "test").unwrap();
    symlink(&up, adapters.join("escape.safetensors")).unwrap();
    fs::create_dir(adapters.join("folder.safetensors")).unwrap();

    let mut settings = format!("database = {db:?}\n[models.up]\nkind = 'upscale'\npath = {up:?}\n");
    let text = root.join("text");
    fs::create_dir(&text).unwrap();
    settings.push_str(&format!("[models.text]\nkind = 'text'\npath = {text:?}\n"));
    for family in ["moss-image", "anima", "krea2", "h3-image"] {
        let model = root.join(family);
        let dit = model.join("transformer");
        let encoder = model.join("text_encoder");
        let vae = model.join("vae");
        for dir in [&dit, &encoder, &vae, &model.join("text_conditioner")] {
            fs::create_dir_all(dir).unwrap();
        }
        let class = match family {
            "anima" => "CosmosTransformer3DModel",
            "krea2" => "Krea2Transformer",
            _ => "Fixture",
        };
        fs::write(
            dit.join("config.json"),
            json!({"_class_name": class}).to_string(),
        )
        .unwrap();
        fs::write(
            vae.join("config.json"),
            json!({
                "latents_mean": vec![0.0; 24], "latents_std": vec![1.0; 24],
            })
            .to_string(),
        )
        .unwrap();
        settings.push_str(&format!(
            "[models.{family}]\nkind = {family:?}\nresidency_mode = 'staged'\npath = {model:?}\n             transformer = {dit:?}\ntext_encoder = {encoder:?}\nvae = {vae:?}\n             tokenizer = {tokenizer:?}\nt5_tokenizer = {tokenizer:?}\n"
        ));
        if family == "anima" {
            settings.push_str(&format!("lora_dir = {adapters:?}\n"));
        }
    }
    let config = Config::parse_toml(&settings).unwrap_or_else(|fault| panic!("{}", fault.message));
    let registry = ModelRegistry::from_config(&config).unwrap();
    let mut images = NativeImages::load(None, [("up".into(), up.clone())].into()).unwrap();
    for spec in registry.specs() {
        if spec.family == "moss-image" {
            images
                .add_moss_model(spec, &config.models[&spec.id], &budget())
                .unwrap();
        } else if matches!(spec.family.as_str(), "anima" | "krea2" | "h3-image") {
            images
                .add_staged_model(spec, &config.models[&spec.id], &budget())
                .unwrap();
        }
    }
    images.configure_budget(budget(), registry.specs().map(Arc::as_ref));
    let images = Arc::new(images);
    let device = Coordinator::with_multi_model(
        AdmissionConfig {
            budget: budget(),
            max_queued: 8,
            max_queue_bytes: 1 << 20,
            max_stall_ms: 1000,
            native_working_set_bytes: None,
        },
        Duration::from_millis(25),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(1),
        },
        registry.clone(),
        images.clone(),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let app = App::with_context_and_registry(
        config,
        None,
        Arc::new(NoText),
        images,
        device,
        Arc::new(NoContextStore),
        Some(Arc::new(registry)),
    )
    .await
    .unwrap();
    let (base, server) = listen(&app).await;
    let client = Client::new();
    let collection = get(&client, &base, "/v1/models").await;
    for (model, size, limit) in [
        ("moss-image", (256, 2048, 16), Value::Null),
        ("anima", (16, 4096, 16), json!(512)),
        ("krea2", (16, 4096, 16), json!(473)),
        ("h3-image", (32, 4096, 32), json!(4096)),
    ] {
        let item = get(&client, &base, &format!("/v1/models/{model}")).await;
        let listed = collection["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["id"] == model)
            .unwrap();
        assert_eq!(listed, &item);
        let caps = &item["image_capabilities"];
        assert_eq!(caps["operations"], json!(["generate"]));
        assert_eq!(caps["min_side"], size.0);
        assert_eq!(caps["max_side"], size.1);
        assert_eq!(caps["size_multiple"], size.2);
        assert_eq!(caps["max_prompt_tokens"], limit);
        assert_eq!(caps["weights_digest"].as_str().unwrap().len(), 64);
        if model == "moss-image" {
            assert_eq!(caps["cfg"]["fixed"], 3.0);
            assert_eq!(caps["steps"]["fixed"], 50);
            assert_eq!(caps["samplers"], json!(["flow_euler"]));
            assert_eq!(caps["precision"], json!({"default": "auto", "modes": [
                {"name": "exact", "steps": 50, "sampler": "flow_euler", "preview": false},
                {"name": "auto", "steps": 50, "sampler": "flow_euler", "preview": false},
                {"name": "fast", "steps": 30, "sampler": "unipc", "preview": false},
                {"name": "veryfast", "steps": 15, "sampler": "unipc", "preview": false},
            ]}));
        } else {
            assert_eq!(caps["precision"], Value::Null);
        }
        if model == "h3-image" {
            assert_eq!(caps["steps"]["fixed"], 6);
            assert_eq!(caps["cfg"], Value::Null);
            assert_eq!(caps["supports_loras"], false);
            assert_eq!(caps["supports_negative_prompt"], false);
            assert_eq!(caps["samplers"], json!(["pdd"]));
        }
    }
    let upscale = get(&client, &base, "/v1/models/up").await;
    assert_eq!(
        upscale["image_capabilities"]["operations"],
        json!(["upscale"])
    );
    let text = get(&client, &base, "/v1/models/text").await;
    assert!(text.get("image_capabilities").is_none());

    let list = get(&client, &base, "/vf/v1/loras").await;
    assert_eq!(list["complete"], true, "links and folders are skipped, not failures");
    let data = list["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(
        data[0],
        json!({
            "model":"anima", "name":"a.safetensors", "bytes":adapter.len(),
            "sha256":format!("{:x}", Sha256::digest(&adapter)), "trigger_words":["grain","film"],
        })
    );
    assert_eq!(data[1]["name"], "z.safetensors");
    assert_eq!(get(&client, &base, "/vf/v1/loras?model=anima").await, list);
    assert_eq!(
        get(&client, &base, "/vf/v1/loras?model=h3-image").await["data"],
        json!([])
    );

    for (count, sampler) in [(768, "flow_euler"), (1024, " FLOW_EULER ")] {
        let prompt = format!("<|im_start|> {}", "test ".repeat(count));
        let expected_tokens = tokenizers::Tokenizer::from_file(&tokenizer)
            .unwrap()
            .encode(prompt.as_str(), false)
            .unwrap()
            .get_ids()
            .len();
        let report = plan(
            &client,
            &base,
            json!({
                "model": "moss-image", "prompt": prompt, "negative_prompt": prompt,
                "size": "256x256", "steps": 50, "cfg": 3.0, "sampler": sampler,
            }),
        )
        .await;
        assert_eq!(report["valid"], true, "{report}");
        assert_eq!(report["effective"]["prompt_tokens"], expected_tokens);
        assert_eq!(report["effective"]["max_prompt_tokens"], Value::Null);
        assert_eq!(report["issues"], json!([]));
    }

    for (option, value, pointer) in [
        ("steps", json!(20), "/steps"),
        ("cfg", json!(4.0), "/cfg"),
        ("sampler", json!("euler"), "/sampler"),
        ("precision", json!("fast"), "/steps"),
        ("precision", json!("veryfast"), "/steps"),
        ("precision", json!("lossy"), "/precision"),
        ("precision", json!(1), "/precision"),
    ] {
        let mut request = json!({
            "model": "moss-image", "prompt": "test", "size": "256x256",
            "steps": 50, "cfg": 3.0, "sampler": "flow_euler",
        });
        request[option] = value;
        let response = client.post(format!("{base}{JOBS}")).json(&request).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let report = plan(&client, &base, request).await;
        assert_eq!(report["valid"], false, "{report}");
        assert_eq!(report["issues"][0]["pointer"], pointer);
    }

    // A plan reports the resolved settings, and its effective settings replay as an explicit request.
    for (precision, name, steps, sampler) in [
        (Value::Null, "auto", 50, "flow_euler"),
        (json!("veryfast"), "veryfast", 15, "unipc"),
        (json!("auto"), "auto", 50, "flow_euler"),
        (json!("fast"), "fast", 30, "unipc"),
        (json!("exact"), "exact", 50, "flow_euler"),
    ] {
        let mut request = json!({
            "model": "moss-image", "prompt": "test", "size": "256x256", "precision": precision,
        });
        for _ in 0..2 {
            let report = plan(&client, &base, request.clone()).await;
            assert_eq!(report["valid"], true, "{report}");
            for (key, value) in [("precision", json!(name)), ("steps", json!(steps)), ("sampler", json!(sampler))] {
                assert_eq!(report["effective"][key], value, "{report}");
                request[key] = value;
            }
        }
    }

    let first_omitted = format!("{}中文 test  ", "中文 test ".repeat(255));
    let prompt = format!("{first_omitted}{}", "中文 test ".repeat(14));
    let report = plan(
        &client,
        &base,
        json!({
            "model": "anima", "prompt": prompt, "negative_prompt": "test",
            "size": "32x32", "cfg": 1, "loras": [{"path":"a.safetensors","scale":0.8}],
        }),
    )
    .await;
    assert_eq!(report["valid"], true, "{report}");
    assert_eq!(report["effective"]["prompt_tokens"], 540);
    assert_eq!(report["effective"]["steps"], 30);
    assert_eq!(report["effective"]["loras"][0]["path"], "a.safetensors");
    assert!(report["estimated_memory"]["wired_bytes"].as_u64().unwrap() > 0);
    assert_eq!(report["issues"][0]["code"], "prompt_truncated");
    let kept = report["issues"][0]["kept_byte_len"].as_u64().unwrap() as usize;
    assert_eq!(kept, first_omitted.len());
    assert!(prompt.is_char_boundary(kept));
    assert!(prompt[kept..].starts_with("中文"));
    assert_eq!(report["issues"][1]["code"], "negative_ignored_at_cfg");
    for (model, size, path, pointer) in [
        ("anima", "32x32", Some("../up.safetensors"), "/loras"),
        ("anima", "32x32", Some("escape.safetensors"), "/loras"),
        ("h3-image", "32x32", Some("a.safetensors"), "/loras"),
        ("h3-image", "48x32", None, "/size"),
    ] {
        let mut request = json!({"model":model,"size":size,"prompt":"test","cfg":1});
        if let Some(path) = path {
            request["loras"] = json!([{"path":path,"scale":1}]);
        }
        let report = plan(&client, &base, request).await;
        assert_eq!(report["valid"], false, "{report}");
        assert_eq!(report["issues"][0]["pointer"], pointer, "{report}");
        assert_eq!(report["issues"][0]["severity"], "error");
    }
    let report = plan(&client, &base, json!({
        "model": "h3-image", "size": "32x32", "prompt": "test ".repeat(4097),
    })).await;
    assert_eq!(report["valid"], false, "{report}");
    assert_eq!(report["issues"][0]["pointer"], "/prompt");
    assert!(report["issues"][0].get("kept_byte_len").is_none());
    let malformed = client
        .post(format!("{base}{JOBS}/plan"))
        .header("content-type", "application/json")
        .body("{")
        .send()
        .await
        .unwrap();
    assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
    let invalid_key = plan(
        &client,
        &base,
        json!({
            "model": "anima", "prompt": "test", "idempotency_key": "invalid\nkey",
        }),
    )
    .await;
    assert_eq!(invalid_key["valid"], false);
    assert_eq!(invalid_key["issues"][0]["pointer"], "/idempotency_key");

    // A plan reads a checkpoint that changed on disk and leaves the served model as it is.
    let pixel = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
    let requests = [
        json!({"model": "anima", "prompt": "test test test", "negative_prompt": "test", "size": "32x32", "cfg": 1}),
        json!({"model": "moss-image", "prompt": "test test test", "size": "256x256"}),
        json!({"model": "up", "operation": "upscale", "input": pixel}),
    ];
    let served = get(&client, &base, "/v1/models").await;
    let mut before = Vec::new();
    for request in &requests {
        before.push(plan(&client, &base, request.clone()).await);
    }
    fs::write(
        &tokenizer,
        json!({
            "version": "1.0",
            "model": {"type": "WordLevel", "vocab": {"[UNK]":0,"test":1}, "unk_token":"[UNK]"}
        })
        .to_string(),
    )
    .unwrap();
    File::options().write(true).open(&up).unwrap().set_len(128 << 20).unwrap();
    for (request, before) in requests.iter().zip(&before) {
        let after = plan(&client, &base, request.clone()).await;
        assert_eq!(before["valid"], true, "{before}");
        assert_eq!(after["valid"], true, "{after}");
        assert_ne!(before["effective"]["weights_digest"], after["effective"]["weights_digest"]);
        if request["model"] == "up" {
            assert_eq!(before["estimated_memory"]["wired_bytes"], 128 << 20);
            assert_eq!(after["estimated_memory"]["wired_bytes"], 256 << 20);
        } else {
            let tokens = |report: &Value| report["effective"]["prompt_tokens"].as_u64().unwrap();
            assert!(tokens(&after) < tokens(before), "{before} {after}");
        }
    }
    assert_eq!(get(&client, &base, "/v1/models").await, served);

    // The upscale stage of a pipeline is charged for the lane of the new checkpoint. The lane
    // of the served one would fit the budget.
    let grown = 32 * GIB - (128 << 20);
    File::options().write(true).open(&up).unwrap().set_len(grown).unwrap();
    assert!(2 * grown + (128 << 20) <= budget().policy_cap_bytes);
    assert!(2 * grown + (512 << 20) > budget().policy_cap_bytes);
    let mut request = requests[1].clone();
    assert_eq!(plan(&client, &base, request.clone()).await["valid"], true);
    request["post_processors"] = json!([{"type": "upscale", "weights": "up"}]);
    let report = plan(&client, &base, request.clone()).await;
    assert_eq!(report["valid"], false, "{report}");
    assert_eq!(report["issues"][0]["code"], "request_too_large_for_model", "{report}");
    assert_eq!(report["issues"][0]["pointer"], "/model");
    let refused = client.post(format!("{base}{JOBS}")).json(&request).send().await.unwrap();
    assert_eq!(refused.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(refused.json::<Value>().await.unwrap()["error"]["code"], "request_too_large_for_model");
    assert_eq!(job_count(&db), 0);
    assert_eq!(app.device.active_lanes(), 0);
    assert!(
        app.device
            .model_snapshots()
            .iter()
            .all(|model| model.load_count == 0)
    );
    stop(app, server).await;
}

#[tokio::test]
async fn lora_catalog_lists_every_adapter_in_name_order() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let adapters = root.join("adapters");
    fs::create_dir(&adapters).unwrap();
    let tokenizer = root.join("tokenizer.json");
    tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default())
        .save(&tokenizer, false)
        .unwrap();

    let header = br#"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let header_len = header.len().next_multiple_of(8);
    let mut adapter = (header_len as u64).to_le_bytes().to_vec();
    adapter.extend_from_slice(header);
    adapter.resize(8 + header_len, b' ');
    adapter.extend_from_slice(&1.0f32.to_le_bytes());
    let names: Vec<_> = (0..260)
        .map(|i| format!("adapter-{i:03}.safetensors"))
        .collect();
    for name in names.iter().rev() {
        fs::write(adapters.join(name), &adapter).unwrap();
    }

    let images = NativeImages::load(
        Some(ImageModelConfig {
            id: "moss-image".into(),
            transformer: root.clone(),
            text_encoder: root.clone(),
            vae: root.clone(),
            tokenizer,
            lora_dir: Some(adapters.clone()),
            lane_wired_bytes: GIB,
            lane_peak_bytes: 2 * GIB,
        }),
        Default::default(),
    )
    .unwrap();
    let app = open_test_app(&root.join("jobs.sqlite"), Arc::new(images)).await;
    let (base, server) = listen(&app).await;
    let client = Client::new();

    let list = get(&client, &base, "/vf/v1/loras").await;
    assert_eq!(list["complete"], true);
    let data = list["data"].as_array().unwrap();
    assert_eq!(data.len(), 260);
    assert_eq!(
        data.iter()
            .map(|row| row["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
        names.iter().map(String::as_str).collect::<Vec<_>>()
    );
    assert_eq!(get(&client, &base, "/vf/v1/loras").await, list);

    let locked = adapters.join(&names[0]);
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
    assert!(File::open(&locked).is_err(), "file modes must restrict this test user");
    let partial = get(&client, &base, "/vf/v1/loras").await;
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(partial["complete"], false);
    let rows = partial["data"].as_array().unwrap();
    assert_eq!(rows.len(), 259, "one unreadable adapter leaves the rest listed");
    assert!(rows.iter().all(|row| row["name"] != names[0].as_str()));
    stop(app, server).await;
}

struct GateBackend {
    prepared: AtomicUsize,
    barrier: Barrier,
    started: Arc<AtomicUsize>,
    steps: async_mpsc::UnboundedSender<u32>,
    next: Arc<Mutex<mpsc::Receiver<()>>>,
}

impl ImageEngineBackend for GateBackend {
    fn prepare(&self, _: ImageJob) -> Result<Prepared<dyn ImageRun>> {
        if self.prepared.fetch_add(1, Ordering::Relaxed) < 2 {
            self.barrier.wait();
        }
        let started = self.started.clone();
        let steps = self.steps.clone();
        let next = self.next.clone();
        Ok(Prepared {
            memory: Memory {
                wired: 12,
                peak: 16,
            },
            start: Box::new(move || {
                started.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(GateRun {
                    steps,
                    next,
                    step: 0,
                }))
            }),
        })
    }
}

struct GateRun {
    steps: async_mpsc::UnboundedSender<u32>,
    next: Arc<Mutex<mpsc::Receiver<()>>>,
    step: u32,
}

impl ImageRun for GateRun {
    fn step_progress(&self) -> Option<(u32, u32)> {
        Some((self.step.min(2), 2))
    }

    fn stage(&self) -> ImageStage {
        ImageStage::Denoising
    }

    fn advance(&mut self) -> Result<Option<Asset>> {
        let cancelled = || Fault::new("request_cancelled", "The test stopped the image job");
        self.steps.send(self.step).map_err(|_| cancelled())?;
        self.next.lock().unwrap().recv().map_err(|_| cancelled())?;
        self.step += 1;
        Ok((self.step > 2).then(|| Asset {
            media_type: "image/png",
            bytes: b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\x01\0\0\0\x02\0".to_vec(),
        }))
    }
}

async fn open_test_app(db: &Path, images: Arc<dyn ImageEngineBackend>) -> Arc<App> {
    let config = Config {
        database: db.to_owned(),
        max_preparations: 2,
        ..Config::default()
    };
    let device = Coordinator::new(budget(), Duration::from_millis(25), || 128 * GIB).unwrap().with_memory_pressure_sampler(|| 0);
    App::new(config, None, Arc::new(NoText), images, device)
        .await
        .unwrap()
}

#[tokio::test]
async fn idempotent_concurrent_jobs_publish_progress_and_keep_their_result_on_restart() {
    let temp = tempfile::tempdir().unwrap();
    let db = temp.path().join("jobs.sqlite");
    // Start from the original table shape.
    Connection::open(&db).unwrap().execute_batch(
        "CREATE TABLE image_jobs(id TEXT PRIMARY KEY, request BLOB NOT NULL,
            status TEXT NOT NULL, error TEXT, expires INTEGER NOT NULL);
         INSERT INTO image_jobs VALUES ('unfinished', x'00', 'running', NULL, 9223372036854775807);"
    ).unwrap();
    let (step_tx, mut step_rx) = async_mpsc::unbounded_channel();
    let (next_tx, next_rx) = mpsc::channel();
    let started = Arc::new(AtomicUsize::new(0));
    let images = Arc::new(GateBackend {
        prepared: AtomicUsize::new(0),
        barrier: Barrier::new(2),
        started: started.clone(),
        steps: step_tx,
        next: Arc::new(Mutex::new(next_rx)),
    });
    let app = open_test_app(&db, images.clone()).await;
    let (base, server) = listen(&app).await;
    let client = Client::new();
    let started_terminal = get(&client, &base, &format!("{JOBS}/unfinished")).await;
    assert_eq!(started_terminal["error"], "server_restarted");
    assert!(started_terminal.get("result").is_none());
    let body = json!({"prompt":"test","size":"256x256","idempotency_key":"one job"});
    let submit = |request| client.post(format!("{base}{JOBS}")).json(&request).send();
    let (first, second) = tokio::join!(submit(body.clone()), submit(body.clone()));
    let first = first.unwrap();
    let second = second.unwrap();
    assert_eq!(first.status(), StatusCode::ACCEPTED);
    assert_eq!(second.status(), StatusCode::ACCEPTED);
    assert_eq!(first.headers()["location"], second.headers()["location"]);
    let location = first.headers()["location"].to_str().unwrap().to_owned();
    let response: Value = first.json().await.unwrap();
    assert_eq!(job_count(&db), 2);
    assert_eq!(step_rx.recv().await, Some(0));
    let audit = Connection::open(&db).unwrap();
    audit
        .execute_batch(
            "CREATE TABLE progress_audit(sequence INTEGER PRIMARY KEY, status TEXT NOT NULL);
         CREATE TRIGGER audit_steps AFTER UPDATE ON image_jobs
         WHEN new.id != 'unfinished'
         BEGIN INSERT INTO progress_audit(status) VALUES (new.status); END;",
        )
        .unwrap();
    let mut conflict = body.clone();
    conflict["prompt"] = json!("different");
    let conflict = submit(conflict).await.unwrap();
    assert_eq!(conflict.status(), StatusCode::CONFLICT);
    assert_eq!(
        conflict.json::<Value>().await.unwrap()["error"]["code"],
        "idempotency_key_conflict"
    );
    for step in 1..=2 {
        next_tx.send(()).unwrap();
        assert_eq!(step_rx.recv().await, Some(step));
        let job = get(&client, &base, &location).await;
        assert_eq!(
            job["progress"],
            json!({
                "stage":"denoising", "step":step, "total_steps":2, "queue_position":null,
            })
        );
    }
    let writes: i64 = audit
        .query_row(
            "SELECT count(*) FROM progress_audit WHERE status <> 'running'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(writes, 0);
    next_tx.send(()).unwrap();
    stop(app, server).await;
    let writes: i64 = audit
        .query_row(
            "SELECT count(*) FROM progress_audit WHERE status = 'completed'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(writes, 1);
    let running_writes: i64 = audit
        .query_row(
            "SELECT count(*) FROM progress_audit WHERE status = 'running'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(running_writes <= 1);
    let stored: String = audit
        .query_row(
            "SELECT result_json FROM image_jobs WHERE id = ?1",
            [response["id"].as_str().unwrap()],
            |row| row.get(0),
        )
        .unwrap();
    let stored: Value = serde_json::from_str(&stored).unwrap();
    let queued_ms = stored["queued_ms"].as_u64().unwrap();
    assert!(queued_ms <= stored["elapsed_ms"].as_u64().unwrap());
    drop(audit);
    let owner = File::open(db.with_extension("sqlite.owner")).unwrap();
    let unlocked = tokio::task::spawn_blocking(move || {
        // The writer releases the sidecar when the last server handle closes.
        assert_eq!(unsafe { libc::flock(owner.as_raw_fd(), libc::LOCK_EX) }, 0);
        drop(owner);
    });
    unlocked.await.unwrap();
    let restarted = open_test_app(&db, images).await;
    let (base, server) = listen(&restarted).await;
    let completed = get(&client, &base, &location).await;
    assert_eq!(completed["status"], "completed");
    assert_eq!(completed["asset_id"], response["id"]);
    assert!(completed["result"]["seed"].as_u64().is_some());
    assert_eq!(completed["result"]["width"], 256);
    assert_eq!(completed["result"]["height"], 512);
    assert_eq!(completed["result"]["warnings"], json!([]));
    assert_eq!(completed["result"]["queued_ms"], queued_ms);
    assert!(completed.get("progress").is_none());
    let replay = client
        .post(format!("{base}{JOBS}"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(replay.status(), StatusCode::ACCEPTED);
    assert_eq!(
        replay.json::<Value>().await.unwrap(),
        json!({"id": response["id"], "status": "completed"})
    );
    assert_eq!(started.load(Ordering::Relaxed), 1);
    stop(restarted, server).await;
}
