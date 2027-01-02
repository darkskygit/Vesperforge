use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use futures_util::{SinkExt, StreamExt};
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use tokio::{
    io::AsyncWriteExt,
    net::{TcpListener, TcpStream},
    task::JoinHandle,
};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async,
    tungstenite::{Message, client::IntoClientRequest},
};
use vesperforge::{
    precision::{Plan, PrecisionMode},
    text_engine::{LaneSpec, Opened, Readout, SessionOpen},
};
use vf_serve::{
    App,
    backend::{
        Asset, ContextScope, ContextStoreBackend, Fault, FaultStage, ImageEngineBackend, ImageJob,
        ImageRun, LaneBudget, Memory, Model, Prepared, PreparedText, Result, TextEngineBackend,
        TextRequest, TextRun, TextStep,
    },
    config::Config,
    coordinator::{Coordinator, TextOptions},
    governor::DualGateBudget,
    protocol::{OutputContract, ReplaySeg, ReplaySegKind, SemanticEvent as E, StopReason},
};

mod support;

#[derive(Default)]
struct StepState {
    arrivals: usize,
    permits: usize,
    open: bool,
}

#[derive(Default)]
struct StepGate {
    state: Mutex<StepState>,
    changed: Condvar,
    arrived: tokio::sync::Notify,
}

impl StepGate {
    fn wait_step(&self) {
        let mut state = self.state.lock().unwrap();
        state.arrivals += 1;
        self.changed.notify_all();
        self.arrived.notify_waiters();
        while !state.open && state.permits == 0 {
            state = self.changed.wait(state).unwrap();
        }
        if !state.open {
            state.permits -= 1;
        }
    }

    fn arrivals(&self) -> usize {
        self.state.lock().unwrap().arrivals
    }

    async fn wait_arrivals(&self, target: usize) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let notified = self.arrived.notified();
                if self.arrivals() >= target {
                    return;
                }
                notified.await;
            }
        })
        .await
        .expect("step gate arrival timed out");
    }

    fn step(&self) {
        let mut state = self.state.lock().unwrap();
        state.permits += 1;
        self.changed.notify_all();
    }

    fn release(&self) {
        let mut state = self.state.lock().unwrap();
        state.open = true;
        self.changed.notify_all();
    }

    fn reset(&self) {
        let mut state = self.state.lock().unwrap();
        *state = StepState::default();
    }
}

#[derive(Default)]
struct Mock {
    rolled_back: AtomicUsize,
    cancelled: AtomicUsize,
    image_groups: AtomicUsize,
    preheated: AtomicUsize,
    sampled: AtomicUsize,
    slow_text: StepGate,
    slow_image: StepGate,
    captured_schema: Mutex<Option<String>>,
    last_sampling: Mutex<Option<vesperforge::protocol::SamplingSpec>>,
    trace: Mutex<Vec<&'static str>>,
    scopes: Mutex<Vec<ContextScope>>,
    sampling_requests: Mutex<Vec<(u64, Option<u32>, Value, Value)>>,
    image_seeds: Mutex<Vec<Option<u64>>>,
    image_sizes: Mutex<Vec<vesperforge::protocol::ImageSizeSpec>>,
    terminal_fault: Mutex<Option<Fault>>,
    prepare_fault: Mutex<Option<Fault>>,
    numeric_effort: AtomicBool,
    generation_defaults: Mutex<vesperforge::chat::GenerationDefaults>,
    default_precision: Mutex<PrecisionMode>,
    recorded_precisions: Mutex<Vec<Option<PrecisionMode>>>,
    probe_precisions: Mutex<Vec<Option<PrecisionMode>>>,
    hold_prepare: AtomicBool,
    prepare_gate: StepGate,
    hold_probe: AtomicBool,
    probe_gate: StepGate,
}

struct Backend(Arc<Mock>);

impl ContextStoreBackend for Backend {
    fn contains_tip(&self, _: &ContextScope, _: &[u8; 32]) -> bool {
        true
    }
    fn release_scope(&self, scope: &ContextScope) {
        self.0.scopes.lock().unwrap().push(scope.clone());
    }
}

impl TextEngineBackend for Backend {
    fn models(&self) -> Vec<Model> {
        vec![Model {
            id: "fixture".into(),
            max_position_embeddings: 1_048_576,
        }]
    }

    fn input_modalities(&self, _: &str) -> Vec<&'static str> {
        vec!["text", "image", "video"]
    }

    fn resident_memory(&self, model_id: &str) -> (Memory, &'static str) {
        if model_id == "fixture" {
            (
                Memory {
                    wired: 12 * 1024 * 1024,
                    peak: 16 * 1024 * 1024,
                },
                "measured",
            )
        } else {
            (Memory::default(), "estimated")
        }
    }

    fn supports_numeric_reasoning_effort(&self, _: &str) -> bool {
        self.0.numeric_effort.load(Ordering::Relaxed)
    }

    fn generation_defaults(&self, _: &str) -> vesperforge::chat::GenerationDefaults {
        *self.0.generation_defaults.lock().unwrap()
    }

    fn default_precision(&self, _: &str) -> PrecisionMode {
        *self.0.default_precision.lock().unwrap()
    }

    fn probe_cache(&self, request: &TextRequest) -> Result<vf_serve::backend::CacheProbe> {
        self.0.probe_precisions.lock().unwrap().push(request.precision);
        if self.0.hold_probe.load(Ordering::Acquire) {
            self.0.probe_gate.wait_step();
        }
        Ok(vf_serve::backend::CacheProbe::estimated(10, 0))
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        if let Some(fault) = self.0.prepare_fault.lock().unwrap().take() {
            return Err(fault);
        }
        if self.0.hold_prepare.load(Ordering::Acquire) {
            self.0.prepare_gate.wait_step();
        }
        self.0.recorded_precisions.lock().unwrap().push(request.precision);
        self.0.sampling_requests.lock().unwrap().push((
            request.sampling.seed,
            request.sampling.top_k,
            request.reasoning.clone(),
            request.input.clone(),
        ));
        *self.0.last_sampling.lock().unwrap() = Some(request.sampling.clone());
        let array = request.input.as_array();
        let input = request.input.as_str()
            .or_else(|| array.and_then(|items| items.first()).and_then(|item| item["content"].as_str()))
            .unwrap_or_default().to_owned();
        let has_image = array.is_some_and(|items| {
            items.iter().any(|item| {
                item["content"]
                    .as_array()
                    .is_some_and(|parts| parts.iter().any(|p| p["type"] == "input_image"))
            })
        });
        let history = request.history.len();
        if let Some(last) = request.history.last() {
            assert_eq!(last.tip, Some([4; 32]));
            assert_eq!(last.replay.first().unwrap().token_ids, [11, 45]);
        }
        let schema = match &request.sampling.contract {
            OutputContract::JsonSchema {
                canonical_schema_json,
                ..
            } => {
                *self.0.captured_schema.lock().unwrap() = Some(canonical_schema_json.clone());
                true
            }
            _ => false,
        };
        let prompt = match input.as_str() {
            "over context" => 1_048_577,
            "long prompt" => LONG_PROMPT,
            _ => 10,
        };
        let calls = if request.parallel_tool_calls {
            request.tools.len().min(2)
        } else {
            request.tools.len().min(1)
        };
        let default_mode = *self.0.default_precision.lock().unwrap();
        let mode = if has_image {
            PrecisionMode::Exact
        } else {
            request.precision.unwrap_or(default_mode)
        };
        let plan = if mode == PrecisionMode::Exact {
            Plan::EXACT
        } else {
            Plan::C_DS41_PREFILL
        };
        Ok(PreparedText {
            vision_bytes: 0,
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: vec![1; prompt],
                    context: None,
                    stop_ids: Vec::new(),
                    mode,
                    plan,
                    mtp: false, dflash2: false,
                    qsa_paging: Default::default(),
                    snapshots: None, media: Vec::new() },
                readout: Readout { spec: request.sampling.clone(), mask: None },
                limit: if request.generate { 1000 } else { 0 },
            },
            budget: LaneBudget { base: 5, per_token: 0, step_tokens: 16, max_tokens: 1010, growth_peak_per_token: 0, deepseek41: None, qsa_paged: None },
            run: Box::new(TextFixture {
                mock: self.0.clone(),
                id: request.id,
                input,
                step: 0,
                history,
                has_image,
                schema,
                generate: request.generate,
                calls,
                limit: request.sampling.max_output_tokens,
                prompt: prompt as u64,
            }),
        })
    }
}

struct TextFixture {
    mock: Arc<Mock>,
    id: String,
    input: String,
    step: usize,
    history: usize,
    calls: usize,
    generate: bool,
    schema: bool,
    has_image: bool,
    limit: Option<u64>,
    prompt: u64,
}

/// A prompt that the device prefills in four chunks.
const LONG_PROMPT: usize = 3 * support::CHUNK + 50;

fn end(output_tokens: u64) -> E {
    E::Completed {
        output_tokens,
        stop_reason: StopReason::EndTurn,
        replay_segments: vec![ReplaySeg {
            kind: ReplaySegKind::Content,
            token_ids: vec![11, 45],
            item_hash: [2; 32],
        }],
        tip_block_key: Some([4; 32]),
    }
}

impl TextRun for TextFixture {
    fn reasoning_tokens(&self, replay: &[ReplaySeg]) -> u64 {
        replay.iter()
            .filter(|segment| segment.kind == ReplaySegKind::Reasoning)
            .map(|segment| segment.token_ids.len().saturating_sub(1) as u64)
            .sum()
    }

    fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
        if let Some(fault) = self.mock.terminal_fault.lock().unwrap().take() {
            return Err(fault);
        }
        self.advance()
    }

    fn accept(&mut self, _: u32) -> Result<TextStep> {
        self.advance()
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        Err(fault)
    }

    fn interrupt(&mut self) -> E {
        self.mock.rolled_back.fetch_add(1, Ordering::Relaxed);
        E::Interrupted {
            output_tokens: 0,
            rolled_back_to_turn_start: true,
        }
    }
}

impl TextFixture {
    fn advance(&mut self) -> Result<TextStep> {
        self.step += 1;
        if self.step == 1 {
            self.mock.trace.lock().unwrap().push("prefill");
            let event = E::ResponseStarted {
                response_id: self.id.clone(),
                input_tokens: self.prompt,
                cached_tokens: (self.history * 5) as u64,
            };
            if !self.generate {
                self.mock.preheated.fetch_add(1, Ordering::Relaxed);
                return Ok(TextStep::Finished {
                    events: vec![event],
                    terminal: end(0),
                });
            }
            return Ok(TextStep::Decode(vec![event]));
        }
        self.mock.trace.lock().unwrap().push("decode");
        self.mock.sampled.fetch_add(1, Ordering::Relaxed);
        if self.input == "slow" {
            if self.step == 2 {
                return Ok(TextStep::Decode(vec![E::OutputTextDelta {
                    item_index: 0,
                    text: ".".into(),
                }]));
            }
            self.mock.slow_text.wait_step();
            std::thread::yield_now();
            return Ok(TextStep::Decode(Vec::new()));
        }
        if self.calls != 0 {
            let mut terminal = end(12);
            if let E::Completed { replay_segments, stop_reason, output_tokens, .. } = &mut terminal {
                replay_segments.push(ReplaySeg {
                    kind: ReplaySegKind::Reasoning,
                    token_ids: vec![111, 4, 5],
                    item_hash: [3; 32],
                });
                if self.limit == Some(4) {
                    *stop_reason = StopReason::MaxOutputTokens;
                    *output_tokens = 4;
                }
            }
            return match self.step {
                2 => Ok(TextStep::Decode(
                    std::iter::once(E::ReasoningDelta {
                        item_index: 0,
                        text: "consider".into(),
                    })
                    .chain((1..=self.calls).map(|i| E::ToolCallAdded {
                        item_index: i as u32,
                        call_id: format!("call_{i}"),
                        name: format!("fn_{i}"),
                    }))
                    .collect(),
                )),
                3 if self.limit == Some(4) => Ok(TextStep::Finished {
                    events: vec![E::ToolCallArgsDelta { item_index: 1, call_id: "call_1".into(), delta: "{".into() }],
                    terminal,
                }),
                3 => Ok(TextStep::Decode(
                    (1..=self.calls)
                        .map(|i| E::ToolCallArgsDelta {
                            item_index: i as u32,
                            call_id: format!("call_{i}"),
                            delta: "{\"x\":".into(),
                        })
                        .collect(),
                )),
                4 => Ok(TextStep::Decode(
                    (1..=self.calls)
                        .rev()
                        .map(|i| E::ToolCallArgsDelta {
                            item_index: i as u32,
                            call_id: format!("call_{i}"),
                            delta: format!("{i}}}"),
                        })
                        .collect(),
                )),
                _ => Ok(TextStep::Finished {
                    events: (1..=self.calls)
                        .map(|i| E::ToolCallDone {
                            item_index: i as u32,
                            call_id: format!("call_{i}"),
                            name: format!("fn_{i}"),
                            arguments_json: format!("{{\"x\":{i}}}"),
                        })
                        .collect(),
                    terminal,
                }),
            };
        }
        if matches!(self.input.as_str(), "split stop" | "rewind stop" | "partial stop") {
            let delta = |text: &str| E::OutputTextDelta { item_index: 0, text: text.into() };
            return match self.step {
                2 => Ok(TextStep::Decode(vec![delta("answer 終")])),
                3 if self.input == "partial stop" => Ok(TextStep::Finished { events: vec![], terminal: end(2) }),
                3 if self.input == "rewind stop" => Ok(TextStep::Decode(vec![
                    E::SentinelRewind { from_position: 2, to_position: 1, reason: "fixture".into() },
                    delta("点"),
                ])),
                3 => Ok(TextStep::Decode(vec![delta("点hidden")])),
                _ => Ok(TextStep::Finished { events: vec![delta("!")], terminal: end(4) }),
            };
        }
        let text = if self.schema {
            r#"{"ok":true}"#.into()
        } else if self.has_image {
            "image received".into()
        } else {
            format!("history={}", self.history)
        };
        Ok(TextStep::Finished {
            events: vec![E::OutputTextDelta {
                item_index: 0,
                text,
            }],
            terminal: end(2),
        })
    }
}

impl ImageEngineBackend for Backend {
    fn prepare(&self, request: ImageJob) -> Result<Prepared<dyn ImageRun>> {
        let (groups, slow) = match request {
            ImageJob::Generate {
                prompt, base, mask, seed, size, ..
            } => {
                self.0.image_seeds.lock().unwrap().push(seed);
                self.0.image_sizes.lock().unwrap().push(size);
                if prompt == "edit" {
                    assert_eq!(base.as_deref(), Some("data:image/png;base64,AAEC"));
                    assert_eq!(mask.as_deref(), Some("data:image/png;base64,AwQF"));
                }
                match prompt.as_str() {
                    "slow" => (Some(180), true),
                    "cancel-only" => (None, true),
                    _ => (Some(3), false),
                }
            }
            ImageJob::Upscale { input, scale, .. } => {
                assert!(input.starts_with("data:image/png;base64,"));
                assert_eq!(scale, Some(2));
                (Some(2), false)
            }
        };
        let mock = self.0.clone();
        Ok(Prepared {
            memory: Memory { wired: 3, peak: 7 },
            start: Box::new(move || Ok(Box::new(ImageFixture { mock, groups, slow, step: 0 }))),
        })
    }
}

struct ImageFixture {
    mock: Arc<Mock>,
    groups: Option<usize>,
    slow: bool,
    step: usize,
}

impl ImageRun for ImageFixture {
    fn advance(&mut self) -> Result<Option<Asset>> {
        self.mock.trace.lock().unwrap().push("image");
        self.mock.image_groups.fetch_add(1, Ordering::Relaxed);
        if self.slow {
            self.step += 1;
            if self.step > 2 {
                self.mock.slow_image.wait_step();
                std::thread::yield_now();
            }
        }
        if let Some(remaining) = self.groups.as_mut() {
            *remaining -= 1;
            if *remaining == 0 {
                self.mock.trace.lock().unwrap().push("image_done");
                return Ok(Some(Asset {
                    media_type: "image/png",
                    bytes: vec![137, 80, 78, 71],
                }));
            }
        }
        Ok(None)
    }
    fn cancel(&mut self) {
        self.mock.cancelled.fetch_add(1, Ordering::Relaxed);
    }
}

struct Harness {
    app: Arc<App>,
    mock: Arc<Mock>,
    base: String,
    client: Client,
    server: JoinHandle<()>,
    dir: tempfile::TempDir,
}

impl Harness {
    async fn start(websocket: bool, available: u64) -> Self {
        let budget = DualGateBudget {
            metal_cap_bytes: 64,
            policy_cap_bytes: 100,
            os_reserve_bytes: 10,
            max_active_lanes: 16,
        };
        Self::start_budget(websocket, available, budget).await
    }

    async fn start_budget(websocket: bool, available: u64, budget: DualGateBudget) -> Self {
        Self::start_device(websocket, available, budget, support::Mock::new().0).await
    }

    async fn start_device(websocket: bool, available: u64, budget: DualGateBudget, device: support::Mock) -> Self {
        Self::start_config(websocket, available, budget, device, |_, _| {}).await
    }

    async fn start_config(
        websocket: bool, available: u64, budget: DualGateBudget, device: support::Mock,
        update: impl FnOnce(&mut Config, &std::path::Path),
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut config = Config {
            database: dir.path().join("test.db"),
            websocket,
            ..Config::default()
        };
        update(&mut config, dir.path());
        let mock = Arc::new(Mock::default());
        let device = Coordinator::with_text(
            budget,
            Duration::from_millis(150),
            move || available,
            Memory::default(),
            Memory::default(),
            TextOptions { stall_limit: Duration::from_secs(30) },
            || Ok(Box::new(device)),
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let backend = Arc::new(Backend(mock.clone()));
        let app = App::with_context(
            config,
            Some("fixture-token"),
            backend.clone(),
            backend.clone(),
            device,
            backend,
        )
        .await
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = app.router();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let client = Client::builder()
            .timeout(Duration::from_secs(8))
            .build()
            .unwrap();
        Self {
            app,
            mock,
            base,
            client,
            server,
            dir,
        }
    }

    fn post(&self, path: &str) -> reqwest::RequestBuilder {
        self.client
            .post(format!("{}{path}", self.base))
            .bearer_auth("fixture-token")
    }

    fn get(&self, path: &str) -> reqwest::RequestBuilder {
        self.client
            .get(format!("{}{path}", self.base))
            .bearer_auth("fixture-token")
    }

    async fn ws(&self) -> Socket {
        let mut req = format!("ws{}/v1/responses", &self.base[4..])
            .into_client_request()
            .unwrap();
        req.headers_mut()
            .insert("Authorization", "Bearer fixture-token".parse().unwrap());
        connect_async(req).await.unwrap().0
    }

    async fn value(&self, path: &str, request: Value) -> Value {
        self.post(path)
            .json(&request)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap()
    }

    fn sql(&self) -> rusqlite::Connection {
        rusqlite::Connection::open(self.dir.path().join("test.db")).unwrap()
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.mock.slow_text.release();
        self.mock.slow_image.release();
        self.mock.prepare_gate.release();
        self.mock.probe_gate.release();
        self.app.begin_shutdown();
        self.server.abort();
    }
}

async fn until(pred: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(4), async {
        while !pred() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the expected condition was not reached");
}

fn data_events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Check the `vf_timings` usage object of a response that prefilled `prefill_tokens` tokens.
fn assert_timings(usage: &Value, prefill_tokens: u64) {
    let timings = usage["vf_timings"].as_object().unwrap_or_else(|| panic!("no vf_timings in {usage}"));
    let mut keys: Vec<_> = timings.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["decode_ms", "decode_tok_s", "prefill_ms", "prefill_tok_s", "prefill_tokens", "queue_ms"]);
    let ms = |key: &str| {
        let value = &timings[key];
        assert!(value.is_f64(), "{key} must be a float: {value}");
        let value = value.as_f64().unwrap();
        assert!(value.is_finite() && value >= 0.0, "{key}: {value}");
        value
    };
    assert_eq!(timings["prefill_tokens"].as_u64(), Some(prefill_tokens));
    let rate = |tokens: u64, span: f64, key: &str| {
        let value = ms(key);
        let expected = if tokens == 0 || span <= 0.0 { 0.0 } else { tokens as f64 * 1000.0 / span };
        assert!((value - expected).abs() <= expected * 1e-9, "{key}: {value} != {expected}");
    };
    ms("queue_ms");
    rate(prefill_tokens, ms("prefill_ms"), "prefill_tok_s");
    let output = usage["output_tokens"].as_u64().or(usage["completion_tokens"].as_u64()).unwrap();
    rate(output.saturating_sub(1), ms("decode_ms"), "decode_tok_s");
}

/// The `(event, data)` pairs of an SSE body.
fn sse_frames(body: &str) -> Vec<(Option<String>, String)> {
    body.split("\n\n").filter_map(|frame| {
        let mut event = None;
        let mut data = None;
        for line in frame.lines() {
            if let Some(name) = line.strip_prefix("event: ") {
                event = Some(name.to_owned());
            } else if let Some(text) = line.strip_prefix("data: ") {
                data = Some(text.to_owned());
            }
        }
        Some((event, data?))
    }).collect()
}

#[tokio::test]
async fn usage_reports_timings_and_progress_streams_only_on_request() {
    let h = Harness::start(true, 1000).await;
    let prompt = LONG_PROMPT as u64;
    let response = h.value("/v1/responses", json!({"model":"fixture","input":"long prompt","store":false})).await;
    assert_eq!(response["usage"]["input_tokens"], prompt);
    assert_eq!(response["usage"]["input_tokens_details"]["cached_tokens"], 0);
    assert_eq!(response["usage"]["output_tokens"], 2);
    assert_timings(&response["usage"], prompt);
    let messages = json!([{"role":"user","content":"long prompt"}]);
    let chat = h.value("/v1/chat/completions", json!({"model":"fixture","messages":messages})).await;
    assert_eq!(chat["usage"]["prompt_tokens"], prompt);
    assert_eq!(chat["usage"]["completion_tokens"], 2);
    assert_timings(&chat["usage"], prompt);
    // A cached prefix leaves the prefill count.
    let chained = h.value("/v1/responses", json!({
        "model":"fixture","input":"long prompt","previous_response_id":h.value(
            "/v1/responses", json!({"model":"fixture","input":"first"})).await["id"],
    })).await;
    assert_eq!(chained["usage"]["input_tokens_details"]["cached_tokens"], 5);
    assert_timings(&chained["usage"], prompt - 5);

    let streams = [
        ("/v1/responses", json!({"model":"fixture","input":"long prompt","stream":true,"store":false})),
        ("/v1/chat/completions", json!({"model":"fixture","messages":messages,"stream":true,
            "stream_options":{"include_usage":true}})),
    ];
    for (path, body) in streams {
        for header in [None, Some(("X-Vesperforge-Progress", "1")), Some(("x-vesperforge-progress", "TRUE")),
            Some(("X-Vesperforge-Progress", "0"))]
        {
            let mut request = h.post(path).json(&body);
            if let Some((name, value)) = header {
                request = request.header(name, value);
            }
            let text = request.send().await.unwrap().error_for_status().unwrap().text().await.unwrap();
            let frames = sse_frames(&text);
            let progress: Vec<Value> = frames.iter()
                .filter(|(event, _)| event.as_deref() == Some("response.vf.progress"))
                .map(|(_, data)| serde_json::from_str(data).unwrap())
                .collect();
            let enabled = header.is_some_and(|(_, value)| value != "0");
            assert_eq!(text.contains("response.vf.progress"), enabled, "{path} {header:?}");
            let completed: Vec<u64> = progress.iter().map(|data| {
                assert_eq!(data["type"], "response.vf.progress");
                assert_eq!(data["stage"], "prefilling");
                assert_eq!(data["total"], prompt);
                data["completed"].as_u64().unwrap()
            }).collect();
            let expected: Vec<u64> = if enabled { vec![100, 200, 300, prompt] } else { Vec::new() };
            assert_eq!(completed, expected, "{path} {header:?}");
            // Progress precedes all output.
            if enabled {
                let last = frames.iter().rposition(|(event, _)| event.as_deref() == Some("response.vf.progress"));
                let first_delta = frames.iter().position(|(_, data)| data.contains("history=0"));
                assert!(last < first_delta, "{path}: {text}");
            }
            let usage = frames.iter().rev().find_map(|(_, data)| {
                let value: Value = serde_json::from_str(data).ok()?;
                let usage = if value["response"]["usage"].is_object() {
                    value["response"]["usage"].clone()
                } else {
                    value["usage"].clone()
                };
                usage.is_object().then_some(usage)
            }).unwrap_or_else(|| panic!("{path}: no usage in {text}"));
            assert_timings(&usage, prompt);
        }
    }
}

#[tokio::test]
async fn responses_sse_history_parallel_tools_schema_and_chat() {
    let h = Harness::start(true, 1000).await;
    let parent = h
        .value("/v1/responses", json!({"model":"fixture","input":"first"}))
        .await;
    assert_eq!(parent["status"], "completed");
    let chained = h.value("/v1/responses", json!({
        "model":"fixture","input":"second","previous_response_id":parent["id"],"store":false,
        "max_output_tokens":1_048_576,
    })).await;
    assert_eq!(chained["usage"]["input_tokens_details"]["cached_tokens"], 5);
    assert_eq!(chained["output"][0]["content"][0]["text"], "history=1");
    let tools = json!([{"type":"function","name":"fn_1"},{"type":"function","name":"fn_2"}]);
    let response = h
        .post("/v1/responses")
        .json(&json!({
            "model":"fixture","input":"tools","tools":tools,"stream":true,
            "reasoning":{"summary":"auto"},"store":false,
        }))
        .send()
        .await
        .unwrap();
    assert!(
        response.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let events = data_events(&response.text().await.unwrap());
    let kinds: Vec<_> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(&kinds[..2], &["response.created", "response.in_progress"]);
    assert_eq!(
        kinds
            .iter()
            .filter(|&&k| k == "response.function_call_arguments.delta")
            .count(),
        4
    );
    assert_eq!(
        kinds
            .iter()
            .filter(|&&k| k == "response.function_call_arguments.done")
            .count(),
        2
    );
    assert!(kinds.contains(&"response.reasoning_summary_text.delta"));
    assert_eq!(kinds.last(), Some(&"response.completed"));
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], i);
    }
    for index in [1, 2] {
        let item: Vec<_> = events
            .iter()
            .filter(|e| e["output_index"] == index)
            .map(|e| e["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            item,
            [
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done"
            ]
        );
    }
    let structured = h
        .value(
            "/v1/responses",
            json!({
                "model":"fixture","input":"structure","store":false,
                "text":{"format":{"type":"json_schema","name":"status","schema":{
                    "type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}
                }}}
            }),
        )
        .await;
    assert_eq!(
        structured["output"][0]["content"][0]["text"],
        r#"{"ok":true}"#
    );
    assert_eq!(
        *h.mock.captured_schema.lock().unwrap(),
        Some(
            r#"{"properties":{"ok":{"type":"boolean"}},"required":["ok"],"type":"object"}"#.into()
        )
    );
    let vision = h.value("/v1/responses", json!({"model":"fixture","store":false,"input":[
        {"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AAEC"}]}
    ]})).await;
    assert_eq!(vision["output"][0]["content"][0]["text"], "image received");
    let chat_tools = json!([{"type":"function","function":{"name":"fn_1"}},
        {"type":"function","function":{"name":"fn_2"}}]);
    let chat = h
        .post("/v1/chat/completions")
        .json(&json!({
            "model":"fixture","stream":true,"stream_options":{"include_usage":true},
            "messages":[{"role":"user","content":"Call tools"}],"tools":chat_tools,
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(chat.contains("data: [DONE]"));
    let chunks = data_events(&chat);
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["reasoning_content"] == "consider")
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["tool_calls"][0]["id"] == "call_2")
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "tool_calls")
    );
    assert!(chunks.iter().any(|c| c["usage"]["total_tokens"] == 22));
    let sql = h.sql();
    assert_eq!(
        sql.query_row("PRAGMA journal_mode", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "wal"
    );
    assert_eq!(
        sql.query_row("SELECT count(*) FROM responses", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        1
    );
    eprintln!(
        "Responses: {kinds:?}; Chat chunks: {}; SQLite: WAL, one durable turn",
        chunks.len()
    );
}

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

async fn ws_send(ws: &mut Socket, value: Value) {
    ws.send(Message::Text(value.to_string().into()))
        .await
        .unwrap();
}

async fn ws_sync_after_send(ws: &mut Socket) {
    let payload = b"sync".to_vec();
    ws.send(Message::Ping(payload.clone().into()))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match ws.next().await.expect("socket closed").unwrap() {
                Message::Pong(pong) if pong.as_ref() == payload.as_slice() => return,
                Message::Text(text) => {
                    let frame: Value = serde_json::from_str(&text).unwrap();
                    assert!(
                        !matches!(
                            frame["type"].as_str(),
                            Some(
                                "response.completed"
                                    | "response.incomplete"
                                    | "response.failed"
                                    | "error"
                            )
                        ),
                        "unexpected terminal frame while syncing WebSocket: {frame}"
                    );
                }
                Message::Ping(_) | Message::Pong(_) => {}
                other => panic!("unexpected WebSocket frame while syncing: {other:?}"),
            }
        }
    })
    .await
    .unwrap();
}

async fn ws_next(ws: &mut Socket) -> Value {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let frame = ws.next().await.expect("socket closed").unwrap();
            if let Message::Text(text) = frame {
                return serde_json::from_str(&text).unwrap();
            }
        }
    })
    .await
    .unwrap()
}

async fn ws_terminal(ws: &mut Socket) -> Value {
    loop {
        let frame = ws_next(ws).await;
        if matches!(
            frame["type"].as_str(),
            Some("response.completed" | "response.incomplete" | "response.failed" | "error")
        ) {
            return frame;
        }
    }
}

#[tokio::test]
async fn websocket_is_idle_free_and_supports_private_prewarm_and_rollback() {
    let h = Harness::start(true, 1000).await;
    let mut idle = Vec::new();
    for _ in 0..32 {
        idle.push(h.ws().await);
    }
    assert_eq!(h.app.device.active_lanes(), 0);
    assert_eq!(h.app.device.ticks(), [0, 0, 0, 0]);
    let mut ws = h.ws().await;
    ws_send(&mut ws, json!({"type":"response.create","model":"fixture","store":false,"generate":false,"input":"warm"})).await;
    let preheat = ws_terminal(&mut ws).await;
    assert_eq!(preheat["type"], "response.completed");
    assert_eq!(h.mock.preheated.load(Ordering::Relaxed), 1);
    assert_eq!(h.mock.sampled.load(Ordering::Relaxed), 0);
    let parent = preheat["response"]["id"].clone();
    ws_send(
        &mut ws,
        json!({"type":"response.create","model":"fixture","store":false,
        "previous_response_id":parent,"input":[]}),
    )
    .await;
    let continuation = ws_terminal(&mut ws).await;
    assert_eq!(
        continuation["response"]["output"][0]["content"][0]["text"],
        "history=1"
    );

    ws_send(
        &mut ws,
        json!({"type":"response.create","model":"fixture","store":false,"input":"slow"}),
    )
    .await;
    let id = ws_next(&mut ws).await["response"]["id"].clone();
    loop {
        if ws_next(&mut ws).await["type"] == "response.output_text.delta" {
            break;
        }
    }
    for kind in ["response.interrupt", "response.cancel"] {
        if kind == "response.interrupt" {
            h.mock.slow_text.wait_arrivals(1).await;
        }
        ws_send(
            &mut ws,
            json!({"type":kind,"response_id":id,"mode":"discard_partial_items"}),
        )
        .await;
        if kind == "response.interrupt" {
            ws_sync_after_send(&mut ws).await;
            h.mock.slow_text.release();
        }
        loop {
            let frame = ws_next(&mut ws).await;
            if frame["type"] == "response.interrupt.accepted" {
                assert_eq!(frame["response_id"], id);
                break;
            }
            assert_ne!(frame["type"], "response.interrupt.failed");
        }
        if kind == "response.interrupt" {
            let terminal = ws_terminal(&mut ws).await;
            assert_eq!(
                terminal["response"]["incomplete_details"]["reason"],
                "cancelled"
            );
            assert_eq!(terminal["response"]["output"], json!([]));
        }
    }
    assert_eq!(h.mock.rolled_back.load(Ordering::Relaxed), 1);
    ws_send(
        &mut ws,
        json!({"type":"response.create","model":"fixture","stream_id":"named"}),
    )
    .await;
    assert_eq!(
        ws_next(&mut ws).await["error"]["code"],
        "unsupported_named_stream"
    );
    ws_send(&mut ws, json!({"type":"response.steer"})).await;
    assert_eq!(ws_next(&mut ws).await["error"]["code"], "unsupported_steer");
    drop(ws);
    until(|| !h.mock.scopes.lock().unwrap().is_empty() && h.app.device.active_lanes() == 0).await;
    let mut another = h.ws().await;
    ws_send(&mut another, json!({"type":"response.create","model":"fixture","store":false,"previous_response_id":parent})).await;
    assert_eq!(
        ws_terminal(&mut another).await["error"]["code"],
        "previous_response_not_found"
    );
    assert_eq!(
        h.sql()
            .query_row("SELECT count(*) FROM responses", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        0
    );
    assert_eq!(
        h.get("/v1/realtime").send().await.unwrap().status(),
        StatusCode::NOT_IMPLEMENTED
    );
    eprintln!(
        "32 idle sockets: 0 lanes, 0 ticks; prewarm: 0 samples; disconnect: 0 response rows; rollback: 1"
    );
}

#[tokio::test]
async fn websocket_switch_and_admission_status() {
    let h = Harness::start(false, 12).await;
    let unauthenticated = h
        .client
        .get(format!("{}/v1/responses", h.base))
        .send()
        .await
        .unwrap();
    assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        h.get("/v1/responses").send().await.unwrap().status(),
        StatusCode::UPGRADE_REQUIRED
    );
    let response = h
        .post("/v1/responses")
        .json(&json!({"model":"fixture","input":"hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()["retry-after"], "1");
    assert_eq!(
        response.json::<Value>().await.unwrap()["error"]["code"],
        "memory_pressure"
    );
    assert_eq!(h.app.device.active_lanes(), 0);
}

#[tokio::test]
async fn image_jobs_edits_upscale_and_text_priority() {
    let h = Harness::start(true, 1000).await;
    let response = h
        .post("/vf/v1/image-jobs")
        .json(&json!({"prompt":"slow"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let location = response.headers()["location"].to_str().unwrap().to_owned();
    until(|| h.mock.slow_image.arrivals() >= 1).await;
    let lanes_before = h.app.device.active_lanes();
    let (text, ()) = tokio::join!(
        h.value(
            "/v1/responses",
            json!({"model":"fixture","input":"foreground"}),
        ),
        async {
            until(|| h.app.device.active_lanes() > lanes_before).await;
            h.mock.slow_image.step();
        }
    );
    assert_eq!(text["status"], "completed");
    {
        let trace = h.mock.trace.lock().unwrap();
        let prefill = trace.iter().position(|x| *x == "prefill").unwrap();
        assert_eq!(
            trace[prefill - 1..=prefill + 1],
            ["image", "prefill", "decode"]
        );
        assert!(!trace.contains(&"image_done"));
        eprintln!("Fence order: {:?}", &trace[prefill - 1..=prefill + 1]);
    }
    let poll: Value = h.get(&location).send().await.unwrap().json().await.unwrap();
    assert_eq!(poll["status"], "running");
    let cancelled: Value = h
        .client
        .delete(format!("{}{location}", h.base))
        .bearer_auth("fixture-token")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cancelled["status"], "cancelled");
    h.mock.slow_image.release();
    until(|| h.mock.cancelled.load(Ordering::Relaxed) == 1).await;

    let upload = |bytes| {
        reqwest::multipart::Part::bytes(bytes)
            .file_name("test.png")
            .mime_str("image/png")
            .unwrap()
    };
    let form = reqwest::multipart::Form::new()
        .text("prompt", "edit")
        .part("image", upload(vec![0, 1, 2]))
        .part("mask", upload(vec![3, 4, 5]));
    let edit: Value = h
        .post("/v1/images/edits")
        .multipart(form)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(edit["data"][0]["b64_json"], "iVBORw==");
    let asset = h
        .value(
            "/vf/v1/images/upscale",
            json!({"input":"data:image/png;base64,AAEC",
        "scale":2,"response_format":"url"}),
        )
        .await;
    let file = h.client
        .get(asset["data"][0]["url"].as_str().unwrap())
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert_eq!(file.headers()["content-type"], "image/png");
    assert_eq!(file.bytes().await.unwrap().as_ref(), [137, 80, 78, 71]);
}

#[tokio::test]
async fn dropping_clients_cancels_running_http_work() {
    let h = Harness::start(true, 1000).await;
    let response = h
        .post("/v1/responses")
        .json(&json!({
            "model":"fixture","input":"slow","stream":true,"store":false
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    let mut stream = response.bytes_stream();
    let _ = stream.next().await.unwrap().unwrap();
    until(|| h.mock.sampled.load(Ordering::Relaxed) > 0).await;
    drop(stream);
    h.mock.slow_text.release();
    until(|| h.mock.rolled_back.load(Ordering::Relaxed) == 1 && h.app.device.active_lanes() == 0)
        .await;

    for (i, route) in ["/v1/images/generations", "/v1/images/edits"]
        .into_iter()
        .enumerate()
    {
        h.mock.slow_image.reset();
        let input = r#"{"prompt":"cancel-only","base":"data:image/png;base64,AAEC"}"#;
        let mut stream = TcpStream::connect(&h.base[7..]).await.unwrap();
        stream.write_all(format!("POST {route} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer fixture-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{input}", input.len()).as_bytes()).await.unwrap();
        let groups = h.mock.image_groups.load(Ordering::Relaxed);
        until(|| h.mock.image_groups.load(Ordering::Relaxed) > groups).await;
        drop(stream);
        h.mock.slow_image.release();
        until(|| {
            h.mock.cancelled.load(Ordering::Relaxed) == i + 1 && h.app.device.active_lanes() == 0
        })
        .await;
    }
    eprintln!("HTTP disconnect: 1 text rollback, 2 image cancellations, 0 active lanes");
}

#[tokio::test]
async fn websocket_queue_is_bounded_and_drains_fifo() {
    let h = Harness::start(true, 1000).await;
    let mut socket = h.ws().await;
    ws_send(
        &mut socket,
        json!({"type":"response.create","model":"fixture","store":false,"input":"slow"}),
    )
    .await;
    let id = ws_next(&mut socket).await["response"]["id"].clone();
    for i in 0..5 {
        ws_send(
            &mut socket,
            json!({"type":"response.create","model":"fixture","store":false,
            "generate":false,"instructions":i.to_string(),"input":"warm"}),
        )
        .await;
    }
    loop {
        let frame = ws_next(&mut socket).await;
        if frame["type"] == "error" {
            assert_eq!(frame["error"]["code"], "queue_full");
            break;
        }
    }
    assert_eq!(h.app.device.active_lanes(), 1);
    h.mock.slow_text.wait_arrivals(1).await;
    ws_send(
        &mut socket,
        json!({"type":"response.cancel","response_id":id}),
    )
    .await;
    ws_sync_after_send(&mut socket).await;
    h.mock.slow_text.release();
    assert_eq!(
        ws_terminal(&mut socket).await["type"],
        "response.incomplete"
    );
    for i in 0..4 {
        let done = ws_terminal(&mut socket).await;
        assert_eq!(done["type"], "response.completed");
        assert_eq!(done["response"]["instructions"], i.to_string());
    }
    assert_eq!(h.mock.preheated.load(Ordering::Relaxed), 4);
    eprintln!("WebSocket FIFO: 4 admitted, 1 rejected with queue_full");
}

#[tokio::test]
async fn durable_metadata_owns_the_database_exclusively() {
    let h = Harness::start(true, 1000).await;
    let another = vf_serve::store::Store::open(h.dir.path().join("test.db")).await;
    assert_eq!(another.err().unwrap().code, "storage_unavailable");
    let response = h
        .value("/v1/responses", json!({"model":"fixture","input":"hello"}))
        .await;
    assert_eq!(response["status"], "completed");
}

#[tokio::test]
async fn image_job_completes_and_publishes_its_asset_atomically() {
    let h = Harness::start(true, 1000).await;
    let response = h
        .post("/vf/v1/image-jobs")
        .json(&json!({"prompt":"complete"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let location = response.headers()["location"].to_str().unwrap().to_owned();
    let complete = tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let status: Value = h.get(&location).send().await.unwrap().json().await.unwrap();
            if status["status"] == "completed" {
                break status;
            }
            assert!(matches!(
                status["status"].as_str(),
                Some("running" | "queued")
            ));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let asset = format!("/vf/v1/assets/{}", complete["asset_id"].as_str().unwrap());
    assert_eq!(
        h.get(&asset)
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
            .as_ref(),
        [137, 80, 78, 71]
    );
}

#[tokio::test]
async fn cancellation_reaches_the_device_while_metadata_is_busy() {
    let h = Harness::start(true, 1000).await;
    let accepted = h
        .post("/vf/v1/image-jobs")
        .json(&json!({"prompt":"cancel-only"}))
        .send()
        .await
        .unwrap();
    assert_eq!(accepted.status(), StatusCode::ACCEPTED);
    let path = accepted.headers()["location"].to_str().unwrap();
    until(|| h.mock.image_groups.load(Ordering::Relaxed) > 0).await;

    let db = h.sql();
    db.execute_batch("BEGIN IMMEDIATE").unwrap();
    let mut client = TcpStream::connect(&h.base[7..]).await.unwrap();
    client.write_all(format!("DELETE {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer fixture-token\r\n\r\n").as_bytes())
        .await.unwrap();
    h.mock.slow_image.release();
    until(|| h.mock.cancelled.load(Ordering::Relaxed) == 1).await;
    drop(client);
    db.execute_batch("ROLLBACK").unwrap();
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let row: Value = h.get(path).send().await.unwrap().json().await.unwrap();
            if row["status"] == "cancelled" {
                assert_eq!(row["asset_id"], Value::Null);
                break;
            }
            assert_eq!(row["status"], "running");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn admission_checks_wired_and_process_caps_and_releases_saturated_lanes() {
    let budget = DualGateBudget {
        metal_cap_bytes: 64,
        policy_cap_bytes: 100,
        os_reserve_bytes: 10,
        max_active_lanes: 1,
    };
    for budget in [
        DualGateBudget {
            metal_cap_bytes: 1,
            ..budget
        },
        DualGateBudget {
            policy_cap_bytes: 4,
            ..budget
        },
    ] {
        let h = Harness::start_budget(true, 1000, budget).await;
        let denied = h
            .post("/v1/responses")
            .json(&json!({"model":"fixture","input":"test"}))
            .send()
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(denied.headers()["retry-after"], "1");
        assert_eq!(
            denied.json::<Value>().await.unwrap()["error"]["code"],
            "memory_pressure"
        );
        assert_eq!(h.app.device.active_lanes(), 0);
    }
    let h = Harness::start_budget(true, 1000, budget).await;
    let occupied = h
        .post("/v1/responses")
        .json(&json!({"model":"fixture","input":"slow","stream":true}))
        .send()
        .await
        .unwrap();
    assert_eq!(occupied.status(), StatusCode::OK);
    let denied = h
        .post("/v1/responses")
        .json(&json!({"model":"fixture","input":"second"}))
        .send()
        .await
        .unwrap();
    assert_eq!(denied.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(denied.headers()["retry-after"], "1");
    drop(occupied);
    h.mock.slow_text.release();
    until(|| h.app.device.active_lanes() == 0).await;
    assert_eq!(
        h.value("/v1/responses", json!({"model":"fixture","input":"retry"}))
            .await["status"],
        "completed"
    );
}

#[tokio::test]
async fn cors_preflight_bypasses_bearer_without_unprotecting_requests() {
    let h = Harness::start(true, 1000).await;
    let url = format!("{}/v1/chat/completions", h.base);
    let origin = "https://chat.example.com";
    let preflight = h.client.request(reqwest::Method::OPTIONS, &url)
        .header("Origin", origin)
        .header("Access-Control-Request-Method", "POST")
        .header("Access-Control-Request-Headers", "Content-Type, Authorization, X-Stainless-Retry-Count")
        .send().await.unwrap();
    assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
    assert_eq!(preflight.headers()["access-control-allow-origin"], "*");
    assert!(preflight.headers()["access-control-allow-methods"].to_str().unwrap().contains("POST"));
    assert_eq!(preflight.headers()["access-control-allow-headers"], "Content-Type, Authorization, X-Stainless-Retry-Count");

    let unauthorized = h.client.post(&url).header("Origin", origin).send().await.unwrap();
    assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(unauthorized.headers()["access-control-allow-origin"], "*");
    assert_eq!(h.client.get(format!("{}/health", h.base)).send().await.unwrap().status(), StatusCode::OK);
}

#[tokio::test]
async fn chat_keeps_reasoning_history_and_passes_sampling_controls() {
    let h = Harness::start(true, 1000).await;
    let messages = json!([
        {"role":"user","content":"Question"},
        {"role":"assistant","content":null,"reasoning_content":"Prior reasoning",
            "tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"call_1","content":"Tool result"}
    ]);
    for fields in [
        json!({"reasoning_effort":"high","seed":0}),
        json!({"chat_template_kwargs":{"enable_thinking":true},"seed":0}),
        json!({"reasoning_effort":"high","enable_thinking":false}),
        json!({"enable_thinking":true}),
    ] {
        let mut request = json!({"model":"fixture","messages":messages,"temperature":0.8,"top_k":17});
        request.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        h.value("/v1/chat/completions", request).await;
    }
    h.value("/v1/responses", json!({"model":"fixture","input":"test","temperature":0.8,"top_k":23,"seed":47})).await;
    let requests = h.mock.sampling_requests.lock().unwrap();
    assert_eq!((requests[0].0, requests[1].0), (0, 0));
    assert_ne!(requests[2].0, 0);
    assert_ne!(requests[3].0, 0);
    assert_ne!(requests[2].0, requests[3].0);
    assert_eq!((requests[4].0, requests[4].1), (47, Some(23)));
    for (request, reasoning) in requests.iter().zip([json!({"effort":"high"}), json!(true), json!({"effort":"none"}), json!(true)]) {
        assert_eq!(request.1, Some(17));
        assert_eq!(request.2, reasoning);
        assert_eq!(request.3[1]["content"][0]["text"], "Prior reasoning");
        assert_eq!(request.3[2]["type"], "function_call");
        assert_eq!(request.3[3]["type"], "function_call_output");
    }
}

#[tokio::test]
async fn image_generation_seeds_omitted_requests_and_keeps_explicit_values() {
    let h = Harness::start(true, 1000).await;
    for seed in [Value::Null, Value::Null, json!(0), json!(0)] {
        h.value("/v1/images/generations", json!({"model":"fixture","prompt":"test","seed":seed})).await;
    }
    let seeds = h.mock.image_seeds.lock().unwrap();
    assert_ne!(seeds[0], Some(0));
    assert_ne!(seeds[1], Some(0));
    assert_ne!(seeds[0], seeds[1]);
    assert_eq!(seeds[2..], [Some(0), Some(0)]);
    assert!(seeds.iter().all(Option::is_some));
}

#[tokio::test]
async fn partial_tool_calls_finish_for_length_with_reasoning_usage() {
    let h = Harness::start(true, 1000).await;
    let mut chat = json!({"model":"fixture","max_tokens":4,"messages":[{"role":"user","content":"test"}],
        "tools":[{"type":"function","function":{"name":"fn_1"}}],"stream_options":{"include_usage":true}});
    let body = h.value("/v1/chat/completions", chat.clone()).await;
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], "consider");
    assert!(body["choices"][0]["message"]["tool_calls"].is_null());
    assert_eq!(body["usage"]["completion_tokens_details"]["reasoning_tokens"], 2);

    chat["stream"] = json!(true);
    let response = h.post("/v1/chat/completions").json(&chat).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.text().await.unwrap();
    let chunks = data_events(&body);
    assert!(body.contains("data: [DONE]"));
    assert!(chunks.iter().any(|chunk| chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == "{"));
    assert!(chunks.iter().any(|chunk| chunk["choices"][0]["finish_reason"] == "length"));
    assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens_details"]["reasoning_tokens"], 2);

    let response = h.value("/v1/responses", json!({"model":"fixture","input":"test","max_output_tokens":4,
        "tools":[{"type":"function","name":"fn_1"}],"store":false})).await;
    assert_eq!(response["status"], "incomplete");
    assert_eq!(response["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(response["usage"]["output_tokens_details"]["reasoning_tokens"], 2);
}

#[tokio::test]
async fn oversized_model_input_returns_openai_error_before_streaming() {
    let h = Harness::start(true, 1000).await;
    for (path, request) in [
        ("/v1/responses", json!({"model":"fixture","input":"over context","stream":true})),
        ("/v1/chat/completions", json!({"model":"fixture","messages":[{"role":"user","content":"test"}],"max_tokens":1_048_577})),
    ] {
        let response = h.post(path).json(&request).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.json::<Value>().await.unwrap()["error"]["code"], "context_length_exceeded");
    }
}

#[tokio::test]
async fn drain_refuses_new_work_and_allows_an_inflight_stream_to_finish() {
    let (device, probe) = support::Mock::with(Some(support::Hold::Open), None);
    let h = Harness::start_device(true, 1000, DualGateBudget {
        metal_cap_bytes: 64, policy_cap_bytes: 100, os_reserve_bytes: 10, max_active_lanes: 8,
    }, device).await;
    let mut idle = h.ws().await;
    let stream = h.post("/v1/responses").json(&json!({"model":"fixture","input":"test","stream":true,"store":false}))
        .send().await.unwrap();
    // The existing stream holds a lane before admission is closed.
    until(|| probe.gate.reached()).await;
    h.app.begin_shutdown();
    let rejected = h.post("/v1/responses").json(&json!({"model":"fixture","input":"new"})).send().await;
    probe.gate.open();
    assert_eq!(rejected.unwrap().status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(h.get("/readyz").send().await.unwrap().status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(h.get("/health").send().await.unwrap().status(), StatusCode::OK);
    assert!(matches!(idle.next().await, Some(Ok(Message::Close(_)))));
    assert!(stream.text().await.unwrap().contains("event: response.completed"));
    h.app.drained().await;
}

#[tokio::test]
async fn websocket_drain_rejects_the_waiting_request_after_the_active_turn() {
    struct ReleaseGate(Arc<support::Gate>);
    impl Drop for ReleaseGate {
        fn drop(&mut self) {
            self.0.open();
        }
    }

    let (device, probe) = support::Mock::with(Some(support::Hold::Open), None);
    let h = Harness::start_device(true, 1000, DualGateBudget {
        metal_cap_bytes: 64, policy_cap_bytes: 100, os_reserve_bytes: 10, max_active_lanes: 8,
    }, device).await;
    let gate = ReleaseGate(probe.gate.clone());
    let mut socket = h.ws().await;
    ws_send(&mut socket, json!({
        "type":"response.create","model":"fixture","store":false,"input":"active"
    })).await;
    let active_id = ws_next(&mut socket).await["response"]["id"].clone();
    until(|| probe.gate.reached()).await;
    ws_send(&mut socket, json!({
        "type":"response.create","model":"fixture","store":false,"input":"queued","generate":false
    })).await;
    // The following message is processed only after the request ahead of it enters the FIFO.
    ws_send(&mut socket, json!({"type":"response.steer"})).await;
    assert_eq!(ws_terminal(&mut socket).await["error"]["code"], "unsupported_steer");
    h.app.begin_shutdown();
    drop(gate);

    let completed = ws_terminal(&mut socket).await;
    assert_eq!(completed["type"], "response.completed");
    assert_eq!(completed["response"]["id"], active_id);
    let rejected = ws_terminal(&mut socket).await;
    assert_eq!(rejected["error"]["code"], "device_unavailable");
    assert!(matches!(socket.next().await, Some(Ok(Message::Close(_)))));
    assert_eq!(h.mock.sampling_requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn non_streaming_chat_failure_uses_http_status_and_preserves_the_backend_message() {
    let h = Harness::start(true, 1000).await;
    let request = json!({"model":"fixture","messages":[{"role":"user","content":"test"}]});
    for (fault, code, status, kind, retry, overload) in [
        (
            Fault::new("memory_pressure", "The fixture failed before generating a token"),
            "memory_pressure",
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("1"),
            Some((true, Some(1_u64), "runtime_execution")),
        ),
        (
            Fault::new("memory_pressure", "The fixture failed before generating a token")
                .with_retry(false, None, FaultStage::L3Exhausted),
            "memory_pressure",
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            None,
            Some((false, None, "l3_exhausted")),
        ),
        (
            Fault::new("context_length_exceeded", "The fixture failed before generating a token"),
            "context_length_exceeded",
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            None,
        ),
        (
            Fault::new("output_parse_error", "The fixture failed before generating a token"),
            "output_parse_error",
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            None,
            None,
        ),
        (
            Fault::new("fixture_unknown", "The fixture failed before generating a token"),
            "internal_error",
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            None,
            None,
        ),
    ] {
        let message = fault.message.clone();
        let backend_code = fault.code;
        *h.mock.terminal_fault.lock().unwrap() = Some(fault);
        let response = h.post("/v1/chat/completions").json(&request).send().await.unwrap();
        assert_eq!(response.status(), status, "{backend_code}");
        assert_eq!(response.headers().get("retry-after").map(|value| value.to_str().unwrap()), retry);
        let expected = match overload {
            Some((retryable, retry_after_seconds, stage)) => json!({
                "error":{
                    "code":code,
                    "message":message,
                    "type":kind,
                    "retryable":retryable,
                    "retry_after_seconds":retry_after_seconds,
                    "stage":stage
                }
            }),
            None => json!({"error":{"code":code,"message":message,"type":kind}}),
        };
        assert_eq!(response.json::<Value>().await.unwrap(), expected);
    }
}

#[tokio::test]
async fn structured_503_contract_sets_retry_after_iff_retryable_across_routes() {
    let h = Harness::start(true, 1000).await;
    let chat_req = json!({"model":"fixture","messages":[{"role":"user","content":"test"}]});
    let resp_req = json!({"model":"fixture","input":"test"});

    let cases: Vec<(Fault, StatusCode, &'static str, bool, Option<u64>, &'static str)> = vec![
        (
            Fault::new("memory_pressure", "Transient memory pressure"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            true,
            Some(1),
            "runtime_execution",
        ),
        (
            Fault::new("memory_pressure", "Insufficient host memory after exhausting admission recovery")
                .with_retry(false, None, FaultStage::L3Exhausted),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            false,
            None,
            "l3_exhausted",
        ),
        (
            Fault::new("queue_timeout", "Request waited too long in queue"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            true,
            Some(5),
            "queue_wait",
        ),
        (
            Fault::new("load_timeout", "Model load timed out"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            true,
            Some(5),
            "model_load",
        ),
        (
            Fault::new("device_unavailable", "The server is draining").with_retry(
                true,
                Some(5),
                FaultStage::ServerDraining,
            ),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            true,
            Some(5),
            "server_draining",
        ),
        (
            Fault::new("device_unavailable", "Metal command buffer failed"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            false,
            None,
            "device_fault",
        ),
        (
            Fault::new("storage_unavailable", "Metadata storage is unavailable"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            true,
            Some(1),
            "runtime_execution",
        ),
        (
            Fault::new("estimate_unavailable", "Estimate missing"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            false,
            None,
            "admission_preflight",
        ),
        (
            Fault::new("pinned_budget_exceeded", "Pinned models exceed budget"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            false,
            None,
            "l3_exhausted",
        ),
        (
            Fault::new("unload_failed", "Unload barrier failed"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            false,
            None,
            "unload_barrier",
        ),
        (
            Fault::new("queue_full", "The waiting queue is full"),
            StatusCode::TOO_MANY_REQUESTS,
            "invalid_request_error",
            true,
            Some(1),
            "queue_full",
        ),
        (
            Fault::new("lane_limit", "All execution lanes are occupied"),
            StatusCode::TOO_MANY_REQUESTS,
            "invalid_request_error",
            true,
            Some(1),
            "queue_full",
        ),
    ];

    for (fault, status, kind, retryable, retry_after, stage) in &cases {
        for (path, body) in [("/v1/responses", &resp_req), ("/v1/chat/completions", &chat_req)] {
            *h.mock.prepare_fault.lock().unwrap() = Some(fault.clone());
            let response = h.post(path).json(body).send().await.unwrap();
            assert_eq!(response.status(), *status, "{path} {}", fault.code);
            let header_val = response
                .headers()
                .get("retry-after")
                .map(|v| v.to_str().unwrap().to_owned());
            if *retryable {
                assert_eq!(
                    header_val.as_deref(),
                    Some(retry_after.unwrap().to_string().as_str()),
                    "{path} {} retry-after header",
                    fault.code
                );
            } else {
                assert_eq!(header_val, None, "{path} {} must omit Retry-After", fault.code);
            }
            let payload: Value = response.json().await.unwrap();
            assert_eq!(payload["error"]["code"], fault.code);
            assert_eq!(payload["error"]["type"], *kind);
            assert_eq!(payload["error"]["retryable"], *retryable);
            assert_eq!(payload["error"]["retry_after_seconds"], json!(*retry_after));
            assert_eq!(payload["error"]["stage"], *stage);
        }
    }

    // WebSocket route uses the same structured error contract and reports `server_error` for 503.
    let mut socket = h.ws().await;
    *h.mock.prepare_fault.lock().unwrap() = Some(
        Fault::new("memory_pressure", "Insufficient host memory after exhausting admission recovery")
            .with_retry(false, None, FaultStage::L3Exhausted),
    );
    ws_send(&mut socket, json!({
        "type":"response.create","model":"fixture","store":false,"input":"ws-503"
    })).await;
    let frame = ws_terminal(&mut socket).await;
    assert_eq!(frame["type"], "error");
    assert_eq!(frame["status"], 503);
    assert_eq!(frame["error"]["type"], "server_error");
    assert_eq!(frame["error"]["code"], "memory_pressure");
    assert_eq!(frame["error"]["retryable"], false);
    assert_eq!(frame["error"]["retry_after_seconds"], Value::Null);
    assert_eq!(frame["error"]["stage"], "l3_exhausted");

    // Draining middleware returns retryable 503 with server_draining stage and Retry-After: 5.
    h.app.begin_shutdown();
    let draining = h.post("/v1/responses").json(&resp_req).send().await.unwrap();
    assert_eq!(draining.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        draining.headers().get("retry-after").map(|v| v.to_str().unwrap()),
        Some("5")
    );
    let draining_body: Value = draining.json().await.unwrap();
    assert_eq!(draining_body["error"]["code"], "device_unavailable");
    assert_eq!(draining_body["error"]["type"], "server_error");
    assert_eq!(draining_body["error"]["retryable"], true);
    assert_eq!(draining_body["error"]["retry_after_seconds"], 5);
    assert_eq!(draining_body["error"]["stage"], "server_draining");
}

#[tokio::test]
async fn non_streaming_responses_returns_failed_objects_except_for_context_overflow() {
    let h = Harness::start(true, 1000).await;
    let request = json!({"model":"fixture","input":"test"});
    let message = "The fixture failed before generating a token";
    for code in ["memory_pressure", "internal_error"] {
        *h.mock.terminal_fault.lock().unwrap() = Some(Fault::new(code, message));
        let response = h.post("/v1/responses").json(&request).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{code}");
        assert!(!response.headers().contains_key("retry-after"));
        let body = response.json::<Value>().await.unwrap();
        assert_eq!(body["status"], "failed");
        assert_eq!(body["error"], json!({"code":code,"message":message}));
        assert_eq!(body["usage"]["output_tokens"], 0);
    }

    let code = "context_length_exceeded";
    *h.mock.terminal_fault.lock().unwrap() = Some(Fault::new(code, message));
    let response = h.post("/v1/responses").json(&request).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(response.json::<Value>().await.unwrap(), json!({
        "error":{"code":code,"message":message,"type":"invalid_request_error"}
    }));
}

#[tokio::test]
async fn both_apis_validate_reasoning_efforts_against_backend_capabilities() {
    let h = Harness::start(true, 1000).await;
    for (path, request) in [
        ("/v1/responses", json!({"model":"fixture","input":"test","reasoning":{"effort":"disabled"}})),
        ("/v1/responses", json!({"model":"fixture","input":"test","reasoning":{"effort":"50"}})),
        ("/v1/chat/completions", json!({"model":"fixture","messages":[{"role":"user","content":"test"}],
            "reasoning":{"effort":"disabled"}})),
        ("/v1/chat/completions", json!({"model":"fixture","messages":[{"role":"user","content":"test"}],
            "reasoning_effort":"disabled"})),
    ] {
        let response = h.post(path).json(&request).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.json::<Value>().await.unwrap()["error"]["message"], "Unsupported reasoning_effort");
    }
    assert!(h.mock.sampling_requests.lock().unwrap().is_empty());

    h.mock.numeric_effort.store(true, Ordering::Relaxed);
    h.value("/v1/responses", json!({"model":"fixture","input":"test","reasoning":{"effort":"1"}})).await;
    h.value("/v1/chat/completions", json!({"model":"fixture","messages":[{"role":"user","content":"test"}],
        "reasoning_effort":"100"})).await;
    let response = h.post("/v1/responses")
        .json(&json!({"model":"fixture","input":"test","reasoning":{"effort":"101"}}))
        .send().await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let prepared = h.mock.sampling_requests.lock().unwrap();
    assert_eq!(prepared.len(), 2);
    assert_eq!(prepared[0].2["effort"], "1");
    assert_eq!(prepared[1].2["effort"], "100");
}

#[tokio::test]
async fn stop_sequences_hold_utf8_prefixes_and_discard_them_on_rewind() {
    let h = Harness::start(true, 1000).await;
    for (input, expected) in [("split stop", "answer "), ("rewind stop", "answer 点!"), ("partial stop", "answer 終")] {
        let response = h.post("/v1/responses").json(&json!({
            "model":"fixture", "input":input, "stop":["終点","終点別"], "stream":true, "store":false
        })).send().await.unwrap().error_for_status().unwrap();
        let events = data_events(&response.text().await.unwrap());
        let output: String = events.iter().filter(|event| event["type"] == "response.output_text.delta")
            .map(|event| event["delta"].as_str().unwrap()).collect();
        assert_eq!(output, expected);
        assert_eq!(events.last().unwrap()["response"]["status"], "completed");
    }
    for stream in [false, true] {
        let response = h.post("/v1/chat/completions").json(&json!({
            "model":"fixture", "messages":[{"role":"user","content":"split stop"}],
            "stop":"終点", "stream":stream, "stop_token_ids":[991]
        })).send().await.unwrap().error_for_status().unwrap();
        let text = response.text().await.unwrap();
        if stream {
            assert!(!text.contains("終") && !text.contains("点") && !text.contains("hidden"));
            assert!(text.contains(r#""finish_reason":"stop""#));
        } else {
            let response: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(response["choices"][0]["finish_reason"], "stop");
            assert_eq!(response["choices"][0]["message"]["content"], "answer ");
        }
    }
    assert_eq!(h.mock.last_sampling.lock().unwrap().as_ref().unwrap().stop_token_ids, [991]);
}

#[tokio::test]
async fn text_wire_rejects_unsupported_choices_and_schema_references() {
    let h = Harness::start(true, 1000).await;
    for (path, input) in [
        ("/v1/chat/completions", json!({"messages":[{"role":"user","content":"test"}]})),
        ("/v1/responses", json!({"input":"test"})),
    ] {
        for (field, value) in [
            ("n", json!(0)), ("n", json!(2)), ("logprobs", json!(true)), ("stop", json!("")),
            ("stop", json!([])), ("stop", json!(["a","b","c","d","e"])),
        ] {
            let mut body = input.clone();
            body["model"] = json!("fixture");
            body[field] = value;
            let response = h.post(path).json(&body).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path} {field}");
            assert_eq!(response.json::<Value>().await.unwrap()["error"]["type"], "invalid_request_error");
        }
    }
    for reference in ["https://example.com/schema", "#/$defs/missing", "#/$defs/loop"] {
        let response = h.post("/v1/responses").json(&json!({
            "model":"fixture", "input":"test", "text":{"format":{"type":"json_schema","name":"fixture",
                "schema":{"$ref":reference,"$defs":{"loop":{"anyOf":[{"$ref":"#/$defs/loop"},{"type":"null"}]}}}}}
        })).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(response.json::<Value>().await.unwrap()["error"]["message"].as_str().unwrap().contains("reference"));
    }
    h.value("/v1/chat/completions", json!({
        "model":"fixture", "n":1, "temperature":0.7, "top_p":0, "logprobs":false,
        "messages":[{"role":"user","content":"test"},{"role":"tool","tool_call_id":"call_fixture",
            "content":[{"type":"text","text":"first"},{"type":"text","text":"second"}]}],
        "response_format":{"type":"json_schema","json_schema":{"name":"sample","strict":false,
            "schema":{"$defs":{"Item":{"type":"object","properties":{"key":{"type":"string"}}}},
                "anyOf":[{"$ref":"#/$defs/Item"},{"type":"null"}]}}}
    })).await;
    let sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert!(matches!(sampling.contract, OutputContract::JsonSchema { strict:false, .. }));
    assert_eq!(sampling.temperature, 0.0);
    assert_eq!(h.mock.sampling_requests.lock().unwrap().last().unwrap().3[1]["output"], "firstsecond");
}

#[tokio::test]
async fn presence_penalty_forwards_valid_values_and_rejects_out_of_range() {
    let h = Harness::start(false, 1000).await;
    for penalty in [-2.0f32, 0.0, 0.75, 2.0] {
        h.value("/v1/responses", json!({"model":"fixture","input":"test","presence_penalty":penalty})).await;
        let sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
        assert_eq!(sampling.presence_penalty, penalty);

        h.value("/v1/chat/completions", json!({
            "model":"fixture",
            "messages":[{"role":"user","content":"test"}],
            "presence_penalty":penalty
        })).await;
        let sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
        assert_eq!(sampling.presence_penalty, penalty);
    }
    for bad in [-2.01f64, 2.01, 100.0] {
        let resp = h.post("/v1/responses")
            .json(&json!({"model":"fixture","input":"test","presence_penalty":bad}))
            .send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "responses should reject {bad}");
        let body: Value = resp.json().await.unwrap();
        assert!(body["error"]["message"].as_str().unwrap().contains("presence_penalty"));

        let chat = h.post("/v1/chat/completions")
            .json(&json!({"model":"fixture","messages":[{"role":"user","content":"test"}],"presence_penalty":bad}))
            .send().await.unwrap();
        assert_eq!(chat.status(), StatusCode::BAD_REQUEST, "chat should reject {bad}");
        let body: Value = chat.json().await.unwrap();
        assert!(body["error"]["message"].as_str().unwrap().contains("presence_penalty"));
    }
}

#[tokio::test]
async fn stored_responses_support_retrieval_deletion_and_private_turn_isolation() {
    let h = Harness::start(true, 1000).await;
    let path = "/v1/responses";
    let parent = h.value(path, json!({"model":"fixture","input":"parent"})).await;
    let parent_path = format!("{path}/{}", parent["id"].as_str().unwrap());
    let retrieved: Value = h.get(&parent_path).send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    assert_eq!(retrieved, parent);
    let child = h.value(path, json!({"model":"fixture","input":"child","previous_response_id":parent["id"]})).await;
    let deletion: Value = h.client.delete(format!("{}{parent_path}", h.base)).bearer_auth("fixture-token")
        .send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    assert_eq!(deletion, json!({"id":parent["id"],"object":"response.deleted","deleted":true}));
    assert_eq!(h.get(&parent_path).send().await.unwrap().status(), StatusCode::NOT_FOUND);
    let response = h.post(path).json(&json!({"model":"fixture","input":"next","previous_response_id":child["id"]}))
        .send().await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(response.json::<Value>().await.unwrap()["error"]["code"], "previous_response_not_found");

    let mut ws = h.ws().await;
    ws_send(&mut ws, json!({"type":"response.create","model":"fixture","input":"private","store":false})).await;
    let websocket = ws_terminal(&mut ws).await;
    let private = h.value(path, json!({"model":"fixture","input":"private","store":false})).await;
    let chat = h.value("/v1/chat/completions", json!({"model":"fixture","messages":[{"role":"user","content":"private"}]})).await;
    let chat_response = chat["id"].as_str().unwrap().replacen("chatcmpl-", "resp_", 1);
    for id in [private["id"].as_str().unwrap(), websocket["response"]["id"].as_str().unwrap(), &chat_response] {
        let private_path = format!("{path}/{id}");
        assert_eq!(h.get(&private_path).send().await.unwrap().status(), StatusCode::NOT_FOUND);
        assert_eq!(h.client.delete(format!("{}{private_path}", h.base)).bearer_auth("fixture-token")
            .send().await.unwrap().status(), StatusCode::NOT_FOUND);
    }
}

#[tokio::test]
async fn asset_urls_validate_hosts_and_limit_capabilities_to_one_asset() {
    let h = Harness::start(true, 1000).await;
    let path = "/v1/images/generations";
    let request = json!({"model":"fixture","prompt":"test","response_format":"url"});
    for host in ["fixture@example.com", "fixture.example.com%2f", "fixture.example.com:99999", "a.example,b.example"] {
        let result = h.post(path).header("host", host).json(&request).send().await.unwrap();
        assert_eq!(result.status(), StatusCode::BAD_REQUEST, "{host}");
    }
    let result = h.post(path).header("host", "one.example").header("host", "two.example")
        .json(&request).send().await.unwrap();
    assert_eq!(result.status(), StatusCode::BAD_REQUEST);
    let asset = h.post(path).header("x-forwarded-host", "other.example").header("x-forwarded-proto", "https")
        .json(&request).send().await.unwrap().error_for_status().unwrap().json::<Value>().await.unwrap();
    let url = asset["data"][0]["url"].as_str().unwrap();
    assert!(url.starts_with(&format!("{}/vf/v1/assets/", h.base)));
    let download = h.client.get(url).send().await.unwrap().error_for_status().unwrap();
    assert_eq!(download.headers()["cache-control"], "private, no-store");
    assert_eq!(download.headers()["referrer-policy"], "no-referrer");
    assert_eq!(download.headers()["x-content-type-options"], "nosniff");
    assert_eq!(download.bytes().await.unwrap().as_ref(), [137, 80, 78, 71]);
    assert_eq!(h.client.head(url).send().await.unwrap().status(), StatusCode::OK);
    let (asset_path, token) = url.split_once("?token=").unwrap();
    assert_eq!(h.client.get(asset_path).send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
    let second = h.value(path, request).await;
    let second_path = second["data"][0]["url"].as_str().unwrap().split_once('?').unwrap().0;
    for url in [format!("{second_path}?token={token}"), format!("{}/v1/models?token={token}", h.base)] {
        assert_eq!(h.client.get(url).send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
    }
    assert_eq!(h.client.post(url).send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
    let id = asset_path.rsplit('/').next().unwrap();
    let (digest, expiration): (Vec<u8>, i64) = h.sql().query_row(
        "SELECT token_sha256,token_expires FROM assets WHERE id=?1", [id],
        |row| Ok((row.get(0)?, row.get(1)?)),
    ).unwrap();
    use sha2::{Digest, Sha256};
    assert_eq!(digest, Sha256::digest(token).to_vec());
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    assert!((now + 1..=now + 900).contains(&expiration));
    h.sql().execute("UPDATE assets SET token_expires=0 WHERE id=?1", [id]).unwrap();
    assert_eq!(h.client.get(url).send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
    assert_eq!(h.get(asset_path.strip_prefix(&h.base).unwrap()).send().await.unwrap().status(), StatusCode::OK);
}

#[tokio::test]
async fn configured_text_default_and_image_base_apply_to_http_requests() {
    let budget = DualGateBudget {
        metal_cap_bytes: 64,
        policy_cap_bytes: 100,
        os_reserve_bytes: 10,
        max_active_lanes: 16,
    };
    let h = Harness::start_config(true, 1000, budget, support::Mock::new().0, |config, dir| {
        use vf_serve::config::{ModelEntryConfig, ModelKindConfig};
        config.models.insert("fixture".into(), ModelEntryConfig {
            path: Some(dir.to_owned()), kind: ModelKindConfig::Text,
            default_for: vec!["text".into()], ..Default::default()
        });
    }).await;
    let response = h.value("/v1/responses", json!({"input":"test"})).await;
    assert_eq!(response["model"], "fixture");
    let chat = h.value("/v1/chat/completions", json!({"messages":[{"role":"user","content":"test"}]})).await;
    assert_eq!(chat["model"], "fixture");
    let model: Value = h.get("/v1/models/fixture").send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    let all: Value = h.get("/v1/models").send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    assert_eq!(model, all["data"][0]);
    assert_eq!(model["object"], "model");
    assert!(model["created"].as_i64().unwrap() > 0);
    assert_eq!(model["resident_wired_bytes"], 12 * 1024 * 1024);
    assert_eq!(model["resident_peak_bytes"], 16 * 1024 * 1024);
    assert_eq!(model["measurement"], "measured");
    let metrics_text = h.get("/metrics").send().await.unwrap().error_for_status().unwrap().text().await.unwrap();
    let arbiter_line = metrics_text
        .lines()
        .find(|line| line.starts_with("vf_arbiter_wired_limit_bytes "))
        .expect("vf_arbiter_wired_limit_bytes gauge missing");
    let metrics_wired_limit: u64 = arbiter_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(all["wired_limit_bytes"].as_u64(), Some(metrics_wired_limit));
    assert_eq!(h.get("/v1/models/missing").send().await.unwrap().status(), StatusCode::NOT_FOUND);
    let images = Harness::start_config(true, 1000, budget, support::Mock::new().0, |config, _| {
        config.public_base_url = Some("https://images.example.com:443/prefix/".into());
    }).await;
    let image: Value = images.post("/v1/images/generations").header("host", "invalid@host")
        .header("x-forwarded-host", "other.example").json(&json!({"model":"fixture","prompt":"test","response_format":"url"}))
        .send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    assert!(image["data"][0]["url"].as_str().unwrap().starts_with("https://images.example.com:443/prefix/vf/v1/assets/"));
    assert_eq!(images.post("/v1/responses").json(&json!({"input":"test"})).send().await.unwrap().status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn api_accepts_padded_bearer_tokens_and_api_keys() {
    let h = Harness::start(true, 1000).await;
    let url = format!("{}/v1/models", h.base);
    for (name, value, status) in [
        ("authorization", "Bearer   fixture-token  ", StatusCode::OK),
        ("x-api-key", "  fixture-token  ", StatusCode::OK),
        ("authorization", "Basic fixture-token", StatusCode::UNAUTHORIZED),
        ("x-api-key", "fixture-token-extra", StatusCode::UNAUTHORIZED),
    ] {
        let response = h.client.get(&url).header(name, value).send().await.unwrap();
        assert_eq!(response.status(), status, "{name} {value}");
    }
}

#[tokio::test]
async fn image_auto_size_reaches_the_backend_as_1024_square() {
    let h = Harness::start(true, 1000).await;
    h.value("/v1/images/generations", json!({"model":"fixture","prompt":"test","size":"auto"})).await;
    let sizes = h.mock.image_sizes.lock().unwrap();
    assert!(matches!(&sizes[..], [vesperforge::protocol::ImageSizeSpec::Exact {
        width: 1024, height: 1024,
    }]));
}

#[tokio::test]
async fn chat_rejects_null_content_for_non_assistant_roles() {
    let h = Harness::start(true, 1000).await;
    for role in ["system", "developer", "user", "tool"] {
        let response = h.post("/v1/chat/completions").json(&json!({
            "model": "fixture",
            "messages": [{"role":role,"content":null}],
        })).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = response.json::<Value>().await.unwrap();
        assert_eq!(error["error"]["message"], format!("A {role} message requires non-null content"));
    }
    let response = h.post("/v1/chat/completions").json(&json!({
        "model": "fixture",
        "messages": [
            {"role":"assistant","content":null},
            {"role":"user","content":"test"}
        ],
    })).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn chat_rejects_input_audio_with_bad_request_across_roles() {
    let h = Harness::start(true, 1000).await;
    let audio_part = json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}});
    for role in ["user", "tool", "system", "developer", "assistant"] {
        let msg = if role == "tool" {
            json!({"role": "tool", "tool_call_id": "call_1", "content": [audio_part]})
        } else {
            json!({"role": role, "content": [audio_part]})
        };
        let response = h.post("/v1/chat/completions").json(&json!({
            "model": "fixture",
            "messages": [msg],
        })).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "role={role}");
        let error = response.json::<Value>().await.unwrap();
        assert_eq!(error["error"]["code"], "invalid_request", "role={role}");
        assert_eq!(
            error["error"]["message"],
            "Audio input is not supported by this checkpoint",
            "role={role}"
        );
    }
}

#[tokio::test]
async fn chat_normalizes_input_video_and_models_exposes_video_modality() {
    let h = Harness::start(true, 1000).await;
    // 1. /v1/models exposes input_modalities including "video".
    let models = h
        .client
        .get(format!("{}/v1/models", h.base))
        .bearer_auth("fixture-token")
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    let fixture = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "fixture")
        .expect("fixture model");
    assert_eq!(fixture["input_modalities"], json!(["text", "image", "video"]));

    // 2. /v1/chat/completions rejects video in system/developer/assistant and invalid fps/empty frames.
    let frame = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    for role in ["system", "developer", "assistant"] {
        let resp = h.post("/v1/chat/completions").json(&json!({
            "model": "fixture",
            "messages": [{"role": role, "content": [{"type": "input_video", "frames": [frame]}]}],
        })).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "role={role}");
    }
    for bad in [
        json!({"type": "input_video", "frames": []}),
        json!({"type": "video_url", "video_url": {"frames": [frame], "fps": 0.0}}),
        json!({"type": "input_video", "frames": [frame], "fps": -1.0}),
        json!({"type": "input_video", "frames": [frame], "detail": 7}),
    ] {
        let resp = h.post("/v1/chat/completions").json(&json!({
            "model": "fixture",
            "messages": [{"role": "user", "content": [bad]}],
        })).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // 3. Valid video_url in user and tool messages normalizes to input_video with fps preserved.
    let resp = h.post("/v1/chat/completions").json(&json!({
        "model": "fixture",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "watch"},
                {"type": "video_url", "video_url": {"frames": [frame, frame], "detail": "low", "fps": 12.0}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": [
                {"type": "input_video", "frames": [frame], "fps": 4.0}
            ]}
        ],
    })).send().await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let captured = h.mock.sampling_requests.lock().unwrap();
    let (_, _, _, input) = captured.last().unwrap();
    assert_eq!(input[0]["content"][1]["type"], "input_video");
    assert_eq!(input[0]["content"][1]["detail"], "low");
    assert_eq!(input[0]["content"][1]["fps"], 12.0);
    assert_eq!(input[1]["output"][0]["type"], "input_video");
    assert_eq!(input[1]["output"][0]["fps"], 4.0);
}

#[tokio::test]
async fn sampling_inherits_model_defaults_and_honors_explicit_overrides() {
    let h = Harness::start(true, 1000).await;
    *h.mock.generation_defaults.lock().unwrap() = vesperforge::chat::GenerationDefaults {
        temperature: Some(1.0),
        top_p: Some(0.95),
        top_k: Some(20),
        presence_penalty: Some(1.5),
    };

    // Omitted sampling inherits model defaults and enters the nonzero random seed path.
    let inherited = h.value("/v1/responses", json!({"model": "fixture", "input": "one"})).await;
    let inherited_sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert_eq!(inherited_sampling.temperature, 1.0);
    assert_eq!(inherited_sampling.top_p, 0.95);
    assert_eq!(inherited_sampling.top_k, Some(20));
    assert_eq!(inherited_sampling.presence_penalty, 1.5);
    assert_ne!(inherited_sampling.seed, 0);
    assert!(inherited_sampling.seed <= (1u64 << 53) - 1);
    assert_eq!(inherited["temperature"].as_f64().unwrap() as f32, 1.0);
    assert!((inherited["top_p"].as_f64().unwrap() as f32 - 0.95).abs() < 1e-6);

    // Explicit seed: 0 is preserved while inheriting nonzero default temperature.
    h.value("/v1/responses", json!({"model": "fixture", "input": "seeded", "seed": 0})).await;
    let seeded_sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert_eq!(seeded_sampling.temperature, 1.0);
    assert_eq!(seeded_sampling.top_p, 0.95);
    assert_eq!(seeded_sampling.top_k, Some(20));
    assert_eq!(seeded_sampling.seed, 0);

    // Explicit temperature: 0 forces greedy and suppresses model top_p/top_k.
    let greedy_temp = h
        .value("/v1/responses", json!({"model": "fixture", "input": "greedy", "temperature": 0}))
        .await;
    let sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert_eq!(sampling.temperature, 0.0);
    assert_eq!(sampling.top_p, 1.0);
    assert_eq!(sampling.top_k, None);
    assert_eq!(sampling.seed, vesperforge::protocol::SamplingSpec::default().seed);
    assert_eq!(greedy_temp["temperature"].as_f64().unwrap(), 0.0);
    assert_eq!(greedy_temp["top_p"].as_f64().unwrap(), 1.0);

    // Explicit top_p: 0 normalizes and echoes 0.0 / 1.0 with no top_k.
    let greedy_top_p = h
        .value("/v1/responses", json!({"model": "fixture", "input": "greedy-p", "top_p": 0}))
        .await;
    let sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert_eq!(sampling.temperature, 0.0);
    assert_eq!(sampling.top_p, 1.0);
    assert_eq!(sampling.top_k, None);
    assert_eq!(sampling.seed, vesperforge::protocol::SamplingSpec::default().seed);
    assert_eq!(greedy_top_p["temperature"].as_f64().unwrap(), 0.0);
    assert_eq!(greedy_top_p["top_p"].as_f64().unwrap(), 1.0);

    // Explicit top_k: 0 disables model default top_k while keeping temperature/top_p.
    let no_top_k = h
        .value("/v1/responses", json!({"model": "fixture", "input": "no-k", "top_k": 0}))
        .await;
    let sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert_eq!(sampling.temperature, 1.0);
    assert_eq!(sampling.top_p, 0.95);
    assert_eq!(sampling.top_k, None);
    assert_ne!(sampling.seed, 0);
    assert_eq!(no_top_k["temperature"].as_f64().unwrap() as f32, 1.0);
    assert!((no_top_k["top_p"].as_f64().unwrap() as f32 - 0.95).abs() < 1e-6);

    // Explicit presence_penalty: 0 overrides checkpoint default presence_penalty.
    h.value("/v1/responses", json!({"model": "fixture", "input": "no-pen", "presence_penalty": 0})).await;
    let no_pen_sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert_eq!(no_pen_sampling.presence_penalty, 0.0);

    // Chat Completions inherits model defaults and honors explicit greedy override too.
    h.value(
        "/v1/chat/completions",
        json!({"model": "fixture", "messages": [{"role": "user", "content": "chat-default"}]}),
    )
    .await;
    let sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert_eq!(sampling.temperature, 1.0);
    assert_eq!(sampling.top_p, 0.95);
    assert_eq!(sampling.top_k, Some(20));
    assert_ne!(sampling.seed, 0);

    h.value(
        "/v1/chat/completions",
        json!({"model": "fixture", "temperature": 0, "messages": [{"role": "user", "content": "chat-greedy"}]}),
    )
    .await;
    let sampling = h.mock.last_sampling.lock().unwrap().clone().unwrap();
    assert_eq!(sampling.temperature, 0.0);
    assert_eq!(sampling.top_p, 1.0);
    assert_eq!(sampling.top_k, None);
}

#[tokio::test]
async fn text_precision_wire_contract_and_reporting() {
    let h = Harness::start(true, 1000).await;
    let auto_plan = json!({
        "mask": format!("{:#x}", Plan::C_DS41_PREFILL.0),
        "names": Plan::C_DS41_PREFILL.names()
    });
    let exact_plan = json!({"mask": "0x0", "names": []});
    let exact_report = json!({"requested": "exact", "used": "exact", "plan": exact_plan});
    let fast_report = json!({"requested": "fast", "used": "fast", "plan": auto_plan});

    // 1. Non-Auto model default (Exact): omitted and explicit null inherit Exact.
    *h.mock.default_precision.lock().unwrap() = PrecisionMode::Exact;
    for precision_field in [None, Some(Value::Null)] {
        let mut body = json!({"model": "fixture", "input": "hello", "store": true});
        if let Some(p) = precision_field {
            body["precision"] = p;
        }
        let created = h.value("/v1/responses", body).await;
        assert_eq!(created["vf_precision"], exact_report);
    }
    *h.mock.default_precision.lock().unwrap() = PrecisionMode::Auto;

    // 2. POST /v1/responses (non-streaming + GET /v1/responses/{id}) for omitted, null, exact, auto, fast.
    for (precision_field, expected_requested, expected_used, expected_plan) in [
        (None, "auto", "auto", &auto_plan),
        (Some(Value::Null), "auto", "auto", &auto_plan),
        (Some(json!("exact")), "exact", "exact", &exact_plan),
        (Some(json!("auto")), "auto", "auto", &auto_plan),
        (Some(json!("fast")), "fast", "fast", &auto_plan),
        (Some(json!("veryfast")), "veryfast", "veryfast", &auto_plan),
    ] {
        let mut body = json!({"model": "fixture", "input": "hello", "store": true});
        if let Some(p) = precision_field {
            body["precision"] = p;
        }
        let created = h.value("/v1/responses", body).await;
        let expected = json!({
            "requested": expected_requested,
            "used": expected_used,
            "plan": expected_plan,
        });
        assert_eq!(created["vf_precision"], expected);
        let id = created["id"].as_str().unwrap();
        let fetched: Value = h
            .get(&format!("/v1/responses/{id}"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(fetched["vf_precision"], expected);
    }

    // Multimodal input requesting "fast" reports requested="fast", used="exact", Plan::EXACT.
    let mm = h
        .value(
            "/v1/responses",
            json!({
                "model": "fixture",
                "precision": "fast",
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "look"},
                        {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
                    ]
                }]
            }),
        )
        .await;
    assert_eq!(
        mm["vf_precision"],
        json!({"requested": "fast", "used": "exact", "plan": exact_plan})
    );

    // 3. POST /v1/responses SSE carries vf_precision on progress, created, delta, and terminal frames.
    let sse = h
        .post("/v1/responses")
        .header("X-Vesperforge-Progress", "1")
        .json(&json!({"model": "fixture", "input": "long prompt", "stream": true, "precision": "exact"}))
        .send()
        .await
        .unwrap();
    assert_eq!(sse.status(), StatusCode::OK);
    let sse_text = sse.text().await.unwrap();
    let sse_frames: Vec<Value> = sse_text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    let progress_frame = sse_frames
        .iter()
        .find(|f| f["type"] == "response.vf.progress")
        .expect("progress frame");
    let created_frame = sse_frames.iter().find(|f| f["type"] == "response.created").unwrap();
    let delta_frame = sse_frames
        .iter()
        .find(|f| f["type"] == "response.output_text.delta")
        .expect("delta frame");
    let completed_frame = sse_frames.iter().find(|f| f["type"] == "response.completed").unwrap();
    assert!(progress_frame.get("sequence_number").is_none());
    assert_eq!(progress_frame["vf_precision"], exact_report);
    assert_eq!(created_frame["vf_precision"], exact_report);
    assert_eq!(created_frame["response"]["vf_precision"], exact_report);
    assert_eq!(delta_frame["vf_precision"], exact_report);
    assert_eq!(completed_frame["vf_precision"], exact_report);
    assert_eq!(completed_frame["response"]["vf_precision"], exact_report);

    // 4. Invalid precision values on /v1/responses return 400 invalid_request with error.param == "/precision"
    //    and never echo user input (including "--precision").
    for bad in [
        json!("turbo"),
        json!("--precision"),
        json!("AUTO"),
        json!("exact "),
        json!(123),
        json!(true),
    ] {
        let resp = h
            .post("/v1/responses")
            .json(&json!({"model": "fixture", "input": "bad", "precision": bad}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{bad}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["code"], "invalid_request", "{bad}");
        assert_eq!(body["error"]["param"], "/precision", "{bad}");
        let msg = body["error"]["message"].as_str().unwrap();
        assert!(msg.contains("auto, exact, fast or veryfast"), "{body}");
        assert!(!msg.contains("--precision"), "{body}");
    }

    // 5. Fail-fast order: invalid precision is rejected before acquiring preparation/probe permits
    //    and before resolving previous_response_id history.
    {
        let tight = Harness::start_config(
            true,
            1000,
            DualGateBudget {
                metal_cap_bytes: 64,
                policy_cap_bytes: 100,
                os_reserve_bytes: 10,
                max_active_lanes: 16,
            },
            support::Mock::new().0,
            |config, _| config.max_preparations = 1,
        )
        .await;

        // Occupy the single preparation permit inside Backend::prepare.
        tight.mock.hold_prepare.store(true, Ordering::Release);
        let holder = tokio::spawn({
            let req = tight
                .post("/v1/responses")
                .json(&json!({"model": "fixture", "input": "hold-prep"}));
            async move { req.send().await.unwrap().status() }
        });
        until(|| tight.mock.prepare_gate.arrivals() > 0).await;
        let resp = tokio::time::timeout(
            Duration::from_secs(2),
            tight
                .post("/v1/responses")
                .json(&json!({
                    "model": "fixture",
                    "input": "blocked",
                    "previous_response_id": "resp_missing_parent",
                    "precision": "turbo"
                }))
                .send(),
        )
        .await
        .expect("invalid precision must fail before waiting on preparation permit")
        .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["code"], "invalid_request");
        assert_eq!(body["error"]["param"], "/precision");
        tight.mock.hold_prepare.store(false, Ordering::Release);
        tight.mock.prepare_gate.release();
        assert_eq!(holder.await.unwrap(), StatusCode::OK);

        // Occupy the single probe permit inside Backend::probe_cache.
        tight.mock.hold_probe.store(true, Ordering::Release);
        let probe_holder = tokio::spawn({
            let req = tight.post("/vf/v1/cache/probe").json(&json!({
                "api": "responses",
                "request": {"model": "fixture", "input": "hold-probe"}
            }));
            async move { req.send().await.unwrap().status() }
        });
        until(|| tight.mock.probe_gate.arrivals() > 0).await;
        // A valid probe sees 429 queue_full, proving the permit is genuinely occupied.
        let valid_full = tight
            .post("/vf/v1/cache/probe")
            .json(&json!({
                "api": "responses",
                "request": {"model": "fixture", "input": "valid-while-full"}
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(valid_full.status(), StatusCode::TOO_MANY_REQUESTS);
        // An invalid precision probe fails fast with 400 invalid_request before touching the permit.
        let resp = tight
            .post("/vf/v1/cache/probe")
            .json(&json!({
                "api": "responses",
                "request": {
                    "model": "fixture",
                    "input": "blocked",
                    "previous_response_id": "resp_missing_parent",
                    "precision": "turbo"
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["code"], "invalid_request");
        assert_eq!(body["error"]["param"], "/precision");
        tight.mock.hold_probe.store(false, Ordering::Release);
        tight.mock.probe_gate.release();
        assert_eq!(probe_holder.await.unwrap(), StatusCode::OK);
    }

    // 6. POST /v1/chat/completions (non-streaming, streaming without include_usage, streaming with include_usage).
    let chat = h
        .value(
            "/v1/chat/completions",
            json!({
                "model": "fixture",
                "precision": "fast",
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
    assert_eq!(chat["vf_precision"], fast_report);

    for include_usage in [false, true] {
        let mut req = json!({
            "model": "fixture",
            "stream": true,
            "precision": "exact",
            "messages": [{"role": "user", "content": "hi"}]
        });
        if include_usage {
            req["stream_options"] = json!({"include_usage": true});
        }
        let resp = h.post("/v1/chat/completions").json(&req).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.text().await.unwrap();
        let chunks: Vec<Value> = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        assert!(
            chunks.iter().all(|c| c["vf_precision"] == exact_report),
            "every chat stream chunk must report vf_precision: {chunks:?}"
        );
        let finish = chunks
            .iter()
            .find(|c| {
                c["choices"]
                    .as_array()
                    .is_some_and(|arr| !arr.is_empty() && !arr[0]["finish_reason"].is_null())
            })
            .expect("finish chunk");
        assert_eq!(finish["vf_precision"], exact_report);
        if include_usage {
            let usage_chunk = chunks.last().expect("usage chunk");
            assert_eq!(usage_chunk["choices"], json!([]));
            assert!(usage_chunk["usage"].is_object());
            assert_eq!(usage_chunk["vf_precision"], exact_report);
        }
    }

    let chat_vf = h
        .value(
            "/v1/chat/completions",
            json!({
                "model": "fixture",
                "precision": "veryfast",
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
    assert_eq!(
        chat_vf["vf_precision"],
        json!({"requested": "veryfast", "used": "veryfast", "plan": auto_plan})
    );

    let chat_bad = h
        .post("/v1/chat/completions")
        .json(&json!({
            "model": "fixture",
            "precision": "turbo",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_bad.status(), StatusCode::BAD_REQUEST);
    let chat_bad_body: Value = chat_bad.json().await.unwrap();
    assert_eq!(chat_bad_body["error"]["code"], "invalid_request");
    assert_eq!(chat_bad_body["error"]["param"], "/precision");

    // 7. WebSocket /v1/responses: valid returns vf_precision across created, delta, completed;
    //    invalid precision fails fast with 400 + error.param == "/precision" even while active or queue full.
    let mut ws = h.ws().await;
    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "fixture",
            "input": "ws-ok",
            "precision": "exact"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut saw_created = false;
    let mut saw_delta = false;
    let mut saw_completed = false;
    while let Some(Ok(Message::Text(text))) = ws.next().await {
        let frame: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(frame["vf_precision"], exact_report, "{frame}");
        if frame["type"] == "response.created" {
            assert_eq!(frame["response"]["vf_precision"], exact_report);
            saw_created = true;
        }
        if frame["type"] == "response.output_text.delta" {
            saw_delta = true;
        }
        if frame["type"] == "response.completed" {
            assert_eq!(frame["response"]["vf_precision"], exact_report);
            saw_completed = true;
            break;
        }
    }
    assert!(saw_created && saw_delta && saw_completed);

    // Start a slow active request, verify invalid precision fails immediately without occupying a queue slot,
    // then fill all 4 waiting slots and verify invalid precision still returns 400 invalid_request (not 429).
    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "fixture",
            "input": "slow",
            "precision": "exact"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    while let Some(Ok(Message::Text(text))) = ws.next().await {
        let frame: Value = serde_json::from_str(&text).unwrap();
        if frame["type"] == "response.output_text.delta" {
            break;
        }
    }

    // Invalid precision while active returns 400 immediately.
    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "fixture",
            "input": "ws-bad-active",
            "precision": "turbo"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err_text = match ws.next().await.unwrap().unwrap() {
        Message::Text(text) => text,
        other => panic!("expected error text frame, got {other:?}"),
    };
    let err_frame: Value = serde_json::from_str(&err_text).unwrap();
    assert_eq!(err_frame["type"], "error");
    assert_eq!(err_frame["status"], 400);
    assert_eq!(err_frame["error"]["code"], "invalid_request");
    assert_eq!(err_frame["error"]["param"], "/precision");
    assert!(
        err_frame["error"]["message"]
            .as_str()
            .unwrap()
            .contains("auto, exact, fast or veryfast"),
        "{err_frame}"
    );

    // Fill all 4 waiting slots with valid requests.
    for i in 0..4 {
        ws.send(Message::Text(
            json!({
                "type": "response.create",
                "model": "fixture",
                "input": format!("queued-{i}"),
                "precision": "exact"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    }

    // With queue full, invalid precision must still return 400 invalid_request (not 429 queue_full).
    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "fixture",
            "input": "ws-bad-full",
            "precision": "--precision"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let err_full_text = match ws.next().await.unwrap().unwrap() {
        Message::Text(text) => text,
        other => panic!("expected error text frame, got {other:?}"),
    };
    let err_full: Value = serde_json::from_str(&err_full_text).unwrap();
    assert_eq!(err_full["type"], "error");
    assert_eq!(err_full["status"], 400);
    assert_eq!(err_full["error"]["code"], "invalid_request");
    assert_eq!(err_full["error"]["param"], "/precision");
    assert!(!err_full["error"]["message"].as_str().unwrap().contains("--precision"));

    // Confirm the 4 waiting slots are indeed full by sending one more valid request -> 429 queue_full.
    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "fixture",
            "input": "overflow",
            "precision": "exact"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let overflow_text = match ws.next().await.unwrap().unwrap() {
        Message::Text(text) => text,
        other => panic!("expected queue_full error frame, got {other:?}"),
    };
    let overflow: Value = serde_json::from_str(&overflow_text).unwrap();
    assert_eq!(overflow["status"], 429);
    assert_eq!(overflow["error"]["code"], "queue_full");
    h.mock.slow_text.release();
    ws.close(None).await.unwrap();

    // 8. POST /vf/v1/cache/probe forwards valid precision and preserves response shape for both APIs,
    //    and rejects invalid values with 400 + error.param == "/precision".
    h.mock.probe_precisions.lock().unwrap().clear();
    for (precision, expected) in [
        (None, None),
        (Some(json!("exact")), Some(PrecisionMode::Exact)),
        (Some(json!("auto")), Some(PrecisionMode::Auto)),
        (Some(json!("fast")), Some(PrecisionMode::Fast)),
        (Some(json!("veryfast")), Some(PrecisionMode::VeryFast)),
    ] {
        let mut req = json!({"model": "fixture", "input": "probe"});
        if let Some(p) = precision {
            req["precision"] = p;
        }
        let resp = h
            .post("/vf/v1/cache/probe")
            .json(&json!({"api": "responses", "request": req}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let probe_body: Value = resp.json().await.unwrap();
        assert_eq!(
            probe_body,
            json!({"status": "estimated", "input_tokens": 10, "reusable_tokens": 0})
        );
        assert_eq!(*h.mock.probe_precisions.lock().unwrap().last().unwrap(), expected);
    }
    let chat_probe = h
        .post("/vf/v1/cache/probe")
        .json(&json!({
            "api": "chat_completions",
            "request": {
                "model": "fixture",
                "precision": "fast",
                "messages": [{"role": "user", "content": "probe"}]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_probe.status(), StatusCode::OK);
    let chat_probe_body: Value = chat_probe.json().await.unwrap();
    assert_eq!(
        chat_probe_body,
        json!({"status": "estimated", "input_tokens": 10, "reusable_tokens": 0})
    );
    assert_eq!(
        *h.mock.probe_precisions.lock().unwrap().last().unwrap(),
        Some(PrecisionMode::Fast)
    );

    for bad_probe in [
        json!({
            "api": "responses",
            "request": {"model": "fixture", "input": "probe", "precision": "turbo"}
        }),
        json!({
            "api": "responses",
            "request": {"model": "fixture", "input": "probe", "precision": 42}
        }),
        json!({
            "api": "chat_completions",
            "request": {
                "model": "fixture",
                "precision": "turbo",
                "messages": [{"role": "user", "content": "probe"}]
            }
        }),
    ] {
        let resp = h.post("/vf/v1/cache/probe").json(&bad_probe).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{bad_probe}");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["error"]["code"], "invalid_request", "{bad_probe}");
        assert_eq!(body["error"]["param"], "/precision", "{bad_probe}");
    }
}
