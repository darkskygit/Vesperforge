//! Concurrent text lanes through the daemon: HTTP and WebSocket requests drive the real
//! coordinator, scheduler and transport over the scripted device in `support`. Each request
//! input is a list of `key=value` words that the test backend turns into a lane.

use std::{
    collections::BTreeSet,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use futures_util::{SinkExt, StreamExt};
use reqwest::Client;
use serde_json::{Value, json};
use tokio::{net::TcpListener, task::JoinHandle};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Message, client::IntoClientRequest},
};
use vesperforge::{
    grammar::TokenMask,
    precision::{Plan, PrecisionMode},
    protocol::{SamplingSpec, SemanticEvent as E, StopReason},
    session_cache::{CacheScope, Domain, SessionCache},
    text::SnapshotRecord,
    text_engine::{Device, LaneSpec, Opened, Readout, SessionOpen, Snapshots},
};
use vf_serve::{
    App,
    backend::{
        ContextScope, ContextStoreBackend, Fault, LaneBudget, Memory, Model, PreparedText, Result,
        TextEngineBackend, TextRequest, TextRun, TextStep,
    },
    config::{Config, TextModelConfig},
    coordinator::{Coordinator, TextOptions},
    governor::DualGateBudget,
    native::{NativeText, NoImages},
};

mod support;
use support::{CHUNK, Call, Hold, Mock, Probe};

#[allow(dead_code)]
#[path = "../../../tests/support/bailing.rs"]
mod bailing_fixture;

#[test]
fn native_sampled_decode_batches_through_both_device_wrappers() {
    let fixture = bailing_fixture::session_fixture("serve-batch-sampling", false, false);
    let native = NativeText::load(TextModelConfig {
        id: "test".into(),
        checkpoint: fixture.root().into(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 16,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: None, draft_model: None, draft_quant: None,
    }).unwrap();
    let mut device = native.start_device(None, None, 4).unwrap();
    let base = Readout { spec: SamplingSpec::default(), mask: None };
    let sampling = Readout { spec: SamplingSpec { seed: 7, temperature: 0.7, ..base.spec.clone() }, mask: None };
    let grammar = Readout { mask: Some(Arc::new(TokenMask { words: vec![1 << 4] })), ..base.clone() };
    let empty = Readout { mask: Some(Arc::new(TokenMask { words: vec![0] })), ..base.clone() };
    let readouts = [base.clone(), sampling, grammar, empty];
    let mut open = |slot, plan| {
        device.open(slot, SessionOpen {
            prompt: vec![1; 3 + slot % 4], context: Some(16), stop_ids: Vec::new(),
            qsa_paging: Default::default(),
            mode: PrecisionMode::Exact, plan, mtp: false, dflash2: false, snapshots: None, media: Vec::new() }).unwrap();
        device.prefill(slot, &base).unwrap().unwrap()
    };
    let mut inputs: Vec<_> = readouts.into_iter().enumerate().map(|(slot, readout)| {
        let seed = open(slot, Plan::EXACT);
        assert_eq!(seed, open(slot + 4, Plan::EXACT));
        (slot, seed, readout)
    }).collect();
    let incompatible = open(8, Plan::C_BAILING_PREFILL);
    // An incompatible plan is rejected before the device advances either lane.
    // The default serial method would decode both lanes successfully.
    let rejected = device.decode_sampled(&[inputs[0].clone(), (8, incompatible, base)]);
    assert!(rejected.into_iter().all(|result| result.unwrap_err().to_string().contains("share one precision plan")));

    for width in [4, 3, 2] {
        let results = device.decode_sampled(&inputs[..width]);
        assert_eq!(results.len(), width);
        for ((slot, seed, readout), result) in inputs[..width].iter_mut().zip(results) {
            let single = device.decode_one(*slot + 4, *seed, readout);
            if *slot == 3 {
                assert!(result.unwrap_err().to_string().contains("no finite allowed token"));
                assert!(single.is_err());
            } else {
                let token = result.unwrap();
                assert_eq!(token, single.unwrap());
                if *slot == 2 {
                    assert_eq!(token, 4);
                }
                *seed = token;
            }
        }
    }
}

/// Turns `tag=3 prompt=300 limit=9 stop=3002 mode=exact temp=0.7 mask snap` into a lane.
struct Backend {
    cache: Arc<SessionCache>,
    _dir: tempfile::TempDir,
}

impl ContextStoreBackend for Backend {
    fn contains_tip(&self, _: &ContextScope, _: &[u8; 32]) -> bool {
        false
    }
    fn release_scope(&self, _: &ContextScope) {}
}

impl TextEngineBackend for Backend {
    fn models(&self) -> Vec<Model> {
        vec![Model { id: "mock".into(), max_position_embeddings: 1 << 20 }]
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        let input = request.input.as_str().unwrap_or_default().to_owned();
        let word = |key: &str| {
            input.split_whitespace().find_map(|word| word.strip_prefix(key)?.strip_prefix('='))
        };
        let number = |key: &str, default: u64| word(key).map_or(default, |value| value.parse().unwrap());
        let tag = number("tag", 1) as u32;
        let prompt = number("prompt", CHUNK as u64) as usize;
        let limit = request.sampling.max_output_tokens.unwrap_or_else(|| number("limit", 1));
        let has = |flag: &str| input.split_whitespace().any(|word| word == flag);
        let mode = request.precision.unwrap_or_else(|| {
            if word("mode") == Some("exact") {
                PrecisionMode::Exact
            } else {
                PrecisionMode::Auto
            }
        });
        let precision_plan = if mode == PrecisionMode::Exact {
            Plan::EXACT
        } else if has("lossy") {
            Plan::C_VERIFY_NAX_SDPA
        } else {
            Plan::EXACT
        };
        let spec = SamplingSpec {
            temperature: word("temp").map_or(0.0, |value| value.parse().unwrap()),
            ..SamplingSpec::default()
        };
        let mask = has("mask").then(|| Arc::new(TokenMask { words: vec![u32::MAX] }));
        let greedy = spec.temperature <= 0.0 && mask.is_none();
        let canonical = Domain::new([1; 32], vec![0]);
        let ragged = Domain::new([1; 32], vec![0, 1]);
        let prompt_tokens = vec![tag; prompt];
        let plan = has("restore").then(|| {
            let scope = CacheScope::durable(self.cache.clone());
            scope
                .probe(&canonical, &prompt_tokens, &[256])
                .map(|plan| (plan, false))
                .expect("restorable snapshot must exist")
        });
        let snapshots = (has("snap") || has("restore")).then(|| Snapshots {
            scope: CacheScope::durable(self.cache.clone()),
            canonical,
            ragged,
            plan,
            restored: None,
            weights: Default::default(),
        });
        Ok(PreparedText {
            vision_bytes: 0,
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: prompt_tokens,
                    context: snapshots.is_some().then_some(prompt + limit as usize),
                    stop_ids: Vec::new(),
                    mode,
                    plan: precision_plan,
                    mtp: greedy, dflash2: false,
                    qsa_paging: Default::default(),
                    snapshots, media: Vec::new() },
                readout: Readout { spec, mask },
                limit,
            },
            budget: LaneBudget {
                base: 1,
                per_token: number("bytes", 0),
                step_tokens: number("step", 16),
                max_tokens: prompt as u64 + limit,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            run: Box::new(Echo {
                id: request.id,
                limit,
                stop: word("stop").map(|value| value.parse().unwrap()),
                tokens: Vec::new(),
            }),
        })
    }
}

/// Emits each committed token as `"<token> "` and stops at `stop` or after `limit` tokens.
struct Echo {
    id: String,
    limit: u64,
    stop: Option<u32>,
    tokens: Vec<u32>,
}

impl Echo {
    fn end(&self, events: Vec<E>, stop_reason: StopReason) -> TextStep {
        TextStep::Finished {
            events,
            terminal: E::Completed {
                output_tokens: self.tokens.len() as u64,
                stop_reason,
                replay_segments: Vec::new(),
                tip_block_key: None,
            },
        }
    }
}

impl TextRun for Echo {
    fn start(&mut self, opened: Opened, token: u32) -> Result<TextStep> {
        let started = E::ResponseStarted {
            response_id: self.id.clone(),
            input_tokens: 0,
            cached_tokens: opened.cached_tokens as u64,
        };
        if self.limit == 0 {
            return Ok(self.end(vec![started], StopReason::EndTurn));
        }
        Ok(match self.accept(token)? {
            TextStep::Decode(events) => TextStep::Decode([vec![started], events].concat()),
            TextStep::Finished { events, terminal } => {
                TextStep::Finished { events: [vec![started], events].concat(), terminal }
            }
        })
    }

    fn accept(&mut self, token: u32) -> Result<TextStep> {
        if Some(token) == self.stop {
            return Ok(self.end(Vec::new(), StopReason::EndTurn));
        }
        self.tokens.push(token);
        let events = vec![E::OutputTextDelta { item_index: 0, text: format!("{token} ") }];
        if self.tokens.len() as u64 >= self.limit {
            return Ok(self.end(events, StopReason::MaxOutputTokens));
        }
        Ok(TextStep::Decode(events))
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        if self.tokens.is_empty() {
            return Err(fault);
        }
        Ok(self.end(Vec::new(), StopReason::MemoryPressure))
    }

    fn interrupt(&mut self) -> E {
        E::Interrupted { output_tokens: self.tokens.len() as u64, rolled_back_to_turn_start: true }
    }
}

struct Harness {
    app: Arc<App>,
    cache: Arc<SessionCache>,
    probe: Probe,
    base: String,
    client: Client,
    server: JoinHandle<()>,
}

impl Harness {
    async fn start(hold: Option<Hold>, fail: Option<u32>) -> Self {
        Self::configured(hold, fail, Config::default(), 1 << 40).await
    }

    async fn configured(hold: Option<Hold>, fail: Option<u32>, config: Config, wired: u64) -> Self {
        Self::with_memory(hold, fail, config, wired, 0, 0, |_| {}).await
    }

    async fn with_memory(
        hold: Option<Hold>,
        fail: Option<u32>,
        config: Config,
        wired: u64,
        resident: u64,
        evict_bytes: u64,
        configure_device: impl FnOnce(&mut Mock),
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let budget = DualGateBudget {
            metal_cap_bytes: wired,
            policy_cap_bytes: 1 << 40,
            os_reserve_bytes: 0,
            max_active_lanes: 16,
        };
        let (mut mock, probe) = Mock::with_evict(hold, fail, evict_bytes);
        configure_device(&mut mock);
        let min_resident = resident.saturating_sub(mock.streamed_table_bytes());
        let options = config.text_options();
        let device = Coordinator::with_text(
            budget,
            Duration::from_millis(1000),
            || 1 << 40,
            Memory { wired: resident, peak: resident },
            Memory { wired: min_resident, peak: min_resident },
            options,
            move || Ok(Box::new(mock)),
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let cache = Arc::new(SessionCache::open(&dir.path().join("context")).unwrap());
        let backend = Arc::new(Backend { cache: cache.clone(), _dir: dir });
        let config = Config { database: backend._dir.path().join("test.db"), max_preparations: 16, ..config };
        let app = App::with_context(config, None, backend.clone(), Arc::new(NoImages), device, backend)
            .await
            .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = app.router();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let client = Client::builder().timeout(Duration::from_secs(20)).build().unwrap();
        Self { app, cache, probe, base, client, server }
    }

    /// One non-streaming response.
    fn respond(&self, input: &str) -> JoinHandle<Value> {
        let request = self
            .client
            .post(format!("{}/v1/responses", self.base))
            .json(&json!({"model":"mock","input":input}));
        tokio::spawn(async move { request.send().await.unwrap().json::<Value>().await.unwrap() })
    }

    /// A streaming response whose body the caller reads or abandons.
    async fn stream(&self, input: &str) -> reqwest::Response {
        self.client
            .post(format!("{}/v1/responses", self.base))
            .json(&json!({"model":"mock","input":input,"stream":true}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
    }

    async fn idle(&self) {
        until(|| {
            self.app.device.active_lanes() == 0
                && self.app.device.submitted_text_lanes() == 0
                && self.probe.open_lanes() == 0
        })
        .await;
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.app.begin_shutdown();
        self.server.abort();
    }
}

async fn until(pred: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !pred() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("the expected condition was not reached");
}

/// The text a lane with `tag` produces for its output tokens `from..=to`.
fn text(tag: u32, tokens: std::ops::RangeInclusive<u32>) -> String {
    tokens.map(|n| format!("{} ", tag * 1000 + n)).collect()
}

fn output(response: &Value) -> String {
    response["output"][0]["content"][0]["text"].as_str().unwrap_or_default().to_owned()
}

/// Admit requests while the device waits in its first open, so they start together.
async fn together(h: &Harness, inputs: &[String]) -> Vec<Value> {
    let pending: Vec<_> = inputs.iter().map(|input| h.respond(input)).collect();
    until(|| h.app.device.submitted_text_lanes() == inputs.len() && h.probe.gate.reached()).await;
    h.probe.gate.open();
    let mut responses = Vec::new();
    for response in pending {
        responses.push(response.await.unwrap());
    }
    responses
}

/// Consecutive equal entries collapse into one.
fn runs(widths: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for &width in widths {
        if out.last() != Some(&width) {
            out.push(width);
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn four_equal_lanes_share_every_cohort_and_verify_2w_rows() {
    let h = Harness::start(Some(Hold::Open), None).await;
    let inputs: Vec<String> = (1..=4).map(|tag| format!("tag={tag} prompt=300 limit=9")).collect();
    let responses = together(&h, &inputs).await;
    for (tag, response) in (1..=4).zip(&responses) {
        assert_eq!(response["status"], "incomplete", "{response}");
        assert_eq!(output(response), text(tag, 1..=9));
    }
    assert_eq!(h.probe.cohort_widths(), [4, 4, 4]);
    assert_eq!(h.probe.verify_widths(), [4, 4, 4, 4]);
    let calls = h.probe.calls();
    assert_eq!(calls.iter().filter(|call| matches!(call, Call::Draft(_))).count(), 4);
    assert!(!calls.iter().any(|call| matches!(call, Call::Decode(_) | Call::Prefill(_))));
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn staggered_lanes_widen_from_one_to_four_and_narrow_back_to_one() {
    let h = Harness::start(Some(Hold::Tokens { tag: 1, tokens: 5 }), None).await;
    let first = h.respond("tag=1 prompt=100 limit=41");
    until(|| h.probe.gate.reached()).await;
    let later: Vec<_> = [(2, 11), (3, 21), (4, 31)]
        .iter()
        .map(|(tag, limit)| h.respond(&format!("tag={tag} prompt=300 limit={limit}")))
        .collect();
    until(|| h.app.device.submitted_text_lanes() == 4).await;
    h.probe.gate.open();
    assert_eq!(output(&first.await.unwrap()), text(1, 1..=41));
    for ((tag, limit), response) in [(2, 11), (3, 21), (4, 31)].into_iter().zip(later) {
        assert_eq!(output(&response.await.unwrap()), text(tag, 1..=limit));
    }
    assert_eq!(h.probe.cohort_widths(), [3, 3, 3]);
    let widths = runs(&h.probe.verify_widths());
    assert_eq!(widths.first(), Some(&1));
    assert_eq!(widths.last(), Some(&1));
    let four = widths.iter().position(|&width| width == 4).expect("a width-4 verify");
    assert!(widths[four..].contains(&3), "{widths:?}");
    // The lone lane kept decoding while its siblings prefilled.
    let calls = h.probe.calls();
    let cohorts: Vec<usize> = calls.iter().enumerate().filter(|(_, c)| matches!(c, Call::Cohort(_))).map(|(i, _)| i).collect();
    for pair in cohorts.windows(2) {
        assert!(calls[pair[0]..pair[1]].iter().any(|call| *call == Call::Verify(vec![1])));
    }
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn ended_lanes_wait_for_their_release_until_a_new_lane_opens_or_none_decodes() {
    // The memory budget holds two lanes, so the third needs what the first gave back.
    let lane = |tag: u32, limit: u32| format!("tag={tag} prompt=100 limit={limit} bytes=1 step=200");
    let h = Harness::with_memory(Some(Hold::Open), None, Config::default(), 450, 0, 0, |mock| {
        mock.keep_retired();
        mock.then_hold(Hold::Tokens { tag: 2, tokens: 21 });
    })
    .await;
    let long = h.respond(&lane(2, 61));
    let short = h.respond(&lane(1, 5));
    until(|| h.app.device.submitted_text_lanes() == 2 && h.probe.gate.reached()).await;
    h.probe.gate.open();
    assert_eq!(output(&short.await.unwrap()), text(1, 1..=5));
    until(|| h.probe.gate.reached()).await;
    // Lane 1 ended, lane 2 decodes on, and the device still keeps the state of lane 1.
    assert!(h.probe.calls().contains(&Call::Retire(1)));
    assert_eq!(h.probe.open_lanes(), 2);
    assert_eq!(h.app.device.active_lanes(), 1, "the ended lane gave back its slot");
    let next = h.respond(&lane(3, 5));
    until(|| h.app.device.submitted_text_lanes() == 2).await;
    h.probe.gate.open();
    assert_eq!(output(&next.await.unwrap()), text(3, 1..=5));
    assert_eq!(output(&long.await.unwrap()), text(2, 1..=61));
    h.idle().await;
    let calls = h.probe.calls();
    let at = |call: &Call| calls.iter().position(|other| other == call).unwrap();
    assert_eq!(at(&Call::Release(vec![1])) + 1, at(&Call::Open(3)));
    assert!(calls[at(&Call::Retire(1))..at(&Call::Release(vec![1]))]
        .iter()
        .any(|call| *call == Call::Verify(vec![2])));
    assert!(matches!(calls.last(), Some(Call::Release(_))));
}

#[tokio::test(flavor = "multi_thread")]
async fn exact_lanes_prefill_alone_and_capture_only_canonical_state() {
    let h = Harness::start(Some(Hold::Open), None).await;
    let inputs: Vec<String> = [
        "tag=1 prompt=300 limit=1 snap",
        "tag=2 prompt=300 limit=1 snap",
        "tag=3 prompt=300 limit=1 snap mode=exact",
        "tag=4 prompt=300 limit=1 snap",
    ]
    .map(String::from)
    .to_vec();
    together(&h, &inputs).await;
    let calls = h.probe.calls();
    let cohorts: Vec<&Vec<u32>> = calls.iter().filter_map(|call| match call {
        Call::Cohort(tags) => Some(tags),
        _ => None,
    }).collect();
    assert!(!cohorts.is_empty());
    assert!(cohorts.iter().all(|tags| !tags.contains(&3)));
    let captures: BTreeSet<(u32, bool)> = calls.iter().filter_map(|call| match call {
        Call::Capture(tag, ragged) => Some((*tag, *ragged)),
        _ => None,
    }).collect();
    assert_eq!(captures, BTreeSet::from([(1, true), (2, true), (3, false), (4, true)]));
    // Every lane exports at its boundary before its next chunk: exactly one chunk of it runs
    // before the export. The due lanes export in one tick, so after the first cohort the auto
    // lanes never fall back to a prefill of their own.
    for (tag, _) in &captures {
        let exported = calls.iter().position(|call| matches!(call, Call::Capture(t, _) if t == tag)).unwrap();
        let chunks_before = calls[..exported].iter().filter(|call| match call {
            Call::Cohort(tags) => tags.contains(tag),
            Call::Prefill(t) => t == tag,
            _ => false,
        }).count();
        assert_eq!(chunks_before, 1, "lane {tag} ran {chunks_before} chunks before its export");
    }
    let first_cohort = calls.iter().position(|call| matches!(call, Call::Cohort(_))).unwrap();
    assert!(
        !calls[first_cohort..].iter().any(|call| matches!(call, Call::Prefill(tag) if *tag != 3)),
        "{calls:?}"
    );
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelling_one_lane_at_any_stage_leaves_its_siblings_and_leases_intact() {
    let stages = [
        ("queued", Hold::Open),
        ("prefill", Hold::Rows { tag: 9, rows: CHUNK }),
        ("first token", Hold::Tokens { tag: 9, tokens: 1 }),
        ("verified pair", Hold::Tokens { tag: 9, tokens: 3 }),
    ];
    for (stage, hold) in stages {
        let h = Harness::start(Some(hold), None).await;
        let victim = h.stream("tag=9 prompt=300 limit=1000000").await;
        if matches!(hold, Hold::Open) {
            until(|| h.probe.gate.reached()).await;
        }
        let siblings: Vec<_> = (1..=3).map(|tag| h.respond(&format!("tag={tag} prompt=300 limit=21"))).collect();
        until(|| h.app.device.submitted_text_lanes() == 4 && h.probe.gate.reached()).await;
        drop(victim);
        h.probe.gate.open();
        for (tag, sibling) in (1..=3).zip(siblings) {
            let response = sibling.await.unwrap();
            assert_eq!(output(&response), text(tag, 1..=21), "{stage}: {response}");
        }
        h.idle().await;
        let closes = h.probe.calls().iter().filter(|call| **call == Call::Close(9)).count();
        assert_eq!(closes, 1, "{stage}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_interrupted_response_is_cancelled_and_the_connection_continues() {
    let h = Harness::start(None, None).await;
    let mut request = format!("ws{}/v1/responses", &h.base[4..]).into_client_request().unwrap();
    request.headers_mut().remove("Authorization");
    let (mut ws, _) = connect_async(request).await.unwrap();
    let send = |value: Value| Message::Text(value.to_string().into());
    ws.send(send(json!({"type":"response.create","model":"mock","store":false,
        "input":"tag=5 prompt=100 limit=1000000"}))).await.unwrap();
    let mut id = Value::Null;
    loop {
        let Message::Text(frame) = ws.next().await.unwrap().unwrap() else { continue };
        let frame: Value = serde_json::from_str(&frame).unwrap();
        if frame["type"] == "response.created" {
            id = frame["response"]["id"].clone();
        }
        if frame["type"] == "response.output_text.delta" {
            break;
        }
    }
    ws.send(send(json!({"type":"response.interrupt","response_id":id}))).await.unwrap();
    let (mut accepted, mut terminal) = (false, Value::Null);
    while !accepted || terminal.is_null() {
        let Message::Text(frame) = ws.next().await.unwrap().unwrap() else { continue };
        let frame: Value = serde_json::from_str(&frame).unwrap();
        match frame["type"].as_str() {
            Some("response.interrupt.accepted") => accepted = true,
            Some("response.incomplete") => terminal = frame,
            Some(kind) => assert_ne!(kind, "response.interrupt.failed"),
            None => {}
        }
    }
    assert_eq!(terminal["response"]["incomplete_details"]["reason"], "cancelled");
    ws.send(send(json!({"type":"response.create","model":"mock","store":false,
        "input":"tag=6 prompt=100 limit=3"}))).await.unwrap();
    loop {
        let Message::Text(frame) = ws.next().await.unwrap().unwrap() else { continue };
        let frame: Value = serde_json::from_str(&frame).unwrap();
        if frame["type"] == "response.incomplete" {
            assert_eq!(output(&frame["response"]), text(6, 1..=3));
            break;
        }
        assert_ne!(frame["type"], "response.failed");
    }
    h.idle().await;
    let calls = h.probe.calls();
    assert_eq!(calls.iter().filter(|call| **call == Call::Close(5)).count(), 1);
    assert!(calls.contains(&Call::Open(6)));
}

#[tokio::test(flavor = "multi_thread")]
async fn early_stops_and_tiny_limits_end_lanes_without_touching_siblings() {
    let h = Harness::start(Some(Hold::Open), None).await;
    let inputs: Vec<String> = [
        "tag=1 prompt=100 limit=1",
        "tag=2 prompt=100 limit=2",
        "tag=3 prompt=100 limit=50 stop=3001",
        // Row 0 of the first verified pair stops the lane: row 1 is dropped.
        "tag=4 prompt=100 limit=50 stop=4002",
        "tag=5 prompt=100 limit=7",
    ]
    .map(String::from)
    .to_vec();
    let responses = together(&h, &inputs).await;
    let expected = [text(1, 1..=1), text(2, 1..=2), String::new(), text(4, 1..=1), text(5, 1..=7)];
    for (response, expected) in responses.iter().zip(expected) {
        assert_eq!(output(response), expected, "{response}");
    }
    assert_eq!(responses[2]["status"], "completed");
    assert_eq!(responses[3]["status"], "completed");
    let calls = h.probe.calls();
    // A lane with one token left decodes plainly instead of verifying a pair.
    assert!(calls.iter().any(|call| matches!(call, Call::Decode(tags) if tags.contains(&2))));
    assert!(!calls.iter().any(|call| matches!(call, Call::Verify(tags) if tags.contains(&2))));
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn more_than_four_ready_lanes_rotate_and_every_lane_finishes() {
    let h = Harness::start(Some(Hold::Open), None).await;
    let inputs: Vec<String> = (1..=7).map(|tag| format!("tag={tag} prompt=100 limit=21")).collect();
    let responses = together(&h, &inputs).await;
    for (tag, response) in (1..=7).zip(&responses) {
        assert_eq!(output(response), text(tag, 1..=21));
    }
    let verifies: Vec<BTreeSet<u32>> = h.probe.calls().iter().filter_map(|call| match call {
        Call::Verify(tags) => Some(tags.iter().copied().collect()),
        _ => None,
    }).collect();
    assert!(verifies.iter().all(|tags| tags.len() <= 4));
    // Two consecutive steps of the full set reach every lane.
    let first_full = verifies.iter().position(|tags| tags.len() == 4).unwrap();
    let union: BTreeSet<u32> = verifies[first_full].union(&verifies[first_full + 1]).copied().collect();
    assert_eq!(union, (1..=7).collect());
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_lane_with_non_finite_logits_fails_alone() {
    let h = Harness::start(Some(Hold::Open), Some(2)).await;
    let inputs: Vec<String> = (1..=3).map(|tag| format!("tag={tag} prompt=100 limit=2")).collect();
    let responses = together(&h, &inputs).await;
    assert_eq!(responses[1]["status"], "failed", "{}", responses[1]);
    assert_eq!(output(&responses[0]), text(1, 1..=2));
    assert_eq!(output(&responses[2]), text(3, 1..=2));
    let shared = h.probe.calls().iter().any(|call| {
        matches!(call, Call::Decode(tags) if tags.iter().copied().collect::<BTreeSet<_>>() == BTreeSet::from([1, 2, 3]))
    });
    assert!(shared, "the failing lane shared its decode call");
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_reader_stalls_alone_and_its_lane_expires() {
    let config = Config { max_stall_seconds: 1, ..Config::default() };
    let h = Harness::configured(None, None, config, 1 << 40).await;
    let slow = h.stream("tag=9 prompt=100 limit=100000000").await;
    until(|| h.probe.calls().iter().filter(|call| matches!(call, Call::Verify(tags) if tags.contains(&9))).count() > 10).await;
    let siblings: Vec<_> = (1..=3).map(|tag| h.respond(&format!("tag={tag} prompt=300 limit=31"))).collect();
    for (tag, sibling) in (1..=3).zip(siblings) {
        assert_eq!(output(&sibling.await.unwrap()), text(tag, 1..=31));
    }
    // The unread lane holds its slot only until the stall limit.
    h.idle().await;
    assert!(h.probe.calls().contains(&Call::Close(9)));
    drop(slow);
}

#[tokio::test(flavor = "multi_thread")]
async fn steady_short_requests_never_hold_a_long_decode_for_more_than_one_prefill_step() {
    // Give the long lane enough event credit to stay runnable while the reader drains its output.
    let config = Config { max_event_count: 1 << 20, max_event_bytes: 1 << 30, ..Config::default() };
    let h = Harness::configured(None, None, config, 1 << 40).await;
    let long = h.stream("tag=1 prompt=100 limit=100000000").await;
    let reader = tokio::spawn(async move {
        let mut body = long.bytes_stream();
        while body.next().await.is_some() {}
    });
    until(|| h.probe.calls().iter().any(|call| matches!(call, Call::Verify(_)))).await;
    for tag in 2..=9 {
        let short = h.respond(&format!("tag={tag} prompt=500 limit=1 mode=exact"));
        assert_eq!(output(&short.await.unwrap()), text(tag, 1..=1));
    }
    reader.abort();
    h.idle().await;
    // Between two decode steps of the long lane at most one prefill step runs.
    let calls = h.probe.calls();
    let decodes: Vec<usize> = calls.iter().enumerate()
        .filter(|(_, call)| matches!(call, Call::Verify(tags) | Call::Decode(tags) if tags.contains(&1)))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(calls.iter().filter(|call| matches!(call, Call::Prefill(tag) if *tag > 1)).count(), 8 * 5);
    for pair in decodes.windows(2) {
        let prefills = calls[pair[0]..pair[1]].iter().filter(|call| matches!(call, Call::Prefill(_) | Call::Cohort(_))).count();
        assert!(prefills <= 1, "{:?}", &calls[pair[0]..=pair[1]]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn greedy_sampled_and_constrained_lanes_take_their_own_device_paths() {
    let h = Harness::start(Some(Hold::Open), None).await;
    let inputs: Vec<String> = [
        "tag=1 prompt=200 limit=9",
        "tag=2 prompt=200 limit=9 temp=0.7",
        "tag=3 prompt=200 limit=9 mask",
        "tag=4 prompt=200 limit=9",
    ]
    .map(String::from)
    .to_vec();
    let responses = together(&h, &inputs).await;
    for (tag, response) in (1..=4).zip(&responses) {
        assert_eq!(output(response), text(tag, 1..=9));
    }
    let calls = h.probe.calls();
    for special in [2, 3] {
        assert!(calls.contains(&Call::Sampled(special)));
        assert!(calls.iter().all(|call| match call {
            Call::Verify(tags) | Call::Decode(tags) => !tags.contains(&special),
            _ => true,
        }));
    }
    let all = BTreeSet::from([1, 2, 3, 4]);
    let pair = BTreeSet::from([1, 4]);
    let set = |tags: &Vec<u32>| tags.iter().copied().collect::<BTreeSet<u32>>();
    assert!(calls.iter().any(|call| matches!(call, Call::Cohort(tags) if set(tags) == all)));
    assert!(calls.iter().any(|call| matches!(call, Call::Verify(tags) if set(tags) == pair)));
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn lanes_reserve_memory_in_steps_and_evict_before_failing() {
    // 500-byte cap with 200 resident bytes: initial reservation for a 100-token prompt is
    // 233 bytes (total 433), growing to 133 tokens reaches 467, and growing to 150 tokens
    // reaches 501. Evicting 200 resident bytes drops the total to 301 so the retry succeeds
    // and the lane completes all 60 tokens.
    let h = Harness::with_memory(None, None, Config::default(), 500, 200, 200, |_| {}).await;
    let recovered = h.respond("tag=1 prompt=100 limit=60 bytes=2").await.unwrap();
    assert_eq!(output(&recovered), text(1, 1..=60), "{recovered}");
    assert_eq!(h.probe.evictions.load(Ordering::Relaxed), 1);
    // A lane that reaches the memory cap keeps the output it generated.
    let grows = h.respond("tag=2 prompt=100 limit=1000 bytes=2").await.unwrap();
    assert_eq!(grows["status"], "incomplete");
    assert_eq!(grows["incomplete_details"]["reason"], "memory_pressure");
    assert!(grows["error"].is_null());
    let tokens = grows["usage"]["output_tokens"].as_u64().unwrap();
    assert!(tokens > 0);
    assert_eq!(output(&grows), text(2, 1..=tokens.try_into().unwrap()));
    assert_eq!(h.probe.evictions.load(Ordering::Relaxed), 2);
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_large_window_grows_only_to_the_leased_capacity() {
    for (prompt, max_output_tokens) in [(100, Some(100_000)), (66_000, None)] {
        let cap = 1 + 2 * (prompt + 17) as u64;
        let h = Harness::with_memory(None, None, Config::default(), cap, 0, 0, |_| {}).await;
        let mut request = json!({
            "model": "mock",
            "input": format!("tag=1 prompt={prompt} bytes=2 step=4 limit=100000"),
        });
        if let Some(limit) = max_output_tokens {
            request["max_output_tokens"] = json!(limit);
        }
        let response: Value = h.client.post(format!("{}/v1/responses", h.base))
            .json(&request).send().await.unwrap().json().await.unwrap();
        assert_eq!(response["status"], "incomplete");
        assert_eq!(response["incomplete_details"]["reason"], "memory_pressure");
        assert_eq!(response["usage"]["output_tokens"], 15);
        assert_eq!(output(&response), text(1, 1..=15));
        assert_eq!(*h.probe.context_limits.lock().unwrap(),
            [(1, prompt + 4), (1, prompt + 9), (1, prompt + 15)]);
        h.idle().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn growth_failure_before_first_token_fails_the_response() {
    let h = Harness::with_memory(None, None, Config::default(), 203, 0, 0, |_| {}).await;
    let response = h.respond("tag=1 prompt=100 limit=60 bytes=2 step=1").await.unwrap();
    assert_eq!(response["status"], "failed");
    assert_eq!(response["error"]["code"], "memory_pressure");
    assert_eq!(response["usage"]["output_tokens"], 0);
    assert!(output(&response).is_empty());
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn streamed_load_and_forward_eviction_reduce_resident_admission_bytes() {
    // The full checkpoint exceeds the cap in the first case. The second case
    // admits the prompt and crosses the old limit on a later decode boundary.
    for (resident, freed, configure) in [
        (550, 0, (|device: &mut Mock| device.stream_at_load(400)) as fn(&mut Mock)),
        (200, 200, Mock::evict_on_prefill),
    ] {
        let h = Harness::with_memory(None, None, Config::default(), 500, resident, freed, configure).await;
        let response = h.respond("tag=1 prompt=100 limit=60 bytes=2").await.unwrap();
        assert_eq!(output(&response), text(1, 1..=60), "{response}");
        assert_eq!(h.probe.evictions.load(Ordering::Relaxed), 0);
        h.idle().await;
    }
}

#[test]
fn startup_rejects_before_loading_when_minimum_resident_exceeds_headroom() {
    let budget = DualGateBudget {
        metal_cap_bytes: 1 << 40,
        policy_cap_bytes: 1 << 40,
        os_reserve_bytes: 0,
        max_active_lanes: 4,
    };
    let loaded = Arc::new(AtomicUsize::new(0));
    let flag = loaded.clone();
    let err = Coordinator::with_text(
        budget,
        Duration::from_millis(200),
        || 100,
        Memory { wired: 300, peak: 300 },
        Memory { wired: 150, peak: 150 },
        TextOptions { stall_limit: Duration::from_secs(30) },
        move || {
            flag.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(Mock::new().0))
        },
    )
    .err()
    .expect("startup must reject before loading when lower bound exceeds OS headroom");
    assert!(err.to_string().contains("headroom"), "{err}");
    assert_eq!(loaded.load(Ordering::Relaxed), 0);

    // When streamable tables pull the minimum resident footprint within OS headroom,
    // startup proceeds and subtracts the streamed bytes after loading.
    let (mut mock, _) = Mock::new();
    mock.stream_at_load(200);
    let device = Coordinator::with_text(
        budget,
        Duration::from_millis(200),
        || 120,
        Memory { wired: 300, peak: 300 },
        Memory { wired: 100, peak: 100 },
        TextOptions { stall_limit: Duration::from_secs(30) },
        move || Ok(Box::new(mock)),
    )
    .expect("streaming lower bound fits within OS headroom")
    .with_memory_pressure_sampler(|| 0);
    drop(device);
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_cancellation_ends_every_lane_with_a_terminal_event() {
    let h = Harness::start(None, None).await;
    let mut streams = Vec::new();
    for tag in 1..=16 {
        streams.push(h.stream(&format!("tag={tag} prompt=200 limit=100000000")).await);
    }
    until(|| h.probe.open_lanes() == 16).await;
    h.app.begin_shutdown();
    h.app.abort_token().cancel();
    for stream in streams {
        let body = stream.text().await.unwrap();
        assert!(body.contains("\"response.incomplete\""), "{}", &body[body.len().saturating_sub(400)..]);
    }
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelled_cohort_lane_retains_lease_until_shared_cohort_flushes() {
    // Each lane reserves 1 + 501 = 502 bytes (prompt=500, limit=1, bytes=1).
    // Four lanes need 2008 bytes, five lanes need 2510 bytes. A 2200-byte cap sits
    // strictly between the pre-release peak (4 + 1 = 2510) and post-release peak (3 + 1 = 2008).
    let h = Harness::with_memory(Some(Hold::Open), None, Config::default(), 2200, 0, 0, |mock| {
        mock.defer_cohorts();
        mock.then_hold(Hold::Rows { tag: 1, rows: CHUNK });
        mock.then_hold(Hold::BeforeCohort { width: 3 });
    })
    .await;

    let mut ws_req = format!("ws{}/v1/responses", &h.base[4..]).into_client_request().unwrap();
    ws_req.headers_mut().remove("Authorization");
    let (mut ws, _) = connect_async(ws_req).await.unwrap();
    ws.send(Message::Text(
        json!({"type":"response.create","model":"mock","store":false,"input":"tag=1 prompt=500 limit=1 bytes=1"})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    until(|| h.probe.gate.reached()).await;
    let siblings: Vec<_> = (2..=4)
        .map(|tag| h.respond(&format!("tag={tag} prompt=500 limit=1 bytes=1")))
        .collect();
    until(|| h.app.device.submitted_text_lanes() == 4).await;
    // Release Hold::Open so all four lanes enter one W=4 prefill cohort.
    h.probe.gate.open();

    // Pause after the first W=4 cohort chunk while the shared cohort is active.
    until(|| h.probe.gate.reached()).await;
    assert_eq!(h.probe.cohort_widths(), [4]);
    // Close lane 1's WebSocket and wait for server EOF so its cancellation token is set
    // before resuming into the next tick.
    ws.close(None).await.unwrap();
    while let Some(Ok(_)) = ws.next().await {}
    h.probe.gate.open();

    until(|| h.probe.gate.reached()).await;
    assert_eq!(h.probe.open_lanes(), 3);
    assert_eq!(h.app.device.active_lanes(), 4);

    // Before the shared cohort flushes, a 5th lane must be rejected under the tight cap.
    let rejected = h
        .client
        .post(format!("{}/v1/responses", h.base))
        .json(&json!({"model": "mock", "input": "tag=5 prompt=500 limit=1 bytes=1"}))
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let err_body: Value = rejected.json().await.unwrap();
    assert_eq!(err_body["error"]["code"], "memory_pressure");

    // Release BeforeCohort(3) so the surviving lanes flush the shared cohort and lane 1's
    // retained lease is immediately released.
    h.probe.gate.open();
    until(|| h.app.device.active_lanes() <= 3).await;

    let admitted = h.respond("tag=5 prompt=500 limit=1 bytes=1").await.unwrap();
    assert_eq!(output(&admitted), text(5, 1..=1), "{admitted}");
    for (tag, sibling) in (2..=4).zip(siblings) {
        let response = sibling.await.unwrap();
        assert_eq!(output(&response), text(tag, 1..=1), "{response}");
    }
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelling_every_lane_in_a_cohort_releases_all_retained_leases() {
    let h = Harness::with_memory(Some(Hold::Open), None, Config::default(), 2200, 0, 0, |mock| {
        mock.defer_cohorts();
        mock.then_hold(Hold::Rows { tag: 1, rows: CHUNK });
    })
    .await;

    let mut streams = Vec::new();
    streams.push(h.stream("tag=1 prompt=500 limit=1 bytes=1").await);
    until(|| h.probe.gate.reached()).await;
    for tag in 2..=4 {
        streams.push(h.stream(&format!("tag={tag} prompt=500 limit=1 bytes=1")).await);
    }
    until(|| h.app.device.submitted_text_lanes() == 4).await;
    h.probe.gate.open();

    until(|| h.probe.gate.reached()).await;
    assert_eq!(h.probe.cohort_widths(), [4]);
    drop(streams);
    h.probe.gate.open();

    h.idle().await;
    let admitted = h.respond("tag=5 prompt=500 limit=1 bytes=1").await.unwrap();
    assert_eq!(output(&admitted), text(5, 1..=1), "{admitted}");
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn snapshot_restore_drains_retired_state_before_disk_read() {
    let cache_cell: Arc<OnceLock<Arc<SessionCache>>> = Arc::new(OnceLock::new());
    let release_read_bytes = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cache_for_hook = cache_cell.clone();
    let bytes_for_hook = release_read_bytes.clone();
    let lane = |tag: u32, prompt: u32, limit: u32, extra: &str| {
        format!("tag={tag} prompt={prompt} limit={limit} bytes=1 step=400 {extra}")
    };
    let h = Harness::with_memory(Some(Hold::Open), None, Config::default(), 750, 0, 0, move |mock| {
        mock.keep_retired();
        mock.then_hold(Hold::Tokens { tag: 2, tokens: 21 });
        mock.on_release(move || {
            let bytes = cache_for_hook
                .get()
                .expect("cache initialized")
                .store()
                .io_counters()
                .read_bytes;
            bytes_for_hook.lock().unwrap().push(bytes);
        });
    })
    .await;
    let _ = cache_cell.set(h.cache.clone());

    let canonical = Domain::new([1; 32], vec![0]);
    let tokens = vec![3u32; 300];
    let scope = CacheScope::durable(h.cache.clone());
    assert!(
        scope
            .store(&canonical, &tokens, 256, |missing, sink| {
                missing.iter().all(|&end| {
                    let block = vec![(end / 256) as u8; 16];
                    sink(SnapshotRecord::Block { end: end as usize, bytes: &block, cells: 0 })
                }) && sink(SnapshotRecord::Anchor { end: 256, bytes: b"anchor-256" })
            })
            .is_some()
    );
    until(|| scope.probe(&canonical, &tokens, &[256]).is_some()).await;
    assert_eq!(h.cache.store().io_counters().read_bytes, 0);

    let long = h.respond(&lane(2, 100, 61, ""));
    let short = h.respond(&lane(1, 100, 5, ""));
    until(|| h.app.device.submitted_text_lanes() == 2 && h.probe.gate.reached()).await;
    h.probe.gate.open();
    assert_eq!(output(&short.await.unwrap()), text(1, 1..=5));
    until(|| h.probe.gate.reached()).await;
    assert!(h.probe.calls().contains(&Call::Retire(1)));
    assert_eq!(h.probe.open_lanes(), 2);
    assert_eq!(h.app.device.active_lanes(), 1);

    let next = h.respond(&lane(3, 300, 5, "restore"));
    until(|| h.app.device.active_lanes() == 2).await;
    h.probe.gate.open();
    assert_eq!(output(&next.await.unwrap()), text(3, 1..=5));
    assert_eq!(output(&long.await.unwrap()), text(2, 1..=61));
    h.idle().await;

    let recorded = release_read_bytes.lock().unwrap().clone();
    assert!(!recorded.is_empty());
    assert_eq!(recorded[0], 0, "retired device state must free before snapshot payload read");
    assert!(h.cache.store().io_counters().read_bytes > 0);
    assert!(h.probe.restored.lock().unwrap().contains(&(3, true)));
    let calls = h.probe.calls();
    let at = |call: &Call| calls.iter().position(|other| other == call).unwrap();
    assert!(at(&Call::Release(vec![1])) < at(&Call::Open(3)));
}

#[tokio::test(flavor = "multi_thread")]
async fn drain_retired_does_not_block_when_no_lanes_are_retired() {
    let h = Harness::start(Some(Hold::Tokens { tag: 1, tokens: 1 }), None).await;
    let active = h.respond("tag=1 prompt=100 limit=5");
    until(|| h.probe.gate.reached()).await;
    tokio::time::timeout(Duration::from_secs(1), h.app.device.drain_retired())
        .await
        .expect("drain_retired must not wait on the device thread when nothing is retired")
        .unwrap();
    h.probe.gate.open();
    assert_eq!(output(&active.await.unwrap()), text(1, 1..=5));
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelling_during_drain_retired_releases_lease_without_disk_read() {
    let lane = |tag: u32, prompt: u32, limit: u32, extra: &str| {
        format!("tag={tag} prompt={prompt} limit={limit} bytes=1 step=400 {extra}")
    };
    let h = Harness::with_memory(Some(Hold::Open), None, Config::default(), 750, 0, 0, |mock| {
        mock.keep_retired();
        mock.then_hold(Hold::Tokens { tag: 2, tokens: 21 });
    })
    .await;

    let canonical = Domain::new([1; 32], vec![0]);
    let tokens = vec![3u32; 300];
    let scope = CacheScope::durable(h.cache.clone());
    assert!(
        scope
            .store(&canonical, &tokens, 256, |missing, sink| {
                missing.iter().all(|&end| {
                    let block = vec![(end / 256) as u8; 16];
                    sink(SnapshotRecord::Block { end: end as usize, bytes: &block, cells: 0 })
                }) && sink(SnapshotRecord::Anchor { end: 256, bytes: b"anchor-256" })
            })
            .is_some()
    );
    until(|| scope.probe(&canonical, &tokens, &[256]).is_some()).await;
    assert_eq!(h.cache.store().io_counters().read_bytes, 0);

    let long = h.respond(&lane(2, 100, 61, ""));
    let short = h.respond(&lane(1, 100, 5, ""));
    until(|| h.app.device.submitted_text_lanes() == 2 && h.probe.gate.reached()).await;
    h.probe.gate.open();
    assert_eq!(output(&short.await.unwrap()), text(1, 1..=5));
    until(|| h.probe.gate.reached()).await;
    assert_eq!(h.app.device.active_lanes(), 1);

    // Start a restore request over WebSocket that blocks inside `drain_retired()`, then close the
    // socket to cancel its token before the device thread resumes. Its lease must release without
    // reading any snapshot payload from disk.
    let mut ws_req = format!("ws{}/v1/responses", &h.base[4..]).into_client_request().unwrap();
    ws_req.headers_mut().remove("Authorization");
    let (mut ws, _) = connect_async(ws_req).await.unwrap();
    ws.send(Message::Text(
        json!({"type":"response.create","model":"mock","store":false,"input":lane(3, 300, 5, "restore")})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    until(|| h.app.device.active_lanes() == 2).await;
    ws.close(None).await.unwrap();
    while let Some(Ok(_)) = ws.next().await {}
    until(|| h.app.device.active_lanes() == 1).await;
    assert_eq!(h.cache.store().io_counters().read_bytes, 0);

    h.probe.gate.open();
    assert_eq!(output(&long.await.unwrap()), text(2, 1..=61));
    assert_eq!(h.cache.store().io_counters().read_bytes, 0);
    h.idle().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn mixed_precision_batch_isolates_exact_lane_and_reports_vf_precision() {
    let h = Harness::start(Some(Hold::Rows { tag: 1, rows: CHUNK }), None).await;
    let send = |input: String, precision: &'static str| {
        let client = h.client.clone();
        let url = format!("{}/v1/responses", h.base);
        tokio::spawn(async move {
            client
                .post(url)
                .json(&json!({"model": "mock", "input": input, "precision": precision}))
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        })
    };

    // Solo baseline for the exact request (tag 10).
    let solo = send("tag=10 prompt=512 limit=6".into(), "exact").await.unwrap();
    let solo_text = output(&solo);
    assert_eq!(solo_text, text(10, 1..=6));
    assert_eq!(
        solo["vf_precision"],
        json!({"requested": "exact", "used": "exact", "plan": {"mask": "0x0", "names": []}})
    );
    h.idle().await;

    // Concurrent exact (tag 10) alongside auto (tag 1) and fast (tag 2).
    // Stream fast and exact so we observe `response.created` (emitted only after `enqueue_text`)
    // before opening the gate on auto, guaranteeing all three lanes are enqueued together.
    let spawn_stream = |input: String, precision: &'static str| {
        let client = h.client.clone();
        let url = format!("{}/v1/responses", h.base);
        let (created_tx, created_rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let resp = client
                .post(url)
                .json(&json!({"model": "mock", "input": input, "precision": precision, "stream": true}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            let mut stream = resp.bytes_stream();
            let mut buf = String::new();
            let mut created_tx = Some(created_tx);
            let mut completed = None;
            while let Some(chunk) = stream.next().await {
                buf.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
                while let Some(pos) = buf.find('\n') {
                    let line = buf[..pos].trim_end_matches('\r').to_owned();
                    buf.drain(..=pos);
                    if let Some(data) = line.strip_prefix("data: ") {
                        let frame: Value = serde_json::from_str(data).unwrap();
                        if frame["type"] == "response.created"
                            && let Some(tx) = created_tx.take()
                        {
                            let _ = tx.send(());
                        }
                        if matches!(
                            frame["type"].as_str(),
                            Some("response.completed" | "response.incomplete")
                        ) {
                            completed = Some(frame["response"].clone());
                        }
                    }
                }
            }
            completed.expect("stream must emit response.completed")
        });
        (created_rx, handle)
    };

    let baseline_calls = h.probe.calls().len();
    let auto_req = send("tag=1 prompt=512 limit=6 lossy".into(), "auto");
    until(|| h.probe.gate.reached()).await;
    let (fast_created, fast_req) = spawn_stream("tag=2 prompt=512 limit=6 lossy".into(), "fast");
    let (exact_created, exact_req) = spawn_stream("tag=10 prompt=512 limit=6 lossy".into(), "exact");
    let created = tokio::time::timeout(Duration::from_secs(4), async {
        (fast_created.await, exact_created.await)
    })
    .await;
    h.probe.gate.open();
    let (fast_created, exact_created) = created
        .expect("fast and exact must both enqueue and emit response.created before opening gate");
    fast_created.expect("fast stream must emit response.created");
    exact_created.expect("exact stream must emit response.created");

    let (auto_res, fast_res, exact_res) = (
        auto_req.await.unwrap(),
        fast_req.await.unwrap(),
        exact_req.await.unwrap(),
    );
    h.idle().await;

    assert_eq!(output(&exact_res), solo_text);
    assert_eq!(output(&auto_res), text(1, 1..=6));
    assert_eq!(output(&fast_res), text(2, 1..=6));

    let lossy_plan = json!({
        "mask": format!("{:#x}", Plan::C_VERIFY_NAX_SDPA.0),
        "names": Plan::C_VERIFY_NAX_SDPA.names(),
    });
    assert_eq!(
        exact_res["vf_precision"],
        json!({"requested": "exact", "used": "exact", "plan": {"mask": "0x0", "names": []}})
    );
    assert_eq!(
        auto_res["vf_precision"],
        json!({"requested": "auto", "used": "auto", "plan": lossy_plan})
    );
    assert_eq!(
        fast_res["vf_precision"],
        json!({"requested": "fast", "used": "fast", "plan": lossy_plan})
    );

    // Verify auto (tag 1) and fast (tag 2) actually shared at least one multi-lane call,
    // while exact (tag 10) never joined any multi-lane cohort, decode, or verify call.
    let calls = h.probe.calls();
    let concurrent_calls = &calls[baseline_calls..];
    let mut shared_auto_fast = false;
    for call in concurrent_calls {
        match call {
            Call::Cohort(tags) => {
                assert!(
                    !tags.contains(&10),
                    "exact lane must not join ragged prefill cohort: {call:?}"
                );
                if tags.contains(&1) && tags.contains(&2) {
                    shared_auto_fast = true;
                }
            }
            Call::Decode(tags) | Call::Verify(tags) => {
                if tags.contains(&10) {
                    assert!(
                        tags.iter().all(|&t| t == 10),
                        "exact lane must not share a decode/verify batch with auto/fast lanes: {call:?}"
                    );
                }
                if tags.contains(&1) && tags.contains(&2) {
                    shared_auto_fast = true;
                }
            }
            _ => {}
        }
    }
    assert!(
        shared_auto_fast,
        "expected auto and fast lanes to share at least one multi-lane call: {concurrent_calls:?}"
    );
}
