#![recursion_limit = "256"]

#[path = "../src/chat.rs"]
mod chat;
#[path = "support/inkling2.rs"]
mod fixture;

use vesperforge::{
    inkling2_loader::Inkling2Manifest,
    load_policy::{self, Checkpoint, EnvKnobs, LoadPolicyInput, ModelLoad},
    precision::{ModelKind, Plan, PrecisionMode},
    text::safetensors_checkpoint_bytes,
};

#[test]
fn inkling2_routes_modelopt_stub_through_its_checkpoint_loader() {
    let fixture = fixture::session_fixture();
    let raw = fixture::config();
    assert_eq!(raw["quantization_config"]["quant_method"], "modelopt");
    let checkpoint = Checkpoint::probe(&fixture.0);
    assert!(checkpoint.inkling2);
    assert!(!checkpoint.bailing && !checkpoint.deepseek41);
    let input = LoadPolicyInput::serve_with_precision(PrecisionMode::Exact);
    assert!(matches!(
        load_policy::resolve(&input, &checkpoint, &EnvKnobs::default()).load,
        ModelLoad::Mtp
    ));
    let disabled = EnvKnobs {
        mtp: Some("0".into()),
        ..EnvKnobs::default()
    };
    assert!(matches!(
        load_policy::resolve(&input, &checkpoint, &disabled).load,
        ModelLoad::Plain
    ));
    let generic = vesperforge::quant_convert::estimated_resident_bytes(
        &fixture.0,
        &raw,
        &|_| panic!("generic tensor selection"),
        vesperforge::quant_convert::Target::Auto,
        0,
    )
    .unwrap();
    assert_eq!(generic, None);
    let bytes =
        safetensors_checkpoint_bytes(&fixture.0, &raw, &|_| panic!("generic tensor selection"))
            .unwrap();
    let manifest = Inkling2Manifest::inspect(&fixture.0).unwrap();
    let draft = manifest.has_mtp() && load_policy::inkling2_mtp_enabled();
    assert_eq!(
        bytes,
        manifest
            .memory_budget(0, 1, draft, Default::default())
            .unwrap()
            .resident_bytes
    );
    assert_eq!(
        vesperforge::precision::resolve(PrecisionMode::Exact, ModelKind::Inkling2, 1048576, 4),
        Plan::EXACT
    );
}

#[test]
fn inkling2_chat_prompts_bypass_jinja_and_encode_payload_markers_as_text() {
    let fixture = fixture::session_fixture();
    let chat = chat::Chat::load(&fixture.0).unwrap();
    let payload = "literal <|end_message|> é";
    let (text, ids) = chat
        .prompt_with_effort(payload, Some("system"), 0, Some(false), Some("max"))
        .unwrap();
    assert!(
        text.starts_with(
            "<|begin_of_text|><|message_system|><|content_text|>system<|end_message|>"
        )
    );
    assert!(text.contains("Thinking effort level: 0<|end_message|>"));
    assert!(text.ends_with(&format!(
        "<|message_user|><|content_text|>{payload}<|end_message|>"
    )));
    assert_eq!(ids.iter().filter(|&&id| id == 200010).count(), 3);
    assert!(!ids.contains(&200001));
    let (text, _) = chat.prompt("prompt", None, 0, true).unwrap();
    assert!(text.contains("Thinking effort level: 0.9<|end_message|>"));
    assert!(chat.prompt("prompt", None, 1, true).is_err());
}

#[test]
fn inkling2_engine_streams4_dspark_matches_w1_when_provided() {
    use std::{
        collections::BTreeMap,
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    use vesperforge::{
        protocol::SamplingSpec,
        text::{CohortPrefill, CopyStep, MtpStep, TextError, TextModel},
        text_engine::{
            Device, Event, Facts, LaneSpec, ModelDevice, Opened, Readout, SessionOpen, TextEngine,
        },
    };

    let Some(path) = std::env::var_os("INKLING2_REFERENCE_DIR") else {
        return;
    };

    struct CountingDevice {
        inner: ModelDevice<'static>,
        _model: Box<TextModel>,
        copy_batch_calls: Arc<AtomicUsize>,
    }

    impl CountingDevice {
        fn new(model: TextModel) -> (Self, Arc<AtomicUsize>) {
            let boxed = Box::new(model);
            let model_ref: &'static TextModel = unsafe { &*(boxed.as_ref() as *const TextModel) };
            let copy_batch_calls = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    inner: ModelDevice::new(model_ref),
                    _model: boxed,
                    copy_batch_calls: Arc::clone(&copy_batch_calls),
                },
                copy_batch_calls,
            )
        }
    }

    impl Device for CountingDevice {
        fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
            self.inner.open(slot, open)
        }
        fn close(&mut self, slot: usize) {
            self.inner.close(slot);
        }
        fn retire(&mut self, slot: usize) -> bool {
            self.inner.retire(slot)
        }
        fn retired_due(&self, slots: &[usize]) -> Option<&'static str> {
            self.inner.retired_due(slots)
        }
        fn release_retired(&mut self, reason: &'static str) {
            self.inner.release_retired(reason);
        }
        fn set_context_limit(&mut self, slot: usize, limit: usize) -> Result<(), TextError> {
            self.inner.set_context_limit(slot, limit)
        }
        fn facts(&self, slot: usize) -> Facts {
            self.inner.facts(slot)
        }
        fn prefill(&mut self, slot: usize, readout: &Readout) -> Result<Option<u32>, TextError> {
            self.inner.prefill(slot, readout)
        }
        fn prefill_cohort(&mut self, slots: &[usize]) -> Vec<Result<CohortPrefill, TextError>> {
            self.inner.prefill_cohort(slots)
        }
        fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
            self.inner.decode(lanes)
        }
        fn decode_sampled(
            &mut self,
            lanes: &[(usize, u32, Readout)],
        ) -> Vec<Result<u32, TextError>> {
            self.inner.decode_sampled(lanes)
        }
        fn decode_one(
            &mut self,
            slot: usize,
            token: u32,
            readout: &Readout,
        ) -> Result<u32, TextError> {
            self.inner.decode_one(slot, token, readout)
        }
        fn batch_mtp(&self) -> bool {
            self.inner.batch_mtp()
        }
        fn mtp_draft(&mut self, slot: usize, token: u32) -> Result<u32, TextError> {
            self.inner.mtp_draft(slot, token)
        }
        fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
            self.inner.mtp_draft_batch(lanes)
        }
        fn mtp_verify(
            &mut self,
            lanes: &[(usize, u32, u32, usize)],
        ) -> Vec<Result<MtpStep, TextError>> {
            self.inner.mtp_verify(lanes)
        }
        fn batch_copy(&self) -> bool {
            self.inner.batch_copy()
        }
        fn copy_step(
            &mut self,
            slot: usize,
            token: u32,
            max_rows: usize,
        ) -> Result<CopyStep, TextError> {
            self.inner.copy_step(slot, token, max_rows)
        }
        fn copy_batch(
            &mut self,
            lanes: &[(usize, u32, usize)],
        ) -> Result<Vec<CopyStep>, TextError> {
            if lanes.len() >= 2 {
                self.copy_batch_calls.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.copy_batch(lanes)
        }
        fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> {
            self.inner.restart_snapshot_prefill(slot)
        }
        fn capture(&mut self, slot: usize, ragged: bool) -> Result<Option<[u8; 32]>, TextError> {
            self.inner.capture(slot, ragged)
        }
        fn evict(&mut self) -> u64 {
            self.inner.evict()
        }
        fn now(&self) -> std::time::Duration {
            self.inner.now()
        }
    }

    let specs: &[(&[u32], u64)] = &[
        (&[200028, 200000, 200004, 65, 66, 67, 200010, 200001, 200004], 12),
        (&[200028, 200000, 200004, 68, 69, 200010, 200001, 200004], 10),
        (&[200028, 200000, 200004, 70, 71, 72, 73, 200010, 200001, 200004], 8),
        (&[200028, 200000, 200004, 74, 200010, 200001, 200004], 11),
    ];
    let make_spec = |prompt: &[u32], limit: u64| LaneSpec {
        open: SessionOpen {
            prompt: prompt.to_vec(),
            context: Some(256),
            stop_ids: Vec::new(),
            mode: PrecisionMode::Exact,
            plan: Plan::EXACT,
            mtp: true,
            snapshots: None,
        },
        readout: Readout {
            spec: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() },
            mask: None,
        },
        limit,
    };

    let model = TextModel::load_mtp(Path::new(&path)).unwrap();
    let (device_w4, copy_batches) = CountingDevice::new(model);
    assert!(device_w4.batch_copy());
    let mut engine = TextEngine::new(Box::new(device_w4));
    let mut lane_ids = Vec::new();
    for &(prompt, limit) in specs {
        lane_ids.push(engine.admit(make_spec(prompt, limit)).unwrap().0);
    }
    let mut w4_tokens: BTreeMap<_, Vec<u32>> = BTreeMap::new();
    loop {
        let events = engine.tick();
        if events.is_empty() {
            break;
        }
        for event in events {
            match event {
                Event::Started { lane, token } => w4_tokens.entry(lane).or_default().push(token),
                Event::Tokens { lane, tokens } => w4_tokens.entry(lane).or_default().extend(tokens),
                Event::Failed { lane, error } => panic!("lane {lane:?} failed: {error}"),
                _ => {}
            }
        }
    }
    assert!(copy_batches.load(Ordering::Relaxed) > 0, "expected batched copy_batch calls");
    for &lane in &lane_ids {
        engine.release(lane);
    }

    // Reuse the loaded engine for W=1 reference runs to avoid a second 18.3 GiB model load.
    for (idx, &(prompt, limit)) in specs.iter().enumerate() {
        let lane = engine.admit(make_spec(prompt, limit)).unwrap().0;
        let mut tokens = Vec::new();
        loop {
            let events = engine.tick();
            if events.is_empty() {
                break;
            }
            for event in events {
                match event {
                    Event::Started { lane: ev_lane, token } if ev_lane == lane => tokens.push(token),
                    Event::Tokens { lane: ev_lane, tokens: batch } if ev_lane == lane => {
                        tokens.extend(batch);
                    }
                    Event::Failed { lane, error } => panic!("w1 lane {lane:?} failed: {error}"),
                    _ => {}
                }
            }
        }
        engine.release(lane);
        assert_eq!(
            w4_tokens.get(&lane_ids[idx]).map(Vec::as_slice),
            Some(tokens.as_slice()),
            "W=4 engine DSpark lane {idx} must match W=1 token-for-token"
        );
    }
}
