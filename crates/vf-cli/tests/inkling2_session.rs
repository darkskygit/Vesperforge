#![recursion_limit = "256"]

#[path = "../../../tests/support/inkling2.rs"]
mod fixture;

use vesperforge::{
    chat::Chat,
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
    let chat = Chat::load(&fixture.0).unwrap();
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
#[ignore = "requires external weights"]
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

    let path = std::env::var_os("INKLING2_REFERENCE_DIR")
        .expect("set INKLING2_REFERENCE_DIR to a checkpoint directory");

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
        fn defers_prefill(&self) -> bool {
            self.inner.defers_prefill()
        }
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
        fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
            self.inner.prefill_cohort(slots, readouts)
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
        fn mtp_verify_constrained(
            &mut self,
            slot: usize,
            token: u32,
            draft: u32,
            max_rows: usize,
            constraint: &mut vesperforge::grammar::Constraint,
        ) -> Result<MtpStep, TextError> {
            self.inner.mtp_verify_constrained(slot, token, draft, max_rows, constraint)
        }
        fn dflash2_verify_constrained(
            &mut self,
            slot: usize,
            token: u32,
            max_rows: usize,
            readout: &Readout,
            constraint: &mut vesperforge::grammar::Constraint,
        ) -> Result<vesperforge::text::DFlash2Step, TextError> {
            self.inner.dflash2_verify_constrained(slot, token, max_rows, readout, constraint)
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
        ) -> Result<Vec<vesperforge::text::DeepSeekCopyStep>, TextError> {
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
            mtp: true, dflash2: false,
            snapshots: None,
            media: Vec::new(),
            qsa_paging: Default::default(),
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

#[test]
#[ignore = "requires external weights"]
fn inkling2_context_store_snapshot_persists_and_restores_w1_and_w4_dspark_when_provided() {
    use std::{
        collections::BTreeMap,
        path::Path,
        sync::Arc,
    };
    use vesperforge::{
        protocol::SamplingSpec,
        session_cache::{CacheScope, SessionCache},
        text::{CohortPrefill, CopyStep, MtpStep, SNAPSHOT_BLOCK, TextError, TextModel},
        text_engine::{
            Device, Event, Facts, LaneSpec, ModelDevice, Opened, Readout, SessionOpen, Snapshots,
            TextEngine,
        },
    };

    let path = std::env::var_os("INKLING2_REFERENCE_DIR")
        .expect("set INKLING2_REFERENCE_DIR to a checkpoint directory");

    struct OwnedDevice {
        inner: ModelDevice<'static>,
        _model: Box<TextModel>,
    }
    impl OwnedDevice {
        fn new(model: TextModel) -> Self {
            let boxed = Box::new(model);
            let model_ref: &'static TextModel = unsafe { &*(boxed.as_ref() as *const TextModel) };
            Self { inner: ModelDevice::new(model_ref), _model: boxed }
        }
    }
    impl Device for OwnedDevice {
        fn defers_prefill(&self) -> bool { self.inner.defers_prefill() }
        fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> { self.inner.open(slot, open) }
        fn close(&mut self, slot: usize) { self.inner.close(slot); }
        fn retire(&mut self, slot: usize) -> bool { self.inner.retire(slot) }
        fn retired_due(&self, slots: &[usize]) -> Option<&'static str> { self.inner.retired_due(slots) }
        fn release_retired(&mut self, reason: &'static str) { self.inner.release_retired(reason); }
        fn set_context_limit(&mut self, slot: usize, limit: usize) -> Result<(), TextError> { self.inner.set_context_limit(slot, limit) }
        fn facts(&self, slot: usize) -> Facts { self.inner.facts(slot) }
        fn batch_mtp(&self) -> bool { self.inner.batch_mtp() }
        fn batch_copy(&self) -> bool { self.inner.batch_copy() }
        fn prefill(&mut self, slot: usize, readout: &Readout) -> Result<Option<u32>, TextError> { self.inner.prefill(slot, readout) }
        fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> { self.inner.prefill_cohort(slots, readouts) }
        fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> { self.inner.decode(lanes) }
        fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> Result<u32, TextError> { self.inner.decode_one(slot, token, readout) }
        fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<Result<u32, TextError>> { self.inner.decode_sampled(lanes) }
        fn mtp_draft(&mut self, slot: usize, token: u32) -> Result<u32, TextError> { self.inner.mtp_draft(slot, token) }
        fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> { self.inner.mtp_draft_batch(lanes) }
        fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> { self.inner.mtp_verify(lanes) }
        fn mtp_verify_constrained(&mut self, slot: usize, token: u32, draft: u32, max_rows: usize, constraint: &mut vesperforge::grammar::Constraint) -> Result<MtpStep, TextError> { self.inner.mtp_verify_constrained(slot, token, draft, max_rows, constraint) }
        fn dflash2_verify_constrained(&mut self, slot: usize, token: u32, max_rows: usize, readout: &Readout, constraint: &mut vesperforge::grammar::Constraint) -> Result<vesperforge::text::DFlash2Step, TextError> { self.inner.dflash2_verify_constrained(slot, token, max_rows, readout, constraint) }
        fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> Result<CopyStep, TextError> { self.inner.copy_step(slot, token, max_rows) }
        fn copy_batch(&mut self, lanes: &[(usize, u32, usize)]) -> Result<Vec<vesperforge::text::DeepSeekCopyStep>, TextError> { self.inner.copy_batch(lanes) }
        fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> { self.inner.restart_snapshot_prefill(slot) }
        fn capture(&mut self, slot: usize, ragged: bool) -> Result<Option<[u8; 32]>, TextError> { self.inner.capture(slot, ragged) }
        fn evict(&mut self) -> u64 { self.inner.evict() }
        fn now(&self) -> std::time::Duration { self.inner.now() }
    }

    const TOKENS: usize = 64;
    let model = TextModel::load_mtp(Path::new(&path)).unwrap();
    assert!(model.max_context() >= 8192);
    let snap_end = model.layout().prefill_boundaries(5000)[0];
    let mut prompt = vec![200028u32, 200000, 200004];
    for i in 0..(snap_end + 32) {
        prompt.push(65 + (i as u32 % 26));
    }
    // The open message makes the model continue the period, so decode copies from the prompt.
    let ctx_len = prompt.len() + TOKENS;
    let boundaries = model.layout().prefill_boundaries(prompt.len());
    let weights = model.fingerprint_source_weights(None).unwrap();

    let cache_dir = std::env::temp_dir().join(format!("inkling2-snap-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    std::fs::create_dir_all(&cache_dir).unwrap();

    // 1. Export snapshot at snap_end and compute cold W=1 reference tokens.
    let cache = Arc::new(SessionCache::open(&cache_dir).unwrap());
    let scope = CacheScope::durable(cache.clone());
    let mut exporter = model.session(ctx_len).unwrap();
    exporter.set_precision_mode(PrecisionMode::Exact);
    exporter.set_plan(Plan::EXACT).unwrap();
    let domain = model.session_cache_domain(weights, &exporter);
    exporter.start_text_prefill(prompt.clone()).unwrap();
    exporter.hold_snapshot_point();
    while exporter.snapshot_boundary().map(|(at, _)| at) != Some(snap_end) {
        assert!(exporter.prefill_step_greedy().unwrap().is_none());
    }
    let tip = scope.store(&domain, &prompt, snap_end, |ends, sink| {
        exporter.export_snapshot(snap_end, ends, true, |rec| sink(rec)).unwrap();
        true
    });
    assert!(tip.is_some());

    let mut cold = model.session(ctx_len).unwrap();
    cold.set_precision_mode(PrecisionMode::Exact);
    cold.set_plan(Plan::EXACT).unwrap();
    let mut cold_tok = cold.prefill(&prompt).unwrap().token_id;
    let mut cold_seq = vec![cold_tok];
    while cold_seq.len() < TOKENS {
        let step = cold.copy_step(cold_tok, TOKENS - cold_seq.len()).unwrap();
        for &tok in step.committed() {
            cold_seq.push(tok);
            cold_tok = tok;
        }
    }

    let cold_copies = cold.history_copy_stats().unwrap();
    assert!(cold_copies.steps > 0, "the periodic prompt must produce history copies");

    // 2. Reopen SessionCache and restore into W=1 and W=4 TextEngine with DSpark.
    drop(exporter);
    drop(cold);
    drop(scope);
    Arc::into_inner(cache).unwrap().finish().unwrap();
    let cache = Arc::new(SessionCache::open(&cache_dir).unwrap());
    let scope = CacheScope::durable(cache.clone());
    let restored = scope.find(&domain, &prompt, &boundaries).unwrap();
    assert_eq!(restored.end, snap_end);
    assert_eq!(restored.block_count(), snap_end / SNAPSHOT_BLOCK);

    let mut resumed = model.session(ctx_len).unwrap();
    resumed.set_precision_mode(PrecisionMode::Exact);
    resumed.set_plan(Plan::EXACT).unwrap();
    restored.start(&mut resumed, prompt.clone()).unwrap();
    let mut res_tok = loop {
        if let Some(tok) = resumed.prefill_step_greedy().unwrap() {
            break tok;
        }
    };
    let mut res_seq = vec![res_tok];
    while res_seq.len() < TOKENS {
        let step = resumed.copy_step(res_tok, TOKENS - res_seq.len()).unwrap();
        for &tok in step.committed() {
            res_seq.push(tok);
            res_tok = tok;
        }
    }
    assert_eq!(res_seq, cold_seq, "restored W=1 Inkling2 DSpark must match cold prefill bit-for-bit");
    assert_eq!(resumed.history_copy_stats().unwrap(), cold_copies, "a restore must rebuild the copy history");
    drop(resumed);

    let ragged = model.layout().session_cache_domain(weights, Plan::EXACT, false, true);
    let streaming = model.streaming_weights();
    let mut engine = TextEngine::new(Box::new(OwnedDevice::new(model)));
    let mut lane_ids = Vec::new();
    for _ in 0..4 {
        let found = scope.find(&domain, &prompt, &boundaries).unwrap();
        let (lane, opened) = engine
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt: prompt.clone(),
                    context: Some(ctx_len),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false, dflash2: false,
                    snapshots: Some(Snapshots {
                        scope: scope.clone(),
                        canonical: domain.clone(),
                        ragged: ragged.clone(),
                        plan: None,
                        restored: Some((found, false)),
                        weights: streaming.clone(),
                    }),
                    media: Vec::new(),
                    qsa_paging: Default::default(),
                },
                readout: Readout {
                    spec: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() },
                    mask: None,
                },
                limit: TOKENS as u64,
            })
            .unwrap();
        assert_eq!(opened.cached_tokens, snap_end);
        lane_ids.push(lane);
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
                Event::Failed { lane, error } => panic!("restored W=4 inkling2 lane {lane:?} failed: {error}"),
                _ => {}
            }
        }
    }
    for (idx, lane) in lane_ids.iter().enumerate() {
        assert_eq!(
            w4_tokens.get(lane).map(Vec::as_slice),
            Some(cold_seq.as_slice()),
            "restored W=4 Inkling2 DSpark lane {idx} must match cold prefill bit-for-bit"
        );
    }
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
#[ignore = "requires external weights"]
fn inkling2_history_copies_match_plain_decode_when_provided() {
    use std::path::Path;
    use vesperforge::text::{TextModel, TextSession};

    let path = std::env::var_os("INKLING2_REFERENCE_DIR")
        .expect("set INKLING2_REFERENCE_DIR to a checkpoint directory");
    const BATCH: usize = 32;
    const ALONE: usize = 64;
    let model = TextModel::load_mtp(Path::new(&path)).unwrap();
    // Each lane repeats a period of its own length inside an open message.
    let prompt = |lane: u32| -> Vec<u32> {
        [200028, 200000, 200004].into_iter().chain((0..240).map(|i| 65 + i % (17 + 3 * lane))).collect()
    };
    let open = || model.session(512).unwrap();
    let copy_alone = |session: &mut TextSession<'_>, tokens: &mut Vec<u32>, len: usize| {
        while tokens.len() < len {
            let step = session.copy_step(*tokens.last().unwrap(), len - tokens.len()).unwrap();
            tokens.extend(step.committed());
        }
    };
    for width in 1..=4u32 {
        let mut expected = Vec::new();
        let mut sessions = Vec::new();
        for lane in 0..width {
            let mut plain = open();
            let mut tokens = vec![plain.prefill(&prompt(lane)).unwrap().token_id];
            while tokens.len() < ALONE {
                tokens.push(plain.decode(*tokens.last().unwrap()).unwrap().token_id);
            }
            expected.push(tokens);
            let mut session = open();
            let first = session.prefill(&prompt(lane)).unwrap().token_id;
            sessions.push((session, vec![first]));
        }
        // Every lane decodes in the cohort until one reaches BATCH tokens.
        while width > 1 && sessions.iter().all(|(_, tokens)| tokens.len() < BATCH) {
            let mut lanes: Vec<_> = sessions
                .iter_mut()
                .map(|(session, tokens)| (session, *tokens.last().unwrap(), BATCH - tokens.len()))
                .collect();
            let steps = model.decode_copy_batch(&mut lanes).unwrap();
            for ((_, tokens), step) in sessions.iter_mut().zip(&steps) {
                tokens.extend(step.committed());
            }
        }
        // Then each lane decodes alone, discards that stretch and decodes it again.
        for (lane, (session, tokens)) in sessions.iter_mut().enumerate() {
            let cohort = session.history_copy_stats().unwrap().steps;
            assert!(width == 1 || cohort > 0, "W={width} lane {lane} copied nothing in the cohort");
            let id = session.savepoint().unwrap();
            let kept = tokens.len();
            copy_alone(session, tokens, ALONE);
            assert_eq!(*tokens, expected[lane], "W={width} lane {lane}");
            let alone = session.history_copy_stats().unwrap().steps;
            assert!(alone > cohort, "W={width} lane {lane} copied nothing alone");
            session.rollback(id).unwrap();
            tokens.truncate(kept);
            copy_alone(session, tokens, ALONE);
            assert_eq!(*tokens, expected[lane], "W={width} lane {lane} after a rollback");
        }
    }
}

#[test]
fn inkling2_single_shard_fixture_fingerprints_and_invalidates_on_mtp_edit() {
    use vesperforge::session_cache::weights_fingerprint_in_cache;

    let fixture = fixture::session_fixture();
    let cache = fixture.0.join("digests");
    let before = weights_fingerprint_in_cache(&fixture.0, Some(&cache)).unwrap();

    // Mutate the optional mtp.safetensors sidecar and verify the fingerprint changes.
    let mtp_path = fixture.0.join("mtp.safetensors");
    let mut bytes = std::fs::read(&mtp_path).unwrap();
    let last = bytes.last_mut().expect("non-empty mtp.safetensors");
    *last ^= 0xff;
    std::fs::write(&mtp_path, bytes).unwrap();
    let after_mtp = weights_fingerprint_in_cache(&fixture.0, Some(&cache)).unwrap();
    assert_ne!(after_mtp, before, "editing mtp.safetensors must change Inkling2 weight fingerprint");

    // Mutate hf_quant_config.json and verify the fingerprint changes again.
    let qcfg_path = fixture.0.join("hf_quant_config.json");
    let mut qcfg = std::fs::read(&qcfg_path).unwrap();
    qcfg.push(b' ');
    std::fs::write(&qcfg_path, qcfg).unwrap();
    let after_qcfg = weights_fingerprint_in_cache(&fixture.0, Some(&cache)).unwrap();
    assert_ne!(after_qcfg, after_mtp, "editing hf_quant_config.json must change Inkling2 weight fingerprint");
}

#[test]
#[ignore = "requires external weights"]
fn inkling2_cli_prompt_context_cache_round_trip_when_provided() {
    use serde_json::Value;
    use std::process::Command;

    let path = std::env::var_os("INKLING2_REFERENCE_DIR")
        .expect("set INKLING2_REFERENCE_DIR to a checkpoint directory");
    let cache_dir =
        std::env::temp_dir().join(format!("inkling2-cli-prompt-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    std::fs::create_dir_all(&cache_dir).unwrap();

    let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(600);
    let run_cli = || -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .args([
                "--model",
                path.to_str().unwrap(),
                "--prompt",
                &prompt,
                "--max-tokens",
                "16",
                "--temperature",
                "0",
                "--precision",
                "auto",
                "--context-cache",
                cache_dir.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        serde_json::from_slice(&out.stdout).unwrap()
    };

    let save = run_cli();
    let restore = run_cli();
    assert_eq!(save["cached_tokens"].as_u64(), Some(0));
    assert!(
        restore["cached_tokens"].as_u64().unwrap_or(0) > 0,
        "expected non-zero cached_tokens on restore: {restore}"
    );
    assert_eq!(restore["text"], save["text"]);
    assert!(save["dspark"]["steps"].as_u64().unwrap_or(0) > 0);
    assert_eq!(restore["dspark"], save["dspark"]);
    assert_eq!(restore["history_copy"], save["history_copy"]);

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
#[ignore = "requires external weights"]
fn inkling2_copy_switch_keeps_cli_tokens_when_provided() {
    use serde_json::{Value, json};
    use std::process::Command;

    let path = std::env::var_os("INKLING2_REFERENCE_DIR")
        .expect("set INKLING2_REFERENCE_DIR to a checkpoint directory");
    let dir = std::env::temp_dir().join(format!("inkling2-copy-switch-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let requests = dir.join("requests.jsonl");
    // An open message that repeats a period of 17 tokens, so the decode continues the period.
    let prompt: Vec<u32> = [200028, 200000, 200004].into_iter().chain((0..240).map(|i| 65 + i % 17)).collect();
    let request = json!({
        "id": "period", "prompt_ids": prompt, "max_tokens": 64, "ignore_eos": true, "return_token_ids": true,
    });
    std::fs::write(&requests, request.to_string()).unwrap();
    // Both runs prefill the same request without a context cache.
    let run = |copy: &str| -> (Vec<Value>, u64, u64) {
        let out = Command::new(env!("CARGO_BIN_EXE_vesperforge"))
            .env("VESPERFORGE_COPY_DRAFT", copy)
            .arg("--model").arg(&path)
            .arg("--requests").arg(&requests)
            .args(["--streams", "1"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let rows: Vec<Value> =
            String::from_utf8(out.stdout).unwrap().lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let [row, summary] = rows.as_slice() else { panic!("expected one request and one summary: {rows:?}") };
        // The summary leaves the copy counters out of a run without copy steps.
        let steps = |name: &str| summary[name]["steps"].as_u64().unwrap_or(0);
        (row["token_ids"].as_array().unwrap().clone(), steps("history_copy"), steps("dspark"))
    };
    let (copied, copy_steps, _) = run("1");
    let (drafted, off_copy_steps, off_dspark_steps) = run("0");
    assert!(copy_steps > 0, "the default must copy the repeated period");
    assert_eq!(off_copy_steps, 0, "VESPERFORGE_COPY_DRAFT=0 must not copy");
    assert!(off_dspark_steps > 0, "VESPERFORGE_COPY_DRAFT=0 must keep the DSpark drafts");
    assert_eq!(copied.len(), 64);
    assert_eq!(copied, drafted);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires external weights"]
fn inkling2_nax_sdpa_candidate_runs_w1_to_w4_dspark_when_provided() {
    use std::path::Path;
    use vesperforge::{
        protocol::SamplingSpec,
        text::{TextModel, nax_verify_sdpa_calls_by_width},
        text_engine::{Event, LaneSpec, ModelDevice, Readout, SessionOpen, TextEngine},
    };

    let path = std::env::var_os("INKLING2_REFERENCE_DIR")
        .expect("set INKLING2_REFERENCE_DIR to a checkpoint directory");
    let model: &'static TextModel = Box::leak(Box::new(TextModel::load_mtp(Path::new(&path)).unwrap()));
    let nax = model.has_nax_sdpa();
    let mut engine = TextEngine::new(Box::new(ModelDevice::new(model)));
    let prompts: [&[u32]; 4] = [
        &[200028, 200000, 200004, 65, 66, 67, 200010, 200001, 200004],
        &[200028, 200000, 200004, 68, 69, 200010, 200001, 200004],
        &[200028, 200000, 200004, 70, 71, 72, 73, 200010, 200001, 200004],
        &[200028, 200000, 200004, 74, 200010, 200001, 200004],
    ];
    for width in 1..=4 {
        let before: u64 = nax_verify_sdpa_calls_by_width().iter().sum();
        let mut lanes = Vec::new();
        for prompt in &prompts[..width] {
            let spec = LaneSpec {
                open: SessionOpen {
                    prompt: prompt.to_vec(),
                    context: Some(256),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Auto,
                    plan: Plan::C_VERIFY_NAX_SDPA,
                    mtp: true, dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: Default::default(),
                },
                readout: Readout { spec: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() }, mask: None },
                limit: 12,
            };
            lanes.push(engine.admit(spec).unwrap().0);
        }
        let mut produced = vec![0usize; width];
        loop {
            let events = engine.tick();
            if events.is_empty() {
                break;
            }
            for event in events {
                let (lane, count) = match event {
                    Event::Started { lane, .. } => (lane, 1),
                    Event::Tokens { lane, tokens } => (lane, tokens.len()),
                    Event::Failed { lane, error } => panic!("W={width} lane {lane:?} failed: {error}"),
                    _ => continue,
                };
                if let Some(index) = lanes.iter().position(|&id| id == lane) {
                    produced[index] += count;
                }
            }
        }
        assert!(produced.iter().all(|&count| count > 0), "W={width} NAX candidate lanes must emit tokens");
        for lane in lanes {
            engine.release(lane);
        }
        // The fixture prompts stay below one remote split, so the NAX pass launches only on
        // long contexts. The counters must never move without NAX.
        let after: u64 = nax_verify_sdpa_calls_by_width().iter().sum();
        assert!(nax || after == before, "NAX counters moved on a GPU without the NAX candidate");
    }
}
