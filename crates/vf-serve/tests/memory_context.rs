//! The bounded in-memory snapshot store of a server without a context store directory,
//! on the native device over a synthetic Ling-3.2 checkpoint. The checkpoint streams no
//! tables, so the host memory watermark never clears the store during these tests.

use std::sync::{Arc, Mutex};

use serde_json::json;
use vesperforge::{
    context_store::memory,
    precision::PrecisionMode,
    protocol::SamplingSpec,
    text_engine::{Event, TextEngine},
};
use vf_serve::{
    backend::{ContextScope, ContextStoreBackend, NoContextStore, PreparedText, TextEngineBackend, TextRequest},
    config::TextModelConfig,
    native::{MemoryContextStore, NativeText, open_context_store},
};

#[allow(dead_code)]
#[path = "../../../tests/support/bailing.rs"]
mod checkpoint_fixture;

/// The process-wide memory hooks reach every store, so these tests run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const LIMIT: u64 = 1 << 30;

struct Harness {
    native: NativeText,
    engine: TextEngine,
    _fixture: checkpoint_fixture::BailingFixture,
}

impl Harness {
    fn new() -> Self {
        let fixture = checkpoint_fixture::session_fixture("memory-context", false, true);
        let root = fixture.root().to_path_buf();
        let tokenizer_path = root.join("tokenizer.json");
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
        tokenizer["pre_tokenizer"] = json!({"type": "Whitespace"});
        std::fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        // Raise max_position_embeddings so a 4096-token chunk + tail fits on 256 GiB hosts too.
        let config_path = root.join("config.json");
        let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["max_position_embeddings"] = json!(8192);
        config["text_config"]["max_position_embeddings"] = json!(8192);
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let native = NativeText::load(TextModelConfig {
            id: "ling-memory".into(),
            checkpoint: root,
            lane_base_bytes: Some(1 << 20),
            lane_bytes_per_token: Some(4096),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        })
        .unwrap();
        let engine = TextEngine::new(native.start_device(None, Some(8 << 20), 4).unwrap());
        Self { native, engine, _fixture: fixture }
    }

    /// Run one greedy request to its limit. Return the restored prompt tokens and the output.
    fn run(&mut self, store: Arc<dyn ContextStoreBackend>, scope: ContextScope, input: &str) -> (usize, Vec<u32>) {
        let request = TextRequest {
            scope,
            context_store: store,
            id: "memory".into(),
            model: self.native.models().remove(0),
            input: json!(input),
            instructions: None,
            reasoning: json!({}),
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            sampling: SamplingSpec { temperature: 0.0, ..SamplingSpec::default() },
            precision: None,
            generate: true,
        };
        let PreparedText { mut lane, .. } = self.native.prepare(request).unwrap();
        lane.limit = 6;
        // The server reads the probed snapshot after admission.
        if let Some(snapshots) = lane.open.snapshots.as_mut() {
            snapshots.load_restored().unwrap();
        }
        let (id, opened) = self.engine.admit(lane).unwrap();
        let mut tokens = Vec::new();
        while self.engine.has_work() {
            for event in self.engine.tick() {
                match event {
                    Event::Started { token, .. } => tokens.push(token),
                    Event::Tokens { tokens: more, .. } => tokens.extend(more),
                    Event::Failed { error, .. } => panic!("lane failed: {error}"),
                    _ => {}
                }
            }
        }
        self.engine.release(id);
        (opened.cached_tokens, tokens)
    }
}

/// About 4,160 prompt tokens. That passes one prefill chunk on every host (1024 tokens below 128 GiB, 4096 at
/// 128 GiB and above), so the first chunk boundary stores a snapshot and a differing tail follows it.
/// Prompts of one `base` share all but the words `tail` changes.
fn prompt(base: u32, tail: u32) -> String {
    let mut words: Vec<String> = (0..4160u32).map(|i| format!("token{}", 3 + (i * 7 + base) % 27)).collect();
    for (offset, word) in words.iter_mut().rev().take(8).enumerate() {
        *word = format!("token{}", 3 + (tail * 5 + offset as u32) % 27);
    }
    words.join(" ")
}

#[test]
fn memory_store_restores_a_shared_prefix_and_keeps_tokens_exact() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let mut h = Harness::new();
    let store = open_context_store(None, true, LIMIT).unwrap();
    let (cached, _) = h.run(store.clone(), ContextScope::Durable, &prompt(0, 1));
    assert_eq!(cached, 0);
    assert!(memory::stats_all().records > 0, "the first prompt stores its snapshot in memory");

    let (cached, restored) = h.run(store.clone(), ContextScope::Durable, &prompt(0, 2));
    let (reference_cached, reference) = h.run(Arc::new(NoContextStore), ContextScope::Durable, &prompt(0, 2));
    assert!(cached > 0, "the second prompt restores the shared prefix");
    assert_eq!(reference_cached, 0);
    assert_eq!(restored, reference, "a restored prefix answers with the same tokens");
    assert!(memory::stats_all().hits > 0);

    // A zero limit is no store at all, exactly as without a memory store.
    let off = open_context_store(None, true, 0).unwrap();
    assert!(off.session_scope(&ContextScope::Durable).is_none());
    let (cached, tokens) = h.run(off, ContextScope::Durable, &prompt(0, 2));
    assert_eq!((cached, tokens), (0, reference));
}

#[test]
fn memory_pressure_unload_and_temporary_scopes_free_records_without_failing_requests() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let mut h = Harness::new();
    let concrete = Arc::new(MemoryContextStore::new(LIMIT));
    let store: Arc<dyn ContextStoreBackend> = concrete.clone();

    // Under pressure a capture is skipped and the request still completes.
    memory::set_paused_all(true);
    let (_, paused) = h.run(store.clone(), ContextScope::Durable, &prompt(0, 3));
    assert_eq!(concrete.store().stats().records, 0);
    memory::set_paused_all(false);
    let (_, stored) = h.run(store.clone(), ContextScope::Durable, &prompt(0, 3));
    assert_eq!(paused, stored);
    assert!(concrete.store().stats().records > 0);
    // Reclaiming frees records, and the next request rebuilds them.
    assert!(memory::reclaim_all(u64::MAX) > 0);
    assert_eq!(concrete.store().stats().bytes, 0);
    let (cached, rebuilt) = h.run(store.clone(), ContextScope::Durable, &prompt(0, 3));
    assert_eq!((cached, &rebuilt), (0, &stored));

    // A temporary scope writes only its own records, reads them back and drops them on release.
    let temporary = ContextScope::Ephemeral("connection".into());
    let before = concrete.store().stats().records;
    let (cached, _) = h.run(store.clone(), temporary.clone(), &prompt(50, 4));
    assert_eq!(cached, 0);
    let temporary_records = concrete.store().stats().records - before;
    assert!(temporary_records > 0);
    let (cached, _) = h.run(store.clone(), temporary.clone(), &prompt(50, 5));
    assert!(cached > 0, "a temporary scope restores its own prefix");
    let (cached, _) = h.run(store.clone(), ContextScope::Durable, &prompt(50, 6));
    assert_eq!(cached, 0, "shared requests never read temporary records");
    let with_shared = concrete.store().stats().records;
    store.release_scope(&temporary);
    assert_eq!(concrete.store().stats().records, with_shared - temporary_records);

    // Unloading the model drops every record it wrote.
    drop(h.engine);
    assert_eq!(concrete.store().stats().records, 0);
}

mod admission {
    use super::SERIAL;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use vesperforge::{
        context_store::{BlockKey, MemoryStore, PayloadKind, RecordId, memory},
        governor::DualGateBudget,
        precision::PrecisionMode,
    };
    use vf_serve::{
        admission::{Action, AdmissionConfig, AdmissionEngine, HostMemory, QueueRequest, Shortfall},
        backend::Memory,
        registry::{ModelKind, ModelRegistry, ModelSpec, ResidencyMode},
    };

    const MIB: u64 = 1 << 20;
    /// The host keeps this much free beside every model and lane.
    const RESERVE: u64 = 64 * MIB;
    const LANE: Memory = Memory { wired: 4 * MIB, peak: 4 * MIB };

    fn spec(id: &str) -> ModelSpec {
        ModelSpec {
            id: id.into(),
            kind: ModelKind::Text,
            family: "mock".into(),
            path: PathBuf::from(format!("/virtual/{id}")),
            max_position_embeddings: 4096,
            weights_digest: format!("digest-{id}"),
            disk_fingerprint: None,
            precision: PrecisionMode::Auto,
            convert_target: "auto".into(),
            quant_cache_dir: None,
            residency_mode: ResidencyMode::Auto,
            preload: false,
            pinned: false,
            idle_ttl_ms: 0,
            switch_aging_ms: 15_000,
            queue_wait_timeout_ms: 60_000,
            load_timeout_ms: 180_000,
            min_residency_override_ms: None,
            estimate_available: true,
            full_wired_bytes: 8 * MIB,
            full_peak_bytes: 8 * MIB,
            min_wired_bytes: 8 * MIB,
            min_peak_bytes: 8 * MIB,
            load_peak_wired_bytes: 8 * MIB,
            load_peak_bytes: 8 * MIB,
            l1_reclaimable_bytes: 0,
            lane_base_bytes: LANE.wired,
            lane_bytes_per_token: 0,
            lane_reserve_tokens: 16,
            default_for: Vec::new(),
            image_profile: None,
        }
    }

    /// A loaded model with no running lane and `queued` requests that wait for host memory,
    /// beside loaded idle models without requests.
    fn engine_with_idle(queued: usize, idle: &[&str]) -> AdmissionEngine {
        engine_with(queued, idle, 8)
    }

    fn engine_with(queued: usize, idle: &[&str], lanes: usize) -> AdmissionEngine {
        let budget = DualGateBudget {
            metal_cap_bytes: 1 << 40,
            policy_cap_bytes: 1 << 40,
            os_reserve_bytes: RESERVE,
            max_active_lanes: lanes,
        };
        let config = AdmissionConfig { budget, max_queued: 16, max_queue_bytes: 1 << 20, max_stall_ms: 60_000, native_working_set_bytes: None };
        let mut engine = AdmissionEngine::new(config, ModelRegistry::new(
            std::iter::once("model").chain(idle.iter().copied()).map(spec).collect(),
        )
        .unwrap()).unwrap();
        let request = |at| QueueRequest { model_id: "model".into(), lane_memory: LANE, payload_bytes: 64, enqueued_at_ms: at };
        let (_, actions) = engine.enqueue(request(0), 0, 1 << 40).unwrap();
        let (generation, op_id) = actions.iter().find_map(|action| match action {
            Action::StartLoad { generation, op_id, .. } => Some((*generation, *op_id)),
            _ => None,
        }).unwrap();
        let (loaded, actions) = engine.on_load_complete("model", generation, op_id, 8 * MIB, 8 * MIB, 1, 1, 1 << 40);
        assert!(loaded);
        let grant_id = actions.iter().find_map(|action| match action {
            Action::Admit(grant) => Some(grant.grant_id),
            _ => None,
        }).unwrap();
        assert!(engine.release_grant(grant_id, 1, 1, RESERVE).is_empty());
        // No memory store lives yet, so these wait for host memory.
        for at in 0..queued {
            let (_, actions) = engine.enqueue(request(2 + at as u64), 2, RESERVE).unwrap();
            assert!(!actions.iter().any(|action| matches!(action, Action::Admit(_))));
        }
        for id in idle {
            engine.mark_preloaded(id, 8 * MIB, 8 * MIB, 1, 0, 0).unwrap();
        }
        engine
    }

    fn engine(queued: usize) -> AdmissionEngine {
        engine_with_idle(queued, &[])
    }

    fn fill(store: &MemoryStore, records: &[usize]) {
        let was_paused = store.paused();
        store.set_paused(false);
        for (index, &bytes) in records.iter().enumerate() {
            let id = RecordId { key: BlockKey([index as u8 + 1; 32]), kind: PayloadKind::Attention, end: 256 };
            assert!(store.insert(memory::SHARED_SCOPE, id, &vec![1; bytes], 0, [0; 32]));
        }
        store.set_paused(was_paused);
    }

    fn admitted(actions: &[Action]) -> usize {
        assert!(
            !actions.iter().any(|action| matches!(action, Action::EvictL1 { .. } | Action::EvictL2 { .. })),
            "{actions:?}"
        );
        actions.iter().filter(|action| matches!(action, Action::Admit(_))).count()
    }

    #[test]
    fn a_pressure_tick_admits_the_queue_from_the_snapshots_it_freed() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        let mut engine = engine(1);
        let store = MemoryStore::process(1 << 30);
        fill(&store, &[6 << 20, 6 << 20]);
        // The host sits 4 MiB below its reserve: pressure frees one record, and the lane takes
        // the rest from the second record in the same tick, without evicting the model.
        let actions = engine.tick(10, RESERVE - 4 * MIB, 0);
        memory::set_paused_all(false);
        assert_eq!(admitted(&actions), 1);
        assert_eq!(store.stats().records, 0);
    }

    #[test]
    fn one_large_snapshot_admits_two_lanes_in_one_tick() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        let mut engine = engine(2);
        let store = MemoryStore::process(1 << 30);
        fill(&store, &[16 << 20]);
        // The first lane frees the record. Its 16 MiB cover the second lane too.
        let actions = engine.tick(10, RESERVE, 0);
        assert_eq!(admitted(&actions), 2);
        assert_eq!(store.stats().records, 0);
    }

    #[test]
    fn os_pressure_never_evicts_a_loaded_model_with_queued_requests() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        // (host memory below the reserve, pressure level, loaded idle models without
        // requests, models evicted). A warning with the reserve free evicts nothing.
        let cases: [(u64, u64, &[&str], &[&str]); 6] = [
            (0, 2, &[], &[]),
            (4 * MIB, 2, &[], &[]),
            (0, 2, &["idle"], &[]),
            (0, 4, &["idle"], &["idle"]),
            (4 * MIB, 2, &["idle"], &["idle"]),
            (4 * MIB, 4, &["idle"], &["idle"]),
        ];
        for (deficit, level, idle, expected) in cases {
            let mut engine = engine_with_idle(1, idle);
            let actions = engine.tick(10, RESERVE - deficit, level);
            memory::set_paused_all(false);
            let evicted: Vec<&str> = actions
                .iter()
                .filter_map(|action| match action {
                    Action::EvictL2 { model_id, .. } => Some(model_id.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(evicted, expected, "deficit {deficit}, level {level}, idle {idle:?}: {actions:?}");
            let queued = engine.snapshots().into_iter().find(|snapshot| snapshot.id == "model").unwrap();
            assert_eq!((queued.state.as_str(), queued.queued_requests), ("loaded", 1), "{actions:?}");
        }
    }

    #[test]
    fn a_pressure_warning_with_the_reserve_free_keeps_the_snapshots() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        // (pressure level, records left): a warning keeps them, a critical level clears them.
        for (level, records) in [(2, 2), (4, 0)] {
            let mut engine = engine(0);
            let store = MemoryStore::process(1 << 30);
            fill(&store, &[MIB as usize, MIB as usize]);
            let actions = engine.tick(10, RESERVE + 512 * MIB, level);
            memory::set_paused_all(false);
            assert!(actions.is_empty(), "{actions:?}");
            assert_eq!(store.stats().records, records, "level {level}");
        }
    }

    /// Host memory that records what the engine frees, in order.
    struct Recorded {
        calls: Arc<Mutex<Vec<String>>>,
        /// The OS available sample after the device cache is released.
        device: Option<u64>,
    }

    impl HostMemory for Recorded {
        fn release_device_cache(&mut self) -> Option<u64> {
            self.calls.lock().unwrap().push("device".into());
            self.device
        }

        fn reclaim_snapshots(&mut self, need: u64) -> (u64, Option<u64>) {
            self.calls.lock().unwrap().push(format!("snapshots {need}"));
            (memory::reclaim_all(need), None)
        }

        fn clear_snapshots(&mut self) -> (u64, Option<u64>) {
            self.calls.lock().unwrap().push("clear".into());
            (memory::clear_all(), None)
        }

        fn pause_snapshots(&mut self, paused: bool) {
            memory::set_paused_all(paused);
        }
    }

    #[test]
    fn an_idle_device_releases_its_cache_before_any_snapshot() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        // (OS available after the device cache goes, snapshot bytes freed, records left,
        // admitted). The queued lane needs 4 MiB over the reserve.
        let cases: [(Option<u64>, &[&str], u64, usize); 3] = [
            // The cache covers the lane: every snapshot stays.
            (Some(RESERVE + 8 * MIB), &["device"], 2, 1),
            // The cache covers half: the snapshots give the other 2 MiB.
            (Some(RESERVE + 2 * MIB), &["device", "snapshots 2097152"], 1, 1),
            // No device cache: the snapshots give all 4 MiB.
            (None, &["device", "snapshots 4194304"], 0, 1),
        ];
        for (device, expected, records, admits) in cases {
            let mut engine = engine(0);
            let calls = Arc::new(Mutex::new(Vec::new()));
            engine.set_host_memory(Box::new(Recorded { calls: calls.clone(), device }));
            let store = MemoryStore::process(1 << 30);
            fill(&store, &[2 << 20, 2 << 20]);
            let request = QueueRequest { model_id: "model".into(), lane_memory: LANE, payload_bytes: 64, enqueued_at_ms: 5 };
            let (_, actions) = engine.enqueue(request, 5, RESERVE).unwrap();
            memory::set_paused_all(false);
            assert_eq!(admitted(&actions), admits, "{device:?}: {actions:?}");
            assert_eq!(*calls.lock().unwrap(), expected, "{device:?}");
            assert_eq!(store.stats().records, records, "{device:?}");
            memory::clear_all();
        }
    }

    fn request(at: u64) -> QueueRequest {
        QueueRequest { model_id: "model".into(), lane_memory: LANE, payload_bytes: 64, enqueued_at_ms: at }
    }

    fn grant(actions: &[Action]) -> u64 {
        actions
            .iter()
            .find_map(|action| match action {
                Action::Admit(grant) => Some(grant.grant_id),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{actions:?}"))
    }

    #[test]
    fn the_device_cache_respects_cooldown_and_resets_on_grant_release() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        let mut engine = engine(0);
        let calls = Arc::new(Mutex::new(Vec::new()));
        // The release finds nothing: the sample stays at the reserve.
        engine.set_host_memory(Box::new(Recorded { calls: calls.clone(), device: Some(RESERVE) }));
        let take = |calls: &Arc<Mutex<Vec<String>>>| std::mem::take(&mut *calls.lock().unwrap());
        let (_, actions) = engine.enqueue(request(5), 5, RESERVE).unwrap();
        assert_eq!(admitted(&actions), 0);
        assert_eq!(take(&calls), ["device", "snapshots 4194304"]);
        // Within the 1s cooldown window, subsequent ticks skip the device cache release.
        for now in [10, 500] {
            assert_eq!(admitted(&engine.tick(now, RESERVE, 0)), 0);
            assert_eq!(take(&calls), ["snapshots 4194304"]);
        }
        // A lane runs: active text lanes still respect cooldown, and once cooldown expires L0a fires.
        let first = grant(&engine.tick(600, RESERVE + 8 * MIB, 0));
        assert!(engine.activate_grant(first, 600, 600));
        take(&calls);
        let (_, actions) = engine.enqueue(request(601), 601, RESERVE).unwrap();
        assert_eq!(admitted(&actions), 0);
        assert_eq!(take(&calls), ["snapshots 4194304"]);
        assert_eq!(admitted(&engine.tick(1_100, RESERVE, 0)), 0);
        assert_eq!(take(&calls), ["device", "snapshots 4194304"]);
        // Releasing the grant resets cooldown immediately, allowing L0a again right away.
        let actions = engine.release_grant(first, 1_110, 1_110, RESERVE);
        assert_eq!(admitted(&actions), 0);
        assert_eq!(take(&calls), ["device", "snapshots 4194304"]);
        assert_eq!(admitted(&engine.tick(1_150, RESERVE, 0)), 0);
        assert_eq!(take(&calls), ["snapshots 4194304"]);
        memory::set_paused_all(false);
    }

    #[test]
    fn a_lower_sample_after_the_release_frees_snapshots_by_the_real_gap() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        let mut engine = engine(0);
        let calls = Arc::new(Mutex::new(Vec::new()));
        // Other processes took 2 MiB meanwhile: the lane still needs 4 MiB over the reserve.
        engine.set_host_memory(Box::new(Recorded { calls: calls.clone(), device: Some(RESERVE - 2 * MIB) }));
        let store = MemoryStore::process(1 << 30);
        fill(&store, &[3 << 20, 3 << 20]);
        let (_, actions) = engine.enqueue(request(5), 5, RESERVE).unwrap();
        memory::set_paused_all(false);
        assert_eq!(admitted(&actions), 1, "{actions:?}");
        assert_eq!(*calls.lock().unwrap(), ["device", "snapshots 6291456"]);
        assert_eq!(store.stats().records, 0);
        memory::clear_all();
    }

    #[test]
    fn a_queue_timeout_names_only_a_current_memory_shortfall() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        // One lane: the first request waits for memory, then for the lane.
        let mut engine = engine_with(1, &[], 1);
        assert!(engine.stats().last_shortfall.is_some());
        grant(&engine.tick(10, RESERVE + 8 * MIB, 0));
        assert_eq!(engine.stats().last_shortfall, None, "an admitted lane leaves no shortfall");
        let (_, actions) = engine.enqueue(request(11), 11, RESERVE + 8 * MIB).unwrap();
        assert_eq!(admitted(&actions), 0);
        assert_eq!(engine.stats().last_shortfall, None, "a full lane set is no memory shortfall");
        let actions = engine.tick(70_000, RESERVE + 8 * MIB, 0);
        let message = actions
            .iter()
            .find_map(|action| match action {
                Action::Reject { code: "queue_timeout", message, .. } => Some(message.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{actions:?}"));
        assert_eq!(message, "Request timed out waiting in queue");
        memory::set_paused_all(false);
    }

    #[test]
    fn a_queue_timeout_names_the_shortfall() {
        let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
        let mut engine = engine(1);
        let shortfall = engine.stats().last_shortfall.expect("the waiting lane records its shortfall");
        assert_eq!(shortfall, Shortfall { wired: 0, peak: 0, os: LANE.peak, os_available: RESERVE });
        let actions = engine.tick(70_000, RESERVE, 0);
        let message = actions
            .iter()
            .find_map(|action| match action {
                Action::Reject { code: "queue_timeout", message, .. } => Some(message.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{actions:?}"));
        assert_eq!(message, "Request timed out waiting in queue (short wired 0 MiB, peak 0 MiB, os 4 MiB with 64 MiB available)");
        assert_eq!(engine.stats().os_available_bytes, RESERVE);
    }
}
