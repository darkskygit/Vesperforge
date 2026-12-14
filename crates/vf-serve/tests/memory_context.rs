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
            lane_base_bytes: 1 << 20,
            lane_bytes_per_token: 4096,
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None,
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
    use vesperforge::{
        context_store::{BlockKey, MemoryStore, PayloadKind, RecordId, memory},
        governor::DualGateBudget,
        precision::PrecisionMode,
    };
    use vf_serve::{
        admission::{Action, AdmissionConfig, AdmissionEngine, QueueRequest},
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
        }
    }

    /// A loaded model with no running lane and `queued` requests that wait for host memory,
    /// beside loaded idle models without requests.
    fn engine_with_idle(queued: usize, idle: &[&str]) -> AdmissionEngine {
        let budget = DualGateBudget {
            metal_cap_bytes: 1 << 40,
            policy_cap_bytes: 1 << 40,
            os_reserve_bytes: RESERVE,
            max_active_lanes: 8,
        };
        let config = AdmissionConfig { budget, max_queued: 16, max_queue_bytes: 1 << 20, max_stall_ms: 60_000 };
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
        for (index, &bytes) in records.iter().enumerate() {
            let id = RecordId { key: BlockKey([index as u8 + 1; 32]), kind: PayloadKind::Attention, end: 256 };
            assert!(store.insert(memory::SHARED_SCOPE, id, &vec![1; bytes], 0, [0; 32]));
        }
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
        // (host memory below the reserve, loaded idle models without requests, models evicted)
        let cases: [(u64, &[&str], &[&str]); 4] = [
            (0, &[], &[]),
            (4 * MIB, &[], &[]),
            (0, &["idle"], &["idle"]),
            (4 * MIB, &["idle"], &["idle"]),
        ];
        for (deficit, idle, expected) in cases {
            let mut engine = engine_with_idle(1, idle);
            let actions = engine.tick(10, RESERVE - deficit, 2);
            memory::set_paused_all(false);
            let evicted: Vec<&str> = actions
                .iter()
                .filter_map(|action| match action {
                    Action::EvictL2 { model_id, .. } => Some(model_id.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(evicted, expected, "deficit {deficit}, idle {idle:?}: {actions:?}");
            let queued = engine.snapshots().into_iter().find(|snapshot| snapshot.id == "model").unwrap();
            assert_eq!((queued.state.as_str(), queued.queued_requests), ("loaded", 1), "{actions:?}");
        }
    }
}
