use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use reqwest::StatusCode;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use vesperforge::context_store::memory::MemoryStore;
use vesperforge::governor::DualGateBudget;
use vesperforge::precision::{Plan, PrecisionMode};
use vesperforge::text_engine::{LaneSpec, Opened, Readout, SessionOpen};
use vf_serve::App;
use vf_serve::admission::{
    Action, AdmissionConfig, AdmissionEngine, DEVICE_CACHE_RECLAIM_COOLDOWN_MS, HostMemory,
    OS_UNSOLVABLE_SETTLE_MS, QueueRequest,
};
use vf_serve::backend::{
    Fault, FaultStage, LaneBudget, Memory, Model, NoContextStore, PreparedText, Result,
    TextEngineBackend, TextRequest, TextRun, TextStep,
};
use vf_serve::config::Config;
use vf_serve::coordinator::{Coordinator, LoadStep, ModelLoader, ShardLoader, TextOptions};
use vf_serve::native::NoImages;
use vf_serve::protocol::{SemanticEvent, StopReason};
use vf_serve::registry::{ModelKind, ModelRegistry, ModelSpec, ResidencyMode};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const RESERVE: u64 = 64 * MIB;
const LANE: Memory = Memory {
    wired: 4 * MIB,
    peak: 4 * MIB,
};

fn model_spec(id: &str, wired: u64, peak: u64) -> ModelSpec {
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
        full_wired_bytes: wired,
        full_peak_bytes: peak,
        min_wired_bytes: wired,
        min_peak_bytes: peak,
        load_peak_wired_bytes: wired,
        load_peak_bytes: peak,
        l1_reclaimable_bytes: 0,
        lane_base_bytes: LANE.wired,
        lane_bytes_per_token: 0,
        lane_reserve_tokens: 16,
        default_for: Vec::new(),
        image_profile: None,
    }
}

fn default_budget(cap: u64) -> DualGateBudget {
    DualGateBudget {
        metal_cap_bytes: cap,
        policy_cap_bytes: cap,
        os_reserve_bytes: RESERVE,
        max_active_lanes: 8,
    }
}

fn admission_config(budget: DualGateBudget) -> AdmissionConfig {
    AdmissionConfig {
        budget,
        max_queued: 16,
        max_queue_bytes: 1 << 20,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    }
}

fn req(model: &str, lane_memory: Memory, at_ms: u64) -> QueueRequest {
    QueueRequest {
        model_id: model.into(),
        lane_memory,
        payload_bytes: 64,
        enqueued_at_ms: at_ms,
    }
}

#[derive(Default)]
struct MockHostState {
    events: Vec<String>,
    device_sample: Option<u64>,
    snapshot_freed: u64,
    snapshot_sample: Option<u64>,
    paused: bool,
}

#[derive(Default)]
struct MockHost(Arc<Mutex<MockHostState>>);

impl HostMemory for MockHost {
    fn release_device_cache(&mut self) -> Option<u64> {
        let mut st = self.0.lock().unwrap();
        st.events.push("l0a".into());
        st.device_sample
    }

    fn reclaim_snapshots(&mut self, need: u64) -> (u64, Option<u64>) {
        let mut st = self.0.lock().unwrap();
        st.events.push(format!("l0b:{need}"));
        let freed = st.snapshot_freed.min(need);
        st.snapshot_freed = st.snapshot_freed.saturating_sub(freed);
        (freed, st.snapshot_sample)
    }

    fn clear_snapshots(&mut self) -> (u64, Option<u64>) {
        let mut st = self.0.lock().unwrap();
        st.events.push("clear".into());
        let freed = std::mem::take(&mut st.snapshot_freed);
        (freed, st.snapshot_sample)
    }

    fn pause_snapshots(&mut self, paused: bool) {
        let mut st = self.0.lock().unwrap();
        st.paused = paused;
        st.events.push(format!("pause:{paused}"));
    }
}

fn engine_with_host(
    config: AdmissionConfig,
    registry: ModelRegistry,
    host: MockHost,
) -> AdmissionEngine {
    let mut engine = AdmissionEngine::new(config, registry).unwrap();
    engine.set_host_memory(Box::new(host));
    engine
}

fn take_events(state: &Arc<Mutex<MockHostState>>) -> Vec<String> {
    std::mem::take(&mut state.lock().unwrap().events)
}

#[test]
fn l0a_reclaims_with_active_text_lane_respects_1s_cooldown_and_cross_thread_safepoint() {
    let mut spec_a = model_spec("a", 8 * MIB, 8 * MIB);
    spec_a.l1_reclaimable_bytes = 0;
    let spec_b = model_spec("b", 8 * MIB, 8 * MIB);
    let registry = ModelRegistry::new(vec![spec_a, spec_b]).unwrap();
    let host_state = Arc::new(Mutex::new(MockHostState {
        device_sample: Some(RESERVE),
        ..Default::default()
    }));
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost(host_state.clone()));
    engine.mark_preloaded("a", 8 * MIB, 8 * MIB, 1, 0, 0).unwrap();

    // Admit one active text lane on `a`.
    let (_, actions) = engine.enqueue(req("a", LANE, 10), 10, RESERVE + 16 * MIB).unwrap();
    let grant_id = actions
        .iter()
        .find_map(|a| match a {
            Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .expect("first lane admitted");
    take_events(&host_state);

    // Enqueue a second lane on `a` while first text lane is active: L0a fires even with active text grant!
    let (_, _) = engine.enqueue(req("a", LANE, 100), 100, RESERVE).unwrap();
    let ev = take_events(&host_state);
    assert!(ev.contains(&"l0a".to_owned()), "expected L0a with active text lane: {ev:?}");

    // Within 1s cooldown (`100 + 999 = 1099`), L0a is skipped.
    engine.tick(100 + DEVICE_CACHE_RECLAIM_COOLDOWN_MS - 1, RESERVE, 0);
    let ev = take_events(&host_state);
    assert!(!ev.contains(&"l0a".to_owned()), "expected cooldown skip: {ev:?}");

    // At >= 1s (`100 + 1000 = 1100`), L0a fires again even with active text lane.
    engine.tick(100 + DEVICE_CACHE_RECLAIM_COOLDOWN_MS, RESERVE, 0);
    let ev = take_events(&host_state);
    assert!(ev.contains(&"l0a".to_owned()), "expected L0a after 1s cooldown: {ev:?}");

    // Cross-thread safepoint: when external_lanes > 0, L0a is skipped even after cooldown.
    engine.set_external_usage(1, 0, 0);
    engine.tick(100 + 2 * DEVICE_CACHE_RECLAIM_COOLDOWN_MS, RESERVE, 0);
    let ev = take_events(&host_state);
    assert!(!ev.contains(&"l0a".to_owned()), "expected L0a skipped while external_lanes > 0: {ev:?}");
    engine.set_external_usage(0, 0, 0);

    // Releasing grant resets cooldown immediately, so L0a fires on release even 1ms later.
    engine.release_grant(grant_id, 100 + 2 * DEVICE_CACHE_RECLAIM_COOLDOWN_MS + 1, 0, RESERVE);
    let ev = take_events(&host_state);
    assert!(ev.contains(&"l0a".to_owned()), "expected cooldown reset on grant release: {ev:?}");
}

#[test]
fn l0b_pauses_before_reclaim_prefers_live_resample_and_resumes_only_when_unblocked() {
    let registry = ModelRegistry::new(vec![model_spec("a", 8 * MIB, 8 * MIB)]).unwrap();
    let host_state = Arc::new(Mutex::new(MockHostState {
        device_sample: Some(RESERVE),
        snapshot_freed: 8 * MIB,
        // Live OS resample stays short (RESERVE + 2 MiB < RESERVE + 4 MiB) despite 8 MiB logical freed.
        snapshot_sample: Some(RESERVE + 2 * MIB),
        paused: false,
        events: Vec::new(),
    }));
    {
        let mut engine =
            engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost(host_state.clone()));
        engine.mark_preloaded("a", 8 * MIB, 8 * MIB, 1, 0, 0).unwrap();

        let (_, actions) = engine.enqueue(req("a", LANE, 10), 10, RESERVE).unwrap();
        assert!(
            !actions.iter().any(|a| matches!(a, Action::Admit(_))),
            "must trust live resample (short by 2 MiB) instead of logical addition"
        );
        let ev = take_events(&host_state);
        let pause_pos = ev.iter().position(|e| e == "pause:true").expect("pause:true before reclaim");
        let l0b_pos = ev.iter().position(|e| e.starts_with("l0b:")).expect("l0b reclaim");
        assert!(pause_pos < l0b_pos, "pause must precede reclaim: {ev:?}");
        assert!(host_state.lock().unwrap().paused);

        // Even with os_available == RESERVE and pressure == 0, waiter is still OS-blocked so snapshots stay paused.
        engine.tick(20, RESERVE, 0);
        assert!(host_state.lock().unwrap().paused);

        // Once OS recovers and waiter is admitted, snapshots resume!
        let actions = engine.tick(30, RESERVE + 8 * MIB, 0);
        assert!(actions.iter().any(|a| matches!(a, Action::Admit(_))));
        assert!(!host_state.lock().unwrap().paused);

        // Block again and verify Drop resets pause_snapshots(false).
        let _ = engine.enqueue(req("a", LANE, 40), 40, RESERVE).unwrap();
        assert!(host_state.lock().unwrap().paused);
    }
    assert!(!host_state.lock().unwrap().paused, "Drop must unpause snapshots");
}

#[test]
fn l1_evicts_bystander_idle_then_busy_then_self_and_returns_early_on_os_shortfall() {
    let mut self_spec = model_spec("self_m", 16 * MIB, 16 * MIB);
    self_spec.l1_reclaimable_bytes = 2 * MIB;
    let mut busy_spec = model_spec("busy_m", 16 * MIB, 16 * MIB);
    busy_spec.l1_reclaimable_bytes = 2 * MIB;
    let mut idle_spec = model_spec("idle_m", 16 * MIB, 16 * MIB);
    idle_spec.l1_reclaimable_bytes = 2 * MIB;

    let registry = ModelRegistry::new(vec![self_spec, busy_spec, idle_spec]).unwrap();
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost::default());
    engine.mark_preloaded("self_m", 16 * MIB, 16 * MIB, 1, 0, 0).unwrap();
    engine.mark_preloaded("busy_m", 16 * MIB, 16 * MIB, 1, 0, 0).unwrap();
    engine.mark_preloaded("idle_m", 16 * MIB, 16 * MIB, 1, 0, 0).unwrap();

    // Make `busy_m` active.
    let (_, _) = engine.enqueue(req("busy_m", LANE, 1), 1, RESERVE + 64 * MIB).unwrap();

    // Need 5 MiB OS (wired=0, peak=0): L1 pool has 2 MiB each -> selects idle_m, busy_m, self_m in order.
    let (l1, l2) = engine
        .plan_evictions(Some("self_m"), 0, 0, 5 * MIB, 10_000, false)
        .expect("L1 plan");
    assert_eq!(l1, vec!["idle_m", "busy_m", "self_m"]);
    assert!(l2.is_empty());

    // Need 100 MiB OS (larger than total 6 MiB L1 gain): still returns L1-only first without L2!
    let (l1, l2) = engine
        .plan_evictions(Some("self_m"), 0, 0, 100 * MIB, 10_000, false)
        .expect("early L1 return on pure OS shortfall");
    assert_eq!(l1, vec!["idle_m", "busy_m", "self_m"]);
    assert!(l2.is_empty());
}

#[test]
fn l2_aged_waiter_overrides_min_residency_while_preserving_zero_progress_guard() {
    let mut spec_a = model_spec("a", 20 * MIB, 20 * MIB);
    spec_a.switch_aging_ms = 5_000;
    spec_a.min_residency_override_ms = Some(30_000);
    let mut spec_b = model_spec("b", 20 * MIB, 20 * MIB);
    spec_b.switch_aging_ms = 5_000;
    spec_b.min_residency_override_ms = Some(30_000);

    let registry = ModelRegistry::new(vec![spec_a, spec_b]).unwrap();
    let budget = default_budget(30 * MIB);
    let mut engine = engine_with_host(admission_config(budget), registry, MockHost::default());

    // Load `a` at t=0 and serve 1 request so `served_since_load == 1`.
    engine.mark_preloaded("a", 20 * MIB, 20 * MIB, 1, 0, 0).unwrap();
    let (_, actions) = engine.enqueue(req("a", LANE, 10), 10, 1 << 40).unwrap();
    let grant_id = actions
        .iter()
        .find_map(|a| match a {
            Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .unwrap();
    engine.release_grant(grant_id, 20, 20, 1 << 40);

    // Enqueue `b` at t=100 (inside `a`'s 30s min_residency): not aged yet -> no eviction.
    let (_, actions) = engine.enqueue(req("b", LANE, 100), 100, 1 << 40).unwrap();
    assert!(!actions.iter().any(|a| matches!(a, Action::EvictL2 { .. })));

    // At t=5_100 (`b` aged >= 5_000ms), `ignore_residency` allows evicting `a` even inside 30s!
    let actions = engine.tick(5_100, 1 << 40, 0);
    assert!(
        actions.iter().any(|a| matches!(a, Action::EvictL2 { model_id, .. } if model_id == "a")),
        "expected aged waiter to evict `a`: {actions:?}"
    );

    // Now test zero-progress ping-pong guard: if `c` has `served_since_load == 0 && has_waiters`,
    // even `ignore_residency = true` must NOT evict `c` during ORPHAN_GRACE_MS, then downgrades
    // `c` to evictable once ORPHAN_GRACE_MS elapses without serving any request.
    let mut spec_c = model_spec("c", 20 * MIB, 20 * MIB);
    spec_c.min_residency_override_ms = Some(30_000);
    let spec_d = model_spec("d", 20 * MIB, 20 * MIB);
    let reg2 = ModelRegistry::new(vec![spec_c, spec_d]).unwrap();
    let mut eng2 = engine_with_host(admission_config(budget), reg2, MockHost::default());
    eng2.mark_preloaded("c", 20 * MIB, 20 * MIB, 1, 0, 0).unwrap();
    // Queue a waiter on `c` while blocked on OS so `c` has `served_since_load == 0 && has_waiters`.
    let _ = eng2.enqueue(req("c", LANE, 1), 1, RESERVE).unwrap();
    assert!(
        eng2.plan_evictions(
            Some("d"),
            20 * MIB,
            20 * MIB,
            0,
            vf_serve::admission::ORPHAN_GRACE_MS - 1,
            true,
        )
        .is_none(),
        "must preserve served_since_load == 0 && has_waiters guard within ORPHAN_GRACE_MS"
    );
    let (_, evicted) = eng2
        .plan_evictions(
            Some("d"),
            20 * MIB,
            20 * MIB,
            0,
            vf_serve::admission::ORPHAN_GRACE_MS,
            false,
        )
        .expect("zero-service slot must downgrade to evictable after ORPHAN_GRACE_MS even with ignore_residency=false");
    assert_eq!(evicted, vec!["c".to_owned()]);
}

#[test]
fn l2_pure_os_evicts_one_lru_at_a_time_and_mixed_prunes_to_wired_and_peak() {
    let mut spec_a = model_spec("a", 16 * MIB, 16 * MIB);
    spec_a.min_residency_override_ms = Some(0);
    let mut spec_b = model_spec("b", 16 * MIB, 16 * MIB);
    spec_b.min_residency_override_ms = Some(0);
    let mut spec_c = model_spec("c", 16 * MIB, 16 * MIB);
    spec_c.min_residency_override_ms = Some(0);

    let registry = ModelRegistry::new(vec![spec_a, spec_b, spec_c]).unwrap();
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost::default());
    engine.mark_preloaded("a", 16 * MIB, 16 * MIB, 1, 10, 10).unwrap();
    engine.mark_preloaded("b", 16 * MIB, 16 * MIB, 1, 20, 20).unwrap();
    engine.mark_preloaded("c", 16 * MIB, 16 * MIB, 1, 30, 30).unwrap();

    // Pure OS shortfall of 200 MiB (> sum of all models): evicts ONLY the single LRU model `a`.
    let (l1, l2) = engine
        .plan_evictions(Some("c"), 0, 0, 200 * MIB, 100, false)
        .expect("pure OS must evict top-1 LRU model");
    assert!(l1.is_empty());
    assert_eq!(l2, vec!["a"]);

    // Mixed shortfall (need_w=16 MiB, need_p=16 MiB, need_os=200 MiB): evicts only `a` to
    // satisfy wired and peak, leaving remaining OS shortfall for post-resample single-model L2.
    let (l1, l2) = engine
        .plan_evictions(Some("c"), 16 * MIB, 16 * MIB, 200 * MIB, 100, false)
        .expect("mixed shortfall satisfies wired & peak minimally");
    assert!(l1.is_empty());
    assert_eq!(l2, vec!["a"]);
}

#[test]
fn l3_internal_hard_deadlock_fast_fails_immediately_at_0ms() {
    let mut pinned = model_spec("pin", 20 * MIB, 20 * MIB);
    pinned.pinned = true;
    let mut target = model_spec("target", 20 * MIB, 20 * MIB);
    target.min_wired_bytes = 10 * MIB;
    target.min_peak_bytes = 10 * MIB;

    let registry = ModelRegistry::new(vec![pinned, target]).unwrap();
    // Cap = 44 MiB: pinned(20) + target.min(10) + LANE(4) = 34 <= 44 (passes static preflight),
    // but target is loaded with measured resident 42 MiB -> target(42) + LANE(4) = 46 > 44!
    let budget = default_budget(44 * MIB);
    let mut engine = engine_with_host(admission_config(budget), registry, MockHost::default());
    engine.mark_preloaded("pin", 20 * MIB, 20 * MIB, 1, 0, 0).unwrap();
    engine.mark_preloaded("target", 22 * MIB, 22 * MIB, 1, 0, 0).unwrap();

    let (_, actions) = engine.enqueue(req("target", LANE, 100), 100, 1 << 40).unwrap();
    assert!(
        actions.iter().any(|a| matches!(
            a,
            Action::Reject {
                code: "memory_pressure",
                retryable: false,
                retry_after_seconds: None,
                stage: FaultStage::L3Exhausted,
                message,
                ..
            } if message.starts_with("Insufficient host memory after exhausting admission recovery (")
        )),
        "expected immediate 0ms L3 fast-fail on internal hard deadlock: {actions:?}"
    );
}

#[test]
fn l3_pure_os_shortfall_settles_5s_resets_on_progress_and_fast_fails_after_final_l0a() {
    let registry = ModelRegistry::new(vec![model_spec("a", 8 * MIB, 8 * MIB)]).unwrap();
    let host_state = Arc::new(Mutex::new(MockHostState {
        device_sample: Some(RESERVE - 16 * MIB),
        ..Default::default()
    }));
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost(host_state.clone()));
    engine.mark_preloaded("a", 8 * MIB, 8 * MIB, 1, 0, 0).unwrap();

    // Enqueue at t=100 with 20 MiB OS shortfall (os_avail = RESERVE - 16 MiB, need 4 MiB lane -> short 20 MiB).
    let (_, actions) = engine.enqueue(req("a", LANE, 100), 100, RESERVE - 16 * MIB).unwrap();
    assert!(actions.is_empty(), "must not fast-fail at 0ms on pure OS shortfall");

    // At t=4_000, OS shortfall drops by 6 MiB (>= 20/4 = 5 MiB step): watch resets to t=4_000!
    host_state.lock().unwrap().device_sample = Some(RESERVE - 10 * MIB);
    let actions = engine.tick(4_000, RESERVE - 10 * MIB, 0);
    assert!(actions.is_empty(), "progress resets 5s watch: {actions:?}");

    // At t=8_999 (4_999ms after reset), still waiting.
    let actions = engine.tick(4_000 + OS_UNSOLVABLE_SETTLE_MS - 1, RESERVE - 10 * MIB, 0);
    assert!(actions.is_empty(), "must still wait at 4_999ms: {actions:?}");

    take_events(&host_state);
    // At t=9_000 (5_000ms after reset), does final forced L0a recheck, still short -> L3 fast-fail!
    let actions = engine.tick(4_000 + OS_UNSOLVABLE_SETTLE_MS, RESERVE - 10 * MIB, 0);
    assert!(
        take_events(&host_state).contains(&"l0a".to_owned()),
        "must run final forced L0a recheck at settle expiry"
    );
    assert!(
        actions.iter().any(|a| matches!(
            a,
            Action::Reject {
                code: "memory_pressure",
                retryable: false,
                retry_after_seconds: None,
                stage: FaultStage::L3Exhausted,
                message,
                ..
            } if message.starts_with("Insufficient host memory after exhausting admission recovery (")
        )),
        "expected L3 fast-fail after 5s settle: {actions:?}"
    );
}

#[test]
fn l3_final_l0a_recheck_at_settle_expiry_admits_when_memory_recovers() {
    let registry = ModelRegistry::new(vec![model_spec("a", 8 * MIB, 8 * MIB)]).unwrap();
    let host_state = Arc::new(Mutex::new(MockHostState {
        device_sample: Some(RESERVE),
        ..Default::default()
    }));
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost(host_state.clone()));
    engine.mark_preloaded("a", 8 * MIB, 8 * MIB, 1, 0, 0).unwrap();

    let (_, actions) = engine.enqueue(req("a", LANE, 100), 100, RESERVE).unwrap();
    assert!(actions.is_empty());

    // Right before settle expiry, L0a is still on cooldown from t=5_050, and at t=5_100
    // the final forced L0a recheck recovers enough OS memory -> admits instead of rejecting!
    let _ = engine.tick(5_050, RESERVE, 0);
    host_state.lock().unwrap().device_sample = Some(RESERVE + 8 * MIB);
    let actions = engine.tick(100 + OS_UNSOLVABLE_SETTLE_MS, RESERVE, 0);
    assert!(
        actions.iter().any(|a| matches!(a, Action::Admit(_))),
        "final L0a recheck recovery must admit: {actions:?}"
    );
    assert!(!actions.iter().any(|a| matches!(a, Action::Reject { .. })));
}

#[test]
fn l3_never_fast_fails_while_bystander_is_in_min_residency_or_grant_active() {
    let mut spec_a = model_spec("a", 20 * MIB, 20 * MIB);
    spec_a.min_residency_override_ms = Some(30_000);
    let mut spec_b = model_spec("b", 20 * MIB, 20 * MIB);
    spec_b.switch_aging_ms = 20_000;

    let registry = ModelRegistry::new(vec![spec_a, spec_b]).unwrap();
    let mut engine =
        engine_with_host(admission_config(default_budget(30 * MIB)), registry, MockHost::default());
    engine.mark_preloaded("a", 20 * MIB, 20 * MIB, 1, 0, 0).unwrap();

    // `b` needs wired memory while `a` is inside 30s min_residency: must NOT L3 fast-fail!
    let (_, actions) = engine.enqueue(req("b", LANE, 100), 100, 1 << 40).unwrap();
    assert!(!actions.iter().any(|a| matches!(a, Action::Reject { .. })));
    let actions = engine.tick(10_000, 1 << 40, 0);
    assert!(!actions.iter().any(|a| matches!(a, Action::Reject { .. })));

    // Once `b` ages past 20s, L2 evicts `a` instead of failing.
    let actions = engine.tick(20_100, 1 << 40, 0);
    assert!(actions.iter().any(|a| matches!(a, Action::EvictL2 { model_id, .. } if model_id == "a")));
}

struct NoopLoader;
struct NoopShard;

impl ShardLoader for NoopShard {
    fn advance(&mut self) -> Result<LoadStep> {
        Err(Fault::new("device_unavailable", "unexpected load"))
    }
}

impl ModelLoader for NoopLoader {
    fn start_load(&self, _spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
        Ok(Box::new(NoopShard))
    }
}

struct NoopTextBackend;
struct NoopTextRun;

impl TextRun for NoopTextRun {
    fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
        Ok(TextStep::Finished {
            events: Vec::new(),
            terminal: SemanticEvent::Completed {
                output_tokens: 0,
                stop_reason: StopReason::EndTurn,
                replay_segments: Vec::new(),
                tip_block_key: None,
            },
        })
    }
    fn accept(&mut self, _: u32) -> Result<TextStep> {
        Err(Fault::new("internal_error", "unexpected accept"))
    }
    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        Err(fault)
    }
    fn interrupt(&mut self) -> SemanticEvent {
        SemanticEvent::Interrupted {
            output_tokens: 0,
            rolled_back_to_turn_start: true,
        }
    }
}

impl TextEngineBackend for NoopTextBackend {
    fn models(&self) -> Vec<Model> {
        vec![Model {
            id: "cold".into(),
            max_position_embeddings: 4096,
        }]
    }
    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        Ok(PreparedText {
            vision_bytes: 0,
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: vec![1, 2, 3, 4],
                    context: None,
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Auto,
                    plan: Plan::EXACT,
                    mtp: false, dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: Default::default(),
                },
                readout: Readout {
                    spec: request.sampling,
                    mask: None,
                },
                limit: 16,
            },
            budget: LaneBudget {
                base: LANE.wired,
                per_token: 0,
                step_tokens: 16,
                max_tokens: 4096,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            run: Box::new(NoopTextRun),
        })
    }
}

static PROCESS_PAUSE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn coordinator_virtual_clock_drives_l3_fast_fail_deterministically_without_sleep() {
    let _pause_guard = PROCESS_PAUSE_LOCK.lock().await;
    let snapshots = MemoryStore::process(1024);
    let clock_ms = Arc::new(AtomicU64::new(1_000));
    let clock = {
        let clock_ms = clock_ms.clone();
        Arc::new(move || clock_ms.load(Ordering::Acquire))
    };
    // Keep the OS below its reserve after the rejected request leaves the queue.
    let os_avail = Arc::new(AtomicU64::new(RESERVE - MIB));
    let avail_fn = {
        let os_avail = os_avail.clone();
        move || os_avail.load(Ordering::Acquire)
    };

    let registry = ModelRegistry::new(vec![model_spec("cold", 16 * MIB, 16 * MIB)]).unwrap();
    let shared_reg = Arc::new(registry.clone());
    let coord = Coordinator::with_multi_model_and_clock(
        admission_config(default_budget(GIB)),
        Duration::from_secs(1),
        avail_fn,
        TextOptions {
            stall_limit: Duration::from_secs(60),
        },
        registry,
        Arc::new(NoopLoader),
        clock,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);

    let dir = tempfile::tempdir().unwrap();
    let config = Config {
        database: dir.path().join("virtual-clock.sqlite"),
        ..Config::default()
    };
    let app = App::with_context_and_registry(
        config,
        None,
        Arc::new(NoopTextBackend),
        Arc::new(NoImages),
        coord,
        Arc::new(NoContextStore),
        Some(shared_reg),
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.router();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let client = reqwest::Client::new();
    let req_task = tokio::spawn(async move {
        client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({"model": "cold", "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap()
    });

    // Wait deterministically (via yield + device-thread roundtrip) until the request is queued.
    loop {
        app.device.tick_admission_for_test(0).await.unwrap();
        if app.device.model_snapshots().iter().any(|s| s.id == "cold" && s.queued_requests == 1) {
            break;
        }
        tokio::task::yield_now().await;
    }

    // At t = 1_000 + 4_999ms: still queued, not yet rejected.
    clock_ms.store(1_000 + OS_UNSOLVABLE_SETTLE_MS - 1, Ordering::Release);
    app.device.tick_admission_for_test(0).await.unwrap();
    assert!(!req_task.is_finished(), "must not reject before 5s settle window");

    // At t = 1_000 + 5_000ms: L3 fast-fail triggers deterministically!
    clock_ms.store(1_000 + OS_UNSOLVABLE_SETTLE_MS, Ordering::Release);
    app.device.tick_admission_for_test(0).await.unwrap();

    let response = req_task.await.unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        response.headers().get("retry-after").is_none(),
        "non-retryable L3 503 must omit Retry-After header"
    );
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"]["code"], "memory_pressure");
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["retryable"], false);
    assert_eq!(body["error"]["retry_after_seconds"], Value::Null);
    assert_eq!(body["error"]["stage"], "l3_exhausted");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .starts_with("Insufficient host memory after exhausting admission recovery (")
    );

    server.abort();
    let _ = server.await;

    assert!(snapshots.paused());

    // Restore headroom and wait for the device thread to resume snapshots.
    os_avail.store(RESERVE + GIB, Ordering::Release);
    app.device.tick_admission_for_test(0).await.unwrap();
    assert!(!snapshots.paused(), "snapshots should resume after memory is available");
    drop(app);
}

#[test]
fn l3_head_cancellation_resets_watch_and_expiry_cascades_across_same_queue() {
    let registry = ModelRegistry::new(vec![model_spec("a", 8 * MIB, 8 * MIB)]).unwrap();
    let host_state = Arc::new(Mutex::new(MockHostState {
        device_sample: Some(RESERVE - 16 * MIB),
        ..Default::default()
    }));
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost(host_state.clone()));
    engine.mark_preloaded("a", 8 * MIB, 8 * MIB, 1, 0, 0).unwrap();

    // Enqueue 3 unsolvable waiters at t=100.
    let (t1, a1) = engine.enqueue(req("a", LANE, 100), 100, RESERVE - 16 * MIB).unwrap();
    let (t2, _) = engine.enqueue(req("a", LANE, 100), 100, RESERVE - 16 * MIB).unwrap();
    let (t3, _) = engine.enqueue(req("a", LANE, 100), 100, RESERVE - 16 * MIB).unwrap();
    assert!(a1.is_empty());

    // Advance to t=4_900 (4_800ms elapsed on t1), then cancel t1: t2 becomes head and gets a fresh 5s window!
    assert!(engine.tick(4_900, RESERVE - 16 * MIB, 0).is_empty());
    let cancel_actions = engine.cancel_ticket(t1, 4_900, RESERVE - 16 * MIB);
    assert!(cancel_actions.is_empty(), "new head t2 must not fail immediately after t1 cancels");

    // At t=5_100 (original t1 deadline, only 200ms for t2): still waiting!
    assert!(engine.tick(5_100, RESERVE - 16 * MIB, 0).is_empty());

    // At t=4_900 + 5_000 = 9_900: t2 expires AND t3 is cascade-rejected in the same tick!
    let actions = engine.tick(4_900 + OS_UNSOLVABLE_SETTLE_MS, RESERVE - 16 * MIB, 0);
    let rejected: Vec<u64> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Reject {
                ticket_id,
                code: "memory_pressure",
                retryable: false,
                retry_after_seconds: None,
                stage: FaultStage::L3Exhausted,
                ..
            } => Some(*ticket_id),
            _ => None,
        })
        .collect();
    assert_eq!(rejected, vec![t2, t3]);
}

#[test]
fn l3_hard_shortfall_exceeding_global_reclaimable_total_fast_fails_even_with_l1() {
    let mut pinned = model_spec("pin", 20 * MIB, 20 * MIB);
    pinned.pinned = true;
    pinned.l1_reclaimable_bytes = 2 * MIB;
    let mut target = model_spec("target", 22 * MIB, 22 * MIB);
    target.min_wired_bytes = 10 * MIB;
    target.min_peak_bytes = 10 * MIB;

    let registry = ModelRegistry::new(vec![pinned, target]).unwrap();
    // Cap = 44 MiB: pinned(20, L1=2) + target(22) + lane(8) = 50 > 44 (shortfall = 6 MiB > 2 MiB max L1).
    let mut engine =
        engine_with_host(admission_config(default_budget(44 * MIB)), registry, MockHost::default());
    engine.mark_preloaded("pin", 20 * MIB, 20 * MIB, 1, 0, 0).unwrap();
    engine.mark_preloaded("target", 22 * MIB, 22 * MIB, 1, 0, 0).unwrap();

    let big_lane = Memory {
        wired: 8 * MIB,
        peak: 8 * MIB,
    };
    let (_, actions) = engine.enqueue(req("target", big_lane, 100), 100, 1 << 40).unwrap();
    assert!(
        actions.iter().any(|a| matches!(
            a,
            Action::Reject {
                code: "memory_pressure",
                retryable: false,
                stage: FaultStage::L3Exhausted,
                ..
            }
        )),
        "hard shortfall > total reclaimable L1 must fast-fail at 0ms: {actions:?}"
    );
}

#[test]
fn directed_cold_eviction_failure_runs_l3_and_unblocks_other_models() {
    let mut spec_a = model_spec("a", 16 * MIB, 16 * MIB);
    spec_a.min_residency_override_ms = Some(0);
    let spec_b = model_spec("b", 16 * MIB, 16 * MIB);
    let spec_c = model_spec("c", 8 * MIB, 8 * MIB);

    let registry = ModelRegistry::new(vec![spec_a, spec_b, spec_c]).unwrap();
    let host_state = Arc::new(Mutex::new(MockHostState {
        device_sample: Some(RESERVE + 10 * MIB),
        ..Default::default()
    }));
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost(host_state.clone()));
    engine.mark_preloaded("a", 16 * MIB, 16 * MIB, 1, 0, 0).unwrap();

    // Enqueue cold model `b` (needs 16 MiB OS, only 10 MiB above reserve): evicts `a` with directed_target = Some("b").
    let (_, actions) = engine.enqueue(req("b", LANE, 100), 100, RESERVE + 10 * MIB).unwrap();
    let (evict_gen, evict_op) = actions
        .iter()
        .find_map(|a| match a {
            Action::EvictL2 {
                model_id,
                generation,
                op_id,
                ..
            } if model_id == "a" => Some((*generation, *op_id)),
            _ => None,
        })
        .expect("must evict idle model a for cold model b");

    // Eviction completes, but OS headroom is STILL only RESERVE + 10 MiB (< 16 MiB needed by `b`).
    let (accepted, follow) = engine.on_evict_complete("a", evict_gen, evict_op, 200, RESERVE + 10 * MIB);
    assert!(accepted);
    assert!(follow.is_empty(), "b starts 5s OS settle watch and releases directed_target");

    // Now enqueue cold model `c` (needs only 8 MiB <= 10 MiB available): MUST NOT be blocked by `b`!
    let (_, c_actions) = engine.enqueue(req("c", LANE, 250), 250, RESERVE + 10 * MIB).unwrap();
    assert!(
        c_actions.iter().any(|a| matches!(a, Action::StartLoad { model_id, .. } if model_id == "c")),
        "other cold model `c` must not be blocked after `b`'s directed eviction failed: {c_actions:?}"
    );
}

#[test]
fn single_tick_admit_deducts_os_headroom_per_granted_lane() {
    let registry = ModelRegistry::new(vec![model_spec("a", 8 * MIB, 8 * MIB)]).unwrap();
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost::default());
    engine.mark_preloaded("a", 8 * MIB, 8 * MIB, 1, 0, 0).unwrap();

    // Queue two 4 MiB lanes while OS is at RESERVE (blocked).
    let (t1, a1) = engine.enqueue(req("a", LANE, 10), 10, RESERVE).unwrap();
    let (t2, a2) = engine.enqueue(req("a", LANE, 10), 10, RESERVE).unwrap();
    assert!(a1.is_empty() && a2.is_empty());

    // Tick with RESERVE + 6 MiB: enough for ONLY ONE 4 MiB lane, NOT two (8 MiB)!
    let actions = engine.tick(20, RESERVE + 6 * MIB, 0);
    let admitted: Vec<u64> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Admit(g) => Some(g.ticket_id),
            _ => None,
        })
        .collect();
    assert_eq!(admitted, vec![t1], "must not double-spend 6 MiB OS headroom on both {t1} and {t2}");
}

#[test]
fn memory_store_pause_is_refcounted_and_inherited_by_new_stores() {
    use vesperforge::context_store::memory::set_paused_all;

    let _pause_guard = PROCESS_PAUSE_LOCK.blocking_lock();

    let s1 = MemoryStore::process(1024);
    assert!(!s1.paused());

    set_paused_all(true);
    assert!(s1.paused());

    // A second holder pauses and a newly registered store inherits paused state.
    set_paused_all(true);
    let s2 = MemoryStore::process(1024);
    assert!(s2.paused());

    // First holder releases: second holder still keeps both stores paused.
    set_paused_all(false);
    assert!(s1.paused());
    assert!(s2.paused());

    // Second holder releases: both stores resume.
    set_paused_all(false);
    assert!(!s1.paused());
    assert!(!s2.paused());
}

#[test]
fn single_tick_resample_still_deducts_pending_os_committed_in_same_round() {
    let registry = ModelRegistry::new(vec![model_spec("a", 8 * MIB, 8 * MIB)]).unwrap();
    let host_state = Arc::new(Mutex::new(MockHostState {
        // Raw OS sample stays RESERVE + 6 MiB (before the newly admitted 4 MiB lane allocates).
        device_sample: Some(RESERVE + 6 * MIB),
        ..Default::default()
    }));
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost(host_state.clone()));
    engine.mark_preloaded("a", 8 * MIB, 8 * MIB, 1, 0, 0).unwrap();

    // Queue two 4 MiB lanes at t=10 when OS is at RESERVE (blocked).
    host_state.lock().unwrap().device_sample = Some(RESERVE);
    let (t1, a1) = engine.enqueue(req("a", LANE, 10), 10, RESERVE).unwrap();
    let (t2, a2) = engine.enqueue(req("a", LANE, 10), 10, RESERVE).unwrap();
    assert!(a1.is_empty() && a2.is_empty());

    // After cooldown expires (t=2_000), raw OS sample is RESERVE + 6 MiB:
    // t1 admits (committing 4 MiB), then t2 triggers L0a resample returning raw RESERVE + 6 MiB.
    // Effective headroom is (RESERVE + 6 MiB) - 4 MiB = RESERVE + 2 MiB < RESERVE + 4 MiB, so t2 MUST wait!
    host_state.lock().unwrap().device_sample = Some(RESERVE + 6 * MIB);
    take_events(&host_state);
    let actions = engine.tick(2_000, RESERVE + 6 * MIB, 0);
    assert!(
        take_events(&host_state).contains(&"l0a".to_owned()),
        "second waiter must trigger L0a resample after cooldown"
    );
    let admitted: Vec<u64> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Admit(g) => Some(g.ticket_id),
            _ => None,
        })
        .collect();
    assert_eq!(admitted, vec![t1], "L0a raw resample must still deduct t1's committed 4 MiB before checking {t2}");
}

#[test]
fn hard_wired_fast_fail_does_not_cascade_reject_smaller_os_waiter_behind_it() {
    let mut pinned = model_spec("pin", 20 * MIB, 20 * MIB);
    pinned.pinned = true;
    let mut target = model_spec("target", 20 * MIB, 20 * MIB);
    target.min_wired_bytes = 10 * MIB;
    target.min_peak_bytes = 10 * MIB;

    let registry = ModelRegistry::new(vec![pinned, target]).unwrap();
    // Cap = 48 MiB: pin(20) + target(22) = 42 MiB -> 6 MiB wired/peak headroom left.
    let host_state = Arc::new(Mutex::new(MockHostState {
        device_sample: Some(RESERVE),
        ..Default::default()
    }));
    let mut engine =
        engine_with_host(admission_config(default_budget(48 * MIB)), registry, MockHost(host_state.clone()));
    engine.mark_preloaded("pin", 20 * MIB, 20 * MIB, 1, 0, 0).unwrap();
    engine.mark_preloaded("target", 22 * MIB, 22 * MIB, 1, 0, 0).unwrap();

    // First hold a 4 MiB grant so neither queued request rejects at enqueue time.
    let (_, a0) = engine.enqueue(req("target", LANE, 10), 10, RESERVE + 16 * MIB).unwrap();
    let grant0 = a0
        .iter()
        .find_map(|a| match a {
            Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .unwrap();

    // Queue an oversized 8 MiB lane (exceeds 6 MiB wired/peak headroom even after grant0 releases)
    // followed by a valid 4 MiB lane (fits wired/peak, only blocked on OS).
    let huge_lane = Memory {
        wired: 8 * MIB,
        peak: 8 * MIB,
    };
    let (t_huge, _) = engine.enqueue(req("target", huge_lane, 20), 20, RESERVE).unwrap();
    let (t_small, _) = engine.enqueue(req("target", LANE, 20), 20, RESERVE).unwrap();

    // Release grant0 at t=100 with OS at RESERVE:
    // t_huge fails immediately at 0ms for wired/peak deadlock, while t_small MUST NOT be
    // cascade-rejected and must enter its full 5s OS settle window!
    let actions = engine.release_grant(grant0, 100, 100, RESERVE);
    let rejected: Vec<u64> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Reject {
                ticket_id,
                stage: FaultStage::L3Exhausted,
                ..
            } => Some(*ticket_id),
            _ => None,
        })
        .collect();
    assert_eq!(rejected, vec![t_huge], "hard wired reject must not cascade to smaller OS-blocked {t_small}");

    // At t = 100 + 4_999ms, t_small is still waiting in its 5s OS settle window.
    assert!(engine.tick(100 + OS_UNSOLVABLE_SETTLE_MS - 1, RESERVE, 0).is_empty());

    // At t = 100 + 5_000ms, t_small expires normally.
    let actions = engine.tick(100 + OS_UNSOLVABLE_SETTLE_MS, RESERVE, 0);
    assert!(actions.iter().any(|a| matches!(
        a,
        Action::Reject {
            ticket_id,
            stage: FaultStage::L3Exhausted,
            ..
        } if *ticket_id == t_small
    )));
}

#[test]
fn manual_load_timeout_does_not_leak_committed_os_into_next_passive_pressure_tick() {
    let mut spec_a = model_spec("a", 16 * MIB, 16 * MIB);
    spec_a.min_residency_override_ms = Some(0);
    let mut spec_b = model_spec("b", 32 * MIB, 32 * MIB);
    spec_b.load_timeout_ms = 5_000;

    let registry = ModelRegistry::new(vec![spec_a, spec_b]).unwrap();
    let host_state = Arc::new(Mutex::new(MockHostState {
        // On the next tick's L0a resample, raw OS headroom recovers above RESERVE (RESERVE + 8 MiB).
        device_sample: Some(RESERVE + 8 * MIB),
        ..Default::default()
    }));
    let mut engine =
        engine_with_host(admission_config(default_budget(1 << 40)), registry, MockHost(host_state.clone()));
    engine.mark_preloaded("a", 16 * MIB, 16 * MIB, 1, 0, 0).unwrap();

    // Start manual load of `b` (32 MiB) at t=100 with plenty of OS headroom.
    let load_actions = engine
        .request_manual_load("b", 100, RESERVE + 64 * MIB)
        .unwrap();
    assert!(
        load_actions
            .iter()
            .any(|a| matches!(a, Action::StartLoad { model_id, .. } if model_id == "b")),
        "expected manual load of b to start: {load_actions:?}"
    );

    // At t=5_200 (> load_timeout_ms=5_000), `b` times out and aborts while OS starts slightly below
    // RESERVE (RESERVE - 4 MiB), triggering L0a resample to RESERVE + 8 MiB.
    // Because committed OS is strictly call-scoped, `b`'s 32 MiB from request_manual_load MUST NOT
    // leak into this tick's passive pressure check and evict idle model `a`!
    let actions = engine.tick(5_200, RESERVE - 4 * MIB, 0);
    assert!(
        actions
            .iter()
            .any(|a| matches!(a, Action::AbortLoad { model_id, .. } if model_id == "b")),
        "expected AbortLoad for timed-out manual load b: {actions:?}"
    );
    assert!(
        !actions.iter().any(|a| matches!(a, Action::EvictL2 { .. })),
        "must not evict idle model a when L0a recovers above reserve: {actions:?}"
    );
}

#[tokio::test]
async fn phase_c_finalize_loaded_qsa_downgrade_tops_up_or_rejects_without_grant_leak() {
    use std::sync::atomic::AtomicBool;
    use vesperforge::load_policy::QsaPagedLaneMemory;
    use vesperforge::text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep, TextError};
    use vesperforge::text_engine::{Device, Facts, QsaPagingPolicy};
    use vf_serve::backend::{ContextScope, ContextStoreBackend, QsaPagedBudget};

    struct InstantDevice {
        open_slots: std::collections::BTreeSet<usize>,
    }

    impl Device for InstantDevice {
        fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
            assert_eq!(open.qsa_paging, QsaPagingPolicy::Disabled);
            self.open_slots.insert(slot);
            Ok(Opened::default())
        }
        fn close(&mut self, slot: usize) {
            self.open_slots.remove(&slot);
        }
        fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
            Ok(())
        }
        fn facts(&self, _: usize) -> Facts {
            Facts {
                plan: Plan::EXACT,
                plain_plan: Plan::EXACT,
                guard_nax_width: false,
                mode: PrecisionMode::Exact,
                context_left: 4096,
                prefill_remaining: 4,
                mtp_ready: false,
                dflash2_ready: false,
                copy_ready: false,
                capture_due: false,
                prefill_cohort: None,
                has_media: false,
            }
        }
        fn defers_prefill(&self) -> bool { false }
        fn prefill(&mut self, _: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
            Ok(Some(7))
        }
        fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
            Vec::new()
        }
        fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
            lanes.iter().map(|_| Ok(8)).collect()
        }
        fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> {
            Ok(8)
        }
        fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
        fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
            Vec::new()
        }
        fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
            Err(TextError::from("unused"))
        }
        fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
            Err(TextError::from("unused"))
        }
        fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
            Err(TextError::from("unused"))
        }
        fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
            Ok(None)
        }
        fn evict(&mut self) -> u64 { 0 }
        fn now(&self) -> Duration { Duration::ZERO }
    }

    struct ReadyLoader;
    struct ReadyShard;
    impl ShardLoader for ReadyShard {
        fn advance(&mut self) -> Result<LoadStep> {
            Ok(LoadStep::Ready {
                device: Box::new(InstantDevice { open_slots: Default::default() }),
                resident_wired: 16 * MIB,
                resident_peak: 16 * MIB,
            })
        }
    }
    impl ModelLoader for ReadyLoader {
        fn start_load(&self, _: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            Ok(Box::new(ReadyShard))
        }
    }

    struct DowngradingQsaBackend {
        downgrade_next: AtomicBool,
        paged_budget: LaneBudget,
    }

    impl TextEngineBackend for DowngradingQsaBackend {
        fn models(&self) -> Vec<Model> {
            vec![Model {
                id: "qsa".into(),
                max_position_embeddings: 1_048_576,
            }]
        }
        fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
            let paged = self.downgrade_next.load(Ordering::Acquire);
            let budget = if paged {
                self.paged_budget
            } else {
                LaneBudget {
                    base: 8 * MIB,
                    per_token: 0,
                    step_tokens: 16,
                    max_tokens: 4096,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                }
            };
            let qsa_paging = if paged {
                QsaPagingPolicy::Required { pages: 64 }
            } else {
                QsaPagingPolicy::Disabled
            };
            Ok(PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![1, 2, 3, 4],
                        context: None,
                        stop_ids: Vec::new(),
                        mode: PrecisionMode::Exact,
                        plan: Plan::EXACT,
                        mtp: false,
                        dflash2: false,
                        snapshots: None,
                        media: Vec::new(),
                        qsa_paging,
                    },
                    readout: Readout { spec: request.sampling, mask: None },
                    limit: 1,
                },
                budget,
                run: Box::new(NoopTextRun),
            })
        }
        fn finalize_loaded(
            &self,
            _: &str,
            _: &ContextScope,
            _: &dyn ContextStoreBackend,
            prepared: &mut PreparedText,
        ) -> Result<()> {
            if prepared.budget.qsa_paged.is_some() {
                prepared.budget = prepared.budget.monolithic();
                prepared.lane.open.qsa_paging = QsaPagingPolicy::Disabled;
            }
            Ok(())
        }
    }

    let geometry = QsaPagedLaneMemory {
        base: 8 * MIB,
        full_layers: 2,
        kv_per_layer_per_token: 2048,
        index_per_layer_per_token: 192,
        with_mtp: false,
    };
    let paged_budget = LaneBudget {
        base: geometry.base,
        per_token: 2 * (2048 + 192),
        step_tokens: 16_384,
        max_tokens: 65_536,
        growth_peak_per_token: 2048 + 192,
        deepseek41: None,
        qsa_paged: Some(QsaPagedBudget {
            geometry,
            pool_pages: 64,
            prompt_tokens: 16_384,
        }),
    };
    let reserve = paged_budget.reserve(4);
    let paged_mem = paged_budget.memory(reserve).unwrap();
    let mono_mem = paged_budget.monolithic().memory(reserve).unwrap();
    assert!(mono_mem.peak > paged_mem.peak);

    for allow_monolithic in [false, true] {
        let model_mem = 16 * MIB;
        let cap = if allow_monolithic {
            model_mem + mono_mem.peak + 32 * MIB
        } else {
            model_mem + paged_mem.peak + 4 * MIB
        };
        assert!(allow_monolithic || cap < model_mem + mono_mem.peak);

        let registry = ModelRegistry::new(vec![model_spec("qsa", model_mem, model_mem)]).unwrap();
        let shared_reg = Arc::new(registry.clone());
        let coord = Coordinator::with_multi_model(
            admission_config(default_budget(cap)),
            Duration::from_secs(1),
            move || cap + RESERVE,
            TextOptions { stall_limit: Duration::from_secs(60) },
            registry,
            Arc::new(ReadyLoader),
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let backend = Arc::new(DowngradingQsaBackend {
            downgrade_next: AtomicBool::new(true),
            paged_budget,
        });
        let dir = tempfile::tempdir().unwrap();
        let config = Config {
            database: dir.path().join("phase-c-qsa.sqlite"),
            ..Config::default()
        };
        let app = App::with_context_and_registry(
            config,
            None,
            backend.clone(),
            Arc::new(NoImages),
            coord,
            Arc::new(NoContextStore),
            Some(shared_reg),
        )
        .await
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app.router()).await;
        });

        let client = reqwest::Client::new();
        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "qsa",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            }))
            .send()
            .await
            .unwrap();
        if allow_monolithic {
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
        } else {
            assert_eq!(resp.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
            // Verify zero grant leaked by sending a small follow-up request that fits.
            backend.downgrade_next.store(false, Ordering::Release);
            let follow_up = client
                .post(format!("http://{addr}/v1/chat/completions"))
                .json(&json!({
                    "model": "qsa",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                follow_up.status(),
                reqwest::StatusCode::OK,
                "rejected Phase C downgrade must release its initial grant cleanly"
            );
        }
        server.abort();
    }
}

#[test]
fn try_grow_lane_deducts_unmaterialized_os_peak_independently_of_static_cap() {
    // Generous static cap (64 GiB) isolates OS headroom enforcement from static limits.
    let static_cap = 64 * GIB;
    let os_reserve = 2 * GIB;
    let budget = DualGateBudget {
        metal_cap_bytes: static_cap,
        policy_cap_bytes: static_cap,
        os_reserve_bytes: os_reserve,
        max_active_lanes: 8,
    };
    let registry = ModelRegistry::new(vec![model_spec("qsa", 16 * MIB, 16 * MIB)]).unwrap();
    let raw_os_tight = os_reserve + 3 * GIB; // 3 GiB net OS headroom after reserve
    let host_state = Arc::new(Mutex::new(MockHostState {
        // Resample inside can_allocate_reclaiming returns the same raw 5 GiB OS reading.
        device_sample: Some(raw_os_tight),
        ..Default::default()
    }));
    let mut engine = engine_with_host(admission_config(budget), registry, MockHost(host_state));
    engine.mark_preloaded("qsa", 16 * MIB, 16 * MIB, 1, 0, 0).unwrap();

    // Phase B: admit 2 GiB lane grant (still unactivated on device: active_on_device = false).
    let grant_2g = Memory {
        wired: 2 * GIB,
        peak: 2 * GIB,
    };
    let (_, actions) = engine
        .enqueue(req("qsa", grant_2g, 100), 100, raw_os_tight)
        .unwrap();
    let grant_id = actions
        .iter()
        .find_map(|a| match a {
            Action::Admit(admitted) => Some(admitted.grant_id),
            _ => None,
        })
        .expect("Phase B 2 GiB grant must be admitted into 3 GiB net OS headroom");

    // Phase C: try to grow by +2 GiB (4 GiB total > 3 GiB net OS headroom) while Phase B's 2 GiB
    // is not yet materialized on device. Must be rejected even after OS resample!
    let (grow_res, _) = engine.try_grow_lane(grant_id, grant_2g, 110, raw_os_tight);
    let fault = grow_res.expect_err("growing 2 GiB unactivated grant by +2 GiB into 3 GiB net OS must fail");
    assert_eq!(fault.code, "memory_pressure");

    // With 4 GiB net OS headroom (6 GiB raw), growing 2 GiB + 2 GiB succeeds.
    let raw_os_roomy = os_reserve + 4 * GIB;
    let (grow_ok, _) = engine.try_grow_lane(grant_id, grant_2g, 120, raw_os_roomy);
    assert!(
        grow_ok.is_ok(),
        "growing 2 GiB unactivated grant by +2 GiB must succeed when net OS headroom is 4 GiB"
    );
}
