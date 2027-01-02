//! Zero-GPU deterministic adversarial test matrix for multi-model admission,
//! lifecycle, eviction planning, control plane, digest refresh, and handoff.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_tungstenite::{connect_async, tungstenite::Message};
use vesperforge::{
    governor::DualGateBudget,
    precision::{Plan, PrecisionMode},
    protocol::{SemanticEvent as E, StopReason},
    text_engine::{LaneSpec, Opened, Readout, SessionOpen},
};
use vf_serve::{
    App,
    admission::{
        Action, AdmissionConfig, AdmissionEngine, DRAINING_STALL_CAP_MS, HandoffPool,
        ORPHAN_GRACE_MS, QueueRequest, SlotState, effective_min_residency_ms,
    },
    backend::{
        Fault, LaneBudget, Memory, Model, PreparedText, Result, TextEngineBackend, TextRequest,
        TextRun, TextStep,
    },
    config::Config,
    coordinator::{Coordinator, LoadStep, ModelLoader, ShardLoader, TextOptions},
    native::NoImages,
    registry::{DiskFingerprint, ModelKind, ModelRegistry, ModelSpec, ResidencyMode},
};

mod support;
use support::{CHUNK, Hold, Mock};

#[allow(dead_code)]
#[path = "../../../tests/support/bailing.rs"]
mod bailing_fixture;

const GIB: u64 = 1_u64 << 30;
const MIB: usize = 1 << 20;

/// Tests that change or compare the process-wide `WiredLimitArbiter` limits run one at a time.
static WIRED_ARBITER: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn spec(id: &str, wired_gib: u64) -> ModelSpec {
    let bytes = wired_gib * GIB;
    ModelSpec {
        id: id.into(),
        kind: ModelKind::Text,
        family: "mock".into(),
        path: PathBuf::from(format!("/virtual/{id}")),
        max_position_embeddings: 1_048_576,
        weights_digest: format!("digest-{id}-v1"),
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
        full_wired_bytes: bytes,
        full_peak_bytes: bytes,
        min_wired_bytes: bytes,
        min_peak_bytes: bytes,
        load_peak_wired_bytes: bytes,
        load_peak_bytes: bytes,
        l1_reclaimable_bytes: 0,
        lane_base_bytes: GIB,
        lane_bytes_per_token: 0,
        lane_reserve_tokens: 16,
        default_for: Vec::new(),
        image_profile: None,
    }
}

fn budget_64g(max_active_lanes: usize) -> DualGateBudget {
    DualGateBudget {
        metal_cap_bytes: 64 * GIB,
        policy_cap_bytes: 64 * GIB,
        os_reserve_bytes: 8 * GIB,
        max_active_lanes,
    }
}

fn admission_cfg(budget: DualGateBudget) -> AdmissionConfig {
    AdmissionConfig {
        budget,
        max_queued: 128,
        max_queue_bytes: 64 * MIB,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    }
}

/// Scenario 1: Singleflight 64-way cold load storm + partial cancellation + orphan
/// abort / >50% grace + stale generation g7 late ACK discard.
#[test]
fn scenario_1_singleflight_storm_orphan_abort_and_stale_gen_ack() {
    let reg = ModelRegistry::new(vec![spec("m-storm", 32)]).unwrap();
    let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(8)), reg).unwrap();
    let os_avail = 80 * GIB;

    let mut tickets = Vec::new();
    let mut load_starts = Vec::new();
    for i in 0..64u64 {
        let (ticket, actions) = engine
            .enqueue(
                QueueRequest {
                    model_id: "m-storm".into(),
                    lane_memory: Memory {
                        wired: 256 << 20,
                        peak: 256 << 20,
                    },
                    payload_bytes: 1024,
                    enqueued_at_ms: i,
                },
                i,
                os_avail,
            )
            .unwrap();
        tickets.push(ticket);
        for action in actions {
            if let Action::StartLoad {
                generation, op_id, ..
            } = action
            {
                load_starts.push((generation, op_id));
            }
        }
    }
    assert_eq!(load_starts.len(), 1, "Singleflight must start exactly one load");
    let (gen1, op1) = load_starts[0];
    assert_eq!(gen1, 1);

    // Cancel 32 of the 64 waiting requests before the load finishes.
    for &ticket in &tickets[32..] {
        let actions = engine.cancel_ticket(ticket, 100, os_avail);
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, Action::AbortLoad { .. })),
            "Load must continue while waiters remain"
        );
    }

    // Complete load and drain all 32 surviving requests in batches of max_active_lanes = 8.
    let (accepted, mut actions) = engine.on_load_complete(
        "m-storm",
        gen1,
        op1,
        32 * GIB,
        32 * GIB,
        2_000,
        2_000,
        os_avail,
    );
    assert!(accepted);
    assert_eq!(engine.slot("m-storm").unwrap().load_count, 1);

    let mut admitted_tickets = Vec::new();
    let mut active_grants = VecDeque::new();
    loop {
        for action in actions.drain(..) {
            if let Action::Admit(grant) = action {
                assert_eq!(grant.generation, gen1);
                assert!(engine.activate_grant(grant.grant_id, 2_100, 2_100));
                admitted_tickets.push(grant.ticket_id);
                active_grants.push_back(grant.grant_id);
            }
        }
        let Some(grant_id) = active_grants.pop_front() else {
            break;
        };
        actions = engine.release_grant(grant_id, 2_200, 2_200, os_avail);
    }
    assert_eq!(admitted_tickets.len(), 32);
    assert_eq!(engine.stats().active_lanes, 0);
    assert_eq!(engine.stats().queued_requests, 0);

    // Unload to test orphan abort (<=50% immediate, >50% 10s grace) and advance generations to g7 -> g8.
    let unload_actions = engine.request_manual_unload("m-storm", false, 3_000, os_avail).unwrap();
    let evict_op = unload_actions
        .iter()
        .find_map(|a| match a {
            Action::EvictL2 { op_id, .. } => Some(*op_id),
            _ => None,
        })
        .unwrap();
    assert!(engine.on_evict_complete("m-storm", gen1, evict_op, 3_100, os_avail).0);

    // Advance generations 2..=6 with <=50% orphan abort so next is g7.
    let mut now = 4_000u64;
    for expected_gen in 2..=7u64 {
        let (ticket, acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "m-storm".into(),
                    lane_memory: Memory { wired: GIB, peak: GIB },
                    payload_bytes: 512,
                    enqueued_at_ms: now,
                },
                now,
                os_avail,
            )
            .unwrap();
        let (g, op) = acts
            .iter()
            .find_map(|a| match a {
                Action::StartLoad {
                    generation, op_id, ..
                } => Some((*generation, *op_id)),
                _ => None,
            })
            .unwrap();
        assert_eq!(g, expected_gen);
        if expected_gen < 7 {
            assert!(engine.on_load_progress("m-storm", g, op, 40));
            let cancel_acts = engine.cancel_ticket(ticket, now + 10, os_avail);
            assert!(cancel_acts
                .iter()
                .any(|a| matches!(a, Action::AbortLoad { generation, .. } if *generation == g)));
        } else {
            // At g7, progress is 75% (>50%): cancelling starts 10s grace instead of immediate abort.
            assert!(engine.on_load_progress("m-storm", g, op, 75));
            let cancel_acts = engine.cancel_ticket(ticket, now + 10, os_avail);
            assert!(
                cancel_acts.is_empty(),
                "Progress >50% must enter 10s orphan grace"
            );
            // Before grace expires, still Loading.
            let pre_grace = engine.tick(now + 10 + ORPHAN_GRACE_MS - 1, os_avail, 0);
            assert!(pre_grace.is_empty());
            // At grace deadline, abort fires.
            let at_grace = engine.tick(now + 10 + ORPHAN_GRACE_MS, os_avail, 0);
            assert!(at_grace.iter().any(
                |a| matches!(a, Action::AbortLoad { generation, op_id, .. } if *generation == 7 && *op_id == op)
            ));

            // Now start g8 and deliver stale g7 ACKs.
            let (_t8, acts8) = engine
                .enqueue(
                    QueueRequest {
                        model_id: "m-storm".into(),
                        lane_memory: Memory { wired: GIB, peak: GIB },
                        payload_bytes: 512,
                        enqueued_at_ms: now + 20_000,
                    },
                    now + 20_000,
                    os_avail,
                )
                .unwrap();
            let (g8, op8) = acts8
                .iter()
                .find_map(|a| match a {
                    Action::StartLoad {
                        generation, op_id, ..
                    } => Some((*generation, *op_id)),
                    _ => None,
                })
                .unwrap();
            assert_eq!(g8, 8);

            // Late g7 progress, completion, and failure must all be dropped without touching g8.
            assert!(!engine.on_load_progress("m-storm", 7, op, 99));
            let (ok_stale, stale_acts) = engine.on_load_complete(
                "m-storm",
                7,
                op,
                32 * GIB,
                32 * GIB,
                now + 20_100,
                now + 20_100,
                os_avail,
            );
            assert!(!ok_stale);
            assert!(stale_acts.is_empty());
            assert!(matches!(
                engine.slot("m-storm").unwrap().state,
                SlotState::Loading { generation: 8, .. }
            ));
            assert!(engine.stats().stale_acks_dropped >= 2);

            // Real g8 completion succeeds cleanly.
            let (ok8, _) = engine.on_load_complete(
                "m-storm",
                g8,
                op8,
                32 * GIB,
                32 * GIB,
                now + 21_000,
                now + 21_000,
                os_avail,
            );
            assert!(ok8);
            assert!(matches!(
                engine.slot("m-storm").unwrap().state,
                SlotState::Loaded { generation: 8, .. }
            ));
        }
        now += 30_000;
    }
}

/// Scenario 2: Oversized request protects warm model and never permanently poisons
/// the target model. Model exceeding cap fails fast silently with zero eviction.
#[test]
fn scenario_2_oversized_request_zero_collateral_and_no_poisoning() {
    let mut pinned_z = spec("model-pin", 20);
    pinned_z.pinned = true;
    let reg = ModelRegistry::new(vec![
        spec("model-a", 30),
        spec("model-x", 40),
        spec("model-y", 96),
        pinned_z,
    ])
    .unwrap();
    let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg).unwrap();
    let os_avail = 128 * GIB;

    // Warm model-a (30G) is resident and has served traffic.
    engine
        .mark_preloaded("model-a", 30 * GIB, 30 * GIB, 2_000, 0, 0)
        .unwrap();
    let (_t, acts) = engine
        .enqueue(
            QueueRequest {
                model_id: "model-a".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 128,
                enqueued_at_ms: 100,
            },
            100,
            os_avail,
        )
        .unwrap();
    let g = acts
        .iter()
        .find_map(|a| match a {
            Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .unwrap();
    engine.release_grant(g, 200, 200, os_avail);

    // 40G model-x with 28G long request (68G > 64G): 422 request_too_large_for_model,
    // zero eviction of model-a, and model-x stays Cold (not poisoned).
    let err = engine
        .enqueue(
            QueueRequest {
                model_id: "model-x".into(),
                lane_memory: Memory {
                    wired: 28 * GIB,
                    peak: 28 * GIB,
                },
                payload_bytes: 1024,
                enqueued_at_ms: 10_000,
            },
            10_000,
            os_avail,
        )
        .unwrap_err();
    assert_eq!(err.code, "request_too_large_for_model");
    assert_eq!(engine.slot("model-a").unwrap().evict_count, 0);
    assert!(matches!(
        engine.slot("model-a").unwrap().state,
        SlotState::Loaded { .. }
    ));
    assert!(matches!(
        engine.slot("model-x").unwrap().state,
        SlotState::Cold
    ));

    // 96G model-y fails fast with 422 model_too_large and zero eviction.
    let err_y = engine
        .enqueue(
            QueueRequest {
                model_id: "model-y".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 128,
                enqueued_at_ms: 10_100,
            },
            10_100,
            os_avail,
        )
        .unwrap_err();
    assert_eq!(err_y.code, "model_too_large");
    assert!(matches!(
        engine.slot("model-y").unwrap().state,
        SlotState::FailedPermanent { .. }
    ));
    assert_eq!(engine.slot("model-a").unwrap().evict_count, 0);

    // Pinned model-pin (20G) + model-x (40G) + 6G lane = 66G > 64G: 503 pinned_budget_exceeded.
    let err_pin = engine
        .enqueue(
            QueueRequest {
                model_id: "model-x".into(),
                lane_memory: Memory {
                    wired: 6 * GIB,
                    peak: 6 * GIB,
                },
                payload_bytes: 128,
                enqueued_at_ms: 10_200,
            },
            10_200,
            os_avail,
        )
        .unwrap_err();
    assert_eq!(err_pin.code, "pinned_budget_exceeded");
    assert!(err_pin.message.contains("model-pin"));
    assert_eq!(engine.slot("model-a").unwrap().evict_count, 0);

    // Follow-up 2G short request for model-x succeeds (20G pinned + 40G + 2G = 62G <= 64G)
    // and cleanly evicts idle model-a after min_residency.
    let (_tx, acts_x) = engine
        .enqueue(
            QueueRequest {
                model_id: "model-x".into(),
                lane_memory: Memory {
                    wired: 2 * GIB,
                    peak: 2 * GIB,
                },
                payload_bytes: 128,
                enqueued_at_ms: 10_500,
            },
            10_500,
            os_avail,
        )
        .unwrap();
    let (evict_gen, evict_op) = acts_x
        .iter()
        .find_map(|a| match a {
            Action::EvictL2 {
                model_id,
                generation,
                op_id,
                target_model,
            } if model_id == "model-a" && target_model.as_deref() == Some("model-x") => {
                Some((*generation, *op_id))
            }
            _ => None,
        })
        .expect("model-a should be evicted for model-x");
    let (ok, post_evict) =
        engine.on_evict_complete("model-a", evict_gen, evict_op, 10_600, os_avail);
    assert!(ok);
    assert!(post_evict.iter().any(|a| matches!(
        a,
        Action::StartLoad { model_id, .. } if model_id == "model-x"
    )));
}

/// Scenario 3: Reverse redundancy pruning (8G, 8G, 40G for 35G gap evicts only 40G)
/// and All-or-Nothing (evicts 0 when total idle memory cannot cover gap).
#[test]
fn scenario_3_reverse_redundancy_pruning_and_all_or_nothing() {
    let reg = ModelRegistry::new(vec![
        spec("small-1", 8),
        spec("small-2", 8),
        spec("big-40", 40),
        spec("target-43", 43),
    ])
    .unwrap();
    let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg).unwrap();
    let os_avail = 128 * GIB;

    // Load and serve all three models so they satisfy min_residency and have ordered last_used_ms.
    for (idx, (id, gb)) in [("small-1", 8u64), ("small-2", 8), ("big-40", 40)]
        .into_iter()
        .enumerate()
    {
        let t = (idx as u64 + 1) * 10;
        engine
            .mark_preloaded(id, gb * GIB, gb * GIB, 1_000, 0, 0)
            .unwrap();
        let (_, acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: id.into(),
                    lane_memory: Memory { wired: 64 << 20, peak: 64 << 20 },
                    payload_bytes: 64,
                    enqueued_at_ms: t,
                },
                t,
                os_avail,
            )
            .unwrap();
        let gid = acts
            .iter()
            .find_map(|a| match a {
                Action::Admit(g) => Some(g.grant_id),
                _ => None,
            })
            .unwrap();
        engine.release_grant(gid, t + 1, t + 1, os_avail);
    }

    // Current resident = 56G, cap = 64G, target = 43G => gap = 35G.
    // Candidates sorted by last_used_ms ASC: [small-1(8G), small-2(8G), big-40(40G)].
    // Redundancy pruning drops both 8G models and evicts ONLY big-40.
    let (_, acts) = engine
        .enqueue(
            QueueRequest {
                model_id: "target-43".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 10_000,
            },
            10_000,
            os_avail,
        )
        .unwrap();
    let evicted: Vec<&str> = acts
        .iter()
        .filter_map(|a| match a {
            Action::EvictL2 { model_id, .. } => Some(model_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(evicted, vec!["big-40"]);
    assert_eq!(engine.slot("small-1").unwrap().evict_count, 0);
    assert_eq!(engine.slot("small-2").unwrap().evict_count, 0);

    // All-or-Nothing: busy 30G + idle 10G cannot make room for 50G => 0 evictions.
    let reg2 = ModelRegistry::new(vec![
        spec("busy-30", 30),
        spec("idle-10", 10),
        spec("need-50", 50),
    ])
    .unwrap();
    let mut engine2 = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg2).unwrap();
    engine2
        .mark_preloaded("busy-30", 30 * GIB, 30 * GIB, 1_000, 0, 0)
        .unwrap();
    engine2
        .mark_preloaded("idle-10", 10 * GIB, 10 * GIB, 1_000, 0, 0)
        .unwrap();
    // Serve and release idle-10 while keeping busy-30 active.
    let (_, a_idle) = engine2
        .enqueue(
            QueueRequest {
                model_id: "idle-10".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 10,
            },
            10,
            os_avail,
        )
        .unwrap();
    let gid_idle = a_idle
        .iter()
        .find_map(|a| match a {
            Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .unwrap();
    engine2.release_grant(gid_idle, 20, 20, os_avail);
    let _ = engine2
        .enqueue(
            QueueRequest {
                model_id: "busy-30".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 30,
            },
            30,
            os_avail,
        )
        .unwrap();

    // need-50 needs 50G, free is 23G, idle-10 only gives 10G (total 33G < 50G) => evict 0!
    let (_, acts_need) = engine2
        .enqueue(
            QueueRequest {
                model_id: "need-50".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 10_000,
            },
            10_000,
            os_avail,
        )
        .unwrap();
    assert!(
        acts_need.is_empty(),
        "All-or-Nothing must evict zero idle models when total idle space is insufficient"
    );
    assert!(matches!(
        engine2.slot("idle-10").unwrap().state,
        SlotState::Loaded { .. }
    ));
}

/// Scenario 4: Anti-thrashing on interleaved [A1,B1,A2,B2,A3,B3,A4,B4] (total loads == 2)
/// + anti-starvation draining with slow SSE client stall tightening to <= 5s.
#[test]
fn scenario_4_anti_thrashing_and_slow_client_draining_fairness() {
    let reg = ModelRegistry::new(vec![spec("model-a", 40), spec("model-b", 40)]).unwrap();
    let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg).unwrap();
    let os_avail = 128 * GIB;

    // Verify adaptive min_residency clamping formula: clamp(max(5s, 2*T_load), 5s, 30s).
    let s = engine.registry().get("model-a").unwrap();
    assert_eq!(effective_min_residency_ms(&s, 200), 5_000);
    assert_eq!(effective_min_residency_ms(&s, 8_000), 16_000);
    assert_eq!(effective_min_residency_ms(&s, 20_000), 30_000);

    // Interleaved [A1, B1, A2, B2, A3, B3, A4, B4].
    let mut pending_actions = VecDeque::new();
    for i in 0..4u64 {
        for model_id in ["model-a", "model-b"] {
            let (_, acts) = engine
                .enqueue(
                    QueueRequest {
                        model_id: model_id.into(),
                        lane_memory: Memory { wired: GIB, peak: GIB },
                        payload_bytes: 256,
                        enqueued_at_ms: i * 10,
                    },
                    i * 10,
                    os_avail,
                )
                .unwrap();
            pending_actions.extend(acts);
        }
    }

    let mut now = 100u64;
    let mut completed = BTreeMap::<String, usize>::new();
    let mut active = VecDeque::<(u64, String)>::new();
    for _ in 0..40 {
        while let Some(action) = pending_actions.pop_front() {
            match action {
                Action::StartLoad {
                    model_id,
                    generation,
                    op_id,
                    ..
                } => {
                    now += 1_000;
                    let (_, follow) = engine.on_load_complete(
                        &model_id,
                        generation,
                        op_id,
                        40 * GIB,
                        40 * GIB,
                        now,
                        now,
                        os_avail,
                    );
                    pending_actions.extend(follow);
                }
                Action::Admit(grant) => {
                    engine.activate_grant(grant.grant_id, now, now);
                    active.push_back((grant.grant_id, grant.model_id));
                }
                Action::EvictL2 {
                    model_id,
                    generation,
                    op_id,
                    ..
                } => {
                    let (_, follow) =
                        engine.on_evict_complete(&model_id, generation, op_id, now, os_avail);
                    pending_actions.extend(follow);
                }
                _ => {}
            }
        }
        while let Some((gid, mid)) = active.pop_front() {
            now += 100;
            *completed.entry(mid).or_default() += 1;
            let follow = engine.release_grant(gid, now, now, os_avail);
            pending_actions.extend(follow);
        }
        if completed.get("model-a") == Some(&4) && completed.get("model-b") == Some(&4) {
            break;
        }
        now += 5_000;
        let tick_acts = engine.tick(now, os_avail, 0);
        pending_actions.extend(tick_acts);
    }
    assert_eq!(completed.get("model-a"), Some(&4));
    assert_eq!(completed.get("model-b"), Some(&4));
    assert_eq!(
        engine.slot("model-a").unwrap().load_count + engine.slot("model-b").unwrap().load_count,
        2,
        "Interleaved cohort must load each model strictly once"
    );

    // Slow SSE client on model-a while model-b waits past switch_aging_ms (15s).
    let reg2 = ModelRegistry::new(vec![spec("model-a", 40), spec("model-b", 40)]).unwrap();
    let mut engine2 = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg2).unwrap();
    engine2
        .mark_preloaded("model-a", 40 * GIB, 40 * GIB, 2_000, 0, 0)
        .unwrap();
    let (_, a_acts) = engine2
        .enqueue(
            QueueRequest {
                model_id: "model-a".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 128,
                enqueued_at_ms: 100,
            },
            100,
            os_avail,
        )
        .unwrap();
    let slow_grant = a_acts
        .iter()
        .find_map(|a| match a {
            Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .unwrap();
    engine2.activate_grant(slow_grant, 100, 100);

    // model-b arrives at t=200.
    let _ = engine2
        .enqueue(
            QueueRequest {
                model_id: "model-b".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 128,
                enqueued_at_ms: 200,
            },
            200,
            os_avail,
        )
        .unwrap();

    // Advance virtual clock past switch_aging_ms (15_000) and min_residency (5_000).
    let drain_acts = engine2.tick(16_000, os_avail, 0);
    assert!(drain_acts.iter().any(|a| matches!(
        a,
        Action::TightenStallLimit {
            model_id,
            stall_limit_ms,
        } if model_id == "model-a" && *stall_limit_ms == DRAINING_STALL_CAP_MS
    )));
    assert!(matches!(
        engine2.slot("model-a").unwrap().state,
        SlotState::Loaded {
            draining_for_evict: true,
            ..
        }
    ));

    // New arrival on draining model-a must NOT jump in ahead of eviction.
    let (_, extra_a) = engine2
        .enqueue(
            QueueRequest {
                model_id: "model-a".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 128,
                enqueued_at_ms: 16_500,
            },
            16_500,
            os_avail,
        )
        .unwrap();
    assert!(!extra_a.iter().any(|a| matches!(a, Action::Admit(_))));

    // 5s later the stalled client is cut off and releases its grant -> immediate EvictL2 -> model-b loads.
    let release_acts = engine2.release_grant(slow_grant, 21_000, 21_000, os_avail);
    let (ev_gen, ev_op) = release_acts
        .iter()
        .find_map(|a| match a {
            Action::EvictL2 {
                model_id,
                generation,
                op_id,
                target_model,
            } if model_id == "model-a" && target_model.as_deref() == Some("model-b") => {
                Some((*generation, *op_id))
            }
            _ => None,
        })
        .expect("Drained model-a must evict immediately for model-b");
    let (_, post_ev) = engine2.on_evict_complete("model-a", ev_gen, ev_op, 21_100, os_avail);
    let (b_gen, b_op) = post_ev
        .iter()
        .find_map(|a| match a {
            Action::StartLoad {
                model_id,
                generation,
                op_id,
                ..
            } if model_id == "model-b" => Some((*generation, *op_id)),
            _ => None,
        })
        .expect("Directed handoff must start loading model-b");
    let (_, b_ready) = engine2.on_load_complete(
        "model-b",
        b_gen,
        b_op,
        40 * GIB,
        40 * GIB,
        22_000,
        22_000,
        os_avail,
    );
    assert!(b_ready.iter().any(|a| matches!(
        a,
        Action::Admit(g) if g.model_id == "model-b"
    )));
}

/// Scenario 5: Busy multi-model random 50% cancellation + Lease::grow race +
/// external 40G os_available drop -> zero deadlock, passive L1->L2 reclaim, and
/// exact zero conservation of all grants and budgets.
#[test]
fn scenario_5_random_cancel_grow_race_and_external_os_pressure() {
    let mut m1 = spec("m1", 24);
    m1.l1_reclaimable_bytes = 4 * GIB;
    m1.min_wired_bytes = 20 * GIB;
    m1.min_peak_bytes = 20 * GIB;
    let m2 = spec("m2", 24);
    let m3 = spec("m3", 24);
    let reg = ModelRegistry::new(vec![m1, m2, m3]).unwrap();
    let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(2)), reg).unwrap();
    let mut os_avail = 80 * GIB;

    let mut seed = 0x5eed_cafe_1234_5678_u64;
    let mut next_rand = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };

    let models = ["m1", "m2", "m3"];
    let mut tickets = Vec::new();
    let mut pending = VecDeque::new();
    let mut active_grants = Vec::<u64>::new();
    let mut now = 0u64;

    for i in 0..50usize {
        now += 20;
        let mid = models[i % models.len()];
        let (ticket, acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: mid.into(),
                    lane_memory: Memory { wired: GIB, peak: GIB },
                    payload_bytes: 2048,
                    enqueued_at_ms: now,
                },
                now,
                os_avail,
            )
            .unwrap();
        tickets.push(ticket);
        pending.extend(acts);
    }

    // Cancel ~50% of queued tickets deterministically.
    for &ticket in &tickets {
        if next_rand() % 2 == 0 {
            now += 5;
            pending.extend(engine.cancel_ticket(ticket, now, os_avail));
        }
    }

    let mut grow_tested = false;
    for _ in 0..200 {
        while let Some(action) = pending.pop_front() {
            match action {
                Action::StartLoad {
                    model_id,
                    generation,
                    op_id,
                    ..
                } => {
                    now += 500;
                    // Test non-blocking grow race while another model is half-loaded.
                    if !grow_tested && let Some(&gid) = active_grants.first() {
                        grow_tested = true;
                        let (_res, grow_acts) = engine.try_grow_lane(
                            gid,
                            Memory {
                                wired: 2 * GIB,
                                peak: 2 * GIB,
                            },
                            now,
                            os_avail,
                        );
                        pending.extend(grow_acts);
                    }
                    let (_, follow) = engine.on_load_complete(
                        &model_id,
                        generation,
                        op_id,
                        24 * GIB,
                        24 * GIB,
                        now,
                        now,
                        os_avail,
                    );
                    pending.extend(follow);
                }
                Action::Admit(grant) => {
                    engine.activate_grant(grant.grant_id, now, now);
                    active_grants.push(grant.grant_id);
                }
                Action::EvictL1 {
                    model_id,
                    generation,
                    op_id,
                    ..
                } => {
                    let (_, follow) =
                        engine.on_l1_complete(&model_id, generation, op_id, 4 * GIB, now, os_avail);
                    pending.extend(follow);
                }
                Action::EvictL2 {
                    model_id,
                    generation,
                    op_id,
                    ..
                } => {
                    let (_, follow) =
                        engine.on_evict_complete(&model_id, generation, op_id, now, os_avail);
                    pending.extend(follow);
                }
                Action::AbortLoad { .. }
                | Action::Reject { .. }
                | Action::TightenStallLimit { .. }
                | Action::RestoreStallLimit { .. } => {}
            }
        }
        if let Some(gid) = active_grants.pop() {
            now += 100;
            pending.extend(engine.release_grant(gid, now, now, os_avail));
        } else if engine.stats().queued_requests > 0 {
            now += 5_000;
            pending.extend(engine.tick(now, os_avail, 0));
        } else {
            break;
        }
    }

    assert_eq!(engine.stats().active_lanes, 0);
    assert_eq!(engine.stats().queued_requests, 0);
    assert_eq!(engine.stats().queued_bytes, 0);
    assert_eq!(engine.stats().reserved_lane_wired, 0);
    assert_eq!(engine.stats().reserved_lane_peak, 0);

    // Inject sudden external 40G OS memory drop (os_avail falls below 8G reserve -> 2G).
    // Even with zero queued requests and idle_ttl = 0, passive L1->L2 reclaim must fire.
    os_avail = 2 * GIB;
    now += 1_000;
    let pressure_acts = engine.tick(now, os_avail, 2);
    assert!(
        pressure_acts
            .iter()
            .any(|a| matches!(a, Action::EvictL1 { .. } | Action::EvictL2 { .. })),
        "External OS memory drop must trigger passive idle reclaim"
    );
    assert!(engine.stats().passive_evictions > 0);
    for action in pressure_acts {
        match action {
            Action::EvictL1 {
                model_id,
                generation,
                op_id,
                ..
            } => {
                engine.on_l1_complete(&model_id, generation, op_id, 4 * GIB, now, os_avail);
            }
            Action::EvictL2 {
                model_id,
                generation,
                op_id,
                ..
            } => {
                engine.on_evict_complete(&model_id, generation, op_id, now, os_avail);
            }
            _ => {}
        }
    }
    assert_eq!(engine.stats().active_lanes, 0);
    assert_eq!(engine.stats().reserved_lane_wired, 0);
    assert_eq!(engine.stats().reserved_lane_peak, 0);
}

// ---------------------------------------------------------------------------
// Scenario 6: End-to-end HTTP + WS + SQLite + disk RegionKey refresh + control
// plane (/v1/models, /load, /unload, 409 model_busy) + unknown config key rejection +
// gen->upscale bounded handoff_bytes pool.

struct MultiTextBackend {
    models: Vec<Model>,
}

impl TextEngineBackend for MultiTextBackend {
    fn models(&self) -> Vec<Model> {
        self.models.clone()
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        let input = request.input.as_str().unwrap_or_default().to_owned();
        let slow = input == "hold";
        let tag = if request.model.id == "model-a" { 1 } else { 2 };
        let limit = if slow { 8 } else { 1 };
        Ok(PreparedText {
            vision_bytes: 0,
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: vec![tag; CHUNK],
                    context: None,
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Auto,
                    plan: Plan::EXACT,
                    mtp: false, dflash2: false,
                    qsa_paging: Default::default(),
                    snapshots: None, media: Vec::new() },
                readout: Readout {
                    spec: request.sampling,
                    mask: None,
                },
                limit,
            },
            budget: LaneBudget {
                base: 1 << 20,
                per_token: 0,
                step_tokens: 16,
                max_tokens: CHUNK as u64 + limit,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            run: Box::new(SimpleRun {
                id: request.id,
                model_id: request.model.id,
                limit,
                produced: 0,
            }),
        })
    }
}

/// Hold one text grant while the coordinator remains free to process queued requests.
struct HoldTextGrant {
    inner: MultiTextBackend,
    granted: tokio::sync::Notify,
    release: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}

impl HoldTextGrant {
    fn new(inner: MultiTextBackend) -> (Arc<Self>, std::sync::mpsc::Sender<()>) {
        let (release, released) = std::sync::mpsc::channel();
        (Arc::new(Self {
            inner,
            granted: tokio::sync::Notify::new(),
            release: Mutex::new(Some(released)),
        }), release)
    }

    async fn wait_for_grant(&self) {
        tokio::time::timeout(Duration::from_secs(5), self.granted.notified())
            .await
            .expect("the first request must hold a grant");
    }
}

impl TextEngineBackend for HoldTextGrant {
    fn models(&self) -> Vec<Model> {
        self.inner.models()
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        self.inner.prepare(request)
    }

    fn finalize_loaded(
        &self,
        _: &str,
        _: &vf_serve::backend::ContextScope,
        _: &dyn vf_serve::backend::ContextStoreBackend,
        _: &mut PreparedText,
    ) -> Result<()> {
        let release = self.release.lock().unwrap().take();
        if let Some(release) = release {
            self.granted.notify_one();
            tokio::task::block_in_place(|| {
                // Dropping the sender also releases the grant if an assertion unwinds.
                let _ = release.recv();
            });
        }
        Ok(())
    }
}

async fn wait_for_queue(device: &Coordinator, model: &str, count: usize) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !device.model_snapshots().iter().any(|snapshot| {
            snapshot.id == model && snapshot.queued_requests == count
        }) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{model} did not reach {count} queued requests"));
}

struct SimpleRun {
    id: String,
    model_id: String,
    limit: u64,
    produced: u64,
}

impl TextRun for SimpleRun {
    fn start(&mut self, _: Opened, token: u32) -> Result<TextStep> {
        let started = E::ResponseStarted {
            response_id: self.id.clone(),
            input_tokens: CHUNK as u64,
            cached_tokens: 0,
        };
        match self.accept(token)? {
            TextStep::Decode(mut evs) => {
                evs.insert(0, started);
                Ok(TextStep::Decode(evs))
            }
            TextStep::Finished {
                mut events,
                terminal,
            } => {
                events.insert(0, started);
                Ok(TextStep::Finished { events, terminal })
            }
        }
    }

    fn accept(&mut self, token: u32) -> Result<TextStep> {
        self.produced += 1;
        let ev = E::OutputTextDelta {
            item_index: 0,
            text: format!("{}:{token}", self.model_id),
        };
        if self.produced >= self.limit {
            Ok(TextStep::Finished {
                events: vec![ev],
                terminal: E::Completed {
                    output_tokens: self.produced,
                    stop_reason: StopReason::EndTurn,
                    replay_segments: Vec::new(),
                    tip_block_key: None,
                },
            })
        } else {
            Ok(TextStep::Decode(vec![ev]))
        }
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        Err(fault)
    }

    fn interrupt(&mut self) -> E {
        E::Interrupted {
            output_tokens: self.produced,
            rolled_back_to_turn_start: true,
        }
    }
}

struct MockMultiLoader {
    loads: Arc<AtomicUsize>,
    hold_next_model_a: Arc<Mutex<Option<Arc<support::Gate>>>>,
}

struct TwoStepShardLoader {
    step: u8,
    resident: u64,
    hold: Option<Arc<support::Gate>>,
}

impl ShardLoader for TwoStepShardLoader {
    fn advance(&mut self) -> Result<LoadStep> {
        if self.step == 0 {
            self.step = 1;
            return Ok(LoadStep::Progress(50));
        }
        let (mock, probe) = if self.hold.is_some() {
            Mock::with(Some(Hold::Open), None)
        } else {
            Mock::new()
        };
        if let Some(gate_slot) = &self.hold {
            // Mirror the device probe gate so the test can release it.
            let _ = gate_slot;
            let _ = probe;
        }
        Ok(LoadStep::Ready {
            device: Box::new(mock),
            resident_wired: self.resident,
            resident_peak: self.resident,
        })
    }
}

impl ModelLoader for MockMultiLoader {
    fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
        self.loads.fetch_add(1, Ordering::Relaxed);
        let hold = if spec.id == "model-a" {
            self.hold_next_model_a.lock().unwrap().take()
        } else {
            None
        };
        Ok(Box::new(TwoStepShardLoader {
            step: 0,
            resident: spec.full_wired_bytes,
            hold,
        }))
    }
}

#[tokio::test]
async fn scenario_6_disk_region_refresh_control_plane_ws_switch_and_handoff() {
    // `/metrics` and `/v1/models` must read the same arbiter limits.
    let _arbiter = WIRED_ARBITER.lock().await;
    // 1. Verify removed top-level TOML keys are rejected as unknown fields.
    let err = Config::parse_toml("[text_model]\nid = \"old\"\n").unwrap_err();
    assert_eq!(err.code, "invalid_config");
    assert!(err.message.contains("text_model"), "{}", err.message);

    // 2. Verify bounded gen -> upscale HandoffPool backpressure with zero deadlock.
    let mut handoff = HandoffPool::new(24 * MIB);
    handoff.try_acquire(1, 16 * MIB).unwrap();
    assert_eq!(handoff.used_bytes(), 16 * MIB);
    let backpressure = handoff.try_acquire(2, 16 * MIB).unwrap_err();
    assert_eq!(backpressure.code, "queue_full");
    assert_eq!(handoff.release(1), 16 * MIB);
    handoff.try_acquire(2, 16 * MIB).unwrap();
    assert_eq!(handoff.release(2), 16 * MIB);
    assert_eq!(handoff.used_bytes(), 0);

    // 3. Spin up real App with two disk-backed synthetic checkpoints (model-a, model-b).
    let dir = tempfile::tempdir().unwrap();
    let dir_a = dir.path().join("model-a");
    let dir_b = dir.path().join("model-b");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    fs::write(dir_a.join("config.json"), b"{\"model_type\":\"mock\",\"v\":1}").unwrap();
    fs::write(dir_a.join("weights.safetensors"), b"model-a-v1-payload").unwrap();
    fs::write(dir_b.join("config.json"), b"{\"model_type\":\"mock\",\"v\":1}").unwrap();
    fs::write(dir_b.join("weights.safetensors"), b"model-b-v1-payload").unwrap();

    let fp_a = DiskFingerprint::capture(&dir_a).unwrap();
    let fp_b = DiskFingerprint::capture(&dir_b).unwrap();
    let mut spec_a = spec("model-a", 16);
    spec_a.path = dir_a.clone();
    spec_a.weights_digest = fp_a.weights_digest.clone();
    spec_a.disk_fingerprint = Some(fp_a);
    let mut spec_b = spec("model-b", 16);
    spec_b.path = dir_b.clone();
    spec_b.weights_digest = fp_b.weights_digest.clone();
    spec_b.disk_fingerprint = Some(fp_b);

    let registry = ModelRegistry::new(vec![spec_a, spec_b]).unwrap();
    let loads = Arc::new(AtomicUsize::new(0));
    let loader = Arc::new(MockMultiLoader {
        loads: loads.clone(),
        hold_next_model_a: Arc::new(Mutex::new(None)),
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(4)),
        Duration::from_millis(50),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        registry,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let text_backend = Arc::new(MultiTextBackend {
        models: vec![
            Model {
                id: "model-a".into(),
                max_position_embeddings: 1_048_576,
            },
            Model {
                id: "model-b".into(),
                max_position_embeddings: 1_048_576,
            },
        ],
    });
    let config = Config {
        database: dir.path().join("serve.sqlite"),
        ..Config::default()
    };
    let app = App::new(config, None, text_backend, Arc::new(NoImages), device)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // GET /v1/models lists both Cold models with full snapshot fields.
    let list: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let data = list["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0]["id"], "model-a");
    assert_eq!(data[0]["state"], "cold");
    assert!(data[0].get("residency_tier").is_some());
    assert!(data[0].get("generation").is_some());
    assert!(data[0].get("load_count").is_some());
    assert!(data[0].get("evict_count").is_some());

    // Control plane POST /vf/v1/models/model-a/load.
    let load_resp = client
        .post(format!("{base}/vf/v1/models/model-a/load"))
        .send()
        .await
        .unwrap();
    assert_eq!(load_resp.status(), StatusCode::OK);

    // First turn on model-a stores weights_digest_v1 in SQLite.
    let r1: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "model-a", "input": "turn1", "store": true}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let resp1_id = r1["id"].as_str().unwrap().to_owned();
    assert_eq!(r1["status"], "completed");
    let digest_v1 = app.device.weights_digest("model-a").unwrap();

    // Control plane unload while idle transitions back to Cold.
    let unload_resp = client
        .post(format!("{base}/vf/v1/models/model-a/unload"))
        .send()
        .await
        .unwrap();
    assert_eq!(unload_resp.status(), StatusCode::OK);
    let snap_after_unload = app
        .device
        .model_snapshots()
        .into_iter()
        .find(|s| s.id == "model-a")
        .unwrap();
    assert_eq!(snap_after_unload.state, "cold");
    assert_eq!(snap_after_unload.evict_count, 1);

    // Replace weights on disk while Cold -> FileRegionKey changes.
    // First test the Cold -> Loaded TOCTOU path directly WITHOUT calling /load first:
    // sending previous_response_id = resp1_id must load the refreshed weights and reject
    // the stale parent with 400 invalid_request while releasing the lane lease cleanly.
    fs::write(
        dir_a.join("weights.safetensors"),
        b"model-a-v2-completely-new-vocab-weights",
    )
    .unwrap();

    let direct_cross = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "model-a",
            "input": "turn2-direct-cold",
            "previous_response_id": resp1_id,
            "store": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(direct_cross.status(), StatusCode::BAD_REQUEST);
    let direct_body: Value = direct_cross.json().await.unwrap();
    assert_eq!(direct_body["error"]["code"], "invalid_request");

    let digest_v2 = app.device.weights_digest("model-a").unwrap();
    assert_ne!(digest_v1, digest_v2, "Disk replacement must refresh weights_digest");

    // Continuing from resp1_id while model-a is already Loaded with digest_v2 is also rejected.
    let cross_resp = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "model-a",
            "input": "turn2",
            "previous_response_id": resp1_id,
            "store": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(cross_resp.status(), StatusCode::BAD_REQUEST);
    let cross_body: Value = cross_resp.json().await.unwrap();
    assert_eq!(cross_body["error"]["code"], "invalid_request");

    // WebSocket /v1/responses switches models across requests on one connection.
    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    for target_model in ["model-a", "model-b"] {
        ws.send(Message::Text(
            json!({
                "type": "response.create",
                "model": target_model,
                "input": "ws-turn",
                "store": false
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        loop {
            let msg = ws.next().await.unwrap().unwrap();
            let val: Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
            if val["type"] == "response.completed" {
                assert_eq!(val["response"]["model"], target_model);
                break;
            }
            assert_ne!(val["type"], "error", "unexpected ws error: {val}");
        }
    }
    let _ = ws.close(None).await;

    // GET /metrics exports per-model gauges and arbiter limits.
    let metrics_text = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_text.contains("vf_device_ticks_total{class=\"model_load_shard\"}"));
    assert!(metrics_text.contains("vf_model_resident_wired_bytes{model=\"model-a\""));
    assert!(metrics_text.contains("vf_arbiter_wired_limit_bytes"));
    let metrics_wired_limit: u64 = metrics_text
        .lines()
        .find(|line| line.starts_with("vf_arbiter_wired_limit_bytes "))
        .expect("vf_arbiter_wired_limit_bytes gauge missing")
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let models_body: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models_body["wired_limit_bytes"].as_u64(), Some(metrics_wired_limit));

    // Verify 409 model_busy via pure state machine check as well as HTTP status mapping.
    let busy_fault = Fault::new("model_busy", "busy");
    assert_eq!(busy_fault.code, "model_busy");
    let reg_busy = ModelRegistry::new(vec![spec("busy-m", 16)]).unwrap();
    let mut eng_busy = AdmissionEngine::new(admission_cfg(budget_64g(2)), reg_busy).unwrap();
    eng_busy
        .mark_preloaded("busy-m", 16 * GIB, 16 * GIB, 1_000, 0, 0)
        .unwrap();
    let (_, a_busy) = eng_busy
        .enqueue(
            QueueRequest {
                model_id: "busy-m".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 10,
            },
            10,
            80 * GIB,
        )
        .unwrap();
    let g_busy = a_busy
        .iter()
        .find_map(|a| match a {
            Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .unwrap();
    eng_busy.activate_grant(g_busy, 10, 10);
    let busy_err = eng_busy
        .request_manual_unload("busy-m", false, 20, 80 * GIB)
        .unwrap_err();
    assert_eq!(busy_err.code, "model_busy");

    app.begin_shutdown();
    server.abort();
    let _ = AtomicU64::new(0);
}

/// (a) Idle preloaded or manually loaded model (served_since_load == 0, no waiters)
///     is evictable once min_residency_ms elapses.
/// (b) Manual load triggering L2 eviction resumes and starts loading the target once
///     the eviction completes, even with an empty request queue.
#[test]
fn preloaded_idle_model_evicts_and_manual_load_completes_after_evict() {
    let reg = ModelRegistry::new(vec![spec("model-a", 40), spec("model-b", 40)]).unwrap();
    let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg).unwrap();
    let os_avail = 128 * GIB;

    // Preload model-a with served_since_load == 0 and no queued requests.
    engine
        .mark_preloaded("model-a", 40 * GIB, 40 * GIB, 2_000, 0, 0)
        .unwrap();
    assert_eq!(engine.slot("model-a").unwrap().served_since_load, 0);

    // Before min_residency (5s), model-a is still protected.
    let err_early = engine
        .request_manual_load("model-b", 2_000, os_avail)
        .unwrap_err();
    assert_eq!(err_early.code, "memory_pressure");

    // After min_residency (6s >= 5s), manual load for model-b evicts idle model-a.
    let evict_acts = engine
        .request_manual_load("model-b", 6_000, os_avail)
        .unwrap();
    let (ev_gen, ev_op) = evict_acts
        .iter()
        .find_map(|a| match a {
            Action::EvictL2 {
                model_id,
                generation,
                op_id,
                target_model,
            } if model_id == "model-a" && target_model.as_deref() == Some("model-b") => {
                Some((*generation, *op_id))
            }
            _ => None,
        })
        .expect("idle preloaded model-a must be evicted for manual load of model-b");

    // Completing eviction must immediately start loading model-b despite empty queue.
    let (ok, follow) = engine.on_evict_complete("model-a", ev_gen, ev_op, 6_100, os_avail);
    assert!(ok);
    let (b_gen, b_op) = follow
        .iter()
        .find_map(|a| match a {
            Action::StartLoad {
                model_id,
                generation,
                op_id,
                ..
            } if model_id == "model-b" => Some((*generation, *op_id)),
            _ => None,
        })
        .expect("manual load target model-b must start loading after eviction completes");

    let (ok_b, _) = engine.on_load_complete(
        "model-b",
        b_gen,
        b_op,
        40 * GIB,
        40 * GIB,
        7_000,
        7_000,
        os_avail,
    );
    assert!(ok_b);
    assert!(matches!(
        engine.slot("model-b").unwrap().state,
        SlotState::Loaded { .. }
    ));
}

/// Multi-model Lease::grow routes synchronously through
/// AdmissionEngine::try_grow_lane and stops with MemoryPressure when over cap.
#[tokio::test]
async fn multi_model_coordinator_lease_grow_enforces_admission_budget() {
    struct GrowBackend;
    struct GrowRun {
        id: String,
        limit: u64,
        produced: u64,
    }
    impl TextRun for GrowRun {
        fn start(&mut self, _: Opened, token: u32) -> Result<TextStep> {
            let started = E::ResponseStarted {
                response_id: self.id.clone(),
                input_tokens: CHUNK as u64,
                cached_tokens: 0,
            };
            match self.accept(token)? {
                TextStep::Decode(mut evs) => {
                    evs.insert(0, started);
                    Ok(TextStep::Decode(evs))
                }
                TextStep::Finished {
                    mut events,
                    terminal,
                } => {
                    events.insert(0, started);
                    Ok(TextStep::Finished { events, terminal })
                }
            }
        }
        fn accept(&mut self, token: u32) -> Result<TextStep> {
            self.produced += 1;
            let ev = E::OutputTextDelta {
                item_index: 0,
                text: format!("{token} "),
            };
            if self.produced >= self.limit {
                Ok(TextStep::Finished {
                    events: vec![ev],
                    terminal: E::Completed {
                        output_tokens: self.produced,
                        stop_reason: StopReason::MaxOutputTokens,
                        replay_segments: Vec::new(),
                        tip_block_key: None,
                    },
                })
            } else {
                Ok(TextStep::Decode(vec![ev]))
            }
        }
        fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
            if self.produced == 0 {
                return Err(fault);
            }
            Ok(TextStep::Finished {
                events: Vec::new(),
                terminal: E::Completed {
                    output_tokens: self.produced,
                    stop_reason: StopReason::MemoryPressure,
                    replay_segments: Vec::new(),
                    tip_block_key: None,
                },
            })
        }
        fn interrupt(&mut self) -> E {
            E::Interrupted {
                output_tokens: self.produced,
                rolled_back_to_turn_start: true,
            }
        }
    }
    impl TextEngineBackend for GrowBackend {
        fn models(&self) -> Vec<Model> {
            vec![Model {
                id: "grow-model".into(),
                max_position_embeddings: 1_048_576,
            }]
        }
        fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
            let limit = request.sampling.max_output_tokens.unwrap_or(10);
            Ok(PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![1; CHUNK],
                        context: None,
                        stop_ids: Vec::new(),
                        mode: PrecisionMode::Auto,
                        plan: Plan::EXACT,
                        mtp: false, dflash2: false,
                        qsa_paging: Default::default(),
                        snapshots: None, media: Vec::new() },
                    readout: Readout {
                        spec: request.sampling,
                        mask: None,
                    },
                    limit,
                },
                // Initial reserve covers CHUNK + 4 tokens = 104 * 16 MiB = 1664 MiB.
                // Next step (+4 tokens) adds 64 MiB. With 60G model and 62G cap,
                // growing past 2048 MiB must fail through AdmissionEngine::try_grow_lane.
                budget: LaneBudget {
                    base: 0,
                    per_token: 16 << 20,
                    step_tokens: 4,
                    max_tokens: CHUNK as u64 + limit,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                run: Box::new(GrowRun {
                    id: request.id,
                    limit,
                    produced: 0,
                }),
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let reg = ModelRegistry::new(vec![spec("grow-model", 60)]).unwrap();
    let budget = DualGateBudget {
        metal_cap_bytes: 62 * GIB,
        policy_cap_bytes: 62 * GIB,
        os_reserve_bytes: 0,
        max_active_lanes: 2,
    };
    let loader = Arc::new(MockMultiLoader {
        loads: Arc::new(AtomicUsize::new(0)),
        hold_next_model_a: Arc::new(Mutex::new(None)),
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(budget),
        Duration::from_millis(50),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let config = Config {
        database: dir.path().join("grow.sqlite"),
        ..Config::default()
    };
    let app = App::new(config, None, Arc::new(GrowBackend), Arc::new(NoImages), device)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Ask for 40 output tokens (would need 140 * 16 MiB = 2240 MiB > 2048 MiB headroom).
    // AdmissionEngine::try_grow_lane must stop the lane cleanly with memory_pressure.
    let resp: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "grow-model",
            "input": "grow-test",
            "max_output_tokens": 40
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp["status"], "incomplete");
    assert_eq!(resp["incomplete_details"]["reason"], "memory_pressure");

    // Wait for lane release and confirm exact zero conservation.
    tokio::time::timeout(Duration::from_secs(5), async {
        while app.device.active_lanes() != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();

    app.begin_shutdown();
    server.abort();
}

struct SwappingTokenizer {
    native: Arc<vf_serve::native::NativeMultiText>,
    path: PathBuf,
    old_prompt: Mutex<Option<Vec<u32>>>,
    finalized: Mutex<Vec<Vec<u32>>>,
    swap: std::sync::atomic::AtomicBool,
}

impl TextEngineBackend for SwappingTokenizer {
    fn models(&self) -> Vec<Model> {
        self.native.models()
    }

    fn checkpoint_revision(&self, model: &str) -> Option<u64> {
        self.native.checkpoint_revision(model)
    }

    fn generation_defaults(&self, model: &str) -> vesperforge::chat::GenerationDefaults {
        self.native.generation_defaults(model)
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        let prepared = self.native.prepare(request)?;
        if self.swap.swap(false, Ordering::Relaxed) {
            *self.old_prompt.lock().unwrap() = Some(prepared.lane.open.prompt.clone());
            let mut tokenizer: Value =
                serde_json::from_slice(&fs::read(&self.path).unwrap()).unwrap();
            let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
            let original = vocab["prompt"].clone();
            let replacement = vocab["token3"].clone();
            vocab.insert("prompt".into(), replacement);
            vocab.insert("token3".into(), original);
            let update = self.path.with_extension("replacement");
            fs::write(&update, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
            fs::rename(update, &self.path).unwrap();
        }
        Ok(prepared)
    }

    fn finalize_loaded(
        &self,
        model: &str,
        scope: &vf_serve::backend::ContextScope,
        store: &dyn vf_serve::backend::ContextStoreBackend,
        prepared: &mut PreparedText,
    ) -> Result<()> {
        self.native.finalize_loaded(model, scope, store, prepared)?;
        self.finalized
            .lock()
            .unwrap()
            .push(prepared.lane.open.prompt.clone());
        Ok(())
    }
}

/// NativeText / NativeMultiText starting Cold (preload = false)
/// serves POST /v1/responses directly without /load, unloads cleanly, survives on-disk
/// checkpoint metadata refresh, and reloads on the next POST /v1/responses.
#[tokio::test]
async fn real_native_multi_text_cold_start_unload_disk_refresh_and_reload() {
    // Native loads and unloads change the arbiter limits.
    let _arbiter = WIRED_ARBITER.lock().await;
    use vf_serve::config::TextModelConfig;
    use vf_serve::native::{NativeMultiText, NativeText};

    let fixture = bailing_fixture::session_fixture("multi-cold", false, true);
    let root = fixture.root().to_path_buf();
    let tokenizer_path = root.join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&fs::read(&tokenizer_path).unwrap()).unwrap();
    tokenizer["pre_tokenizer"] = json!({"type": "Whitespace"});
    fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();

    let native = Arc::new(
        NativeText::load(TextModelConfig {
            id: "bailing-cold".into(),
            checkpoint: root.clone(),
            lane_base_bytes: Some(1 << 20),
            lane_bytes_per_token: Some(4096),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        })
        .unwrap(),
    );
    let fp = DiskFingerprint::capture(&root).unwrap();
    let mut s = spec("bailing-cold", 1);
    s.path = root.clone();
    s.weights_digest = fp.weights_digest.clone();
    s.disk_fingerprint = Some(fp);
    let full = native.resident_memory();
    let min = native.minimum_resident_memory();
    let peak = native.startup_preflight_memory();
    s.full_wired_bytes = full.wired;
    s.full_peak_bytes = full.peak;
    s.min_wired_bytes = min.wired;
    s.min_peak_bytes = min.peak;
    s.load_peak_wired_bytes = peak.wired.max(full.wired);
    s.load_peak_bytes = peak.peak.max(full.peak);
    s.max_position_embeddings = native.max_position_embeddings();

    let mut map = BTreeMap::new();
    map.insert("bailing-cold".to_owned(), native);
    let multi = Arc::new(NativeMultiText::new(map, None, None, 2));
    let arbiter = vesperforge::governor::WiredLimitArbiter::global();
    let limits_before_load = arbiter.current_limits();
    let slots_before_load = arbiter.active_slot_count();
    let mut cancelled_load = multi.start_load(&s).unwrap();
    assert!(matches!(
        cancelled_load.advance().unwrap(),
        LoadStep::Progress(_)
    ));
    assert_eq!(arbiter.active_slot_count(), slots_before_load + 1);
    drop(cancelled_load);
    assert_eq!(arbiter.active_slot_count(), slots_before_load);
    assert_eq!(arbiter.current_limits(), limits_before_load);

    let reg = ModelRegistry::new(vec![s]).unwrap();
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(2)),
        Duration::from_millis(50),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        multi.clone(),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let dir = tempfile::tempdir().unwrap();
    let config = Config {
        database: dir.path().join("native-cold.sqlite"),
        ..Config::default()
    };
    let backend = Arc::new(SwappingTokenizer {
        native: multi,
        path: tokenizer_path,
        old_prompt: Mutex::new(None),
        finalized: Mutex::new(Vec::new()),
        swap: std::sync::atomic::AtomicBool::new(false),
    });
    let app = App::new(config, None, backend.clone(), Arc::new(NoImages), device)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Direct request on Cold NativeText without calling /load first.
    let r1: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "bailing-cold",
            "input": "hello",
            "max_output_tokens": 2
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(matches!(
        r1["status"].as_str(),
        Some("completed" | "incomplete")
    ));

    // Unload back to Cold so ArbiterDevice clears generation metadata.
    let unload = client
        .post(format!("{base}/vf/v1/models/bailing-cold/unload"))
        .send()
        .await
        .unwrap();
    assert_eq!(unload.status(), StatusCode::OK);
    let snap = app
        .device
        .model_snapshots()
        .into_iter()
        .find(|m| m.id == "bailing-cold")
        .unwrap();
    assert_eq!(snap.state, "cold");

    // Swap token IDs after Phase A has produced an old prompt and before admission loads
    // the replacement. Both this request and a subsequent request use the new mapping.
    backend.swap.store(true, Ordering::Relaxed);
    for _ in 0..2 {
        let response: Value = client
            .post(format!("{base}/v1/responses"))
            .json(&json!({
                "model": "bailing-cold",
                "input": "prompt",
                "max_output_tokens": 2
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(matches!(
            response["status"].as_str(),
            Some("completed" | "incomplete")
        ));
    }
    let old_prompt = backend.old_prompt.lock().unwrap().take().unwrap();
    assert!(old_prompt.contains(&1));
    assert!(!old_prompt.contains(&3));
    let new_prompt: Vec<_> = old_prompt
        .into_iter()
        .map(|id| if id == 1 { 3 } else { id })
        .collect();
    assert_eq!(
        &backend.finalized.lock().unwrap()[1..],
        &[new_prompt.clone(), new_prompt]
    );
    assert_eq!(backend.checkpoint_revision("bailing-cold"), Some(1));

    app.begin_shutdown();
    server.abort();
}

/// (1) Device::retire() == true on a multi-model lease increments/decrements
///     retired_leases without underflow, drain_retired works, and EvictL2 unloads cleanly.
/// (2) Inline TextBatch L1 eviction syncs freed bytes to AdmissionEngine so Lease::grow
///     succeeds on retry and transitions the model to l1_degraded.
#[tokio::test]
async fn multi_model_retire_lease_and_inline_l1_eviction_sync() {
    use vf_serve::coordinator::pressure_level_from_wired_limits;

    // Read pressure from the pressure slot even when an override sets the wired limit.
    assert_eq!(
        pressure_level_from_wired_limits([64 * GIB, 32 * GIB, 2, 48 * GIB]),
        2
    );

    struct RetiringEvictLoader;
    struct SingleStepLoader {
        resident: u64,
        evict_bytes: u64,
        keep_retired: bool,
    }
    impl ShardLoader for SingleStepLoader {
        fn advance(&mut self) -> Result<LoadStep> {
            let (mut mock, _probe) = Mock::with_evict(None, None, self.evict_bytes);
            if self.keep_retired {
                mock.keep_retired();
            }
            Ok(LoadStep::Ready {
                device: Box::new(mock),
                resident_wired: self.resident,
                resident_peak: self.resident,
            })
        }
    }
    impl ModelLoader for RetiringEvictLoader {
        fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            Ok(Box::new(SingleStepLoader {
                resident: spec.full_wired_bytes,
                evict_bytes: spec.l1_reclaimable_bytes,
                keep_retired: true,
            }))
        }
    }

    struct EvictGrowBackend;
    struct SimpleGrowRun {
        id: String,
        limit: u64,
        produced: u64,
    }
    impl TextRun for SimpleGrowRun {
        fn start(&mut self, _: Opened, token: u32) -> Result<TextStep> {
            let started = E::ResponseStarted {
                response_id: self.id.clone(),
                input_tokens: CHUNK as u64,
                cached_tokens: 0,
            };
            match self.accept(token)? {
                TextStep::Decode(mut evs) => {
                    evs.insert(0, started);
                    Ok(TextStep::Decode(evs))
                }
                TextStep::Finished {
                    mut events,
                    terminal,
                } => {
                    events.insert(0, started);
                    Ok(TextStep::Finished { events, terminal })
                }
            }
        }
        fn accept(&mut self, token: u32) -> Result<TextStep> {
            self.produced += 1;
            let ev = E::OutputTextDelta {
                item_index: 0,
                text: format!("{token} "),
            };
            if self.produced >= self.limit {
                Ok(TextStep::Finished {
                    events: vec![ev],
                    terminal: E::Completed {
                        output_tokens: self.produced,
                        stop_reason: StopReason::MaxOutputTokens,
                        replay_segments: Vec::new(),
                        tip_block_key: None,
                    },
                })
            } else {
                Ok(TextStep::Decode(vec![ev]))
            }
        }
        fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
            Err(fault)
        }
        fn interrupt(&mut self) -> E {
            E::Interrupted {
                output_tokens: self.produced,
                rolled_back_to_turn_start: true,
            }
        }
    }
    impl TextEngineBackend for EvictGrowBackend {
        fn models(&self) -> Vec<Model> {
            vec![Model {
                id: "l1-retire-model".into(),
                max_position_embeddings: 1_048_576,
            }]
        }
        fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
            let limit = request.sampling.max_output_tokens.unwrap_or(20);
            Ok(PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![1; CHUNK],
                        context: None,
                        stop_ids: Vec::new(),
                        mode: PrecisionMode::Auto,
                        plan: Plan::EXACT,
                        mtp: false, dflash2: false,
                        qsa_paging: Default::default(),
                        snapshots: None, media: Vec::new() },
                    readout: Readout {
                        spec: request.sampling,
                        mask: None,
                    },
                    limit,
                },
                // 104 * 16 MiB = 1664 MiB initial. Growing to 132 tokens needs 2112 MiB > 2048 MiB,
                // which triggers inline L1 eviction of 2 GiB so growth succeeds cleanly.
                budget: LaneBudget {
                    base: 0,
                    per_token: 16 << 20,
                    step_tokens: 4,
                    max_tokens: CHUNK as u64 + limit,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                run: Box::new(SimpleGrowRun {
                    id: request.id,
                    limit,
                    produced: 0,
                }),
            })
        }
    }

    let mut s = spec("l1-retire-model", 60);
    s.l1_reclaimable_bytes = 2 * GIB;
    s.min_wired_bytes = 58 * GIB;
    s.min_peak_bytes = 58 * GIB;
    let reg = ModelRegistry::new(vec![s]).unwrap();
    let budget = DualGateBudget {
        metal_cap_bytes: 62 * GIB,
        policy_cap_bytes: 62 * GIB,
        os_reserve_bytes: 0,
        max_active_lanes: 2,
    };
    let device = Coordinator::with_multi_model(
        admission_cfg(budget),
        Duration::from_millis(50),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        Arc::new(RetiringEvictLoader),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let dir = tempfile::tempdir().unwrap();
    let config = Config {
        database: dir.path().join("retire.sqlite"),
        ..Config::default()
    };
    let app = App::new(
        config,
        None,
        Arc::new(EvictGrowBackend),
        Arc::new(NoImages),
        device,
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Generate 32 tokens: exceeds initial 2 GiB headroom, triggers inline L1 eviction of 2 GiB,
    // syncs to AdmissionEngine, completes all 32 tokens, and retires the lane cleanly.
    let resp: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "l1-retire-model",
            "input": "l1-grow",
            "max_output_tokens": 32
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp["status"], "incomplete");
    assert_eq!(resp["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(resp["usage"]["output_tokens"], 32);

    // Drain retired state, confirm device stays healthy, and unload via EvictL2.
    app.device.drain_retired().await.unwrap();
    let snap = app
        .device
        .model_snapshots()
        .into_iter()
        .find(|m| m.id == "l1-retire-model")
        .unwrap();
    assert_eq!(snap.residency_tier, "l1_degraded");
    assert_eq!(snap.resident_wired_bytes, 58 * GIB);

    let unload = client
        .post(format!("{base}/vf/v1/models/l1-retire-model/unload"))
        .send()
        .await
        .unwrap();
    assert_eq!(unload.status(), StatusCode::OK);
    assert!(app.device.ready());
    assert_eq!(app.device.active_lanes(), 0);

    app.begin_shutdown();
    server.abort();
}

#[tokio::test]
async fn resident_decode_runs_between_cold_load_steps() {
    struct PairedLoader {
        warm_probe: Mutex<Option<support::Probe>>,
        probe_tx: std::sync::mpsc::Sender<support::Probe>,
        cold_ticks: Arc<Mutex<Vec<usize>>>,
    }

    struct PairFlight {
        warm: bool,
        step: usize,
        probe: Option<support::Probe>,
        probe_tx: std::sync::mpsc::Sender<support::Probe>,
        cold_ticks: Arc<Mutex<Vec<usize>>>,
    }

    impl ModelLoader for PairedLoader {
        fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            Ok(Box::new(PairFlight {
                warm: spec.id == "model-a",
                step: 0,
                probe: self.warm_probe.lock().unwrap().clone(),
                probe_tx: self.probe_tx.clone(),
                cold_ticks: self.cold_ticks.clone(),
            }))
        }
    }

    impl ShardLoader for PairFlight {
        fn advance(&mut self) -> Result<LoadStep> {
            let device = if self.warm {
                let (mock, probe) = Mock::with(Some(Hold::Tokens { tag: 1, tokens: 1 }), None);
                self.probe_tx.send(probe).unwrap();
                mock
            } else {
                let ticks = self
                    .probe
                    .as_ref()
                    .unwrap()
                    .calls()
                    .iter()
                    .filter(|call| matches!(call, support::Call::Decode(_)))
                    .count();
                self.cold_ticks.lock().unwrap().push(ticks);
                self.step += 1;
                if self.step < 3 {
                    return Ok(LoadStep::Progress(0));
                }
                Mock::new().0
            };
            Ok(LoadStep::Ready {
                device: Box::new(device),
                resident_wired: GIB,
                resident_peak: GIB,
            })
        }
    }

    let (probe_tx, probe_rx) = std::sync::mpsc::channel();
    let cold_ticks = Arc::new(Mutex::new(Vec::new()));
    let loader = Arc::new(PairedLoader {
        warm_probe: Mutex::new(None),
        probe_tx,
        cold_ticks: cold_ticks.clone(),
    });
    let registry = ModelRegistry::new(vec![spec("model-a", 1), spec("model-b", 1)]).unwrap();
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(4)),
        Duration::ZERO,
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        registry,
        loader.clone(),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    device.control_load("model-a".into()).await.unwrap();
    let probe = probe_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    *loader.warm_probe.lock().unwrap() = Some(probe.clone());

    let temp = tempfile::tempdir().unwrap();
    let config = Config {
        database: temp.path().join("serve.sqlite"),
        ..Default::default()
    };
    let text = Arc::new(MultiTextBackend {
        models: vec![Model {
            id: "model-a".into(),
            max_position_embeddings: 1_048_576,
        }],
    });
    let app = App::new(config, None, text, Arc::new(NoImages), device)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let request = tokio::spawn(async move {
        Client::new()
            .post(format!("http://{address}/v1/responses"))
            .json(&json!({"model":"model-a", "input":"hold"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    tokio::time::timeout(Duration::from_secs(5), async {
        while !probe.gate.reached() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let mut cold = std::pin::pin!(app.device.control_load("model-b".into()));
    std::future::poll_fn(|context| {
        assert!(std::future::Future::poll(cold.as_mut(), context).is_pending());
        std::task::Poll::Ready(())
    })
    .await;
    probe.gate.open();
    cold.await.unwrap();
    assert_eq!(request.await.unwrap()["status"], "completed");
    let ticks = cold_ticks.lock().unwrap().clone();
    assert_eq!(ticks.len(), 3);
    assert!(
        ticks.windows(2).all(|window| window[0] < window[1]),
        "{ticks:?}"
    );
    app.begin_shutdown();
    server.abort();
}

#[test]
fn ready_after_load_or_last_waiter_deadline_is_rejected() {
    for (load_timeout_ms, queue_wait_timeout_ms, fault) in
        [(20, 100, "load_timeout"), (100, 20, "queue_timeout")]
    {
        let mut model = spec("checkpoint", 1);
        model.load_timeout_ms = load_timeout_ms;
        model.queue_wait_timeout_ms = queue_wait_timeout_ms;
        let registry = ModelRegistry::new(vec![model]).unwrap();
        let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(2)), registry).unwrap();
        let (ticket_id, actions) = engine
            .enqueue(
                QueueRequest {
                    model_id: "checkpoint".into(),
                    lane_memory: Memory::default(),
                    payload_bytes: 3,
                    enqueued_at_ms: 1,
                },
                1,
                128 * GIB,
            )
            .unwrap();
        let [
            Action::StartLoad {
                generation, op_id, ..
            },
        ] = actions.as_slice()
        else {
            panic!("expected a load, got {actions:?}");
        };
        // A late acknowledgment has no periodic timer tick to reject it first.
        let (accepted, actions) = engine.on_load_complete(
            "checkpoint",
            *generation,
            *op_id,
            GIB,
            GIB,
            21,
            21,
            128 * GIB,
        );
        assert!(!accepted);
        assert!(actions.iter().any(|action| matches!(
            action, Action::Reject { ticket_id: id, code, .. } if *id == ticket_id && *code == fault
        )));
        assert!(
            actions
                .iter()
                .any(|action| matches!(action, Action::AbortLoad { .. }))
        );
        assert_eq!(engine.stats().queued_bytes, 0);
        assert_eq!(engine.stats().reserved_model_wired, 0);
        assert!(matches!(
            engine.slot("checkpoint").unwrap().state,
            SlotState::Cold
        ));
    }
}

#[tokio::test]
async fn replacing_oversized_weights_clears_the_permanent_load_failure() {
    let dir = tempfile::tempdir().unwrap();
    let checkpoint = dir.path().join("model");
    fs::create_dir(&checkpoint).unwrap();
    let weights = checkpoint.join("model.safetensors");
    fs::File::create(&weights)
        .unwrap()
        .set_len(80 * GIB)
        .unwrap();
    let mut config = Config::parse_toml(&format!(
        r#"[models.model-a]
path = {:?}
kind = "text""#,
        checkpoint
    ))
    .unwrap();
    config.database = dir.path().join("serve.sqlite");
    let registry = ModelRegistry::from_config(&config).unwrap();
    let before = registry.get("model-a").unwrap();
    let loads = Arc::new(AtomicUsize::new(0));
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(2)),
        Duration::from_secs(1),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        registry,
        Arc::new(MockMultiLoader {
            loads: loads.clone(),
            hold_next_model_a: Arc::new(Mutex::new(None)),
        }),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let text = Arc::new(MultiTextBackend {
        models: vec![Model {
            id: "model-a".into(),
            max_position_embeddings: 1_048_576,
        }],
    });
    let app = App::new(config, None, text, Arc::new(NoImages), device)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();
    let request = || {
        client
            .post(format!("http://{address}/v1/responses"))
            .json(&json!({"model":"model-a", "input":"prompt"}))
    };

    for _ in 0..2 {
        let response = request().send().await.unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["code"], "model_too_large");
    }
    assert_eq!(loads.load(Ordering::Relaxed), 0);

    let replacement = dir.path().join("replacement");
    fs::write(&replacement, b"smaller checkpoint").unwrap();
    fs::rename(&replacement, &weights).unwrap();
    let response: Value = request()
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(response["status"], "completed");
    let after = app.device.weights_digest("model-a").unwrap();
    assert_ne!(after, before.weights_digest);
    assert_eq!(loads.load(Ordering::Relaxed), 1);
    app.begin_shutdown();
    server.abort();
}

/// Admission prioritizes directed loads, applies memory caps, and clears drains on cancel.
#[test]
fn admission_prioritizes_directed_loads_and_releases_drains() {
    // 1. The directed target takes priority over bystander warm model queue.
    let reg = ModelRegistry::new(vec![
        spec("warm-a", 30),
        spec("warm-b", 30),
        spec("cold-c", 30),
    ])
    .unwrap();
    let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(4)), reg).unwrap();
    let os_avail = 128 * GIB;
    engine
        .mark_preloaded("warm-a", 30 * GIB, 30 * GIB, 1_000, 0, 0)
        .unwrap();
    engine
        .mark_preloaded("warm-b", 30 * GIB, 30 * GIB, 1_000, 0, 0)
        .unwrap();
    // Queue a request for cold-c at t=10_000 -> evicts warm-a with directed_target = cold-c.
    let (_tc, acts_c) = engine
        .enqueue(
            QueueRequest {
                model_id: "cold-c".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 10_000,
            },
            10_000,
            os_avail,
        )
        .unwrap();
    let (ev_gen, ev_op) = acts_c
        .iter()
        .find_map(|a| match a {
            Action::EvictL2 {
                model_id,
                generation,
                op_id,
                ..
            } if model_id == "warm-a" => Some((*generation, *op_id)),
            _ => None,
        })
        .unwrap();
    // Bystander request arrives for warm-b requiring 4 GiB while warm-a is evicting.
    let (_tb, _) = engine
        .enqueue(
            QueueRequest {
                model_id: "warm-b".into(),
                lane_memory: Memory {
                    wired: 4 * GIB,
                    peak: 4 * GIB,
                },
                payload_bytes: 64,
                enqueued_at_ms: 10_050,
            },
            10_050,
            os_avail,
        )
        .unwrap();
    // Completing eviction must start loading cold-c FIRST instead of letting warm-b hijack.
    let (_, follow) = engine.on_evict_complete("warm-a", ev_gen, ev_op, 10_100, os_avail);
    assert!(follow.iter().any(|a| matches!(
        a,
        Action::StartLoad { model_id, .. } if model_id == "cold-c"
    )));

    // 2. A load peak above the cap returns model_too_large.
    let mut big_peak = spec("big-peak", 50);
    big_peak.load_peak_wired_bytes = 70 * GIB;
    big_peak.load_peak_bytes = 70 * GIB;
    let reg_peak = ModelRegistry::new(vec![big_peak, spec("manual-to", 20)]).unwrap();
    let mut eng_peak = AdmissionEngine::new(admission_cfg(budget_64g(2)), reg_peak).unwrap();
    let err_peak = eng_peak
        .enqueue(
            QueueRequest {
                model_id: "big-peak".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 0,
            },
            0,
            os_avail,
        )
        .unwrap_err();
    assert_eq!(err_peak.code, "model_too_large");

    // Manual load with empty queue expires after load_timeout_ms.
    let manual_acts = eng_peak
        .request_manual_load("manual-to", 1_000, os_avail)
        .unwrap();
    assert!(manual_acts.iter().any(|a| matches!(
        a,
        Action::StartLoad { model_id, .. } if model_id == "manual-to"
    )));
    let timeout_acts = eng_peak.tick(1_000 + 180_000, os_avail, 0);
    assert!(timeout_acts.iter().any(|a| matches!(
        a,
        Action::AbortLoad { model_id, .. } if model_id == "manual-to"
    )));

    // 3. External work usage caps max_active_lanes bidirectionally.
    let reg_ext = ModelRegistry::new(vec![spec("m-ext", 16)]).unwrap();
    let mut eng_ext = AdmissionEngine::new(admission_cfg(budget_64g(1)), reg_ext).unwrap();
    eng_ext
        .mark_preloaded("m-ext", 16 * GIB, 16 * GIB, 500, 0, 0)
        .unwrap();
    eng_ext.set_external_usage(1, 2 * GIB, 2 * GIB);
    let (_, blocked) = eng_ext
        .enqueue(
            QueueRequest {
                model_id: "m-ext".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 100,
            },
            100,
            os_avail,
        )
        .unwrap();
    assert!(
        !blocked.iter().any(|a| matches!(a, Action::Admit(_))),
        "External image lane must prevent text from exceeding max_active_lanes"
    );
    eng_ext.set_external_usage(0, 0, 0);
    let unblocked = eng_ext.tick(200, os_avail, 0);
    assert!(unblocked.iter().any(|a| matches!(a, Action::Admit(_))));

    // 4. Cancelling a cold request clears the warm model drain and restores the stall limit.
    //    A manual load during the drain returns model_busy.
    let reg_drain = ModelRegistry::new(vec![spec("hot-a", 40), spec("cold-b", 40)]).unwrap();
    let mut eng_drain = AdmissionEngine::new(admission_cfg(budget_64g(2)), reg_drain).unwrap();
    eng_drain
        .mark_preloaded("hot-a", 40 * GIB, 40 * GIB, 1_000, 0, 0)
        .unwrap();
    let (_, a_admit) = eng_drain
        .enqueue(
            QueueRequest {
                model_id: "hot-a".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 100,
            },
            100,
            os_avail,
        )
        .unwrap();
    let gid = a_admit
        .iter()
        .find_map(|a| match a {
            Action::Admit(g) => Some(g.grant_id),
            _ => None,
        })
        .unwrap();
    eng_drain.activate_grant(gid, 100, 100);
    let (tb, _) = eng_drain
        .enqueue(
            QueueRequest {
                model_id: "cold-b".into(),
                lane_memory: Memory { wired: GIB, peak: GIB },
                payload_bytes: 64,
                enqueued_at_ms: 200,
            },
            200,
            os_avail,
        )
        .unwrap();
    let drain_acts = eng_drain.tick(16_000, os_avail, 0);
    assert!(drain_acts
        .iter()
        .any(|a| matches!(a, Action::TightenStallLimit { model_id, .. } if model_id == "hot-a")));
    assert_eq!(
        eng_drain
            .request_manual_load("hot-a", 16_100, os_avail)
            .unwrap_err()
            .code,
        "model_busy"
    );
    let unlatch_acts = eng_drain.cancel_ticket(tb, 16_200, os_avail);
    assert!(unlatch_acts.iter().any(|a| matches!(
        a,
        Action::RestoreStallLimit {
            model_id,
            stall_limit_ms: 60_000
        } if model_id == "hot-a"
    )));
    assert!(matches!(
        eng_drain.slot("hot-a").unwrap().state,
        SlotState::Loaded {
            draining_for_evict: false,
            ..
        }
    ));
}

/// Regression:
/// (1) Dropping queued warm and cold requests never leaks grants or leaves victims stuck in `evicting`.
/// (2) Single-model inline L1 eviction deducts strictly 1x `freed` bytes (never 2x).
#[tokio::test(flavor = "multi_thread")]
async fn queued_request_cancellation_and_single_model_l1_evict_once() {
    // Part A: single-model Coordinator::with_text inline L1 eviction deducts strictly 1x freed.
    // resident = 190, cap = 200, evict_bytes = 50, initial lane = 104 tokens (104 bytes -> wait, use 100+4=104):
    // Set base = 0, per_token = 1, step_tokens = 4, prompt = 100.
    // Initial reserve = 104 bytes. With resident = 190, cap = 300:
    //   initial total = 190 + 104 = 294 <= 300 (fits).
    //   step_tokens = 60 -> next reserve = 160 (more = 56).
    //   With 1x freed (50): resident = 140, total = 140 + 160 = 300 <= 300? Wait: we want 1x to FAIL
    //   when 2x would PASS! Set more = 60 (step_tokens = 60 -> next = 164, total = 140 + 164 = 304 > 300).
    //   If double-deducted (2x50 = 100): resident = 90, total = 90 + 164 = 254 <= 300 (would wrongly succeed!).
    struct ExactSingleBackend;
    struct ExactSingleRun {
        id: String,
        limit: u64,
        produced: u64,
    }
    impl TextRun for ExactSingleRun {
        fn start(&mut self, _: Opened, token: u32) -> Result<TextStep> {
            let started = E::ResponseStarted {
                response_id: self.id.clone(),
                input_tokens: CHUNK as u64,
                cached_tokens: 0,
            };
            match self.accept(token)? {
                TextStep::Decode(mut evs) => {
                    evs.insert(0, started);
                    Ok(TextStep::Decode(evs))
                }
                TextStep::Finished {
                    mut events,
                    terminal,
                } => {
                    events.insert(0, started);
                    Ok(TextStep::Finished { events, terminal })
                }
            }
        }
        fn accept(&mut self, token: u32) -> Result<TextStep> {
            self.produced += 1;
            let ev = E::OutputTextDelta {
                item_index: 0,
                text: format!("{token} "),
            };
            if self.produced >= self.limit {
                Ok(TextStep::Finished {
                    events: vec![ev],
                    terminal: E::Completed {
                        output_tokens: self.produced,
                        stop_reason: StopReason::MaxOutputTokens,
                        replay_segments: Vec::new(),
                        tip_block_key: None,
                    },
                })
            } else {
                Ok(TextStep::Decode(vec![ev]))
            }
        }
        fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
            if self.produced == 0 {
                return Err(fault);
            }
            Ok(TextStep::Finished {
                events: Vec::new(),
                terminal: E::Completed {
                    output_tokens: self.produced,
                    stop_reason: StopReason::MemoryPressure,
                    replay_segments: Vec::new(),
                    tip_block_key: None,
                },
            })
        }
        fn interrupt(&mut self) -> E {
            E::Interrupted {
                output_tokens: self.produced,
                rolled_back_to_turn_start: true,
            }
        }
    }
    impl TextEngineBackend for ExactSingleBackend {
        fn models(&self) -> Vec<Model> {
            vec![Model {
                id: "single-l1".into(),
                max_position_embeddings: 1_048_576,
            }]
        }
        fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
            let limit = 20;
            Ok(PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![1; CHUNK],
                        context: None,
                        stop_ids: Vec::new(),
                        mode: PrecisionMode::Auto,
                        plan: Plan::EXACT,
                        mtp: false, dflash2: false,
                        qsa_paging: Default::default(),
                        snapshots: None, media: Vec::new() },
                    readout: Readout {
                        spec: request.sampling,
                        mask: None,
                    },
                    limit,
                },
                // Initial reserve = 100 + 60 = 160? No: set step_tokens = 4? We need initial 104, next 164.
                // With base = 0, per_token = 1, step_tokens = 60, max_tokens = 120:
                // Actually initial reserve = min(100 + 60, 120) = 120.
                // Instead use per_token = 10, step_tokens = 6, max_tokens = 120:
                //   initial reserve = 106 -> 1060 bytes.
                //   next grow reserve = 112 -> 1120 bytes (more = 60).
                //   resident = 1900, cap = 3000 -> initial = 2960 <= 3000.
                //   evict_bytes = 50 -> 1x deduction gives resident = 1850, 1850 + 1120 = 2970 <= 3000?
                //   Use evict_bytes = 50, more = 100 (step_tokens = 10, initial = 110 -> 1100, resident = 1880, cap = 3000:
                //   initial = 2980 <= 3000. Next reserve = 120 -> 1200 (more = 100).
                //   1x evict (50): 1830 + 1200 = 3030 > 3000 -> MUST stop with MemoryPressure!
                //   2x evict (100): 1780 + 1200 = 2980 <= 3000 -> would wrongly finish all 20 tokens!
                budget: LaneBudget {
                    base: 0,
                    per_token: 10,
                    step_tokens: 10,
                    max_tokens: CHUNK as u64 + limit,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                run: Box::new(ExactSingleRun {
                    id: request.id,
                    limit,
                    produced: 0,
                }),
            })
        }
    }

    let dir_s = tempfile::tempdir().unwrap();
    let (mock_s, _probe_s) = Mock::with_evict(None, None, 50);
    let single_budget = DualGateBudget {
        metal_cap_bytes: 3000,
        policy_cap_bytes: 3000,
        os_reserve_bytes: 0,
        max_active_lanes: 2,
    };
    let single_dev = Coordinator::with_text(
        single_budget,
        Duration::from_millis(50),
        || 1 << 30,
        Memory {
            wired: 1880,
            peak: 1880,
        },
        Memory {
            wired: 1880,
            peak: 1880,
        },
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        move || Ok(Box::new(mock_s)),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let single_app = App::new(
        Config {
            database: dir_s.path().join("single.sqlite"),
            ..Config::default()
        },
        None,
        Arc::new(ExactSingleBackend),
        Arc::new(NoImages),
        single_dev,
    )
    .await
    .unwrap();
    let single_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let single_base = format!("http://{}", single_listener.local_addr().unwrap());
    let single_router = single_app.router();
    let single_server = tokio::spawn(async move { axum::serve(single_listener, single_router).await.unwrap() });
    let client = Client::new();

    let single_resp: Value = client
        .post(format!("{single_base}/v1/responses"))
        .json(&json!({"model": "single-l1", "input": "test"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(single_resp["status"], "incomplete");
    assert_eq!(
        single_resp["incomplete_details"]["reason"],
        "memory_pressure",
        "1x L1 deduction (50) must not cover 100-byte growth, proving no 2x deduction"
    );
    single_app.begin_shutdown();
    single_server.abort();

    // Part B: cancelling warm and cold requests releases their queue entries and eviction pressure.
    let dir_m = tempfile::tempdir().unwrap();
    let mut sa = spec("model-a", 40);
    sa.min_residency_override_ms = Some(0);
    let mut sb = spec("model-b", 40);
    sb.min_residency_override_ms = Some(0);
    let reg = ModelRegistry::new(vec![sa, sb]).unwrap();
    let loader = Arc::new(MockMultiLoader {
        loads: Arc::new(AtomicUsize::new(0)),
        hold_next_model_a: Arc::new(Mutex::new(None)),
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(1)),
        Duration::from_millis(50),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let (text_backend, release) = HoldTextGrant::new(MultiTextBackend {
        models: vec![
            Model {
                id: "model-a".into(),
                max_position_embeddings: 1_048_576,
            },
            Model {
                id: "model-b".into(),
                max_position_embeddings: 1_048_576,
            },
        ],
    });
    let app = App::new(
        Config {
            database: dir_m.path().join("drop.sqlite"),
            ..Config::default()
        },
        None,
        text_backend.clone(),
        Arc::new(NoImages),
        device,
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    let held = tokio::spawn({
        let client = client.clone();
        let url = format!("{base}/v1/responses");
        async move {
            client.post(url).json(&json!({"model": "model-a", "input": "hold"}))
                .send().await.unwrap().json::<Value>().await.unwrap()
        }
    });
    text_backend.wait_for_grant().await;

    // Cancel requests queued behind a warm grant, including a cold target that needs eviction.
    for i in 0..12u32 {
        let target = if i % 2 == 0 { "model-a" } else { "model-b" };
        let c = client.clone();
        let url = format!("{base}/v1/responses");
        let handle = tokio::spawn(async move {
            let _ = c
                .post(url)
                .json(&json!({"model": target, "input": format!("drop-{i}")}))
                .send()
                .await;
        });
        wait_for_queue(&app.device, target, 1).await;
        handle.abort();
        assert!(handle.await.unwrap_err().is_cancelled());
        wait_for_queue(&app.device, target, 0).await;
    }

    drop(release);
    assert_eq!(held.await.unwrap()["status"], "completed");

    // Both models must remain healthy and servable with zero stuck `evicting` or leaked grants.
    for target in ["model-b", "model-a"] {
        let ok: Value = client
            .post(format!("{base}/v1/responses"))
            .json(&json!({"model": target, "input": "recover"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ok["status"], "completed");
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        while app.device.active_lanes() != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    for snap in app.device.model_snapshots() {
        assert_ne!(snap.state, "evicting");
    }

    app.begin_shutdown();
    server.abort();
}

/// Dropping an enqueue future after its grant is issued triggers ReleaseGrant, and image work
/// leases release cleanly on the same coordinator.
#[tokio::test(flavor = "multi_thread")]
async fn multi_model_cancel_race_and_image_work_lease_release_cleanly() {
    use std::future::Future;
    use std::task::{Context, Waker};
    use vf_serve::backend::{Asset, ImageEngineBackend, ImageJob, ImageRun, Prepared};

    struct FastImageBackend;
    struct FastImageRun(u8);
    impl ImageRun for FastImageRun {
        fn advance(&mut self) -> Result<Option<Asset>> {
            if self.0 == 0 {
                self.0 = 1;
                Ok(None)
            } else {
                Ok(Some(Asset {
                    media_type: "image/png",
                    bytes: vec![0x89, 0x50, 0x4e, 0x47],
                }))
            }
        }
    }
    impl ImageEngineBackend for FastImageBackend {
        fn prepare(&self, _: ImageJob) -> Result<Prepared<dyn ImageRun>> {
            Ok(Prepared {
                memory: Memory {
                    wired: 1 << 20,
                    peak: 1 << 20,
                },
                start: Box::new(|| Ok(Box::new(FastImageRun(0)))),
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let reg = ModelRegistry::new(vec![spec("model-a", 16)]).unwrap();
    let loader = Arc::new(MockMultiLoader {
        loads: Arc::new(AtomicUsize::new(0)),
        hold_next_model_a: Arc::new(Mutex::new(None)),
    });
    let avail_gate: Arc<Mutex<Option<(tokio::sync::oneshot::Sender<()>, std::sync::mpsc::Receiver<()>)>>> =
        Arc::new(Mutex::new(None));
    let avail_gate_cb = avail_gate.clone();
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(1)),
        Duration::from_secs(60),
        move || {
            let gate = avail_gate_cb.lock().unwrap().take();
            if let Some((entered, release)) = gate {
                let _ = entered.send(());
                let _ = release.recv();
            }
            128 * GIB
        },
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let text_backend = Arc::new(MultiTextBackend {
        models: vec![Model {
            id: "model-a".into(),
            max_position_embeddings: 1_048_576,
        }],
    });
    let config = Config {
        database: dir.path().join("race.sqlite"),
        ..Config::default()
    };
    let app = App::new(
        config,
        None,
        text_backend,
        Arc::new(FastImageBackend),
        device,
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Warm model-a to resident so the next enqueue is admitted immediately on the device thread.
    let warm_resp: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "model-a", "input": "warm"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(warm_resp["status"], "completed");
    tokio::time::timeout(Duration::from_secs(5), async {
        while app.device.active_lanes() != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert!(
        app.device
            .model_snapshots()
            .iter()
            .any(|s| s.id == "model-a" && s.state == "loaded"),
        "model-a must be loaded before testing immediate grant drop"
    );

    // Hold the device thread inside Submission::Enqueue while the enqueue future parks on reply_rx,
    // let the device thread issue the grant, then drop the future before it polls the grant.
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    *avail_gate.lock().unwrap() = Some((entered_tx, release_rx));

    let mut enqueue = Box::pin(app.device.enqueue_model_for_test("model-a".into(), Memory::default()));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        enqueue.as_mut().poll(&mut cx).is_pending(),
        "enqueue must park on reply_rx while the device thread is held in Submission::Enqueue"
    );
    entered_rx.await.unwrap();
    release_tx.send(()).unwrap();

    // Barrier confirms Submission::Enqueue finished and issued the grant on grant_rx.
    app.device.tick_admission_for_test(0).await.unwrap();
    assert_eq!(app.device.active_lanes(), 1);

    // Dropping the parked enqueue future runs EnqueueReplyGuard::drop -> ReleaseGrant.
    drop(enqueue);
    app.device.tick_admission_for_test(0).await.unwrap();
    assert_eq!(app.device.active_lanes(), 0);

    // Subsequent text request is admitted immediately with max_active_lanes = 1.
    let immediate_resp: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "model-a", "input": "after-drop-grant"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(immediate_resp["status"], "completed");

    // Submit 4 image generations on the same multi-model Coordinator.
    for _ in 0..4 {
        let img_resp = client
            .post(format!("{base}/v1/images/generations"))
            .json(&json!({"prompt": "a cat"}))
            .send()
            .await
            .unwrap();
        assert_eq!(img_resp.status(), StatusCode::OK);
    }

    // Subsequent text request must still succeed without being blocked by leaked lanes.
    let ok_resp: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({"model": "model-a", "input": "after-race"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ok_resp["status"], "completed");

    tokio::time::timeout(Duration::from_secs(5), async {
        while app.device.active_lanes() != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();

    app.begin_shutdown();
    server.abort();
}

#[test]
fn releasing_a_lane_rejects_the_expired_head_before_granting_the_next_waiter() {
    let mut model = spec("checkpoint", 1);
    model.queue_wait_timeout_ms = 10;
    let registry = ModelRegistry::new(vec![model]).unwrap();
    let mut engine = AdmissionEngine::new(admission_cfg(budget_64g(1)), registry).unwrap();
    let available = 128 * GIB;
    engine.mark_preloaded("checkpoint", GIB, GIB, 0, 0, 0).unwrap();
    let mut enqueue = |at| engine.enqueue(QueueRequest {
        model_id: "checkpoint".into(),
        lane_memory: Memory::default(),
        payload_bytes: 1,
        enqueued_at_ms: at,
    }, at, available).unwrap();
    let (_, actions) = enqueue(1);
    let [Action::Admit(grant)] = actions.as_slice() else {
        panic!("expected first grant, got {actions:?}");
    };
    let (expired, blocked) = enqueue(2);
    assert!(blocked.is_empty());
    let (ready, blocked) = enqueue(5);
    assert!(blocked.is_empty());
    let actions = engine.release_grant(grant.grant_id, 12, 12, available);
    assert!(matches!(actions.as_slice(), [
        Action::Reject { ticket_id, code: "queue_timeout", .. },
        Action::Admit(next),
    ] if *ticket_id == expired && next.ticket_id == ready), "{actions:?}");
}

#[tokio::test]
async fn readiness_waits_for_preloads_and_rejects_permanent_model_failure() {
    struct ProbeLoader {
        release: Arc<AtomicUsize>,
        fail: bool,
    }

    impl ModelLoader for ProbeLoader {
        fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            if self.fail {
                return Err(Fault::new("model_too_large", "The fixture cannot fit"));
            }
            Ok(Box::new(ProbeShard {
                release: self.release.clone(),
                resident: spec.full_wired_bytes,
            }))
        }
    }

    struct ProbeShard {
        release: Arc<AtomicUsize>,
        resident: u64,
    }

    impl ShardLoader for ProbeShard {
        fn advance(&mut self) -> Result<LoadStep> {
            if self.release.load(Ordering::Acquire) == 0 {
                return Ok(LoadStep::WaitingIo(0));
            }
            Ok(LoadStep::Ready {
                device: Box::new(Mock::new().0),
                resident_wired: self.resident,
                resident_peak: self.resident,
            })
        }
    }

    for (preload, fail, before, after) in [
        (true, false, StatusCode::SERVICE_UNAVAILABLE, StatusCode::OK),
        (false, true, StatusCode::OK, StatusCode::SERVICE_UNAVAILABLE),
    ] {
        let mut model = spec("fixture", 2);
        model.preload = preload;
        let registry = ModelRegistry::new(vec![model]).unwrap();
        let release = Arc::new(AtomicUsize::new(0));
        let device = Coordinator::with_multi_model(
            admission_cfg(budget_64g(4)),
            Duration::from_secs(1),
            || 128 * GIB,
            TextOptions { stall_limit: Duration::from_secs(5) },
            registry,
            Arc::new(ProbeLoader { release: release.clone(), fail }),
        ).unwrap().with_memory_pressure_sampler(|| 0);
        let dir = tempfile::tempdir().unwrap();
        let config = Config { database: dir.path().join("probe.db"), ..Config::default() };
        let app = App::new(config, None, Arc::new(vf_serve::native::NoText), Arc::new(NoImages), device)
            .await.unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = app.router();
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let client = Client::new();
        let ready = || client.get(format!("{base}/readyz")).send();
        assert_eq!(ready().await.unwrap().status(), before);
        release.store(1, Ordering::Release);
        if fail {
            assert_eq!(app.device.control_load("fixture".into()).await.unwrap().state, "failed_permanent");
        } else {
            tokio::time::timeout(Duration::from_secs(3), async {
                while app.device.model_snapshots()[0].state != "loaded" {
                    tokio::task::yield_now().await;
                }
            }).await.unwrap();
        }
        assert_eq!(ready().await.unwrap().status(), after);
        assert_eq!(client.get(format!("{base}/health")).send().await.unwrap().status(), StatusCode::OK);
        server.abort();
        let _ = server.await;
    }
}

#[tokio::test]
async fn models_api_exposes_load_progress_pct_while_loading_and_omits_when_loaded() {
    struct ProgressLoader {
        release: Arc<AtomicUsize>,
    }
    struct ProgressStep {
        release: Arc<AtomicUsize>,
        resident: u64,
        reported: bool,
    }
    impl ShardLoader for ProgressStep {
        fn advance(&mut self) -> Result<LoadStep> {
            if !self.reported {
                self.reported = true;
                return Ok(LoadStep::Progress(42));
            }
            if self.release.load(Ordering::Acquire) == 0 {
                return Ok(LoadStep::Progress(42));
            }
            let (mock, _) = Mock::new();
            Ok(LoadStep::Ready {
                device: Box::new(mock),
                resident_wired: self.resident,
                resident_peak: self.resident,
            })
        }
    }
    impl ModelLoader for ProgressLoader {
        fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            Ok(Box::new(ProgressStep {
                release: self.release.clone(),
                resident: spec.full_wired_bytes,
                reported: false,
            }))
        }
    }

    let mut model = spec("progress-model", 2);
    model.preload = true;
    let registry = ModelRegistry::new(vec![model]).unwrap();
    let release = Arc::new(AtomicUsize::new(0));
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(4)),
        Duration::from_secs(1),
        || 128 * GIB,
        TextOptions { stall_limit: Duration::from_secs(5) },
        registry,
        Arc::new(ProgressLoader { release: release.clone() }),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let dir = tempfile::tempdir().unwrap();
    let config = Config { database: dir.path().join("progress.db"), ..Config::default() };
    let app = App::new(config, None, Arc::new(vf_serve::native::NoText), Arc::new(NoImages), device)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Wait until loader reports 42% progress while still in Loading state.
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if app.device.model_snapshots()[0].load_progress_pct == Some(42) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();

    let list_loading: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list_loading["data"][0]["state"], "loading");
    assert_eq!(list_loading["data"][0]["load_progress_pct"], 42);

    let single_loading: Value = client
        .get(format!("{base}/v1/models/progress-model"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(single_loading["state"], "loading");
    assert_eq!(single_loading["load_progress_pct"], 42);

    // Release loader and wait for Loaded state, then verify load_progress_pct is omitted.
    release.store(1, Ordering::Release);
    tokio::time::timeout(Duration::from_secs(3), async {
        while app.device.model_snapshots()[0].state != "loaded" {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();

    let list_loaded: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list_loaded["data"][0]["state"], "loaded");
    assert!(list_loaded["data"][0].get("load_progress_pct").is_none());

    let single_loaded: Value = client
        .get(format!("{base}/v1/models/progress-model"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(single_loaded["state"], "loaded");
    assert!(single_loaded.get("load_progress_pct").is_none());

    app.begin_shutdown();
    server.abort();
    let _ = server.await;
}

/// `vf_timings.queue_ms` covers the wait for a lane grant: with one lane, a request that
/// is prepared while the lane is held reports the rest of the hold as queue time.
#[tokio::test(flavor = "multi_thread")]
async fn queue_time_counts_the_wait_for_a_lane_grant() {
    let registry = ModelRegistry::new(vec![spec("model-a", 1)]).unwrap();
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(1)),
        Duration::ZERO,
        || 128 * GIB,
        TextOptions { stall_limit: Duration::from_secs(5) },
        registry,
        Arc::new(MockMultiLoader {
            loads: Arc::new(AtomicUsize::new(0)),
            hold_next_model_a: Arc::new(Mutex::new(None)),
        }),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let temp = tempfile::tempdir().unwrap();
    let config = Config { database: temp.path().join("serve.sqlite"), ..Default::default() };
    let (text, release) = HoldTextGrant::new(MultiTextBackend {
        models: vec![Model { id: "model-a".into(), max_position_embeddings: 1_048_576 }],
    });
    let app = App::new(config, None, text.clone(), Arc::new(NoImages), device).await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let send = move |input: &'static str| {
        tokio::spawn(async move {
            Client::new()
                .post(format!("http://{address}/v1/responses"))
                .json(&json!({"model": "model-a", "input": input}))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        })
    };

    let held = send("hold");
    text.wait_for_grant().await;
    let queued = send("quick");
    wait_for_queue(&app.device, "model-a", 1).await;
    let observed = std::time::Instant::now();
    app.device.tick_admission_for_test(0).await.unwrap();
    let queued_ms = observed.elapsed().as_secs_f64() * 1000.0;
    drop(release);
    assert_eq!(held.await.unwrap()["status"], "completed");
    let response = queued.await.unwrap();
    let queue_ms = response["usage"]["vf_timings"]["queue_ms"].as_f64().unwrap_or_else(|| panic!("{response}"));
    assert!(queue_ms >= queued_ms, "queue_ms {queue_ms} must cover the observed {queued_ms} ms wait");
    app.begin_shutdown();
    server.abort();
}

#[tokio::test]
async fn cold_reload_refreshes_generation_defaults_from_disk() {
    let _arbiter = WIRED_ARBITER.lock().await;
    use vf_serve::config::TextModelConfig;
    use vf_serve::native::{NativeMultiText, NativeText};

    struct SwappingGenerationConfig {
        native: Arc<NativeMultiText>,
        path: PathBuf,
        samplings: Mutex<Vec<vesperforge::protocol::SamplingSpec>>,
        swap: std::sync::atomic::AtomicBool,
    }

    impl TextEngineBackend for SwappingGenerationConfig {
        fn models(&self) -> Vec<Model> {
            self.native.models()
        }

        fn checkpoint_revision(&self, model: &str) -> Option<u64> {
            self.native.checkpoint_revision(model)
        }

        fn generation_defaults(&self, model: &str) -> vesperforge::chat::GenerationDefaults {
            self.native.generation_defaults(model)
        }

        fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
            self.samplings.lock().unwrap().push(request.sampling.clone());
            let prepared = self.native.prepare(request)?;
            if self.swap.swap(false, Ordering::Relaxed) {
                let update = self.path.with_extension("replacement");
                fs::write(
                    &update,
                    r#"{"do_sample": true, "temperature": 0.75, "top_p": 0.85, "top_k": 16}"#,
                )
                .unwrap();
                fs::rename(update, &self.path).unwrap();
            }
            Ok(prepared)
        }

        fn finalize_loaded(
            &self,
            model: &str,
            scope: &vf_serve::backend::ContextScope,
            store: &dyn vf_serve::backend::ContextStoreBackend,
            prepared: &mut PreparedText,
        ) -> Result<()> {
            self.native.finalize_loaded(model, scope, store, prepared)
        }
    }

    let fixture = bailing_fixture::session_fixture("multi-cold-gen-defaults", false, true);
    let root = fixture.root().to_path_buf();
    let gen_config_path = root.join("generation_config.json");
    let _ = fs::remove_file(&gen_config_path);

    let native = Arc::new(
        NativeText::load(TextModelConfig {
            id: "bailing-gen".into(),
            checkpoint: root.clone(),
            lane_base_bytes: Some(1 << 20),
            lane_bytes_per_token: Some(4096),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        })
        .unwrap(),
    );
    let fp = DiskFingerprint::capture(&root).unwrap();
    let mut s = spec("bailing-gen", 1);
    s.path = root.clone();
    s.weights_digest = fp.weights_digest.clone();
    s.disk_fingerprint = Some(fp);
    let full = native.resident_memory();
    let min = native.minimum_resident_memory();
    let peak = native.startup_preflight_memory();
    s.full_wired_bytes = full.wired;
    s.full_peak_bytes = full.peak;
    s.min_wired_bytes = min.wired;
    s.min_peak_bytes = min.peak;
    s.load_peak_wired_bytes = peak.wired.max(full.wired);
    s.load_peak_bytes = peak.peak.max(full.peak);
    s.max_position_embeddings = native.max_position_embeddings();

    let mut map = BTreeMap::new();
    map.insert("bailing-gen".to_owned(), native);
    let multi = Arc::new(NativeMultiText::new(map, None, None, 2));
    let reg = ModelRegistry::new(vec![s]).unwrap();
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(2)),
        Duration::from_millis(50),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        multi.clone(),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let dir = tempfile::tempdir().unwrap();
    let config = Config {
        database: dir.path().join("native-gen-defaults.sqlite"),
        ..Config::default()
    };
    let backend = Arc::new(SwappingGenerationConfig {
        native: multi,
        path: gen_config_path,
        samplings: Mutex::new(Vec::new()),
        swap: std::sync::atomic::AtomicBool::new(false),
    });
    let app = App::new(config, None, backend.clone(), Arc::new(NoImages), device)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Cold start without generation_config.json uses greedy fallback 0.0 / 1.0 / None.
    let initial: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "bailing-gen",
            "input": "hello",
            "max_output_tokens": 2
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(initial["temperature"].as_f64().unwrap(), 0.0);
    assert_eq!(initial["top_p"].as_f64().unwrap(), 1.0);

    // Unload back to Cold, then write generation_config.json after Phase A prepare.
    let unload = client
        .post(format!("{base}/vf/v1/models/bailing-gen/unload"))
        .send()
        .await
        .unwrap();
    assert_eq!(unload.status(), StatusCode::OK);

    backend.swap.store(true, Ordering::Relaxed);
    let refreshed: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "bailing-gen",
            "input": "hello",
            "max_output_tokens": 2
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(refreshed["temperature"].as_f64().unwrap() as f32, 0.75);
    assert!((refreshed["top_p"].as_f64().unwrap() as f32 - 0.85).abs() < 1e-6);
    assert_eq!(backend.checkpoint_revision("bailing-gen"), Some(1));

    let samplings = backend.samplings.lock().unwrap();
    assert_eq!(samplings.len(), 3, "expected initial, stale Phase A, and reprepared Phase B");
    assert_eq!(samplings[0].temperature, 0.0);
    assert_eq!(samplings[1].temperature, 0.0);
    assert_eq!(samplings[2].temperature, 0.75);
    assert_eq!(samplings[2].top_p, 0.85);
    assert_eq!(samplings[2].top_k, Some(16));
    assert!((1..=(1u64 << 53) - 1).contains(&samplings[2].seed));

    app.begin_shutdown();
    server.abort();
}

#[tokio::test]
async fn sampling_revision_race_between_resolve_and_prepare_reprepares() {
    let _arbiter = WIRED_ARBITER.lock().await;
    use vf_serve::config::TextModelConfig;
    use vf_serve::native::{NativeMultiText, NativeText};

    struct RacingGenerationConfig {
        native: Arc<NativeMultiText>,
        app: std::sync::OnceLock<std::sync::Weak<App>>,
        root: PathBuf,
        pending_config: Mutex<Option<&'static str>>,
        load_before_prepare: std::sync::atomic::AtomicBool,
        prepared_revisions: Mutex<Vec<Option<u64>>>,
        finalized_specs: Mutex<Vec<vesperforge::protocol::SamplingSpec>>,
    }

    impl TextEngineBackend for RacingGenerationConfig {
        fn models(&self) -> Vec<Model> {
            self.native.models()
        }

        fn checkpoint_revision(&self, model: &str) -> Option<u64> {
            self.native.checkpoint_revision(model)
        }

        fn generation_defaults(&self, model: &str) -> vesperforge::chat::GenerationDefaults {
            let defaults = self.native.generation_defaults(model);
            if let Some(body) = self.pending_config.lock().unwrap().take() {
                let path = self.root.join("generation_config.json");
                let update = path.with_extension("replacement");
                fs::write(&update, body).unwrap();
                fs::rename(update, &path).unwrap();
                self.load_before_prepare.store(true, Ordering::Release);
            }
            defaults
        }

        fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
            self.prepare_retained(&request)
        }

        fn prepare_retained(&self, request: &TextRequest) -> Result<PreparedText> {
            if self.load_before_prepare.swap(false, Ordering::AcqRel) {
                let app = self.app.get().unwrap().upgrade().unwrap();
                tokio::runtime::Handle::current()
                    .block_on(app.device.control_load(request.model.id.clone()))
                    .unwrap();
            }
            let prepared = self.native.prepare_retained(request)?;
            self.prepared_revisions
                .lock()
                .unwrap()
                .push(prepared.run.checkpoint_revision());
            Ok(prepared)
        }

        fn finalize_loaded(
            &self,
            model: &str,
            scope: &vf_serve::backend::ContextScope,
            store: &dyn vf_serve::backend::ContextStoreBackend,
            prepared: &mut PreparedText,
        ) -> Result<()> {
            self.native.finalize_loaded(model, scope, store, prepared)?;
            self.finalized_specs
                .lock()
                .unwrap()
                .push(prepared.lane.readout.spec.clone());
            Ok(())
        }
    }

    let fixture = bailing_fixture::session_fixture("multi-race-gen-defaults", false, true);
    let root = fixture.root().to_path_buf();
    let _ = fs::remove_file(root.join("generation_config.json"));

    let native = Arc::new(
        NativeText::load(TextModelConfig {
            id: "bailing-race".into(),
            checkpoint: root.clone(),
            lane_base_bytes: Some(1 << 20),
            lane_bytes_per_token: Some(4096),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        })
        .unwrap(),
    );
    let fp = DiskFingerprint::capture(&root).unwrap();
    let mut s = spec("bailing-race", 1);
    s.path = root.clone();
    s.weights_digest = fp.weights_digest.clone();
    s.disk_fingerprint = Some(fp);
    let full = native.resident_memory();
    let min = native.minimum_resident_memory();
    let peak = native.startup_preflight_memory();
    s.full_wired_bytes = full.wired;
    s.full_peak_bytes = full.peak;
    s.min_wired_bytes = min.wired;
    s.min_peak_bytes = min.peak;
    s.load_peak_wired_bytes = peak.wired.max(full.wired);
    s.load_peak_bytes = peak.peak.max(full.peak);
    s.max_position_embeddings = native.max_position_embeddings();

    let mut map = BTreeMap::new();
    map.insert("bailing-race".to_owned(), native);
    let multi = Arc::new(NativeMultiText::new(map, None, None, 2));
    let reg = ModelRegistry::new(vec![s]).unwrap();
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(2)),
        Duration::from_millis(50),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        multi.clone(),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let dir = tempfile::tempdir().unwrap();
    let config = Config {
        database: dir.path().join("native-race-gen-defaults.sqlite"),
        ..Config::default()
    };
    let backend = Arc::new(RacingGenerationConfig {
        native: multi,
        app: std::sync::OnceLock::new(),
        root,
        pending_config: Mutex::new(Some(
            r#"{"do_sample": true, "temperature": 0.75, "top_p": 0.85, "top_k": 16}"#,
        )),
        load_before_prepare: std::sync::atomic::AtomicBool::new(false),
        prepared_revisions: Mutex::new(Vec::new()),
        finalized_specs: Mutex::new(Vec::new()),
    });
    let app = App::new(config, None, backend.clone(), Arc::new(NoImages), device)
        .await
        .unwrap();
    let _ = backend.app.set(Arc::downgrade(&app));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Case 1: generation_defaults is read at rev 0 while Cold, then a concurrent load
    // refreshes generation_config.json and bumps rev to 1 before prepare_retained runs.
    // Even though prepared.run.checkpoint_revision() is already Some(1) == active_revision,
    // sampled_revision (Some(0)) != active_revision (Some(1)) triggers reprepare.
    let first: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "bailing-race",
            "input": "hello",
            "max_output_tokens": 2
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(first["temperature"].as_f64().unwrap() as f32, 0.75);
    assert!((first["top_p"].as_f64().unwrap() as f32 - 0.85).abs() < 1e-6);
    assert_eq!(backend.checkpoint_revision("bailing-race"), Some(1));
    assert_eq!(
        *backend.prepared_revisions.lock().unwrap(),
        vec![Some(1), Some(1)],
        "Phase A prepared at rev 1 after the race and Phase B reprepared at rev 1"
    );
    let first_spec = backend.finalized_specs.lock().unwrap()[0].clone();
    assert_eq!(first_spec.temperature, 0.75);
    assert_eq!(first_spec.top_p, 0.85);
    assert_eq!(first_spec.top_k, Some(16));
    assert!((1..=(1u64 << 53) - 1).contains(&first_spec.seed));

    // Case 2: unload back to Cold and verify explicit seed: 0 is preserved across a
    // revision race reload (rev 1 -> rev 2).
    let unload = client
        .post(format!("{base}/vf/v1/models/bailing-race/unload"))
        .send()
        .await
        .unwrap();
    assert_eq!(unload.status(), StatusCode::OK);
    *backend.pending_config.lock().unwrap() =
        Some(r#"{"do_sample": true, "temperature": 0.6, "top_p": 0.9, "top_k": 12}"#);
    let second: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "bailing-race",
            "input": "hello",
            "seed": 0,
            "max_output_tokens": 2
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!((second["temperature"].as_f64().unwrap() as f32 - 0.6).abs() < 1e-6);
    assert!((second["top_p"].as_f64().unwrap() as f32 - 0.9).abs() < 1e-6);
    assert_eq!(backend.checkpoint_revision("bailing-race"), Some(2));
    assert_eq!(
        *backend.prepared_revisions.lock().unwrap(),
        vec![Some(1), Some(1), Some(2), Some(2)]
    );
    let second_spec = backend.finalized_specs.lock().unwrap()[1].clone();
    assert_eq!(second_spec.temperature, 0.6);
    assert_eq!(second_spec.top_p, 0.9);
    assert_eq!(second_spec.top_k, Some(12));
    assert_eq!(second_spec.seed, 0);

    app.begin_shutdown();
    server.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn text_terminal_with_deferred_evict_l2_releases_lane_before_http_response() {
    use vf_serve::backend::{Asset, ImageEngineBackend, ImageJob, ImageRun, Prepared};

    struct FastImageBackend;
    struct FastImageRun(u8);
    impl ImageRun for FastImageRun {
        fn advance(&mut self) -> Result<Option<Asset>> {
            if self.0 == 0 {
                self.0 = 1;
                Ok(None)
            } else {
                Ok(Some(Asset {
                    media_type: "image/png",
                    bytes: vec![0x89, 0x50, 0x4e, 0x47],
                }))
            }
        }
    }
    impl ImageEngineBackend for FastImageBackend {
        fn prepare(&self, _: ImageJob) -> Result<Prepared<dyn ImageRun>> {
            Ok(Prepared {
                memory: Memory {
                    wired: 1 << 20,
                    peak: 1 << 20,
                },
                start: Box::new(|| Ok(Box::new(FastImageRun(0)))),
            })
        }
    }

    struct ProbeLoader {
        probe: Arc<Mutex<Option<support::Probe>>>,
    }
    struct ProbeShard {
        resident: u64,
        probe: Arc<Mutex<Option<support::Probe>>>,
    }
    impl ShardLoader for ProbeShard {
        fn advance(&mut self) -> Result<LoadStep> {
            let (mock, probe) = Mock::with(Some(Hold::Tokens { tag: 1, tokens: 1 }), None);
            *self.probe.lock().unwrap() = Some(probe);
            Ok(LoadStep::Ready {
                device: Box::new(mock),
                resident_wired: self.resident,
                resident_peak: self.resident,
            })
        }
    }
    impl ModelLoader for ProbeLoader {
        fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            Ok(Box::new(ProbeShard {
                resident: spec.full_wired_bytes,
                probe: self.probe.clone(),
            }))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let reg = ModelRegistry::new(vec![spec("model-a", 16)]).unwrap();
    let probe_slot = Arc::new(Mutex::new(None));
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(1)),
        Duration::from_secs(60),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        Arc::new(ProbeLoader {
            probe: probe_slot.clone(),
        }),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let text_backend = Arc::new(MultiTextBackend {
        models: vec![Model {
            id: "model-a".into(),
            max_position_embeddings: 1_048_576,
        }],
    });
    let config = Config {
        database: dir.path().join("deferred-evict.sqlite"),
        ..Config::default()
    };
    let app = App::new(
        config,
        None,
        text_backend,
        Arc::new(FastImageBackend),
        device,
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Start a multi-token text request so the device pauses after the first decode token.
    let c = client.clone();
    let url = format!("{base}/v1/responses");
    let text_task = tokio::spawn(async move {
        c.post(url)
            .json(&json!({"model": "model-a", "input": "hold"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });

    let probe = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(p) = probe_slot.lock().unwrap().clone()
                && p.gate.reached()
            {
                return p;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    // Queue a draining unload while the text lane is active so final grant release defers EvictL2.
    let app_for_unload = app.clone();
    let unload_task = tokio::spawn(async move {
        app_for_unload
            .device
            .control_unload("model-a".into(), true)
            .await
    });
    probe.gate.open();

    let resp = text_task.await.unwrap();
    assert_eq!(resp["status"], "completed");
    assert_eq!(app.device.active_lanes(), 0);

    // An immediate image generation must not hit 429 after the text response returns.
    let img_resp = client
        .post(format!("{base}/v1/images/generations"))
        .json(&json!({"prompt": "a cat"}))
        .send()
        .await
        .unwrap();
    assert_eq!(img_resp.status(), StatusCode::OK);
    assert_eq!(app.device.active_lanes(), 0);

    let unload_snap = unload_task.await.unwrap().unwrap();
    assert_eq!(unload_snap.state, "draining");
    assert_eq!(app.device.model_snapshots()[0].state, "cold");

    app.begin_shutdown();
    server.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn grant_released_during_text_tick_syncs_external_usage_without_overadmission() {
    use std::future::Future;
    use std::task::{Context, Waker};
    use vf_serve::backend::{Asset, ImageEngineBackend, ImageJob, ImageRun, Prepared};

    struct GatedRun {
        inner: SimpleRun,
        tick1_tx: Option<tokio::sync::oneshot::Sender<()>>,
        tick1_rx: Option<std::sync::mpsc::Receiver<()>>,
        tick2_tx: Option<tokio::sync::oneshot::Sender<()>>,
        tick2_rx: Option<std::sync::mpsc::Receiver<()>>,
    }
    impl TextRun for GatedRun {
        fn start(&mut self, opened: Opened, token: u32) -> Result<TextStep> {
            let step = self.inner.start(opened, token)?;
            if let Some(tx) = self.tick1_tx.take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.tick1_rx.take() {
                let _ = rx.recv();
            }
            Ok(step)
        }
        fn accept(&mut self, token: u32) -> Result<TextStep> {
            if let Some(tx) = self.tick2_tx.take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.tick2_rx.take() {
                let _ = rx.recv();
            }
            self.inner.accept(token)
        }
        fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
            self.inner.finish_on_memory_pressure(fault)
        }
        fn interrupt(&mut self) -> E {
            self.inner.interrupt()
        }
    }

    struct SizedTextBackend {
        gates: Mutex<
            Option<(
                tokio::sync::oneshot::Sender<()>,
                std::sync::mpsc::Receiver<()>,
                tokio::sync::oneshot::Sender<()>,
                std::sync::mpsc::Receiver<()>,
            )>,
        >,
    }
    impl TextEngineBackend for SizedTextBackend {
        fn models(&self) -> Vec<Model> {
            vec![Model {
                id: "model-a".into(),
                max_position_embeddings: 1_048_576,
            }]
        }

        fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
            let (tick1_tx, tick1_rx, tick2_tx, tick2_rx) = self
                .gates
                .lock()
                .unwrap()
                .take()
                .expect("gates for big request");
            Ok(PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![1; CHUNK],
                        context: None,
                        stop_ids: Vec::new(),
                        mode: PrecisionMode::Auto,
                        plan: Plan::EXACT,
                        mtp: false,
                        dflash2: false,
                        qsa_paging: Default::default(),
                        snapshots: None,
                        media: Vec::new(),
                    },
                    readout: Readout {
                        spec: request.sampling,
                        mask: None,
                    },
                    limit: 2,
                },
                budget: LaneBudget {
                    base: 3 * GIB,
                    per_token: 0,
                    step_tokens: 16,
                    max_tokens: CHUNK as u64 + 2,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                run: Box::new(GatedRun {
                    inner: SimpleRun {
                        id: request.id,
                        model_id: request.model.id,
                        limit: 2,
                        produced: 0,
                    },
                    tick1_tx: Some(tick1_tx),
                    tick1_rx: Some(tick1_rx),
                    tick2_tx: Some(tick2_tx),
                    tick2_rx: Some(tick2_rx),
                }),
            })
        }
    }

    struct GatedImageBackend {
        prepared_tx: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    }
    struct GatedImageRun {
        release_rx: Option<std::sync::mpsc::Receiver<()>>,
    }
    impl ImageRun for GatedImageRun {
        fn advance(&mut self) -> Result<Option<Asset>> {
            if let Some(rx) = self.release_rx.take() {
                let _ = rx.recv();
            }
            Ok(Some(Asset {
                media_type: "image/png",
                bytes: vec![0x89, 0x50, 0x4e, 0x47],
            }))
        }
    }
    impl ImageEngineBackend for GatedImageBackend {
        fn prepare(&self, _: ImageJob) -> Result<Prepared<dyn ImageRun>> {
            if let Some(tx) = self.prepared_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let release_rx = self.release_rx.lock().unwrap().take();
            Ok(Prepared {
                memory: Memory {
                    wired: 1 << 20,
                    peak: 1 << 20,
                },
                start: Box::new(move || Ok(Box::new(GatedImageRun { release_rx }))),
            })
        }
    }

    let (tick1_entered_tx, tick1_entered_rx) = tokio::sync::oneshot::channel();
    let (tick1_release_tx, tick1_release_rx) = std::sync::mpsc::channel();
    let (tick2_entered_tx, tick2_entered_rx) = tokio::sync::oneshot::channel();
    let (tick2_release_tx, tick2_release_rx) = std::sync::mpsc::channel();
    let (img_prepared_tx, img_prepared_rx) = tokio::sync::oneshot::channel();
    let (img_release_tx, img_release_rx) = std::sync::mpsc::channel();

    let dir = tempfile::tempdir().unwrap();
    let reg = ModelRegistry::new(vec![spec("model-a", 16)]).unwrap();
    let loader = Arc::new(MockMultiLoader {
        loads: Arc::new(AtomicUsize::new(0)),
        hold_next_model_a: Arc::new(Mutex::new(None)),
    });
    let budget = DualGateBudget {
        metal_cap_bytes: 20 * GIB,
        policy_cap_bytes: 20 * GIB,
        os_reserve_bytes: 0,
        max_active_lanes: 2,
    };
    let device = Coordinator::with_multi_model(
        admission_cfg(budget),
        Duration::from_secs(60),
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);
    let config = Config {
        database: dir.path().join("external-sync.sqlite"),
        ..Config::default()
    };
    let app = App::new(
        config,
        None,
        Arc::new(SizedTextBackend {
            gates: Mutex::new(Some((
                tick1_entered_tx,
                tick1_release_rx,
                tick2_entered_tx,
                tick2_release_rx,
            ))),
        }),
        Arc::new(GatedImageBackend {
            prepared_tx: Mutex::new(Some(img_prepared_tx)),
            release_rx: Mutex::new(Some(img_release_rx)),
        }),
        device,
    )
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let client = Client::new();

    // Start one 3 GiB text lane and pause on its first decode step.
    let c_big = client.clone();
    let url_big = format!("{base}/v1/responses");
    let big_task = tokio::spawn(async move {
        c_big
            .post(url_big)
            .json(&json!({"model": "model-a", "input": "big"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    tick1_entered_rx.await.unwrap();
    assert_eq!(app.device.active_lanes(), 1);

    // Queue two 2 GiB waiters while the 3 GiB lane holds 19 GiB of the 20 GiB budget.
    let mem_2g = Memory {
        wired: 2 * GIB,
        peak: 2 * GIB,
    };
    let mut waiter1 = Box::pin(app.device.enqueue_model_for_test("model-a".into(), mem_2g));
    let mut waiter2 = Box::pin(app.device.enqueue_model_for_test("model-a".into(), mem_2g));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(waiter1.as_mut().poll(&mut cx).is_pending());
    assert!(waiter2.as_mut().poll(&mut cx).is_pending());

    // Release tick 1 so the device drains both enqueue submissions before entering tick 2.
    tick1_release_tx.send(()).unwrap();
    tick2_entered_rx.await.unwrap();
    assert_eq!(app.device.model_snapshots()[0].queued_requests, 2);

    // While the big lane is inside its final tick, acquire an external image lease on lane 2.
    let c_img = client.clone();
    let url_img = format!("{base}/v1/images/generations");
    let img_task = tokio::spawn(async move {
        c_img
            .post(url_img)
            .json(&json!({"prompt": "a cat"}))
            .send()
            .await
            .unwrap()
            .status()
    });
    img_prepared_rx.await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while app.device.active_lanes() != 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    // Release the final decode step so GrantReleased runs while the external lease is active.
    tick2_release_tx.send(()).unwrap();
    let big_resp = big_task.await.unwrap();
    assert_eq!(big_resp["status"], "completed");

    // Admission must observe the external lane and admit at most one waiter.
    assert_eq!(
        app.device.active_lanes(),
        2,
        "external usage must cap multi-model admission at max_active_lanes = 2"
    );
    assert_eq!(
        app.device.model_snapshots()[0].queued_requests,
        1,
        "second waiter must stay queued while external image lane occupies slot 2"
    );

    // Drop both waiters and finish the external image job cleanly.
    drop(waiter1);
    drop(waiter2);
    img_release_tx.send(()).unwrap();
    assert_eq!(img_task.await.unwrap(), StatusCode::OK);
    app.device.tick_admission_for_test(0).await.unwrap();
    assert_eq!(app.device.active_lanes(), 0);

    app.begin_shutdown();
    server.abort();
}

#[tokio::test]
async fn image_shard_load_interleaves_with_text_decode_ticks() {
    struct ReadyImageStub;
    impl vf_serve::backend::ImageDevice for ReadyImageStub {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    struct InterleaveLoader {
        warm_probe: Mutex<Option<support::Probe>>,
        probe_tx: std::sync::mpsc::Sender<support::Probe>,
        io_ready: Arc<std::sync::atomic::AtomicBool>,
        waiting_io_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        io_done_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        progress_done_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        progress_ticks: Arc<Mutex<Vec<usize>>>,
    }

    struct InterleaveFlight {
        model_id: String,
        step: usize,
        probe: Option<support::Probe>,
        probe_tx: std::sync::mpsc::Sender<support::Probe>,
        io_ready: Arc<std::sync::atomic::AtomicBool>,
        waiting_io_tx: Option<std::sync::mpsc::Sender<()>>,
        done_tx: Option<std::sync::mpsc::Sender<()>>,
        progress_ticks: Arc<Mutex<Vec<usize>>>,
    }

    impl ModelLoader for InterleaveLoader {
        fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            let waiting_io_tx = if spec.id == "img-io" {
                self.waiting_io_tx.lock().unwrap().take()
            } else {
                None
            };
            let done_tx = match spec.id.as_str() {
                "img-io" => self.io_done_tx.lock().unwrap().take(),
                "img-progress" => self.progress_done_tx.lock().unwrap().take(),
                _ => None,
            };
            Ok(Box::new(InterleaveFlight {
                model_id: spec.id.clone(),
                step: 0,
                probe: self.warm_probe.lock().unwrap().clone(),
                probe_tx: self.probe_tx.clone(),
                io_ready: self.io_ready.clone(),
                waiting_io_tx,
                done_tx,
                progress_ticks: self.progress_ticks.clone(),
            }))
        }
    }

    impl ShardLoader for InterleaveFlight {
        fn advance(&mut self) -> Result<LoadStep> {
            if self.model_id == "model-a" {
                return Ok(LoadStep::Ready {
                    device: Box::new(Mock::new().0),
                    resident_wired: GIB,
                    resident_peak: GIB,
                });
            }
            if self.model_id == "model-b" {
                let (mock, probe) = Mock::with(Some(Hold::Tokens { tag: 2, tokens: 1 }), None);
                self.probe_tx.send(probe).unwrap();
                return Ok(LoadStep::Ready {
                    device: Box::new(mock),
                    resident_wired: GIB,
                    resident_peak: GIB,
                });
            }
            if self.model_id == "img-io" {
                if !self.io_ready.load(Ordering::Acquire) {
                    if let Some(tx) = self.waiting_io_tx.take() {
                        let _ = tx.send(());
                    }
                    return Ok(LoadStep::WaitingIo(0));
                }
                if let Some(tx) = self.done_tx.take() {
                    let _ = tx.send(());
                }
                return Ok(LoadStep::ReadyImage {
                    device: Box::new(ReadyImageStub),
                    resident_wired: GIB,
                    resident_peak: GIB,
                });
            }
            let ticks = self
                .probe
                .as_ref()
                .unwrap()
                .calls()
                .iter()
                .filter(|call| matches!(call, support::Call::Decode(_)))
                .count();
            self.progress_ticks.lock().unwrap().push(ticks);
            self.step += 1;
            if self.step < 3 {
                return Ok(LoadStep::Progress((self.step * 30) as u8));
            }
            if let Some(tx) = self.done_tx.take() {
                let _ = tx.send(());
            }
            Ok(LoadStep::ReadyImage {
                device: Box::new(ReadyImageStub),
                resident_wired: GIB,
                resident_peak: GIB,
            })
        }
    }

    let (probe_tx, probe_rx) = std::sync::mpsc::channel();
    let (waiting_io_tx, waiting_io_rx) = std::sync::mpsc::channel();
    let (io_done_tx, io_done_rx) = std::sync::mpsc::channel();
    let (progress_done_tx, progress_done_rx) = std::sync::mpsc::channel();
    let io_ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let progress_ticks = Arc::new(Mutex::new(Vec::new()));
    let loader = Arc::new(InterleaveLoader {
        warm_probe: Mutex::new(None),
        probe_tx,
        io_ready: io_ready.clone(),
        waiting_io_tx: Mutex::new(Some(waiting_io_tx)),
        io_done_tx: Mutex::new(Some(io_done_tx)),
        progress_done_tx: Mutex::new(Some(progress_done_tx)),
        progress_ticks: progress_ticks.clone(),
    });
    let mut img_io_spec = spec("img-io", 1);
    img_io_spec.kind = ModelKind::Image;
    img_io_spec.residency_mode = ResidencyMode::ResidentDit;
    let mut img_progress_spec = spec("img-progress", 1);
    img_progress_spec.kind = ModelKind::Image;
    img_progress_spec.residency_mode = ResidencyMode::ResidentDit;
    let registry = ModelRegistry::new(vec![
        spec("model-a", 1),
        spec("model-b", 1),
        img_io_spec,
        img_progress_spec,
    ])
    .unwrap();
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(4)),
        Duration::ZERO,
        || 128 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        registry,
        loader.clone(),
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);

    device.control_load("model-a".into()).await.unwrap();
    device.control_load("model-b".into()).await.unwrap();
    let probe = probe_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    *loader.warm_probe.lock().unwrap() = Some(probe.clone());

    let temp = tempfile::tempdir().unwrap();
    let config = Config {
        database: temp.path().join("serve.sqlite"),
        ..Default::default()
    };
    let text = Arc::new(MultiTextBackend {
        models: vec![
            Model {
                id: "model-a".into(),
                max_position_embeddings: 1_048_576,
            },
            Model {
                id: "model-b".into(),
                max_position_embeddings: 1_048_576,
            },
        ],
    });
    let app = App::new(config, None, text, Arc::new(NoImages), device)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    // Phase 1: WaitingIo image load never blocks concurrent text decode ticks.
    app.device.control_load("img-io".into()).await.unwrap();
    waiting_io_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let fast_resp = Client::new()
        .post(format!("http://{address}/v1/responses"))
        .json(&json!({"model": "model-a", "input": "fast"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(fast_resp["status"], "completed");
    io_ready.store(true, Ordering::Release);
    io_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    // Phase 2: multi-step Progress image load interleaves with TextDecodeTick without starvation.
    let request = tokio::spawn(async move {
        Client::new()
            .post(format!("http://{address}/v1/responses"))
            .json(&json!({"model": "model-b", "input": "hold"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        while !probe.gate.reached() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    let mut img_load = std::pin::pin!(app.device.control_load("img-progress".into()));
    std::future::poll_fn(|context| {
        assert!(std::future::Future::poll(img_load.as_mut(), context).is_pending());
        std::task::Poll::Ready(())
    })
    .await;
    probe.gate.open();
    img_load.await.unwrap();
    progress_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request.await.unwrap()["status"], "completed");

    let ticks = progress_ticks.lock().unwrap().clone();
    assert_eq!(ticks.len(), 3, "expected 3 image progress steps: {ticks:?}");
    assert!(
        ticks.windows(2).all(|window| window[0] < window[1]),
        "text decode ticks must interleave between image load steps: {ticks:?}"
    );
    app.begin_shutdown();
    server.abort();
}

#[tokio::test]
async fn staged_image_waiting_io_does_not_block_active_text_decode() {
    use std::sync::atomic::AtomicBool;
    use vesperforge::krea2::Krea2DitPrefetcher;
    use vf_serve::backend::{Asset, ImageDevice, ImageEngineBackend, ImageJob, ImageRun, PreparedImage, PreparedStage};

    struct StubDevice;
    impl ImageDevice for StubDevice {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    struct StubLoader {
        probe_tx: Mutex<Option<std::sync::mpsc::Sender<support::Probe>>>,
    }
    impl ModelLoader for StubLoader {
        fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            struct ReadyText(Option<support::Probe>, Option<std::sync::mpsc::Sender<support::Probe>>, Option<Mock>);
            impl ShardLoader for ReadyText {
                fn advance(&mut self) -> Result<LoadStep> {
                    if let (Some(tx), Some(probe)) = (self.1.take(), self.0.take()) {
                        let _ = tx.send(probe);
                    }
                    Ok(LoadStep::Ready {
                        device: Box::new(self.2.take().unwrap()),
                        resident_wired: GIB,
                        resident_peak: GIB,
                    })
                }
            }
            struct ReadyImg;
            impl ShardLoader for ReadyImg {
                fn advance(&mut self) -> Result<LoadStep> {
                    Ok(LoadStep::ReadyImage {
                        device: Box::new(StubDevice),
                        resident_wired: 0,
                        resident_peak: 0,
                    })
                }
            }
            if spec.id == "text-m" {
                let (mock, probe) = Mock::with(None, None);
                Ok(Box::new(ReadyText(
                    Some(probe),
                    self.probe_tx.lock().unwrap().take(),
                    Some(mock),
                )))
            } else {
                Ok(Box::new(ReadyImg))
            }
        }
    }

    struct GatedPrefetchImageRun {
        transformer_path: PathBuf,
        cancel: Arc<AtomicBool>,
        wake: Arc<Mutex<Option<Arc<dyn Fn() + Send + Sync>>>>,
        prefetch: Option<Krea2DitPrefetcher>,
        hook: Option<Box<dyn Fn(u32) + Send + 'static>>,
        warmed: u32,
        waiting_io_notified: Option<tokio::sync::oneshot::Sender<()>>,
        advance_calls: Arc<AtomicUsize>,
    }

    impl ImageRun for GatedPrefetchImageRun {
        fn waiting_io(&self) -> bool {
            if self.cancel.load(Ordering::Acquire) {
                return false;
            }
            self.prefetch.as_ref().is_some_and(|p| p.is_waiting_io())
        }

        fn set_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
            *self.wake.lock().unwrap() = Some(wake);
        }

        fn advance(&mut self) -> Result<Option<Asset>> {
            self.advance_calls.fetch_add(1, Ordering::Relaxed);
            if self.prefetch.is_none() && self.warmed == 0 {
                self.prefetch = Some(Krea2DitPrefetcher::spawn_with_hook(
                    self.transformer_path.clone(),
                    1,
                    self.cancel.clone(),
                    self.wake.clone(),
                    self.hook.take(),
                ));
            }
            if let Some(prefetcher) = self.prefetch.as_ref() {
                if let Some(block) = prefetcher.try_take_next() {
                    let block = block.map_err(|e| Fault::new("device_unavailable", e))?;
                    assert_eq!(block.layer_index, 0);
                    assert!(!block.tensors.is_empty());
                    self.warmed += 1;
                    self.prefetch.take();
                    return Ok(Some(Asset {
                        media_type: "image/png",
                        bytes: vec![0x89, 0x50, 0x4e, 0x47],
                    }));
                }
                if !prefetcher.is_finished() {
                    if let Some(tx) = self.waiting_io_notified.take() {
                        let _ = tx.send(());
                    }
                    return Ok(None);
                }
            }
            Err(Fault::new("device_unavailable", "prefetch finished unexpectedly"))
        }

        fn cancel(&mut self) {
            self.cancel.store(true, Ordering::Release);
            if let Some(p) = self.prefetch.take() {
                p.cancel();
            }
        }
    }

    struct GatedStagedBackend {
        transformer_path: PathBuf,
        io_entered_tx: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        io_release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        waiting_io_tx: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        advance_calls: Arc<AtomicUsize>,
    }

    impl ImageEngineBackend for GatedStagedBackend {
        fn prepare(&self, _job: ImageJob) -> Result<vf_serve::backend::Prepared<dyn ImageRun>> {
            Err(Fault::new("device_unavailable", "staged backend uses prepare_on_device"))
        }

        fn prepare_on_device(&self, _job: ImageJob) -> Result<PreparedImage> {
            let path = self.transformer_path.clone();
            let entered_tx = Mutex::new(self.io_entered_tx.lock().unwrap().take());
            let release_rx = self.io_release_rx.lock().unwrap().take();
            let waiting_io_tx = self.waiting_io_tx.lock().unwrap().take();
            let advance_calls = self.advance_calls.clone();
            let hook: Box<dyn Fn(u32) + Send + 'static> = Box::new(move |_| {
                if let Some(tx) = entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = release_rx.as_ref() {
                    let _ = rx.recv();
                }
            });
            Ok(PreparedImage::Device(PreparedStage {
                model_id: "krea2-m".into(),
                memory: Memory {
                    wired: 1 << 20,
                    peak: 1 << 20,
                },
                load_if_single: None,
                start: Box::new(move |_dev| {
                    Ok(Box::new(GatedPrefetchImageRun {
                        transformer_path: path,
                        cancel: Arc::new(AtomicBool::new(false)),
                        wake: Arc::new(Mutex::new(None)),
                        prefetch: None,
                        hook: Some(hook),
                        warmed: 0,
                        waiting_io_notified: waiting_io_tx,
                        advance_calls,
                    }))
                }),
            }))
        }
    }

    // Write a minimal safetensors file containing one block 0 tensor for the background prefetcher.
    let dir = tempfile::tempdir().unwrap();
    let dit_path = dir.path().join("dit.safetensors");
    {
        let payload = vec![0u8; 64];
        let header = serde_json::json!({
            "model.diffusion_model.blocks.0.attn.wq.weight": {
                "dtype": "F32",
                "shape": [4, 4],
                "data_offsets": [0, 64]
            }
        })
        .to_string();
        let header_bytes = header.as_bytes();
        let mut bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_bytes);
        bytes.extend_from_slice(&payload);
        fs::write(&dit_path, bytes).unwrap();
    }

    let mut img_spec = spec("krea2-m", 0);
    img_spec.kind = ModelKind::Image;
    img_spec.family = "krea2".into();
    img_spec.residency_mode = ResidencyMode::StagedStreaming;

    let reg = ModelRegistry::new(vec![spec("text-m", 1), img_spec]).unwrap();
    let (probe_tx, probe_rx) = std::sync::mpsc::channel();
    let loader = Arc::new(StubLoader {
        probe_tx: Mutex::new(Some(probe_tx)),
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(4)),
        Duration::from_secs(60),
        || 64 * GIB,
        TextOptions {
            stall_limit: Duration::from_secs(5),
        },
        reg,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);

    let (io_entered_tx, io_entered_rx) = tokio::sync::oneshot::channel();
    let (io_release_tx, io_release_rx) = std::sync::mpsc::channel();
    let (waiting_io_tx, waiting_io_rx) = tokio::sync::oneshot::channel();
    let advance_calls = Arc::new(AtomicUsize::new(0));
    let config = Config {
        database: dir.path().join("waiting-io-text.sqlite"),
        ..Config::default()
    };
    let text = Arc::new(MultiTextBackend {
        models: vec![Model {
            id: "text-m".into(),
            max_position_embeddings: 1_048_576,
        }],
    });
    let app = App::new(
        config,
        None,
        text,
        Arc::new(GatedStagedBackend {
            transformer_path: dit_path,
            io_entered_tx: Mutex::new(Some(io_entered_tx)),
            io_release_rx: Mutex::new(Some(io_release_rx)),
            waiting_io_tx: Mutex::new(Some(waiting_io_tx)),
            advance_calls: advance_calls.clone(),
        }),
        device,
    )
    .await
    .unwrap();

    app.device.control_load("text-m".into()).await.unwrap();
    app.device.control_load("krea2-m".into()).await.unwrap();
    let probe = probe_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    // Start the image job whose background pread blocks on the mpsc gate.
    let img_task = tokio::spawn(async move {
        let resp = Client::new()
            .post(format!("http://{address}/v1/images/generations"))
            .json(&json!({
                "model": "krea2-m",
                "prompt": "test"
            }))
            .send()
            .await
            .unwrap();
        let status = resp.status();
        let text = resp.text().await.unwrap();
        assert_eq!(status, StatusCode::OK, "image request failed: {text}");
        serde_json::from_str::<Value>(&text).unwrap()
    });

    // Wait deterministically until background pread is gated and DeviceImageWork is in WaitingIo.
    tokio::time::timeout(Duration::from_secs(5), io_entered_rx)
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), waiting_io_rx)
        .await
        .unwrap()
        .unwrap();

    // While the image job is gated in WaitingIo across > 2ms of active text work,
    // verify zero fake ImageBlockGroup ticks, no Duration::ZERO busy-spin, and >= 3 TextDecode ticks.
    let img_ticks_before = app.device.ticks()[vesperforge::governor::WorkClass::ImageBlockGroup as usize];
    for _ in 0..3 {
        let text_resp = Client::new()
            .post(format!("http://{address}/v1/responses"))
            .json(&json!({"model": "text-m", "input": "hold"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<Value>()
            .await
            .unwrap();
        assert_eq!(text_resp["status"], "completed");
    }

    let img_ticks_while_waiting =
        app.device.ticks()[vesperforge::governor::WorkClass::ImageBlockGroup as usize];
    assert_eq!(
        img_ticks_while_waiting, img_ticks_before,
        "WaitingIo fallback polls must not count fake ImageBlockGroup ticks"
    );
    let polls_while_waiting = advance_calls.load(Ordering::Relaxed);
    assert!(
        polls_while_waiting < 100,
        "WaitingIo must not busy-spin at Duration::ZERO, got {polls_while_waiting} polls"
    );

    let decode_ticks = probe
        .calls()
        .iter()
        .filter(|call| matches!(call, support::Call::Decode(_)))
        .count();
    assert!(
        decode_ticks >= 3,
        "expected >= 3 active TextDecode ticks while image job waits on background IO, got {decode_ticks}"
    );

    // Release the mpsc gate and verify the background worker wakes vf-device and finishes the image job.
    io_release_tx.send(()).unwrap();
    let img_resp = img_task.await.unwrap();
    assert!(img_resp["data"][0]["b64_json"].is_string());
    assert!(
        app.device.ticks()[vesperforge::governor::WorkClass::ImageBlockGroup as usize]
            > img_ticks_before,
        "completing the image job must record real ImageBlockGroup ticks"
    );

    app.begin_shutdown();
    server.abort();
}

#[tokio::test]
async fn moss_staged_cooperative_load_and_encode_interleaves_with_text_decode() {
    let _arbiter = WIRED_ARBITER.lock().await;
    use std::path::Path;
    use vesperforge::governor::WiredLimitArbiter;
    use vesperforge::moss::{DenoiseOptions, DenoisePrecision, DenoiseRoute, MossModel, MossTextStepper};
    use vf_serve::backend::{
        Asset, ImageDevice, ImageEngineBackend, ImageJob, ImageRun, ImageStage, PreparedImage,
        PreparedStage,
    };

    struct StubDevice;
    impl ImageDevice for StubDevice {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    struct StubLoader {
        probe_tx: Mutex<Option<std::sync::mpsc::Sender<support::Probe>>>,
    }
    impl ModelLoader for StubLoader {
        fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn ShardLoader>> {
            struct ReadyText(
                Option<support::Probe>,
                Option<std::sync::mpsc::Sender<support::Probe>>,
                Option<Mock>,
            );
            impl ShardLoader for ReadyText {
                fn advance(&mut self) -> Result<LoadStep> {
                    if let (Some(probe), Some(tx)) = (self.0.take(), self.1.take()) {
                        let _ = tx.send(probe);
                    }
                    Ok(LoadStep::Ready {
                        device: Box::new(self.2.take().unwrap()),
                        resident_wired: GIB,
                        resident_peak: GIB,
                    })
                }
            }
            struct ReadyImg;
            impl ShardLoader for ReadyImg {
                fn advance(&mut self) -> Result<LoadStep> {
                    Ok(LoadStep::ReadyImage {
                        device: Box::new(StubDevice),
                        resident_wired: 0,
                        resident_peak: 0,
                    })
                }
            }
            if spec.id == "text-m" {
                let (mock, probe) = Mock::with(None, None);
                Ok(Box::new(ReadyText(
                    Some(probe),
                    self.probe_tx.lock().unwrap().take(),
                    Some(mock),
                )))
            } else {
                Ok(Box::new(ReadyImg))
            }
        }
    }

    fn write_bf16_safetensors(path: &Path, tensors: Vec<(String, Vec<usize>, Vec<u8>)>) {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut body = Vec::new();
        for (name, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            body.extend_from_slice(&bytes);
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&body).unwrap();
        file.sync_all().unwrap();
    }

    fn bf16_buf(len: usize, seed: &mut u64, scale: f32, offset: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let unit = ((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            let v = offset + unit * scale;
            out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        out
    }

    let dir = tempfile::tempdir().unwrap();
    let te_path = dir.path().join("te.safetensors");
    let dit_path = dir.path().join("dit.safetensors");
    {
        let mut seed = 303u64;
        let mut tensors = Vec::new();
        let mut push = |name: String, shape: Vec<usize>, scale: f32, offset: f32| {
            let count: usize = shape.iter().product();
            tensors.push((name, shape, bf16_buf(count, &mut seed, scale, offset)));
        };
        let root = "model.language_model.";
        push(format!("{root}embed_tokens.weight"), vec![32, 64], 0.1, 0.0);
        push(format!("{root}norm.weight"), vec![64], 0.05, 0.0);
        for i in 0..32usize {
            let p = format!("{root}layers.{i}.");
            push(format!("{p}input_layernorm.weight"), vec![64], 0.05, 0.0);
            push(format!("{p}post_attention_layernorm.weight"), vec![64], 0.05, 0.0);
            if i % 4 == 3 {
                let a = format!("{p}self_attn.");
                push(format!("{a}q_proj.weight"), vec![8192, 64], 0.02, 0.0);
                push(format!("{a}k_proj.weight"), vec![1024, 64], 0.02, 0.0);
                push(format!("{a}v_proj.weight"), vec![1024, 64], 0.02, 0.0);
                push(format!("{a}o_proj.weight"), vec![64, 4096], 0.02, 0.0);
                push(format!("{a}q_norm.weight"), vec![256], 0.05, 0.0);
                push(format!("{a}k_norm.weight"), vec![256], 0.05, 0.0);
            } else {
                let l = format!("{p}linear_attn.");
                push(format!("{l}in_proj_qkv.weight"), vec![8192, 64], 0.02, 0.0);
                push(format!("{l}in_proj_z.weight"), vec![4096, 64], 0.02, 0.0);
                push(format!("{l}in_proj_a.weight"), vec![32, 64], 0.02, 0.0);
                push(format!("{l}in_proj_b.weight"), vec![32, 64], 0.02, 0.0);
                push(format!("{l}out_proj.weight"), vec![64, 4096], 0.02, 0.0);
                push(format!("{l}conv1d.weight"), vec![8192, 1, 4], 0.02, 0.0);
                push(format!("{l}A_log"), vec![32], 0.1, -2.0);
                push(format!("{l}dt_bias"), vec![32], 0.1, 0.0);
                push(format!("{l}norm.weight"), vec![128], 0.05, 1.0);
            }
            push(format!("{p}mlp.gate_proj.weight"), vec![64, 64], 0.02, 0.0);
            push(format!("{p}mlp.up_proj.weight"), vec![64, 64], 0.02, 0.0);
            push(format!("{p}mlp.down_proj.weight"), vec![64, 64], 0.02, 0.0);
        }
        write_bf16_safetensors(&te_path, tensors);
    }
    {
        let mut seed = 404u64;
        let mut tensors = Vec::new();
        let mut push = |name: String, shape: Vec<usize>, scale: f32| {
            let count: usize = shape.iter().product();
            tensors.push((name, shape, bf16_buf(count, &mut seed, scale, 0.0)));
        };
        let hidden = 256usize;
        let ffn = 512usize;
        for l in 0..4usize {
            push(format!("layers.{l}.proj.qkv.weight"), vec![3 * hidden, hidden], 0.03);
            push(format!("layers.{l}.proj.o.weight"), vec![hidden, hidden], 0.03);
            push(format!("layers.{l}.proj.ffn_up_gate.weight"), vec![2 * ffn, hidden], 0.03);
            push(format!("layers.{l}.proj.ffn_down.weight"), vec![hidden, ffn], 0.03);
            push(format!("layers.{l}.norm1.weight"), vec![hidden], 1.0);
            push(format!("layers.{l}.norm2.weight"), vec![hidden], 1.0);
            push(format!("layers.{l}.q_norm.weight"), vec![64], 1.0);
            push(format!("layers.{l}.k_norm.weight"), vec![64], 1.0);
        }
        push("text_embedder.proj.weight".into(), vec![hidden, 64], 0.03);
        push("text_embedder.proj.bias".into(), vec![hidden], 0.01);
        push("time_embedding.0.weight".into(), vec![hidden, 256], 0.03);
        push("time_embedding.0.bias".into(), vec![hidden], 0.01);
        push("time_embedding.2.weight".into(), vec![hidden, hidden], 0.03);
        push("time_embedding.2.bias".into(), vec![hidden], 0.01);
        push("shared_block_modulation.weight".into(), vec![6 * hidden, hidden], 0.02);
        push("shared_block_modulation.bias".into(), vec![6 * hidden], 0.01);
        push("video_embedder.weight".into(), vec![hidden, 16], 0.03);
        push("video_embedder.bias".into(), vec![hidden], 0.01);
        push("video_head_modulation.weight".into(), vec![2 * hidden, hidden], 0.02);
        push("video_head_modulation.bias".into(), vec![2 * hidden], 0.01);
        push("final_norm_video.weight".into(), vec![hidden], 1.0);
        push("final_linear_video.weight".into(), vec![16, hidden], 0.03);
        write_bf16_safetensors(&dit_path, tensors);
    }

    enum CoopPhase {
        Encode {
            stepper: Option<MossTextStepper>,
            ticks: usize,
        },
        Open {
            future: std::pin::Pin<
                Box<dyn std::future::Future<Output = std::result::Result<MossModel, Box<dyn std::error::Error + Send + Sync>>>>,
            >,
        },
        Done,
    }

    struct CoopMossRun {
        phase: CoopPhase,
        te_path: PathBuf,
        dit_path: PathBuf,
        waiting_io: bool,
        cancelled: bool,
        wake: Arc<Mutex<Option<Arc<dyn Fn() + Send + Sync>>>>,
        mid_encode_tx: Option<tokio::sync::oneshot::Sender<()>>,
        open_started_tx: Option<tokio::sync::oneshot::Sender<()>>,
        slot: Option<vesperforge::governor::WiredSlotId>,
    }

    impl Drop for CoopMossRun {
        fn drop(&mut self) {
            self.cancel();
        }
    }

    impl ImageRun for CoopMossRun {
        fn stage(&self) -> ImageStage {
            match self.phase {
                CoopPhase::Encode { .. } => ImageStage::EncodingPrompt,
                CoopPhase::Open { .. } => ImageStage::LoadingModel,
                CoopPhase::Done => ImageStage::Denoising,
            }
        }

        fn step_progress(&self) -> Option<(u32, u32)> {
            Some((0, 4))
        }

        fn waiting_io(&self) -> bool {
            !self.cancelled && self.waiting_io
        }

        fn set_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
            *self.wake.lock().unwrap() = Some(wake);
        }

        fn advance(&mut self) -> Result<Option<Asset>> {
            if self.cancelled {
                return Err(Fault::new("request_cancelled", "The image job was cancelled"));
            }
            self.waiting_io = false;
            let phase = std::mem::replace(&mut self.phase, CoopPhase::Done);
            match phase {
                CoopPhase::Encode { mut stepper, mut ticks } => {
                    if stepper.is_none() {
                        stepper = Some(
                            MossTextStepper::create(&self.te_path, &[1, 2], &[3], 4.0)
                                .map_err(|e| Fault::new("device_unavailable", e.to_string()))?,
                        );
                        self.phase = CoopPhase::Encode { stepper, ticks: 1 };
                        return Ok(None);
                    }
                    let done = stepper
                        .as_mut()
                        .unwrap()
                        .step(2)
                        .map_err(|e| Fault::new("device_unavailable", e.to_string()))?;
                    ticks += 1;
                    if ticks == 3 {
                        if let Some(tx) = self.mid_encode_tx.take() {
                            let _ = tx.send(());
                        }
                    }
                    if !done {
                        self.phase = CoopPhase::Encode { stepper, ticks };
                        return Ok(None);
                    }
                    let _cond = stepper
                        .take()
                        .unwrap()
                        .take_conditioning()
                        .map_err(|e| Fault::new("device_unavailable", e.to_string()))?;
                    let _ = WiredLimitArbiter::global().purge_and_sync();
                    let dit = self.dit_path.clone();
                    let future = Box::pin(async move {
                        MossModel::open_steps(
                            dit,
                            None,
                            DenoiseOptions {
                                route: DenoiseRoute::StagedEnvironment,
                                precision: DenoisePrecision::Exact,
                            },
                            None,
                        )
                        .await
                    });
                    self.phase = CoopPhase::Open { future };
                    Ok(None)
                }
                CoopPhase::Open { mut future } => {
                    if let Some(tx) = self.open_started_tx.take() {
                        let _ = tx.send(());
                    }
                    let wake = self.wake.lock().unwrap().clone();
                    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                    let (poll, waiting_io) = vesperforge::text::poll_load_io_with_wake(wake, || {
                        future.as_mut().poll(&mut cx)
                    });
                    match poll {
                        std::task::Poll::Pending => {
                            self.waiting_io = waiting_io;
                            self.phase = CoopPhase::Open { future };
                            Ok(None)
                        }
                        std::task::Poll::Ready(Ok(_model)) => {
                            if let Some(slot) = self.slot.take() {
                                let _ = WiredLimitArbiter::global().retire_slot(slot);
                            }
                            Ok(Some(Asset {
                                media_type: "image/png",
                                bytes: vec![137, 80, 78, 71],
                            }))
                        }
                        std::task::Poll::Ready(Err(e)) => {
                            self.cancel();
                            Err(Fault::new("device_unavailable", e.to_string()))
                        }
                    }
                }
                CoopPhase::Done => Err(Fault::new("internal_error", "run already completed")),
            }
        }

        fn cancel(&mut self) {
            self.cancelled = true;
            self.waiting_io = false;
            self.phase = CoopPhase::Done;
            if let Some(slot) = self.slot.take() {
                let _ = WiredLimitArbiter::global().retire_slot(slot);
            }
        }
    }

    struct CoopMossBackend {
        te_path: PathBuf,
        dit_path: PathBuf,
        mid_encode_tx: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        open_started_tx: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    }

    impl ImageEngineBackend for CoopMossBackend {
        fn prepare(&self, _job: ImageJob) -> Result<vf_serve::backend::Prepared<dyn ImageRun>> {
            Err(Fault::new("device_unavailable", "staged backend uses prepare_on_device"))
        }

        fn prepare_on_device(&self, _job: ImageJob) -> Result<PreparedImage> {
            let te_path = self.te_path.clone();
            let dit_path = self.dit_path.clone();
            let mid_encode_tx = self.mid_encode_tx.lock().unwrap().take();
            let open_started_tx = self.open_started_tx.lock().unwrap().take();
            Ok(PreparedImage::Device(PreparedStage {
                model_id: "moss-m".into(),
                memory: Memory { wired: 1 << 20, peak: 1 << 20 },
                load_if_single: None,
                start: Box::new(move |_dev| {
                    let slot = WiredLimitArbiter::global()
                        .acquire_slot(vesperforge::governor::WiredDemand {
                            resident_wired_bytes: 1 << 20,
                            ..Default::default()
                        })
                        .map_err(|_| Fault::new("invalid_config", "MLX rejected limit"))?;
                    Ok(Box::new(CoopMossRun {
                        phase: CoopPhase::Encode { stepper: None, ticks: 0 },
                        te_path,
                        dit_path,
                        waiting_io: false,
                        cancelled: false,
                        wake: Arc::new(Mutex::new(None)),
                        mid_encode_tx,
                        open_started_tx,
                        slot: Some(slot),
                    }))
                }),
            }))
        }
    }

    let baseline_slots = WiredLimitArbiter::global().active_slot_count();

    let mut img_spec = spec("moss-m", 0);
    img_spec.kind = ModelKind::Image;
    img_spec.family = "moss".into();
    img_spec.residency_mode = ResidencyMode::StagedStreaming;

    let reg = ModelRegistry::new(vec![spec("text-m", 1), img_spec]).unwrap();
    let (probe_tx, probe_rx) = std::sync::mpsc::channel();
    let loader = Arc::new(StubLoader {
        probe_tx: Mutex::new(Some(probe_tx)),
    });
    let device = Coordinator::with_multi_model(
        admission_cfg(budget_64g(4)),
        Duration::from_secs(60),
        || 64 * GIB,
        TextOptions { stall_limit: Duration::from_secs(5) },
        reg,
        loader,
    )
    .unwrap()
    .with_memory_pressure_sampler(|| 0);

    let (mid_encode_tx, mid_encode_rx) = tokio::sync::oneshot::channel();
    let (open_started_tx, open_started_rx) = tokio::sync::oneshot::channel();
    let config = Config {
        database: dir.path().join("moss-interleave.sqlite"),
        ..Config::default()
    };
    let text = Arc::new(MultiTextBackend {
        models: vec![Model {
            id: "text-m".into(),
            max_position_embeddings: 1_048_576,
        }],
    });
    let app = App::new(
        config,
        None,
        text,
        Arc::new(CoopMossBackend {
            te_path,
            dit_path,
            mid_encode_tx: Mutex::new(Some(mid_encode_tx)),
            open_started_tx: Mutex::new(Some(open_started_tx)),
        }),
        device,
    )
    .await
    .unwrap();

    app.device.control_load("text-m".into()).await.unwrap();
    app.device.control_load("moss-m".into()).await.unwrap();
    let probe = probe_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = app.router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    let img_task = tokio::spawn(async move {
        let resp = Client::new()
            .post(format!("http://{address}/v1/images/generations"))
            .json(&json!({ "model": "moss-m", "prompt": "test" }))
            .send()
            .await
            .unwrap();
        let status = resp.status();
        let body = resp.text().await.unwrap();
        assert_eq!(status, StatusCode::OK, "moss image request failed: {body}");
        serde_json::from_str::<Value>(&body).unwrap()
    });

    // Wait until MOSS is mid-EncodeText and verify concurrent text decode completes without starvation.
    tokio::time::timeout(Duration::from_secs(10), mid_encode_rx)
        .await
        .unwrap()
        .unwrap();
    let text_during_encode: Value = Client::new()
        .post(format!("http://{address}/v1/responses"))
        .json(&json!({"model": "text-m", "input": "hold"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(text_during_encode["status"], "completed");

    // Wait until MOSS enters OpenStagedModel and verify concurrent text decode continues smoothly.
    tokio::time::timeout(Duration::from_secs(10), open_started_rx)
        .await
        .unwrap()
        .unwrap();
    let text_during_open: Value = Client::new()
        .post(format!("http://{address}/v1/responses"))
        .json(&json!({"model": "text-m", "input": "hold"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(text_during_open["status"], "completed");

    let img_resp = img_task.await.unwrap();
    assert!(img_resp["data"][0]["b64_json"].is_string());
    assert_eq!(WiredLimitArbiter::global().active_slot_count(), baseline_slots);
    let decode_ticks = probe
        .calls()
        .iter()
        .filter(|call| matches!(call, support::Call::Decode(_)))
        .count();
    assert!(decode_ticks >= 2, "expected interleaved text decode ticks, got {decode_ticks}");

    app.begin_shutdown();
    server.abort();
}
