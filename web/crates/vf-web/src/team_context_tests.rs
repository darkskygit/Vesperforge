use serde_json::json;

use super::*;

#[test]
fn member_activity_updates_context_metrics_and_prefill_uses_max_pp_total() {
    let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
    let snap: TeamSnapshot = serde_json::from_value(json!({
        "team": 9,
        "lead": "lead",
        "last_seq": 1,
        "wave_started_ms": 1_000,
        "members": [{
            "session": "lead",
            "name": "Lead",
            "lead": true,
            "status": "active",
            "context_used": 12_000,
            "context_window": 200_000,
            "run": {"id": 1, "epoch": 1, "status": "running"}
        }]
    }))
    .unwrap();
    app.load_team_snapshot(snap);

    // Real-time MemberActivity updates context_used, cache_read_tokens, prompt_tokens and last_turn_speed.
    let ev: TeamEvent = serde_json::from_value(json!({
        "seq": 2,
        "kind": "member_pulse",
        "subject": {
            "session_uid": "lead",
            "member": "lead",
            "activity": {"kind": "thinking", "summary": "", "started_ms": 1_000},
            "diff_stats": {"files": 0, "added": 0, "removed": 0},
            "context_used": 18_000,
            "cache_read_tokens": 12_000,
            "prompt_tokens": 18_000,
            "last_turn_speed": {
                "prefill_tokens": 6_000,
                "prefill_ms": 500,
                "decode_tokens": 100,
                "decode_ms": 1_000
            },
            "telemetry": {
                "stage": "prefilling",
                "pp_completed": 24_500,
                "pp_total": 25_000,
                "pp_tok_s": 14_200.0
            }
        }
    }))
    .unwrap();
    app.ingest_team_event(ev);

    let pop = crate::deck_vm::build_member_context_popover(&app, "lead").expect("member popover");
    // Prefilling pp_total (25_000) > context_used (18_000) => displays 25_000 with zero lag.
    assert_eq!(pop.used, Some(25_000));
    assert!(pop.speed.last_turn.is_some());
    assert!(matches!(
        pop.cache,
        Some(crate::deck_popovers::CacheLine::Hit { tokens: 12_000, .. })
    ));

    // When decoding starts (no longer prefilling), falls back to member.context_used (18_000).
    let ev2: TeamEvent = serde_json::from_value(json!({
        "seq": 3,
        "kind": "member_pulse",
        "subject": {
            "session_uid": "lead",
            "member": "lead",
            "activity": {"kind": "writing", "summary": "", "started_ms": 2_000},
            "diff_stats": {"files": 0, "added": 0, "removed": 0},
            "telemetry": {
                "stage": "decoding",
                "tg_tok_s": 88.4
            }
        }
    }))
    .unwrap();
    app.ingest_team_event(ev2);
    let pop2 = crate::deck_vm::build_member_context_popover(&app, "lead").expect("member popover");
    assert_eq!(pop2.used, Some(18_000));
}

#[test]
fn sample_telemetry_does_not_repeat_frozen_rate_into_flatline() {
    let snap: TeamSnapshot = serde_json::from_value(json!({
        "team": 10,
        "lead": "lead",
        "last_seq": 1,
        "wave_started_ms": 1_000,
        "members": [{
            "session": "lead",
            "name": "Lead",
            "lead": true,
            "status": "active",
            "run": {"id": 1, "epoch": 1, "status": "running"}
        }]
    }))
    .unwrap();
    let mut team = TeamState::new(snap);
    let pulse: TeamEvent = serde_json::from_value(json!({
        "seq": 2,
        "kind": "member_pulse",
        "subject": {
            "session_uid": "lead",
            "member": "lead",
            "activity": {"kind": "writing", "summary": "", "started_ms": 1_000},
            "diff_stats": {"files": 0, "added": 0, "removed": 0},
            "telemetry": {"stage": "decoding", "tg_tok_s": 64.0}
        }
    }))
    .unwrap();
    team.apply_event(pulse);
    team.sample_telemetry(1_000);
    assert_eq!(team.member_sparkline("lead"), vec![64.0]);
    assert_eq!(team.live_telemetry_summary().decode_sparkline, vec![64.0]);

    // Subsequent ticks with no new pulse must NOT push duplicate 64.0 samples.
    for dt in [250_u64, 500, 750, 1_000, 1_250, 1_500] {
        team.sample_telemetry(1_000 + dt);
    }
    assert_eq!(team.member_sparkline("lead"), vec![64.0]);
    assert_eq!(team.live_telemetry_summary().decode_sparkline, vec![64.0]);

    // Past 1500ms without fresh progress, stale decode rate expires to None.
    team.sample_telemetry(2_501);
    assert_eq!(team.live_telemetry_summary().decode_tok_s, None);
    assert!(team.live_telemetry_summary().decode_sparkline.is_empty());
}
