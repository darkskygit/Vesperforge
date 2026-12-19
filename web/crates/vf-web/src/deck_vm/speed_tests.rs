use serde_json::json;
use vf_gpui::scene::{DrawCommand, FontWeight, SceneBuilder};
use vf_gpui::theme::ThemeMode;
use vf_harness_proto::events::{ServerEvent, ServerEventEnvelope};
use vf_harness_proto::session::SpeedTotals;
use vf_harness_proto::team::TeamEvent;

use crate::app::VfWebApp;
use crate::tokens::RectExt;
use crate::app::team::TeamState;
use crate::deck_popovers::{ContextPopover, SpeedSection, render_context_popover, speed_cells, speed_columns_fit};

/// Characters times a fixed advance, so widths are exact in assertions.
struct Widths;

impl vf_gpui::text::TextMeasurer for Widths {
    fn measure_width(&self, text: &str, size: f32, _: bool, _: FontWeight) -> f32 {
        text.chars().count() as f32 * size * 0.55
    }
}

const EARLIER: SpeedTotals = SpeedTotals { prefill_tokens: 40_000, prefill_ms: 10_000, decode_tokens: 3_000, decode_ms: 60_000 };
const SHORT: SpeedTotals = SpeedTotals { prefill_tokens: 200, prefill_ms: 1_000, decode_tokens: 50, decode_ms: 500 };
const LAST: SpeedTotals = SpeedTotals { prefill_tokens: 6_100, prefill_ms: 2_900, decode_tokens: 412, decode_ms: 8_100 };

fn total() -> SpeedTotals {
    let mut sum = EARLIER;
    sum += SHORT;
    sum += LAST;
    sum
}

/// Two finished turns whose summaries carry speed sums, loaded through the snapshot path.
fn two_turn_app() -> VfWebApp {
    let summary = |turn: i64, tip: i64, speed: SpeedTotals| json!({
        "turn_node_id": turn, "tip_node_id": tip, "prompt_tokens": 100, "uncached_in": 100,
        "tokens_out": speed.decode_tokens, "cache_read": 0, "cache_write": 0,
        "prefill_tok_s": speed.prefill_tok_s(), "decode_tok_s": speed.decode_tok_s(), "speed": speed,
        "duration_ms": 9_000, "tool_count": 0,
    });
    let node = |id: i64, parent: Option<i64>, kind: &str, body: &str| json!({
        "id": id, "session_uid": "speed", "parent_id": parent, "kind": kind, "body": body, "created_ms": id,
    });
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.load_path_snapshot(serde_json::from_value(json!({
        "addr": {"session": "speed", "branch": "main"}, "rev": 1, "head": 4,
        "branches": [{"session_uid": "speed", "id": "main", "name": "main", "rev": 1, "updated_ms": 0}],
        "nodes": [node(1, None, "user", "First."), node(2, Some(1), "assistant", "One."),
            node(3, Some(2), "user", "Second."), node(4, Some(3), "assistant", "Two.")],
        "context": {"model": "fixture", "window": 262_144, "used": 19_000},
        "turn_summaries": [summary(1, 2, SHORT), summary(3, 4, LAST)],
        "session_speed": total(),
    })).unwrap_or_else(|err| panic!("fixture snapshot: {err}")));
    app
}

fn usage(seq: u64, branch: &str, speed: Option<SpeedTotals>) -> ServerEventEnvelope {
    ServerEventEnvelope {
        seq,
        event: ServerEvent::UsageUpdated {
            session_uid: "speed".to_owned(),
            branch_id: branch.to_owned(),
            used: 19_000,
            size: None,
            input_tokens: Some(1_000),
            output_tokens: Some(10),
            cache_read_tokens: None,
            cache_write_tokens: None,
            prefill_tokens: None,
            prefill_ms: None,
            prefill_tok_s: None,
            decode_ms: None,
            decode_tok_s: None,
            session_speed: speed,
        },
    }
}

#[test]
fn speed_columns_read_the_session_sums_and_the_last_turn_receipt() {
    let mut app = two_turn_app();
    let speed = crate::deck_vm::build_context_popover(&app, 0.07, false).speed;
    assert_eq!(speed, SpeedSection { session: Some(total()), last_turn: Some(LAST) });

    // `Last turn` shows the figures of the receipt under the latest turn, letter for letter.
    let turns = crate::bridge::build_stream_turns(&app.state, 0);
    let receipt = turns.last().and_then(|turn| turn.receipt.clone()).expect("receipt");
    let [prefill, decode, tokens] = speed_cells(speed.last_turn);
    let items = receipt.items(false);
    assert!(items.contains(&format!("prefill {prefill}")), "{items:?} {prefill}");
    assert!(items.contains(&format!("decode {decode}")), "{items:?} {decode}");
    assert_eq!((prefill.as_str(), decode.as_str(), tokens.as_str()), ("2.1k tok/s", "50.9 tok/s", "6.1k / 412"));

    // `Last turn` follows the active path: a rewind to the first turn shows its sums, and an
    // empty path shows none. The session sums keep every call.
    let moved = |head: Option<i64>, rev: u64| ServerEventEnvelope {
        seq: 0,
        event: ServerEvent::BranchMoved { session_uid: "speed".to_owned(), branch_id: "main".to_owned(), head_node_id: head, rev },
    };
    let mut rewound = two_turn_app();
    rewound.ingest_server_event(moved(Some(2), 2));
    assert_eq!(crate::deck_vm::speed_section(&rewound), SpeedSection { session: Some(total()), last_turn: Some(SHORT) });
    rewound.ingest_server_event(moved(None, 3));
    assert_eq!(crate::deck_vm::speed_section(&rewound), SpeedSection { session: Some(total()), last_turn: None });

    // `Session` weighs by tokens: the long earlier call outweighs the short turn.
    let [prefill, decode, tokens] = speed_cells(speed.session);
    assert_eq!((prefill.as_str(), decode.as_str(), tokens.as_str()), ("3.3k tok/s", "50.5 tok/s", "46k / 3.5k"));

    // A usage event moves the session sums, on any branch of the session. Without sums it
    // keeps the last ones.
    let mut later = total();
    later += SHORT;
    app.ingest_server_event(usage(100, "side", Some(later)));
    assert_eq!(app.state.session_speed, Some(later));
    app.ingest_server_event(usage(101, "main", None));
    assert_eq!(app.state.session_speed, Some(later));

    // A new session without model calls shows a dash in every cell.
    let fresh = VfWebApp::new(ThemeMode::Light, false);
    let empty = crate::deck_vm::build_context_popover(&fresh, 0.0, false).speed;
    assert_eq!(empty, SpeedSection::default());
    assert_eq!(speed_cells(empty.session), ["\u{2013}", "\u{2013}", "\u{2013}"].map(str::to_owned));
    let half = SpeedTotals { decode_tokens: 9, decode_ms: 100, ..SpeedTotals::default() };
    assert_eq!(speed_cells(Some(half)), ["\u{2013}", "90.0 tok/s", "\u{2013} / 9"].map(str::to_owned));
}

#[test]
fn a_team_session_column_adds_every_member_and_pulses_move_it() {
    let member = |session: &str, lead: bool, status: &str, speed: Option<SpeedTotals>| json!({
        "session": session, "name": session, "lead": lead, "status": status, "speed": speed,
    });
    let mut app = two_turn_app();
    app.load_team_snapshot(serde_json::from_value(json!({
        "team": 1, "lead": "lead", "members": [
            member("lead", true, "active", Some(EARLIER)),
            member("w1", false, "active", Some(SHORT)),
            member("w2", false, "exited", Some(LAST)),
            member("w3", false, "active", None),
        ],
    })).unwrap_or_else(|err| panic!("team: {err}")));
    let team_total = crate::deck_vm::speed_section(&app).session;
    assert_eq!(team_total, Some(total()));

    let mut team = app.team.clone().expect("team");
    let pulse = |team: &mut TeamState, speed: Option<SpeedTotals>| {
        team.apply_event(serde_json::from_value::<TeamEvent>(json!({"seq": 0, "kind": "member_pulse", "subject": {
            "session_uid": "w1", "member": "w1", "diff_stats": {"files": 0, "added": 0, "removed": 0},
            "activity": null, "speed": speed}})).unwrap_or_else(|err| panic!("{err}")));
    };
    pulse(&mut team, Some(LAST));
    assert_eq!(team.snapshot.members[1].speed, Some(LAST));
    pulse(&mut team, None);
    assert_eq!(team.snapshot.members[1].speed, Some(LAST), "a pulse without sums keeps the last ones");
    app.team = Some(team);
    let mut expected = EARLIER;
    expected += LAST;
    expected += LAST;
    assert_eq!(crate::deck_vm::speed_section(&app).session, Some(expected));
}

/// The texts of `scene` as `(text, x, right edge)`.
fn texts(scene: &vf_gpui::scene::SceneFrame, measure: &Widths) -> Vec<(String, f32, f32)> {
    use vf_gpui::text::TextMeasurer;
    scene.commands.iter().chain(&scene.overlay).filter_map(|command| match command {
        DrawCommand::Text { text, x, size, mono, .. } => {
            Some((text.clone(), *x, *x + measure.measure_width(text, *size, *mono, FontWeight::Regular)))
        }
        _ => None,
    }).collect()
}

#[test]
fn the_speed_group_draws_right_aligned_neutral_columns_under_a_hairline() {
    let pal = crate::tokens::Palette2026::light();
    let section = SpeedSection { session: Some(total()), last_turn: Some(LAST) };
    for (window, cache) in [(Some(262_144), Some(crate::deck_popovers::CacheLine::Hit { percent: 94, tokens: 18_000 })), (Some(262_144), None), (None, None)] {
        let pop = ContextPopover { window, cache, used: Some(19_000), fraction: 0.07, speed: section, ..Default::default() };
        let mut scene = SceneBuilder::new(390.0, 844.0, 1.0);
        let mut plates = crate::ui::surface::Plates::default();
        render_context_popover(&mut scene, &pal, &Widths, vf_gpui::layout::Rect::new(16.0, 780.0, 50.0, 28.0), &pop, &mut plates);
        let scene = scene.finish();
        let texts = texts(&scene, &Widths);
        let find = |label: &str| texts.iter().find(|(text, ..)| text == label).unwrap_or_else(|| panic!("{label} in {texts:?}"));
        let session = speed_cells(section.session);
        let last = speed_cells(section.last_turn);
        // Each column's figures share its header's right edge, and every row keeps its label.
        let (session_right, last_right) = (find("Session").2, find("Last turn").2);
        for row in 0..3 {
            assert!((find(&session[row]).2 - session_right).abs() < 0.01, "{window:?} {}", session[row]);
            assert!((find(&last[row]).2 - last_right).abs() < 0.01, "{window:?} {}", last[row]);
        }
        assert!(session_right < find("Last turn").1);
        for label in ["Speed", "Prefill", "Decode", "Tokens"] {
            assert!(find(label).2 < find(&session[0]).1, "{label}");
        }
        assert!(!texts.iter().any(|(text, ..)| text.contains('\u{b7}')), "no middle dots");
        // The group sits inside the popover's height, below everything above it.
        let panel = scene.hit_regions.iter().find(|r| r.action == "composer:usage_popover").expect("panel").rect;
        assert!((panel.h - pop.height()).abs() < 0.01 && pop.height() > 88.0);
        let tokens_row = find("Tokens");
        assert!(scene.commands.iter().chain(&scene.overlay).any(|command| matches!(command, DrawCommand::Text { text, y, .. }
            if text == "Tokens" && *y + 16.0 <= panel.bottom())), "{tokens_row:?}");
        // Figures and labels use the neutral text colors only.
        let neutral = [pal.fg1, pal.fg3].map(|c| c.to_css());
        for command in scene.commands.iter().chain(&scene.overlay) {
            if let DrawCommand::Text { text, color, .. } = command
                && (session.contains(text) || last.contains(text) || ["Speed", "Session", "Last turn", "Prefill", "Decode", "Tokens"].contains(&text.as_str()))
            {
                assert!(neutral.contains(color), "{text} {color}");
            }
        }
    }
    // Columns that do not fit drop `Last turn` first.
    assert!(speed_columns_fit(40.0, 80.0, 80.0, 238.0));
    assert!(!speed_columns_fit(40.0, 80.0, 90.0, 220.0));
}

#[cfg(feature = "visual-fixture")]
#[test]
fn the_context_popover_fixture_shows_both_speed_columns_on_a_phone() {
    for (w, h) in [(1440.0, 900.0), (390.0, 844.0)] {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_demo_state("ctx-popover-full");
        let frame = app.render_frame(w, h, 1.0);
        let texts: Vec<_> = frame.scene.commands.iter().chain(&frame.scene.overlay).filter_map(|c| match c {
            DrawCommand::Text { text, .. } => Some(text.as_str()),
            _ => None,
        }).collect();
        for label in ["Speed", "Session", "Last turn", "Prefill", "Decode", "Tokens"] {
            assert!(texts.contains(&label), "{w}: {label} in {texts:?}");
        }
        let speed = crate::deck_vm::speed_section(&app);
        assert!(speed.session.is_some() && speed.last_turn.is_some() && speed.session != speed.last_turn);
        for cell in speed_cells(speed.last_turn) {
            assert!(texts.contains(&cell.as_str()), "{w}: {cell}");
        }
    }
}
