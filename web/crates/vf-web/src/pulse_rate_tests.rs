use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, FontWeight, SceneBuilder, SceneFrame};
use vf_gpui::text::TextMeasurer;

use super::*;
use crate::tokens::Palette2026;

struct Fixed;
impl TextMeasurer for Fixed {
    fn measure_width(&self, text: &str, size: f32, mono: bool, _: FontWeight) -> f32 {
        text.chars().count() as f32 * size * if mono { 0.6 } else { 0.55 }
    }
}

fn draw_w(pulse: &PulseState, w: f32) -> SceneFrame {
    let mut scene = SceneBuilder::new(w, PULSE_BAR_H, 1.0);
    let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
    render_pulse_bar(
        &mut scene,
        &pal,
        &Fixed,
        pulse,
        Rect::new(0.0, 0.0, w, PULSE_BAR_H),
        1_000,
        Keycaps::new(false),
    );
    scene.finish()
}

fn all_texts(scene: &SceneFrame) -> Vec<String> {
    scene
        .all_commands()
        .filter_map(|cmd| match cmd {
            DrawCommand::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn solo_prefill_keeps_bottom_progress_bar_while_team_live_omits_it() {
    let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
    let has_bottom_bar = |scene: &SceneFrame| {
        scene.all_commands().any(|c| {
            matches!(
                c,
                DrawCommand::FillRect { rect, color, .. }
                    if *color == pal.progress.to_css() && (rect.h - 2.0).abs() < 0.01 && rect.w > 0.0
            )
        })
    };

    let solo = PulseState::Prefilling {
        progress: Some((4_000, 8_000)),
        tok_s: Some(12_000.0),
        sparkline: vec![11_000.0, 12_000.0],
        cached_percent: None,
        elapsed_s: 0.4,
    };
    assert!(has_bottom_bar(&draw_w(&solo, 760.0)), "SoloLive must retain bottom progress bar");

    let team = PulseState::TeamLive(TeamPulse {
        running_count: 2,
        member_count: 4,
        elapsed_s: 15,
        prefill_progress: Some((4_000, 8_000)),
        prefill_tok_s: Some(14_200.0),
        decode_tok_s: Some(88.4),
        decode_sparkline: vec![80.0, 88.4],
        queued_count: 0,
    });
    assert!(!has_bottom_bar(&draw_w(&team, 760.0)), "TeamLive must not draw bottom aggregate bar");
}

#[test]
fn team_pulse_disambiguates_units_on_wide_and_compact_widths() {
    let team = PulseState::TeamLive(TeamPulse {
        running_count: 2,
        member_count: 3,
        elapsed_s: 42,
        prefill_progress: None,
        prefill_tok_s: Some(14_200.0),
        decode_tok_s: Some(88.4),
        decode_sparkline: vec![80.0, 88.4],
        queued_count: 0,
    });
    let wide = all_texts(&draw_w(&team, 640.0));
    for expected in ["prefill", "14.2k tok/s", "decode", "88.4", "tok/s"] {
        assert!(wide.iter().any(|t| t == expected), "wide missing {expected}: {wide:?}");
    }
    let narrow = all_texts(&draw_w(&team, 480.0));
    for expected in ["pp", "14.2k tok/s", "tg", "88.4", "tok/s"] {
        assert!(narrow.iter().any(|t| t == expected), "narrow missing {expected}: {narrow:?}");
    }
}

#[test]
fn telemetry_tracker_uses_engine_progress_and_decays_after_1500ms() {
    let mut t = TelemetryTracker::default();
    t.record_prefill_progress(8_000, Some(8_000), Some(10.0), 1_000);
    assert_eq!(t.prefill_tok_s_at(1_000), None);

    t.record_prefill_progress(10_000, Some(8_000), Some(200.0), 1_200);
    assert_eq!(t.prefill_tok_s_at(1_200), Some(10_000.0));
    assert_eq!(t.prefill_tok_s_at(2_701), None, "prefill rate decays after 1500ms");

    t.record_decode_progress(21, 250.0, 2_000);
    assert_eq!(t.tok_per_sec_at(2_000), Some(80.0));
    assert_eq!(t.tok_per_sec_at(3_500), Some(80.0));
    assert_eq!(t.tok_per_sec_at(3_501), None, "decode rate decays after 1500ms");
}
