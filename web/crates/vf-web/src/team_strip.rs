use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::team::TeamPatchState;

use crate::bridge::team::{BentoAgentCard, MemberShape};
use crate::team_feed::label;
use crate::tokens::{Palette2026, TypeRole, single_axis_bounds};

pub(crate) const CONFLICT: &str = "Overlaps another member's changes";

pub(crate) fn axis_bounds(stage: Rect, narrow: bool) -> (f32, f32) {
    if narrow {
        (stage.x + 16.0, (stage.w - 32.0).max(0.0))
    } else {
        single_axis_bounds(stage.x, stage.w, false)
    }
}

pub(crate) fn shape(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    shape: MemberShape,
    x: f32,
    y: f32,
    now_ms: u64,
) {
    let rect = Rect::new(x, y, 12.0, 12.0);
    match shape {
        MemberShape::Asking => {
            scene.fill_rect(Rect::new(x + 2.5, y + 2.5, 7.0, 7.0), pal.amber_dot, crate::tokens::capsule_radius(7.0))
        }
        MemberShape::Failed => scene.icon(IconId::X, rect, pal.red, ICON_STROKE),
        MemberShape::Running => scene.spinner(
            x + 6.0,
            y + 6.0,
            5.0,
            pal.activity,
            (now_ms % 900) as f32 * 0.4,
        ),
        MemberShape::Waiting => scene.stroke_rect(
            Rect::new(x + 3.0, y + 3.0, 6.0, 6.0),
            pal.fg3,
            1.2,
            crate::tokens::capsule_radius(6.0),
            false,
        ),
        MemberShape::Retired => scene.icon(IconId::Check, rect, pal.fg3, ICON_STROKE),
        MemberShape::Idle => {}
    }
}

pub(crate) fn gauge(scene: &mut SceneBuilder, pal: &Palette2026, card: &BentoAgentCard, bar: Rect) {
    if !card.has_context_window {
        return;
    }
    crate::deck::context_ruler(scene, pal, bar, card.context_fraction, card.handoff_fraction, false);
}

pub(crate) fn stats(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    card: &BentoAgentCard,
    right: f32,
    y: f32,
) -> f32 {
    let files = card.diff_stats.files;
    let mut left = right;
    if files > 0 && !card.has_copy && card.patch_state != TeamPatchState::Applied {
        let count = files.to_string();
        let w = measure.measure_width(&count, TypeRole::Meta.metrics().size, true, FontWeight::Regular);
        left -= w;
        label(
            scene,
            Rect::new(left, y, w + 1.0, 16.0),
            &count,
            pal.fg2,
            TypeRole::Meta.metrics().size,
            true,
            false,
        );
        left -= 16.0;
        scene.icon(
            IconId::File,
            Rect::new(left, y + 2.0, 12.0, 12.0),
            pal.fg2,
            ICON_STROKE,
        );
    } else {
        let muted = card.patch_state == TeamPatchState::Applied;
        // A side with no lines is left out, as in the top bar.
        for (n, text, color) in [
            (
                card.diff_stats.removed,
                format!("−{}", card.diff_stats.removed),
                if muted { pal.fg3 } else { pal.red },
            ),
            (
                card.diff_stats.added,
                format!("+{}", card.diff_stats.added),
                if muted { pal.fg3 } else { pal.green },
            ),
        ] {
            if n == 0 {
                continue;
            }
            let w = measure.measure_width(&text, TypeRole::Meta.metrics().size, true, FontWeight::Regular);
            left -= w;
            label(
                scene,
                Rect::new(left, y, w + 1.0, 16.0),
                &text,
                color,
                TypeRole::Meta.metrics().size,
                true,
                false,
            );
            left -= 5.0;
        }
    }
    if let Some((icon, color)) = match card.patch_state {
        TeamPatchState::Applied => Some((IconId::Check, pal.fg3)),
        TeamPatchState::Conflict => Some((IconId::Warning, pal.amber)),
        _ => None,
    } {
        left -= 12.0;
        scene.icon(
            icon,
            Rect::new(left, y + 2.0, 12.0, 12.0),
            color,
            ICON_STROKE,
        );
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;

    struct FractionalWidths;

    impl TextMeasurer for FractionalWidths {
        fn measure_width(&self, text: &str, _: f32, _: bool, _: FontWeight) -> f32 {
            if text.starts_with("worker-") && text.len() == 8 {
                61.2147
            } else {
                text.chars().count() as f32 * 6.25
            }
        }
    }

    #[test]
    fn member_stats_leave_out_a_side_without_lines() {
        let snapshot = serde_json::from_str(include_str!("../../../fixtures/team/twelve-members.json")).unwrap();
        let team = crate::app::team::TeamState::new(snapshot);
        let mut card = crate::bridge::build_bento_agents(&team, None).remove(0);
        card.has_copy = true;
        card.patch_state = TeamPatchState::Pending;
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        for (added, removed, want) in [(1, 0, vec!["+1"]), (0, 3, vec!["−3"]), (2, 3, vec!["−3", "+2"]), (0, 0, vec![])] {
            card.diff_stats = vf_harness_proto::team::TeamDiffStats { files: 1, added, removed };
            let mut scene = SceneBuilder::new(390.0, 200.0, 1.0);
            stats(&mut scene, &pal, &FractionalWidths, &card, 300.0, 10.0);
            let frame = scene.finish();
            let texts: Vec<String> = frame.all_commands().filter_map(|command| match command {
                DrawCommand::Text { text, .. } => Some(text.clone()),
                _ => None,
            }).collect();
            assert_eq!(texts, want, "+{added} −{removed}");
        }
    }
}
