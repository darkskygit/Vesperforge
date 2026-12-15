use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::team::TeamPatchState;

use crate::bridge::team::{BentoAgentCard, MemberShape};
use crate::team_feed::label;
use crate::tokens::{Palette2026, R_CARD, RectExt, TypeRole, single_axis_bounds, truncate_end};
use crate::ui::{block_hits, hit, hit_with_tooltip, inert_with_tooltip};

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
            pal.accent,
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
    scene.fill_rect(bar, pal.line2, crate::tokens::capsule_radius(3.0));
    scene.fill_rect(
        Rect::new(bar.x, bar.y, bar.w * card.context_fraction, bar.h),
        pal.fg2,
        crate::tokens::capsule_radius(3.0),
    );
    scene.fill_rect(
        Rect::new(bar.x + bar.w * card.handoff_fraction, bar.y - 2.0, 1.0, 7.0),
        pal.fg3,
        crate::tokens::MARKER_RADIUS,
    );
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
        let w = measure.measure_width(&count, TypeRole::Meta.metrics().size, true);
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
            let w = measure.measure_width(&text, TypeRole::Meta.metrics().size, true);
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

pub(crate) fn activity(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    card: &BentoAgentCard,
    rect: Rect,
    wall_ms: i64,
    compact: bool,
) {
    let mut x = rect.x;
    let mut right = rect.right();
    if card.shape == MemberShape::Waiting {
        scene.icon(
            IconId::Clock,
            Rect::new(x, rect.y + 2.0, 12.0, 12.0),
            pal.fg2,
            ICON_STROKE,
        );
        x += 16.0;
    }
    if let Some(started) = card.tool_started_ms
        && wall_ms.saturating_sub(started) >= 10_000
        && !compact
    {
        let elapsed = crate::stream::format_duration_ms(wall_ms.saturating_sub(started) as u64);
        let w = measure.measure_width(&elapsed, TypeRole::Meta.metrics().size, true);
        label(
            scene,
            Rect::new(right - w, rect.y, w + 1.0, 16.0),
            &elapsed,
            pal.fg3,
            TypeRole::Meta.metrics().size,
            true,
            false,
        );
        right -= w + 6.0;
    }
    let width = (right - x).max(0.0);
    let mono = card.tool_started_ms.is_some();
    let metrics = if mono { TypeRole::Mono.metrics() } else { TypeRole::Meta.metrics() };
    let color = match card.shape {
        MemberShape::Asking => pal.fg1,
        MemberShape::Running | MemberShape::Waiting => pal.fg2,
        _ => pal.fg3,
    };
    let activity = truncate_end(measure, &card.action_text, metrics.size, mono, width);
    label(
        scene,
        Rect::new(x, rect.y + (rect.h - metrics.line_height) * 0.5, width, metrics.line_height),
        &activity,
        color,
        metrics.size,
        mono,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_bento_strip(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    cards: &[BentoAgentCard],
    x: f32,
    y: f32,
    width: f32,
    now_ms: u64,
    narrow: bool,
    scroll_x: f32,
    wall_ms: i64,
) -> f32 {
    if cards.is_empty() {
        return y;
    }
    let count = cards.len();
    let compact = narrow || count > 4;
    let columns = if narrow { count } else { count.min(4) };
    let visible = if !narrow && count > 8 { 7 } else { count };
    let overflow = visible < count;
    let gap = 8.0;
    let card_w = if narrow {
        160.0
    } else {
        (width - (columns - 1) as f32 * gap) / columns as f32
    };
    let card_h = if compact { 46.0 } else { 82.0 };
    let rows = (visible + usize::from(overflow)).div_ceil(columns);
    let height = rows as f32 * card_h + (rows - 1) as f32 * gap;
    let content_w = columns as f32 * (card_w + gap) - gap;
    let sx = if narrow {
        scroll_x.clamp(0.0, (content_w - width).max(0.0))
    } else {
        0.0
    };
    let clip = Rect::new(x, y, width, height);
    scene.push_clip(clip);
    if narrow {
        scroll_hit(scene, clip);
    }
    for (i, card) in cards.iter().take(visible).enumerate() {
        let rect = Rect::new(
            x + (i % columns) as f32 * (card_w + gap) - sx,
            y + (i / columns) as f32 * (card_h + gap),
            card_w,
            card_h,
        );
        let id = format!("team:peek:{}", card.session_uid);
        let hovered = scene.motion(&id).hover > 0.0;
        scene.fill_rect(rect, if card.selected { pal.bg2 } else { pal.bg1 }, R_CARD);
        scene.stroke_rect(
            rect,
            if card.selected {
                pal.line3
            } else if hovered {
                pal.line2
            } else {
                pal.line
            },
            1.0,
            R_CARD,
            false,
        );
        scene.mark_hit_styled(&id);
        hit_with_tooltip(
            scene,
            rect,
            "team:peek",
            &card.session_uid,
            &card.context_label,
            None,
        );
        let pad = if compact { 10.0 } else { 12.0 };
        let mut left = rect.x + pad;
        let top = rect.y + if compact { 6.0 } else { 10.0 };
        if !compact {
            scene.icon(
                if card.is_lead {
                    IconId::Star
                } else {
                    IconId::Agent
                },
                Rect::new(left, top + 1.0, 16.0, 16.0),
                pal.fg2,
                ICON_STROKE,
            );
            left += 22.0;
        }
        let right = rect.right() - pad;
        let status_room = if card.shape == MemberShape::Idle {
            0.0
        } else {
            17.0
        };
        let name_w = right - left - status_room;
        let name = truncate_end(measure, &card.name, TypeRole::Ui.metrics().size, false, name_w);
        label(
            scene,
            Rect::new(left, top, name_w, 18.0),
            &name,
            pal.fg1,
            TypeRole::Ui.metrics().size,
            false,
            true,
        );
        shape(scene, pal, card.shape, right - 12.0, top + 3.0, now_ms);
        activity(
            scene,
            pal,
            measure,
            card,
            Rect::new(
                rect.x + pad,
                rect.y + if compact { 26.0 } else { 32.0 },
                rect.w - pad * 2.0,
                16.0,
            ),
            wall_ms,
            compact,
        );
        if !compact {
            let stats_left = stats(scene, pal, measure, card, right, rect.y + 54.0);
            gauge(
                scene,
                pal,
                card,
                Rect::new(
                    rect.x + pad,
                    rect.y + 61.0,
                    (stats_left - rect.x - pad - 9.0).max(12.0),
                    3.0,
                ),
            );
            if card.patch_state == TeamPatchState::Conflict {
                inert_with_tooltip(
                    scene,
                    Rect::new(stats_left - 2.0, rect.y + 54.0, 16.0, 16.0),
                    &format!("team:patch_conflict:{}", card.session_uid),
                    "team:delivery",
                    CONFLICT,
                );
            }
        }
    }
    if overflow {
        let rect = Rect::new(x + 3.0 * (card_w + gap), y + card_h + gap, card_w, card_h);
        scene.fill_rect(rect, pal.bg1, R_CARD);
        scene.stroke_rect(rect, pal.line, 1.0, R_CARD, false);
        more(scene, pal, rect, count - visible);
    }
    scene.pop_clip();
    y + height + 18.0
}

fn more(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, count: usize) {
    scene.label(
        rect,
        format!("+{count}"),
        pal.fg2,
        11.0,
        true,
        FontWeight::Medium,
        vf_gpui::scene::TextAlign::Center,
    );
    hit(scene, rect, "inspector:tab", "team");
}

fn scroll_hit(scene: &mut SceneBuilder, rect: Rect) {
    scene.mark_hit_styled("team:bento_scroll");
    scene.push_hit(vf_gpui::input::HitRegion {
        id: "team:bento_scroll".into(),
        rect,
        cursor: vf_gpui::input::CursorKind::Default,
        action: "team:bento_scroll".into(),
        payload: String::new(),
    });
}

pub(crate) fn render_sticky(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    stage: Rect,
    cards: &[BentoAgentCard],
    narrow: bool,
    scroll: f32,
    now_ms: u64,
) -> f32 {
    let height = if narrow { 44.0 } else { 36.0 };
    let bar = Rect::new(stage.x, stage.y, stage.w, height);
    let (x, width) = axis_bounds(stage, narrow);
    let axis = Rect::new(x, stage.y, width, height);
    scene.fill_rect(bar, pal.bg1, 0.0);
    block_hits(scene, bar, "team:sticky_surface");
    scene.fill_rect(
        Rect::new(bar.x, bar.bottom() - 1.0, bar.w, 1.0),
        pal.line,
        0.0,
    );
    scene.push_clip(axis);
    if narrow {
        scroll_hit(scene, axis);
    }
    let pill_h = if narrow { 28.0 } else { 26.0 };
    let pill_y = bar.y + (height - pill_h) * 0.5;
    let widths: Vec<_> = cards
        .iter()
        .map(|card| {
            let name_w = measure.measure_width(&card.name, TypeRole::Ui.metrics().size, false).min(120.0);
            let pill_w = name_w
                + 16.0
                + if card.shape == MemberShape::Idle {
                    0.0
                } else {
                    18.0
                };
            (name_w, pill_w)
        })
        .collect();
    let content = widths.iter().map(|&(_, pill_w)| pill_w).sum::<f32>()
        + 6.0 * widths.len().saturating_sub(1) as f32;
    let offset = if narrow {
        scroll.clamp(0.0, (content - width).max(0.0))
    } else {
        0.0
    };
    let mut left = x - offset;
    for (i, (card, (name_w, pill_w))) in cards.iter().zip(widths).enumerate() {
        if !narrow
            && left
                + pill_w
                + if i + 1 < cards.len() && content > width {
                    48.0
                } else {
                    0.0
                }
                > axis.right()
        {
            more(
                scene,
                pal,
                Rect::new(left, pill_y, 42.0, pill_h),
                cards.len() - i,
            );
            break;
        }
        let rect = Rect::new(left, pill_y, pill_w, pill_h);
        let id = format!("team:peek:{}", card.session_uid);
        if card.selected || scene.motion(&id).hover > 0.0 {
            scene.fill_rect(rect, if card.selected { pal.sel } else { pal.hover }, crate::tokens::R_CHIP);
        }
        let mut tx = left + 8.0;
        if card.shape != MemberShape::Idle {
            shape(
                scene,
                pal,
                card.shape,
                tx,
                pill_y + (pill_h - 12.0) * 0.5,
                now_ms,
            );
            tx += 18.0;
        }
        let name_w = name_w + 1.0;
        let name = truncate_end(measure, &card.name, TypeRole::Ui.metrics().size, false, name_w);
        label(
            scene,
            Rect::new(tx, pill_y + (pill_h - 18.0) * 0.5, name_w, 18.0),
            &name,
            pal.fg1,
            TypeRole::Ui.metrics().size,
            false,
            false,
        );
        scene.mark_hit_styled(&id);
        hit_with_tooltip(
            scene,
            Rect::new(left, bar.y, pill_w, height),
            "team:peek",
            &card.session_uid,
            &card.context_label,
            None,
        );
        left += pill_w + 6.0;
    }
    scene.pop_clip();
    bar.bottom()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;

    struct FractionalWidths;

    impl TextMeasurer for FractionalWidths {
        fn measure_weighted(&self, text: &str, _: f32, _: bool, _: FontWeight) -> f32 {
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

    #[test]
    fn sticky_pills_keep_member_names_with_fractional_widths() {
        let snapshot = serde_json::from_str(include_str!("../../../fixtures/team/twelve-members.json"))
            .unwrap();
        let team = crate::app::team::TeamState::new(snapshot);
        let cards = crate::bridge::build_bento_agents(&team, None);
        let pal = Palette2026::for_mode(vf_gpui::theme::ThemeMode::Light);
        let mut scene = SceneBuilder::new(390.0, 844.0, 1.0);
        render_sticky(&mut scene, &pal, &FractionalWidths, Rect::new(0.0, 44.0, 390.0, 800.0),
            &cards, true, 0.0, 0);
        let frame = scene.finish();
        let names: Vec<_> = frame.all_commands().filter_map(|command| match command {
            DrawCommand::Text { text, .. } => Some(text.as_str()),
            _ => None,
        }).collect();
        assert_eq!(&names[..4], ["Lead", "worker-1", "worker-2", "worker-3"]);
    }
}
