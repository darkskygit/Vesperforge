use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::events::{SessionRuleKind, SessionRuleView};

use crate::tokens::{Palette2026, RectExt, TypeRole};
use crate::ui::{hit_with_tooltip, inert_with_tooltip};

/// Truncates `text` in the middle with an ellipsis so both ends remain legible.
pub(crate) fn truncate_middle(
    measurer: &dyn TextMeasurer,
    text: &str,
    size: f32,
    mono: bool,
    max_w: f32,
) -> String {
    if max_w <= 0.0 {
        return String::new();
    }
    if measurer.measure_width(text, size, mono) <= max_w {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= 3 {
        return "…".to_owned();
    }
    let mut left = chars.len() / 2;
    let mut right = chars.len() - left;
    while left + right > 1 {
        let prefix: String = chars.iter().take(left).collect();
        let suffix: String = chars.iter().skip(chars.len() - right).collect();
        let candidate = format!("{prefix}…{suffix}");
        if measurer.measure_width(&candidate, size, mono) <= max_w {
            return candidate;
        }
        if left >= right && left > 1 {
            left -= 1;
        } else if right > 1 {
            right -= 1;
        } else {
            break;
        }
    }
    "…".to_owned()
}

pub(crate) fn session_rules_extra_height(rules: &[SessionRuleView]) -> f32 {
    if rules.is_empty() {
        0.0
    } else {
        9.0 + 30.0 * rules.len() as f32
    }
}

pub(crate) fn session_rules_min_width(
    measurer: &dyn TextMeasurer,
    rules: &[SessionRuleView],
) -> f32 {
    let mono_tm = TypeRole::Mono.metrics();
    rules
        .iter()
        .map(|r| measurer.measure_width(&r.label, mono_tm.size, true) + 74.0)
        .fold(0.0_f32, f32::max)
}

pub(crate) fn render_session_rules_section(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    menu_rect: Rect,
    start_y: f32,
    rules: &[SessionRuleView],
) {
    if rules.is_empty() {
        return;
    }
    let mono_tm = TypeRole::Mono.metrics();
    let row_h = 30.0;
    scene.fill_rect(
        Rect::new(menu_rect.x + 12.0, start_y + 4.0, menu_rect.w - 24.0, 1.0),
        pal.line,
        0.0,
    );
    let list_y = start_y + 9.0;
    for (idx, rule) in rules.iter().enumerate() {
        let row = Rect::new(
            menu_rect.x + 4.0,
            list_y + row_h * idx as f32,
            menu_rect.w - 8.0,
            row_h,
        );
        let cy = row.y + row_h * 0.5;
        let kind_icon = if rule.id.starts_with("mcp:") {
            IconId::Plugins
        } else {
            match rule.kind {
                SessionRuleKind::Command => IconId::Terminal,
                SessionRuleKind::Dir => IconId::Folder,
                SessionRuleKind::File => IconId::File,
            }
        };
        scene.icon(
            kind_icon,
            Rect::new(row.x + 8.0, cy - 7.0, 14.0, 14.0),
            pal.fg2,
            ICON_STROKE,
        );
        let text_x = row.x + 30.0;
        let slot_r = Rect::new(row.right() - 26.0, cy - 11.0, 22.0, 22.0);
        let text_max_w = (slot_r.x - 6.0 - text_x).max(40.0);
        let shown = truncate_middle(measurer, &rule.label, mono_tm.size, true, text_max_w);
        scene.text(
            text_x,
            cy - mono_tm.line_height * 0.5,
            &shown,
            pal.fg1,
            mono_tm.size,
            mono_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some(text_max_w),
        );
        if shown != rule.label {
            let text_r = Rect::new(text_x, row.y + 2.0, text_max_w, row_h - 4.0);
            inert_with_tooltip(scene, text_r, "composer:perm_menu_noop", "composer:perm_menu_noop", &rule.label);
        }
        let revoke_id = format!("perm:revoke:{}", rule.id);
        let motion = scene.motion(&revoke_id);
        if motion.hover > 0.0 {
            scene.fill_rect(slot_r, pal.hover.faded(motion.hover), 5.0);
        }
        scene.mark_hit_styled(&revoke_id);
        scene.icon(
            IconId::X,
            Rect::new(slot_r.x + 4.0, slot_r.y + 4.0, 14.0, 14.0),
            pal.fg2,
            ICON_STROKE,
        );
        hit_with_tooltip(scene, slot_r, "perm:revoke", rule.id.clone(), "Revoke", None);
    }
}
