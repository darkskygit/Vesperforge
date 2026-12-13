use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::deck::DeckMenu;
use crate::tokens::{Palette2026, R_CHIP, RectExt, TypeRole};
use crate::ui::{block_hits, hit};

pub(crate) fn render_deck_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    menu: &DeckMenu,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::Meta.metrics();
    let row_h = 30.0;
    let widest = menu
        .items
        .iter()
        .map(|item| {
            measurer.measure_width(&item.label, ui_tm.size, false)
                + item
                    .detail
                    .as_deref()
                    .map_or(0.0, |d| 12.0 + measurer.measure_width(d, meta_tm.size, false))
        })
        .fold(0.0_f32, f32::max);
    let rules = if menu.kind == crate::deck::DeckMenuKind::Permission {
        menu.session_rules.as_slice()
    } else {
        &[]
    };
    let w = (widest + 52.0)
        .max(crate::perm_rules::session_rules_min_width(measurer, rules))
        .clamp(180.0, 360.0);
    let h = 8.0
        + row_h * menu.items.len().max(1) as f32
        + crate::perm_rules::session_rules_extra_height(rules);
    let r = Rect::new(anchor.x, anchor.y - h - 6.0, w, h);
    scene.shadow(r, 10.0, 8.0, 24.0, pal.shadow_float);
    scene.fill_rect(r, pal.raised, 10.0);
    scene.stroke_rect(r, pal.line2, 1.0, 10.0, false);
    block_hits(scene, r, "composer:menu_bg");
    for (i, item) in menu.items.iter().enumerate() {
        let row = Rect::new(r.x + 4.0, r.y + 4.0 + row_h * i as f32, r.w - 8.0, row_h);
        let cy = row.y + row_h * 0.5;
        if let Some((action, payload)) = &item.action {
            let id = if payload.is_empty() { action.clone() } else { format!("{action}:{payload}") };
            let motion = scene.motion(&id);
            if motion.hover > 0.0 {
                scene.fill_rect(row, pal.hover.faded(motion.hover), 6.0);
            }
            scene.mark_hit_styled(&id);
        } else if i > 0 {
            // A read-only fact sits under a rule, apart from the choices above it.
            scene.fill_rect(Rect::new(row.x + 8.0, row.y, row.w - 16.0, 1.0), pal.line, 0.0);
        }
        if item.checked {
            scene.icon(IconId::Check, Rect::new(row.x + 8.0, cy - 7.0, 14.0, 14.0), pal.fg1, ICON_STROKE);
        }
        let fg = if item.action.is_some() { pal.fg1 } else { pal.fg3 };
        scene.text(row.x + 30.0, cy - ui_tm.line_height * 0.5, &item.label, fg, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        if let Some(detail) = &item.detail {
            let dx = row.x + 30.0 + measurer.measure_width(&item.label, ui_tm.size, false) + 12.0;
            scene.text(dx, cy - meta_tm.line_height * 0.5, detail, pal.fg3, meta_tm.size, meta_tm.line_height, false, FontWeight::Regular, false, Some((row.right() - 8.0 - dx).max(20.0)));
        }
        if let Some((action, payload)) = &item.action {
            hit(scene, row, action, payload.clone());
        }
    }
    crate::perm_rules::render_session_rules_section(
        scene,
        pal,
        measurer,
        r,
        r.y + 4.0 + row_h * menu.items.len().max(1) as f32,
        rules,
    );
}

pub(crate) fn render_context_popover(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    context_fraction: f32,
    handoff_fraction: f32,
    context_window: Option<u64>,
) {
    let pop = Rect::new(anchor.x + 1.0, anchor.y - 93.0, 262.0, 86.0);
    let sh_caster = Rect::new(pop.x + 12.0, pop.y + 18.0, (pop.w - 24.0).max(1.0), (pop.h - 18.0).max(1.0));
    scene.shadow(sh_caster, 10.0, 8.0, 16.0, vf_gpui::theme::Color::rgba(0, 0, 0, 38));
    scene.glass(pop, 10.0, vf_gpui::scene::GlassTier::Thick);
    if pal.bg1.r > 128 {
        scene.fill_rect(pop, vf_gpui::theme::Color::rgba(252, 252, 251, 224), 10.0);
    }
    let border_r = Rect::new(pop.x + 0.5, pop.y + 0.5, pop.w - 1.0, pop.h - 1.0);
    scene.stroke_rect(border_r, pal.line2, 1.0, 9.5, false);
    block_hits(scene, pop, "composer:usage_popover");

    let label_tm = TypeRole::Meta.metrics();
    let val_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let pct = (handoff_fraction * 100.0).round() as u32;
    let ctx_pct = (context_fraction * 100.0).round() as u32;
    let mut hx = pop.x + 12.0;
    scene.text(hx, pop.y + 11.0, "Context", pal.fg3, label_tm.size, label_tm.line_height, false, FontWeight::Regular, false, None);
    hx += measurer.measure_width("Context", label_tm.size, false) + 5.0;
    let ctx_s = format!("{ctx_pct}%");
    scene.text(hx, pop.y + 9.0, &ctx_s, pal.fg1, val_tm.size, val_tm.line_height, true, FontWeight::Regular, false, None);
    let of_s = context_window.map_or_else(String::new, |win| {
        let used = (context_fraction as f64 * win as f64).round() as u64;
        format!(
            "{} of {}",
            crate::composer::format_tokens(used),
            crate::composer::format_tokens(win)
        )
    });
    let of_w = measurer.measure_width(&of_s, meta_tm.size, true);
    scene.text(pop.right() - 12.0 - of_w, pop.y + 11.5, &of_s, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);

    // Direct-click progress bar (fg2 fill = used context, vertical tick = handoff point)
    let bar = Rect::new(pop.x + 12.0, pop.y + 34.5, pop.w - 24.0, 6.0);
    scene.fill_rect(bar, pal.line2, 3.0);
    if context_fraction > 0.001 {
        let fill_w = (bar.w * context_fraction.clamp(0.0, 1.0)).max(3.0);
        scene.fill_rect(Rect::new(bar.x, bar.y, fill_w, 6.0), pal.fg2, 3.0);
    }
    let tick_x = bar.x + bar.w * handoff_fraction.clamp(0.1, 0.95);
    scene.fill_rect(Rect::new(tick_x, bar.y - 3.0, 1.5, 12.0), pal.fg1, 0.5);

    // `Hand off at` + 40% / 60% / 80% preset pills
    let py = pop.y + 50.5;
    scene.text(pop.x + 12.0, py + 4.0, "Hand off at", pal.fg3, label_tm.size, label_tm.line_height, false, FontWeight::Regular, false, None);
    let mut px = pop.x + 78.5;
    let presets = [(40, "40%"), (60, "60%"), (80, "80%")];
    for (val, lbl) in presets {
        let pw = 38.0;
        let pr = Rect::new(px, py, pw, 22.0);
        let active = pct == val;
        if active {
            scene.fill_rect(pr, pal.sel, R_CHIP);
        }
        scene.stroke_rect(pr, pal.line, 1.0, R_CHIP, false);
        let lw = measurer.measure_width(lbl, meta_tm.size, true);
        scene.text(pr.x + (pw - lw) * 0.5, pr.y + 4.5, lbl, if active { pal.fg1 } else { pal.fg2 }, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        hit(scene, pr, "composer:set_handoff", val.to_string());
        px += pw + 6.0;
    }
}
