use vf_gpui::anchor::DomAnchor;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::launchpad::ModelResidency;
use crate::pulse::{PulseState, render_pulse_bar};
use crate::tokens::{
    DECK_BOTTOM_GAP, DECK_BOTTOM_GAP_NARROW, DECK_FADE_H, Palette2026, R_CHIP, R_DECK, R_DECK_BTN,
    RectExt, TypeRole, single_axis_bounds,
};
use crate::ui::{block_hits, hit};

/// Inputs needed to render the unified 2026 Command Deck.
#[derive(Clone, Debug)]
pub struct DeckViewModel {
    pub pulse: PulseState,
    pub input_text: String,
    pub placeholder: String,
    pub running: bool,
    pub is_team: bool,
    pub recipient_label: Option<String>,
    pub model_name: String,
    pub model_effort: Option<String>,
    pub model_residency: ModelResidency,
    pub permission_label: String,
    pub external_enabled: bool,
    pub context_fraction: f32,
    pub handoff_fraction: f32,
    pub context_popover_open: bool,
    /// Window of the active model in tokens, when the model list publishes one.
    pub context_window: Option<u64>,
    pub menu: Option<DeckMenu>,
    pub disabled: bool,
}

/// Which deck control an open menu belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeckMenuKind {
    Model,
    Permission,
    Recipient,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeckMenuItem {
    pub label: String,
    pub detail: Option<String>,
    pub checked: bool,
    /// `None` draws the row dimmed and without a click target.
    pub action: Option<(String, String)>,
}

/// A menu opened from a deck control. It opens above the control.
#[derive(Clone, Debug, PartialEq)]
pub struct DeckMenu {
    pub kind: DeckMenuKind,
    pub items: Vec<DeckMenuItem>,
}

/// Computes the floating bottom Command Deck rect.
pub fn bottom_deck_rect(stage: Rect, pulse: &PulseState, narrow: bool) -> Rect {
    let (axis_x, axis_w) = single_axis_bounds(stage.x, stage.w, narrow);
    let deck_w = if narrow {
        (stage.w - 20.0).max(260.0)
    } else {
        axis_w
    };
    let deck_x = if narrow { stage.x + 10.0 } else { axis_x };
    let bottom_gap = if narrow {
        DECK_BOTTOM_GAP_NARROW
    } else {
        DECK_BOTTOM_GAP
    };
    let deck_h = pulse.height() + crate::layout_row::DECK_BODY_H;
    Rect::new(deck_x, stage.bottom() - bottom_gap - deck_h, deck_w, deck_h)
}

/// Renders the `150px` bottom fade scrim and floating Command Deck (or Launchpad Hero Deck).
#[allow(clippy::too_many_arguments)]
pub fn render_command_deck(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    stage: Rect,
    deck_rect: Rect,
    vm: &DeckViewModel,
    draw_fade_scrim: bool,
    now_ms: u64,
    narrow: bool,
) {
    if draw_fade_scrim {
        let fade_r = Rect::new(stage.x, stage.bottom() - DECK_FADE_H, stage.w, DECK_FADE_H);
        scene.gradient_fill(fade_r, pal.bg1.faded(0.0), pal.bg1);
    }

    let deck_shadow = if pal.bg1.r > 128 {
        vf_gpui::theme::Color::rgba(0, 0, 0, 26)
    } else {
        pal.shadow_deck
    };
    scene.shadow(deck_rect, R_DECK, 12.0, 22.0, deck_shadow);
    scene.fill_rect(deck_rect, pal.raised, R_DECK);
    scene.stroke_rect(deck_rect, pal.line2, 1.0, R_DECK, false);
    block_hits(scene, deck_rect, "deck:bg");

    let pulse_h = if vm.pulse.height() > 0.0 {
        (deck_rect.h - crate::layout_row::DECK_BODY_H).max(0.0)
    } else {
        0.0
    };
    if pulse_h > 0.5 && vm.pulse.height() > 0.0 {
        let pulse_clip = Rect::new(deck_rect.x, deck_rect.y, deck_rect.w, pulse_h);
        let pulse_rect = Rect::new(deck_rect.x, deck_rect.y, deck_rect.w, vm.pulse.height());
        scene.push_clip(pulse_clip);
        render_pulse_bar(scene, pal, measurer, &vm.pulse, pulse_rect, now_ms, narrow);
        scene.pop_clip();
    }

    // Input area (`#vf-composer` DomAnchor)
    let input_top = deck_rect.y + pulse_h;
    let ctl_h = 40.0;
    let input_h = (deck_rect.h - pulse_h - ctl_h).max(40.0);
    let is_hero_launchpad = deck_rect.h > 100.0 && vm.pulse.height() == 0.0;
    let input_y = if is_hero_launchpad { input_top + 12.0 } else { input_top + 14.5 };
    let input_rect = Rect::new(deck_rect.x + 15.0, input_y, deck_rect.w - 30.0, input_h - 14.0);

    let prompt_tm = TypeRole::Prompt.metrics();
    if vm.input_text.is_empty() {
        scene.text(
            input_rect.x,
            input_rect.y,
            &vm.placeholder,
            pal.fg3,
            prompt_tm.size,
            prompt_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(input_rect.w),
        );
    }
    if !vm.disabled {
        scene.push_anchor(DomAnchor::composer("vf-composer", input_rect, true));
    }

    // Control row (`40px` at bottom)
    let ctl = Rect::new(deck_rect.x, deck_rect.bottom() - ctl_h, deck_rect.w, ctl_h);
    let cy = ctl.y + 16.0;
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let mut lx = ctl.x + 6.0;

    // `[+]` attach button (`28x28`)
    let plus_r = Rect::new(lx, cy - 14.0, 28.0, 28.0);
    let mut menu_anchor: Option<(DeckMenuKind, Rect)> = None;
    draw_pb_hover(scene, pal, plus_r, "composer:attach");
    scene.icon(IconId::Plus, Rect::new(plus_r.x + 6.0, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
    hit(scene, plus_r, "composer:attach", "");
    lx = plus_r.right() + 2.0;

    // Optional Team Recipient pill (`@Lead ▾`)
    if let Some(rcpt) = &vm.recipient_label {
        let rw = 8.0 + measurer.measure_weighted(rcpt, ui_tm.size, false, FontWeight::Medium) + 26.0;
        let rr = Rect::new(lx, cy - 14.0, rw, 28.0);
        draw_pb_hover(scene, pal, rr, "team:recipient_menu");
        scene.text(rr.x + 8.0, cy - ui_tm.line_height * 0.5, rcpt, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
        scene.icon(IconId::ChevDown, Rect::new(rr.right() - 18.0, cy - 6.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
        hit(scene, rr, "team:recipient_menu", "");
        menu_anchor = menu_anchor.or(Some((DeckMenuKind::Recipient, rr)));
        lx = rr.right() + 4.0;
    }

    // Model + Effort selector (`● Qwen3.8-27B High ▾`)
    if !vm.is_team {
        let eff_text = if narrow { "" } else { vm.model_effort.as_deref().unwrap_or("") };
        let nm_w = measurer.measure_width(&vm.model_name, ui_tm.size, false);
        let eff_w = if eff_text.is_empty() { 0.0 } else { 6.0 + measurer.measure_width(eff_text, ui_tm.size, false) };
        let is_loading = matches!(vm.model_residency, ModelResidency::Loading { .. });
        let dot_extra = if is_loading { 2.0 } else { 0.0 };
        let mw = 8.0 + 14.0 + dot_extra + nm_w + eff_w + 24.0;
        let mr = Rect::new(lx, cy - 14.0, mw, 28.0);
        draw_pb_hover(scene, pal, mr, "composer:model_menu");
        let dot_r = Rect::new(mr.x + 8.0, cy - 3.5, 7.0, 7.0);
        match vm.model_residency {
            ModelResidency::Hot { .. } => scene.fill_rect(dot_r, pal.green, 3.5),
            ModelResidency::Loading { .. } => {
                crate::launchpad::draw_half_dot(scene, dot_r.x + 4.5, cy, 3.85, pal.accent);
            }
            ModelResidency::Cold => scene.stroke_rect(dot_r, pal.fg3, 1.3, 3.5, false),
        }
        let mut tx = mr.x + 22.0 + dot_extra;
        scene.text(tx, cy - ui_tm.line_height * 0.5, &vm.model_name, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        tx += nm_w;
        if !eff_text.is_empty() {
            scene.text(tx + 6.0, cy - ui_tm.line_height * 0.5, eff_text, pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        }
        scene.icon(IconId::ChevDown, Rect::new(mr.right() - 18.0, cy - 6.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
        hit(scene, mr, "composer:model_menu", "");
        if vm.menu.as_ref().is_some_and(|m| m.kind == DeckMenuKind::Model) {
            menu_anchor = Some((DeckMenuKind::Model, mr));
        }
        lx = mr.right() + 4.0;
    }

    // Permission selector (`🛡 Ask ▾` or `🛡 Workspace write ▾`)
    let perm_text = if narrow && !vm.is_team { "" } else { vm.permission_label.as_str() };
    let pw = 8.0 + 16.0 + if perm_text.is_empty() { 0.0 } else { 6.0 + measurer.measure_width(perm_text, ui_tm.size, false) } + 24.0;
    let pr = Rect::new(lx, cy - 14.0, pw, 28.0);
    draw_pb_hover(scene, pal, pr, "composer:perm_menu");
    let shield_col = if vm.permission_label == "Full access" { pal.amber } else { pal.fg2 };
    scene.icon(IconId::Shield, Rect::new(pr.x + 8.0, cy - 8.0, 16.0, 16.0), shield_col, ICON_STROKE);
    if !perm_text.is_empty() {
        scene.text(pr.x + 30.0, cy - ui_tm.line_height * 0.5, perm_text, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
    }
    scene.icon(IconId::ChevDown, Rect::new(pr.right() - 18.0, cy - 6.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
    hit(scene, pr, "composer:perm_menu", "");
    if vm.menu.as_ref().is_some_and(|m| m.kind == DeckMenuKind::Permission) {
        menu_anchor = Some((DeckMenuKind::Permission, pr));
    }
    lx = pr.right() + 4.0;

    if vm.is_team {
        // `🌐 External [toggle]`
        let ext_w = 8.0 + 16.0 + 6.0 + measurer.measure_width("External", ui_tm.size, false) + 6.0 + 26.0 + 8.0;
        let er = Rect::new(lx, cy - 14.0, ext_w, 28.0);
        draw_pb_hover(scene, pal, er, "team:toggle_external");
        scene.icon(IconId::Globe, Rect::new(er.x + 8.0, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        scene.text(er.x + 30.0, cy - ui_tm.line_height * 0.5, "External", pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        let tog_x = er.right() - 34.0;
        let tog_r = Rect::new(tog_x, cy - 8.0, 26.0, 16.0);
        scene.fill_rect(tog_r, if vm.external_enabled { pal.fg1 } else { pal.line2 }, 8.0);
        let knob_x = if vm.external_enabled { tog_r.right() - 14.0 } else { tog_r.x + 2.0 };
        scene.fill_rect(Rect::new(knob_x, tog_r.y + 2.0, 12.0, 12.0), pal.bg1, 6.0);
        hit(scene, er, "team:toggle_external", "");
    } else {
        // `34×4` Context Ruler
        let ruler_btn = Rect::new(lx, cy - 14.0, 50.0, 28.0);
        if vm.context_popover_open {
            scene.fill_rect(ruler_btn, pal.sel, R_DECK_BTN);
        } else {
            draw_pb_hover(scene, pal, ruler_btn, "composer:usage_menu");
        }
        let r_rect = Rect::new(ruler_btn.x + 8.0, cy - 2.0, 34.0, 4.0);
        scene.fill_rect(r_rect, pal.line2, 2.0);
        if vm.context_fraction > 0.001 {
            let fill_w = (34.0 * vm.context_fraction.clamp(0.0, 1.0)).max(2.0);
            let fill_col = if vm.context_fraction >= vm.handoff_fraction { pal.amber } else { pal.fg2 };
            scene.fill_rect(Rect::new(r_rect.x, r_rect.y, fill_w, 4.0), fill_col, 2.0);
        }
        let tick_x = r_rect.x + 34.0 * vm.handoff_fraction.clamp(0.1, 0.95);
        scene.fill_rect(Rect::new(tick_x, r_rect.y - 3.0, 1.5, 10.0), pal.fg1, 0.5);
        hit(scene, ruler_btn, "composer:usage_menu", "");

        if vm.context_popover_open {
            render_context_popover(scene, pal, measurer, ruler_btn, vm.context_fraction, vm.handoff_fraction, vm.context_window);
        }
    }

    // Right primary button: `Stop esc` / `Stop all esc` (inverted) OR `Send ↵` (accent)
    let rx = ctl.right() - 6.0;
    let white = vf_gpui::theme::Color::rgb(255, 255, 255);
    if vm.running {
        let stop_lbl = if vm.is_team { "Stop all" } else { "Stop" };
        let stop_lbl_w = measurer.measure_weighted(stop_lbl, ui_tm.size, false, FontWeight::Medium);
        let esc_w = 30.0;
        let sw = 31.0 + stop_lbl_w + if narrow { 10.0 } else { 6.0 + esc_w + 8.0 };
        let sr = Rect::new(rx - sw, cy - 14.0, sw, 28.0);
        scene.fill_rect(sr, pal.fg1, R_DECK_BTN);
        let sq_x = if narrow { sr.x + 14.0 } else { sr.x + 12.5 };
        scene.fill_rect(Rect::new(sq_x, cy - 3.5, 7.0, 7.0), pal.bg1, 1.5);
        let tx = sr.x + 31.0;
        scene.text(tx, cy - ui_tm.line_height * 0.5, stop_lbl, pal.bg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
        if !narrow {
            let kx = tx + stop_lbl_w + 6.0;
            let kr = Rect::new(kx, cy - 9.0, esc_w, 18.0);
            scene.stroke_rect(kr, pal.bg1.faded(0.35), 1.0, 4.0, false);
            scene.text(kr.x + 5.0, cy - meta_tm.line_height * 0.5, "esc", pal.bg1.faded(0.75), meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        }
        hit(scene, sr, if vm.is_team { "team:stop_all" } else { "composer:stop" }, "");

        if !narrow {
            let kbd_w = 24.0;
            let steer_w = kbd_w + 6.0 + measurer.measure_width("steer", 12.0, false);
            let st_x = sr.x - 10.0 - steer_w;
            let kr = Rect::new(st_x, cy - 8.0, kbd_w, 16.0);
            scene.stroke_rect(kr, pal.line, 1.0, 4.0, false);
            scene.text(kr.x + 5.5, cy - 8.0, "⌥↵", pal.fg3, 10.5, 16.0, true, FontWeight::Regular, false, None);
            scene.text(kr.right() + 6.0, cy - 9.0, "steer", pal.fg3, 12.0, 18.0, false, FontWeight::Regular, false, None);
        }
    } else {
        let send_lbl = "Send";
        let sw = 12.0 + measurer.measure_weighted(send_lbl, ui_tm.size, false, FontWeight::Medium)
            + if narrow { 12.0 } else { 8.0 + 18.0 + 8.0 };
        let sr = Rect::new(rx - sw, cy - 14.0, sw, 28.0);
        scene.fill_rect(sr, pal.accent_bg, R_DECK_BTN);
        scene.text(sr.x + 12.0, cy - ui_tm.line_height * 0.5, send_lbl, white, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
        if !narrow {
            let kx = sr.x + 12.0 + measurer.measure_weighted(send_lbl, ui_tm.size, false, FontWeight::Medium) + 8.0;
            let kr = Rect::new(kx, cy - 8.5, 18.0, 17.0);
            scene.stroke_rect(kr, white.faded(0.32), 1.0, 4.0, false);
            scene.text(kr.x + 5.5, cy - meta_tm.line_height * 0.5, "↵", white.faded(0.85), meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        }
        hit(scene, sr, "composer:send", "");
    }

    if let Some(menu) = &vm.menu
        && let Some((kind, anchor)) = menu_anchor
        && kind == menu.kind
    {
        render_deck_menu(scene, pal, measurer, anchor, menu);
    }
}

fn render_deck_menu(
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
    let w = (widest + 52.0).clamp(180.0, 360.0);
    let h = 8.0 + row_h * menu.items.len().max(1) as f32;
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
}

fn render_context_popover(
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

fn draw_pb_hover(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, id: &str) {
    let m = scene.motion(id);
    if m.hover > 0.0 {
        scene.fill_rect(rect, pal.hover.faded(m.hover), R_DECK_BTN);
    }
    scene.mark_hit_styled(id);
}
