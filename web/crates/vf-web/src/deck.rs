use vf_gpui::anchor::DomAnchor;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::deck_popovers::{
    ContextPopover, ModelMenu, render_context_popover, render_deck_menu, render_model_menu,
};
use crate::launchpad::ModelResidency;
use crate::pulse::{PulseState, render_pulse_bar};
use crate::tokens::{
    HAIRLINE, DECK_BOTTOM_GAP, DECK_BOTTOM_GAP_NARROW, DECK_FADE_H, Palette2026, R_DECK, R_DECK_BTN,
    RectExt, TypeRole, single_axis_bounds, truncate_end,
};
use crate::ui::{ButtonHit, ButtonKind, ButtonStyle, button_face, icon_button};
use crate::ui::{Keycaps, block_hits};

/// Inputs needed to render the unified 2026 Command Deck.
#[derive(Clone, Debug)]
pub struct DeckViewModel {
    pub pulse: PulseState,
    /// Platform form of the keycaps the Pulse Bar draws.
    pub keys: Keycaps,
    pub input_text: String,
    pub placeholder: String,
    pub running: bool,
    pub is_team: bool,
    pub team_launchpad: bool,
    pub reply_bound: bool,
    pub wider_project_guards: bool,
    pub recipient_label: Option<String>,
    pub recipient_flash: f32,
    pub model_name: String,
    pub model_effort: Option<String>,
    /// `None` when the endpoint reports no model lifecycle: the chip has no dot.
    pub model_residency: Option<ModelResidency>,
    /// False when the catalog is known to be empty or the engine is unreachable: hides the model
    /// capsule and context ruler.
    pub show_model_controls: bool,
    pub permission_label: String,
    /// The session's approval mode. `None` for a team preset or a host without modes.
    pub permission_mode: Option<crate::state::PermissionMode>,
    pub has_session_rules: bool,
    pub context_fraction: f32,
    pub handoff_fraction: f32,
    /// A hand off asked for here is being written: the ruler shows it in progress.
    pub handing_off: bool,
    pub context_popover_open: bool,
    pub context_popover: ContextPopover,
    pub menu: Option<DeckMenu>,
    pub model_menu: Option<ModelMenu>,
    pub send: SendState,
    /// The composer owns keyboard focus and no modal or pause card obscures it.
    pub focused: bool,
    /// Files are dragged over the window.
    pub drop_target: bool,
    pub disabled: bool,
    pub is_launchpad: bool,
    pub workspace_git: bool,
    pub workspace_worktree: bool,
    pub border_pulse: f32,
    /// A queued item is open in the composer: `↵` saves it back and `esc` drops the edit.
    pub queue_editing: bool,
    /// The run cannot be steered, so `↵` queues the draft.
    pub queue_only: bool,
    /// Height the text area grows by for a draft that wraps to more lines.
    pub input_extra_h: f32,
}

/// `handing_off` fills the ruler in `accent` while a requested hand off is written.
pub(crate) fn context_ruler(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, used: f32, handoff: f32, handing_off: bool) {
    let radius = crate::tokens::capsule_radius(rect.h);
    scene.fill_rect(rect, pal.line2, radius);
    if used > 0.001 {
        let fill = (rect.w * used.clamp(0.0, 1.0)).max(2.0);
        let color = if handing_off { pal.progress } else if used >= handoff { pal.amber } else { pal.fg2 };
        scene.fill_rect(Rect::new(rect.x, rect.y, fill, rect.h), color, radius);
    }
    crate::ui::input::track_marker(scene, pal, rect, rect.x + rect.w * handoff.clamp(0.1, 0.95), true);
}

/// What the send key can do now.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SendState {
    #[default]
    Ready,
    /// An attachment is still uploading: a spinner replaces the key cap.
    Uploading,
    /// The selected model cannot read an attachment, or an upload failed. The reason is the
    /// key's tooltip.
    Blocked { reason: String },
    /// Nothing to send: no text and no uploaded file.
    Empty,
}

/// Which deck control an open menu belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeckMenuKind {
    Model,
    Permission,
    Recipient,
    Workspace,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeckMenuItem {
    pub label: String,
    pub detail: Option<String>,
    pub checked: bool,
    /// `None` draws the row dimmed and without a click target.
    pub action: Option<(String, String)>,
    /// A choice the host cannot take. It draws dimmed in the list of choices, not under a rule.
    pub disabled: bool,
}

/// A menu opened from a deck control. It opens above the control.
#[derive(Clone, Debug, PartialEq)]
pub struct DeckMenu {
    pub kind: DeckMenuKind,
    pub items: Vec<DeckMenuItem>,
    pub session_rules: Vec<vf_harness_proto::events::SessionRuleView>,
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
    tray_h: f32,
    vm: &DeckViewModel,
    draw_fade_scrim: bool,
    now_ms: u64,
    narrow: bool,
) -> DeckRender {
    render_command_deck_with_pointer(scene, pal, measurer, stage, deck_rect, tray_h, vm,
        draw_fade_scrim, now_ms, narrow, false)
}

pub(crate) fn control_height(coarse: bool) -> f32 {
    crate::tokens::pointer_size(40.0, coarse)
}

pub(crate) fn pulse_height(pulse: &PulseState, coarse: bool) -> f32 {
    let height = pulse.height();
    if coarse && height > 0.0 { 32.0 } else { height }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_command_deck_with_pointer(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    stage: Rect,
    deck_rect: Rect,
    tray_h: f32,
    vm: &DeckViewModel,
    draw_fade_scrim: bool,
    now_ms: u64,
    narrow: bool,
    coarse: bool,
) -> DeckRender {
    let mut overlays = DeckOverlays::default();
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
    crate::ui::input::deck_focus_ring(scene, pal, deck_rect, vm.focused, vm.drop_target, vm.border_pulse);
    block_hits(scene, deck_rect, "deck:bg");

    let tray_h = tray_h.max(0.0);
    let ctl_h = control_height(coarse);
    let body_h = crate::layout_row::DECK_BODY_H + ctl_h - control_height(false);
    let pulse_target_h = pulse_height(&vm.pulse, coarse);
    let pulse_h = if pulse_target_h > 0.0 {
        (deck_rect.h - tray_h - vm.input_extra_h - body_h).max(0.0)
    } else {
        0.0
    };
    if pulse_h > 0.5 {
        let pulse_clip = Rect::new(deck_rect.x, deck_rect.y, deck_rect.w, pulse_h);
        let pulse_rect = Rect::new(deck_rect.x, deck_rect.y, deck_rect.w, pulse_target_h);
        scene.push_clip(pulse_clip);
        render_pulse_bar(scene, pal, measurer, &vm.pulse, pulse_rect, now_ms, narrow, vm.keys);
        scene.pop_clip();
    }

    // Input area (`#vf-composer` DomAnchor)
    let input_top = deck_rect.y + pulse_h + tray_h;
    let input_h = (deck_rect.h - pulse_h - tray_h - ctl_h).max(40.0);
    let is_hero_launchpad = (deck_rect.h - tray_h - vm.input_extra_h) > 100.0 && vm.pulse.height() == 0.0;
    let input_y = if is_hero_launchpad { input_top + 12.0 } else { input_top + 14.5 };
    let input_rect = Rect::new(deck_rect.x + 15.0, input_y, deck_rect.w - 30.0, input_h - if coarse { 14.5 } else { 14.0 });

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
    let button_h = crate::tokens::pointer_size(28.0, coarse);
    let control_hit = |action, rect| ButtonHit {
        target: coarse.then_some(rect), ..ButtonHit::new(action, "")
    };
    let button_y = ctl.y + if coarse { 0.0 } else { 2.0 };
    let cy = button_y + button_h * 0.5;
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let mut lx = ctl.x + 6.0;

    // `[+]` attach button (`28x28`)
    let plus_r = Rect::new(lx, button_y, 28.0, button_h);
    let mut menu_anchor: Option<(DeckMenuKind, Rect)> = None;
    if !vm.is_team && !vm.team_launchpad {
        icon_button(scene, pal, plus_r, ButtonKind::Ghost.style(), IconId::Plus,
            control_hit("composer:attach", Rect::new(plus_r.right() + 2.0 - button_h, button_y, button_h, button_h)),
            ("Attach files", None));
        lx = plus_r.right() + 2.0;
    }

    if let Some(rcpt) = &vm.recipient_label {
        let icon_w = if vm.reply_bound { 17.0 } else { 0.0 };
        let max_w = if narrow { 146.0 } else { 248.0 };
        let label = truncate_end(measurer, rcpt, ui_tm.size, false, max_w - 34.0 - icon_w);
        let rw = 34.0 + icon_w + measurer.measure_weighted(&label, ui_tm.size, false, FontWeight::Medium);
        let rr = Rect::new(lx, button_y, rw, button_h);
        let non_lead = !vm.reply_bound && rcpt != "@Lead";
        let label_ink = if non_lead { pal.accent_ink } else { pal.fg1 };
        if vm.reply_bound {
            let mut reply_palette = *pal;
            reply_palette.sel = pal.accent_soft;
            button_face(scene, &reply_palette, rr, ButtonStyle { selected: true, ..ButtonKind::Ghost.style() },
                Some(control_hit("team:cancel_reply", rr).tip("Cancel reply", None)));
            scene.icon(IconId::Reply, Rect::new(rr.x + 8.0, cy - 6.0, 12.0, 12.0), pal.active, ICON_STROKE);
            scene.icon(IconId::X, Rect::new(rr.right() - 18.0, cy - 6.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
        } else {
            let flash = vm.recipient_flash;
            let mut recipient_palette = *pal;
            let selected = non_lead || flash > 0.0;
            if non_lead {
                recipient_palette.sel = pal.accent_soft;
            } else if flash > 0.0 {
                recipient_palette.sel = pal.accent_soft.faded(flash);
            }
            let style = ButtonStyle { selected, ..ButtonKind::Ghost.style() };
            button_face(scene, if selected { &recipient_palette } else { pal }, rr, style,
                Some(control_hit("team:recipient_menu", rr)));
            scene.icon(IconId::ChevDown, Rect::new(rr.right() - 18.0, cy - 6.0, 12.0, 12.0),
                if non_lead { pal.accent_ink } else { pal.fg2 }, ICON_STROKE);
            menu_anchor = Some((DeckMenuKind::Recipient, rr));
        }
        scene.text(rr.x + 8.0 + icon_w, cy - ui_tm.line_height * 0.5, &label, label_ink, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
        lx = rr.right() + 4.0;
    }

    let mut show_keycap = !vm.keys.hide_shortcuts && !narrow;
    let mut perm_text = if narrow { "" } else { vm.permission_label.as_str() };
    let perm_chevron = !vm.is_team && !(vm.team_launchpad && narrow);
    let perm_base_w = 8.0 + 16.0 + if perm_chevron { 24.0 } else { 8.0 };
    let perm_text_w = if perm_text.is_empty() { 0.0 } else { 6.0 + measurer.measure_width(perm_text, ui_tm.size, false) };
    let mut perm_w = perm_base_w + perm_text_w;
    // Give the model name room before showing effort or the context ruler.
    let mut show_context_ruler =
        if vm.is_team {
            vm.context_popover.window.is_some()
        } else {
            !vm.team_launchpad && vm.show_model_controls && !(narrow && vm.is_launchpad && vm.workspace_git)
        };
    if !vm.is_team && vm.show_model_controls {
        let primary_width = |show_keycap| if vm.running {
            let stop_lbl = "Stop";
            31.0 + measurer.measure_weighted(stop_lbl, ui_tm.size, false, FontWeight::Medium)
                + if show_keycap { 6.0 + 30.0 + 8.0 } else { 10.0 }
        } else {
            let send_lbl = if vm.queue_editing { "Save" } else { "Send" };
            12.0 + measurer.measure_weighted(send_lbl, ui_tm.size, false, FontWeight::Medium)
                + if show_keycap || (!narrow && vm.send == SendState::Uploading) { 8.0 + 18.0 + 8.0 } else { 12.0 }
        } + if vm.team_launchpad { 20.0 } else { 0.0 };
        let ws_w_est = if vm.is_launchpad && !vm.team_launchpad && vm.workspace_git {
            let ws_t = if narrow {
                ""
            } else if vm.workspace_worktree {
                "Worktree"
            } else {
                "In place"
            };
            8.0 + 16.0
                + if ws_t.is_empty() {
                    0.0
                } else {
                    6.0 + measurer.measure_width(ws_t, ui_tm.size, false)
                }
                + 24.0
                + 4.0
        } else {
            0.0
        };
        let eff_text = if narrow { "" } else { vm.model_effort.as_deref().unwrap_or("") };
        let full_nm_w = measurer.measure_width(&vm.model_name, ui_tm.size, false);
        let eff_w = if eff_text.is_empty() { 0.0 } else { 6.0 + measurer.measure_width(eff_text, ui_tm.size, false) };
        let is_loading = matches!(vm.model_residency, Some(ModelResidency::Loading { .. }));
        let dot_extra = if is_loading { 2.0 } else { 0.0 };
        let dot_w = if vm.model_residency.is_some() { 14.0 + dot_extra } else { 0.0 };
        let model_space = |perm_w: f32, show_keycap| {
            let left_limit = ctl.right() - 6.0 - primary_width(show_keycap) - 8.0;
            (left_limit - lx - perm_w - 4.0 - ws_w_est - 4.0).max(0.0)
        };
        let mut avail_model_and_ruler = model_space(perm_w, show_keycap);
        let chip_overhead = 8.0 + dot_w + 24.0;
        let ruler_need = if show_context_ruler { 50.0 } else { 0.0 };
        let show_effort = chip_overhead + full_nm_w + eff_w + ruler_need <= avail_model_and_ruler;
        let (eff_text, eff_w) = if show_effort { (eff_text, eff_w) } else { ("", 0.0) };
        let model_overhead = 8.0 + dot_w + eff_w + 24.0;
        let model_need = model_overhead + full_nm_w.min(120.0);
        if !narrow && !perm_text.is_empty() && model_need > avail_model_and_ruler {
            show_context_ruler = false;
            perm_text = "";
            perm_w = perm_base_w;
            avail_model_and_ruler = model_space(perm_w, show_keycap);
            if show_keycap && model_need > avail_model_and_ruler {
                show_keycap = false;
                avail_model_and_ruler = model_space(perm_w, show_keycap);
            }
        }
        let ruler_need = if show_context_ruler { 50.0 } else { 0.0 };
        let (shown_model_name, nm_w) = if model_overhead + full_nm_w + ruler_need <= avail_model_and_ruler {
            (vm.model_name.clone(), full_nm_w)
        } else if !narrow && model_overhead + full_nm_w <= avail_model_and_ruler {
            show_context_ruler = false;
            (vm.model_name.clone(), full_nm_w)
        } else if show_context_ruler && (avail_model_and_ruler - model_overhead - 50.0) >= 48.0 {
            let max_nm = avail_model_and_ruler - model_overhead - 50.0;
            let clipped = crate::tokens::truncate_end(measurer, &vm.model_name, ui_tm.size, false, max_nm);
            let w = measurer.measure_width(&clipped, ui_tm.size, false).min(max_nm);
            (clipped, w)
        } else {
            show_context_ruler = false;
            let min_nm = if narrow { 48.0 } else { 0.0 };
            let max_nm = (avail_model_and_ruler - model_overhead).max(min_nm);
            let clipped = crate::tokens::truncate_end(measurer, &vm.model_name, ui_tm.size, false, max_nm);
            let w = measurer.measure_width(&clipped, ui_tm.size, false).min(max_nm);
            (clipped, w)
        };
        let mw = model_overhead + nm_w;
        let mr = Rect::new(lx, button_y, mw, button_h);
        button_face(scene, pal, mr, ButtonKind::Ghost.style(), Some(control_hit("composer:model_menu", mr)));
        let dot_r = Rect::new(mr.x + 8.0, cy - 3.5, 7.0, 7.0);
        match vm.model_residency {
            Some(ModelResidency::Hot { .. }) => scene.fill_rect(dot_r, pal.green, crate::tokens::capsule_radius(7.0)),
            Some(ModelResidency::Loading { .. }) => {
                crate::launchpad::draw_half_dot(scene, dot_r.x + 4.5, cy, 3.85, pal.activity);
            }
            Some(ModelResidency::Cold) => scene.stroke_rect(dot_r, pal.fg3, 1.3, crate::tokens::capsule_radius(7.0), false),
            None => {}
        }
        let mut tx = mr.x + 8.0 + dot_w;
        scene.text(tx, cy - ui_tm.line_height * 0.5, &shown_model_name, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(nm_w));
        tx += nm_w;
        if !eff_text.is_empty() {
            scene.text(tx + 6.0, cy - ui_tm.line_height * 0.5, eff_text, pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        }
        scene.icon(IconId::ChevDown, Rect::new(mr.right() - 18.0, cy - 6.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
        if vm.model_menu.is_some() {
            menu_anchor = Some((DeckMenuKind::Model, mr));
        }
        lx = mr.right() + 4.0;
    }

    // Permission selector (`👁 Plan ▾`, `🛡 Ask ▾`, `📦 Sandbox auto ▾`, `🛡 Full access ▾` or `🛡 Workspace write ▾`)
    let pr = Rect::new(lx, button_y, perm_w, button_h);
    let mut perm_hit = control_hit("composer:perm_menu", pr);
    if vm.wider_project_guards {
        perm_hit = perm_hit.tip("Project guards allow wider access than this preset.", None);
    } else if !narrow && perm_text.is_empty() && !vm.permission_label.is_empty() {
        perm_hit = perm_hit.tip(&vm.permission_label, None);
    }
    button_face(scene, pal, pr, ButtonKind::Ghost.style(), Some(perm_hit));
    use crate::state::PermissionMode;
    let shield_icon = match vm.permission_mode {
        Some(PermissionMode::Plan) => IconId::Eye,
        Some(PermissionMode::SandboxAuto) => IconId::Box,
        Some(PermissionMode::FullAccess) => IconId::Shield,
        _ if vm.has_session_rules => IconId::ShieldCheck,
        _ => IconId::Shield,
    };
    let shield_ink = if matches!(vm.permission_mode, Some(PermissionMode::Plan)) { pal.active } else { pal.fg2 };
    scene.icon(shield_icon, Rect::new(pr.x + 8.0, cy - 8.0, 16.0, 16.0), shield_ink, ICON_STROKE);
    if !perm_text.is_empty() {
        scene.text(pr.x + 30.0, cy - ui_tm.line_height * 0.5, perm_text, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
    }
    if perm_chevron {
        scene.icon(IconId::ChevDown, Rect::new(pr.right() - 18.0, cy - 6.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
    }
    if vm.menu.as_ref().is_some_and(|m| m.kind == DeckMenuKind::Permission) {
        menu_anchor = Some((DeckMenuKind::Permission, pr));
    }
    lx = pr.right() + 4.0;

    // Launchpad-only Workspace capsule (`In place` / `Worktree`, git workspaces only)
    if vm.is_launchpad && !vm.team_launchpad && vm.workspace_git {
        let ws_label = if vm.workspace_worktree { "Worktree" } else { "In place" };
        let ws_text = if narrow { "" } else { ws_label };
        let ww = 8.0
            + 16.0
            + if ws_text.is_empty() {
                0.0
            } else {
                6.0 + measurer.measure_width(ws_text, ui_tm.size, false)
            }
            + 24.0;
        let wr = Rect::new(lx, button_y, ww, button_h);
        button_face(scene, pal, wr, ButtonKind::Ghost.style(), Some(control_hit("launchpad:workspace_menu", wr).tip(ws_label, None)));
        scene.icon(
            IconId::Branch,
            Rect::new(wr.x + 8.0, cy - 8.0, 16.0, 16.0),
            if vm.workspace_worktree { pal.active } else { pal.fg2 },
            ICON_STROKE,
        );
        if !ws_text.is_empty() {
            scene.text(
                wr.x + 30.0,
                cy - ui_tm.line_height * 0.5,
                ws_text,
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                None,
            );
        }
        scene.icon(
            IconId::ChevDown,
            Rect::new(wr.right() - 18.0, cy - 6.0, 12.0, 12.0),
            pal.fg2,
            ICON_STROKE,
        );
        if vm.menu.as_ref().is_some_and(|m| m.kind == DeckMenuKind::Workspace) {
            menu_anchor = Some((DeckMenuKind::Workspace, wr));
        }
        lx = wr.right() + 4.0;
    }

    if show_context_ruler {
        // `34×4` Context Ruler (hidden when narrow Launchpad shows workspace chip or long model name overflows)
        let ruler_btn = Rect::new(lx, button_y, 50.0, button_h);
        button_face(scene, pal, ruler_btn, ButtonKind::Ghost.style(), Some(control_hit("composer:usage_menu", ruler_btn)));
        let r_rect = Rect::new(ruler_btn.x + 8.0, cy - 2.0, 34.0, 4.0);
        context_ruler(scene, pal, r_rect, vm.context_fraction, vm.handoff_fraction, vm.handing_off);

        if vm.context_popover_open {
            overlays.context = Some(ruler_btn);
        }
    }

    // Right primary button: `Stop esc` / `Stop all` (inverted) OR `Send ↵` (accent)
    let rx = ctl.right() - 6.0;
    if vm.running && (!vm.is_team || vm.input_text.trim().is_empty()) {
        let stop_lbl = if vm.is_team { "Stop all" } else { "Stop" };
        let stop_lbl_w = measurer.measure_weighted(stop_lbl, ui_tm.size, false, FontWeight::Medium);
        let esc_w = 30.0;
        let sw = 31.0 + stop_lbl_w + if !show_keycap || vm.is_team { 10.0 } else { 6.0 + esc_w + 8.0 };
        let sr = Rect::new(rx - sw, button_y, sw, button_h);
        let stop_action = if vm.is_team { "team:stop_all" } else { "composer:stop" };
        let (_, fg) = button_face(scene, pal, sr, ButtonKind::Reversed.style(), Some(control_hit(stop_action, sr)));
        let sq_x = if narrow { sr.x + 14.0 } else { sr.x + 12.5 };
        scene.fill_rect(Rect::new(sq_x, cy - 3.5, 7.0, 7.0), fg, crate::tokens::R_CHIP * 0.25);
        let tx = sr.x + 31.0;
        scene.text(tx, cy - ui_tm.line_height * 0.5, stop_lbl, fg, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
        if show_keycap && !vm.is_team {
            let kx = tx + stop_lbl_w + 6.0;
            let kr = Rect::new(kx, cy - 9.0, esc_w, 18.0);
            crate::ui::keycap(scene, pal, kr, "esc", crate::ui::KeycapStyle::Reversed);
        }

        // `↵` hands the draft to the run now, `⌥↵` holds it until the run ends. While a queued
        // item is open, `↵` saves it back and `esc` drops the edit.
        let hints = if vm.queue_editing {
            vec![("esc".to_owned(), "cancel"), ("↵".to_owned(), "save")]
        } else if vm.queue_only {
            vec![("↵".to_owned(), "queue")]
        } else {
            vec![(vm.keys.chord("Alt+Enter"), "queue"), ("↵".to_owned(), "steer")]
        };
        if show_keycap && !vm.is_team && (vm.queue_editing || !vm.input_text.trim().is_empty()) {
            let mut hx = sr.x - 10.0;
            for (keys, word) in &hints {
                let kbd_w = 8.0 + measurer.measure_width(keys, meta_tm.size, true);
                let word_w = measurer.measure_width(word, ui_tm.size, false);
                hx -= word_w;
                scene.text(hx, cy - 9.0, *word, pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
                hx -= 6.0 + kbd_w;
                let kr = Rect::new(hx, cy - 8.0, kbd_w, 16.0);
                scene.stroke_rect(kr, pal.line, HAIRLINE, crate::tokens::R_CHIP - 2.0, false);
                scene.text(kr.x + 4.0, cy - 8.0, keys.as_str(), pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                hx -= 12.0;
            }
        }
    } else {
        let send_lbl = if vm.queue_editing { "Save" } else { "Send" };
        let team_icon_w = if vm.team_launchpad { 20.0 } else { 0.0 };
        let show_trailing = show_keycap || (!narrow && vm.send == SendState::Uploading);
        let sw = 12.0 + team_icon_w + measurer.measure_weighted(send_lbl, ui_tm.size, false, FontWeight::Medium)
            + if show_trailing { 8.0 + 18.0 + 8.0 } else { 12.0 };
        let sr = Rect::new(rx - sw, button_y, sw, button_h);
        if vm.is_team && vm.running {
            let stop = Rect::new(sr.x - button_h - 6.0, button_y, button_h, button_h);
            icon_button(scene, pal, stop, ButtonKind::Ghost.style(), IconId::Stop,
                control_hit("team:stop_all", stop), ("Stop all", None));
        }
        let armed = vm.send == SendState::Ready;
        let (_, white) = button_face(scene, pal, sr, ButtonKind::Primary.style().disabled(!armed),
            armed.then(|| control_hit("composer:send", sr)));
        if vm.team_launchpad {
            scene.icon(IconId::Team, Rect::new(sr.x + 10.0, cy - 7.0, 14.0, 14.0), white, ICON_STROKE);
        }
        scene.text(sr.x + 12.0 + team_icon_w, cy - ui_tm.line_height * 0.5, send_lbl, white, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
        if show_trailing {
            let kx = sr.x + 12.0 + team_icon_w + measurer.measure_weighted(send_lbl, ui_tm.size, false, FontWeight::Medium) + 8.0;
            let kr = Rect::new(kx, cy - 8.5, 18.0, 17.0);
            if vm.send == SendState::Uploading {
                scene.spinner(kr.x + 9.0, cy, 5.5, white.faded(0.85), (now_ms % 900) as f32 * 0.4);
            } else {
                scene.stroke_rect(kr, white.faded(0.32), HAIRLINE, crate::tokens::R_CHIP - 2.0, false);
                scene.text(kr.x + 5.5, cy - meta_tm.line_height * 0.5, "↵", white.faded(0.85), meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            }
        }
        match &vm.send {
            SendState::Ready => {}
            SendState::Uploading => block_hits(scene, sr, "composer:send_waiting"),
            SendState::Empty => block_hits(scene, sr, "composer:send_empty"),
            SendState::Blocked { reason } => {
                crate::ui::inert_with_tooltip(scene, sr, "composer:send_blocked", "composer:send_blocked", reason);
            }
        }
    }

    overlays.menu = menu_anchor;
    DeckRender { pulse_h, overlays }
}

/// Where the deck's floating surfaces anchor, drawn by `render_deck_overlays` after the tray.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeckOverlays {
    pub menu: Option<(DeckMenuKind, Rect)>,
    pub context: Option<Rect>,
}

/// What `render_command_deck` drew: the visible Pulse Bar height and the popover anchors.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeckRender {
    pub pulse_h: f32,
    pub overlays: DeckOverlays,
}

/// Draws the deck's menus and the context popover on the overlay layer, above the tray. Call it
/// after the tray, so a popover's hit regions come before a thumbnail's.
pub(crate) fn render_deck_overlays(
    app: &mut crate::app::VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    vm: &DeckViewModel,
    overlays: DeckOverlays,
    plates: &mut crate::ui::surface::Plates,
) {
    use crate::app::{PresenceKey as Key, PresenceSnapshot as Snapshot};
    use crate::workbench::SurfaceMotion;
    use vf_gpui::{motion::SpringSpec, scroll::ScrollAxes};

    let narrow = app.last_viewport.0 < crate::tokens::NARROW_BREAKPOINT;
    let blocked = app.has_modal_overlay() || (narrow && (app.panels.drawer_left_open || app.right_stage.is_drawer()));
    let context = overlays.context.filter(|_| !blocked).map(|rect| Snapshot::Context(rect, vm.context_popover.clone()));
    let model = overlays.menu.filter(|(kind, _)| !blocked && *kind == DeckMenuKind::Model)
        .and_then(|(_, rect)| vm.model_menu.clone().map(|menu| Snapshot::Model(rect, menu)));
    let deck = overlays.menu.filter(|_| !blocked).and_then(|(kind, rect)| {
        vm.menu.as_ref().filter(|menu| kind == menu.kind).map(|menu| Snapshot::Deck(rect, menu.clone()))
    });
    let touch = app.modality.coarse_pointer || scene.viewport_width() < crate::tokens::NARROW_BREAKPOINT;
    let switching = context.is_some() || model.is_some() || deck.is_some();
    let previous = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    for (key, snapshot) in [(Key::ContextPopover, context), (Key::ModelMenu, model), (Key::DeckMenu, deck)] {
        let snap_exit = snapshot.is_none() && (blocked || switching);
        app.sync_presence(key, snapshot, snap_exit, SpringSpec::OVERLAY);
        let Some(entry) = app.presence.get(&key) else { continue };
        let motion = SurfaceMotion::new(&entry, (0.0, 0.0), 4.0, false, scene);
        let first = plates.glass.len();
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        let model_scroll = motion.paint(scene, |scene| {
            match entry.snapshot {
                Snapshot::Context(anchor, popover) => {
                    if motion.open {
                        let hover = pal.hover.faded(scene.motion("composer:usage_menu").hover);
                        let selected = f32::from(pal.sel.a.saturating_sub(hover.a)) / f32::from(255 - hover.a);
                        let fill = Color::rgba(pal.sel.r, pal.sel.g, pal.sel.b, (selected * 255.0).round() as u8);
                        scene.fill_rect(*anchor, fill, R_DECK_BTN);
                    }
                    let first_hit = scene.hit_count();
                    render_context_popover(scene, pal, &measurer, *anchor, popover, plates);
                    if vm.is_team {
                        scene.retain_hits_from(first_hit, |hit| !matches!(hit.action.as_str(),
                            "composer:set_handoff" | "composer:handoff_now"));
                    }
                }
                Snapshot::Model(anchor, menu) => {
                    return Some(render_model_menu(scene, pal, &measurer, *anchor, menu, app.model_menu_scroll, touch, plates));
                }
                Snapshot::Deck(anchor, menu) => render_deck_menu(scene, pal, &measurer, *anchor, menu, touch, plates),
                _ => unreachable!(),
            }
            None
        });
        motion.plates(plates, first, scene.dpr());
        if motion.open && let Some((rect, max_scroll)) = model_scroll {
            app.register_scroll("model_menu", motion.rect(rect), ScrollAxes::Vertical,
                app.model_menu_scroll, max_scroll, true);
        }
    }
    scene.set_layer(previous);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck_tray::DeckTrayState;
    use vf_gpui::theme::ThemeMode;

    struct FixedMeasurer;

    impl TextMeasurer for FixedMeasurer {
        fn measure_width(&self, text: &str, size: f32, _mono: bool) -> f32 {
            text.chars().count() as f32 * size * 0.55
        }

        fn measure_weighted(&self, text: &str, size: f32, mono: bool, _weight: FontWeight) -> f32 {
            self.measure_width(text, size, mono)
        }
    }

    fn composer_rect_for_tray(tray_h: f32) -> Rect {
        let pal = Palette2026::for_mode(ThemeMode::Dark);
        let stage = Rect::new(232.0, 40.0, 1048.0, 760.0);
        let base_rect = bottom_deck_rect(stage, &PulseState::Idle, false);
        let deck_rect = DeckTrayState::apply_to_deck_rect(base_rect, tray_h);
        let vm = DeckViewModel {
            pulse: PulseState::Idle,
            keys: Keycaps::default(),
            input_text: String::new(),
            placeholder: "Ask, or type / for commands".to_owned(),
            running: false,
            is_team: false,
            team_launchpad: false,
            reply_bound: false,
            wider_project_guards: false,
            recipient_label: None,
            recipient_flash: 0.0,
            model_name: "Qwen3.8-27B".to_owned(),
            model_effort: Some("High".to_owned()),
            model_residency: Some(ModelResidency::Hot {
                context_label: "1M".to_owned(),
            }),
            show_model_controls: true,
            permission_label: "Ask".to_owned(),
            permission_mode: Some(crate::state::PermissionMode::Ask),
            has_session_rules: false,
            context_fraction: 0.25,
            handoff_fraction: 0.6,
            handing_off: false,
            context_popover_open: false,
            context_popover: ContextPopover::default(),
            menu: None,
            model_menu: None,
            send: SendState::Ready,
            focused: false,
            drop_target: false,
            disabled: false,
            is_launchpad: false,
            workspace_git: false,
            workspace_worktree: false,
            border_pulse: 0.0,
            queue_editing: false,
            queue_only: false,
            input_extra_h: 0.0,
        };
        let mut scene = SceneBuilder::new(1280.0, 800.0, 1.0);
        render_command_deck(
            &mut scene,
            &pal,
            &FixedMeasurer,
            stage,
            deck_rect,
            tray_h,
            &vm,
            false,
            1_000,
            false,
        );
        let frame = scene.finish();
        let Some(anchor) = frame.dom_anchors.iter().find(|a| a.id == "vf-composer") else {
            panic!("vf-composer anchor missing");
        };
        anchor.rect
    }

    fn running_frame(input: &str) -> vf_gpui::scene::SceneFrame {
        deck_frame(input, true, false)
    }

    fn deck_frame(input: &str, running: bool, queue_editing: bool) -> vf_gpui::scene::SceneFrame {
        deck_frame_with(input, running, queue_editing, false)
    }

    fn deck_frame_with(input: &str, running: bool, queue_editing: bool, queue_only: bool) -> vf_gpui::scene::SceneFrame {
        render_test_deck(input, running, queue_editing, queue_only, false).0
    }

    fn render_test_deck(input: &str, running: bool, queue_editing: bool, queue_only: bool, coarse: bool) -> (vf_gpui::scene::SceneFrame, DeckRender) {
        let stage = if coarse { Rect::new(0.0, 44.0, 390.0, 800.0) } else { Rect::new(232.0, 40.0, 1048.0, 760.0) };
        render_test_deck_in(input, running, queue_editing, queue_only, coarse, coarse, stage, "Qwen3.8-27B")
    }

    fn render_test_deck_in(input: &str, running: bool, queue_editing: bool, queue_only: bool, coarse: bool, narrow: bool, stage: Rect, model_name: &str) -> (vf_gpui::scene::SceneFrame, DeckRender) {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let pulse = if running {
            PulseState::Decoding {
                tok_s: Some(40.0),
                sparkline: vec![40.0; 8],
                cached_percent: Some(90),
                prefill_tok_s: Some(2_000.0),
                elapsed_s: 3.0,
            }
        } else {
            PulseState::Idle
        };
        let mut deck_rect = bottom_deck_rect(stage, &pulse, narrow);
        if coarse {
            let extra = if running { 8.0 } else { 4.0 };
            deck_rect.y -= extra;
            deck_rect.h += extra;
        }
        let vm = DeckViewModel {
            pulse,
            keys: Keycaps::default().with_hover(!coarse),
            input_text: input.to_owned(),
            placeholder: "Steer or queue".to_owned(),
            running,
            is_team: false,
            team_launchpad: false,
            reply_bound: false,
            wider_project_guards: false,
            recipient_label: None,
            recipient_flash: 0.0,
            model_name: model_name.to_owned(),
            model_effort: Some("High".to_owned()),
            model_residency: Some(ModelResidency::Cold),
            show_model_controls: true,
            permission_label: "Ask".to_owned(),
            permission_mode: Some(crate::state::PermissionMode::Ask),
            context_fraction: 0.2,
            handoff_fraction: 0.6,
            handing_off: false,
            context_popover_open: false,
            context_popover: ContextPopover::default(),
            menu: None,
            model_menu: None,
            send: SendState::Ready,
            focused: false,
            drop_target: false,
            disabled: false,
            has_session_rules: false,
            is_launchpad: false,
            workspace_git: false,
            workspace_worktree: false,
            border_pulse: 0.0,
            queue_editing,
            queue_only,
            input_extra_h: 0.0,
        };
        let mut scene = SceneBuilder::new(stage.right(), stage.bottom(), 1.0);
        let drawn = render_command_deck_with_pointer(&mut scene, &pal, &FixedMeasurer, stage, deck_rect, 0.0, &vm, false, 1_000, narrow, coarse);
        (scene.finish(), drawn)
    }

    #[test]
    fn touch_composer_stays_above_controls_when_the_pulse_opens() {
        let (idle, idle_deck) = render_test_deck("", false, false, false, true);
        let (running, running_deck) = render_test_deck("", true, false, false, true);
        assert_eq!(idle_deck.pulse_h, 0.0);
        assert_eq!(running_deck.pulse_h, 32.0);
        let composer = |frame: &vf_gpui::scene::SceneFrame| {
            frame.dom_anchors.iter().find(|a| a.id == "vf-composer").unwrap().rect
        };
        let controls = running.hit_regions.iter().find(|h| h.action == "composer:attach").unwrap().rect;
        assert!(composer(&running).bottom() <= controls.y);
        assert_eq!(composer(&running), composer(&idle));
    }

    fn texts(frame: &vf_gpui::scene::SceneFrame) -> Vec<(f32, String)> {
        frame
            .commands
            .iter()
            .filter_map(|c| match c {
                vf_gpui::scene::DrawCommand::Text { x, text, .. } => Some((*x, text.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn deck_fits_controls_to_the_measured_column_width() {
        let model = "Qwen3.8-27B";
        let long_model = "long-model-name-".repeat(8);
        for (stage_w, coarse, running, model_name, full_name, effort, ruler, permission) in [
            (408.0, false, false, model, true, false, false, false),
            (320.0, false, true, model, true, false, false, false),
            (408.0, true, true, model, true, false, false, false),
            (438.0, true, true, model, true, false, false, true),
            (478.0, true, true, model, true, false, true, true),
            (1048.0, false, true, model, true, true, true, true),
            (788.0, false, true, long_model.as_str(), false, false, true, true),
        ] {
            let stage = Rect::new(232.0, 40.0, stage_w, 728.0);
            let (frame, _) = render_test_deck_in("", running, false, false, coarse, false, stage, model_name);
            let text = texts(&frame);
            let has_text = |label| text.iter().any(|(_, s)| s == label);
            let hit = |action| frame.hit_regions.iter().find(|hit| hit.action == action);
            assert_eq!(has_text(model_name), full_name, "width {stage_w}");
            if !full_name {
                assert!(text.iter().any(|(_, s)| s.ends_with('…') && model_name.starts_with(s.trim_end_matches('…'))));
            }
            assert_eq!(has_text("High"), effort, "width {stage_w}");
            assert_eq!(hit("composer:usage_menu").is_some(), ruler, "width {stage_w}");
            assert_eq!(has_text("Ask"), permission, "width {stage_w}");
            let perm = hit("composer:perm_menu").unwrap().rect;
            assert!(hit("composer:model_menu").unwrap().rect.right() < perm.x);
            let primary = if running { "composer:stop" } else { "composer:send" };
            assert!(perm.right() < hit(primary).unwrap().rect.x);
            if !permission {
                assert_eq!(frame.tooltips["composer:perm_menu"].label, "Ask");
            }
            if coarse {
                assert!(perm.w >= 44.0 && perm.h >= 44.0);
            }
        }
    }

    #[test]
    fn running_deck_hints_enter_steers_and_option_enter_queues_only_while_typing() {
        let typing = running_frame("keep the timeout");
        let t = texts(&typing);
        let x_of = |word: &str| t.iter().find(|(_, s)| s == word).map(|(x, _)| *x);
        let (Some(steer), Some(queue), Some(stop)) = (x_of("steer"), x_of("queue"), x_of("Stop")) else {
            panic!("hints missing: {t:?}");
        };
        assert!(steer < queue && queue < stop, "`↵ steer` then `⌥↵ queue` left of Stop");
        assert!(!t.iter().any(|(_, s)| s.contains("⌥↵ steer")));
        let deck_ctl = Rect::new(0.0, 740.0, 1280.0, 60.0);
        crate::ui::assert_chrome_copy_whitelist(&typing, Some(deck_ctl), &["Qwen3.8-27B", "High", "Ask"], &["Stop", "steer", "queue"]);

        let empty = texts(&running_frame(""));
        assert!(!empty.iter().any(|(_, s)| s == "steer" || s == "queue"), "no key hints for an empty draft");
        assert!(empty.iter().any(|(_, s)| s == "Steer or queue"));
    }

    #[test]
    fn a_run_that_cannot_be_steered_hints_only_enter_queue() {
        let t = texts(&deck_frame_with("keep the timeout", true, false, true));
        let words: Vec<&str> = t.iter().map(|(_, s)| s.as_str()).collect();
        assert!(words.contains(&"queue") && words.contains(&"↵"), "{words:?}");
        assert!(!words.contains(&"steer") && !words.iter().any(|w| w.contains('⌥')), "{words:?}");
    }

    #[test]
    fn an_open_queue_edit_hints_save_and_cancel_and_the_idle_button_saves() {
        let editing = texts(&deck_frame("edited follow up", true, true));
        let words: Vec<&str> = editing.iter().map(|(_, s)| s.as_str()).collect();
        assert!(words.contains(&"save") && words.contains(&"cancel"), "{words:?}");
        assert!(!words.contains(&"steer") && !words.contains(&"queue"));
        let idle = texts(&deck_frame("edited follow up", false, true));
        assert!(idle.iter().any(|(_, s)| s == "Save") && !idle.iter().any(|(_, s)| s == "Send"));
    }

    #[test]
    fn composer_anchor_stays_fixed_when_tray_expands() {
        let rect_empty = composer_rect_for_tray(0.0);
        let rect_expanded = composer_rect_for_tray(88.0);
        assert_eq!(rect_empty, rect_expanded);
    }
}
