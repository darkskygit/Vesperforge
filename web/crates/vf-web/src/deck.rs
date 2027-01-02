use vf_gpui::anchor::DomAnchor;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::deck_popovers::{
    ContextPopover, ModelMenu, render_context_popover, render_deck_menu, render_model_menu,
};
use crate::launchpad::ModelResidency;
use crate::pulse::{PulseState, render_pulse_bar};
use crate::tokens::{
    DECK_BOTTOM_GAP, DECK_BOTTOM_GAP_NARROW, DECK_FADE_H, Palette2026, R_DECK, R_DECK_BTN,
    RectExt, TypeRole, single_axis_bounds, truncate_end,
};
use crate::ui::{
    ButtonHit, ButtonKind, ButtonLeading, ButtonSpec, ButtonStyle, ButtonTrailing, KEYCAP_H, button_face, icon_button,
    keycap_width, label_in,
};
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
    /// Label of the primary key while a run works and can take the draft: `Steer`, `Queue` or
    /// `Save`. `None` keeps `Stop` in solo mode or `Send` in team mode.
    pub run_send: Option<&'static str>,
    /// A pending approval on a solo deck, and what `↵` does with it.
    pub approval: DeckApproval,
    /// Height the text area grows by for a draft that wraps to more lines.
    pub input_extra_h: f32,
    /// The draft can take files: every editable deck, not a read only view.
    pub attachable: bool,
}

/// Gap between the parts of a regular button, the room a label adds besides its own width.
const LABEL_GAP: f32 = 6.0;
/// Width of the context ruler button.
const RULER_W: f32 = 50.0;
/// Space after the model and permission buttons. Tight buttons sit closer, so a model name is cut only when they
/// still leave it too little room.
fn control_space(tight: bool) -> f32 {
    if tight { 1.0 } else { 4.0 }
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

/// A pending approval on a solo deck. The primary key stays `Stop` so the draft never steers past it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeckApproval {
    #[default]
    None,
    /// The first `↵` with a draft moves the focus to `Deny and steer` and sends nothing.
    Waiting,
    /// `Deny and steer` has the focus: the next `↵` denies the call and then steers.
    DenyAndSteer,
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
    /// The last row of an empty conversation's permission menu, which switches between a team and
    /// a single agent. It sits under its own rule, has no check column and wraps its detail.
    pub switch: bool,
}

/// A menu opened from a deck control. It opens above the control.
#[derive(Clone, Debug, PartialEq)]
pub struct DeckMenu {
    pub kind: DeckMenuKind,
    pub items: Vec<DeckMenuItem>,
    pub session_rules: Vec<vf_harness_proto::events::SessionRuleView>,
}

/// Width of the floating bottom Command Deck in a stage of `stage_w`.
pub(crate) fn bottom_deck_width(stage_w: f32, narrow: bool) -> f32 {
    if narrow {
        (stage_w - 20.0).max(260.0)
    } else {
        single_axis_bounds(0.0, stage_w, narrow).1
    }
}

/// Computes the floating bottom Command Deck rect.
pub fn bottom_deck_rect(stage: Rect, pulse: &PulseState, narrow: bool) -> Rect {
    let (axis_x, _) = single_axis_bounds(stage.x, stage.w, narrow);
    let deck_w = bottom_deck_width(stage.w, narrow);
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
) -> DeckRender {
    render_command_deck_with_pointer(scene, pal, measurer, stage, deck_rect, tray_h, vm,
        draw_fade_scrim, now_ms, false)
}

/// A deck this wide or narrower shows its short forms: the workspace button without its label, a
/// shorter recipient and the permission label only when the model name keeps its room. A wider
/// deck always shows the permission label, because it is the one safety fact on the row.
pub(crate) const COMPACT_DECK_W: f32 = 480.0;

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
    coarse: bool,
) -> DeckRender {
    let compact = deck_rect.w <= COMPACT_DECK_W;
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
        render_pulse_bar(scene, pal, measurer, &vm.pulse, pulse_rect, now_ms, vm.keys);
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
    // A tight button keeps the full row height as its target.
    let row_hit = |action, rect, tight: bool| ButtonHit {
        target: (coarse || tight).then_some(rect), ..ButtonHit::new(action, "")
    };
    let button_y = ctl.y + if coarse { 0.0 } else { 2.0 };
    let cy = button_y + button_h * 0.5;
    let ui_tm = TypeRole::Ui.metrics();
    let mut lx = ctl.x + 6.0;

    // `[+]` attach button (`28x28`)
    let plus_r = Rect::new(lx, button_y, 28.0, button_h);
    let mut menu_anchor: Option<(DeckMenuKind, Rect)> = None;
    if vm.attachable {
        icon_button(scene, pal, plus_r, ButtonKind::Ghost.style(), IconId::Plus,
            control_hit("composer:attach", Rect::new(plus_r.right() + 2.0 - button_h, button_y, button_h, button_h)),
            ("Attach files", None));
        lx = plus_r.right() + 2.0;
    }

    let ghost = ButtonKind::Ghost.style();
    let mut show_keycap = !vm.keys.hide_shortcuts;
    let perm_chevron = !vm.is_team && !(vm.team_launchpad && compact);
    use crate::state::PermissionMode;
    let shield_icon = match vm.permission_mode {
        Some(PermissionMode::Plan) => IconId::Eye,
        Some(PermissionMode::SandboxAuto) => IconId::Box,
        Some(PermissionMode::FullAccess) => IconId::Shield,
        _ if vm.has_session_rules => IconId::ShieldCheck,
        _ => IconId::Shield,
    };
    let shield_ink = if matches!(vm.permission_mode, Some(PermissionMode::Plan)) { pal.active } else { pal.fg2 };
    let perm_base = ButtonSpec::new(ghost, "").ink(pal.fg1)
        .leading(ButtonLeading::Icon { id: shield_icon, color: Some(shield_ink), size: 16.0 });
    let perm_base = if perm_chevron { perm_base.trailing(ButtonTrailing::Chevron) } else { perm_base };
    let mut perm_spec = ButtonSpec { text: vm.permission_label.as_str(), ..perm_base };
    // Give the model name room before showing effort or the context ruler.
    let mut show_context_ruler =
        if vm.is_team {
            vm.context_popover.window.is_some()
        } else {
            !vm.team_launchpad && vm.show_model_controls && !(compact && vm.is_launchpad && vm.workspace_git)
        };
    let send_lbl = vm.run_send.unwrap_or(if vm.queue_editing { "Save" } else { "Send" });
    let stop_lbl = if vm.is_team { "Stop all" } else { "Stop" };
    let uploading = vm.send == SendState::Uploading;
    let armed = vm.send == SendState::Ready;
    let primary_spec = |running: bool, show_keycap: bool| if running {
        let spec = ButtonSpec::new(ButtonKind::Reversed.style(), stop_lbl).leading(ButtonLeading::StopSquare);
        if show_keycap && !vm.is_team { spec.trailing(ButtonTrailing::Keycap("esc")) } else { spec }
    } else {
        let spec = ButtonSpec::new(ButtonKind::Primary.style().disabled(!armed), send_lbl);
        let spec = if vm.team_launchpad {
            spec.leading(ButtonLeading::Icon { id: IconId::Team, color: None, size: 14.0 })
        } else {
            spec
        };
        if uploading && (show_keycap || !compact) {
            spec.trailing(ButtonTrailing::Spinner { phase_deg: (now_ms % 900) as f32 * 0.4, radius: 5.5 })
        } else if show_keycap && !uploading {
            spec.trailing(ButtonTrailing::Keycap("↵"))
        } else {
            spec
        }
    };
    // A draft the run can take makes its key primary and moves stop to an icon on its left. A
    // pending approval keeps `Stop`, so `↵` never steers past the card.
    let model_leading = match vm.model_residency {
        Some(ModelResidency::Hot { .. }) => Some(ButtonLeading::Dot(pal.green)),
        Some(ModelResidency::Loading { .. }) => Some(ButtonLeading::HalfDot(pal.activity)),
        Some(ModelResidency::Cold) => Some(ButtonLeading::HollowDot(pal.fg3)),
        None => None,
    };
    let model_base = ButtonSpec::new(ghost, "").ink(pal.fg1).trailing(ButtonTrailing::Chevron);
    let model_base = match model_leading {
        Some(leading) => model_base.leading(leading),
        None => model_base,
    };
    // A coarse pointer keeps at least 8 px between the stop icon and the key.
    let stop_gap = if coarse { 8.0 } else { 6.0 };
    // The key and the stop icon fit beside the tight model button with 48 px of its name and the
    // collapsed permission button. A narrower row keeps `Stop`.
    let steer_room = || {
        let tight = |spec: ButtonSpec<'_>| ButtonSpec { style: spec.style.compact(), ..spec }.width(measurer);
        let key = ButtonSpec::new(ButtonKind::Primary.style(), vm.run_send.unwrap_or_default()).width(measurer);
        !vm.show_model_controls
            || lx + tight(model_base) + LABEL_GAP + 48.0 + control_space(true) + tight(perm_base) + 8.0 + button_h + stop_gap + key + 6.0
                <= ctl.right()
    };
    let draft = !vm.input_text.trim().is_empty();
    let stopping = if vm.is_team {
        vm.running && !(draft || armed)
    } else {
        vm.approval != DeckApproval::None || vm.running && !(draft && vm.run_send.is_some() && steer_room())
    };
    let side_stop = if vm.running && !stopping { button_h + stop_gap } else { 0.0 };
    if let Some(rcpt) = &vm.recipient_label {
        let non_lead = !vm.reply_bound && rcpt != "@Lead";
        let label_ink = if non_lead { pal.accent_ink } else { pal.fg1 };
        let flash = vm.recipient_flash;
        let selected = vm.reply_bound || non_lead || flash > 0.0;
        let mut recipient_palette = *pal;
        if vm.reply_bound || non_lead {
            recipient_palette.sel = pal.accent_soft;
        } else if flash > 0.0 {
            recipient_palette.sel = pal.accent_soft.faded(flash);
        }
        let base = ButtonSpec::new(ButtonStyle { selected, ..ghost }, "").ink(label_ink).weight(FontWeight::Medium);
        let base = if vm.reply_bound {
            base.leading(ButtonLeading::Icon { id: IconId::Reply, color: Some(pal.active), size: 12.0 })
                .trailing(ButtonTrailing::Icon { id: IconId::X, color: Some(pal.fg2) })
        } else {
            base.trailing(ButtonTrailing::Chevron)
        };
        let overhead = base.width(measurer) + LABEL_GAP;
        // The recipient leaves room for the permission selector and the primary button.
        let keep_perm_w = if compact { perm_base.width(measurer) } else { perm_spec.width(measurer) };
        let min_right = 6.0 + primary_spec(stopping, false).width(measurer) + side_stop + 8.0;
        let max_w = (ctl.right() - min_right - lx - 4.0 - keep_perm_w)
            .min(if compact { 146.0 } else { 248.0 }).max(overhead);
        let label = truncate_end(measurer, rcpt, ui_tm.size, false, FontWeight::Medium, max_w - overhead);
        let rw = overhead + measurer.measure_width(&label, ui_tm.size, false, FontWeight::Medium);
        let rr = Rect::new(lx, button_y, rw, button_h);
        let hit = if vm.reply_bound {
            control_hit("team:cancel_reply", rr).tip("Cancel reply", None)
        } else {
            menu_anchor = Some((DeckMenuKind::Recipient, rr));
            control_hit("team:recipient_menu", rr)
        };
        ButtonSpec { text: &label, ..base }.render(scene, if selected { &recipient_palette } else { pal }, measurer, rr, Some(hit));
        lx = rr.right() + 4.0;
    }

    let ws_label = if vm.workspace_worktree { "Worktree" } else { "In place" };
    let ws_spec = ButtonSpec::new(ghost, if compact { "" } else { ws_label }).ink(pal.fg1)
        .leading(ButtonLeading::Icon { id: IconId::Branch, color: Some(if vm.workspace_worktree { pal.active } else { pal.fg2 }), size: 16.0 })
        .trailing(ButtonTrailing::Chevron);
    let show_workspace = vm.is_launchpad && !vm.team_launchpad && vm.workspace_git;
    let mut tight_row = false;
    if !vm.is_team && vm.show_model_controls {
        let primary_width = |show_keycap| primary_spec(stopping, show_keycap).width(measurer) + side_stop;
        let ws_w_est = if show_workspace { ws_spec.width(measurer) + 4.0 } else { 0.0 };
        let eff_text = vm.model_effort.as_deref().unwrap_or("");
        let full_nm_w = measurer.measure_width(&vm.model_name, ui_tm.size, false, FontWeight::Regular);
        // Lays out the model button, the permission button and the ruler with regular or tight padding.
        let fit = |tight: bool| {
            let style_of = |style: ButtonStyle| if tight { style.compact() } else { style };
            let space = control_space(tight);
            let model_base = ButtonSpec { style: style_of(model_base.style), ..model_base };
            let perm_base = ButtonSpec { style: style_of(perm_base.style), ..perm_base };
            let mut perm_spec = ButtonSpec { style: style_of(perm_spec.style), ..perm_spec };
            let mut show_context_ruler = show_context_ruler;
            let mut show_keycap = show_keycap;
            let model_space = |perm_w: f32, show_keycap| {
                let left_limit = ctl.right() - 6.0 - primary_width(show_keycap) - 8.0;
                (left_limit - lx - perm_w - space - ws_w_est - space).max(0.0)
            };
            let ruler_need = if show_context_ruler { RULER_W } else { 0.0 };
            if compact {
                // A compact deck starts from its short row and adds the permission label, then the
                // keycap, only while the model name and the context ruler, which opens hand off,
                // keep their room.
                let need = model_base.width(measurer) + LABEL_GAP + full_nm_w + ruler_need;
                let labeled = perm_spec;
                let keyboard = show_keycap;
                perm_spec = if need <= model_space(labeled.width(measurer), false) { labeled } else { perm_base };
                show_keycap = keyboard && need <= model_space(perm_spec.width(measurer), true);
            }
            let mut avail_model_and_ruler = model_space(perm_spec.width(measurer), show_keycap);
            let with_effort = if eff_text.is_empty() { model_base } else { model_base.detail(eff_text, pal.fg3) };
            let show_effort = ButtonSpec { text: &vm.model_name, ..with_effort }.width(measurer) + ruler_need <= avail_model_and_ruler;
            let model_base = if show_effort { with_effort } else { model_base };
            // Width of the model button around its name: everything but the name and the gap before it.
            let model_overhead = model_base.width(measurer) + LABEL_GAP;
            let model_need = model_overhead + full_nm_w.min(120.0);
            if !compact && model_need > avail_model_and_ruler {
                show_context_ruler = false;
                if show_keycap && model_need > avail_model_and_ruler {
                    show_keycap = false;
                    avail_model_and_ruler = model_space(perm_spec.width(measurer), show_keycap);
                }
            }
            let ruler_need = if show_context_ruler { RULER_W } else { 0.0 };
            let (shown_model_name, nm_w) = if model_overhead + full_nm_w + ruler_need <= avail_model_and_ruler {
                (vm.model_name.clone(), full_nm_w)
            } else if model_overhead + full_nm_w <= avail_model_and_ruler {
                show_context_ruler = false;
                (vm.model_name.clone(), full_nm_w)
            } else if show_context_ruler && (avail_model_and_ruler - model_overhead - RULER_W) >= 48.0 {
                let max_nm = avail_model_and_ruler - model_overhead - RULER_W;
                let clipped = crate::tokens::truncate_end(measurer, &vm.model_name, ui_tm.size, false, FontWeight::Regular, max_nm);
                let w = measurer.measure_width(&clipped, ui_tm.size, false, FontWeight::Regular).min(max_nm);
                (clipped, w)
            } else {
                show_context_ruler = false;
                let min_nm = if compact { 48.0 } else { 0.0 };
                let max_nm = (avail_model_and_ruler - model_overhead).max(min_nm);
                let clipped = crate::tokens::truncate_end(measurer, &vm.model_name, ui_tm.size, false, FontWeight::Regular, max_nm);
                let w = measurer.measure_width(&clipped, ui_tm.size, false, FontWeight::Regular).min(max_nm);
                (clipped, w)
            };
            (model_base, model_overhead, perm_spec, show_context_ruler, show_keycap, shown_model_name, nm_w, tight)
        };
        // Tight padding wins when it keeps the full name, or keeps the ruler beside it.
        let regular = fit(false);
        let (model_base, model_overhead, fitted_perm, fitted_ruler, fitted_keycap, shown_model_name, nm_w, tight) =
            if regular.5 == vm.model_name && regular.3 {
                regular
            } else {
                let tight = fit(true);
                if regular.5 == vm.model_name && !(tight.5 == vm.model_name && tight.3) { regular } else { tight }
            };
        perm_spec = fitted_perm;
        show_context_ruler = fitted_ruler;
        show_keycap = fitted_keycap;
        tight_row = tight;
        let mr = Rect::new(lx, button_y, model_overhead + nm_w, button_h);
        ButtonSpec { text: &shown_model_name, ..model_base }.render(scene, pal, measurer, mr,
            Some(row_hit("composer:model_menu", mr, tight_row)));
        if vm.model_menu.is_some() {
            menu_anchor = Some((DeckMenuKind::Model, mr));
        }
        lx = mr.right() + control_space(tight_row);
    }

    // A row without model controls gives way in order until it clears the primary button. A wide
    // row keeps the permission label and drops the ruler, then the keycap. A compact row drops the
    // permission label and the keycap, then the ruler.
    if vm.is_team || !vm.show_model_controls {
        let ws_w = if show_workspace { ws_spec.width(measurer) + 4.0 } else { 0.0 };
        let fits = |perm: &ButtonSpec<'_>, keycap: bool, ruler: bool| {
            let ruler_w = if ruler { RULER_W + control_space(tight_row) } else { 0.0 };
            lx + perm.width(measurer) + control_space(tight_row) + ws_w + ruler_w
                <= ctl.right() - 6.0 - primary_spec(stopping, keycap).width(measurer) - side_stop - 8.0
        };
        if compact {
            if !fits(&perm_spec, show_keycap, show_context_ruler) {
                perm_spec = perm_base;
            }
            show_keycap = show_keycap && fits(&perm_spec, true, show_context_ruler);
            show_context_ruler = show_context_ruler && fits(&perm_spec, show_keycap, true);
        } else {
            show_context_ruler = show_context_ruler && fits(&perm_spec, show_keycap, true);
            show_keycap = show_keycap && fits(&perm_spec, true, show_context_ruler);
        }
    }

    // Permission selector (`👁 Plan ▾`, `🛡 Ask ▾`, `📦 Sandbox auto ▾`, `🛡 Full access ▾` or `🛡 Workspace write ▾`)
    let pr = Rect::new(lx, button_y, perm_spec.width(measurer), button_h);
    let mut perm_hit = row_hit("composer:perm_menu", pr, tight_row);
    if vm.wider_project_guards {
        perm_hit = perm_hit.tip("Project guards allow wider access than this preset.", None);
    } else if perm_spec.text.is_empty() && !vm.permission_label.is_empty() {
        perm_hit = perm_hit.tip(&vm.permission_label, None);
    }
    perm_spec.render(scene, pal, measurer, pr, Some(perm_hit));
    if vm.menu.as_ref().is_some_and(|m| m.kind == DeckMenuKind::Permission) {
        menu_anchor = Some((DeckMenuKind::Permission, pr));
    }
    lx = pr.right() + control_space(tight_row);
    // Right edge of the last control on the left, which the key hints must clear.
    let mut left_end = pr.right();

    // Launchpad-only Workspace capsule (`In place` / `Worktree`, git workspaces only)
    if show_workspace {
        let wr = Rect::new(lx, button_y, ws_spec.width(measurer), button_h);
        ws_spec.render(scene, pal, measurer, wr, Some(control_hit("launchpad:workspace_menu", wr).tip(ws_label, None)));
        if vm.menu.as_ref().is_some_and(|m| m.kind == DeckMenuKind::Workspace) {
            menu_anchor = Some((DeckMenuKind::Workspace, wr));
        }
        lx = wr.right() + 4.0;
        left_end = wr.right();
    }

    if show_context_ruler {
        // `34×4` Context Ruler (hidden when a compact Launchpad shows the workspace chip or a long model name overflows)
        let ruler_btn = Rect::new(lx, button_y, RULER_W, button_h);
        left_end = ruler_btn.right();
        button_face(scene, pal, ruler_btn, ghost, Some(control_hit("composer:usage_menu", ruler_btn)));
        let r_rect = ruler_btn.centered(34.0, 4.0);
        context_ruler(scene, pal, r_rect, vm.context_fraction, vm.handoff_fraction, vm.handing_off);

        if vm.context_popover_open {
            overlays.context = Some(ruler_btn);
        }
    }

    // Right primary button: `Stop esc` / `Stop all` (inverted) OR `Send ↵`, `Steer ↵` or `Queue ↵` (accent)
    let rx = ctl.right() - 6.0;
    let primary = primary_spec(stopping, show_keycap);
    let sr_w = primary.width(measurer);
    let sr = Rect::new(rx - sr_w, button_y, sr_w, button_h);
    let stop_action = if vm.is_team { "team:stop_all" } else { "composer:stop" };
    // Key hints left of the stop keys. `⌥↵` holds a draft until the run ends. While a queued item is
    // open, `esc` drops the edit. Once `Deny and steer` has the focus, `↵` denies and steers.
    let hints: &[(String, &str)] = &if vm.approval == DeckApproval::DenyAndSteer {
        vec![("↵".to_owned(), "deny and steer")]
    } else if stopping || vm.is_team {
        Vec::new()
    } else if vm.queue_editing {
        vec![("esc".to_owned(), "cancel")]
    } else if vm.run_send == Some("Steer") {
        vec![(vm.keys.chord("Alt+Enter"), "queue")]
    } else {
        Vec::new()
    };
    let hints_w = hints.iter()
        .map(|(keys, word)| keycap_width(measurer, keys) + 6.0 + measurer.measure_width(word, ui_tm.size, false, FontWeight::Regular))
        .sum::<f32>() + 12.0 * hints.len().saturating_sub(1) as f32;
    let hints_right = sr.x - side_stop - 10.0;
    if show_keycap && !hints.is_empty() && hints_right - hints_w >= left_end + 8.0 {
        let mut hx = hints_right;
        for (keys, word) in hints {
            let kbd_w = keycap_width(measurer, keys);
            let word_w = measurer.measure_width(word, ui_tm.size, false, FontWeight::Regular);
            hx -= word_w;
            label_in(scene, Rect::new(hx, button_y, word_w, button_h), *word, pal.fg3, ui_tm,
                FontWeight::Regular, TextAlign::Left);
            hx -= 6.0 + kbd_w;
            crate::ui::keycap(scene, pal, Rect::new(hx, cy - KEYCAP_H * 0.5, kbd_w, KEYCAP_H), keys,
                crate::ui::KeycapStyle::Default);
            hx -= 12.0;
        }
    }
    if stopping {
        primary.render(scene, pal, measurer, sr, Some(control_hit(stop_action, sr)));

    } else {
        if vm.running {
            let stop = Rect::new(sr.x - button_h - stop_gap, button_y, button_h, button_h);
            icon_button(scene, pal, stop, ghost, IconId::Stop, control_hit(stop_action, stop), (stop_lbl, (!vm.is_team).then_some("esc")));
        }
        primary.render(scene, pal, measurer, sr, armed.then(|| control_hit("composer:send", sr)));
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

    let blocked = app.has_modal_overlay() || app.current_panes().has_overlay_drawer();
    let context = overlays.context.filter(|_| !blocked).map(|rect| Snapshot::Context(rect, vm.context_popover.clone()));
    let model = overlays.menu.filter(|(kind, _)| !blocked && *kind == DeckMenuKind::Model)
        .and_then(|(_, rect)| vm.model_menu.clone().map(|menu| Snapshot::Model(rect, menu)));
    let deck = overlays.menu.filter(|_| !blocked).and_then(|(kind, rect)| {
        vm.menu.as_ref().filter(|menu| kind == menu.kind).map(|menu| Snapshot::Deck(rect, menu.clone()))
    });
    let touch = app.modality.coarse_pointer;
    let switching = context.is_some() || model.is_some() || deck.is_some();
    let previous = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    for (key, snapshot) in [(Key::ContextPopover, context), (Key::ModelMenu, model), (Key::DeckMenu, deck)] {
        let snap_exit = snapshot.is_none() && (blocked || switching);
        app.sync_presence(key, snapshot, snap_exit, SpringSpec::OVERLAY);
        let Some(entry) = app.presence.get(&key) else { continue };
        let motion = SurfaceMotion::new(&entry, (0.0, 0.0), 4.0, false, scene);
        let first = plates.floats.len();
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
        fn measure_width(&self, text: &str, size: f32, _mono: bool, _weight: FontWeight) -> f32 {
            text.chars().count() as f32 * size * 0.55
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
            run_send: None,
            approval: crate::deck::DeckApproval::None,
            input_extra_h: 0.0,
            attachable: true,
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
        render_test_deck_at(input, running, queue_editing, queue_only, coarse, narrow, stage, model_name, 1.0, "Ask", &|_| {})
    }

    #[allow(clippy::too_many_arguments)]
    fn render_test_deck_at(input: &str, running: bool, queue_editing: bool, queue_only: bool, coarse: bool, narrow: bool, stage: Rect, model_name: &str, dpr: f32, permission: &str, tweak: &dyn Fn(&mut DeckViewModel)) -> (vf_gpui::scene::SceneFrame, DeckRender) {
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
        let mut vm = DeckViewModel {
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
            permission_label: permission.to_owned(),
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
            run_send: running.then_some(if queue_editing { "Save" } else if queue_only { "Queue" } else { "Steer" }),
            approval: crate::deck::DeckApproval::None,
            input_extra_h: 0.0,
            attachable: true,
        };
        tweak(&mut vm);
        let mut scene = SceneBuilder::new(stage.right(), stage.bottom(), dpr);
        let drawn = render_command_deck_with_pointer(&mut scene, &pal, &FixedMeasurer, stage, deck_rect, 0.0, &vm, false, 1_000, coarse);
        (scene.finish(), drawn)
    }

    #[test]
    fn deck_buttons_center_their_parts_and_keep_even_keycaps() {
        let stage = Rect::new(232.0, 40.0, 1048.0, 760.0);
        let measure = FixedMeasurer;
        for (running, input) in [(false, "keep the timeout"), (true, ""), (true, "keep the timeout")] {
            let (frame, _) = render_test_deck_at(input, running, false, false, false, false, stage, "Qwen3.8-27B", 2.0, "Ask", &|_| {});
            let stopping = running && input.is_empty();
            let primary = if stopping { "composer:stop" } else { "composer:send" };
            for action in [primary, "composer:model_menu", "composer:perm_menu"] {
                let hit = frame.hit_regions.iter().find(|h| h.action == action).unwrap_or_else(|| panic!("{action}"));
                let face = hit.rect.snap(2.0);
                let parts: Vec<_> = frame.commands.iter().filter_map(|cmd| match cmd {
                    vf_gpui::scene::DrawCommand::Text { x, y, text, size, line_height, align, .. } => {
                        let w = measure.measure_width(text, *size, false, FontWeight::Regular);
                        let left = match align { TextAlign::Left => *x, TextAlign::Center => x - w * 0.5, TextAlign::Right => x - w };
                        Some((left, left + w, y + line_height * 0.5))
                    }
                    vf_gpui::scene::DrawCommand::Icon { rect, .. } => Some((rect.x, rect.right(), rect.center_y())),
                    vf_gpui::scene::DrawCommand::Dot { cx, cy, radius, .. } => Some((cx - radius, cx + radius, *cy)),
                    vf_gpui::scene::DrawCommand::StrokeRect { rect, .. } if rect.h < 20.0 => {
                        let outer = rect.inset(-0.25, -0.25);
                        Some((outer.x, outer.right(), outer.center_y()))
                    }
                    vf_gpui::scene::DrawCommand::FillRect { rect, .. } if rect.h < 10.0 => Some((rect.x, rect.right(), rect.center_y())),
                    _ => None,
                }).filter(|p| (p.0 + p.1) * 0.5 > face.x && (p.0 + p.1) * 0.5 < face.right()
                    && p.2 > face.y && p.2 < face.bottom()).collect();
                assert!(!parts.is_empty(), "{action} paints nothing");
                let left = parts.iter().map(|p| p.0).fold(f32::MAX, f32::min);
                let right = parts.iter().map(|p| p.1).fold(f32::MIN, f32::max);
                assert!(((left - face.x) - (face.right() - right)).abs() <= 0.5, "{action} margins {left} {right} {face:?}");
                for part in &parts {
                    assert!((part.2 - face.center_y()).abs() <= 0.25, "{action} part off center {part:?} {face:?}");
                }
            }
            let cap = if stopping { "esc" } else { "↵" };
            let cap_text = frame.commands.iter().find_map(|cmd| match cmd {
                vf_gpui::scene::DrawCommand::Text { text, y, line_height, x, .. } if text == cap
                    && *x > frame.hit_regions.iter().find(|h| h.action == primary).unwrap().rect.x => Some((*y, *line_height)),
                _ => None,
            }).expect("primary keycap");
            assert_eq!(cap_text.1, KEYCAP_H, "{cap} keycap height");
        }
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
            // A compact deck keeps the context ruler, which opens hand off, before the permission label.
            (438.0, true, true, model, true, false, true, false),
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
    fn a_mouse_deck_shows_the_same_controls_at_800_and_960() {
        // An 800 px window lays the deck out full bleed. A 960 px window with the rail centers it.
        for (stage, narrow) in [(Rect::new(0.0, 40.0, 800.0, 860.0), true), (Rect::new(232.0, 40.0, 728.0, 860.0), false)] {
            for running in [false, true] {
                let (frame, _) = render_test_deck_in("keep the timeout", running, false, false, false, narrow, stage, "Qwen3.8-27B");
                let text = texts(&frame);
                let shown = |label: &str| text.iter().any(|(_, s)| s == label);
                let primary = if running { "Steer" } else { "Send" };
                for label in ["Qwen3.8-27B", "High", "Ask", primary, "↵"] {
                    assert!(shown(label), "stage {} running={running}: {label} missing", stage.w);
                }
                assert!(frame.hit_regions.iter().any(|h| h.action == "composer:usage_menu"), "stage {}: context ruler", stage.w);
            }
        }
    }

    #[test]
    fn a_deck_wider_than_compact_keeps_the_permission_label_and_never_overlaps() {
        let long_model = "long-model-name-".repeat(8);
        let (mut hinted, mut dropped) = (0, 0);
        for permission in ["Ask", "Full access", "Sandbox auto", "Workspace write"] {
            for deck_w in (260..=800).step_by(9) {
                let stage = Rect::new(0.0, 40.0, deck_w as f32 + 20.0, 860.0);
                for (running, coarse, input, model) in [(false, false, "", long_model.as_str()), (true, false, "", long_model.as_str()),
                    (true, true, "", long_model.as_str()), (true, false, "keep the timeout", "Qwen3.8-27B"),
                    (true, true, "keep the timeout", "Qwen3.8-27B")] {
                    let (frame, _) = render_test_deck_at(input, running, false, false, coarse, true, stage,
                        model, 1.0, permission, &|_| {});
                    let deck = Rect::new(10.0, 0.0, deck_w as f32, 900.0);
                    let label = texts(&frame).iter().any(|(_, s)| s == permission);
                    if deck.w > COMPACT_DECK_W {
                        assert!(label, "{permission} at deck {deck_w} running={running} coarse={coarse}");
                    }
                    let hit = |action: &str| frame.hit_regions.iter().find(|h| h.action == action).map(|h| h.rect);
                    // A row too narrow for the stop icon and `Steer` keeps `Stop`.
                    let steering = running && !input.is_empty() && hit("composer:send").is_some();
                    if running && !input.is_empty() && deck_w >= 300 {
                        assert!(steering, "{permission} deck {deck_w} coarse={coarse}: Steer fits");
                    }
                    let primary = hit(if running && !steering { "composer:stop" } else { "composer:send" }).expect("primary");
                    let side_stop = steering.then(|| hit("composer:stop").expect("stop icon"));
                    let row = [hit("composer:attach"), hit("composer:model_menu"), hit("composer:perm_menu"),
                        hit("composer:usage_menu"), side_stop, Some(primary)];
                    let row: Vec<Rect> = row.into_iter().flatten().collect();
                    for pair in row.windows(2) {
                        assert!(pair[0].right() <= pair[1].x + 0.01, "{permission} deck {deck_w} coarse={coarse}: {pair:?}");
                    }
                    assert!(primary.right() <= deck.right() + 0.01, "deck {deck_w}: {row:?}");
                    if coarse {
                        assert!(row.iter().all(|r| r.h >= 44.0), "deck {deck_w}: touch targets {row:?}");
                    }
                    // `⌥↵ queue` starts right of the last control on the left, or drops.
                    let words = texts(&frame);
                    if let Some(queue_x) = words.iter().find(|(_, s)| s == "queue").map(|(x, _)| *x) {
                        let left_end = row[..row.len() - 2].iter().map(|r| r.right()).fold(f32::MIN, f32::max);
                        let hint_left = queue_x - 6.0 - keycap_width(&FixedMeasurer, "⌥↵");
                        assert!(hint_left >= left_end + 7.99, "deck {deck_w}: hint at {hint_left} over {left_end}");
                        assert!(queue_x < row[row.len() - 2].x, "deck {deck_w}: hint left of the stop icon");
                        hinted += 1;
                    } else if running && !input.is_empty() && !coarse {
                        dropped += 1;
                    }
                }
            }
        }
        assert!(hinted > 0 && dropped > 0, "the sweep shows and drops the queue hint: {hinted} {dropped}");
    }

    #[test]
    fn a_team_row_gives_way_without_overlap_and_keeps_a_wide_permission_label() {
        let team = |vm: &mut DeckViewModel| {
            vm.is_team = true;
            vm.recipient_label = Some("@implementation-specialist".to_owned());
            vm.context_popover.window = Some(131_072);
        };
        for permission in ["Ask", "Full access", "Workspace write"] {
            for deck_w in (260..=800).step_by(9) {
                let stage = Rect::new(0.0, 40.0, deck_w as f32 + 20.0, 860.0);
                for coarse in [false, true] {
                    let (frame, _) = render_test_deck_at("steer", true, false, false, coarse, true, stage,
                        "Qwen3.8-27B", 1.0, permission, &team);
                    if deck_w as f32 > COMPACT_DECK_W {
                        assert!(texts(&frame).iter().any(|(_, s)| s == permission), "{permission} at deck {deck_w}");
                    }
                    let row: Vec<Rect> = ["team:recipient_menu", "composer:perm_menu", "composer:usage_menu", "team:stop_all", "composer:send"]
                        .iter().filter_map(|a| frame.hit_regions.iter().find(|h| h.action == *a)).map(|h| h.rect).collect();
                    for pair in row.windows(2) {
                        assert!(pair[0].right() <= pair[1].x + 0.01, "{permission} deck {deck_w} coarse={coarse}: {pair:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_running_draft_makes_steer_primary_with_a_stop_icon_and_an_empty_draft_restores_stop() {
        let typing = running_frame("keep the timeout");
        let t = texts(&typing);
        let x_of = |word: &str| t.iter().find(|(_, s)| s == word).map(|(x, _)| *x);
        let hit = |action: &str| typing.hit_regions.iter().find(|h| h.action == action).map(|h| h.rect);
        let (Some(queue), Some(stop), Some(steer)) = (x_of("queue"), hit("composer:stop"), hit("composer:send")) else {
            panic!("steer keys missing: {t:?}");
        };
        assert!(queue < stop.x && stop.right() <= steer.x, "`⌥↵ queue`, then the stop icon, then `Steer ↵`");
        assert!(x_of("Steer").is_some_and(|x| x > steer.x) && x_of("Stop").is_none() && x_of("steer").is_none(), "{t:?}");
        let accent = Palette2026::for_mode(ThemeMode::Light).accent_bg.to_css();
        assert!(typing.commands.iter().any(|c| matches!(c, vf_gpui::scene::DrawCommand::FillRect { rect, color, .. }
            if *color == accent && rect.x <= steer.x + 0.5 && rect.right() >= steer.right() - 0.5)), "`Steer` fills accent_bg");
        let deck_ctl = Rect::new(0.0, 740.0, 1280.0, 60.0);
        crate::ui::assert_chrome_copy_whitelist(&typing, Some(deck_ctl), &["Qwen3.8-27B", "High", "Ask"], &["Steer", "queue"]);

        let empty = running_frame("");
        let t = texts(&empty);
        assert!(t.iter().any(|(_, s)| s == "Stop") && !t.iter().any(|(_, s)| s == "Steer" || s == "queue"), "{t:?}");
        assert!(t.iter().any(|(_, s)| s == "Steer or queue"));
        assert!(!empty.hit_regions.iter().any(|h| h.action == "composer:send"));
    }

    #[test]
    fn a_pending_approval_keeps_stop_and_hints_deny_and_steer_once_it_has_the_focus() {
        for (approval, hint) in [(DeckApproval::Waiting, false), (DeckApproval::DenyAndSteer, true)] {
            for running in [false, true] {
                let stage = Rect::new(232.0, 40.0, 1048.0, 760.0);
                let (frame, _) = render_test_deck_at("try the other flag", running, false, false, false, false, stage,
                    "Qwen3.8-27B", 1.0, "Ask", &|vm| vm.approval = approval);
                let t = texts(&frame);
                assert!(t.iter().any(|(_, s)| s == "Stop") && !t.iter().any(|(_, s)| s == "Steer" || s == "Send"), "{t:?}");
                assert!(!frame.hit_regions.iter().any(|h| h.action == "composer:send"), "{approval:?}: no send key");
                assert_eq!(frame.hit_regions.iter().filter(|h| h.action == "composer:stop").count(), 1);
                assert_eq!(t.iter().any(|(_, s)| s == "deny and steer"), hint, "{approval:?}: {t:?}");
            }
        }
    }

    #[test]
    fn a_summary_run_makes_queue_primary_and_an_open_queue_edit_saves() {
        let t = texts(&deck_frame_with("keep the timeout", true, false, true));
        let words: Vec<&str> = t.iter().map(|(_, s)| s.as_str()).collect();
        assert!(words.contains(&"Queue") && words.contains(&"↵"), "{words:?}");
        assert!(!words.contains(&"steer") && !words.contains(&"queue") && !words.iter().any(|w| w.contains('⌥')), "{words:?}");
        let editing = texts(&deck_frame("edited follow up", true, true));
        let words: Vec<&str> = editing.iter().map(|(_, s)| s.as_str()).collect();
        assert!(words.contains(&"Save") && words.contains(&"cancel"), "{words:?}");
        assert!(!words.contains(&"Steer") && !words.contains(&"queue"));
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
