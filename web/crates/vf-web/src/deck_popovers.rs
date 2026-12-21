use crate::ui::surface::{FloatDepth, FloatKind, float};
use vf_gpui::layout::{InlineRow, Rect};
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;

use crate::deck::DeckMenu;
use crate::launchpad::{ModelResidency, draw_half_dot};
use vf_harness_proto::session::SpeedTotals;
use crate::tokens::{HAIRLINE, Palette2026, RectExt, TypeRole, truncate_end};
use crate::ui::menu::{MENU_PAD, MENU_TEXT_X};
use crate::ui::{ButtonHit, ButtonKind, ButtonSpec, ButtonStyle, ButtonTrailing, PresetState, SWITCH_LABEL_GAP, SWITCH_W, icon_button, preset_chip};
use crate::ui::{block_hits, hit};

/// The model menu: catalog models with their residency, the selected model's efforts and the
/// server's wired memory.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelMenu {
    pub rows: Vec<ModelMenuRow>,
    /// Effort names of the selected model and whether each is chosen.
    pub efforts: Vec<(String, bool)>,
    /// Bytes held by resident models and the wired limit, when the server reports a limit.
    pub wired: Option<(u64, u64)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelMenuRow {
    pub id: String,
    pub checked: bool,
    /// `None` when the endpoint reports no lifecycle: no dot.
    pub residency: Option<ModelResidency>,
    /// The draft holds an image and this model reads images.
    pub reads_images: bool,
    /// Right column: wired memory of a resident model or the reported load percent.
    pub value: Option<String>,
    pub slot: Option<ModelSlot>,
}

/// The action key at the end of a model row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSlot {
    /// Unload a resident model. `blocked` names why it cannot unload now, such as a pin or a
    /// request it serves: the key is dimmed, inert and names the reason on hover.
    Unload { blocked: Option<&'static str> },
    Preload,
}

/// The context popover's facts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContextPopover {
    /// Used tokens over the window.
    pub fraction: f32,
    /// The cached prefix over the window, when the cache reported one.
    pub cached_fraction: Option<f32>,
    /// The handoff line over the window, where the tick sits now.
    pub handoff_fraction: f32,
    /// The preset in effect, in percent.
    pub preset: u8,
    /// A preset picked during a run that waits for its next safe step.
    pub pending: Option<u8>,
    pub used: Option<u64>,
    pub window: Option<u64>,
    /// The host's hard cap on the context, named on hover over the used figure.
    pub hard: Option<u64>,
    /// The `Cached` line. `None` before the first model call and while the cache is unknown.
    pub cache: Option<CacheLine>,
    pub running: bool,
    /// `Hand off now` can act: a single session the user writes to, not a team.
    pub hand_off: bool,
    /// The `Speed` group under a hairline.
    pub speed: SpeedSection,
    /// Team member name shown above `Context`, when opened from the team roster.
    pub member_name: Option<String>,
    /// Whether the team member is the lead.
    pub member_is_lead: bool,
    /// Session uid of the team member, used to route handoff actions.
    pub member_session: Option<String>,
    /// Current model of the team member, shown when non-empty and not read-only.
    pub member_model: Option<String>,
    /// Whether the team member model menu is open.
    pub model_menu_open: bool,
    /// Read-only popover (retired or archived member): omits handoff controls.
    pub read_only: bool,
    /// Open below `anchor` and right-aligned to it when space permits, flipping above near the bottom.
    pub prefer_below: bool,
}

/// Token weighted rates of the whole session and of its last turn. A `None` column has no
/// measured model call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeedSection {
    /// Every model call of the session. In a team, every call of the lead and all members.
    pub session: Option<SpeedTotals>,
    /// The newest turn on the path with a measured call, the same sums as its receipt line.
    pub last_turn: Option<SpeedTotals>,
}

/// What the next request finds in the context cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheLine {
    /// Prompt tokens the next request reuses, in percent and in tokens.
    Hit { percent: u8, tokens: u64 },
    /// The session ran, and the next request reuses nothing.
    Zero,
    /// The engine runs without a context cache.
    Off,
}

impl ContextPopover {
    fn has_model_row(&self) -> bool {
        !self.read_only && self.member_model.as_deref().is_some_and(|m| !m.is_empty())
    }

    pub fn height(&self) -> f32 {
        let member_extra = if self.member_name.is_some() {
            CONTEXT_HEADER_H + CONTEXT_GAP_Y
        } else {
            0.0
        };
        let model_extra = if self.has_model_row() {
            HANDOFF_ROW_H + CONTEXT_GAP_Y
        } else {
            0.0
        };
        let context = match (self.window, self.read_only, self.cache) {
            (None, _, _) => CONTEXT_GAP_Y + CONTEXT_HEADER_H + CONTEXT_GAP_Y,
            (Some(_), true, None) => CONTEXT_BAR_Y + CONTEXT_BAR_H + CONTEXT_GAP_Y,
            (Some(_), true, Some(_)) => CONTEXT_BAR_Y + CONTEXT_BAR_H + CONTEXT_GAP_Y + CONTEXT_CACHE_H + CONTEXT_GAP_Y,
            (Some(_), false, None) => CONTEXT_HANDOFF_Y + HANDOFF_ROW_H + CONTEXT_GAP_Y,
            (Some(_), false, Some(_)) => CONTEXT_CACHE_Y + CONTEXT_CACHE_H + CONTEXT_GAP_Y,
        };
        member_extra + model_extra + context + SPEED_H
    }
}

/// The model menu's column edges inside a row: the check at the menu text inset, the residency dot
/// 8 after it, and the model name 6 after the dot. Effort names share the name column.
const MODEL_CHECK: f32 = 14.0;
const MODEL_DOT: f32 = 7.0;
const MODEL_DOT_X: f32 = MENU_TEXT_X + MODEL_CHECK + 8.0;
const MODEL_NAME_X: f32 = MODEL_DOT_X + MODEL_DOT + 6.0;
/// Clear space between a model name and the readout or slot key after it.
const MODEL_NAME_GAP: f32 = 12.0;
/// The slot key at the row end and the clear space before it.
const MODEL_SLOT_KEY: f32 = 22.0;
const READOUT_SLOT_GAP: f32 = 4.0;
const POPOVER_ANCHOR_GAP: f32 = 6.0;
const POPOVER_VIEWPORT_MARGIN: f32 = 8.0;
const DECK_CHECK_SIZE: f32 = 16.0;
const DECK_TEXT_COL: f32 = MENU_TEXT_X + DECK_CHECK_SIZE + 8.0;
const DECK_SWITCH_TAIL: f32 = MENU_TEXT_X + SWITCH_W + SWITCH_LABEL_GAP;
/// Extra horizontal slack kept so live font widths do not clip trailing details.
const DECK_MENU_SLACK: f32 = 6.0;

/// Renders the model menu above `anchor`.
pub(crate) fn render_model_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    menu: &ModelMenu,
    scroll: f32,
    touch: bool,
    plates: &mut crate::ui::surface::Plates,
) -> (Rect, f32) {
    draw_model_menu(scene, pal, measurer, anchor, menu, scroll, touch, plates, None)
}

/// Renders a team member model menu anchored to the `Model` button inside `ContextPopover`.
pub(crate) fn render_team_model_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    menu: &ModelMenu,
    member_uid: &str,
    scroll: f32,
    touch: bool,
    plates: &mut crate::ui::surface::Plates,
) -> (Rect, f32) {
    let prev = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    let result = draw_model_menu(scene, pal, measurer, anchor, menu, scroll, touch, plates, Some(member_uid));
    scene.set_layer(prev);
    result
}

fn draw_model_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    menu: &ModelMenu,
    scroll: f32,
    touch: bool,
    plates: &mut crate::ui::surface::Plates,
    team_member_uid: Option<&str>,
) -> (Rect, f32) {
    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::mono_meta();
    let value_w = menu
        .rows
        .iter()
        .filter_map(|r| r.value.as_deref())
        .map(|v| measurer.measure_width(v, mono_tm.size, true, FontWeight::Regular))
        .fold(0.0_f32, f32::max);
    let has_slots = menu.rows.iter().any(|r| r.slot.is_some());
    // From the row's right edge: the slot key on the row inset, then the readout 4 before it, or
    // the readout on the menu text inset when no row has a key.
    let slot_span = if has_slots { MENU_PAD + MODEL_SLOT_KEY } else { 0.0 };
    let readout_end = if has_slots { slot_span + READOUT_SLOT_GAP } else { MENU_TEXT_X };
    let right_cols = if value_w > 0.0 { readout_end + value_w } else { slot_span };
    let widest_name = menu
        .rows
        .iter()
        .map(|r| measurer.measure_width(&r.id, ui_tm.size, false, FontWeight::Regular) + if r.reads_images { 18.0 } else { 0.0 })
        .chain(menu.efforts.iter().map(|(e, _)| measurer.measure_width(e, ui_tm.size, false, FontWeight::Regular)))
        .fold(0.0_f32, f32::max);
    let footer = menu.wired.map(|(used, limit)| {
        format!(
            "{} / {}",
            crate::bridge::format_gb(used).trim_end_matches(" GB"),
            crate::bridge::format_gb(limit)
        )
    });
    let footer_w = footer.as_deref().map_or(0.0, |f| 8.0 + 36.0 + 8.0 + measurer.measure_width(f, mono_tm.size, true, FontWeight::Regular) + 8.0);
    let w = (MODEL_NAME_X + widest_name + MODEL_NAME_GAP + right_cols + 2.0 * MENU_PAD).max(footer_w + 8.0).clamp(180.0, 360.0);
    let n = menu.rows.len() + menu.efforts.len() + usize::from(footer.is_some());
    let row_h = crate::menu::menu_row_height(touch);
    let h = 2.0 * MENU_PAD + row_h * n.max(1) as f32;
    // The menu stays inside the window, so on a phone it shifts left of its chip.
    let vw = scene.viewport_width();
    let vh = scene.viewport_height();
    let w = w.min(vw - 2.0 * POPOVER_VIEWPORT_MARGIN);
    let (r, max_scroll) = if team_member_uid.is_some() {
        let x = (anchor.right() - w).min(vw - POPOVER_VIEWPORT_MARGIN - w).max(POPOVER_VIEWPORT_MARGIN);
        let below = anchor.bottom() + POPOVER_ANCHOR_GAP;
        let avail_below = (vh - POPOVER_VIEWPORT_MARGIN - below).max(0.0);
        let avail_above = (anchor.y - POPOVER_ANCHOR_GAP - POPOVER_VIEWPORT_MARGIN).max(0.0);
        let (y, visible_h) = if h <= avail_below || avail_below >= avail_above {
            (below, h.min(avail_below.max(row_h)))
        } else {
            let vh_menu = h.min(avail_above.max(row_h));
            (anchor.y - vh_menu - POPOVER_ANCHOR_GAP, vh_menu)
        };
        (Rect::new(x, y, w, visible_h), h - visible_h)
    } else {
        let x = anchor.x.min(vw - POPOVER_VIEWPORT_MARGIN - w).max(POPOVER_VIEWPORT_MARGIN);
        let visible_h = h.min((anchor.y - POPOVER_ANCHOR_GAP - POPOVER_VIEWPORT_MARGIN).max(row_h));
        (Rect::new(x, anchor.y - visible_h - POPOVER_ANCHOR_GAP, w, visible_h), h - visible_h)
    };
    let depth = if team_member_uid.is_some() { plates.float_depth(r) } else { FloatDepth::Base };
    float(scene, pal, r, FloatKind::Menu, depth, plates);
    let bg_action = if team_member_uid.is_some() { "team:model_menu_bg" } else { "composer:menu_bg" };
    block_hits(scene, r, bg_action);

    if max_scroll > 0.0 { scene.push_clip(r); }
    let mut y = r.y + MENU_PAD - scroll.clamp(0.0, max_scroll);
    let img_size = 12.0;
    let select_action = if team_member_uid.is_some() { "team:select_model" } else { "composer:select_model" };
    for row in &menu.rows {
        let rr = Rect::new(r.x + MENU_PAD, y, r.w - 2.0 * MENU_PAD, row_h);
        let cy = rr.y + row_h * 0.5;
        let select_payload = match team_member_uid {
            Some(uid) => format!("{uid}:{}", row.id),
            None => row.id.clone(),
        };
        let row_id = format!("{select_action}:{select_payload}");
        let slot_r = Rect::new(rr.right() - MENU_PAD - MODEL_SLOT_KEY, cy - MODEL_SLOT_KEY * 0.5, MODEL_SLOT_KEY, MODEL_SLOT_KEY);
        let (slot_action, slot_icon, slot_label) = match row.slot {
            Some(ModelSlot::Unload { .. }) => ("composer:evict_model", IconId::Unload, "Unload"),
            _ => ("composer:warm_model", IconId::Chip, "Preload"),
        };
        let slot_id = format!("{slot_action}:{}", row.id);
        let row_hover = scene.motion(&row_id).hover;
        let blocked_id = format!("composer:evict_blocked:{}", row.id);
        let slot_hover = scene.motion(&slot_id).hover.max(scene.motion(&blocked_id).hover);
        let hover = row_hover.max(slot_hover);
        crate::menu::menu_row(scene, pal, rr, &row_id, false, hover);
        if row.checked {
            scene.icon(IconId::Check, Rect::new(rr.x + MENU_TEXT_X, cy - MODEL_CHECK * 0.5, MODEL_CHECK, MODEL_CHECK), pal.fg1, ICON_STROKE);
        }
        let dot_r = MODEL_DOT * 0.5;
        let dot = Rect::new(rr.x + MODEL_DOT_X, cy - dot_r, MODEL_DOT, MODEL_DOT);
        match &row.residency {
            Some(ModelResidency::Hot { .. }) => scene.fill_rect(dot, pal.green, crate::tokens::capsule_radius(MODEL_DOT)),
            Some(ModelResidency::Loading { .. }) => draw_half_dot(scene, dot.x + dot_r, cy, dot_r, pal.activity),
            Some(ModelResidency::Cold) => scene.stroke_rect(dot, pal.fg3, 1.3, crate::tokens::capsule_radius(MODEL_DOT), false),
            None => {}
        }
        let name_x = rr.x + MODEL_NAME_X;
        let img_w = if row.reads_images { 6.0 + img_size } else { 0.0 };
        let name_w = (rr.right() - right_cols - MODEL_NAME_GAP - img_w - name_x).max(24.0);
        let name = truncate_end(measurer, &row.id, ui_tm.size, false, FontWeight::Regular, name_w);
        crate::ui::label(scene, name_x, cy - ui_tm.line_height * 0.5, &name, pal.fg1, ui_tm, FontWeight::Regular, name_w);
        if row.reads_images {
            let ix = name_x + measurer.measure_width(&name, ui_tm.size, false, FontWeight::Regular) + 6.0;
            scene.icon(IconId::Image, Rect::new(ix, cy - img_size * 0.5, img_size, img_size), pal.fg3, ICON_STROKE);
        }
        if let Some(value) = &row.value {
            let vx = rr.right() - readout_end;
            let vw = measurer.measure_width(value, mono_tm.size, true, FontWeight::Regular);
            let color = if matches!(&row.residency, Some(ModelResidency::Loading { .. })) { pal.activity } else { pal.fg3 };
            scene.text(vx - vw, cy - mono_tm.line_height * 0.5, value, color, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        }
        hit(scene, rr, select_action, select_payload);
        if let Some(slot) = row.slot
            && hover > 0.0
        {
            let blocked = match slot {
                ModelSlot::Unload { blocked } => blocked,
                ModelSlot::Preload => None,
            };
            let key = match blocked {
                None => ButtonHit::new(slot_action, &row.id),
                Some(_) => ButtonHit { id: Some(&blocked_id), ..ButtonHit::new("composer:evict_blocked", "") },
            };
            icon_button(scene, pal, slot_r, ButtonKind::Ghost.style().compact().disabled(blocked.is_some()),
                slot_icon, key, (blocked.unwrap_or(slot_label), None));
        }
        y += row_h;
    }
    for (effort, chosen) in &menu.efforts {
        let rr = Rect::new(r.x + MENU_PAD, y, r.w - 2.0 * MENU_PAD, row_h);
        let cy = rr.y + row_h * 0.5;
        let id = format!("composer:select_effort:{effort}");
        crate::menu::menu_row_hover(scene, pal, rr, &id);
        if *chosen {
            scene.icon(IconId::Check, Rect::new(rr.x + MENU_TEXT_X, cy - MODEL_CHECK * 0.5, MODEL_CHECK, MODEL_CHECK), pal.fg1, ICON_STROKE);
        }
        crate::ui::label(scene, rr.x + MODEL_NAME_X, cy - ui_tm.line_height * 0.5, effort, pal.fg1, ui_tm, FontWeight::Regular,
            rr.w - MODEL_NAME_X - MENU_TEXT_X);
        hit(scene, rr, "composer:select_effort", effort.clone());
        y += row_h;
    }
    if let (Some(text), Some((used, limit))) = (footer, menu.wired) {
        let rr = Rect::new(r.x + MENU_PAD, y, r.w - 2.0 * MENU_PAD, row_h);
        let cy = rr.y + row_h * 0.5;
        scene.line(rr.x + MENU_TEXT_X, rr.y, rr.right() - MENU_TEXT_X, rr.y, pal.line, HAIRLINE);
        let bar_h = 4.0;
        let bar = Rect::new(rr.x + MENU_TEXT_X, cy - bar_h * 0.5, 36.0, bar_h);
        let frac = (used as f32 / limit.max(1) as f32).clamp(0.0, 1.0);
        crate::ui::input::number_readout(scene, pal, bar, frac, &text);
    }
    if max_scroll > 0.0 { scene.pop_clip(); }
    (r, max_scroll)
}


pub(crate) fn render_deck_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    menu: &DeckMenu,
    touch: bool,
    plates: &mut crate::ui::surface::Plates,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::Meta.metrics();
    let row_h = crate::menu::menu_row_height(touch);
    let widest_row = menu
        .items
        .iter()
        .map(|item| {
            let label_w = measurer.measure_width(&item.label, ui_tm.size, false, FontWeight::Regular);
            let external_toggle = item.action.as_ref().is_some_and(|(action, _)| action == "team:toggle_external_inbox");
            let detail_w = item
                .detail
                .as_deref()
                .map_or(0.0, |d| 12.0 + measurer.measure_width(d, meta_tm.size, false, FontWeight::Regular));
            if external_toggle {
                2.0 * MENU_PAD + MENU_TEXT_X + label_w + DECK_SWITCH_TAIL
            } else if item.switch {
                2.0 * MENU_PAD + MENU_TEXT_X + label_w + detail_w + MENU_TEXT_X + DECK_MENU_SLACK
            } else {
                2.0 * MENU_PAD + DECK_TEXT_COL + label_w + detail_w + MENU_TEXT_X + DECK_MENU_SLACK
            }
        })
        .fold(0.0_f32, f32::max);
    let rules = if menu.kind == crate::deck::DeckMenuKind::Permission {
        menu.session_rules.as_slice()
    } else {
        &[]
    };
    let max_w = (scene.viewport_width() - 2.0 * POPOVER_VIEWPORT_MARGIN).max(180.0);
    let w = widest_row
        .max(crate::perm_rules::session_rules_min_width(measurer, rules))
        .clamp(180.0, 360.0)
        .min(max_w);
    let row_w = w - 2.0 * MENU_PAD;
    let layouts: Vec<_> = menu.items.iter().map(|item| switch_layout(measurer, item, row_w, row_h)).collect();
    let rows_h: f32 = layouts.iter().map(|layout| layout.height).sum::<f32>().max(row_h);
    let h = 2.0 * MENU_PAD + rows_h + crate::perm_rules::session_rules_extra_height(rules);
    let x = anchor.x.min(scene.viewport_width() - w - POPOVER_VIEWPORT_MARGIN).max(POPOVER_VIEWPORT_MARGIN);
    let r = Rect::new(x, anchor.y - h - POPOVER_ANCHOR_GAP, w, h);
    float(scene, pal, r, FloatKind::Menu, FloatDepth::Base, plates);
    block_hits(scene, r, "composer:menu_bg");
    let mut y = r.y + MENU_PAD;
    for (i, (item, layout)) in menu.items.iter().zip(&layouts).enumerate() {
        let row = Rect::new(r.x + MENU_PAD, y, row_w, layout.height);
        y += layout.height;
        let cy = row.y + row_h * 0.5;
        if item.switch {
            // The switch is a different kind of choice from the modes and facts above its rule.
            scene.line(row.x + MENU_TEXT_X, row.y, row.right() - MENU_TEXT_X, row.y, pal.line, HAIRLINE);
        }
        if let Some((action, payload)) = &item.action {
            let id = if payload.is_empty() { action.clone() } else { format!("{action}:{payload}") };
            crate::menu::menu_row_hover(scene, pal, row, &id);
        } else if i > 0 && !item.disabled {
            // A read-only fact sits under a rule, apart from the choices above it.
            scene.line(row.x + MENU_TEXT_X, row.y, row.right() - MENU_TEXT_X, row.y, pal.line, HAIRLINE);
        }
        let external_toggle = item.action.as_ref().is_some_and(|(action, _)| action == "team:toggle_external_inbox");
        if external_toggle {
            scene.line(row.x + MENU_TEXT_X, row.y, row.right() - MENU_TEXT_X, row.y, pal.line, HAIRLINE);
            crate::ui::toggle::switch(scene, pal, crate::ui::ControlSurface::Float(FloatDepth::Base), row.right() - MENU_TEXT_X, cy,
                if item.checked { 1.0 } else { 0.0 }, 1.0);
        } else if item.checked {
            scene.icon(IconId::Check, Rect::new(row.x + MENU_TEXT_X, cy - DECK_CHECK_SIZE * 0.5, DECK_CHECK_SIZE, DECK_CHECK_SIZE), pal.fg1, ICON_STROKE);
        }
        let fg = if item.action.is_some() { pal.fg1 } else { pal.fg3 };
        let label_x = row.x + if external_toggle || item.switch { MENU_TEXT_X } else { DECK_TEXT_COL };
        let label_w = external_toggle.then_some((row.right() - DECK_SWITCH_TAIL - label_x).max(0.0));
        scene.text(label_x, cy - ui_tm.line_height * 0.5, &item.label, fg, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, label_w);
        // A choice explains itself in a sentence to read. A fact under the rule stays quiet.
        let detail_fg = if item.action.is_some() || item.disabled { pal.fg2 } else { pal.fg3 };
        // The detail sits beside the label, or wraps under it in whole lines.
        let detail_lines: Vec<(f32, f32, &str)> = match (&layout.wrapped, &item.detail) {
            (Some(lines), _) => lines.iter().enumerate()
                .map(|(i, line)| (label_x, cy + ui_tm.line_height * 0.5 + i as f32 * meta_tm.line_height, line.as_str()))
                .collect(),
            (None, Some(detail)) => {
                let dx = label_x + measurer.measure_width(&item.label, ui_tm.size, false, FontWeight::Regular) + 12.0;
                vec![(dx, cy - meta_tm.line_height * 0.5, detail.as_str())]
            }
            (None, None) => Vec::new(),
        };
        for (dx, dy, text) in detail_lines {
            scene.text(dx, dy, text, detail_fg, meta_tm.size, meta_tm.line_height, false, FontWeight::Regular, false, Some((row.right() - MENU_TEXT_X - dx).max(20.0)));
        }
        if let Some((action, payload)) = &item.action {
            hit(scene, row, action, payload.clone());
        }
    }
    crate::perm_rules::render_session_rules_section(scene, pal, measurer, r, y.max(r.y + MENU_PAD + row_h), rules);
}

/// The height of a menu row and, for the switch row whose detail does not fit beside its label,
/// the lines of the detail wrapped under the label.
struct RowLayout {
    height: f32,
    wrapped: Option<Vec<String>>,
}

fn switch_layout(measurer: &dyn TextMeasurer, item: &crate::deck::DeckMenuItem, row_w: f32, row_h: f32) -> RowLayout {
    let (ui_tm, meta_tm) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
    let Some(detail) = item.detail.as_deref().filter(|_| item.switch) else {
        return RowLayout { height: row_h, wrapped: None };
    };
    let text_w = row_w - 2.0 * MENU_TEXT_X;
    let inline = measurer.measure_width(&item.label, ui_tm.size, false, FontWeight::Regular) + 12.0
        + measurer.measure_width(detail, meta_tm.size, false, FontWeight::Regular);
    if inline <= text_w {
        return RowLayout { height: row_h, wrapped: None };
    }
    let lines = measurer.wrap_lines(detail, text_w.max(40.0), meta_tm.size, false, FontWeight::Regular);
    // The label keeps its place in the row, and the detail lines follow it.
    RowLayout { height: row_h + lines.len() as f32 * meta_tm.line_height, wrapped: Some(lines) }
}

/// Width of the context popover. Its fourth row fits `Hand off at`, the presets and `Hand off now`.
const CONTEXT_POPOVER_W: f32 = 300.0;
const CONTEXT_PAD_X: f32 = 12.0;
const CONTEXT_GAP_Y: f32 = 8.0;
const CONTEXT_LABEL_GAP: f32 = 6.0;
const CONTEXT_HEADER_H: f32 = 20.0;
const CONTEXT_BAR_H: f32 = 6.0;
const CONTEXT_CACHE_H: f32 = TypeRole::Meta.metrics().line_height;
const CONTEXT_BAR_Y: f32 = CONTEXT_GAP_Y + CONTEXT_HEADER_H + CONTEXT_GAP_Y;
const CONTEXT_HANDOFF_Y: f32 = CONTEXT_BAR_Y + CONTEXT_BAR_H + CONTEXT_GAP_Y;
const CONTEXT_CACHE_Y: f32 = CONTEXT_HANDOFF_Y + HANDOFF_ROW_H + CONTEXT_GAP_Y;
const CONTEXT_HANDOFF_PAD_R: f32 = 4.0;

/// Renders the context popover above `anchor`: the fill, the cached prefix, the optional model
/// row, the labeled handoff presets with a text key that hands off now, and the cache reuse line.
pub(crate) fn render_context_popover(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    ctx: &ContextPopover,
    plates: &mut crate::ui::surface::Plates,
) -> Option<Rect> {
    // The float surface moves drawing to the overlay layer. The caller's layer comes back.
    let prev = scene.layer();
    let model_anchor = draw_context_popover(scene, pal, measurer, anchor, ctx, plates);
    scene.set_layer(prev);
    model_anchor
}

fn draw_context_model_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    pop: Rect,
    model_y: f32,
    ctx: &ContextPopover,
    surface_action: &str,
) -> Option<Rect> {
    let model = ctx.member_model.as_deref().filter(|m| !ctx.read_only && !m.is_empty())?;
    let label_tm = TypeRole::Meta.metrics();
    let mut row = InlineRow::new(Rect::new(pop.x, model_y, pop.w, HANDOFF_ROW_H), CONTEXT_PAD_X, CONTEXT_HANDOFF_PAD_R, CONTEXT_GAP_Y);
    let lead = row.take_left(measurer.measure_width("Model", label_tm.size, false, FontWeight::Regular));
    crate::ui::label_in(scene, lead, "Model", pal.fg3, label_tm, FontWeight::Regular, TextAlign::Left);
    if !ctx.running && ctx.hand_off && let Some(uid) = &ctx.member_session {
        let avail = row.rest();
        let shown = truncate_end(measurer, model, label_tm.size, false, FontWeight::Regular, (avail.w - 32.0).max(24.0));
        let style = ButtonStyle { selected: ctx.model_menu_open, ..ButtonKind::Ghost.style().compact() };
        let btn = ButtonSpec::new(style, &shown).meta().trailing(ButtonTrailing::Chevron);
        let btn_rect = row.take_right(btn.width(measurer).min(avail.w));
        btn.render(scene, pal, measurer, btn_rect, Some(ButtonHit::new("team:model_menu", uid.clone())));
        Some(btn_rect)
    } else {
        let shown = truncate_end(measurer, model, label_tm.size, false, FontWeight::Regular, (pop.right() - CONTEXT_PAD_X - lead.right() - CONTEXT_GAP_Y).max(24.0));
        let shown_w = measurer.measure_width(&shown, label_tm.size, false, FontWeight::Regular);
        let text_rect = Rect::new(pop.right() - CONTEXT_PAD_X - shown_w, model_y, shown_w, HANDOFF_ROW_H);
        crate::ui::label_in(scene, text_rect, &shown, pal.fg2, label_tm, FontWeight::Regular, TextAlign::Right);
        if ctx.running {
            crate::ui::inert_with_tooltip(scene, text_rect, "team:model_busy", surface_action, "Wait for the current run to finish");
        }
        None
    }
}

fn draw_context_popover(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor: Rect,
    ctx: &ContextPopover,
    plates: &mut crate::ui::surface::Plates,
) -> Option<Rect> {
    let h = ctx.height();
    let vw = scene.viewport_width();
    let vh = scene.viewport_height();
    let (x, y) = if ctx.prefer_below {
        let x = (anchor.right() - CONTEXT_POPOVER_W)
            .min(vw - POPOVER_VIEWPORT_MARGIN - CONTEXT_POPOVER_W)
            .max(POPOVER_VIEWPORT_MARGIN);
        let below = anchor.bottom() + POPOVER_ANCHOR_GAP;
        let y = if below + h <= vh - POPOVER_VIEWPORT_MARGIN {
            below
        } else {
            (anchor.y - h - POPOVER_ANCHOR_GAP).max(POPOVER_VIEWPORT_MARGIN)
        };
        (x, y)
    } else {
        let x = anchor.x.min(vw - POPOVER_VIEWPORT_MARGIN - CONTEXT_POPOVER_W).max(POPOVER_VIEWPORT_MARGIN);
        let y = (anchor.y - h - POPOVER_ANCHOR_GAP).max(POPOVER_VIEWPORT_MARGIN);
        (x, y)
    };
    let pop = Rect::new(x, y, CONTEXT_POPOVER_W, h);
    float(scene, pal, pop, FloatKind::DeckMenu, FloatDepth::Base, plates);
    let surface_action = if ctx.member_session.is_some() {
        "team:context_popover"
    } else {
        "composer:usage_popover"
    };
    block_hits(scene, pop, surface_action);

    let mut top_extra = 0.0;
    if let Some(member_name) = &ctx.member_name {
        let ui_tm = TypeRole::Ui.metrics();
        let name_y = pop.y + CONTEXT_GAP_Y;
        let badge_style = crate::ui::BadgeStyle::new(pal.fg2, TypeRole::Meta.metrics()).fill(pal.sel);
        let badge_w = if ctx.member_is_lead {
            crate::ui::badge_width(measurer, "lead", badge_style) + 6.0
        } else {
            0.0
        };
        let max_name_w = (pop.w - 2.0 * CONTEXT_PAD_X - badge_w).max(40.0);
        let shown = truncate_end(measurer, member_name, ui_tm.size, false, FontWeight::Medium, max_name_w);
        crate::ui::label_in(
            scene,
            Rect::new(pop.x + CONTEXT_PAD_X, name_y, max_name_w, CONTEXT_HEADER_H),
            &shown,
            pal.fg1,
            ui_tm,
            FontWeight::Medium,
            TextAlign::Left,
        );
        if ctx.member_is_lead {
            let tag_x = pop.x + CONTEXT_PAD_X + measurer.measure_width(&shown, ui_tm.size, false, FontWeight::Medium) + 6.0;
            let tag_w = crate::ui::badge_width(measurer, "lead", badge_style);
            crate::ui::badge(
                scene,
                measurer,
                Rect::new(tag_x, name_y + (CONTEXT_HEADER_H - ui_tm.line_height) * 0.5, tag_w, ui_tm.line_height),
                "lead",
                badge_style,
            );
        }
        top_extra = CONTEXT_HEADER_H + CONTEXT_GAP_Y;
    }

    let label_tm = TypeRole::Meta.metrics();
    let val_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let val_y = pop.y + top_extra + CONTEXT_GAP_Y;
    let label_y = val_y + (val_tm.line_height - label_tm.line_height) * 0.5;
    let mut hx = pop.x + CONTEXT_PAD_X;
    scene.text(hx, label_y, "Context", pal.fg3, label_tm.size, label_tm.line_height, false, FontWeight::Regular, false, None);
    hx += measurer.measure_width("Context", label_tm.size, false, FontWeight::Regular) + CONTEXT_LABEL_GAP;
    let Some(win) = ctx.window else {
        // Without a window there is no fraction, no line and nothing to pick.
        let used = ctx.used.map_or_else(String::new, crate::composer::format_tokens);
        scene.text(hx, val_y, &used, pal.fg1, val_tm.size, val_tm.line_height, true, FontWeight::Regular, false, None);
        let model_y = pop.y + top_extra + CONTEXT_GAP_Y + CONTEXT_HEADER_H + CONTEXT_GAP_Y;
        let model_anchor = draw_context_model_row(scene, pal, measurer, pop, model_y, ctx, surface_action);
        draw_speed_section(scene, pal, measurer, pop, &ctx.speed);
        return model_anchor;
    };
    let ctx_s = format!("{}%", (ctx.fraction * 100.0).round() as u32);
    scene.text(hx, val_y, &ctx_s, pal.fg1, val_tm.size, val_tm.line_height, true, FontWeight::Regular, false, None);
    let used = ctx.used.unwrap_or_else(|| (ctx.fraction as f64 * win as f64).round() as u64);
    let of_s = format!(
        "{} of {}",
        crate::composer::format_tokens(used),
        crate::composer::format_tokens(win)
    );
    let of_w = measurer.measure_width(&of_s, meta_tm.size, true, FontWeight::Regular);
    let of_y = val_y + (val_tm.line_height - meta_tm.line_height) * 0.5;
    scene.text(pop.right() - CONTEXT_PAD_X - of_w, of_y, &of_s, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
    if let Some(hard) = ctx.hard {
        let r = Rect::new(pop.right() - 16.0 - of_w, pop.y + top_extra + 6.0, of_w + 8.0, 24.0);
        let tip = format!("Hard cap {}", crate::composer::format_tokens(hard));
        crate::ui::inert_with_tooltip(scene, r, "composer:context_cap", surface_action, &tip);
    }

    // The cached prefix is the darker part of the fill.
    let bar = Rect::new(pop.x + CONTEXT_PAD_X, pop.y + top_extra + CONTEXT_BAR_Y, pop.w - 2.0 * CONTEXT_PAD_X, CONTEXT_BAR_H);
    scene.fill_rect(bar, pal.line2, crate::tokens::capsule_radius(CONTEXT_BAR_H));
    if ctx.fraction > 0.001 {
        let fill_w = (bar.w * ctx.fraction.clamp(0.0, 1.0)).max(3.0);
        scene.fill_rect(Rect::new(bar.x, bar.y, fill_w, CONTEXT_BAR_H), pal.fg2.faded(0.45), crate::tokens::capsule_radius(CONTEXT_BAR_H));
        let cached = ctx.cached_fraction.unwrap_or(0.0).clamp(0.0, ctx.fraction);
        if cached > 0.001 {
            scene.fill_rect(Rect::new(bar.x, bar.y, (bar.w * cached).max(3.0), CONTEXT_BAR_H), pal.fg2, crate::tokens::capsule_radius(CONTEXT_BAR_H));
        }
    }
    let tick_x = bar.x + bar.w * ctx.handoff_fraction.clamp(0.1, 0.95);
    crate::ui::input::track_marker(scene, pal, bar, tick_x, true);

    let model_y = pop.y + top_extra + CONTEXT_HANDOFF_Y;
    let model_anchor = draw_context_model_row(scene, pal, measurer, pop, model_y, ctx, surface_action);
    let model_extra = if ctx.has_model_row() { HANDOFF_ROW_H + CONTEXT_GAP_Y } else { 0.0 };

    if !ctx.read_only {
        // One 22px row: every part is centered on the same line.
        let now = ButtonSpec::new(
            ButtonKind::Ghost.style().compact().disabled(ctx.running || !ctx.hand_off).link_ink(),
            "Hand off now",
        ).meta();
        let mut row = InlineRow::new(
            Rect::new(pop.x, pop.y + top_extra + CONTEXT_HANDOFF_Y + model_extra, pop.w, HANDOFF_ROW_H),
            CONTEXT_PAD_X,
            CONTEXT_HANDOFF_PAD_R,
            CONTEXT_GAP_Y,
        );
        let now_rect = row.take_right(now.width(measurer));
        let lead = row.take_left(measurer.measure_width("Hand off at", label_tm.size, false, FontWeight::Regular));
        crate::ui::label_in(scene, lead, "Hand off at", pal.fg3, label_tm, FontWeight::Regular, TextAlign::Left);
        let mut presets = InlineRow::new(row.rest(), 0.0, 0.0, 4.0);
        for val in [40u8, 60, 80] {
            let state = if ctx.preset == val {
                PresetState::Active
            } else if ctx.pending == Some(val) {
                PresetState::Pending
            } else {
                PresetState::Idle
            };
            let hit = match &ctx.member_session {
                Some(uid) => ButtonHit::new("team:set_handoff", format!("{uid}:{val}")),
                None => ButtonHit::new("composer:set_handoff", val.to_string()),
            };
            preset_chip(scene, pal, presets.take_left(HANDOFF_PRESET_W), &format!("{val}%"), state, hit);
        }
        // A text key needs no tooltip, so nothing covers the numbers above it.
        let now_hit = match &ctx.member_session {
            Some(uid) => ButtonHit::new("team:handoff_now", uid.clone()),
            None => ButtonHit::new("composer:handoff_now", ""),
        };
        let now_hit = if ctx.running { now_hit.tip("Wait for the current run to finish", None) } else { now_hit };
        now.render(scene, pal, measurer, now_rect, Some(now_hit));
    }

    if let Some(line) = ctx.cache {
        let cache_y = if ctx.read_only {
            pop.y + top_extra + CONTEXT_BAR_Y + CONTEXT_BAR_H + CONTEXT_GAP_Y
        } else {
            pop.y + top_extra + CONTEXT_CACHE_Y + model_extra
        };
        draw_cache_line(scene, pal, measurer, pop, cache_y, surface_action, line);
    }
    draw_speed_section(scene, pal, measurer, pop, &ctx.speed);
    model_anchor
}

/// Height of the hand off row and width of each preset in it.
const HANDOFF_ROW_H: f32 = 22.0;
const HANDOFF_PRESET_W: f32 = 34.0;

/// Height of the `Speed` group: the hairline, a header row and three rows.
const SPEED_ROW_H: f32 = 18.0;
const SPEED_H: f32 = CONTEXT_GAP_Y + SPEED_ROW_H * 3.0 + TypeRole::Meta.metrics().line_height + CONTEXT_GAP_Y;
const SPEED_COL_GAP: f32 = 16.0;
/// A cell without a measured call.
pub(crate) const NO_SPEED: &str = "\u{2013}";

/// The `Prefill`, `Decode` and `Tokens` cells of one column.
pub(crate) fn speed_cells(speed: Option<SpeedTotals>) -> [String; 3] {
    let prefill = speed
        .and_then(|s| s.prefill_tok_s())
        .map_or_else(|| NO_SPEED.to_owned(), |r| format!("{} tok/s", crate::pulse::format_prefill_rate(r as f32)));
    let decode = speed
        .and_then(|s| s.decode_tok_s())
        .map_or_else(|| NO_SPEED.to_owned(), |r| format!("{r:.1} tok/s"));
    let side = |n: u64| if n == 0 { NO_SPEED.to_owned() } else { crate::composer::format_tokens(n) };
    let tokens = match speed {
        Some(s) if s.prefill_tokens > 0 || s.decode_tokens > 0 => {
            format!("{} / {}", side(s.prefill_tokens), side(s.decode_tokens))
        }
        _ => NO_SPEED.to_owned(),
    };
    [prefill, decode, tokens]
}

/// Which columns fit in `inner_w` beside the row labels. `Last turn` leaves first.
pub(crate) fn speed_columns_fit(label_w: f32, session_w: f32, last_w: f32, inner_w: f32) -> bool {
    label_w + SPEED_COL_GAP + session_w + SPEED_COL_GAP + last_w <= inner_w
}

/// The `Speed` group at the bottom of the popover: `Session` and `Last turn` columns of
/// right aligned tabular figures under a hairline.
fn draw_speed_section(scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, pop: Rect, speed: &SpeedSection) {
    let label_tm = TypeRole::Meta.metrics();
    let meta_tm = TypeRole::mono_meta();
    let top = pop.bottom() - SPEED_H;
    let (left, right) = (pop.x + CONTEXT_PAD_X, pop.right() - CONTEXT_PAD_X);
    crate::menu::menu_separator(scene, pal, Rect::new(left - 8.0, top, right - left + 16.0, SPEED_H), top - 4.0);
    let labels = ["Speed", "Prefill", "Decode", "Tokens"];
    let session = speed_cells(speed.session);
    let last = speed_cells(speed.last_turn);
    let col_w = |head: &str, cells: &[String; 3]| {
        cells
            .iter()
            .map(|c| measurer.measure_width(c, meta_tm.size, true, FontWeight::Regular))
            .fold(measurer.measure_width(head, label_tm.size, false, FontWeight::Regular), f32::max)
    };
    let label_w = labels
        .iter()
        .map(|l| measurer.measure_width(l, label_tm.size, false, FontWeight::Regular))
        .fold(0.0, f32::max);
    let session_w = col_w("Session", &session);
    let last_w = col_w("Last turn", &last);
    let show_last = speed_columns_fit(label_w, session_w, last_w, right - left);
    let session_right = if show_last { right - last_w - SPEED_COL_GAP } else { right };
    let y0 = top + CONTEXT_GAP_Y;
    for (row, label) in labels.iter().enumerate() {
        let y = y0 + SPEED_ROW_H * row as f32;
        scene.text(left, y, *label, pal.fg3, label_tm.size, label_tm.line_height, false, FontWeight::Regular, false, None);
        let mut cell = |text: &str, col_right: f32, head: bool| {
            let (size, mono) = if head { (label_tm.size, false) } else { (meta_tm.size, true) };
            let w = measurer.measure_width(text, size, mono, FontWeight::Regular);
            let fg = if head || text == NO_SPEED { pal.fg3 } else { pal.fg1 };
            scene.text(col_right - w, y, text, fg, size, label_tm.line_height, mono, FontWeight::Regular, false, None);
        };
        if row == 0 {
            cell("Session", session_right, true);
            if show_last {
                cell("Last turn", right, true);
            }
        } else {
            cell(&session[row - 1], session_right, false);
            if show_last {
                cell(&last[row - 1], right, false);
            }
        }
    }
}

/// The `Cached` line: a swatch in the color of the bar's cached part, the label, the share and
/// the cached tokens. Its tooltip says what the share means.
fn draw_cache_line(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    pop: Rect,
    ky: f32,
    surface_action: &str,
    line: CacheLine,
) {
    let label_tm = TypeRole::Meta.metrics();
    let val_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let (swatch, value, value_fg, tokens, tip) = match line {
        CacheLine::Hit { percent, tokens } => (
            pal.fg2,
            format!("{percent}%"),
            pal.fg1,
            Some(tokens),
            "Prompt tokens already in the KV cache",
        ),
        CacheLine::Zero => (pal.line2, "0%".to_owned(), pal.fg3, None, "Nothing to reuse. The next request prefills everything."),
        CacheLine::Off => (pal.line2, "off".to_owned(), pal.fg3, None, "The engine runs without --context-cache"),
    };
    let mut kx = pop.x + CONTEXT_PAD_X;
    scene.fill_rect(Rect::new(kx, ky + (label_tm.line_height - 6.0) * 0.5, 6.0, 6.0), swatch, crate::tokens::R_CHIP * 0.25);
    kx += 6.0 + 6.0;
    scene.text(kx, ky, "Cached", pal.fg3, label_tm.size, label_tm.line_height, false, FontWeight::Regular, false, None);
    kx += measurer.measure_width("Cached", label_tm.size, false, FontWeight::Regular) + CONTEXT_LABEL_GAP;
    scene.text(kx, ky + (label_tm.line_height - val_tm.line_height) * 0.5, &value, value_fg, val_tm.size, val_tm.line_height, true, FontWeight::Regular, false, None);
    if let Some(tokens) = tokens {
        let t = crate::composer::format_tokens(tokens);
        let tw = measurer.measure_width(&t, meta_tm.size, true, FontWeight::Regular);
        scene.text(pop.right() - CONTEXT_PAD_X - tw, ky, &t, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
    }
    let row = Rect::new(pop.x + 8.0, ky - 4.0, pop.w - 16.0, 24.0);
    crate::ui::inert_with_tooltip(scene, row, "composer:context_cache", surface_action, tip);
}

/// Slides a value to a new target over a fixed time, such as the handoff tick over `M_ENTER`
/// or a menu thumb over `M_HOVER`. It eases out and settles, so a still value requests no
/// frames.
#[derive(Debug)]
pub struct TickTween {
    /// `(from, to, start_ms)` of the last move.
    state: std::cell::Cell<Option<(f32, f32, u64)>>,
    reduced: std::cell::Cell<bool>,
    dur_ms: u64,
}

impl Default for TickTween {
    fn default() -> Self {
        Self::new(crate::tokens::M_ENTER)
    }
}

impl TickTween {
    pub fn new(dur_ms: u64) -> Self {
        Self {
            state: std::cell::Cell::new(None),
            reduced: std::cell::Cell::new(false),
            dur_ms: dur_ms.max(1),
        }
    }

    fn at(&self, from: f32, to: f32, start: u64, now_ms: u64) -> f32 {
        let t = (now_ms.saturating_sub(start) as f32 / self.dur_ms as f32).clamp(0.0, 1.0);
        let e = 1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t);
        from + (to - from) * e
    }

    /// The value for `target` at `now_ms`. A new target starts a slide from where the value is.
    pub fn value(&self, target: f32, now_ms: u64, reduced_motion: bool) -> f32 {
        self.reduced.set(reduced_motion);
        let next = match self.state.get() {
            None => (target, target, now_ms.saturating_sub(self.dur_ms)),
            Some((from, to, start)) if (to - target).abs() > f32::EPSILON => {
                let cur = if reduced_motion { target } else { self.at(from, to, start, now_ms) };
                (cur, target, now_ms)
            }
            Some(same) => same,
        };
        self.state.set(Some(next));
        if reduced_motion {
            return target;
        }
        self.at(next.0, next.1, next.2, now_ms)
    }

    pub fn is_animating(&self, now_ms: u64) -> bool {
        !self.reduced.get()
            && self.state.get().is_some_and(|(from, to, start)| {
                (from - to).abs() > f32::EPSILON && now_ms.saturating_sub(start) < self.dur_ms
            })
    }
}

impl Clone for TickTween {
    fn clone(&self) -> Self {
        Self {
            state: std::cell::Cell::new(self.state.get()),
            reduced: std::cell::Cell::new(self.reduced.get()),
            dur_ms: self.dur_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::CachedTextMeasurer;

    #[test]
    fn model_row_keeps_6_from_dot_to_name_and_4_from_readout_to_slot_key() {
        let pal = Palette2026::light();
        let mut measurer = CachedTextMeasurer::new();
        let ui = TypeRole::Ui.metrics();
        let mono = TypeRole::mono_meta();
        measurer.insert_width("qwen-27b", ui.size, false, FontWeight::Regular, 60.0);
        measurer.insert_width("18.2 GB", mono.size, true, FontWeight::Regular, 42.0);
        measurer.insert_width("high", ui.size, false, FontWeight::Regular, 24.0);
        let menu = ModelMenu {
            rows: vec![ModelMenuRow {
                id: "qwen-27b".to_owned(), checked: true,
                residency: Some(ModelResidency::Hot { context_label: String::new() }),
                reads_images: false, value: Some("18.2 GB".to_owned()), slot: Some(ModelSlot::Unload { blocked: None }),
            }],
            efforts: vec![("high".to_owned(), true)],
            wired: None,
        };
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        scene.set_interaction(std::collections::BTreeMap::from([(
            "composer:select_model:qwen-27b".to_owned(),
            vf_gpui::input::ControlMotion { hover: 1.0, ..Default::default() },
        )]));
        let mut plates = crate::ui::surface::Plates::default();
        render_model_menu(&mut scene, &pal, &measurer, Rect::new(100.0, 500.0, 120.0, 28.0), &menu, 0.0, false, &mut plates);
        let frame = scene.finish();
        let text_x = |needle: &str| frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Text { x, text, .. } if text == needle => Some(*x),
            _ => None,
        }).unwrap_or_else(|| panic!("no {needle}"));
        let dot = frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::FillRect { rect, .. } if rect.w == MODEL_DOT && rect.h == MODEL_DOT => Some(*rect),
            _ => None,
        }).expect("residency dot");
        assert_eq!(text_x("qwen-27b") - dot.right(), 6.0, "dot to name");
        assert_eq!(text_x("high"), text_x("qwen-27b"), "efforts share the name column");
        let slot = frame.hit_regions.iter().find(|h| h.action == "composer:evict_model").map(|h| h.rect).expect("slot key");
        assert_eq!(slot.x - (text_x("18.2 GB") + 42.0), 4.0, "readout to slot key");
    }

    #[test]
    fn hand_off_row_shares_one_line_and_centers_each_preset() {
        let measurer = CachedTextMeasurer::new();
        for (pal, dpr, pending) in [
            (Palette2026::light(), 1.0, Some(80)), (Palette2026::light(), 2.0, None),
            (Palette2026::dark(), 1.0, None), (Palette2026::dark(), 2.0, Some(40)),
        ] {
            let ctx = ContextPopover { window: Some(262_144), used: Some(19_000), fraction: 0.07, preset: 60, pending,
                hand_off: true, ..Default::default() };
            let mut scene = SceneBuilder::new(390.0, 844.0, dpr);
            let mut plates = crate::ui::surface::Plates::default();
            render_context_popover(&mut scene, &pal, &measurer, Rect::new(16.0, 780.0, 50.0, 28.0), &ctx, &mut plates);
            let frame = scene.finish();
            let commands: Vec<_> = frame.commands.iter().chain(&frame.overlay).collect();
            let text = |label: &str| commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Text { text, x, y, line_height, color, align, .. } if text == label => {
                    Some((*x, *y, *line_height, color.clone(), *align))
                }
                _ => None,
            }).unwrap_or_else(|| panic!("{label} missing"));
            let lead = text("Hand off at");
            let now = text("Hand off now");
            assert_eq!(now.3, pal.link.to_css(), "Hand off now keeps the link ink");
            for label in ["40%", "60%", "80%", "Hand off now"] {
                let (_, y, line_height, ..) = text(label);
                assert_eq!((y, line_height), (lead.1, lead.2), "{label} shares the row line");
            }
            for label in ["40%", "60%", "80%"] {
                let (x, y, line_height, _, align) = text(label);
                assert_eq!(align, TextAlign::Center);
                let frame = commands.iter().find_map(|cmd| match cmd {
                    DrawCommand::StrokeRect { rect, width, .. }
                        if rect.x - width <= x && x <= rect.x + rect.w + width && rect.y <= y + line_height * 0.5
                            && y + line_height * 0.5 <= rect.y + rect.h => Some((*rect, *width)),
                    _ => None,
                }).unwrap_or_else(|| panic!("{label} has no outline"));
                let (outline, width) = frame;
                // The outline is inset by half its width on odd device widths.
                let half = (width * dpr).round() as i32 % 2;
                let outer = outline.inset(-(half as f32) * 0.5 / dpr, -(half as f32) * 0.5 / dpr);
                assert!((y + line_height * 0.5 - outer.center_y()).abs() <= 0.25, "{label} vertical {y} {outer:?}");
                assert!((x - (outer.x + outer.w * 0.5)).abs() <= 0.25, "{label} horizontal {x} {outer:?}");
            }
        }
    }

    #[test]
    fn context_popover_aligns_left_edge_and_6px_gap_with_anchor() {
        let pal = Palette2026::light();
        let measurer = CachedTextMeasurer::new();
        let ctx = ContextPopover { window: Some(262_144), used: Some(19_000), fraction: 0.07, preset: 60, ..Default::default() };
        let anchor = Rect::new(40.0, 780.0, 50.0, 28.0);
        let mut scene = SceneBuilder::new(1440.0, 900.0, 1.0);
        let mut plates = crate::ui::surface::Plates::default();
        render_context_popover(&mut scene, &pal, &measurer, anchor, &ctx, &mut plates);
        let frame = scene.finish();
        let pop = frame.hit_regions.iter().find(|h| h.id == "composer:usage_popover").map(|h| h.rect)
            .expect("context popover hit");
        assert_eq!(pop.x, anchor.x);
        assert_eq!(anchor.y - pop.bottom(), POPOVER_ANCHOR_GAP);
    }

    #[test]
    fn the_switch_row_wraps_its_sentence_under_the_label_in_a_narrow_menu() {
        let pal = Palette2026::light();
        let measurer = CachedTextMeasurer::new();
        let switch = crate::deck::DeckMenuItem {
            label: "Single agent".to_owned(),
            detail: Some("One agent with Plan and Ask modes".to_owned()),
            checked: false,
            disabled: false,
            switch: true,
            action: Some(("launchpad:mode".to_owned(), "single".to_owned())),
        };
        let menu = DeckMenu { kind: crate::deck::DeckMenuKind::Permission, items: vec![switch], session_rules: Vec::new() };
        for (viewport, touch, row_h) in [(1440.0, false, 30.0), (200.0, true, 44.0)] {
            let mut scene = SceneBuilder::new(viewport, 900.0, 1.0);
            let mut plates = crate::ui::surface::Plates::default();
            render_deck_menu(&mut scene, &pal, &measurer, Rect::new(8.0, 780.0, 90.0, 28.0), &menu, touch, &mut plates);
            let frame = scene.finish();
            let row = frame.hit_regions.iter().find(|h| h.action == "launchpad:mode").map(|h| h.rect).expect("switch row");
            let texts: Vec<(String, f32)> = frame.all_commands().filter_map(|cmd| match cmd {
                DrawCommand::Text { text, y, .. } => Some((text.clone(), *y)),
                _ => None,
            }).collect();
            let label_y = texts.iter().find(|(t, _)| t == "Single agent").map(|(_, y)| *y).expect("label");
            let detail: String = texts.iter().filter(|(t, _)| t != "Single agent").map(|(t, _)| t.as_str()).collect::<Vec<_>>().join(" ");
            assert_eq!(detail.split_whitespace().collect::<Vec<_>>().join(" "), "One agent with Plan and Ask modes", "the sentence is never cut");
            if viewport > 1000.0 {
                assert_eq!(row.h, row_h, "a wide menu keeps the 30 px row");
                assert!(texts.iter().all(|(_, y)| (y - label_y).abs() < 4.0), "the sentence sits beside the label");
            } else {
                assert!(row.h > row_h, "a narrow menu grows the row for the wrapped sentence ({})", row.h);
                assert!(texts.iter().any(|(_, y)| *y > label_y + 4.0), "the sentence wraps under the label");
            }
        }
    }

    #[test]
    fn deck_menu_toggle_row_aligns_label_to_menu_text_inset() {
        let pal = Palette2026::light();
        let measurer = CachedTextMeasurer::new();
        let menu = DeckMenu {
            kind: crate::deck::DeckMenuKind::Permission,
            items: vec![
                crate::deck::DeckMenuItem {
                    label: "Ask".to_owned(),
                    detail: Some("Confirm risky actions".to_owned()),
                    checked: true,
                    disabled: false,
                    switch: false,
                    action: Some(("composer:set_perm".to_owned(), "ask".to_owned())),
                },
                crate::deck::DeckMenuItem {
                    label: "External inbox".to_owned(),
                    detail: None,
                    checked: true,
                    disabled: false,
                    switch: false,
                    action: Some(("team:toggle_external_inbox".to_owned(), "off".to_owned())),
                },
            ],
            session_rules: Vec::new(),
        };
        let anchor = Rect::new(40.0, 780.0, 90.0, 28.0);
        let mut scene = SceneBuilder::new(1440.0, 900.0, 1.0);
        let mut plates = crate::ui::surface::Plates::default();
        render_deck_menu(&mut scene, &pal, &measurer, anchor, &menu, false, &mut plates);
        let frame = scene.finish();
        let menu_bg = frame.hit_regions.iter().find(|h| h.id == "composer:menu_bg").map(|h| h.rect)
            .expect("deck menu bg");
        let label_x = frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Text { x, text, .. } if text == "External inbox" => Some(*x),
            _ => None,
        }).expect("toggle label");
        assert_eq!(label_x, menu_bg.x + MENU_PAD + MENU_TEXT_X);
    }

    #[test]
    fn context_popover_spacing_and_right_alignment_across_states() {
        let pal = Palette2026::light();
        let measurer = CachedTextMeasurer::new();
        let meta_tm = TypeRole::Meta.metrics();
        let anchor = Rect::new(40.0, 780.0, 50.0, 28.0);
        assert_eq!(SPEED_H, 86.0);

        let cases = [
            ("no_window", None, None, 36.0_f32),
            ("window_no_cache", Some(262_144), None, 80.0_f32),
            (
                "window_with_cache",
                Some(262_144),
                Some(CacheLine::Hit { percent: 50, tokens: 131_072 }),
                104.0_f32,
            ),
        ];

        for (name, window, cache, upper_h) in cases {
            let ctx = ContextPopover {
                window,
                used: Some(19_000),
                fraction: 0.07,
                cached_fraction: cache.map(|_| 0.04),
                preset: 60,
                cache,
                hand_off: true,
                ..Default::default()
            };
            assert_eq!(ctx.height(), upper_h + 86.0, "{name} height");

            let mut scene = SceneBuilder::new(1440.0, 900.0, 1.0);
            let mut plates = crate::ui::surface::Plates::default();
            render_context_popover(&mut scene, &pal, &measurer, anchor, &ctx, &mut plates);
            let frame = scene.finish();
            let commands: Vec<_> = frame.all_commands().collect();
            let pop = frame
                .hit_regions
                .iter()
                .find(|h| h.id == "composer:usage_popover")
                .map(|h| h.rect)
                .expect("context popover hit");
            assert_eq!(pop.h, upper_h + 86.0, "{name} popover height");

            let text_cmd = |needle: &str| {
                commands
                    .iter()
                    .find_map(|cmd| match cmd {
                        DrawCommand::Text { text, x, y, size, mono, align, .. } if text == needle => {
                            Some((*x, *y, *size, *mono, *align))
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("{name}: missing text {needle:?}"))
            };

            let (ctx_x, ctx_y, ctx_sz, ctx_mono, _) = text_cmd("Context");
            let val_text = if window.is_some() { "7%" } else { "19k" };
            let (val_x, val_y, ..) = text_cmd(val_text);
            assert_eq!(val_y - pop.y, 8.0, "{name}: top gap to value row");
            assert_eq!(ctx_y - pop.y, 10.0, "{name}: Context label centered in 20px row");
            assert!(
                (val_x - (ctx_x + measurer.measure_width("Context", ctx_sz, ctx_mono, FontWeight::Regular)) - 6.0).abs() <= 0.01,
                "{name}: Context label to value gap"
            );

            let (sep_center, sep_w) = commands
                .iter()
                .find_map(|cmd| match cmd {
                    DrawCommand::Line { y1, y2, width, .. } if (*y1 - *y2).abs() < 0.01 => Some((*y1, *width)),
                    _ => None,
                })
                .expect("separator line");
            let sep_top = sep_center - sep_w * 0.5;
            assert_eq!(sep_top - pop.y, upper_h, "{name}: separator sits at upper_h");

            let (_, speed_y, ..) = text_cmd("Speed");
            let (_, tokens_y, ..) = text_cmd("Tokens");
            assert_eq!(speed_y - sep_top, 8.0, "{name}: separator to Speed header");
            assert_eq!(tokens_y - speed_y, 3.0 * SPEED_ROW_H, "{name}: Speed row stride");
            assert_eq!(pop.bottom() - (tokens_y + meta_tm.line_height), 8.0, "{name}: Speed bottom gap");

            if window.is_some() {
                let (of_x, of_y, of_sz, of_mono, _) = text_cmd("19k of 262k");
                let of_right = of_x + measurer.measure_width("19k of 262k", of_sz, of_mono, FontWeight::Regular);
                assert_eq!(of_y - pop.y, 10.0, "{name}: token ratio aligned with Context");
                assert!((pop.right() - of_right - 12.0).abs() <= 0.01, "{name}: token ratio right inset");

                let bar = commands
                    .iter()
                    .find_map(|cmd| match cmd {
                        DrawCommand::FillRect { rect, .. }
                            if (rect.h - 6.0).abs() < 0.01 && (rect.w - (pop.w - 24.0)).abs() < 0.01 =>
                        {
                            Some(*rect)
                        }
                        _ => None,
                    })
                    .expect("progress bar");
                assert_eq!(bar.y - pop.y, 36.0, "{name}: progress bar y");

                let now_hit_rect = frame
                    .hit_regions
                    .iter()
                    .find(|h| h.action == "composer:handoff_now")
                    .map(|h| h.rect)
                    .expect("handoff_now hit");
                assert!(
                    (pop.right() - now_hit_rect.right() - 4.0).abs() <= 0.01,
                    "{name}: Hand off now button right inset is 4px"
                );
                let (now_x, _, now_sz, now_mono, now_align) = text_cmd("Hand off now");
                let now_w = measurer.measure_width("Hand off now", now_sz, now_mono, FontWeight::Regular);
                let now_right = match now_align {
                    TextAlign::Left => now_x + now_w,
                    TextAlign::Center => now_x + now_w * 0.5,
                    TextAlign::Right => now_x,
                };
                assert!(
                    (pop.right() - now_right - 12.0).abs() <= 0.5,
                    "{name}: Hand off now text right edge aligns to 12px inset within snap (got {})",
                    pop.right() - now_right
                );
            }

            if cache.is_some() {
                let (c_x, c_y, c_sz, c_mono, _) = text_cmd("Cached");
                let (p_x, ..) = text_cmd("50%");
                let (t_x, t_y, t_sz, t_mono, _) = text_cmd("131k");
                assert_eq!(c_y - pop.y, 80.0, "{name}: Cached y");
                assert_eq!(t_y - pop.y, 80.0, "{name}: Cached tokens y without 0.5 offset");
                assert!(
                    (p_x - (c_x + measurer.measure_width("Cached", c_sz, c_mono, FontWeight::Regular)) - 6.0).abs() <= 0.01,
                    "{name}: Cached label to value gap"
                );
                let t_right = t_x + measurer.measure_width("131k", t_sz, t_mono, FontWeight::Regular);
                assert!((pop.right() - t_right - 12.0).abs() <= 0.01, "{name}: Cached tokens right inset");
            }
        }
    }
}
