use std::collections::BTreeSet;

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::plan::{AskUserOption, PlanItem, PlanStatus};

use crate::plan_row::{draw_plan_step_status, plan_display_title};
use crate::prose;
use crate::tokens::{TREE_GUIDE_STROKE, Palette2026, R_CARD, R_CHIP, RectExt, TOUCH_TARGET, TypeRole, truncate_end};
use crate::ui::{ButtonHit, ButtonKind, ButtonSpec, ButtonTrailing, icon_button};
use crate::ui::{Keycaps, MetaOverflow, hit, meta_row};
use crate::ui::option_row::{self, OPTION_GAP, OptionLayout, OptionText};

const CARD_PAD_X: f32 = 12.0;
const CARD_PAD_Y: f32 = 12.0;
const HEADER_ICON_SIZE: f32 = 16.0;
const HEADER_ICON_GAP: f32 = 8.0;
const SUMMARY_STEPS_GAP: f32 = 8.0;

/// Pending Plan card data rendered inline in the stream.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanCardData {
    pub node_id: i64,
    pub title: Option<String>,
    pub summary: Option<String>,
    pub items: Vec<PlanItem>,
    pub armed: bool,
    pub focused: bool,
    /// Tooltip for `Implement` when currently in Plan mode (e.g. `"Switches to Ask"`).
    pub implement_tooltip: Option<String>,
    /// Collapse progress `1.0` = full pending card, `0.0` = 28 px collapsed row.
    pub collapse_t: f32,
}

/// Pending `ask_user` question card data.
#[derive(Clone, Debug, PartialEq)]
pub struct AskCardData {
    pub call_node_id: i64,
    pub fingerprint: String,
    pub question: String,
    pub options: Vec<AskUserOption>,
    pub multiple: bool,
    pub allow_custom: bool,
    pub armed: bool,
    pub focused: bool,
    pub cursor: usize,
    pub selected: BTreeSet<String>,
    pub has_draft: bool,
}

/// Settled (answered or skipped) `ask_user` row data.
#[derive(Clone, Debug, PartialEq)]
pub struct AskRowData {
    pub call_node_id: i64,
    pub question: String,
    pub options: Vec<AskUserOption>,
    pub selected: Vec<String>,
    pub custom_text: Option<String>,
    pub skipped: bool,
}

/// Wraps `text` into at most `max_lines` lines within `max_w`, breaking on whitespace when
/// possible and by character width for CJK or unbroken tokens. Uses exact byte offsets so
/// repeated words never misalign and truncates the final line cleanly when overflow occurs.
pub(crate) fn wrap_lines(
    measurer: &dyn TextMeasurer,
    text: &str,
    size: f32,
    weight: FontWeight,
    max_w: f32,
    max_lines: usize,
) -> Vec<String> {
    let text = text.trim();
    if text.is_empty() || max_lines == 0 {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0usize;
    let total = text.len();

    while start < total {
        // Skip leading whitespace on subsequent lines.
        if let Some(rest) = text.get(start..) {
            let trimmed_len = rest.len() - rest.trim_start().len();
            start += trimmed_len;
        }
        if start >= total {
            break;
        }
        let Some(rest) = text.get(start..) else {
            break;
        };
        if lines.len() + 1 >= max_lines {
            lines.push(truncate_end(measurer, rest, size, false, weight, max_w));
            return lines;
        }
        if measurer.measure_width(rest, size, false, weight) <= max_w {
            lines.push(rest.to_owned());
            return lines;
        }
        // Scan by character boundaries to find the longest prefix fitting `max_w`.
        let mut last_fit = 0usize;
        let mut last_space: Option<usize> = None;
        for (byte_idx, ch) in rest.char_indices() {
            let next_end = byte_idx + ch.len_utf8();
            let prefix = rest.get(..next_end).unwrap_or("");
            if measurer.measure_width(prefix, size, false, weight) <= max_w {
                last_fit = next_end;
                if ch.is_whitespace() {
                    last_space = Some(byte_idx);
                }
            } else {
                break;
            }
        }
        // Guarantee forward progress even if a single character exceeds `max_w`.
        let break_at = if last_fit == 0 {
            rest.chars().next().map_or(rest.len(), char::len_utf8)
        } else if let Some(sp) = last_space.filter(|&sp| sp > 0) {
            // Only prefer whitespace break if the next char isn't already whitespace.
            let next_is_ws = rest
                .get(last_fit..)
                .and_then(|s| s.chars().next())
                .is_some_and(char::is_whitespace);
            if next_is_ws { last_fit } else { sp }
        } else {
            last_fit
        };
        let line = rest.get(..break_at).unwrap_or("").trim_end();
        lines.push(line.to_owned());
        start += break_at;
    }
    lines
}

/// Renders the unified pending Plan card (or a mid-collapse transition frame).
#[allow(clippy::too_many_arguments)]
pub fn render_plan_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    data: &PlanCardData,
    x: f32,
    y: f32,
    w: f32,
    keys: Keycaps,
) -> f32 {
    let ui_tm = TypeRole::Ui.metrics();
    let inner_x = x + CARD_PAD_X;
    let inner_w = (w - 2.0 * CARD_PAD_X).max(120.0);

    let summary_text = data
        .summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let summary_h = summary_text.map_or(0.0, |s| prose::cached_layout(measurer, s, inner_w, prose::Surface::Card).height);
    let steps_h = (data.items.len() as f32) * 24.0;
    let mut body_h = 0.0_f32;
    if summary_h > 0.0 {
        body_h += summary_h;
    }
    if steps_h > 0.0 {
        if body_h > 0.0 {
            body_h += SUMMARY_STEPS_GAP;
        }
        body_h += steps_h;
    }
    // Header 40 + optional body + 12 gap + 28 buttons + 12 bottom pad.
    let btn_h = crate::ui::button::ButtonSize::Regular.height();
    let full_h = 40.0 + if body_h > 0.0 { body_h + 12.0 } else { 4.0 } + btn_h + CARD_PAD_Y;
    let t = data.collapse_t.clamp(0.0, 1.0);
    let card_h = if t >= 0.999 {
        full_h
    } else {
        28.0 + (full_h - 28.0) * t
    };
    let card = Rect::new(x, y, w, card_h);

    let radius = if t >= 0.999 {
        R_CARD
    } else {
        R_CHIP + (R_CARD - R_CHIP) * t
    };
    scene.fill_rect(card, pal.pause_card, radius);
    if data.focused && t >= 0.999 {
        crate::ui::input::card_focus_ring(scene, pal, card, R_CARD);
    }

    let paint_contents = |scene: &mut SceneBuilder| {
        if t < 0.999 {
            scene.push_clip(card);
        }
        // Header (40 px)
        let title = plan_display_title(data.title.as_deref());
        let icon_col = if t >= 0.999 {
            pal.amber
        } else {
            pal.amber.faded(t.max(0.35))
        };
        let collapsed_hy = (28.0 - HEADER_ICON_SIZE) * 0.5;
        let hy = card.y + if t < 0.999 { collapsed_hy + (CARD_PAD_Y - collapsed_hy) * t } else { CARD_PAD_Y };
        scene.icon(
            IconId::Checklist,
            Rect::new(inner_x, hy, HEADER_ICON_SIZE, HEADER_ICON_SIZE),
            icon_col,
            ICON_STROKE,
        );
        let title_tm = TypeRole::Title.metrics();
        let title_x = inner_x + HEADER_ICON_SIZE + HEADER_ICON_GAP;
        let max_tw = (card.right() - CARD_PAD_X - title_x).max(40.0);
        let shown_title = truncate_end(measurer, title, title_tm.size, false, FontWeight::Medium, max_tw);
        crate::ui::label(scene, title_x, hy + (HEADER_ICON_SIZE - title_tm.line_height) * 0.5, shown_title, pal.fg1, title_tm, FontWeight::Medium, max_tw);

        let mut cy = card.y + 40.0;
        if let Some(summary) = summary_text {
            cy = prose::render(scene, pal, measurer, summary, inner_x, cy, inner_w, None, prose::Surface::Card);
        }
        if !data.items.is_empty() {
            if summary_text.is_some() {
                cy += SUMMARY_STEPS_GAP;
            }
            for item in &data.items {
                let row_cy = cy + 12.0;
                draw_plan_step_status(scene, pal, inner_x, row_cy, PlanStatus::Pending, 0);
                let step_x = inner_x + HEADER_ICON_SIZE + HEADER_ICON_GAP;
                let step_w = (card.right() - CARD_PAD_X - step_x).max(40.0);
                let shown = truncate_end(measurer, &item.title, ui_tm.size, false, FontWeight::Regular, step_w);
                crate::ui::label(scene, step_x, row_cy - ui_tm.line_height * 0.5, shown, pal.fg1, ui_tm, FontWeight::Regular, step_w);
                cy += 24.0;
            }
        }

        // Action row (28 px high, 12 px from bottom)
        let by = card.y + full_h - btn_h - CARD_PAD_Y;
        let mut bx = inner_x;
        let impl_key = keys.chord("Mod+Enter");
        let implement = ButtonSpec::new(ButtonKind::Primary.style().disabled(!data.armed), "Implement");
        let revise = ButtonSpec::new(ButtonKind::Secondary.style(), "Revise");
        let keyed = implement.trailing(ButtonTrailing::Keycap(&impl_key));
        // The keycap shows wherever a keyboard is, unless the two buttons would not fit the card.
        let implement = if !keys.hide_shortcuts && keyed.width(measurer) + 8.0 + revise.width(measurer) <= inner_w {
            keyed
        } else {
            implement
        };
        let impl_r = Rect::new(bx, by, implement.width(measurer), 28.0);
        let mut action = ButtonHit::new("plan:implement", data.node_id.to_string());
        if let Some(tip) = &data.implement_tooltip {
            action = action.tip(tip, None);
        }
        implement.render(scene, pal, measurer, impl_r, Some(action));
        bx = impl_r.right() + 8.0;

        let rev_r = Rect::new(bx, by, revise.width(measurer), 28.0);
        revise.render(scene, pal, measurer, rev_r, Some(ButtonHit::new("plan:revise", data.node_id.to_string())));

        if t < 0.999 {
            scene.pop_clip();
        }
    };

    if t >= 0.999 {
        paint_contents(scene);
    } else {
        scene.with_hits_inert(paint_contents);
    }

    card.bottom()
}

const OPTION_INSET: f32 = 8.0;
const OPTION_KEYCAP: f32 = 18.0;
const OPTION_CHECKBOX: f32 = 14.0;
/// Clear space from the question to the first option and from the last option to `Submit`.
const OPTIONS_GAP_Y: f32 = 12.0;
/// The skip key's face keeps this clear of the card's right edge. Its icon has its own padding,
/// so it lands near the card's 12 text edge.
const SKIP_INSET: f32 = 8.0;
const SKIP_SIZE: f32 = 22.0;
/// Clear space between the question and the skip key.
const QUESTION_SKIP_GAP: f32 = 4.0;

/// Horizontal layout of an option row. Measuring and drawing both read it, so a row wraps exactly
/// when its drawn text would not fit on one line.
#[derive(Clone, Copy, Debug, PartialEq)]
struct OptionTextSpan {
    badge_x: f32,
    badge_w: f32,
    tx: f32,
    right_limit: f32,
}

impl OptionTextSpan {
    fn new(inner_x: f32, inner_w: f32, multiple: bool, show_keycap: bool) -> Self {
        let badge_x = inner_x + OPTION_INSET;
        let badge_w = if multiple { OPTION_CHECKBOX } else if show_keycap { OPTION_KEYCAP } else { 0.0 };
        let tx = badge_x + if badge_w > 0.0 { badge_w + OPTION_INSET } else { 0.0 };
        let trailing_keycap = if multiple && show_keycap { OPTION_KEYCAP + OPTION_INSET } else { 0.0 };
        let right_limit = inner_x + inner_w - OPTION_INSET - trailing_keycap;
        Self { badge_x, badge_w, tx, right_limit }
    }

    fn avail(&self) -> f32 {
        (self.right_limit - self.tx).max(40.0)
    }
}

/// Renders a pending `ask_user` question card (single or multi-select, optional `Other`).
#[allow(clippy::too_many_arguments)]
pub fn render_ask_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    data: &AskCardData,
    x: f32,
    y: f32,
    w: f32,
    coarse: bool,
    can_hover: bool,
) -> f32 {
    let touch = coarse;
    let base_row_h = option_row::single_line_height(touch);
    let show_keycap = can_hover;

    let title_tm = TypeRole::Title.metrics();
    let inner_x = x + CARD_PAD_X;
    let inner_w = (w - 2.0 * CARD_PAD_X).max(120.0);
    let q_x = inner_x + HEADER_ICON_SIZE + HEADER_ICON_GAP;
    let hy = y + CARD_PAD_Y;
    let skip_r = Rect::new(x + w - SKIP_INSET - SKIP_SIZE, hy + (title_tm.line_height - SKIP_SIZE) * 0.5, SKIP_SIZE, SKIP_SIZE);
    // Header wraps question up to 3 lines.
    let q_max_w = (skip_r.x - QUESTION_SKIP_GAP - q_x).max(80.0);
    let q_lines = wrap_lines(measurer, &data.question, title_tm.size, FontWeight::Medium, q_max_w, 3);
    let options_top = CARD_PAD_Y + q_lines.len().max(1) as f32 * title_tm.line_height + OPTIONS_GAP_Y;

    // Rows measure with the same layout they draw with, so the card height is exact.
    let span = OptionTextSpan::new(inner_x, inner_w, data.multiple, show_keycap);
    let rows: Vec<(OptionText<'_>, OptionLayout)> = data.options.iter().map(|opt| {
        let text = OptionText::new(&opt.label, opt.detail.as_deref());
        (text, text.layout(measurer, span.avail(), touch))
    }).collect();
    let row_count = rows.len() + usize::from(data.allow_custom);
    let options_h = rows.iter().map(|(_, layout)| layout.height).sum::<f32>()
        + if data.allow_custom { base_row_h } else { 0.0 }
        + row_count.saturating_sub(1) as f32 * OPTION_GAP;
    let submit_h = crate::ui::button::ButtonSize::Regular.height();
    let footer_h = if data.multiple { OPTIONS_GAP_Y + submit_h } else { 0.0 };
    let card_h = options_top + options_h + footer_h + CARD_PAD_Y;
    let card = Rect::new(x, y, w, card_h);

    scene.fill_rect(card, pal.pause_card, R_CARD);
    if data.focused {
        crate::ui::input::card_focus_ring(scene, pal, card, R_CARD);
    }

    // Card header: Chat icon (amber) + question + Skip X button.
    scene.icon(
        IconId::Chat,
        Rect::new(inner_x, hy + (title_tm.line_height - HEADER_ICON_SIZE) * 0.5, HEADER_ICON_SIZE, HEADER_ICON_SIZE),
        pal.amber,
        ICON_STROKE,
    );
    for (idx, line) in q_lines.iter().enumerate() {
        crate::ui::label(scene, q_x, hy + (idx as f32) * title_tm.line_height, line, pal.fg1, title_tm, FontWeight::Medium, q_max_w);
    }
    let skip_hit = touch.then(|| Rect::new(card.right() - TOUCH_TARGET, card.y, TOUCH_TARGET, TOUCH_TARGET));
    let base_payload = format!("{}:{}", data.call_node_id, data.fingerprint);
    icon_button(scene, pal, skip_r, ButtonKind::Ghost.style().compact(), IconId::X,
        ButtonHit { target: skip_hit, ..ButtonHit::new("ask:skip", &base_payload) }, ("Skip", Some("esc")));

    // Options
    let mut oy = card.y + options_top;
    let OptionTextSpan { badge_x, badge_w, tx, .. } = span;
    for (idx, (opt, (text, layout))) in data.options.iter().zip(&rows).enumerate() {
        let row_r = Rect::new(inner_x, oy, inner_w, layout.height);
        let is_cursor = data.focused && data.cursor == idx;
        let action = if data.multiple { "ask:toggle" } else { "ask:pick" };
        let opt_payload = format!("{base_payload}:{}", opt.id);
        let hit_id = format!("{action}:{opt_payload}");
        crate::ui::menu::menu_row(scene, pal, row_r, &hit_id, is_cursor, scene.motion(&hit_id).hover);

        let rcy = text.draw(scene, pal, measurer, row_r, tx, span.avail(), layout);
        if data.multiple {
            let checked = data.selected.contains(&opt.id);
            let cb = Rect::new(badge_x, rcy - badge_w * 0.5, badge_w, badge_w);
            crate::ui::toggle::option_checkbox(scene, pal, cb, checked);
        } else if show_keycap {
            let kb = Rect::new(badge_x, rcy - badge_w * 0.5, badge_w, badge_w);
            crate::ui::keycap(scene, pal, kb, &(idx + 1).to_string(), crate::ui::KeycapStyle::Default);
        }

        if data.multiple && show_keycap {
            let kb = Rect::new(row_r.right() - OPTION_INSET - OPTION_KEYCAP, rcy - OPTION_KEYCAP * 0.5,
                OPTION_KEYCAP, OPTION_KEYCAP);
            crate::ui::keycap(scene, pal, kb, &(idx + 1).to_string(), crate::ui::KeycapStyle::Default);
        }

        hit(scene, row_r, action, opt_payload);
        oy += layout.height + OPTION_GAP;
    }

    // Optional `Other` row
    if data.allow_custom {
        let other_r = Rect::new(inner_x, oy, inner_w, base_row_h);
        let is_cursor = data.focused && data.cursor == data.options.len();
        let hit_id = format!("ask:other:{base_payload}");
        crate::ui::menu::menu_row(scene, pal, other_r, &hit_id, is_cursor, scene.motion(&hit_id).hover);
        let ocy = other_r.y + other_r.h * 0.5;
        if badge_w > 0.0 {
            let pencil = 14.0;
            scene.icon(
                IconId::Pencil,
                Rect::new(badge_x + (badge_w - pencil) * 0.5, ocy - pencil * 0.5, pencil, pencil),
                pal.fg2,
                ICON_STROKE,
            );
        }
        crate::ui::label_in(scene, Rect::new(tx, other_r.y, span.avail(), other_r.h), "Other", pal.fg2,
            TypeRole::Ui.metrics(), FontWeight::Regular, vf_gpui::scene::TextAlign::Left);
        hit(scene, other_r, "ask:other", base_payload.clone());
        oy += base_row_h + OPTION_GAP;
    }

    // Multi-select `Submit` button
    if data.multiple {
        let by = oy - OPTION_GAP + OPTIONS_GAP_Y;
        let can_submit = data.armed && (!data.selected.is_empty() || data.has_draft);
        let submit = ButtonSpec::new(ButtonKind::Primary.style().disabled(!can_submit), "Submit");
        let sub_r = Rect::new(inner_x, by, submit.width(measurer), submit_h);
        let sub_hit = touch.then(|| Rect::new(sub_r.x, sub_r.y - (TOUCH_TARGET - submit_h) * 0.5, sub_r.w.max(TOUCH_TARGET), TOUCH_TARGET));
        submit.render(scene, pal, measurer, sub_r,
            Some(ButtonHit { target: sub_hit, ..ButtonHit::new("ask:submit", base_payload) }));
    }

    card.bottom()
}

/// Renders a settled (answered or skipped) `ask_user` 28 px collapsed row and its read-only
/// expanded options list.
#[allow(clippy::too_many_arguments)]
pub fn render_ask_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    data: &AskRowData,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    opened: bool,
    reveal: f32,
) -> f32 {
    let row_h = 28.0;
    let row = Rect::new(axis_x - 8.0, y, axis_w + 16.0, row_h);
    let payload = data.call_node_id.to_string();
    let hit_id = format!("ask:toggle_row:{payload}");
    crate::ui::menu::menu_row_hover(scene, pal, row, &hit_id);

    let ui_tm = TypeRole::Ui.metrics();
    let cy = row.y + row_h * 0.5;
    let expandable = !data.options.is_empty() || data.custom_text.is_some();

    if expandable {
        let chev = 11.0;
        scene.icon(
            if opened {
                IconId::ChevDown
            } else {
                IconId::ChevRight
            },
            Rect::new(axis_x, row.y + (row_h - chev) * 0.5, chev, chev),
            pal.fg3,
            ICON_STROKE,
        );
    }
    let icon_x = axis_x + 12.0 + 6.0;
    let chat_size = 16.0;
    scene.icon(
        IconId::Chat,
        Rect::new(icon_x, row.y + (row_h - chat_size) * 0.5, chat_size, chat_size),
        pal.fg3,
        ICON_STROKE,
    );

    let lx = icon_x + chat_size + 6.0;
    let total_avail = (axis_x + axis_w - lx).max(60.0);
    let q_max = (total_avail * 0.55).max(40.0);
    let shown_q = truncate_end(measurer, &data.question, ui_tm.size, false, FontWeight::Regular, q_max);
    let (ans_text, ans_col) = if data.skipped {
        ("Skipped".to_owned(), pal.fg3)
    } else {
        let mut parts: Vec<String> = data
            .selected
            .iter()
            .map(|id| {
                data.options
                    .iter()
                    .find(|o| o.id == *id)
                    .map_or_else(|| id.clone(), |o| o.label.clone())
            })
            .collect();
        if let Some(custom) = data.custom_text.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            parts.push(custom.to_owned());
        }
        if parts.is_empty() {
            ("Skipped".to_owned(), pal.fg3)
        } else {
            (parts.join(", "), pal.fg1)
        }
    };
    meta_row(
        scene, measurer, Rect::new(lx, cy - ui_tm.line_height * 0.5, total_avail, ui_tm.line_height), ui_tm,
        [(shown_q, pal.fg2), (ans_text, ans_col)], MetaOverflow::Ellipsis, false, FontWeight::Regular,
    );

    if expandable {
        hit(scene, row, "ask:toggle_row", payload);
    }

    let mut cur_y = row.bottom();
    if expandable && reveal > 0.001 {
        let body_top = cur_y + 2.0;
        let rail_x = axis_x + 5.0;
        let extra_custom = data
            .custom_text
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let rows = data.options.len() + usize::from(extra_custom.is_some());
        let full_h = (rows as f32) * 24.0;
        let shown_h = if reveal >= 0.999 {
            full_h
        } else {
            (full_h * reveal).max(0.0)
        };
        let clip = Rect::new(axis_x - 8.0, body_top, axis_w + 16.0, shown_h);
        scene.push_clip(clip);
        let mut iy = body_top;
        let check_size = 14.0;
        let check_x = icon_x + (chat_size - check_size) * 0.5;
        for opt in &data.options {
            let rcy = iy + 12.0;
            let picked = !data.skipped && data.selected.iter().any(|id| id == &opt.id);
            if picked {
                scene.icon(
                    IconId::Check,
                    Rect::new(check_x, rcy - check_size * 0.5, check_size, check_size),
                    pal.fg2,
                    ICON_STROKE,
                );
            }
            let tx = lx;
            let avail = (axis_x + axis_w - tx).max(24.0);
            let weight = if picked { FontWeight::Medium } else { FontWeight::Regular };
            let shown = truncate_end(measurer, &opt.label, ui_tm.size, false, weight, avail);
            crate::ui::label(scene, tx, rcy - ui_tm.line_height * 0.5, shown, if picked { pal.fg1 } else { pal.fg3 }, ui_tm, weight, avail);
            iy += 24.0;
        }
        if let Some(custom) = extra_custom {
            let rcy = iy + 12.0;
            scene.icon(
                IconId::Check,
                Rect::new(check_x, rcy - check_size * 0.5, check_size, check_size),
                pal.fg2,
                ICON_STROKE,
            );
            let tx = lx;
            let avail = (axis_x + axis_w - tx).max(24.0);
            let shown = truncate_end(measurer, custom, ui_tm.size, false, FontWeight::Medium, avail);
            crate::ui::label(scene, tx, rcy - ui_tm.line_height * 0.5, shown, pal.fg1, ui_tm, FontWeight::Medium, avail);
            iy += 24.0;
        }
        if iy > body_top + 2.0 {
            scene.line(rail_x, body_top + 2.0, rail_x, iy - 4.0, pal.line, TREE_GUIDE_STROKE);
        }
        scene.pop_clip();
        cur_y = body_top + shown_h;
    }
    cur_y
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::CachedTextMeasurer;
    use vf_gpui::theme::ThemeMode;

    fn text_at(frame: &vf_gpui::scene::SceneFrame, needle: &str) -> Option<(f32, f32, String)> {
        frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Text { x, y, text, .. } if text.starts_with(needle) => Some((*x, *y, text.clone())),
            _ => None,
        })
    }

    fn ask(options: Vec<(&str, Option<&str>)>, multiple: bool, allow_custom: bool) -> AskCardData {
        AskCardData {
            call_node_id: 1,
            fingerprint: "fp".to_owned(),
            question: "Pick one".to_owned(),
            options: options.into_iter().map(|(label, detail)| AskUserOption {
                id: label.to_owned(),
                label: label.to_owned(),
                detail: detail.map(str::to_owned),
                recommended: false,
            }).collect(),
            multiple,
            allow_custom,
            armed: true,
            focused: false,
            cursor: 0,
            selected: BTreeSet::new(),
            has_draft: false,
        }
    }

    #[test]
    fn option_rows_wrap_exactly_when_the_drawn_text_would_overflow() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let (card_x, card_w) = (0.0, 600.0);
        for (multiple, can_hover) in [(false, false), (false, true), (true, false), (true, true)] {
            let span = OptionTextSpan::new(card_x + CARD_PAD_X, card_w - 2.0 * CARD_PAD_X, multiple, can_hover);
            let avail = span.right_limit - span.tx;
            for (extra, wraps) in [(0.0, false), (1.0, true)] {
                let case = format!("multiple={multiple} keycap={can_hover} extra={extra}");
                let mut measurer = CachedTextMeasurer::new();
                measurer.insert_width("Label", ui.size, false, FontWeight::Regular, 100.0);
                measurer.insert_width("Detail", meta.size, false, FontWeight::Regular, avail - 108.0 + extra);
                let data = ask(vec![("Label", Some("Detail"))], multiple, false);
                let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
                let card_h = render_ask_card(&mut scene, &pal, &measurer, &data, card_x, 0.0, card_w, false, can_hover);
                let frame = scene.finish();
                let (label_x, label_y, _) = text_at(&frame, "Label").expect("label");
                let (detail_x, detail_y, detail) = text_at(&frame, "Deta").expect("detail");
                assert_eq!(label_x, span.tx, "{case}: label starts at the measured text edge");
                assert_eq!(detail, "Detail", "{case}: the detail is never cut");
                let row_h = if wraps { option_row::two_line_height(false) } else { option_row::single_line_height(false) };
                let title_bottom = CARD_PAD_Y + TypeRole::Title.metrics().line_height;
                let submit_h = if multiple { OPTIONS_GAP_Y + crate::ui::button::ButtonSize::Regular.height() } else { 0.0 };
                assert_eq!(card_h, title_bottom + OPTIONS_GAP_Y + row_h + submit_h + CARD_PAD_Y, "{case}: card height");
                if wraps {
                    assert_eq!((detail_x, detail_y), (span.tx, label_y + ui.line_height + 2.0), "{case}: detail on the second line");
                } else {
                    assert_eq!((detail_x, detail_y + meta.line_height * 0.5), (span.tx + 108.0, label_y + ui.line_height * 0.5),
                        "{case}: detail beside the label, on its center line");
                }
            }
        }
    }

    #[test]
    fn premeasured_card_height_matches_the_drawn_rows_and_submit() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measurer = CachedTextMeasurer::new();
        let long = "Keep the current branch and replay every pending step against the new base";
        for (touch, multiple, custom) in [(false, false, false), (false, true, true), (true, false, true), (true, true, false)] {
            let case = format!("touch={touch} multiple={multiple} other={custom}");
            let mut data = ask(vec![("Short", None), ("Rebase", Some(long)), ("Merge", Some("fast"))], multiple, custom);
            data.selected.insert("Short".to_owned());
            let mut scene = SceneBuilder::new(800.0, 900.0, 1.0);
            let card_h = render_ask_card(&mut scene, &pal, &measurer, &data, 0.0, 0.0, 420.0, touch, !touch);
            let frame = scene.finish();
            let rows: Vec<Rect> = frame.hit_regions.iter()
                .filter(|h| matches!(h.action.as_str(), "ask:pick" | "ask:toggle" | "ask:other")).map(|h| h.rect).collect();
            assert_eq!(rows.len(), 3 + usize::from(custom), "{case}");
            let span = OptionTextSpan::new(CARD_PAD_X, 420.0 - 2.0 * CARD_PAD_X, multiple, !touch);
            let want_long = OptionText::new("Rebase", Some(long)).layout(&measurer, span.avail(), touch);
            assert!(want_long.wraps(), "{case}: the long detail wraps");
            assert_eq!(rows[1].h, want_long.height, "{case}: wrapped row matches measured height");
            for pair in rows.windows(2) {
                assert_eq!(pair[1].y - pair[0].bottom(), OPTION_GAP, "{case}");
            }
            let (_, question_y, _) = text_at(&frame, "Pick one").expect("question");
            assert_eq!(rows[0].y - (question_y + TypeRole::Title.metrics().line_height), OPTIONS_GAP_Y, "{case}: question to options");
            let last = rows.last().expect("rows").bottom();
            let bottom = if multiple {
                let submit = frame.hit_regions.iter().find(|h| h.action == "ask:submit").map(|h| h.rect).expect("submit");
                let face_y = if touch { submit.y + (submit.h - crate::ui::button::ButtonSize::Regular.height()) * 0.5 } else { submit.y };
                assert_eq!(face_y - last, OPTIONS_GAP_Y, "{case}: last option to Submit");
                face_y + crate::ui::button::ButtonSize::Regular.height()
            } else {
                last
            };
            assert_eq!(card_h - bottom, CARD_PAD_Y, "{case}: drawn rows fill the measured card");
        }
    }

    #[test]
    fn skip_key_keeps_8_from_the_card_edge_and_4_from_the_question() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let mut measurer = CachedTextMeasurer::new();
        let title = TypeRole::Title.metrics();
        let card_w = 420.0;
        let q_x = CARD_PAD_X + HEADER_ICON_SIZE + HEADER_ICON_GAP;
        let room = card_w - SKIP_INSET - SKIP_SIZE - QUESTION_SKIP_GAP - q_x;
        let mut data = ask(vec![("A", None)], false, false);
        data.question = "Fits".to_owned();
        measurer.insert_width("Fits", title.size, false, FontWeight::Medium, room);
        let mut scene = SceneBuilder::new(800.0, 400.0, 1.0);
        render_ask_card(&mut scene, &pal, &measurer, &data, 0.0, 0.0, card_w, false, true);
        let frame = scene.finish();
        let skip = frame.hit_regions.iter().find(|h| h.action == "ask:skip").map(|h| h.rect).expect("skip");
        assert_eq!(card_w - skip.right(), SKIP_INSET);
        let (qx, _, shown) = text_at(&frame, "Fits").expect("question");
        assert_eq!(shown, "Fits", "a question exactly as wide as its room keeps one line");
        assert_eq!(skip.x - (qx + room), QUESTION_SKIP_GAP);
    }

    #[test]
    fn short_detail_with_tight_room_and_outer_whitespace_renders_on_one_line() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let (card_x, card_w) = (0.0, 400.0);
        let span = OptionTextSpan::new(card_x + CARD_PAD_X, card_w - 2.0 * CARD_PAD_X, false, true);
        let avail = span.right_limit - span.tx;
        let mut measurer = CachedTextMeasurer::new();
        // Leave exactly 12px (<= 16px) for the trimmed detail "v2", while the untrimmed string is wider.
        measurer.insert_width("Target", ui.size, false, FontWeight::Regular, avail - 20.0);
        measurer.insert_width("v2", meta.size, false, FontWeight::Regular, 12.0);
        measurer.insert_width("  v2  ", meta.size, false, FontWeight::Regular, 40.0);
        let data = ask(vec![("Target", Some("  v2  "))], false, false);
        let mut scene = SceneBuilder::new(600.0, 400.0, 1.0);
        render_ask_card(&mut scene, &pal, &measurer, &data, card_x, 0.0, card_w, false, true);
        let frame = scene.finish();
        let (_, label_y, _) = text_at(&frame, "Target").expect("label");
        let (detail_x, detail_y, detail) = text_at(&frame, "v2").expect("short detail should render");
        assert_eq!(detail, "v2");
        assert_eq!(detail_y + meta.line_height * 0.5, label_y + ui.line_height * 0.5);
        assert_eq!(detail_x, span.tx + (avail - 20.0) + 8.0);
    }

    #[test]
    fn settled_ask_row_centers_its_chevron_vertically() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measurer = CachedTextMeasurer::new();
        let data = AskRowData {
            call_node_id: 3,
            question: "Which mode?".to_owned(),
            options: vec![AskUserOption {
                id: "fast".to_owned(),
                label: "Fast".to_owned(),
                detail: None,
                recommended: false,
            }],
            selected: vec!["fast".to_owned()],
            custom_text: None,
            skipped: false,
        };
        let mut scene = SceneBuilder::new(600.0, 200.0, 2.0);
        let row_y = 20.0;
        render_ask_row(&mut scene, &pal, &measurer, &data, 40.0, row_y, 400.0, false, 0.0);
        let frame = scene.finish();
        let chev = frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Icon { id: IconId::ChevRight, rect, .. } => Some(*rect),
            _ => None,
        }).expect("chevron");
        assert_eq!(chev.y, row_y + (28.0 - chev.h) * 0.5);
    }

    #[test]
    fn multiline_option_detail_grows_card_and_aligns_following_rows_and_badges() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let (ui, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
        let measurer = CachedTextMeasurer::new();
        let long = "Clears all cached build artifacts across the workspace, rewrites the fixture index from the active branch, runs the full browser verification pass from scratch, and records a fresh baseline before resuming the paused turn.";
        let data = ask(
            vec![
                ("Keep base", Some("Fast")),
                ("Replay commits", Some("Keeps linear history with no extra merge commit.")),
                ("Rebuild cache", Some(long)),
            ],
            false,
            false,
        );
        let card_w = 420.0;
        for touch in [false, true] {
            let can_hover = !touch;
            let span = OptionTextSpan::new(CARD_PAD_X, card_w - 2.0 * CARD_PAD_X, false, can_hover);
            let want = OptionText::new("Rebuild cache", Some(long)).layout(&measurer, span.avail(), touch);
            assert!(want.detail_lines.len() >= 3, "touch={touch}: expected >= 3 lines");
            let mut scene = SceneBuilder::new(800.0, 900.0, 1.0);
            let card_h = render_ask_card(&mut scene, &pal, &measurer, &data, 0.0, 0.0, card_w, touch, can_hover);
            let frame = scene.finish();
            let rows: Vec<Rect> = frame.hit_regions.iter()
                .filter(|h| h.action == "ask:pick")
                .map(|h| h.rect)
                .collect();
            assert_eq!(rows.len(), 3, "touch={touch}");
            assert_eq!(rows[0].h, option_row::single_line_height(touch), "touch={touch}: short option");
            assert_eq!(
                rows[2].h,
                option_row::two_line_height(touch) + (want.detail_lines.len() - 1) as f32 * meta.line_height,
                "touch={touch}: multiline row height"
            );
            for pair in rows.windows(2) {
                assert_eq!(pair[1].y - pair[0].bottom(), OPTION_GAP, "touch={touch}");
            }
            assert_eq!(card_h - rows[2].bottom(), CARD_PAD_Y, "touch={touch}: card bottom aligns");
            let (_, label_y, _) = text_at(&frame, "Rebuild cache").expect("label");
            let label_cy = label_y + ui.line_height * 0.5;
            if can_hover {
                let keycap_y = frame.all_commands().find_map(|cmd| match cmd {
                    DrawCommand::Text { y, text, line_height, .. } if text == "3" => Some(*y + *line_height * 0.5),
                    _ => None,
                }).expect("keycap 3");
                assert!((keycap_y - label_cy).abs() <= 0.5, "touch={touch}: keycap aligns to label center");
            }
            for line in &want.detail_lines {
                assert!(
                    frame.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == line)),
                    "touch={touch}: missing wrapped detail line {line:?}"
                );
            }
        }
    }
}
