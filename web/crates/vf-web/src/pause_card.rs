use std::collections::BTreeSet;

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::plan::{AskUserOption, PlanItem, PlanStatus};

use crate::plan_row::{draw_plan_step_status, plan_display_title};
use crate::prose;
use crate::tokens::{TREE_GUIDE_STROKE, Palette2026, R_CARD, R_CHIP, RectExt, TypeRole, truncate_end};
use crate::ui::{ButtonHit, ButtonKind, ButtonSpec, ButtonTrailing, icon_button};
use crate::ui::{Keycaps, MetaOverflow, hit, meta_row};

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
            lines.push(truncate_end(measurer, rest, size, false, max_w));
            return lines;
        }
        if measurer.measure_weighted(rest, size, false, weight) <= max_w {
            lines.push(rest.to_owned());
            return lines;
        }
        // Scan by character boundaries to find the longest prefix fitting `max_w`.
        let mut last_fit = 0usize;
        let mut last_space: Option<usize> = None;
        for (byte_idx, ch) in rest.char_indices() {
            let next_end = byte_idx + ch.len_utf8();
            let prefix = rest.get(..next_end).unwrap_or("");
            if measurer.measure_weighted(prefix, size, false, weight) <= max_w {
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
    narrow: bool,
) -> f32 {
    let ui_tm = TypeRole::Ui.metrics();
    let inner_x = x + 13.0;
    let inner_w = (w - 26.0).max(120.0);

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
            body_h += 10.0;
        }
        body_h += steps_h;
    }
    // Header 40 + optional body + 12 gap + 28 buttons + 12 bottom pad.
    let full_h = 40.0 + if body_h > 0.0 { body_h + 12.0 } else { 4.0 } + 28.0 + 12.0;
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
        let hy = card.y + if t < 0.999 { 6.0 + 6.0 * t } else { 12.0 };
        scene.icon(
            IconId::Checklist,
            Rect::new(card.x + 13.0, hy, 16.0, 16.0),
            icon_col,
            ICON_STROKE,
        );
        let title_tm = TypeRole::Title.metrics();
        let max_tw = (card.w - 50.0).max(40.0);
        let shown_title = truncate_end(measurer, title, title_tm.size, false, max_tw);
        scene.text(
            card.x + 37.0,
            hy + (16.0 - title_tm.line_height) * 0.5,
            shown_title,
            pal.fg1,
            title_tm.size,
            title_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(max_tw),
        );

        let mut cy = card.y + 40.0;
        if let Some(summary) = summary_text {
            cy = prose::render(scene, pal, measurer, summary, inner_x, cy, inner_w, None, prose::Surface::Card);
        }
        if !data.items.is_empty() {
            if summary_text.is_some() {
                cy += 10.0;
            }
            for item in &data.items {
                let row_cy = cy + 12.0;
                draw_plan_step_status(scene, pal, inner_x, row_cy, PlanStatus::Pending, 0);
                let step_x = card.x + 37.0;
                let step_w = (card.right() - 13.0 - step_x).max(40.0);
                let shown = truncate_end(measurer, &item.title, ui_tm.size, false, step_w);
                scene.text(
                    step_x,
                    row_cy - ui_tm.line_height * 0.5,
                    shown,
                    pal.fg1,
                    ui_tm.size,
                    ui_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(step_w),
                );
                cy += 24.0;
            }
        }

        // Action row (28 px high, 12 px from bottom)
        let by = card.y + full_h - 40.0;
        let mut bx = card.x + 13.0;
        let impl_key = keys.chord("Mod+Enter");
        let mut implement = ButtonSpec::new(ButtonKind::Primary.style().disabled(!data.armed), "Implement");
        if !keys.hide_shortcuts && !narrow {
            implement = implement.trailing(ButtonTrailing::Keycap(&impl_key));
        }
        let impl_r = Rect::new(bx, by, implement.width(measurer), 28.0);
        let mut action = ButtonHit::new("plan:implement", data.node_id.to_string());
        if let Some(tip) = &data.implement_tooltip {
            action = action.tip(tip, None);
        }
        implement.render(scene, pal, measurer, impl_r, Some(action));
        bx = impl_r.right() + 8.0;

        let revise = ButtonSpec::new(ButtonKind::Secondary.style(), "Revise");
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
    narrow: bool,
    coarse: bool,
    can_hover: bool,
) -> f32 {
    let ui_tm = TypeRole::Ui.metrics();
    let touch = narrow || coarse;
    let base_row_h = if touch { 44.0 } else { 32.0 };
    let two_line_row_h = if touch { 56.0 } else { 50.0 };
    let show_keycap = can_hover && !narrow;

    let title_tm = TypeRole::Title.metrics();
    // Header wraps question up to 3 lines.
    let q_max_w = (w - 37.0 - 40.0).max(80.0);
    let q_lines = wrap_lines(measurer, &data.question, title_tm.size, FontWeight::Medium, q_max_w, 3);
    let header_h = (22.0 + (q_lines.len().max(1) as f32) * title_tm.line_height).max(40.0);

    // Pre-measure option rows so card height is exact.
    let inner_x = x + 13.0;
    let inner_w = (w - 26.0).max(120.0);
    let span = OptionTextSpan::new(inner_x, inner_w, data.multiple, show_keycap);
    let mut row_heights: Vec<(f32, bool)> = Vec::with_capacity(data.options.len());
    for opt in &data.options {
        let text_avail = span.avail();
        let label_w = measurer.measure_width(&opt.label, ui_tm.size, false);
        let wrap_detail = opt.detail.as_deref().is_some_and(|d| {
            !d.trim().is_empty()
                && label_w + 8.0 + measurer.measure_width(d, ui_tm.size, false) > text_avail
        });
        row_heights.push((if wrap_detail { two_line_row_h } else { base_row_h }, wrap_detail));
    }

    let options_h: f32 = row_heights.iter().map(|(h, _)| *h).sum::<f32>()
        + (row_heights.len().saturating_sub(1) as f32) * 2.0;
    let other_h = if data.allow_custom { base_row_h + 2.0 } else { 0.0 };
    let footer_h = if data.multiple { 12.0 + 28.0 } else { 0.0 };
    let card_h = header_h + 2.0 + options_h + other_h + footer_h + 12.0;
    let card = Rect::new(x, y, w, card_h);

    scene.fill_rect(card, pal.pause_card, R_CARD);
    if data.focused {
        crate::ui::input::card_focus_ring(scene, pal, card, R_CARD);
    }

    // Card header: Chat icon (amber) + question + Skip X button.
    let hy = card.y + 12.0;
    scene.icon(
        IconId::Chat,
        Rect::new(card.x + 13.0, hy + 4.0, 16.0, 16.0),
        pal.amber,
        ICON_STROKE,
    );
    for (idx, line) in q_lines.iter().enumerate() {
        scene.text(
            card.x + 37.0,
            hy + (idx as f32) * title_tm.line_height,
            line,
            pal.fg1,
            title_tm.size,
            title_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(q_max_w),
        );
    }
    let skip_r = Rect::new(card.right() - 11.0 - 22.0, hy + title_tm.line_height * 0.5 - 11.0, 22.0, 22.0);
    let skip_hit = touch.then(|| Rect::new(card.right() - 44.0, card.y, 44.0, 44.0));
    let base_payload = format!("{}:{}", data.call_node_id, data.fingerprint);
    icon_button(scene, pal, skip_r, ButtonKind::Ghost.style().compact(), IconId::X,
        ButtonHit { target: skip_hit, ..ButtonHit::new("ask:skip", &base_payload) }, ("Skip", Some("esc")));

    // Options
    let mut oy = card.y + header_h + 2.0;
    let OptionTextSpan { badge_x, badge_w, tx, right_limit } = span;
    for (idx, opt) in data.options.iter().enumerate() {
        let (rh, wrap_detail) = row_heights.get(idx).copied().unwrap_or((base_row_h, false));
        let row_r = Rect::new(inner_x, oy, inner_w, rh);
        let is_cursor = data.focused && data.cursor == idx;
        let action = if data.multiple { "ask:toggle" } else { "ask:pick" };
        let opt_payload = format!("{base_payload}:{}", opt.id);
        let hit_id = format!("{action}:{opt_payload}");
        crate::ui::menu::menu_row(scene, pal, row_r, &hit_id, is_cursor, scene.motion(&hit_id).hover);

        let rcy = if wrap_detail {
            row_r.y + 16.0
        } else {
            row_r.y + row_r.h * 0.5
        };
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

        let avail = span.avail();
        let shown_lbl = truncate_end(measurer, &opt.label, ui_tm.size, false, avail);
        let lbl_w = measurer.measure_width(&shown_lbl, ui_tm.size, false);
        scene.text(
            tx,
            rcy - ui_tm.line_height * 0.5,
            shown_lbl,
            pal.fg1,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(avail),
        );

        if let Some(detail) = opt.detail.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if wrap_detail {
                let shown_d = truncate_end(measurer, detail, ui_tm.size, false, avail);
                scene.text(
                    tx,
                    rcy + ui_tm.line_height * 0.5 + 1.0,
                    shown_d,
                    pal.fg3,
                    ui_tm.size,
                    ui_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(avail),
                );
            } else {
                let dx = tx + lbl_w + 8.0;
                let davail = (right_limit - dx).max(0.0);
                if davail > 16.0 {
                    let shown_d = truncate_end(measurer, detail, ui_tm.size, false, davail);
                    scene.text(
                        dx,
                        rcy - ui_tm.line_height * 0.5,
                        shown_d,
                        pal.fg3,
                        ui_tm.size,
                        ui_tm.line_height,
                        false,
                        FontWeight::Regular,
                        false,
                        Some(davail),
                    );
                }
            }
        }

        hit(scene, row_r, action, opt_payload);
        oy += rh + 2.0;
    }

    // Optional `Other` row
    if data.allow_custom {
        let other_r = Rect::new(inner_x, oy, inner_w, base_row_h);
        let is_cursor = data.focused && data.cursor == data.options.len();
        let hit_id = format!("ask:other:{base_payload}");
        crate::ui::menu::menu_row(scene, pal, other_r, &hit_id, is_cursor, scene.motion(&hit_id).hover);
        let ocy = other_r.y + other_r.h * 0.5;
        if badge_w > 0.0 {
            scene.icon(
                IconId::Pencil,
                Rect::new(badge_x + (badge_w - 14.0) * 0.5, ocy - 7.0, 14.0, 14.0),
                pal.fg2,
                ICON_STROKE,
            );
        }
        scene.text(
            tx,
            ocy - ui_tm.line_height * 0.5,
            "Other",
            pal.fg2,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
        hit(scene, other_r, "ask:other", base_payload.clone());
        oy += base_row_h + 2.0;
    }

    // Multi-select `Submit` button
    if data.multiple {
        let by = oy + 10.0;
        let can_submit = data.armed && (!data.selected.is_empty() || data.has_draft);
        let submit = ButtonSpec::new(ButtonKind::Primary.style().disabled(!can_submit), "Submit");
        let sub_r = Rect::new(inner_x, by, submit.width(measurer), 28.0);
        let sub_hit = touch.then(|| Rect::new(sub_r.x, sub_r.y - 8.0, sub_r.w.max(44.0), 44.0));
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
    let row = Rect::new(axis_x - 8.0, y, axis_w + 16.0, 28.0);
    let payload = data.call_node_id.to_string();
    let hit_id = format!("ask:toggle_row:{payload}");
    crate::ui::menu::menu_row_hover(scene, pal, row, &hit_id);

    let ui_tm = TypeRole::Ui.metrics();
    let cy = row.y + 14.0;
    let expandable = !data.options.is_empty() || data.custom_text.is_some();

    if expandable {
        scene.icon(
            if opened {
                IconId::ChevDown
            } else {
                IconId::ChevRight
            },
            Rect::new(axis_x, cy - 6.5, 11.0, 11.0),
            pal.fg3,
            ICON_STROKE,
        );
    }
    scene.icon(
        IconId::Chat,
        Rect::new(axis_x + 18.0, cy - 8.0, 16.0, 16.0),
        pal.fg3,
        ICON_STROKE,
    );

    let lx = axis_x + 40.0;
    let total_avail = (axis_x + axis_w - lx).max(60.0);
    let q_max = (total_avail * 0.55).max(40.0);
    let shown_q = truncate_end(measurer, &data.question, ui_tm.size, false, q_max);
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
        for opt in &data.options {
            let rcy = iy + 12.0;
            let picked = !data.skipped && data.selected.iter().any(|id| id == &opt.id);
            if picked {
                scene.icon(
                    IconId::Check,
                    Rect::new(axis_x + 19.0, rcy - 7.0, 14.0, 14.0),
                    pal.fg2,
                    ICON_STROKE,
                );
            }
            let tx = axis_x + 40.0;
            let avail = (axis_x + axis_w - tx).max(24.0);
            let shown = truncate_end(measurer, &opt.label, ui_tm.size, false, avail);
            scene.text(
                tx,
                rcy - ui_tm.line_height * 0.5,
                shown,
                if picked { pal.fg1 } else { pal.fg3 },
                ui_tm.size,
                ui_tm.line_height,
                false,
                if picked {
                    FontWeight::Medium
                } else {
                    FontWeight::Regular
                },
                false,
                Some(avail),
            );
            iy += 24.0;
        }
        if let Some(custom) = extra_custom {
            let rcy = iy + 12.0;
            scene.icon(
                IconId::Check,
                Rect::new(axis_x + 19.0, rcy - 7.0, 14.0, 14.0),
                pal.fg2,
                ICON_STROKE,
            );
            let tx = axis_x + 40.0;
            let avail = (axis_x + axis_w - tx).max(24.0);
            let shown = truncate_end(measurer, custom, ui_tm.size, false, avail);
            scene.text(
                tx,
                rcy - ui_tm.line_height * 0.5,
                shown,
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(avail),
            );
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

    #[test]
    fn option_rows_wrap_exactly_when_the_drawn_text_would_overflow() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let size = TypeRole::Ui.metrics().size;
        let (card_x, card_w) = (0.0, 600.0);
        for (multiple, can_hover) in [(false, false), (false, true), (true, false), (true, true)] {
            let span = OptionTextSpan::new(card_x + 13.0, card_w - 26.0, multiple, can_hover);
            let avail = span.right_limit - span.tx;
            for (extra, wraps) in [(0.0, false), (1.0, true)] {
                let case = format!("multiple={multiple} keycap={can_hover} extra={extra}");
                let mut measurer = CachedTextMeasurer::new();
                measurer.insert_width("Label", size, false, FontWeight::Regular, 100.0);
                measurer.insert_width("Detail", size, false, FontWeight::Regular, avail - 108.0 + extra);
                let data = AskCardData {
                    call_node_id: 1,
                    fingerprint: "fp".to_owned(),
                    question: "Pick one".to_owned(),
                    options: vec![AskUserOption {
                        id: "a".to_owned(),
                        label: "Label".to_owned(),
                        detail: Some("Detail".to_owned()),
                        recommended: false,
                    }],
                    multiple,
                    allow_custom: false,
                    armed: true,
                    focused: false,
                    cursor: 0,
                    selected: BTreeSet::new(),
                    has_draft: false,
                };
                let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
                let card_h = render_ask_card(&mut scene, &pal, &measurer, &data, card_x, 0.0, card_w, false, false, can_hover);
                let frame = scene.finish();
                let (label_x, label_y, _) = text_at(&frame, "Label").expect("label");
                let (detail_x, detail_y, detail) = text_at(&frame, "Deta").expect("detail");
                assert_eq!(label_x, span.tx, "{case}: label starts at the measured text edge");
                assert_eq!(detail, "Detail", "{case}: the detail is never cut");
                let row_h = if wraps { 50.0 } else { 32.0 };
                let header_h = 22.0 + TypeRole::Title.metrics().line_height;
                let submit_h = if multiple { 12.0 + 28.0 } else { 0.0 };
                assert_eq!(card_h, header_h + 2.0 + row_h + submit_h + 12.0, "{case}: card height");
                if wraps {
                    assert_eq!((detail_x, detail_y > label_y), (span.tx, true), "{case}: detail on the second line");
                } else {
                    assert_eq!((detail_x, detail_y), (span.tx + 108.0, label_y), "{case}: detail beside the label");
                }
            }
        }
    }
}
