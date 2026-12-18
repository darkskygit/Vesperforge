use crate::ui::surface::{FloatDepth, FloatKind, float};
use vf_gpui::anchor::DomAnchor;
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, PathData, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeMetrics};
use vf_gpui::theme::Color;
use vf_harness_proto::tree::NodeKind;

use crate::app::VfWebApp;
use crate::bridge::tree;
use crate::ui::{
    ButtonHit, ButtonKind, ButtonSpec, ControlSurface, KEYCAP_H, Keycaps, SWITCH_W, block_hits,
    format_clock, hit, hit_styled, match_label, match_spans, segmented_for_pointer,
    segmented_width_for_pointer, switch,
};
use crate::tokens::{DOT_STROKE, HAIRLINE, PALETTE_TOP, Palette2026, RectExt, TOUCH_TARGET, TypeRole, pointer_size, truncate_end};

const TREE_BRANCH_STROKE: f32 = 1.5;
const HEADER_ROW_H: f32 = 48.0;
const NODE_ICON_SIZE: f32 = 12.0;
/// Clear space between the widest node icon edge and the row title.
const NODE_ICON_GAP: f32 = 6.0;
/// Clear space between a row title and the time or hidden count to its right.
const TITLE_READOUT_GAP: f32 = 8.0;
/// Clear space between a line of text and the full width button under it in the stacked footer.
const STACKED_BUTTON_GAP: f32 = 8.0;
/// A panel narrower than this stacks its header and footer. A stage narrower than this gets a sheet that fills it.
const STACK_BELOW: f32 = 560.0;
/// The floating panel keeps 24 clear of each stage edge.
const FLOAT_INSET: f32 = 24.0;
const FLOAT_MAX_W: f32 = 720.0;

/// The navigator fills the stage as a sheet when a floating panel would have to stack anyway.
pub(crate) fn fills_stage(stage: Rect) -> bool {
    stage.w < STACK_BELOW
}

/// The panel's left edge and width. It never leaves the stage, so a docked rail stays clear of it.
fn panel_span(stage: Rect) -> (f32, f32) {
    if fills_stage(stage) {
        (stage.x, stage.w)
    } else {
        let width = FLOAT_MAX_W.min((stage.w - 2.0 * FLOAT_INSET).max(1.0));
        (stage.x + (stage.w - width) * 0.5, width)
    }
}

#[derive(Clone)]
pub(crate) struct TreeSnapshot {
    rows: Vec<tree::Row>,
    selected: Option<i64>,
    query: String,
    filter: usize,
    scroll: f32,
    keep_selected_visible: bool,
    label: Option<String>,
    touch_menu: bool,
    preview: Option<vf_harness_proto::tree::TreeNavigatePreview>,
    error: Option<String>,
    restore_files: bool,
    saving: bool,
    running: bool,
    loading: bool,
    previewing: bool,
    carry_summary: bool,
}

impl std::fmt::Debug for TreeSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeSnapshot").field("selected", &self.selected).finish()
    }
}

pub(crate) fn snapshot(app: &VfWebApp) -> Option<TreeSnapshot> {
    let panel = app.tree_nav.open.as_ref()?;
    if panel.direct_rewind || !app.tree_allowed() || app.has_blocking_dialog() { return None; }
    Some(TreeSnapshot {
        rows: tree::rows(&app.tree_nav, &app.state),
        selected: panel.selected,
        query: panel.query.clone(),
        filter: panel.filter,
        scroll: panel.scroll,
        keep_selected_visible: panel.keep_selected_visible,
        label: panel.label.clone(),
        touch_menu: panel.touch_menu,
        preview: panel.preview.clone(),
        error: panel.error.clone(),
        restore_files: panel.restore_files,
        saving: app.tree_nav.writing.is_some(),
        running: app.run_busy(),
        loading: app.tree_nav.loading.is_some(),
        previewing: app.tree_nav.previewing.is_some(),
        carry_summary: app.tree_nav.carry_summary,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    app: &VfWebApp, panel: &TreeSnapshot, scene: &mut SceneBuilder, pal: &Palette2026,
    stage: Rect, keys: Keycaps, plates: &mut crate::ui::surface::Plates, motion: crate::workbench::SurfaceMotion,
) -> (Rect, f32, f32) {
    let rows = &panel.rows;
    let saving = panel.saving;
    let running = panel.running;
    let (vw, vh, _) = app.last_viewport;
    let sheet = fills_stage(stage);
    let (x, width) = panel_span(stage);
    let stacked = width < STACK_BELOW;
    let touch = app.modality.coarse_pointer;
    let row_h = pointer_size(30.0, touch);
    let stacked_switch_h = pointer_size(32.0, touch);
    let stacked_btn_h = pointer_size(crate::ui::button::ButtonSize::Regular.height(), touch);
    let header_h = if stacked { 88.0 } else { HEADER_ROW_H };
    let selection = rows.iter().position(|r| Some(r.id) == panel.selected);
    let preview = panel.preview.as_ref();
    let stale = panel.previewing || preview.is_some_and(|p| Some(p.target_node_id) != panel.selected);
    let footer = selection.is_some() && preview.is_some_and(|p| p.effective_head_node_id != app.state.active_branch().and_then(|b| b.head_node_id));
    let files = preview.is_some_and(|p| p.restore_files > 0);
    let summary = preview.is_some_and(|p| p.leaves_has_reply);
    let other_files = preview.is_some_and(|p| p.other_line_modified_files);
    let footer_h = if !footer { 0.0 } else if stacked {
        // The turns line, the switch rows from 28 down, the note on other line files 5 below them,
        // then the commit button and 6 under it; switch and button heights follow pointer modality.
        let ui_lh = TypeRole::Ui.metrics().line_height;
        let switches_bottom = 28.0 + stacked_switch_h * (usize::from(files) + usize::from(summary)) as f32;
        let over_button = if other_files {
            switches_bottom + 5.0 + ui_lh + STACKED_BUTTON_GAP
        } else if files || summary {
            switches_bottom + 4.0
        } else {
            11.0 + ui_lh + STACKED_BUTTON_GAP
        };
        over_button + stacked_btn_h + 6.0
    } else { 40.0 + if other_files { 20.0 } else { 0.0 } };
    let error_h = if panel.error.is_some() { row_h } else { 0.0 };
    let menu_h = if panel.touch_menu { 44.0 } else { 0.0 };
    let top = if sheet { stage.y } else { PALETTE_TOP.min((vh * 0.14).max(24.0)) };
    let available = (vh - top - if sheet { 0.0 } else { 24.0 }).max(0.0);
    let desired = header_h + (rows.len().max(1) as f32 * row_h) + footer_h + error_h + menu_h;
    let rect = Rect::new(x, top, width, if sheet { available } else { desired.max(240.0).min(available) });
    let screen = Rect::new(0.0, 0.0, vw, vh);
    scene.push_hit(HitRegion {
        id: "nav:scrim".into(), rect: screen, cursor: CursorKind::Default,
        action: "nav:close".into(), payload: String::new(),
    });
    if sheet {
        scene.fill_rect(rect, pal.bg1, 0.0);
    } else {
        float(scene, pal, rect, FloatKind::Panel, FloatDepth::Base, plates);
    }
    block_hits(scene, rect, "nav:panel");
    scene.push_clip(rect);
    let search_x = 16.0;
    let search_icon = 12.0;
    crate::palette::draw_search_icon(
        scene,
        Rect::new(x + search_x, top + (HEADER_ROW_H - search_icon) * 0.5, search_icon, search_icon),
        pal.fg3,
    );
    let close = Rect::new(rect.right() - 8.0 - TOUCH_TARGET, top + (HEADER_ROW_H - TOUCH_TARGET) * 0.5, TOUCH_TARGET, TOUCH_TARGET);
    let cap = close.centered(28.0, KEYCAP_H);
    if !keys.hide_shortcuts {
        crate::ui::keycap(scene, pal, cap, "esc", crate::ui::KeycapStyle::Default);
    } else {
        scene.icon(IconId::X, close.centered(16.0, 16.0), pal.fg2, ICON_STROKE);
    }
    hit(scene, close, "nav:close", "button");
    let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
    let tabs = [("Prompts", "0"), ("All", "1"), ("Labeled", "2")];
    let tabs_w = segmented_width_for_pointer(&measurer, &tabs.map(|(label, _)| label), touch);
    let tabs_right = if stacked { x + 12.0 + tabs_w } else { close.x - 10.0 };
    let surface = if sheet { ControlSurface::Paper } else { ControlSurface::Float(FloatDepth::Base) };
    segmented_for_pointer(scene, pal, surface, &measurer, tabs_right, top + if stacked { 66.0 } else { HEADER_ROW_H * 0.5 },
        &tabs, panel.filter, panel.filter as f32, "nav:filter", touch);
    if panel.label.is_none() {
        let end = if stacked { close.x } else { tabs_right - tabs_w };
        let input_h = pointer_size(32.0, touch);
        let input_x = search_x + search_icon + 12.0;
        let mut anchor = DomAnchor::ephemeral_input("vf-tree-search", "tree-search",
            motion.rect(Rect::new(x + input_x, top + (HEADER_ROW_H - input_h) * 0.5, (end - (x + input_x) - 6.0).max(1.0), input_h)), "", &panel.query);
        anchor.inert = !motion.open;
        scene.push_anchor(anchor);
    }
    let body_y = top + header_h + error_h;
    scene.line(x, top + header_h - 0.5, rect.right(), top + header_h - 0.5, pal.line, HAIRLINE);
    if let Some(error) = &panel.error {
        text(scene, x + 14.0, top + header_h + (error_h - 18.0) / 2.0, error, pal.fg2, width - 86.0);
        let retry = Rect::new(rect.right() - 66.0, top + header_h, 60.0, error_h);
        if panel.label.is_none() {
            text(scene, retry.x + 8.0, retry.y + (error_h - 18.0) / 2.0, "Retry", pal.link, 48.0);
            hit(scene, retry, "nav:retry", "");
        }
    }
    let body = Rect::new(x, body_y, width, (rect.bottom() - body_y - footer_h - menu_h).max(0.0));
    block_hits(scene, body, "nav:list");
    let max_scroll = (rows.len() as f32 * row_h - body.h).max(0.0);
    let mut scroll = panel.scroll.min(max_scroll);
    if panel.keep_selected_visible && let Some(index) = selection {
        let y = index as f32 * row_h;
        scroll = scroll.max(y + row_h - body.h).min(y);
    }
    let scroll = scroll.clamp(0.0, max_scroll);
    scene.push_clip(body);
    if rows.is_empty() {
        let status = if panel.loading { "Loading tree…" } else if panel.query.is_empty() && panel.filter == 0 { "No turns yet" } else { "No matches" };
        text(scene, x + 16.0, body.y + 8.0, status, pal.fg3, width - 32.0);
    }
    let first = (scroll / row_h).floor() as usize;
    let count = (body.h / row_h).ceil() as usize + 1;
    let flat = panel.filter == 2 || !panel.query.trim().is_empty();
    let max_depth = (width * 0.25 / 16.0) as usize;
    for (i, row) in rows.iter().enumerate().skip(first).take(count) {
        let r = Rect::new(x + 8.0, body.y + i as f32 * row_h - scroll, width - 16.0, row_h);
        let cy = r.y + row_h / 2.0;
        let selected = selection == Some(i);
        let hittable = !touch || (r.y >= body.y && r.bottom() <= body.bottom());
        let payload = row.id.to_string();
        let hit_id = format!("nav:row:{payload}");
        let hover = if hittable { scene.motion(&hit_id).hover } else { 0.0 };
        crate::ui::menu::menu_row(scene, pal, r, &hit_id, selected, hover);
        if hittable && row.steps > 0 {
            hit(scene, r, "nav:steps", row.turn.to_string());
        } else if hittable {
            hit(scene, r, "nav:row", payload);
        }
        let spine = |depth: usize| r.x + if sheet { 20.0 } else { 12.0 } + depth.min(max_depth) as f32 * 16.0;
        let nx = spine(if flat { 0 } else { row.depth });
        let color = if row.current { pal.active } else if row.active { pal.fg1 } else { pal.fg3 };
        if !flat {
            for depth in row.ancestor_depths().take(max_depth) {
                scene.line(spine(depth), r.y, spine(depth), r.bottom(), if depth == 0 { pal.line3 } else { pal.line2 }, TREE_BRANCH_STROKE);
            }
            let start = row.depth > 0 && row.line == Some(row.id);
            let continues = rows.get(i + 1).is_some_and(|next| next.depth > row.depth || next.line == row.line);
            if start { scene.line(spine(row.depth - 1), cy, nx, cy, pal.line2, TREE_BRANCH_STROKE); }
            scene.line(nx, if start { cy } else { r.y }, nx, if continues { r.bottom() } else { cy },
                if row.active { pal.line3 } else { pal.line2 }, TREE_BRANCH_STROKE);
        }
        // The steps and the reply of a turn sit one level in from its prompt.
        let nx = if row.inner && !flat { nx + 16.0 } else { nx };
        if row.steps > 0 {
            let open = app.tree_nav.open.as_ref().is_some_and(|p| p.expanded_steps.contains(&row.turn));
            let s = 11.0;
            scene.icon(if open { IconId::ChevDown } else { IconId::ChevRight }, Rect::new(nx - s * 0.5, cy - s * 0.5, s, s), pal.fg3, ICON_STROKE);
        } else if matches!(row.kind, NodeKind::Summary | NodeKind::Compaction) && !row.inner {
            // A summary replaced everything above it, so it reads as a divider, not a reply.
            let half = NODE_ICON_SIZE * 0.5;
            scene.line(nx - half, cy, nx + half, cy, color, TREE_BRANCH_STROKE);
        } else if row.kind == NodeKind::User {
            if row.fork {
                let r = 4.5;
                scene.path(&PathData::new().move_to(nx, cy - r).line_to(nx + r, cy)
                    .line_to(nx, cy + r).line_to(nx - r, cy).close(), color, None);
            } else {
                let d = 7.0;
                let dot = Rect::new(nx - d * 0.5, cy - d * 0.5, d, d);
                if row.active { scene.fill_rect(dot, color, crate::tokens::capsule_radius(d)); }
                else { scene.stroke_rect(dot, color, DOT_STROKE, crate::tokens::capsule_radius(d), false); }
            }
        } else {
            let s = NODE_ICON_SIZE;
            scene.icon(if matches!(row.kind, NodeKind::Summary | NodeKind::Compaction) { IconId::Handoff }
                else if row.kind == NodeKind::ToolCall { IconId::Terminal } else { IconId::Chat },
                Rect::new(nx - s * 0.5, cy - s * 0.5, s, s), color, ICON_STROKE);
        }
        if hittable && row.line == Some(row.id) && !flat {
            let size = pointer_size(24.0, touch);
            hit_styled(scene, Rect::new(nx - size / 2.0, cy - size / 2.0, size, size), "nav:toggle", row.id.to_string(), HitHoverStyle::None);
        }
        let ui_lh = TypeRole::Ui.metrics().line_height;
        let mut right = r.right() - 8.0;
        let mut title_gap = 0.0;
        let tx = nx + NODE_ICON_SIZE * 0.5 + NODE_ICON_GAP;
        if let Some(label) = panel.label.as_ref().filter(|_| selected) {
            let w = 160.0_f32.min((right - tx - 30.0).max(44.0));
            let input_h = 24.0;
            let input = Rect::new(right - w, cy - input_h * 0.5, w, input_h);
            crate::ui::input::text_field(scene, pal, input, panel.error.is_some());
            let mut field = input.inset(3.0, (input_h - ui_lh) * 0.5);
            if touch {
                field.y = r.y;
                field.h = row_h;
            }
            if saving {
                let angle = if app.reduced_motion { -90.0 } else { (app.now_ms % 900) as f32 * 0.4 - 90.0 };
                scene.arc(input.right() - 10.0, cy, 5.0, angle, 250.0, pal.fg3, 1.5);
                field.w -= 14.0;
            }
            let mut anchor = DomAnchor::ephemeral_input("vf-tree-label", "tree-label", motion.rect(field), "", label);
            anchor.inert = !motion.open;
            scene.push_anchor(anchor);
            right = input.x - 5.0;
        } else {
            let branch = row.branch.as_ref()
                .map(|(name, active)| (name.as_str(), *active || row.current, TypeRole::mono_meta()))
                .or_else(|| row.current.then_some(("Current", true, TypeRole::Meta.metrics())));
            let chip_h = 22.0;
            for (value, emphasized, tm) in branch.into_iter()
                .chain(row.label.as_deref().map(|s| (s, false, TypeRole::Meta.metrics())))
            {
                let max_w = 160.0_f32.min((right - tx) * 0.42);
                if max_w < 20.0 { continue; }
                let (value, w) = chip_text(&measurer, value, max_w, tm);
                right -= w;
                crate::ui::chip::value_chip(scene, pal, Rect::new(right, cy - chip_h * 0.5, w, chip_h), &value, emphasized, tm);
                right -= 5.0;
            }
            if selected && !stacked && row.time > 0 {
                let time = format_clock(row.time.saturating_add(app.state.clock_offset_ms).max(0) as u64);
                right -= 45.0;
                meta_text(scene, right, cy - ui_lh * 0.5, &time, pal.fg3, 42.0);
                title_gap = TITLE_READOUT_GAP;
            }
        }
        if row.hidden > 0 {
            right -= 28.0;
            meta_text(scene, right, cy - ui_lh * 0.5, &format!("+{}", row.hidden), pal.fg3, 28.0);
            title_gap = TITLE_READOUT_GAP;
        }
        let width = (right - title_gap - tx).max(0.0);
        let title = truncate_end(&measurer, &row.text, TypeRole::Ui.metrics().size, false, width);
        let query = panel.query.trim().to_lowercase();
        let mut indices = Vec::new();
        if !query.is_empty() && let Some(start) = title.to_lowercase().find(&query) {
            let mut offset = 0;
            for (i, ch) in title.chars().enumerate() {
                let next = offset + ch.to_lowercase().map(char::len_utf8).sum::<usize>();
                if offset < start + query.len() && next > start {
                    indices.push(i);
                }
                offset = next;
            }
        }
        scene.push_clip(Rect::new(tx, r.y, width, r.h));
        let tm = TypeRole::Ui.metrics();
        let ink = if indices.is_empty() && row.active && (row.kind == NodeKind::User || row.steps == 0 && !row.inner
            && matches!(row.kind, NodeKind::Summary | NodeKind::Compaction)) { pal.fg1 } else { pal.fg2 };
        match_label(
            scene, &measurer, Rect::new(tx, cy - tm.line_height * 0.5, width, tm.line_height), &title, tm,
            &match_spans(&title, &indices), (ink, pal.fg1),
        );
        scene.pop_clip();
    }
    scene.pop_clip();
    if panel.touch_menu {
        let ui_lh = TypeRole::Ui.metrics().line_height;
        for (i, (action, label)) in [("nav:label", "Label"), ("nav:details", "Details")].into_iter().enumerate() {
            let r = Rect::new(x + 12.0 + i as f32 * 86.0, body.bottom(), 84.0, TOUCH_TARGET);
            text(scene, r.x + 10.0, r.y + (r.h - ui_lh) * 0.5, label, pal.fg1, 72.0);
            hit(scene, r, action, panel.selected.unwrap_or_default().to_string());
        }
    }
    if let Some(p) = preview.filter(|_| footer) {
        let top = rect.bottom() - footer_h;
        let alpha = if stale { 0.45 } else { 1.0 };
        scene.line(x, top + 0.5, rect.right(), top + 0.5, pal.line, HAIRLINE);
        let turns = match (p.leaves_turns, p.joins_other_line) {
            (0, false) => {
                let mut abandoned = app.state.active_branch_path().into_iter()
                    .skip_while(|node| p.effective_head_node_id.is_some_and(|id| node.id != id))
                    .skip(usize::from(p.effective_head_node_id.is_some()))
                    .filter(|node| !matches!(node.kind, NodeKind::Config | NodeKind::FileRollback | NodeKind::PluginStatePatch)).peekable();
                let only_summary = abandoned.peek().is_some()
                    && abandoned.all(|node| matches!(node.kind, NodeKind::Summary | NodeKind::Compaction));
                if only_summary { "Leaves the summary" } else { "Leaves the rest of this turn" }.to_owned()
            }
            (0, true) => "Switches line".to_owned(),
            (n, joins) => format!("Leaves {n} {}{}", if n == 1 { "turn" } else { "turns" },
                if joins { ", joins another line" } else { "" }),
        };
        let label = if p.joins_other_line { "Switch" } else { "Rewind" };
        let action = if stacked { label.to_owned() } else { format!("{label} ↵") };
        let style = ButtonKind::Primary.style().disabled(running || saving);
        let commit_btn = ButtonSpec::new(style, &action);
        let footer_pad = 12.0;
        let footer_row_h = 40.0;
        let ui_lh = TypeRole::Ui.metrics().line_height;
        let button = if stacked {
            Rect::new(x + footer_pad, rect.bottom() - 6.0 - stacked_btn_h, width - 2.0 * footer_pad, stacked_btn_h)
        } else {
            let btn_h = crate::ui::button::ButtonSize::Regular.height();
            let btn_w = commit_btn.width(&measurer);
            Rect::new(rect.right() - footer_pad - btn_w, top + (footer_row_h - btn_h) * 0.5, btn_w, btn_h)
        };
        let mut control_y = top + if stacked { 28.0 } else { 0.0 };
        let restore_w = if p.conflicted_files > 0 { 184.0 } else { 144.0 };
        let need = if files { restore_w } else { 0.0 } + if summary { 144.0 } else { 0.0 };
        let left_w = if stacked { width - 2.0 * footer_pad } else { (button.x - x - footer_pad - 8.0 - need).max(24.0) };
        let turns = truncate_end(&measurer, &turns, TypeRole::Ui.metrics().size, false, left_w);
        text(scene, x + footer_pad, top + (footer_row_h - ui_lh) * 0.5, &turns, pal.fg2.faded(alpha), left_w);
        let mut control_x = if stacked { x + footer_pad } else { button.x - need };
        if files {
            let text = if p.conflicted_files > 0 {
                format!("{} {} changed since", p.conflicted_files, if p.conflicted_files == 1 { "file" } else { "files" })
            }
                else { format!("Restore {} {}", p.restore_files, if p.restore_files == 1 { "file" } else { "files" }) };
            toggle(scene, pal, surface, Rect::new(control_x, control_y, if stacked { width - 2.0 * footer_pad } else { restore_w - 4.0 },
                if stacked { stacked_switch_h } else { footer_row_h }), "nav:restore", &text, panel.restore_files, p.conflicted_files > 0, alpha);
            if stacked { control_y += stacked_switch_h; } else { control_x += restore_w; }
        }
        if summary {
            toggle(scene, pal, surface, Rect::new(control_x, control_y, 140.0, if stacked { stacked_switch_h } else { footer_row_h }),
                "nav:summary", "Carry a summary", panel.carry_summary, false, alpha);
        }
        if other_files {
            let note_y = button.y - STACKED_BUTTON_GAP - ui_lh;
            text(scene, x + footer_pad, if stacked { note_y } else { top + 38.0 },
                "Files from the other line are not reapplied.", pal.fg3.faded(alpha), width - 2.0 * footer_pad);
        }
        let hint = format!("{} keeps this line as a new branch", keys.chord("Mod+Enter"));
        let tip = if running { "Running" } else if saving { "Saving…" } else { &hint };
        if stale { scene.push_layer(alpha, 1.0, (button.x, button.y), (0.0, 0.0)); }
        commit_btn.render(scene, pal, &measurer, button,
            Some(ButtonHit { target: Some(button), ..ButtonHit::new("nav:commit", "").tip(tip, None) }));
        if stale { scene.pop_layer(); }
    }
    scene.pop_clip();
    (body, scroll, max_scroll)
}

#[allow(clippy::too_many_arguments)]
fn toggle(scene: &mut SceneBuilder, pal: &Palette2026, surface: ControlSurface, r: Rect, action: &str, label: &str, on: bool, conflict: bool, alpha: f32) {
    let cy = r.y + r.h * 0.5;
    switch(scene, pal, surface, r.x + SWITCH_W, cy, if on { 1.0 } else { 0.0 }, alpha);
    let mut offset = SWITCH_W + 5.0;
    if conflict {
        let warn = 12.0;
        scene.icon(IconId::Warning, Rect::new(r.x + offset, cy - warn * 0.5, warn, warn), pal.amber.faded(alpha), ICON_STROKE);
        offset += warn + 4.0;
    }
    text(scene, r.x + offset, cy - TypeRole::Ui.metrics().line_height * 0.5, label, pal.fg2.faded(alpha), r.w - offset);
    hit(scene, r, action, "");
}

fn chip_text(measurer: &dyn TextMeasurer, value: &str, max_w: f32, tm: TypeMetrics) -> (String, f32) {
    let value = truncate_end(measurer, value, tm.size, tm.mono, max_w - 8.0);
    let width = measurer.measure_width(&value, tm.size, tm.mono) + 8.0;
    (value, width)
}

fn text(scene: &mut SceneBuilder, x: f32, y: f32, value: &str, color: Color, width: f32) {
    let tm = TypeRole::Ui.metrics();
    crate::ui::label(scene, x, y, value, color, tm, FontWeight::Regular, width);
}

fn meta_text(scene: &mut SceneBuilder, x: f32, y: f32, value: &str, color: Color, width: f32) {
    let tm = TypeRole::Meta.metrics();
    crate::ui::label(scene, x, y + (TypeRole::Ui.metrics().line_height - tm.line_height) * 0.5, value, color, tm, FontWeight::Regular, width);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chinese_bookmark_fits_with_four_pixels_of_padding_on_each_side() {
        let mut measurer = vf_gpui::text::CachedTextMeasurer::new();
        measurer.insert_width("发布确认", 11.0, false, FontWeight::Regular, 44.0);
        assert_eq!(chip_text(&measurer, "发布确认", 52.0, TypeRole::Meta.metrics()), ("发布确认".to_owned(), 52.0));
    }

    #[test]
    fn panel_stays_inside_its_stage_and_stacks_only_when_narrower_than_560() {
        // Stage widths of a phone, an 800 window beside a docked rail, the first float that keeps one row,
        // an 800 window with the rail closed and a 1440 window beside the rail.
        for (stage_x, stage_w, sheet, width, stacked) in [
            (0.0, 390.0, true, 390.0, true),
            (232.0, 568.0, false, 520.0, true),
            (232.0, 616.0, false, 568.0, false),
            (0.0, 800.0, false, 720.0, false),
            (232.0, 1208.0, false, 720.0, false),
        ] {
            let stage = Rect::new(stage_x, 44.0, stage_w, 800.0);
            let (x, w) = panel_span(stage);
            assert_eq!(fills_stage(stage), sheet, "stage {stage_w}");
            assert_eq!(w, width, "stage {stage_w}");
            assert_eq!(w < STACK_BELOW, stacked, "stage {stage_w}");
            assert!(x >= stage.x && x + w <= stage.right(), "stage {stage_w}: panel {x}+{w}");
        }
        // The sheet and the float meet without a jump in stacking.
        let edge = Rect::new(0.0, 44.0, STACK_BELOW, 800.0);
        assert!(!fills_stage(edge) && panel_span(edge).1 < STACK_BELOW);
        assert!(fills_stage(Rect { w: STACK_BELOW - 1.0, ..edge }));
    }
}

#[cfg(all(test, feature = "visual-fixture"))]
mod geometry_tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::ThemeMode;

    fn tree_frame(scene: &str, vw: f32, vh: f32) -> (VfWebApp, vf_gpui::scene::SceneFrame) {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.load_demo_state(scene);
        let _ = app.render_frame(vw, vh, 2.0);
        let frame = app.render_frame(vw, vh, 2.0).scene;
        (app, frame)
    }

    fn texts(frame: &vf_gpui::scene::SceneFrame) -> Vec<(f32, f32, String)> {
        frame.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::Text { x, y, text, .. } => Some((*x, *y, text.clone())),
            _ => None,
        }).collect()
    }

    fn text_y(frame: &vf_gpui::scene::SceneFrame, needle: &str) -> f32 {
        texts(frame).into_iter().find(|(_, _, t)| t == needle).map(|(_, y, _)| y)
            .unwrap_or_else(|| panic!("no text {needle}"))
    }

    #[test]
    fn truncated_title_keeps_8_clear_of_the_time_on_its_right() {
        let (app, frame) = tree_frame("tree-long-title", 1440.0, 900.0);
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        let all = texts(&frame);
        let (tx, ty, title) = all.iter().find(|(_, _, t)| t.starts_with("Trace every")).cloned().expect("title");
        assert!(title.ends_with('…'), "the fixture title is truncated: {title}");
        let title_right = tx + measurer.measure_width(&title, TypeRole::Ui.metrics().size, false);
        let readout_x = all.iter()
            .filter(|(x, y, t)| *x > tx && (y - ty).abs() <= 2.0 && t.len() == 5 && t.as_bytes()[2] == b':')
            .map(|(x, _, _)| *x).fold(f32::MAX, f32::min);
        assert!(readout_x < f32::MAX, "the selected row shows its time");
        assert!(readout_x - title_right >= TITLE_READOUT_GAP, "title ends {title_right}, time starts {readout_x}");
    }

    #[test]
    fn stacked_footer_text_keeps_8_clear_of_the_button() {
        let ui_lh = TypeRole::Ui.metrics().line_height;
        for (scene, text_over_button) in [
            ("tree-rewind-plain", "Leaves 1 turn"),
            ("tree-rewind-other-line", "Files from the other line are not reapplied."),
        ] {
            let (_, frame) = tree_frame(scene, 390.0, 844.0);
            let button = frame.hit_regions.iter().find(|h| h.action == "nav:commit").map(|h| h.rect)
                .unwrap_or_else(|| panic!("{scene}: no commit button"));
            assert_eq!(button.y - (text_y(&frame, text_over_button) + ui_lh), STACKED_BUTTON_GAP, "{scene}");
        }
        // The note keeps its place under the switches.
        let (_, frame) = tree_frame("tree-rewind-other-line", 390.0, 844.0);
        let switch = frame.hit_regions.iter().find(|h| h.action == "nav:restore").map(|h| h.rect).expect("restore switch");
        assert_eq!(text_y(&frame, "Files from the other line are not reapplied.") - switch.bottom(), 5.0);
    }

    fn hit(frame: &vf_gpui::scene::SceneFrame, id: &str) -> Rect {
        frame.hit_regions.iter().find(|h| h.action == id).map(|h| h.rect).unwrap_or_else(|| panic!("no hit {id}"))
    }

    #[test]
    fn panel_follows_its_stage_beside_a_docked_or_closed_rail() {
        let (_, phone) = tree_frame("tree-rewind-other-line", 390.0, 844.0);
        let sheet = hit(&phone, "nav:panel");
        assert_eq!((sheet.x, sheet.w), (0.0, 390.0));

        let (_, docked) = tree_frame("tree-rewind-other-line", 800.0, 900.0);
        let rail = hit(&docked, "rail:bg");
        let panel = hit(&docked, "nav:panel");
        assert!(rail.w > 0.0 && rail.x == 0.0, "the rail docks at 800");
        for region in docked.hit_regions.iter().filter(|h| h.id.starts_with("nav:") && h.id != "nav:scrim") {
            assert!(region.rect.x >= rail.right() && region.rect.right() <= 800.0, "{} at {:?} enters the rail", region.id, region.rect);
        }
        let commit = hit(&docked, "nav:commit");
        assert_eq!(commit.w, panel.w - 24.0, "a {} panel stacks its footer", panel.w);

        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.load_demo_state("tree-rewind-other-line");
        app.rail_open_override = Some(false);
        let _ = app.render_frame(800.0, 900.0, 2.0);
        let closed = app.render_frame(800.0, 900.0, 2.0).scene;
        let panel = hit(&closed, "nav:panel");
        assert_eq!((panel.x, panel.w), (40.0, 720.0));
        let commit = hit(&closed, "nav:commit");
        assert!(commit.right() == panel.right() - 12.0 && commit.w < panel.w * 0.5, "a 720 panel keeps one footer row");
    }

    #[test]
    fn row_title_keeps_6_clear_of_node_icon_and_desktop_commit_uses_button_spec_width() {
        let (app, frame) = tree_frame("tree-reply-heading", 1440.0, 900.0);
        let all = texts(&frame);
        let icon = frame.all_commands().find_map(|cmd| match cmd {
            DrawCommand::Icon { id: IconId::Chat, rect, .. } => Some(*rect),
            _ => None,
        }).expect("reply icon");
        let title_x = all.iter()
            .filter(|(x, y, _)| *x > icon.right() && (y + 9.0 - (icon.y + icon.h * 0.5)).abs() <= 2.0)
            .map(|(x, _, _)| *x)
            .fold(f32::MAX, f32::min);
        assert_eq!(title_x - icon.right(), NODE_ICON_GAP);

        let (app_rewind, rewind_frame) = tree_frame("tree-rewind-plain", 1440.0, 900.0);
        let measurer = crate::browser_measure::LiveMeasurer::new(&app_rewind.measurer);
        let button = rewind_frame.hit_regions.iter().find(|h| h.action == "nav:commit").map(|h| h.rect)
            .expect("commit button");
        let expected_w = ButtonSpec::new(ButtonKind::Primary.style(), "Rewind ↵").width(&measurer);
        assert!((button.w - expected_w).abs() < 0.01, "commit width {} != {expected_w}", button.w);
        let _ = app;
    }
}

