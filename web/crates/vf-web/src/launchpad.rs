use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, PathData, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::tokens::{
    LAUNCHPAD_TRANSITION_MS, Palette2026, R_CARD, R_CHIP, R_DECK, RectExt, TypeRole,
    single_axis_bounds, truncate_end,
};
use crate::ui::hit;

/// Model residency state shown in the Launchpad model bar and Omni-Palette.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelResidency {
    Hot { context_label: String },
    /// Loading. `percent` only when the server reports one.
    Loading { percent: Option<f32> },
    Cold,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LaunchpadModelItem {
    pub id: String,
    pub name: String,
    /// `None` when the endpoint reports no model lifecycle: the cell has no dot.
    pub residency: Option<ModelResidency>,
    pub selected: bool,
    /// Wired memory of a resident model.
    pub resident_gb: Option<String>,
    /// Why the model cannot be unloaded now, such as a pin or a request it serves.
    pub unload_blocked: Option<&'static str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StarterAction {
    ReviewModified { count: usize },
    ResumeSession { uid: String, title: String },
    StartTeam,
    SlashCommand { cmd: String },
}

/// Tracks the 240 ms ease-out cubic dock drop animation when sending the first message from Launchpad.
#[derive(Clone, Debug, Default)]
pub struct LaunchpadTransition {
    pub started_ms: Option<u64>,
    pub from_y: f32,
}

impl LaunchpadTransition {
    pub fn start(&mut self, from_y: f32, now_ms: u64) {
        self.started_ms = Some(now_ms);
        self.from_y = from_y;
    }

    pub fn offset_y(&mut self, to_y: f32, now_ms: u64, reduced_motion: bool) -> f32 {
        let Some(start) = self.started_ms else {
            return 0.0;
        };
        if reduced_motion {
            self.started_ms = None;
            return 0.0;
        }
        let elapsed = now_ms.saturating_sub(start);
        if elapsed >= LAUNCHPAD_TRANSITION_MS {
            self.started_ms = None;
            return 0.0;
        }
        let t = (elapsed as f32 / LAUNCHPAD_TRANSITION_MS as f32).clamp(0.0, 1.0);
        let ease = 1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t);
        (self.from_y - to_y) * (1.0 - ease)
    }

    pub fn is_animating(&self, now_ms: u64) -> bool {
        self.started_ms
            .is_some_and(|start| now_ms.saturating_sub(start) < LAUNCHPAD_TRANSITION_MS)
    }
}

/// Computes the centered Launchpad Command Deck rect and renders the workspace identity,
/// starter chips (strictly from real state), and 3-column model residency bar.
#[allow(clippy::too_many_arguments)]
pub fn render_launchpad(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    stage: Rect,
    workspace_name: &str,
    workspace_path: &str,
    starters: &[StarterAction],
    models: &[LaunchpadModelItem],
    attachments_h: f32,
    narrow: bool,
) -> Rect {
    let (axis_x, axis_w) = single_axis_bounds(stage.x, stage.w, narrow);
    let lift = attachments_h.max(0.0);
    let deck_h = 105.5 + lift;
    // The starter and model rows arrive with the session list and the branch snapshot. Their
    // space is always reserved, so the deck holds still while they load. The page centers as if
    // the tray were empty, and the tray grows upward, lifting the deck top and the title.
    let total_h = 42.0 + 105.5 + 44.0 + 68.0;
    let center_y = stage.y + stage.h * 0.46;
    let top_y = (center_y - total_h * 0.5).max(stage.y + 24.0 + lift) - lift;

    // 1. Workspace identity (`vesperforge` 20/28 semibold + `~/Source/Vesperforge` 12/20 mono fg3)
    let title_tm = TypeRole::WorkspaceTitle.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    scene.text(
        axis_x + 2.0,
        top_y - 1.5,
        workspace_name,
        pal.fg1,
        title_tm.size,
        title_tm.line_height,
        false,
        FontWeight::Semibold,
        false,
        Some(axis_w * 0.5),
    );
    let name_w = measurer.measure_weighted(workspace_name, title_tm.size, false, FontWeight::Semibold);
    if !workspace_path.is_empty() {
        let path_x = axis_x + 2.0 + name_w + 10.0;
        let path_max = (axis_x + axis_w - path_x).max(40.0);
        let clipped_path = truncate_end(measurer, workspace_path, mono_tm.size, true, path_max);
        scene.text(
            path_x,
            top_y + (title_tm.line_height - mono_tm.line_height) * 0.5 + 2.0,
            clipped_path,
            pal.fg3,
            mono_tm.size,
            mono_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some(path_max),
        );
    }

    // 2. Hero Command Deck rect (caller renders the unified deck inside this rect)
    let deck_rect = Rect::new(axis_x, top_y + 41.0, axis_w, deck_h);
    let _ = R_DECK;

    // 3. Starter chips row (`margin-top: 14px`)
    let mut next_y = deck_rect.bottom() + 14.0;
    if !starters.is_empty() {
        let ui_tm = TypeRole::Ui.metrics();
        let mut sx = axis_x;
        let mut sy = next_y;
        let chip_h = 30.0;
        for (idx, starter) in starters.iter().enumerate() {
            let (label_text, is_cmd, action, payload) = match starter {
                StarterAction::ReviewModified { count } => (
                    format!("Review {count} modified files"),
                    false,
                    "launchpad:review_modified",
                    String::new(),
                ),
                StarterAction::ResumeSession { uid, title } => (
                    format!("Resume {title}"),
                    false,
                    "sessions:open",
                    uid.clone(),
                ),
                StarterAction::StartTeam => (
                    "Start a team".to_owned(),
                    false,
                    "team:open_create",
                    String::new(),
                ),
                StarterAction::SlashCommand { cmd } => (
                    cmd.clone(),
                    true,
                    "launchpad:slash",
                    cmd.clone(),
                ),
            };
            let tw = measurer.measure_width(&label_text, if is_cmd { 12.0 } else { ui_tm.size }, is_cmd);
            let icon_space = if is_cmd { 0.0 } else { 23.0 };
            let chip_w = (10.0 + icon_space + tw + 10.0).min(axis_w);
            if sx + chip_w > axis_x + axis_w && sx > axis_x {
                sx = axis_x;
                sy += chip_h + 8.0;
            }
            let chip_rect = Rect::new(sx, sy, chip_w, chip_h);
            let hit_id = format!("launchpad:starter:{idx}");
            let motion = scene.motion(&hit_id);
            if motion.hover > 0.0 {
                scene.fill_rect(chip_rect, pal.hover.faded(motion.hover), R_CHIP);
            }
            scene.stroke_rect(chip_rect, pal.line, 1.0, R_CHIP, false);
            scene.mark_hit_styled(&hit_id);

            let cy = chip_rect.y + chip_rect.h * 0.5;
            let mut tx = chip_rect.x + 9.0;
            if !is_cmd {
                let ic = match starter {
                    StarterAction::ReviewModified { .. } => IconId::Diff,
                    StarterAction::ResumeSession { .. } => IconId::Retry,
                    StarterAction::StartTeam => IconId::Team,
                    StarterAction::SlashCommand { .. } => IconId::Terminal,
                };
                scene.icon(ic, Rect::new(tx, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
                tx += 23.0;
            }
            scene.text(
                tx,
                cy - (if is_cmd { mono_tm.line_height } else { ui_tm.line_height }) * 0.5,
                &label_text,
                if is_cmd { pal.fg2 } else { pal.fg1 },
                if is_cmd { 12.0 } else { ui_tm.size },
                if is_cmd { mono_tm.line_height } else { ui_tm.line_height },
                is_cmd,
                FontWeight::Regular,
                false,
                Some(chip_w - 18.0),
            );
            scene.push_hit(HitRegion {
                id: hit_id,
                rect: chip_rect,
                cursor: CursorKind::Pointer,
                action: action.to_owned(),
                payload,
            });
            sx += chip_w + 8.0;
        }
        next_y = sy + chip_h;
    }

    // 4. 3-column Model Residency Bar (`margin-top: 29.5px`, `40px` height)
    if !models.is_empty() {
        let bar_y = next_y + 29.5;
        let bar_rect = Rect::new(axis_x, bar_y, axis_w, 40.0);
        scene.fill_rect(bar_rect, pal.bg1, R_CARD);
        scene.stroke_rect(bar_rect, pal.line, 1.0, R_CARD, false);

        let cols = models.len().min(3);
        let col_w = bar_rect.w / (cols as f32);
        let ui_tm = TypeRole::Ui.metrics();
        let meta_tm = TypeRole::mono_meta();

        for (i, model) in models.iter().take(3).enumerate() {
            let cell = Rect::new(bar_rect.x + (i as f32) * col_w, bar_rect.y, col_w, bar_rect.h);
            if i > 0 {
                scene.line(cell.x, cell.y, cell.x, cell.bottom(), pal.line, 1.0);
            }
            let hit_id = format!("launchpad:model:{}", model.id);
            let motion = scene.motion(&hit_id);
            let inner = Rect::new(
                cell.x + if i == 0 { 1.0 } else { 0.5 },
                cell.y + 1.0,
                cell.w - if i == 0 || i + 1 == cols { 1.5 } else { 1.0 },
                cell.h - 2.0,
            );
            let cell_r = if i == 0 || i + 1 == cols { R_CARD - 1.0 } else { 0.0 };
            if model.selected {
                scene.fill_rect(inner, pal.bg2, cell_r);
            } else if motion.hover > 0.0 {
                scene.fill_rect(inner, pal.hover.faded(motion.hover), cell_r);
            }
            scene.mark_hit_styled(&hit_id);

            let cy = cell.y + cell.h * 0.5;
            let mut lx = cell.x + 14.0;
            let rx = cell.right() - 8.0;

            let select_id = format!("composer:select_model:{}", model.id);
            let unload_id = format!("launchpad:evict_model:{}", model.id);
            let blocked_id = format!("launchpad:evict_blocked:{}", model.id);
            let hovered = scene.motion(&select_id).hover > 0.0
                || scene.motion(&unload_id).hover > 0.0
                || scene.motion(&blocked_id).hover > 0.0;
            let draw_name = |scene: &mut SceneBuilder, lx: f32, right: f32| {
                let nm_max = (right - 8.0 - lx).max(30.0);
                let nm = truncate_end(measurer, &model.name, ui_tm.size, false, nm_max);
                scene.text(lx, cy - ui_tm.line_height * 0.5, nm, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(nm_max));
            };
            let mono_w = |text: &str| measurer.measure_width(text, meta_tm.size, true);
            match &model.residency {
                Some(ModelResidency::Hot { context_label }) => {
                    scene.fill_rect(Rect::new(lx, cy - 3.5, 7.0, 7.0), pal.green, 3.5);
                    lx += 14.0;
                    let slot = Rect::new(rx - 22.0, cy - 11.0, 22.0, 22.0);
                    let right;
                    if hovered && model.resident_gb.is_some() {
                        // The unload key takes the place of the Warm chip.
                        let alpha = if model.unload_blocked.is_some() { 0.4 } else { 1.0 };
                        let um = scene.motion(&unload_id);
                        if um.hover > 0.0 && model.unload_blocked.is_none() {
                            scene.fill_rect(slot, pal.hover.faded(um.hover), R_CHIP);
                        }
                        scene.icon(IconId::Unload, Rect::new(slot.x + 4.0, slot.y + 4.0, 14.0, 14.0), pal.fg2.faded(alpha), ICON_STROKE);
                        right = slot.x;
                    } else {
                        let label = match (&model.resident_gb, context_label.is_empty()) {
                            (Some(gb), false) => format!("{context_label}  {gb}"),
                            (Some(gb), true) => gb.clone(),
                            (None, _) => context_label.clone(),
                        };
                        let cw = mono_w(&label);
                        // A narrow cell keeps the name readable and drops the numbers.
                        if rx - cw - 8.0 - lx >= 64.0 {
                            scene.text(rx - cw, cy - meta_tm.line_height * 0.5, &label, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                            right = rx - cw;
                        } else {
                            right = rx;
                        }
                    }
                    draw_name(scene, lx, right);
                    hit(scene, cell, "composer:select_model", &model.id);
                    if hovered && model.resident_gb.is_some() {
                        match model.unload_blocked {
                            None => {
                                scene.mark_hit_styled(&unload_id);
                                crate::ui::hit_with_tooltip(scene, slot, "launchpad:evict_model", &model.id, "Unload", None);
                            }
                            Some(reason) => {
                                scene.mark_hit_styled(&blocked_id);
                                crate::ui::inert_with_tooltip(scene, slot, &blocked_id, "launchpad:evict_blocked", reason);
                            }
                        }
                    }
                }
                Some(ModelResidency::Loading { percent }) => {
                    draw_half_dot(scene, lx + 4.5, cy, 3.85, pal.accent);
                    lx += 16.0;
                    let mut right = rx;
                    if let Some(percent) = percent {
                        let pct = format!("{:.0}%", percent.clamp(0.0, 100.0));
                        let pw = mono_w(&pct);
                        scene.text(rx - pw, cy - meta_tm.line_height * 0.5, &pct, pal.accent, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                        right = rx - pw;
                        let pg_w = (cell.w * (percent.clamp(0.0, 100.0) / 100.0)).max(2.0);
                        scene.fill_rect(Rect::new(cell.x, cell.bottom() - 2.0, pg_w, 2.0), pal.accent, 0.0);
                    }
                    draw_name(scene, lx, right);
                    hit(scene, cell, "composer:select_model", &model.id);
                }
                Some(ModelResidency::Cold) => {
                    scene.stroke_rect(Rect::new(lx, cy - 3.5, 7.0, 7.0), pal.fg3, 1.4, 3.5, false);
                    lx += 14.0;
                    let warm_w = 14.0 + measurer.measure_width("Warm", 12.0, false);
                    let warm_rect = Rect::new(rx - warm_w, cy - 11.0, warm_w, 22.0);
                    scene.stroke_rect(warm_rect, pal.line, 1.0, R_CHIP, false);
                    scene.text(warm_rect.x + 7.0, cy - 9.0, "Warm", pal.fg2, 12.0, 18.0, false, FontWeight::Regular, false, None);
                    hit(scene, warm_rect, "launchpad:warm_model", &model.id);
                    draw_name(scene, lx, warm_rect.x);
                    hit(
                        scene,
                        Rect::new(cell.x, cell.y, (warm_rect.x - cell.x).max(0.0), cell.h),
                        "composer:select_model",
                        &model.id,
                    );
                }
                None => {
                    draw_name(scene, lx, rx);
                    hit(scene, cell, "composer:select_model", &model.id);
                }
            }
        }
    }

    deck_rect
}

pub(crate) fn draw_half_dot(
    scene: &mut SceneBuilder,
    cx: f32,
    cy: f32,
    r: f32,
    color: vf_gpui::theme::Color,
) {
    let ring = PathData::new().arc(cx, cy, r, 0.0, 360.0);
    scene.path(&ring, color, Some(1.3));
    let half = PathData::new()
        .arc(cx, cy, r, -90.0, 180.0)
        .close();
    scene.path(&half, color, None);
}
