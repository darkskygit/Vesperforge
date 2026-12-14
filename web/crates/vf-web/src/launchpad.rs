use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, LayerId, PathData, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::menu::{MENU_PAD, draw_menu_surface, menu_row_hover};
use crate::tokens::{
    LAUNCHPAD_TRANSITION_MS, Palette2026, R_CARD, R_CHIP, R_DECK, RectExt, TypeRole,
    single_axis_bounds, truncate_end,
};
use crate::ui::{block_hits, hit, hit_with_tooltip, inert_with_tooltip};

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

/// One candidate row shown in the inline Launchpad workspace switcher dropdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceCandidate {
    pub path: String,
    pub display: String,
    pub selectable: bool,
}

/// View model for the Launchpad inline workspace path editor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceEditorView<'a> {
    pub text: &'a str,
    pub edited: bool,
    pub rows: &'a [WorkspaceCandidate],
    pub selected: Option<usize>,
    pub show_spinner: bool,
    pub error: Option<&'a str>,
    pub live_input: bool,
}

/// Honest empty-model or unreachable-engine notice shown in place of the Launchpad model bar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmptyCatalogNotice {
    ModelsDir {
        display: String,
        full_path: String,
    },
    ConfigPath {
        display: String,
        full_path: String,
    },
    NoModels,
    Unreachable {
        endpoint: Option<String>,
        error: Option<String>,
    },
}

/// Geometry returned by `render_launchpad` so the workbench can anchor the deck and inputs.
#[derive(Clone, Copy, Debug)]
pub struct LaunchpadRender {
    pub deck_rect: Rect,
    pub workspace_input_rect: Option<Rect>,
    pub workspace_field_rect: Option<Rect>,
}

/// Computes the centered Launchpad Command Deck rect and renders the workspace identity (or inline
/// workspace switcher), starter chips (strictly from real state), and 3-column model residency bar
/// or honest empty/unreachable notice.
#[allow(clippy::too_many_arguments)]
pub fn render_launchpad(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    stage: Rect,
    workspace_name: &str,
    workspace_path: &str,
    workspace_editor: Option<&WorkspaceEditorView<'_>>,
    starters: &[StarterAction],
    team_mode: bool,
    models: &[LaunchpadModelItem],
    empty_catalog: Option<&EmptyCatalogNotice>,
    attachments_h: f32,
    now_ms: u64,
    narrow: bool,
) -> LaunchpadRender {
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
    //    or inline workspace path editor when active.
    let title_tm = TypeRole::WorkspaceTitle.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let mut workspace_input_rect = None;
    let mut workspace_field_rect = None;
    if let Some(editor) = workspace_editor {
        workspace_field_rect = Some(Rect::new(axis_x, top_y - 2.0, axis_w.min(480.0), 32.0));
        workspace_input_rect = Some(render_workspace_editor_field(
            scene,
            pal,
            measurer,
            axis_x,
            top_y - 2.0,
            axis_w.min(480.0),
            editor,
            now_ms,
        ));
    } else {
        let name_max = if narrow {
            (axis_w - 24.0).max(40.0)
        } else {
            axis_w * 0.5
        };
        let clipped_name = truncate_end(measurer, workspace_name, title_tm.size, false, name_max);
        let name_w = measurer
            .measure_weighted(&clipped_name, title_tm.size, false, FontWeight::Semibold)
            .min(name_max);
        let mut end_x = axis_x + 2.0 + name_w;
        let clipped_path = if !narrow && !workspace_path.is_empty() {
            let path_x = axis_x + 2.0 + name_w + 10.0;
            let path_max = (axis_x + axis_w - path_x - 20.0).max(40.0);
            let clipped = truncate_end(measurer, workspace_path, mono_tm.size, true, path_max);
            let path_w = measurer.measure_width(&clipped, mono_tm.size, true).min(path_max);
            end_x = path_x + path_w;
            Some((path_x, path_max, clipped))
        } else {
            None
        };
        let chev_x = (end_x + 6.0).min(axis_x + axis_w - 12.0);
        let row_w = ((chev_x + 12.0) - (axis_x + 2.0)).clamp(40.0, axis_w);
        let hover_rect = Rect::new(
            axis_x + 2.0 - 6.0,
            top_y - 1.5 - 2.0,
            row_w + 12.0,
            title_tm.line_height + 4.0,
        );
        let hit_rect = if narrow {
            let cy = hover_rect.y + hover_rect.h * 0.5;
            Rect::new(hover_rect.x, cy - 22.0, hover_rect.w, 44.0)
        } else {
            hover_rect
        };
        let hit_id = "launchpad:workspace_edit";
        let hover = scene.motion(hit_id).hover;
        if hover > 0.0 {
            scene.fill_rect(hover_rect, pal.hover.faded(hover), R_CHIP);
        }
        scene.mark_hit_styled(hit_id);

        scene.text(
            axis_x + 2.0,
            top_y - 1.5,
            &clipped_name,
            pal.fg1,
            title_tm.size,
            title_tm.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some(name_max),
        );
        if let Some((path_x, path_max, clipped)) = clipped_path {
            scene.text(
                path_x,
                top_y + (title_tm.line_height - mono_tm.line_height) * 0.5 + 2.0,
                clipped,
                pal.fg3,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(path_max),
            );
        }
        let chev_alpha = if narrow { 1.0 } else { hover };
        if chev_alpha > 0.001 {
            let chev_y = top_y - 1.5 + (title_tm.line_height - 12.0) * 0.5 + 1.0;
            scene.icon(
                IconId::ChevDown,
                Rect::new(chev_x, chev_y, 12.0, 12.0),
                pal.fg3.faded(chev_alpha),
                ICON_STROKE,
            );
        }
        scene.push_hit(HitRegion {
            id: hit_id.to_owned(),
            rect: hit_rect,
            cursor: CursorKind::Pointer,
            action: hit_id.to_owned(),
            payload: String::new(),
        });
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
                    "launchpad:team",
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
            let team_selected = team_mode && matches!(starter, StarterAction::StartTeam);
            let chip_w = (10.0 + icon_space + tw + 10.0 + if team_selected { 18.0 } else { 0.0 }).min(axis_w);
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
            if team_selected {
                scene.fill_rect(chip_rect, pal.sel, R_CHIP);
                scene.stroke_rect(chip_rect, pal.line2, 1.0, R_CHIP, false);
                scene.icon(IconId::X, Rect::new(chip_rect.right() - 18.0, chip_rect.y + 9.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
            }

            let cy = chip_rect.y + chip_rect.h * 0.5;
            let mut tx = chip_rect.x + 9.0;
            if !is_cmd {
                let ic = match starter {
                    StarterAction::ReviewModified { .. } => IconId::Diff,
                    StarterAction::ResumeSession { .. } => IconId::Retry,
                    StarterAction::StartTeam => IconId::Team,
                    StarterAction::SlashCommand { .. } => IconId::Terminal,
                };
                scene.icon(ic, Rect::new(tx, cy - 8.0, 16.0, 16.0), if team_selected { pal.accent } else { pal.fg2 }, ICON_STROKE);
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

    // 4. Honest empty/unreachable notice (takes precedence over stale cached models) or
    //    3-column Model Residency Bar (`margin-top: 29.5px`, `40px` height).
    if let Some(notice) = empty_catalog {
        render_empty_catalog_notice(scene, pal, measurer, axis_x, next_y + 29.5, axis_w, notice, narrow);
    } else if !models.is_empty() {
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

    LaunchpadRender {
        deck_rect,
        workspace_input_rect,
        workspace_field_rect,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_workspace_editor_field(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    x: f32,
    y: f32,
    w: f32,
    editor: &WorkspaceEditorView<'_>,
    now_ms: u64,
) -> Rect {
    let field = Rect::new(x, y, w, 32.0);
    let border = if editor.error.is_some() { pal.red } else { pal.accent };
    scene.fill_rect(field, pal.bg1, R_CHIP);
    scene.stroke_rect(field, border, 1.0, R_CHIP, false);
    scene.stroke_rect(
        field.inset(-2.0, -2.0),
        border.faded(0.22),
        2.0,
        R_CHIP + 2.0,
        false,
    );
    block_hits(scene, field, "launchpad:ws_input_bg");

    let right_pad = if editor.show_spinner { 28.0 } else { 8.0 };
    if editor.show_spinner {
        scene.spinner(
            field.right() - 14.0,
            field.y + field.h * 0.5,
            6.0,
            pal.fg3,
            (now_ms % 900) as f32 * 0.4,
        );
    }
    let input_rect = Rect::new(
        field.x + 8.0,
        field.y + 4.0,
        (field.w - 8.0 - right_pad).max(40.0),
        field.h - 8.0,
    );
    if !editor.live_input {
        let tw = measurer.measure_width(editor.text, 13.0, true).min(input_rect.w);
        if !editor.edited && !editor.text.is_empty() {
            scene.fill_rect(
                Rect::new(input_rect.x, input_rect.y + 2.0, tw, input_rect.h - 4.0),
                pal.accent.faded(0.18),
                2.0,
            );
        }
        scene.text(
            input_rect.x,
            field.y + (field.h - 18.0) * 0.5,
            editor.text,
            pal.fg1,
            13.0,
            18.0,
            true,
            FontWeight::Regular,
            false,
            Some(input_rect.w),
        );
    }
    input_rect
}

/// Renders the workspace editor dropdown or inline error on `LayerId::Overlay`.
/// Called after `render_command_deck` so its hit regions sit above `deck:bg`.
pub fn render_workspace_editor_overlay(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    field: Rect,
    editor: &WorkspaceEditorView<'_>,
    narrow: bool,
) {
    let prev = scene.layer();
    scene.set_layer(LayerId::Overlay);

    if let Some(err) = editor.error {
        let meta = TypeRole::Meta.metrics();
        let pad_x = 10.0;
        let pad_y = 6.0;
        let max_text_w = (field.w - 2.0 * pad_x).max(60.0);
        let lines = wrap_meta_lines(measurer, err, meta.size, max_text_w, 2);
        let widest = lines
            .iter()
            .map(|line| measurer.measure_width(line, meta.size, false))
            .fold(0.0_f32, f32::max)
            .min(max_text_w);
        let err_w = (widest + 2.0 * pad_x).min(field.w);
        let err_h = 2.0 * pad_y + (lines.len().max(1) as f32) * meta.line_height;
        let err_rect = Rect::new(field.x, field.y - err_h - 4.0, err_w, err_h);
        draw_menu_surface(scene, pal, err_rect);
        block_hits(scene, err_rect, "launchpad:ws_menu_bg");
        for (idx, line) in lines.iter().enumerate() {
            scene.text(
                err_rect.x + pad_x,
                err_rect.y + pad_y + (idx as f32) * meta.line_height,
                line,
                pal.red,
                meta.size,
                meta.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(max_text_w),
            );
        }
        scene.set_layer(prev);
        return;
    }

    let visible = &editor.rows[..editor.rows.len().min(8)];
    if visible.is_empty() {
        scene.set_layer(prev);
        return;
    }

    let row_h = if narrow { 44.0 } else { 30.0 };
    let menu_h = 2.0 * MENU_PAD + visible.len() as f32 * row_h;
    let menu_rect = Rect::new(field.x, field.bottom() + 4.0, field.w, menu_h);
    draw_menu_surface(scene, pal, menu_rect);
    block_hits(scene, menu_rect, "launchpad:ws_menu_bg");

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let typed_seg = if editor.edited {
        let trimmed = editor.text.trim();
        if trimmed.ends_with('/') {
            ""
        } else {
            trimmed.rsplit('/').next().unwrap_or("")
        }
    } else {
        ""
    };

    for (idx, item) in visible.iter().enumerate() {
        let row_rect = Rect::new(
            menu_rect.x + MENU_PAD,
            menu_rect.y + MENU_PAD + idx as f32 * row_h,
            menu_rect.w - 2.0 * MENU_PAD,
            row_h,
        );
        let hit_id = format!("launchpad:ws_pick:{idx}");
        if editor.selected == Some(idx) {
            scene.fill_rect(row_rect, pal.sel, R_CHIP);
            scene.mark_hit_styled(&hit_id);
        } else {
            menu_row_hover(scene, pal, row_rect, &hit_id);
        }

        let cy = row_rect.y + row_rect.h * 0.5;
        let icon_col = if item.selectable { pal.fg2 } else { pal.fg3 };
        scene.icon(
            IconId::Folder,
            Rect::new(row_rect.x + 8.0, cy - 7.0, 14.0, 14.0),
            icon_col,
            ICON_STROKE,
        );

        let (parent, name) = split_workspace_display(&item.display);
        let text_x = row_rect.x + 28.0;
        let max_row_w = (row_rect.right() - 8.0 - text_x).max(40.0);
        let name_col = if item.selectable { pal.fg1 } else { pal.fg3 };
        let name_y = cy - ui_tm.line_height * 0.5;

        let prefix_len = matching_prefix_len(name, typed_seg);
        let name_w = if prefix_len > 0 && prefix_len <= name.len() {
            let (head, tail) = name.split_at(prefix_len);
            let head_w = measurer.measure_weighted(head, ui_tm.size, false, FontWeight::Semibold);
            scene.text(
                text_x,
                name_y,
                head,
                name_col,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Semibold,
                false,
                Some(max_row_w),
            );
            if !tail.is_empty() && head_w < max_row_w {
                let rem = max_row_w - head_w;
                let clipped_tail = truncate_end(measurer, tail, ui_tm.size, false, rem);
                let tail_w = measurer.measure_width(&clipped_tail, ui_tm.size, false).min(rem);
                scene.text(
                    text_x + head_w,
                    name_y,
                    &clipped_tail,
                    name_col,
                    ui_tm.size,
                    ui_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(rem),
                );
                head_w + tail_w
            } else {
                head_w.min(max_row_w)
            }
        } else {
            let clipped_name = truncate_end(measurer, name, ui_tm.size, false, max_row_w);
            let w = measurer.measure_width(&clipped_name, ui_tm.size, false).min(max_row_w);
            scene.text(
                text_x,
                name_y,
                &clipped_name,
                name_col,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(max_row_w),
            );
            w
        };

        if !parent.is_empty() {
            let parent_x = text_x + name_w + 8.0;
            let parent_max = row_rect.right() - 8.0 - parent_x;
            if parent_max > 28.0 {
                let clipped_parent = truncate_end(measurer, parent, meta_tm.size, true, parent_max);
                scene.text(
                    parent_x,
                    cy - meta_tm.line_height * 0.5,
                    &clipped_parent,
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    Some(parent_max),
                );
            }
        }

        scene.push_hit(HitRegion {
            id: hit_id,
            rect: row_rect,
            cursor: CursorKind::Pointer,
            action: "launchpad:ws_pick".to_owned(),
            payload: idx.to_string(),
        });
    }

    scene.set_layer(prev);
}

fn wrap_meta_lines(
    measurer: &dyn TextMeasurer,
    text: &str,
    size: f32,
    max_w: f32,
    max_lines: usize,
) -> Vec<String> {
    if max_lines == 0 {
        return Vec::new();
    }
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        let candidate = if current.is_empty() {
            word.to_owned()
        } else {
            format!("{current} {word}")
        };
        if measurer.measure_width(&candidate, size, false) <= max_w || current.is_empty() {
            current = candidate;
        } else if lines.len() + 1 < max_lines {
            lines.push(std::mem::take(&mut current));
            current = word.to_owned();
        } else {
            current = truncate_end(measurer, &candidate, size, false, max_w);
            break;
        }
    }
    if !current.is_empty() {
        if measurer.measure_width(&current, size, false) > max_w {
            current = truncate_end(measurer, &current, size, false, max_w);
        }
        lines.push(current);
    }
    lines
}

fn split_workspace_display(display: &str) -> (&str, &str) {
    let trimmed = display.trim_end_matches('/');
    if trimmed.is_empty() {
        return ("", "/");
    }
    if trimmed == "~" {
        return ("", "~");
    }
    match trimmed.rsplit_once('/') {
        Some(("", name)) => ("/", name),
        Some((parent, name)) => (parent, name),
        None => ("", trimmed),
    }
}

fn matching_prefix_len(name: &str, prefix: &str) -> usize {
    if prefix.is_empty() {
        return 0;
    }
    let mut name_chars = name.char_indices();
    let mut matched = 0;
    for p_ch in prefix.chars() {
        let Some((idx, n_ch)) = name_chars.next() else {
            return 0;
        };
        if !n_ch.eq_ignore_ascii_case(&p_ch) {
            return 0;
        }
        matched = idx + n_ch.len_utf8();
    }
    matched
}

#[allow(clippy::too_many_arguments)]
fn render_empty_catalog_notice(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    axis_x: f32,
    start_y: f32,
    axis_w: f32,
    notice: &EmptyCatalogNotice,
    narrow: bool,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let line_h = ui_tm.line_height.max(20.0);

    // Inline tokens: (text, is_mono, color).
    let mut tokens: Vec<(String, bool, vf_gpui::theme::Color)> = Vec::new();
    let mut copy_path: Option<&str> = None;
    let mut unreachable_tooltip: Option<&str> = None;

    let push_words = |out: &mut Vec<(String, bool, vf_gpui::theme::Color)>, text: &str, col| {
        for word in text.split_inclusive(' ') {
            out.push((word.to_owned(), false, col));
        }
    };

    match notice {
        EmptyCatalogNotice::ModelsDir { display, full_path } => {
            push_words(&mut tokens, "No models yet. Put a checkpoint folder in ", pal.fg2);
            tokens.push((display.clone(), true, pal.fg1));
            copy_path = Some(full_path.as_str());
        }
        EmptyCatalogNotice::ConfigPath { display, full_path } => {
            push_words(&mut tokens, "No models yet. Add one to ", pal.fg2);
            tokens.push((display.clone(), true, pal.fg1));
            push_words(&mut tokens, " and restart vesperforge-serve.", pal.fg2);
            copy_path = Some(full_path.as_str());
        }
        EmptyCatalogNotice::NoModels => {
            push_words(&mut tokens, "This endpoint lists no models", pal.fg2);
        }
        EmptyCatalogNotice::Unreachable { endpoint, error } => {
            if let Some(ep) = endpoint.as_deref().filter(|s| !s.is_empty()) {
                push_words(&mut tokens, "Cannot reach the engine at ", pal.fg2);
                tokens.push((ep.to_owned(), true, pal.fg1));
            } else {
                push_words(&mut tokens, "Cannot reach the engine", pal.fg2);
            }
            unreachable_tooltip = error.as_deref().filter(|s| !s.is_empty());
        }
    }

    let mut cx = axis_x;
    let mut cy = start_y;
    let right_limit = axis_x + axis_w;

    for (tok, is_mono, col) in &tokens {
        let size = if *is_mono { 12.5 } else { ui_tm.size };
        let w = measurer.measure_width(tok, size, *is_mono);
        if cx > axis_x && cx + w > right_limit {
            cx = axis_x;
            cy += line_h;
        }
        let draw_tok = if cx == axis_x {
            tok.trim_start_matches(' ')
        } else {
            tok.as_str()
        };
        let avail = (right_limit - cx).max(40.0);
        let clipped = if w > avail {
            truncate_end(measurer, draw_tok, size, *is_mono, avail)
        } else {
            draw_tok.to_owned()
        };
        let drawn_w = measurer.measure_width(&clipped, size, *is_mono).min(avail);
        scene.text(
            cx,
            cy,
            &clipped,
            *col,
            size,
            line_h,
            *is_mono,
            FontWeight::Regular,
            false,
            Some(avail),
        );
        cx += drawn_w;
    }

    if let Some(full_path) = copy_path {
        let icon_sz = 16.0;
        let btn_x = if cx + 6.0 + icon_sz > right_limit {
            cy += line_h;
            axis_x
        } else {
            cx + 6.0
        };
        let icon_y = cy + (line_h - icon_sz) * 0.5;
        let visual_rect = Rect::new(btn_x - 3.0, icon_y - 3.0, icon_sz + 6.0, icon_sz + 6.0);
        let hit_rect = if narrow {
            Rect::new(
                btn_x + icon_sz * 0.5 - 22.0,
                icon_y + icon_sz * 0.5 - 22.0,
                44.0,
                44.0,
            )
        } else {
            visual_rect
        };
        let hit_id = format!("launchpad:copy_model_path:{full_path}");
        let hover = scene.motion(&hit_id).hover;
        if hover > 0.0 {
            scene.fill_rect(visual_rect, pal.hover.faded(hover), R_CHIP);
        }
        scene.mark_hit_styled(&hit_id);
        scene.icon(
            IconId::Copy,
            Rect::new(btn_x, icon_y, icon_sz, icon_sz),
            pal.fg2,
            ICON_STROKE,
        );
        hit_with_tooltip(
            scene,
            hit_rect,
            "launchpad:copy_model_path",
            full_path,
            "Copy path",
            None,
        );
    }

    if let Some(reason) = unreachable_tooltip {
        let total_h = (cy - start_y) + line_h;
        let notice_rect = Rect::new(axis_x, start_y, axis_w, total_h);
        inert_with_tooltip(
            scene,
            notice_rect,
            "launchpad:engine_unreachable",
            "launchpad:engine_unreachable",
            reason,
        );
    }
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
