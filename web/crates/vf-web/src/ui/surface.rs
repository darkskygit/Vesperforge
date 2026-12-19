use serde::{Deserialize, Serialize};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, LayerId, SceneBuilder, SceneFrame};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};

use crate::tokens::{HAIRLINE, Palette2026, R_CARD, R_CHIP, R_DECK, R_DECK_BTN, RectExt, SHADOW_MENU, SHADOW_PANEL, SHADOW_XS};

pub(crate) fn bar_backdrop(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect) {
    scene.fill_rect(rect, pal.bg1, 0.0);
    super::block_hits(scene, rect, "topbar:bg");
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScrimPlateSpec {
    pub color: String,
    pub opacity: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloatPlateSpec {
    pub rect: Rect,
    pub radius: f32,
    pub fill: String,
    pub border_top: String,
    pub border_bottom: String,
    pub shadow_tier: ShadowTier,
    pub shadow_color: String,
    pub opacity: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShadowTier {
    Menu,
    Panel,
}

#[derive(Clone, Default, PartialEq)]
pub(crate) struct Plates {
    scrim: Option<Color>,
    drawers: Vec<Rect>,
    canvas_floats: Vec<Rect>,
    pub(crate) dialog_bounds: Option<Rect>,
    pub floats: Vec<FloatPlateSpec>,
}

impl Plates {
    fn merge_scrim(&mut self, color: Color) {
        self.scrim = Some(self.scrim.map_or(color, |previous| {
            let front = f32::from(color.a) / 255.0;
            let back = f32::from(previous.a) / 255.0 * (1.0 - front);
            let opacity = front + back;
            if opacity == 0.0 {
                return color;
            }
            Color {
                a: (opacity * 255.0).round() as u8,
                ..previous.mix(color, front / opacity)
            }
        }));
    }

    pub fn scrim_spec(&self) -> Option<ScrimPlateSpec> {
        self.scrim.map(|color| ScrimPlateSpec {
            color: color.to_hex(),
            // Match the opacity precision of the Canvas color.
            opacity: (f32::from(color.a) * 100.0 / 255.0).round() / 100.0,
        })
    }

    pub fn track_drawer(&mut self, rect: Rect, viewport: Rect) {
        let mut rect = rect.intersect(viewport);
        if rect.w <= 0.0 {
            return;
        }
        // The narrow drawers span the viewport height. Merge their overlap during handoff.
        if let Some(previous) = self.drawers.first_mut()
            && previous.intersect(rect).w > 0.0
        {
            let right = previous.right().max(rect.right());
            rect.x = previous.x.min(rect.x);
            rect.w = right - rect.x;
            *previous = rect;
        } else {
            self.drawers.push(rect);
        }
    }

    pub fn has_drawer(&self) -> bool {
        !self.drawers.is_empty()
    }

    pub(crate) fn record_float(&mut self, scene: &SceneBuilder, rect: Rect) {
        if let Some(bounds) = scene.visible_rect(rect) {
            self.canvas_floats.push(bounds);
        }
    }

    pub(crate) fn float_depth(&self, rect: Rect) -> FloatDepth {
        let overlaps = |bounds: Rect| {
            let overlap = bounds.intersect(rect);
            overlap.w > 0.0 && overlap.h > 0.0
        };
        if self.canvas_floats.iter().copied().any(overlaps)
            || self.floats.iter().any(|plate| plate.opacity > 0.0 && overlaps(plate.rect))
        {
            FloatDepth::Nested
        } else {
            FloatDepth::Base
        }
    }

    pub(crate) fn clear_float_bounds(&mut self) {
        self.canvas_floats.clear();
        self.dialog_bounds = None;
    }

    fn cover(&mut self, scene: &mut SceneBuilder, color: Color) {
        self.merge_scrim(color);
        // The CSS scrim sits below the overlay canvas. Shade any drawers on that canvas.
        let previous = scene.layer();
        scene.set_layer(LayerId::Overlay);
        for rect in &self.drawers {
            scene.fill_rect(*rect, color, 0.0);
        }
        scene.set_layer(previous);
    }

    /// Promote the full-viewport scrim below the plates. A scrim inside a clipped or transformed
    /// scope keeps that scope on the overlay canvas.
    pub fn take_canvas_scrims(
        &mut self, frame: &mut SceneFrame, pal: &Palette2026, theme: &ThemeTokenStore, mode: ThemeMode,
    ) {
        let scrims = [pal.scrim, theme.scrim(mode)];
        let viewport = Rect::new(0.0, 0.0, frame.width, frame.height);
        let colors = scrims.map(Color::to_css);
        let mut depth = 0;
        let mut promoted = Vec::new();
        for (index, cmd) in frame.overlay.iter().enumerate() {
            match cmd {
                DrawCommand::PushClip { .. } | DrawCommand::PushLayer { .. } => depth += 1,
                DrawCommand::PopClip | DrawCommand::PopLayer => depth -= 1,
                DrawCommand::FillRect {
                    rect,
                    color,
                    radius,
                } if depth == 0 && *radius == 0.0 && *rect == viewport => {
                    if let Some(slot) = colors.iter().position(|css| css == color)
                        && let Some(scrim) = scrims.get(slot)
                    {
                        promoted.push((index, *scrim));
                    }
                }
                _ => {}
            }
        }
        for (_, color) in &promoted {
            self.merge_scrim(*color);
        }
        let dpr = frame.dpr;
        for (index, color) in promoted.into_iter().rev() {
            frame.overlay.splice(index..=index, self.drawers.iter().map(|rect| {
                DrawCommand::FillRect {
                    rect: rect.snap(dpr),
                    color: color.to_css(),
                    radius: 0.0,
                }
            }));
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum FloatKind {
    Menu,
    HostMenu { canvas: bool },
    DeckMenu,
    Panel,
    Dialog,
    Tooltip,
    Toast { opaque: bool },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatDepth {
    Base,
    Nested,
}

impl FloatDepth {
    pub(crate) fn color(self, pal: &Palette2026) -> Color {
        match self {
            Self::Base => pal.float,
            Self::Nested => pal.float_2,
        }
    }
}

pub(crate) fn float(
    scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, kind: FloatKind,
    depth: FloatDepth, plates: &mut Plates,
) {
    let (radius, tier) = match kind {
        FloatKind::Panel | FloatKind::Dialog => (R_DECK, ShadowTier::Panel),
        FloatKind::Toast { .. } => (R_DECK_BTN, ShadowTier::Menu),
        FloatKind::Tooltip => (R_CHIP, ShadowTier::Menu),
        FloatKind::Menu | FloatKind::HostMenu { .. } | FloatKind::DeckMenu => (R_CARD, ShadowTier::Menu),
    };
    let fill = depth.color(pal);

    let may_use_plate = matches!(kind,
        FloatKind::HostMenu { canvas: false } | FloatKind::DeckMenu | FloatKind::Panel | FloatKind::Toast { opaque: false, .. }
    );
    if may_use_plate && depth == FloatDepth::Base && !plates.has_drawer() {
        scene.set_layer(LayerId::Overlay);
        plates.floats.push(FloatPlateSpec {
            rect: rect.snap(scene.dpr()),
            radius,
            fill: fill.to_hex(),
            border_top: pal.float_border_top.to_css(),
            border_bottom: pal.line2.to_css(),
            shadow_tier: tier,
            shadow_color: pal.shadow_float.to_css(),
            opacity: 1.0,
        });
        return;
    }
    if !matches!(kind, FloatKind::Tooltip) {
        plates.record_float(scene, rect);
    }

    if !matches!(kind, FloatKind::Tooltip) {
        let (y, blur) = match tier {
            ShadowTier::Menu => SHADOW_MENU,
            ShadowTier::Panel => SHADOW_PANEL,
        };
        scene.shadow(rect, radius, y, blur, pal.shadow_float);
    }
    scene.fill_rect(rect, fill, radius);
    scene.stroke_rect(rect, pal.line2, HAIRLINE, radius, false);
}

pub(crate) fn raised_control(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, fill: Color, radius: f32) {
    let (y, blur) = SHADOW_XS;
    scene.shadow(rect, radius, y, blur, pal.shadow_float);
    scene.fill_rect(rect, fill, radius);
}

/// Vertical capsule scrollbar thumb drawn on the right edge of `track` while scrolling.
pub(crate) fn vertical_scrollbar(
    scene: &mut SceneBuilder,
    track: Rect,
    offset_px: f32,
    max_scroll: f32,
    total_h: f32,
    color: Color,
) {
    if max_scroll <= 0.5 || track.h <= 0.0 || total_h <= track.h {
        return;
    }
    let thumb_h = ((track.h / total_h) * track.h).clamp(24.0, track.h);
    let ratio = (offset_px / max_scroll).clamp(0.0, 1.0);
    let thumb_y = track.y + ratio * (track.h - thumb_h);
    scene.fill_rect(
        Rect::new(track.right() - 4.0, thumb_y, 4.0, thumb_h),
        color,
        crate::tokens::capsule_radius(4.0),
    );
}

pub(crate) fn dialog_shell(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, plates: &mut Plates) {
    plates.dialog_bounds = Some(rect);
    float(scene, pal, rect, FloatKind::Dialog, FloatDepth::Base, plates);
}

pub(crate) enum Scrim<'a> {
    Drawer(&'a Palette2026),
    Workbench(&'a Palette2026),
    Dialog(&'a ThemeTokenStore, ThemeMode),
    InlineDialog(&'a ThemeTokenStore, ThemeMode),
}

pub(crate) fn scrim(scene: &mut SceneBuilder, plates: &mut Plates, kind: Scrim<'_>, opacity: f32) {
    match kind {
        Scrim::Drawer(pal) => plates.merge_scrim(pal.scrim.faded(opacity)),
        Scrim::Workbench(pal) => plates.cover(scene, pal.scrim.faded(opacity)),
        Scrim::Dialog(theme, mode) => plates.cover(scene, theme.scrim(mode).faded(opacity)),
        Scrim::InlineDialog(theme, mode) => {
            let viewport = Rect::new(0.0, 0.0, scene.viewport_width(), scene.viewport_height());
            scene.fill_rect(viewport, theme.scrim(mode).faded(opacity), 0.0);
        }
    }
}
