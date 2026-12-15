use serde::{Deserialize, Serialize};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, LayerId, SceneBuilder, SceneFrame};
use vf_gpui::theme::Color;

use crate::tokens::{Palette2026, RectExt};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScrimPlateSpec {
    pub color: String,
    pub opacity: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlassPlateSpec {
    pub rect: Rect,
    pub radius: f32,
    pub blur_px: f32,
    pub saturate: f32,
    pub fill: String,
    pub solid_fill: String,
    pub border_top: String,
    pub border_bottom: String,
    pub shadow_tier: ShadowTier,
    pub shadow_color: String,
    pub opacity: f32,
    pub solid: bool,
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
    pub glass: Vec<GlassPlateSpec>,
}

impl Plates {
    pub fn scrim(&mut self, color: Color) {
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

    pub fn cover(&mut self, scene: &mut SceneBuilder, color: Color) {
        self.scrim(color);
        // The CSS scrim sits below the overlay canvas. Shade any drawers on that canvas.
        let previous = scene.layer();
        scene.set_layer(LayerId::Overlay);
        for rect in &self.drawers {
            draw_scrim(scene, *rect, color);
        }
        scene.set_layer(previous);
    }

    pub fn menu(&mut self, scene: &mut SceneBuilder, rect: Rect, radius: f32, pal: &Palette2026) {
        self.glass(scene, rect, radius, pal, ShadowTier::Menu);
    }

    pub fn solid_menu(&mut self, scene: &mut SceneBuilder, rect: Rect, pal: &Palette2026) {
        if self.has_drawer() {
            crate::menu::draw_menu_surface(scene, pal, rect);
            return;
        }
        self.menu(scene, rect, crate::tokens::R_CARD, pal);
        if let Some(plate) = self.glass.last_mut() {
            plate.solid = true;
            if pal.bg1.r >= 128 {
                plate.solid_fill = pal.raised.to_hex();
            }
            plate.border_top = pal.line2.to_css();
            plate.border_bottom.clone_from(&plate.border_top);
        }
    }

    pub fn panel(&mut self, scene: &mut SceneBuilder, rect: Rect, radius: f32, pal: &Palette2026) {
        self.glass(scene, rect, radius, pal, ShadowTier::Panel);
    }

    fn glass(
        &mut self,
        scene: &mut SceneBuilder,
        rect: Rect,
        radius: f32,
        pal: &Palette2026,
        tier: ShadowTier,
    ) {
        scene.set_layer(LayerId::Overlay);
        let dark = pal.bg1.r < 128;
        if self.has_drawer() {
            // A CSS plate cannot cover text drawn on the overlay canvas below this panel.
            let (offset, blur) = match tier {
                ShadowTier::Menu => (8.0, 24.0),
                ShadowTier::Panel => (16.0, 40.0),
            };
            draw_solid_surface(scene, rect, radius, pal.glass_solid, pal.line2, pal.shadow_float, offset, blur);
            return;
        }
        self.glass.push(GlassPlateSpec {
            rect: rect.snap(scene.dpr()),
            radius,
            blur_px: 22.0,
            saturate: if dark { 1.5 } else { 1.6 },
            fill: pal.glass_fill.to_css(),
            solid_fill: pal.glass_solid.to_hex(),
            border_top: pal.glass_border_top.to_css(),
            border_bottom: pal.glass_border_bottom.to_css(),
            shadow_tier: tier,
            shadow_color: pal.shadow_float.to_css(),
            opacity: 1.0,
            solid: false,
        });
    }

    pub fn tint_last_border(&mut self, color: Color) {
        if let Some(plate) = self.glass.last_mut() {
            plate.border_top = color.to_css();
            plate.border_bottom = color.faded(0.4).to_css();
        }
    }

    /// Promote the full-viewport scrim below the plates. A scrim inside a clipped or transformed
    /// scope keeps that scope on the overlay canvas.
    pub fn take_canvas_scrims(&mut self, frame: &mut SceneFrame, scrims: [Color; 2]) {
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
            self.scrim(*color);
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

/// Paints a solid floating surface on the current canvas layer.
#[allow(clippy::too_many_arguments)]
fn draw_solid_surface(
    scene: &mut SceneBuilder, rect: Rect, radius: f32, fill: Color, border: Color,
    shadow: Color, shadow_y: f32, shadow_blur: f32,
) {
    scene.shadow(rect, radius, shadow_y, shadow_blur, shadow);
    scene.fill_rect(rect, fill, radius);
    scene.stroke_rect(rect, border, 1.0, radius, false);
}

pub(crate) fn draw_scrim(scene: &mut SceneBuilder, bounds: Rect, color: Color) {
    scene.fill_rect(bounds, color, 0.0);
}

pub(crate) fn draw_solid_panel(
    scene: &mut SceneBuilder, rect: Rect, radius: f32, pal: &Palette2026, border: Color,
) {
    draw_solid_surface(scene, rect, radius, pal.raised, border, pal.shadow_float, 16.0, 40.0);
}
