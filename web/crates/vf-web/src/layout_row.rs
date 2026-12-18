//! The pulse bar's two-ended row (`HRow`) and shared spacing constants of the workbench.

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::tokens::RectExt;

// ---------------------------------------------------------------------------
// Single-source 2026 design constants (verbatim from proto/index.html CSS)
// ---------------------------------------------------------------------------

/// `.pulse { padding: 0 12px; gap: 12px }`
pub const PULSE_PAD_X: f32 = 12.0;
pub const PULSE_GAP: f32 = 12.0;
/// `.ph { gap: 7px }` (spinner/dot to phase label)
pub const PULSE_PH_GAP: f32 = 7.0;
/// 3-segment stage track (`3 * 16 + 2 * 3 = 54px`)
pub const STAGE_TRACK_W: f32 = 54.0;
/// Spinner occupies a 16px box with radius 5.5px.
pub const SPINNER_BOX: f32 = 16.0;
pub const SPINNER_R: f32 = 5.5;

/// Gap between topbar chips.
pub const CHIP_GAP: f32 = 6.0;

/// Single-source vertical rhythm constants (shared by single-session and Team streams).
pub const DECK_BODY_H: f32 = 82.0; // 40px input + 40px controls + 2px top/bottom border
/// Gap above each turn of a stream and above each user message of the Team stream.
pub const TURN_GAP_Y: f32 = 24.0;
/// Gap above and below a card in a turn, and between stacked cards in the right drawer.
pub const CARD_GAP_Y: f32 = 12.0;

// ---------------------------------------------------------------------------
// HRow: two-ended horizontal flow container with automatic gaps & centering
// ---------------------------------------------------------------------------

pub struct HRow {
    pub rect: Rect,
    pub cy: f32,
    lx: f32,
    rx: f32,
    gap: f32,
    has_left: bool,
    has_right: bool,
}

impl HRow {
    pub fn new(rect: Rect, pad_l: f32, pad_r: f32, gap: f32) -> Self {
        Self {
            rect,
            cy: rect.y + rect.h * 0.5,
            lx: rect.x + pad_l,
            rx: rect.right() - pad_r,
            gap,
            has_left: false,
            has_right: false,
        }
    }

    pub fn right_x(&self) -> f32 {
        self.rx
    }

    pub fn remaining_w(&self) -> f32 {
        (self.rx - self.lx).max(0.0)
    }

    /// Allocates `w` pixels on the left slot with automatic `self.gap` (or custom `gap_override`).
    pub fn alloc_left(&mut self, w: f32, gap_override: Option<f32>) -> f32 {
        if self.has_left {
            self.lx += gap_override.unwrap_or(self.gap);
        }
        let x = self.lx;
        self.lx += w;
        self.has_left = true;
        x
    }

    /// Allocates `w` pixels on the right slot with automatic `self.gap` (or custom `gap_override`).
    pub fn alloc_right(&mut self, w: f32, gap_override: Option<f32>) -> f32 {
        if self.has_right {
            self.rx -= gap_override.unwrap_or(self.gap);
        }
        self.rx -= w;
        self.has_right = true;
        self.rx
    }

    /// Places a spinner centered in a fixed `box_size` (`SPINNER_BOX`) on the left slot.
    pub fn left_spinner_box(
        &mut self,
        scene: &mut SceneBuilder,
        box_size: f32,
        radius: f32,
        color: Color,
        phase: f32,
        gap_override: Option<f32>,
    ) -> f32 {
        let x = self.alloc_left(box_size, gap_override);
        scene.spinner(x + box_size * 0.5, self.cy, radius, color, phase);
        x
    }

    /// Places a status dot centered in a fixed `box_size` on the left slot.
    pub fn left_dot_box(
        &mut self,
        scene: &mut SceneBuilder,
        box_size: f32,
        diameter: f32,
        color: Color,
        gap_override: Option<f32>,
    ) -> Rect {
        let x = self.alloc_left(box_size, gap_override);
        let r = Rect::new(
            x + (box_size - diameter) * 0.5,
            self.cy - diameter * 0.5,
            diameter,
            diameter,
        );
        scene.fill_rect(r, color, diameter * 0.5);
        r
    }

    /// Draws optically centered text on the left slot and advances by its exact measured width.
    #[allow(clippy::too_many_arguments)]
    pub fn left_text(
        &mut self,
        scene: &mut SceneBuilder,
        measurer: &dyn TextMeasurer,
        text: &str,
        color: Color,
        size: f32,
        line_height: f32,
        mono: bool,
        weight: FontWeight,
        gap_override: Option<f32>,
    ) -> f32 {
        let w = measurer.measure_weighted(text, size, mono, weight);
        let x = self.alloc_left(w, gap_override);
        scene.text(
            x,
            self.cy - line_height * 0.5,
            text,
            color,
            size,
            line_height,
            mono,
            weight,
            false,
            None,
        );
        w
    }

    /// Draws optically centered text on the right slot (growing right-to-left).
    #[allow(clippy::too_many_arguments)]
    pub fn right_text(
        &mut self,
        scene: &mut SceneBuilder,
        measurer: &dyn TextMeasurer,
        text: &str,
        color: Color,
        size: f32,
        line_height: f32,
        mono: bool,
        weight: FontWeight,
        gap_override: Option<f32>,
    ) -> f32 {
        let w = measurer.measure_weighted(text, size, mono, weight);
        let x = self.alloc_right(w, gap_override);
        scene.text(
            x,
            self.cy - line_height * 0.5,
            text,
            color,
            size,
            line_height,
            mono,
            weight,
            false,
            None,
        );
        w
    }
}
