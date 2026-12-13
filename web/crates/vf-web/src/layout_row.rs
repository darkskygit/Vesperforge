//! Unified inline layout primitives (`HRow`, fixed `IconBox`, `Pill`) and single-source
//! design constants for the 2026 Local-Engine Workbench.
//!
//! Every horizontal strip (Pulse bar, card headers, topbar chips, command deck control row,
//! step rows) shares these primitives so icon box widths, inter-item gaps, and optical vertical
//! centering are defined once instead of hand-pushed per call site.

#![allow(dead_code)]

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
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
/// Standard 16px & 12px icon boxes (always reserve full box width, never glyph ink width).
pub const ICON_BOX_16: f32 = 16.0;
pub const ICON_BOX_12: f32 = 12.0;
/// Spinner occupies a 16px box with radius 5.5px.
pub const SPINNER_BOX: f32 = 16.0;
pub const SPINNER_R: f32 = 5.5;

/// Card header metrics (`.ch` in stream vs `.peek .ch` in drawer).
pub const CARD_HEAD_H: f32 = 36.0;
pub const PEEK_HEAD_H: f32 = 34.0;
pub const CARD_HEAD_PAD_L: f32 = 12.0;
pub const CARD_HEAD_PAD_R: f32 = 10.0;
pub const CARD_HEAD_GAP: f32 = 8.0;

/// Topbar chip metrics.
pub const CHIP_H: f32 = 26.0;
pub const CHIP_PAD_X: f32 = 8.0;
pub const CHIP_GAP: f32 = 6.0;

/// Command deck control row button metrics & single-source vertical rhythm.
pub const DECK_BTN_H: f32 = 28.0;
pub const DECK_BTN_PAD_X: f32 = 8.0;
pub const DECK_BTN_GAP: f32 = 6.0;
/// Single-source vertical rhythm constants (shared by single-session and Team streams).
pub const DECK_BODY_H: f32 = 82.0; // 40px input + 40px controls + 2px top/bottom border
pub const TURN_GAP_Y: f32 = 22.0;
pub const BENTO_GAP_Y: f32 = 18.0;
pub const CARD_GAP_Y: f32 = 10.0;

/// Independent per-surface ease-out transition state (`160ms` popovers/palette, `240ms` drawer).
#[derive(Clone, Copy, Debug)]
pub struct SurfaceAnim {
    pub opening: bool,
    pub start_ms: Option<u64>,
    pub dur_ms: u64,
}

impl SurfaceAnim {
    pub const fn new(dur_ms: u64) -> Self {
        Self {
            opening: false,
            start_ms: None,
            dur_ms,
        }
    }

    pub fn trigger(&mut self, opening: bool, now_ms: u64, reduced_motion: bool) {
        self.opening = opening;
        self.start_ms = if reduced_motion { None } else { Some(now_ms) };
    }

    pub fn is_active(&self, now_ms: u64, reduced_motion: bool) -> bool {
        if reduced_motion {
            return false;
        }
        self.start_ms
            .is_some_and(|start| now_ms.saturating_sub(start) < self.dur_ms)
    }

    /// Returns eased visibility progress in `[0.0, 1.0]`: `0.0 -> 1.0` on open, `1.0 -> 0.0` on close.
    pub fn progress(&self, is_open: bool, now_ms: u64, reduced_motion: bool) -> f32 {
        let target = if is_open { 1.0 } else { 0.0 };
        if reduced_motion {
            return target;
        }
        let Some(start) = self.start_ms else {
            return target;
        };
        let elapsed = now_ms.saturating_sub(start);
        if elapsed >= self.dur_ms {
            return target;
        }
        let t = (elapsed as f32 / self.dur_ms.max(1) as f32).clamp(0.0, 1.0);
        if self.opening {
            1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t)
        } else {
            1.0 - t * t * (3.0 - 2.0 * t)
        }
    }
}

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

    pub fn with_cy(mut self, cy: f32) -> Self {
        self.cy = cy;
        self
    }

    pub fn left_x(&self) -> f32 {
        self.lx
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

    /// Places a fixed-width icon box on the left slot.
    pub fn left_icon_box(
        &mut self,
        scene: &mut SceneBuilder,
        box_size: f32,
        icon: IconId,
        color: Color,
        gap_override: Option<f32>,
    ) -> Rect {
        let x = self.alloc_left(box_size, gap_override);
        let r = Rect::new(x, self.cy - box_size * 0.5, box_size, box_size);
        scene.icon(icon, r, color, ICON_STROKE);
        r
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

    /// Places a fixed-width icon box on the right slot (growing right-to-left).
    pub fn right_icon_box(
        &mut self,
        scene: &mut SceneBuilder,
        box_size: f32,
        icon: IconId,
        color: Color,
        gap_override: Option<f32>,
    ) -> Rect {
        let x = self.alloc_right(box_size, gap_override);
        let r = Rect::new(x, self.cy - box_size * 0.5, box_size, box_size);
        scene.icon(icon, r, color, ICON_STROKE);
        r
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

    /// Pushes a clickable hit region for an allocated rect.
    pub fn hit(
        scene: &mut SceneBuilder,
        rect: Rect,
        action: &str,
        payload: impl Into<String>,
    ) {
        let payload_str = payload.into();
        let id = if payload_str.is_empty() {
            action.to_owned()
        } else {
            format!("{action}:{payload_str}")
        };
        scene.push_hit(HitRegion {
            id,
            rect,
            cursor: CursorKind::Pointer,
            action: action.to_owned(),
            payload: payload_str,
        });
    }
}

// ---------------------------------------------------------------------------
// Unified Pill / Chip width helper
// ---------------------------------------------------------------------------

/// Computes exact horizontal pill width from padding, optional leading icon box,
/// label width, optional trailing element (chevron/kbd), and inter-element gaps.
pub fn pill_width(
    pad_l: f32,
    leading_box: f32,
    label_w: f32,
    trailing_w: f32,
    gap: f32,
    pad_r: f32,
) -> f32 {
    let mut w = pad_l + pad_r;
    let mut count = 0;
    for part in [leading_box, label_w, trailing_w] {
        if part > 0.0 {
            if count > 0 {
                w += gap;
            }
            w += part;
            count += 1;
        }
    }
    w
}
