use serde::{Deserialize, Serialize};

use crate::anchor::DomAnchor;
use crate::input::{CursorKind, HitRegion};
use crate::layout::Rect;
use crate::theme::Color;

/// Font weight used by text draw commands.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FontWeight {
    Regular = 400,
    Medium = 500,
    Semibold = 600,
}

/// Low-level retained draw command executed by the browser Canvas/WebGL2 backend.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DrawCommand {
    FillRect {
        rect: Rect,
        color: String,
        radius: f32,
    },
    StrokeRect {
        rect: Rect,
        color: String,
        width: f32,
        radius: f32,
        dashed: bool,
    },
    Line {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        color: String,
        width: f32,
    },
    Text {
        x: f32,
        y: f32,
        text: String,
        color: String,
        size: f32,
        line_height: f32,
        mono: bool,
        weight: u16,
        italic: bool,
        max_width: Option<f32>,
    },
    Spinner {
        cx: f32,
        cy: f32,
        radius: f32,
        color: String,
        phase_deg: f32,
    },
    PushClip {
        rect: Rect,
    },
    PopClip,
}

/// Complete frame output returned to the browser shell or test assertions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneFrame {
    pub width: f32,
    pub height: f32,
    pub dpr: f32,
    pub commands: Vec<DrawCommand>,
    pub hit_regions: Vec<HitRegion>,
    pub dom_anchors: Vec<DomAnchor>,
    pub cursor: CursorKind,
}

/// Snapshot of `SceneBuilder` buffers for transactional slot rollback.
#[derive(Clone, Debug)]
pub struct SceneCheckpoint {
    commands_len: usize,
    hit_regions_len: usize,
    dom_anchors_len: usize,
    clip_stack: Vec<Rect>,
    cursor: CursorKind,
}

/// Accumulates layered draw commands, interactive hit regions, and DOM overlay anchors.
#[derive(Debug)]
pub struct SceneBuilder {
    width: f32,
    height: f32,
    dpr: f32,
    ring0_safe_top: f32,
    commands: Vec<DrawCommand>,
    hit_regions: Vec<HitRegion>,
    dom_anchors: Vec<DomAnchor>,
    clip_stack: Vec<Rect>,
    cursor: CursorKind,
}

impl SceneBuilder {
    /// Creates a new scene frame builder for a viewport of `(width, height)` at `dpr`.
    pub fn new(width: f32, height: f32, dpr: f32) -> Self {
        Self {
            width: width.max(0.0),
            height: height.max(0.0),
            dpr: if dpr.is_finite() && dpr > 0.0 {
                dpr
            } else {
                1.0
            },
            ring0_safe_top: 28.0,
            commands: Vec::new(),
            hit_regions: Vec::new(),
            dom_anchors: Vec::new(),
            clip_stack: Vec::new(),
            cursor: CursorKind::Default,
        }
    }

    pub fn viewport_width(&self) -> f32 {
        self.width
    }

    pub fn viewport_height(&self) -> f32 {
        self.height
    }

    pub fn dpr(&self) -> f32 {
        self.dpr
    }

    pub fn clip_depth(&self) -> usize {
        self.clip_stack.len()
    }

    pub fn checkpoint(&self) -> SceneCheckpoint {
        SceneCheckpoint {
            commands_len: self.commands.len(),
            hit_regions_len: self.hit_regions.len(),
            dom_anchors_len: self.dom_anchors.len(),
            clip_stack: self.clip_stack.clone(),
            cursor: self.cursor,
        }
    }

    pub fn rollback(&mut self, cp: SceneCheckpoint) {
        self.commands.truncate(cp.commands_len);
        self.hit_regions.truncate(cp.hit_regions_len);
        self.dom_anchors.truncate(cp.dom_anchors_len);
        self.clip_stack = cp.clip_stack;
        self.cursor = cp.cursor;
    }

    pub fn fill_rect(&mut self, rect: Rect, color: Color, radius: f32) {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 {
            return;
        }
        self.commands.push(DrawCommand::FillRect {
            rect: rect.snap(self.dpr),
            color: color.to_css(),
            radius: radius.max(0.0),
        });
    }

    pub fn stroke_rect(&mut self, rect: Rect, color: Color, width: f32, radius: f32, dashed: bool) {
        if rect.w <= 0.0 || rect.h <= 0.0 || color.a == 0 || width <= 0.0 {
            return;
        }
        self.commands.push(DrawCommand::StrokeRect {
            rect: rect.snap(self.dpr),
            color: color.to_css(),
            width,
            radius: radius.max(0.0),
            dashed,
        });
    }

    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, color: Color, width: f32) {
        if color.a == 0 || width <= 0.0 {
            return;
        }
        self.commands.push(DrawCommand::Line {
            x1,
            y1,
            x2,
            y2,
            color: color.to_css(),
            width,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        x: f32,
        y: f32,
        text: impl Into<String>,
        color: Color,
        size: f32,
        line_height: f32,
        mono: bool,
        weight: FontWeight,
        italic: bool,
        max_width: Option<f32>,
    ) {
        if color.a == 0 {
            return;
        }
        self.commands.push(DrawCommand::Text {
            x,
            y,
            text: text.into(),
            color: color.to_css(),
            size,
            line_height,
            mono,
            weight: weight as u16,
            italic,
            max_width,
        });
    }

    pub fn spinner(&mut self, cx: f32, cy: f32, radius: f32, color: Color, phase_deg: f32) {
        if color.a == 0 || radius <= 0.0 {
            return;
        }
        self.commands.push(DrawCommand::Spinner {
            cx,
            cy,
            radius,
            color: color.to_css(),
            phase_deg,
        });
    }

    pub fn push_clip(&mut self, rect: Rect) {
        let snapped = rect.snap(self.dpr);
        let clipped = match self.clip_stack.last().copied() {
            Some(parent) => parent.intersect(snapped),
            None => snapped,
        };
        self.clip_stack.push(clipped);
        self.commands.push(DrawCommand::PushClip { rect: snapped });
    }

    pub fn pop_clip(&mut self) {
        if self.clip_stack.pop().is_some() {
            self.commands.push(DrawCommand::PopClip);
        }
    }

    /// Registers a hit region clipped to the active clip, so a row scrolled out of its container
    /// cannot take a click meant for the chrome around it. A region clipped away is dropped.
    pub fn push_hit(&mut self, mut region: HitRegion) {
        if let Some(clip) = self.clip_stack.last().copied() {
            region.rect = region.rect.intersect(clip);
            if region.rect.w <= 0.0 || region.rect.h <= 0.0 {
                return;
            }
        }
        self.hit_regions.push(region);
    }

    /// Number of hit regions pushed so far.
    pub fn hit_count(&self) -> usize {
        self.hit_regions.len()
    }

    /// Keeps or rewrites the hit regions pushed after `start`. A read only view uses it to drop
    /// every action it does not allow.
    pub fn retain_hits_from(&mut self, start: usize, mut keep: impl FnMut(&mut HitRegion) -> bool) {
        let mut idx = start;
        while idx < self.hit_regions.len() {
            let retained = self.hit_regions.get_mut(idx).is_some_and(&mut keep);
            if retained {
                idx += 1;
            } else {
                self.hit_regions.remove(idx);
            }
        }
    }

    /// Intersects `anchor.rect` with the active clip stack and Ring 0 safe top (`y >= 28`).
    pub fn push_anchor(&mut self, mut anchor: DomAnchor) {
        let safe_zone = Rect::new(
            0.0,
            self.ring0_safe_top,
            self.width,
            (self.height - self.ring0_safe_top).max(0.0),
        );
        let mut clipped = anchor.rect.intersect(safe_zone);
        if let Some(active_clip) = self.clip_stack.last().copied() {
            clipped = clipped.intersect(active_clip);
        }
        anchor.rect = clipped;
        if clipped.w <= 0.0 || clipped.h < 16.0 {
            anchor.visible = false;
        }
        self.dom_anchors.push(anchor);
    }

    pub fn set_cursor(&mut self, cursor: CursorKind) {
        self.cursor = cursor;
    }

    pub fn finish(self) -> SceneFrame {
        SceneFrame {
            width: self.width,
            height: self.height,
            dpr: self.dpr,
            commands: self.commands,
            hit_regions: self.hit_regions,
            dom_anchors: self.dom_anchors,
            cursor: self.cursor,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_is_clipped_below_ring0_bar_and_hidden_when_too_small() {
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        scene.push_clip(Rect::new(0.0, 10.0, 800.0, 30.0));
        scene.push_anchor(DomAnchor::surface(
            "s1",
            "surf",
            "/plugins/demo/surfaces/index.html",
            Rect::new(10.0, 5.0, 300.0, 120.0),
            false,
        ));
        scene.pop_clip();
        let frame = scene.finish();
        let anchor = frame.dom_anchors.first();
        assert!(anchor.is_some());
        if let Some(a) = anchor {
            assert_eq!(a.rect.y, 28.0);
            assert_eq!(a.rect.h, 12.0);
            assert!(!a.visible);
        }
    }

    #[test]
    fn hit_regions_are_clipped_and_dropped_outside_the_active_clip() {
        let region = |y: f32| HitRegion {
            id: format!("row:{y}"),
            rect: Rect::new(0.0, y, 100.0, 20.0),
            cursor: CursorKind::Pointer,
            action: "row".to_owned(),
            payload: String::new(),
        };
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        scene.push_clip(Rect::new(0.0, 100.0, 800.0, 100.0));
        scene.push_hit(region(40.0));
        scene.push_hit(region(190.0));
        scene.pop_clip();
        scene.push_hit(region(40.0));
        let frame = scene.finish();
        let rects: Vec<Rect> = frame.hit_regions.iter().map(|r| r.rect).collect();
        assert_eq!(
            rects,
            vec![
                Rect::new(0.0, 190.0, 100.0, 10.0),
                Rect::new(0.0, 40.0, 100.0, 20.0)
            ]
        );
    }

    #[test]
    fn checkpoint_rollback_restores_buffers_and_clip_stack() {
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        scene.fill_rect(
            Rect::new(0.0, 0.0, 100.0, 100.0),
            Color::rgb(10, 20, 30),
            0.0,
        );
        let cp = scene.checkpoint();
        scene.push_clip(Rect::new(0.0, 30.0, 200.0, 200.0));
        scene.fill_rect(
            Rect::new(10.0, 40.0, 50.0, 50.0),
            Color::rgb(255, 0, 0),
            0.0,
        );
        assert_eq!(scene.clip_depth(), 1);
        scene.rollback(cp);
        assert_eq!(scene.clip_depth(), 0);
        let frame = scene.finish();
        assert_eq!(frame.commands.len(), 1);
    }
}
