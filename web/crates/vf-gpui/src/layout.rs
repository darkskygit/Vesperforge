use serde::{Deserialize, Serialize};
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Align {
    Start,
    Center,
    End,
    Stretch,
}

/// Axis-aligned layout rectangle in logical CSS pixels.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }

    pub fn inset(self, pad_x: f32, pad_y: f32) -> Self {
        Self {
            x: self.x + pad_x,
            y: self.y + pad_y,
            w: (self.w - 2.0 * pad_x).max(0.0),
            h: (self.h - 2.0 * pad_y).max(0.0),
        }
    }

    pub fn intersect(self, other: Self) -> Self {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.w).min(other.x + other.w);
        let y2 = (self.y + self.h).min(other.y + other.h);
        Self {
            x: x1,
            y: y1,
            w: (x2 - x1).max(0.0),
            h: (y2 - y1).max(0.0),
        }
    }

    /// Vertical center.
    pub fn center_y(self) -> f32 {
        self.y + self.h * 0.5
    }

    /// A `w` by `h` box centered on both axes inside `self`.
    pub fn centered(self, w: f32, h: f32) -> Self {
        Self::new(self.x + (self.w - w) * 0.5, self.y + (self.h - h) * 0.5, w, h)
    }

    /// Shrinks the left and right edges and keeps the full height.
    pub fn pad_x(self, left: f32, right: f32) -> Self {
        Self { x: self.x + left, w: (self.w - left - right).max(0.0), ..self }
    }

    /// Snaps coordinates to device pixel boundaries for crisp 1px borders.
    pub fn snap(self, dpr: f32) -> Self {
        let scale = if dpr.is_finite() && dpr > 0.0 {
            dpr
        } else {
            1.0
        };
        let snap_val = |v: f32| (v * scale).round() / scale;
        Self {
            x: snap_val(self.x),
            y: snap_val(self.y),
            w: snap_val(self.w).max(0.0),
            h: snap_val(self.h).max(0.0),
        }
    }
}

/// Lays out one row of slots from both ends. Every slot keeps the full height of the row, so a
/// label or icon drawn into a slot is centered on the same line as its neighbors.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct InlineRow {
    bounds: Rect,
    left: f32,
    right: f32,
    gap: f32,
}

impl InlineRow {
    /// A row inside `bounds` with padding at each end and `gap` between slots.
    pub fn new(bounds: Rect, pad_l: f32, pad_r: f32, gap: f32) -> Self {
        Self { bounds, left: bounds.x + pad_l, right: bounds.x + bounds.w - pad_r, gap }
    }

    /// A row whose content of width `content_w` sits centered in `bounds`.
    pub fn centered(bounds: Rect, content_w: f32, gap: f32) -> Self {
        let pad = ((bounds.w - content_w) * 0.5).max(0.0);
        Self::new(bounds, pad, pad, gap)
    }

    /// Takes a slot of width `w` from the left end.
    pub fn take_left(&mut self, w: f32) -> Rect {
        let w = w.clamp(0.0, (self.right - self.left).max(0.0));
        let slot = Rect::new(self.left, self.bounds.y, w, self.bounds.h);
        self.left += w + self.gap;
        slot
    }

    /// Takes a slot of width `w` from the right end.
    pub fn take_right(&mut self, w: f32) -> Rect {
        let w = w.clamp(0.0, (self.right - self.left).max(0.0));
        self.right -= w;
        let slot = Rect::new(self.right, self.bounds.y, w, self.bounds.h);
        self.right -= self.gap;
        slot
    }

    /// The space left between the two ends.
    pub fn rest(&self) -> Rect {
        Rect::new(self.left, self.bounds.y, (self.right - self.left).max(0.0), self.bounds.h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_centering_helpers_keep_the_box_inside() {
        let r = Rect::new(10.0, 20.0, 100.0, 22.0);
        assert_eq!(r.center_y(), 31.0);
        assert_eq!(r.centered(16.0, 16.0), Rect::new(52.0, 23.0, 16.0, 16.0));
        assert_eq!(r.centered(16.0, 16.0).center_y(), r.center_y());
        assert_eq!(r.pad_x(8.0, 6.0), Rect::new(18.0, 20.0, 86.0, 22.0));
        assert_eq!(r.pad_x(60.0, 60.0).w, 0.0);
    }

    #[test]
    fn inline_row_slots_keep_the_full_row_height() {
        let bounds = Rect::new(4.0, 50.5, 200.0, 22.0);
        let mut row = InlineRow::new(bounds, 12.0, 6.0, 8.0);
        let a = row.take_left(40.0);
        let b = row.take_left(30.0);
        let z = row.take_right(50.0);
        let rest = row.rest();
        assert_eq!(a, Rect::new(16.0, 50.5, 40.0, 22.0));
        assert_eq!(b, Rect::new(64.0, 50.5, 30.0, 22.0));
        assert_eq!(z, Rect::new(148.0, 50.5, 50.0, 22.0));
        assert_eq!(rest, Rect::new(102.0, 50.5, 38.0, 22.0));
        for slot in [a, b, z, rest] {
            assert_eq!((slot.y, slot.h), (bounds.y, bounds.h));
        }
        assert_eq!(row.take_left(500.0).w, 38.0);
        assert_eq!(row.take_right(10.0).w, 0.0);

        let bounds = Rect::new(0.0, 0.0, 44.0, 28.0);
        let mut row = InlineRow::centered(bounds, 20.0, 4.0);
        let icon = row.take_left(12.0);
        let tail = row.take_left(4.0);
        assert_eq!(icon.x - bounds.x, bounds.x + bounds.w - (tail.x + tail.w));
        let mut wide = InlineRow::centered(bounds, 60.0, 4.0);
        assert_eq!(wide.take_left(60.0).x, 0.0);
    }
}
