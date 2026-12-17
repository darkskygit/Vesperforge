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

/// Edge padding in logical pixels.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct EdgeInsets {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

impl EdgeInsets {
    pub const fn all(v: f32) -> Self {
        Self {
            top: v,
            right: v,
            bottom: v,
            left: v,
        }
    }

    pub const fn symmetric(horizontal: f32, vertical: f32) -> Self {
        Self {
            top: vertical,
            right: horizontal,
            bottom: vertical,
            left: horizontal,
        }
    }
}

/// Flex main-axis direction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FlexDirection {
    Row,
    Column,
}

/// Minimal flexbox item sizing parameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FlexItemSpec {
    pub basis: f32,
    pub min_main: f32,
    pub max_main: Option<f32>,
    pub flex_grow: f32,
    pub flex_shrink: f32,
    pub cross_size: f32,
}

impl Default for FlexItemSpec {
    fn default() -> Self {
        Self {
            basis: 0.0,
            min_main: 0.0,
            max_main: None,
            flex_grow: 0.0,
            flex_shrink: 1.0,
            cross_size: 0.0,
        }
    }
}

/// Computes child rectangles inside `bounds` for a single-line flex container.
pub fn layout_flex_items(
    bounds: Rect,
    direction: FlexDirection,
    align: Align,
    gap: f32,
    padding: EdgeInsets,
    items: &[FlexItemSpec],
) -> Vec<Rect> {
    if items.is_empty() {
        return Vec::new();
    }
    let inner = Rect::new(
        bounds.x + padding.left,
        bounds.y + padding.top,
        (bounds.w - padding.left - padding.right).max(0.0),
        (bounds.h - padding.top - padding.bottom).max(0.0),
    );
    let main_avail = match direction {
        FlexDirection::Row => inner.w,
        FlexDirection::Column => inner.h,
    };
    let cross_avail = match direction {
        FlexDirection::Row => inner.h,
        FlexDirection::Column => inner.w,
    };
    let clamped_gap = gap.clamp(0.0, 32.0);
    let total_gap = clamped_gap * (items.len().saturating_sub(1) as f32);
    let usable_main = (main_avail - total_gap).max(0.0);

    let mut sizes: Vec<f32> = items
        .iter()
        .map(|it| clamp_main(it.basis.max(it.min_main), it))
        .collect();
    let used_main: f32 = sizes.iter().sum();
    let delta = usable_main - used_main;

    if delta > 0.0 {
        let total_grow: f32 = items.iter().map(|it| it.flex_grow.max(0.0)).sum();
        if total_grow > 0.0 {
            for (idx, it) in items.iter().enumerate() {
                if let Some(cur) = sizes.get_mut(idx) {
                    let add = delta * (it.flex_grow.max(0.0) / total_grow);
                    *cur = clamp_main(*cur + add, it);
                }
            }
        }
    } else if delta < 0.0 {
        let overflow = -delta;
        let total_shrink_weight: f32 = items
            .iter()
            .zip(sizes.iter())
            .map(|(it, sz)| it.flex_shrink.max(0.0) * (*sz - it.min_main).max(0.0))
            .sum();
        if total_shrink_weight > 0.0 {
            for (idx, it) in items.iter().enumerate() {
                if let Some(cur) = sizes.get_mut(idx) {
                    let reducible = (*cur - it.min_main).max(0.0);
                    let share = (it.flex_shrink.max(0.0) * reducible) / total_shrink_weight;
                    let sub = (overflow * share).min(reducible);
                    *cur = (*cur - sub).max(it.min_main);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(items.len());
    let mut cursor = match direction {
        FlexDirection::Row => inner.x,
        FlexDirection::Column => inner.y,
    };

    for (idx, it) in items.iter().enumerate() {
        let main_len = sizes.get(idx).copied().unwrap_or(0.0).max(0.0);
        let cross_len = match align {
            Align::Stretch => cross_avail,
            _ => {
                if it.cross_size > 0.0 {
                    it.cross_size.min(cross_avail)
                } else {
                    cross_avail
                }
            }
        };
        let cross_offset = match align {
            Align::Start | Align::Stretch => 0.0,
            Align::Center => ((cross_avail - cross_len) * 0.5).max(0.0),
            Align::End => (cross_avail - cross_len).max(0.0),
        };
        let rect = match direction {
            FlexDirection::Row => Rect::new(cursor, inner.y + cross_offset, main_len, cross_len),
            FlexDirection::Column => Rect::new(inner.x + cross_offset, cursor, cross_len, main_len),
        };
        out.push(rect);
        cursor += main_len + clamped_gap;
    }

    out
}

fn clamp_main(val: f32, spec: &FlexItemSpec) -> f32 {
    let with_min = val.max(spec.min_main);
    match spec.max_main {
        Some(max_m) => with_min.min(max_m.max(spec.min_main)),
        None => with_min,
    }
}

/// Splits `bounds` into two panes separated by a 1px divider while enforcing a 160px pane floor.
pub fn layout_split_panes(
    bounds: Rect,
    horizontal: bool,
    ratio: f32,
    min_pane_px: f32,
) -> (Rect, Rect, Rect) {
    let total = if horizontal { bounds.w } else { bounds.h };
    let divider_px = 1.0_f32;
    let usable = (total - divider_px).max(0.0);
    let safe_ratio = if ratio.is_finite() {
        ratio.clamp(0.05, 0.95)
    } else {
        0.5
    };
    let effective_min = min_pane_px.min(usable * 0.5);
    let first_len = (usable * safe_ratio).clamp(effective_min, (usable - effective_min).max(0.0));
    let second_len = (usable - first_len).max(0.0);

    if horizontal {
        (
            Rect::new(bounds.x, bounds.y, first_len, bounds.h),
            Rect::new(bounds.x + first_len, bounds.y, divider_px, bounds.h),
            Rect::new(
                bounds.x + first_len + divider_px,
                bounds.y,
                second_len,
                bounds.h,
            ),
        )
    } else {
        (
            Rect::new(bounds.x, bounds.y, bounds.w, first_len),
            Rect::new(bounds.x, bounds.y + first_len, bounds.w, divider_px),
            Rect::new(
                bounds.x,
                bounds.y + first_len + divider_px,
                bounds.w,
                second_len,
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flex_row_distributes_grow_and_respects_shrink_floor() {
        let bounds = Rect::new(0.0, 0.0, 400.0, 32.0);
        let items = [
            FlexItemSpec {
                basis: 80.0,
                min_main: 60.0,
                flex_grow: 0.0,
                flex_shrink: 0.0,
                cross_size: 20.0,
                ..FlexItemSpec::default()
            },
            FlexItemSpec {
                basis: 100.0,
                min_main: 50.0,
                flex_grow: 1.0,
                flex_shrink: 1.0,
                cross_size: 20.0,
                ..FlexItemSpec::default()
            },
        ];
        let rects = layout_flex_items(
            bounds,
            FlexDirection::Row,
            Align::Center,
            8.0,
            EdgeInsets::symmetric(12.0, 0.0),
            &items,
        );
        assert_eq!(rects.len(), 2);
        let r0 = rects.first().copied().unwrap_or_default();
        let r1 = rects.get(1).copied().unwrap_or_default();
        assert_eq!(r0.x, 12.0);
        assert_eq!(r0.w, 80.0);
        assert_eq!(r0.y, 6.0);
        assert!((r1.w - 288.0).abs() < 0.01);
    }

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

    #[test]
    fn split_panes_enforces_min_160px_floor() {
        let (left, div, right) =
            layout_split_panes(Rect::new(0.0, 0.0, 801.0, 500.0), true, 0.05, 160.0);
        assert!((left.w - 160.0).abs() < 0.01);
        assert_eq!(div.w, 1.0);
        assert!((right.w - 640.0).abs() < 0.01);
    }
}
