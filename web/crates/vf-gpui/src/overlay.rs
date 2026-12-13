//! Placement of popovers, menus and toasts on the overlay layer.
//!
//! `OverlayManager` lives for one frame. It flips a popover to the side of its anchor that has
//! room, slides it along the anchor to stay inside the viewport, and keeps it off rectangles
//! that are already taken: earlier overlays and reserved chrome such as the dock. Toasts stack in
//! a corner slot below the top bar.

use crate::layout::Rect;

/// Side of the anchor a popover opens on.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    Below,
    Above,
    Right,
    Left,
}

impl Placement {
    fn opposite(self) -> Self {
        match self {
            Self::Below => Self::Above,
            Self::Above => Self::Below,
            Self::Right => Self::Left,
            Self::Left => Self::Right,
        }
    }

    fn cross(self) -> [Self; 2] {
        match self {
            Self::Below | Self::Above => [Self::Right, Self::Left],
            Self::Right | Self::Left => [Self::Below, Self::Above],
        }
    }
}

/// Alignment along the anchor edge: start, center or end of the anchor.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum OverlayAlign {
    #[default]
    Start,
    Center,
    End,
}

/// One popover to place.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayRequest {
    pub anchor: Rect,
    pub width: f32,
    pub height: f32,
    pub placement: Placement,
    pub align: OverlayAlign,
    /// Space between the anchor and the popover.
    pub gap: f32,
}

impl OverlayRequest {
    pub fn new(anchor: Rect, width: f32, height: f32, placement: Placement) -> Self {
        Self {
            anchor,
            width,
            height,
            placement,
            align: OverlayAlign::Start,
            gap: 6.0,
        }
    }

    pub fn align(mut self, align: OverlayAlign) -> Self {
        self.align = align;
        self
    }

    pub fn gap(mut self, gap: f32) -> Self {
        self.gap = gap;
        self
    }
}

/// Where a popover went.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PlacedOverlay {
    pub rect: Rect,
    pub placement: Placement,
    /// The requested side had no room.
    pub flipped: bool,
}

/// Screen corner a toast stack grows from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Corner {
    TopRight,
    TopLeft,
    BottomRight,
    BottomLeft,
}

/// Places the overlays of one frame.
#[derive(Clone, Debug)]
pub struct OverlayManager {
    bounds: Rect,
    taken: Vec<Rect>,
    stacks: [f32; 4],
}

impl OverlayManager {
    /// `viewport` is the window. `margin` is kept clear at its edges.
    pub fn new(viewport: Rect, margin: f32) -> Self {
        Self {
            bounds: viewport.inset(margin, margin),
            taken: Vec::new(),
            stacks: [0.0; 4],
        }
    }

    /// Marks chrome that overlays must not cover, such as the dock or the top bar.
    pub fn reserve(&mut self, rect: Rect) {
        if rect.w > 0.0 && rect.h > 0.0 {
            self.taken.push(rect);
        }
    }

    /// Places a popover and marks its rectangle as taken. Sides are tried in order: the
    /// requested one, its opposite, then the two across. The first side that fits the viewport
    /// and covers nothing wins. Otherwise the fitting side that covers least wins. When no side
    /// fits, the popover goes on the side with the most room, clamped into the viewport.
    pub fn place(&mut self, request: &OverlayRequest) -> PlacedOverlay {
        let [cross_a, cross_b] = request.placement.cross();
        let order = [
            request.placement,
            request.placement.opposite(),
            cross_a,
            cross_b,
        ];
        let mut best: Option<(PlacedOverlay, f32)> = None;
        for side in order {
            let (rect, fits) = self.candidate(request, side);
            if !fits {
                continue;
            }
            let covered: f32 = self.taken.iter().map(|t| area(rect.intersect(*t))).sum();
            let placed = PlacedOverlay {
                rect,
                placement: side,
                flipped: side != request.placement,
            };
            if covered <= 0.0 {
                best = Some((placed, 0.0));
                break;
            }
            if best.is_none_or(|(_, least)| covered < least) {
                best = Some((placed, covered));
            }
        }
        let placed = best.map_or_else(
            || {
                let side = order
                    .into_iter()
                    .max_by(|a, b| self.room(request, *a).total_cmp(&self.room(request, *b)))
                    .unwrap_or(request.placement);
                let (rect, _) = self.candidate(request, side);
                PlacedOverlay {
                    rect: self.clamp(rect),
                    placement: side,
                    flipped: side != request.placement,
                }
            },
            |(placed, _)| placed,
        );
        self.taken.push(placed.rect);
        placed
    }

    /// Next slot of a toast stack in `corner`, `inset` from the viewport edges, `gap` apart.
    pub fn stack(&mut self, corner: Corner, width: f32, height: f32, inset: Rect, gap: f32) -> Rect {
        let idx = match corner {
            Corner::TopRight => 0,
            Corner::TopLeft => 1,
            Corner::BottomRight => 2,
            Corner::BottomLeft => 3,
        };
        let used = self.stacks.get(idx).copied().unwrap_or(0.0);
        let x = match corner {
            Corner::TopRight | Corner::BottomRight => inset.x + inset.w - width,
            Corner::TopLeft | Corner::BottomLeft => inset.x,
        };
        let y = match corner {
            Corner::TopRight | Corner::TopLeft => inset.y + used,
            Corner::BottomRight | Corner::BottomLeft => inset.y + inset.h - used - height,
        };
        if let Some(slot) = self.stacks.get_mut(idx) {
            *slot = used + height + gap;
        }
        let rect = Rect::new(x, y, width, height);
        self.taken.push(rect);
        rect
    }

    /// Popover rectangle on `side`, slid along the anchor into the viewport, and whether it
    /// fits the viewport on its main axis.
    fn candidate(&self, request: &OverlayRequest, side: Placement) -> (Rect, bool) {
        let a = request.anchor;
        let (w, h) = (request.width, request.height);
        let along = |start: f32, len: f32, size: f32| match request.align {
            OverlayAlign::Start => start,
            OverlayAlign::Center => start + (len - size) * 0.5,
            OverlayAlign::End => start + len - size,
        };
        let b = self.bounds;
        let slide = |pos: f32, size: f32, lo: f32, len: f32| pos.min(lo + len - size).max(lo);
        match side {
            Placement::Below | Placement::Above => {
                let x = slide(along(a.x, a.w, w), w, b.x, b.w);
                let y = if side == Placement::Below {
                    a.y + a.h + request.gap
                } else {
                    a.y - request.gap - h
                };
                (Rect::new(x, y, w, h), y >= b.y && y + h <= b.y + b.h)
            }
            Placement::Right | Placement::Left => {
                let y = slide(along(a.y, a.h, h), h, b.y, b.h);
                let x = if side == Placement::Right {
                    a.x + a.w + request.gap
                } else {
                    a.x - request.gap - w
                };
                (Rect::new(x, y, w, h), x >= b.x && x + w <= b.x + b.w)
            }
        }
    }

    /// Free space beside the anchor on `side`.
    fn room(&self, request: &OverlayRequest, side: Placement) -> f32 {
        let a = request.anchor;
        let b = self.bounds;
        match side {
            Placement::Below => b.y + b.h - (a.y + a.h + request.gap),
            Placement::Above => a.y - request.gap - b.y,
            Placement::Right => b.x + b.w - (a.x + a.w + request.gap),
            Placement::Left => a.x - request.gap - b.x,
        }
    }

    fn clamp(&self, rect: Rect) -> Rect {
        let b = self.bounds;
        let x = rect.x.min(b.x + b.w - rect.w).max(b.x);
        let y = rect.y.min(b.y + b.h - rect.h).max(b.y);
        Rect::new(x, y, rect.w, rect.h)
    }
}

fn area(rect: Rect) -> f32 {
    rect.w * rect.h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manager() -> OverlayManager {
        OverlayManager::new(Rect::new(0.0, 0.0, 1440.0, 900.0), 8.0)
    }

    #[test]
    fn popover_opens_below_and_slides_inside_the_right_edge() {
        let mut overlays = manager();
        let placed = overlays.place(&OverlayRequest::new(
            Rect::new(1380.0, 40.0, 40.0, 28.0),
            240.0,
            160.0,
            Placement::Below,
        ));
        assert_eq!(placed.rect, Rect::new(1192.0, 74.0, 240.0, 160.0));
        assert_eq!(placed.placement, Placement::Below);
        assert!(!placed.flipped);
    }

    #[test]
    fn popover_near_the_bottom_flips_above() {
        let mut overlays = manager();
        let placed = overlays.place(
            &OverlayRequest::new(Rect::new(400.0, 820.0, 120.0, 32.0), 200.0, 240.0, Placement::Below)
                .align(OverlayAlign::Center),
        );
        assert_eq!(placed.rect, Rect::new(360.0, 574.0, 200.0, 240.0));
        assert_eq!(placed.placement, Placement::Above);
        assert!(placed.flipped);
    }

    #[test]
    fn second_popover_avoids_the_first_and_reserved_chrome() {
        let mut overlays = manager();
        overlays.reserve(Rect::new(340.0, 760.0, 760.0, 124.0));
        let anchor = Rect::new(600.0, 400.0, 100.0, 30.0);
        let first = overlays.place(&OverlayRequest::new(anchor, 200.0, 200.0, Placement::Below));
        assert_eq!(first.placement, Placement::Below);
        let second = overlays.place(&OverlayRequest::new(anchor, 200.0, 200.0, Placement::Below));
        assert_eq!(second.placement, Placement::Above);
        assert_eq!(area(second.rect.intersect(first.rect)), 0.0);
        // The dock covers the space below this anchor, so the menu opens above it.
        let dock_anchor = Rect::new(400.0, 700.0, 80.0, 30.0);
        let third = overlays.place(&OverlayRequest::new(dock_anchor, 200.0, 120.0, Placement::Below));
        assert_eq!(third.placement, Placement::Above);
    }

    #[test]
    fn oversized_popover_takes_the_roomiest_side_clamped_into_view() {
        let mut overlays = manager();
        let placed = overlays.place(&OverlayRequest::new(
            Rect::new(100.0, 300.0, 50.0, 20.0),
            300.0,
            2000.0,
            Placement::Above,
        ));
        assert_eq!(placed.placement, Placement::Right);
        assert_eq!(placed.rect.y, 8.0);
        assert!(placed.flipped);
    }

    #[test]
    fn toasts_stack_down_from_the_top_right_and_up_from_the_bottom_left() {
        let mut overlays = manager();
        let safe = Rect::new(16.0, 56.0, 1408.0, 828.0);
        let a = overlays.stack(Corner::TopRight, 320.0, 48.0, safe, 8.0);
        let b = overlays.stack(Corner::TopRight, 320.0, 64.0, safe, 8.0);
        assert_eq!(a, Rect::new(1104.0, 56.0, 320.0, 48.0));
        assert_eq!(b, Rect::new(1104.0, 112.0, 320.0, 64.0));
        let c = overlays.stack(Corner::BottomLeft, 200.0, 40.0, safe, 8.0);
        assert_eq!(c, Rect::new(16.0, 844.0, 200.0, 40.0));
        // With no free side, a popover takes the side that covers the toasts least.
        let menu = overlays.place(&OverlayRequest::new(
            Rect::new(1300.0, 40.0, 40.0, 10.0),
            200.0,
            100.0,
            Placement::Below,
        ));
        assert_eq!(menu.placement, Placement::Left);
        assert_eq!(menu.rect, Rect::new(1094.0, 40.0, 200.0, 100.0));
    }
}
