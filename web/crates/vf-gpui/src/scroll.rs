//! Wheel routing across nested scroll regions.
//!
//! Layout registers every scrollable box as a `ScrollRegion` in paint order, bottom first. The
//! router takes one browser wheel event, normalizes `deltaMode`, locks it to the dominant axis,
//! and gives it to the topmost region under the pointer that can still move that way. A region
//! at its edge hands the wheel to its `chain_parent` only after the gesture pauses, so one hard
//! trackpad flick that empties a small log box does not fling the timeline behind it.

use serde::{Deserialize, Serialize};

use crate::layout::Rect;

/// CSS pixels per line for `deltaMode == 1`.
pub const WHEEL_LINE_PX: f32 = 20.0;

/// A gesture stays with the region it started in until the wheel pauses this long.
pub const WHEEL_LATCH_MS: u64 = 150;

/// One axis wins when its delta is this many times the other.
const AXIS_LOCK_RATIO: f32 = 1.2;

/// Names one scroll region. The application picks the names, for example `timeline` or
/// `code:42`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ScrollId(pub String);

impl ScrollId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Axes a region scrolls on.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScrollAxes {
    Vertical,
    Horizontal,
    Both,
}

impl ScrollAxes {
    fn has_x(self) -> bool {
        matches!(self, Self::Horizontal | Self::Both)
    }

    fn has_y(self) -> bool {
        matches!(self, Self::Vertical | Self::Both)
    }
}

/// One scrollable box of the current frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScrollRegion {
    pub id: ScrollId,
    pub rect: Rect,
    pub axes: ScrollAxes,
    /// Current offset from the start of the content.
    pub offset_x: f32,
    pub offset_y: f32,
    /// Largest offset, content size minus viewport size. Zero when the content fits.
    pub max_x: f32,
    pub max_y: f32,
    /// Region that takes the wheel once this one reaches its edge.
    pub chain_parent: Option<ScrollId>,
    /// A modal region, such as a dialog or menu, hides every region below it from the wheel.
    pub modal: bool,
}

impl ScrollRegion {
    pub fn new(id: ScrollId, rect: Rect, axes: ScrollAxes) -> Self {
        Self {
            id,
            rect,
            axes,
            offset_x: 0.0,
            offset_y: 0.0,
            max_x: 0.0,
            max_y: 0.0,
            chain_parent: None,
            modal: false,
        }
    }

    /// Sets the content extent from the content size and clamps the offsets into it.
    pub fn with_content(mut self, content_w: f32, content_h: f32) -> Self {
        self.max_x = (content_w - self.rect.w).max(0.0);
        self.max_y = (content_h - self.rect.h).max(0.0);
        self.offset_x = self.offset_x.clamp(0.0, self.max_x);
        self.offset_y = self.offset_y.clamp(0.0, self.max_y);
        self
    }

    pub fn with_offset(mut self, x: f32, y: f32) -> Self {
        self.offset_x = x.clamp(0.0, self.max_x);
        self.offset_y = y.clamp(0.0, self.max_y);
        self
    }

    pub fn with_chain_parent(mut self, parent: ScrollId) -> Self {
        self.chain_parent = Some(parent);
        self
    }

    pub fn modal(mut self) -> Self {
        self.modal = true;
        self
    }

    /// Movement this region can still make toward `(dx, dy)`, clamped to its extent.
    fn room(&self, dx: f32, dy: f32) -> (f32, f32) {
        let clamp = |offset: f32, max: f32, delta: f32| (offset + delta).clamp(0.0, max) - offset;
        let x = if self.axes.has_x() {
            clamp(self.offset_x, self.max_x, dx)
        } else {
            0.0
        };
        let y = if self.axes.has_y() {
            clamp(self.offset_y, self.max_y, dy)
        } else {
            0.0
        };
        (x, y)
    }

    /// Whether the wheel `(dx, dy)` is for this region: it scrolls on an axis the wheel moves.
    fn takes(&self, dx: f32, dy: f32) -> bool {
        (self.axes.has_x() && dx != 0.0) || (self.axes.has_y() && dy != 0.0)
    }
}

/// One browser wheel event in CSS pixels of the viewport.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WheelInput {
    pub x: f32,
    pub y: f32,
    pub delta_x: f32,
    pub delta_y: f32,
    /// `WheelEvent.deltaMode`: 0 pixels, 1 lines, 2 pages.
    #[serde(default)]
    pub delta_mode: u32,
    pub now_ms: u64,
}

/// Offset change for one region. Add `dx` and `dy` to its offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct ScrollDelta {
    pub id: ScrollId,
    pub dx: f32,
    pub dy: f32,
}

#[derive(Clone, Debug)]
struct Latch {
    id: ScrollId,
    last_ms: u64,
}

/// Routes wheel events over the frame's `ScrollRegion` list and keeps the gesture latch.
#[derive(Clone, Debug, Default)]
pub struct ScrollRouter {
    latch: Option<Latch>,
}

impl ScrollRouter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Region the current gesture is latched to, if the wheel moved within the latch window.
    pub fn latched(&self, now_ms: u64) -> Option<&ScrollId> {
        self.latch
            .as_ref()
            .filter(|latch| now_ms.saturating_sub(latch.last_ms) < WHEEL_LATCH_MS)
            .map(|latch| &latch.id)
    }

    /// Drops the gesture latch, for example when the pointer leaves the window.
    pub fn reset(&mut self) {
        self.latch = None;
    }

    /// Picks a touch target when a drag locks its axis. A drag at the outer edge can reverse
    /// in the nearest region on that axis, even when no region can move in the first direction.
    pub fn touch_target(
        regions: &[ScrollRegion],
        origin: (f32, f32),
        dx: f32,
        dy: f32,
    ) -> Option<ScrollId> {
        let mut edge = None;
        for region in regions.iter().rev() {
            if region.rect.contains(origin.0, origin.1)
                && ((dx != 0.0 && region.max_x > 0.0) || (dy != 0.0 && region.max_y > 0.0))
            {
                if region.room(dx, dy) != (0.0, 0.0) {
                    return Some(region.id.clone());
                }
                edge.get_or_insert(&region.id);
            }
            if region.modal {
                break;
            }
        }
        edge.cloned()
    }

    /// Routes one wheel event. `regions` is in paint order, bottom first. Returns the region
    /// to move and by how much, or `None` when nothing under the pointer takes the wheel.
    /// A latched region at its edge returns a zero delta: it absorbs the rest of the gesture.
    pub fn route(&mut self, regions: &[ScrollRegion], wheel: WheelInput) -> Option<ScrollDelta> {
        let under: Vec<&ScrollRegion> = {
            let mut under = Vec::new();
            for region in regions.iter().rev() {
                if region.rect.contains(wheel.x, wheel.y) {
                    under.push(region);
                }
                if region.modal {
                    break;
                }
            }
            under
        };
        let top = under.first()?;
        let (dx, dy) = normalize(wheel, top.rect.h);
        if dx == 0.0 && dy == 0.0 {
            return None;
        }

        if let Some(id) = self.latched(wheel.now_ms).cloned()
            && let Some(region) = under.iter().find(|region| region.id == id)
            && region.takes(dx, dy)
        {
            let (mx, my) = region.room(dx, dy);
            self.latch = Some(Latch {
                id: id.clone(),
                last_ms: wheel.now_ms,
            });
            return Some(ScrollDelta { id, dx: mx, dy: my });
        }

        let mut candidate = Some(*top);
        let mut seen = 0usize;
        while let Some(region) = candidate {
            seen += 1;
            if seen > regions.len() {
                break;
            }
            let (mx, my) = region.room(dx, dy);
            if mx != 0.0 || my != 0.0 {
                self.latch = Some(Latch {
                    id: region.id.clone(),
                    last_ms: wheel.now_ms,
                });
                return Some(ScrollDelta {
                    id: region.id.clone(),
                    dx: mx,
                    dy: my,
                });
            }
            candidate = match &region.chain_parent {
                Some(parent) => under.iter().find(|r| &r.id == parent).copied(),
                None => under
                    .iter()
                    .position(|r| r.id == region.id)
                    .and_then(|idx| under.get(idx + 1))
                    .copied(),
            };
        }
        // Nothing can move. A region that takes this axis still owns the gesture, so the wheel
        // does not reach a parent halfway through a flick.
        if top.takes(dx, dy) {
            self.latch = Some(Latch {
                id: top.id.clone(),
                last_ms: wheel.now_ms,
            });
        }
        None
    }
}

/// Converts a wheel event to CSS pixels and locks it to its dominant axis. `page_h` is the
/// height one page of `deltaMode == 2` moves.
pub fn normalize(wheel: WheelInput, page_h: f32) -> (f32, f32) {
    let scale = match wheel.delta_mode {
        1 => WHEEL_LINE_PX,
        2 => page_h.max(WHEEL_LINE_PX),
        _ => 1.0,
    };
    let finite = |v: f32| if v.is_finite() { v * scale } else { 0.0 };
    let (dx, dy) = (finite(wheel.delta_x), finite(wheel.delta_y));
    if dx.abs() > dy.abs() * AXIS_LOCK_RATIO {
        (dx, 0.0)
    } else if dy.abs() > dx.abs() * AXIS_LOCK_RATIO {
        (0.0, dy)
    } else {
        (dx, dy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wheel(x: f32, y: f32, dx: f32, dy: f32, now_ms: u64) -> WheelInput {
        WheelInput {
            x,
            y,
            delta_x: dx,
            delta_y: dy,
            delta_mode: 0,
            now_ms,
        }
    }

    fn timeline() -> ScrollRegion {
        ScrollRegion::new(
            ScrollId::new("timeline"),
            Rect::new(0.0, 0.0, 800.0, 600.0),
            ScrollAxes::Vertical,
        )
        .with_content(800.0, 3000.0)
        .with_offset(0.0, 1000.0)
    }

    fn bash_log(offset_y: f32) -> ScrollRegion {
        ScrollRegion::new(
            ScrollId::new("bash:7"),
            Rect::new(100.0, 200.0, 600.0, 100.0),
            ScrollAxes::Vertical,
        )
        .with_content(600.0, 300.0)
        .with_offset(0.0, offset_y)
        .with_chain_parent(ScrollId::new("timeline"))
    }

    fn code_block() -> ScrollRegion {
        ScrollRegion::new(
            ScrollId::new("code:3"),
            Rect::new(100.0, 400.0, 600.0, 120.0),
            ScrollAxes::Horizontal,
        )
        .with_content(1400.0, 120.0)
    }

    #[test]
    fn delta_mode_lines_and_pages_become_pixels() {
        let mut input = wheel(0.0, 0.0, 0.0, 3.0, 0);
        input.delta_mode = 1;
        assert_eq!(normalize(input, 500.0), (0.0, 60.0));
        input.delta_mode = 2;
        input.delta_y = -1.0;
        assert_eq!(normalize(input, 500.0), (0.0, -500.0));
        input.delta_mode = 0;
        input.delta_y = f32::NAN;
        assert_eq!(normalize(input, 500.0), (0.0, 0.0));
    }

    #[test]
    fn dominant_axis_locks_and_diagonal_keeps_both() {
        assert_eq!(normalize(wheel(0.0, 0.0, 30.0, 4.0, 0), 0.0), (30.0, 0.0));
        assert_eq!(normalize(wheel(0.0, 0.0, 4.0, -30.0, 0), 0.0), (0.0, -30.0));
        assert_eq!(normalize(wheel(0.0, 0.0, 10.0, 11.0, 0), 0.0), (10.0, 11.0));
    }

    #[test]
    fn horizontal_wheel_on_code_block_scrolls_code_and_vertical_passes_to_timeline() {
        let regions = [timeline(), code_block()];
        let mut router = ScrollRouter::new();
        assert_eq!(
            router.route(&regions, wheel(300.0, 450.0, 40.0, 3.0, 0)),
            Some(ScrollDelta {
                id: ScrollId::new("code:3"),
                dx: 40.0,
                dy: 0.0
            })
        );
        router.reset();
        assert_eq!(
            router.route(&regions, wheel(300.0, 450.0, 0.0, 50.0, 0)),
            Some(ScrollDelta {
                id: ScrollId::new("timeline"),
                dx: 0.0,
                dy: 50.0
            })
        );
    }

    #[test]
    fn edge_of_inner_box_absorbs_the_gesture_then_chains_after_a_pause() {
        let mut router = ScrollRouter::new();
        // The log has 30 px left before its bottom edge.
        let near_end = [timeline(), bash_log(170.0)];
        let first = router.route(&near_end, wheel(300.0, 250.0, 0.0, 80.0, 1000));
        assert_eq!(
            first,
            Some(ScrollDelta {
                id: ScrollId::new("bash:7"),
                dx: 0.0,
                dy: 30.0
            })
        );
        // Same flick, log at its end: it absorbs instead of flinging the timeline.
        let at_end = [timeline(), bash_log(200.0)];
        for t in [1040, 1100, 1200] {
            assert_eq!(
                router.route(&at_end, wheel(300.0, 250.0, 0.0, 80.0, t)),
                Some(ScrollDelta {
                    id: ScrollId::new("bash:7"),
                    dx: 0.0,
                    dy: 0.0
                }),
                "t={t}"
            );
        }
        // After the wheel pauses for the latch window, the next gesture reaches the parent.
        assert_eq!(
            router.route(&at_end, wheel(300.0, 250.0, 0.0, 80.0, 1200 + WHEEL_LATCH_MS)),
            Some(ScrollDelta {
                id: ScrollId::new("timeline"),
                dx: 0.0,
                dy: 80.0
            })
        );
        // Scrolling back up goes to the log again once the timeline latch expires.
        assert_eq!(
            router
                .route(&at_end, wheel(300.0, 250.0, 0.0, -20.0, 2000))
                .map(|d| d.id),
            Some(ScrollId::new("bash:7"))
        );
    }

    #[test]
    fn modal_region_hides_regions_below_it() {
        let menu = ScrollRegion::new(
            ScrollId::new("menu"),
            Rect::new(0.0, 0.0, 800.0, 600.0),
            ScrollAxes::Vertical,
        )
        .modal();
        let mut router = ScrollRouter::new();
        assert_eq!(
            router.route(&[timeline(), menu], wheel(10.0, 10.0, 0.0, 40.0, 0)),
            None
        );
    }

    #[test]
    fn region_without_room_or_parent_falls_to_the_next_region_below() {
        let fits = ScrollRegion::new(
            ScrollId::new("peek"),
            Rect::new(0.0, 0.0, 400.0, 600.0),
            ScrollAxes::Vertical,
        )
        .with_content(400.0, 600.0);
        let mut router = ScrollRouter::new();
        assert_eq!(
            router
                .route(&[timeline(), fits], wheel(10.0, 10.0, 0.0, -40.0, 0))
                .map(|d| (d.id, d.dy)),
            Some((ScrollId::new("timeline"), -40.0))
        );
        assert_eq!(
            router.route(&[timeline()], wheel(900.0, 10.0, 0.0, 40.0, 0)),
            None
        );
    }
}
