/// Height and stable identity of a single row in a virtualized list.
#[derive(Clone, Debug, PartialEq)]
pub struct VirtualItemMetrics {
    pub id: String,
    pub height: f32,
}

/// Scroll and tail-anchoring state for a variable-height virtualized list.
#[derive(Clone, Debug, PartialEq)]
pub struct VirtualListState {
    pub scroll_y: f32,
    pub follow_tail: bool,
    pub anchor_id: Option<String>,
    pub anchor_offset_in_item: f32,
}

impl Default for VirtualListState {
    fn default() -> Self {
        Self {
            scroll_y: 0.0,
            follow_tail: true,
            anchor_id: None,
            anchor_offset_in_item: 0.0,
        }
    }
}

impl VirtualListState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Snaps the viewport back to the bottom and re-enables tail following.
    pub fn jump_to_latest(&mut self, items: &[VirtualItemMetrics], viewport_h: f32) {
        self.follow_tail = true;
        self.anchor_id = None;
        self.anchor_offset_in_item = 0.0;
        let total_h: f32 = items.iter().map(|it| it.height.max(0.0)).sum();
        self.scroll_y = (total_h - viewport_h.max(0.0)).max(0.0);
    }

    /// Applies a relative scroll delta and pins the first fully visible item when scrolling up.
    pub fn scroll_by(&mut self, delta_y: f32, items: &[VirtualItemMetrics], viewport_h: f32) {
        if !delta_y.is_finite() || !viewport_h.is_finite() {
            return;
        }
        let total_h: f32 = items.iter().map(|it| it.height.max(0.0)).sum();
        let max_scroll = (total_h - viewport_h.max(0.0)).max(0.0);
        let next_y = (self.scroll_y + delta_y).clamp(0.0, max_scroll);
        self.scroll_y = next_y;

        if delta_y < 0.0 && next_y + 2.0 < max_scroll {
            self.follow_tail = false;
            self.capture_anchor(items);
        } else if next_y + 2.0 >= max_scroll {
            self.follow_tail = true;
            self.anchor_id = None;
            self.anchor_offset_in_item = 0.0;
        } else if !self.follow_tail {
            self.capture_anchor(items);
        }
    }

    /// Recomputes `scroll_y` after items append or resize without shifting anchored content.
    pub fn reconcile(&mut self, items: &[VirtualItemMetrics], viewport_h: f32) {
        let total_h: f32 = items.iter().map(|it| it.height.max(0.0)).sum();
        let max_scroll = (total_h - viewport_h.max(0.0)).max(0.0);
        if self.follow_tail {
            self.scroll_y = max_scroll;
            self.anchor_id = None;
            self.anchor_offset_in_item = 0.0;
            return;
        }
        if let Some(target_id) = &self.anchor_id {
            let mut y = 0.0_f32;
            for it in items {
                if &it.id == target_id {
                    self.scroll_y = (y + self.anchor_offset_in_item).clamp(0.0, max_scroll);
                    return;
                }
                y += it.height.max(0.0);
            }
        }
        self.scroll_y = self.scroll_y.clamp(0.0, max_scroll);
    }

    fn capture_anchor(&mut self, items: &[VirtualItemMetrics]) {
        let mut y = 0.0_f32;
        for it in items {
            let h = it.height.max(0.0);
            let bottom = y + h;
            if y >= self.scroll_y || bottom > self.scroll_y {
                self.anchor_id = Some(it.id.clone());
                self.anchor_offset_in_item = (self.scroll_y - y).max(0.0);
                return;
            }
            y = bottom;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_items(count: usize, height: f32) -> Vec<VirtualItemMetrics> {
        (0..count)
            .map(|i| VirtualItemMetrics {
                id: format!("row-{i}"),
                height,
            })
            .collect()
    }

    #[test]
    fn tail_follow_and_upward_anchor_prevent_scroll_jump() {
        let mut state = VirtualListState::new();
        let mut items = make_items(100, 40.0);
        state.reconcile(&items, 400.0);
        assert_eq!(state.scroll_y, 3600.0);

        state.scroll_by(-400.0, &items, 400.0);
        assert!(!state.follow_tail);
        assert_eq!(state.anchor_id.as_deref(), Some("row-80"));

        items.insert(
            0,
            VirtualItemMetrics {
                id: "prepended".to_owned(),
                height: 120.0,
            },
        );
        state.reconcile(&items, 400.0);
        assert_eq!(state.scroll_y, 3320.0);

        state.jump_to_latest(&items, 400.0);
        state.reconcile(&items, 400.0);
        assert!(state.follow_tail);
        assert_eq!(state.scroll_y, 3720.0);
    }

    #[test]
    fn non_finite_scroll_delta_is_ignored() {
        let mut state = VirtualListState::new();
        let items = make_items(20, 40.0);
        state.jump_to_latest(&items, 200.0);
        let before = state.scroll_y;
        state.scroll_by(f32::NAN, &items, 200.0);
        state.scroll_by(f32::INFINITY, &items, 200.0);
        assert_eq!(state.scroll_y, before);
        assert!(state.follow_tail);
    }
}
