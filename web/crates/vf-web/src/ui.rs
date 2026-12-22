use std::collections::BTreeMap;

pub(crate) mod button;
#[cfg(test)]
pub(crate) mod centering_tests;
pub(crate) mod hit;
pub(crate) mod keycap;
pub mod menu;
pub(crate) mod chip;
pub(crate) mod dialog;
pub(crate) mod input;
pub(crate) mod option_row;
pub(crate) mod image_canvas;
pub(crate) mod media;
pub(crate) mod row;
pub(crate) mod status;
pub(crate) mod surface;
pub(crate) mod tabs;
pub(crate) mod text;
pub(crate) mod toggle;

pub use button::*;
pub use chip::{BadgeStyle, PillPart, PresetState, TOPBAR_PILL_H, badge, badge_width, preset_chip, topbar_pill, topbar_pill_width};
pub use hit::*;
pub use keycap::*;
pub use text::*;
pub use toggle::*;

use vf_gpui::layout::Rect;

/// Linear interpolation of two rects with an ease out curve.
pub fn lerp_rect(from: Rect, to: Rect, t: f32) -> Rect {
    let t = t.clamp(0.0, 1.0);
    let e = 1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t);
    Rect::new(
        from.x + (to.x - from.x) * e,
        from.y + (to.y - from.y) * e,
        from.w + (to.w - from.w) * e,
        from.h + (to.h - from.h) * e,
    )
}

/// Tracks open entrance animations for floating overlays (popovers, menus, dialogs, toasts).
/// Entrance is 150 ms ease-out cubic; closing is instant so hit targets release on frame 1.
#[derive(Clone, Debug, PartialEq)]
struct PresenceEntry {
    opened_at: u64,
    closed_at: Option<u64>,
    start_progress: f32,
    seen: bool,
}

/// String-keyed presence animator with configurable enter/exit durations and automatic GC.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyedPresenceAnimator {
    entries: BTreeMap<String, PresenceEntry>,
    enter_ms: u64,
    exit_ms: u64,
    reduced_motion: bool,
}

impl Default for KeyedPresenceAnimator {
    fn default() -> Self {
        Self::new(crate::tokens::M_ENTER, crate::tokens::M_EXIT)
    }
}

impl KeyedPresenceAnimator {
    pub fn new(enter_ms: u64, exit_ms: u64) -> Self {
        Self {
            entries: BTreeMap::new(),
            enter_ms,
            exit_ms,
            reduced_motion: false,
        }
    }

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
    }

    pub fn begin_frame(&mut self) {
        for entry in self.entries.values_mut() {
            entry.seen = false;
        }
    }

    fn ease_out_cubic(elapsed: u64, duration: u64) -> f32 {
        if duration == 0 {
            return 1.0;
        }
        let t = (elapsed as f32 / duration as f32).clamp(0.0, 1.0);
        1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t)
    }

    fn smoothstep(elapsed: u64, duration: u64) -> f32 {
        if duration == 0 {
            return 1.0;
        }
        let t = (elapsed as f32 / duration as f32).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn entry_progress(&self, entry: &PresenceEntry, now_ms: u64) -> f32 {
        if let Some(closed_at) = entry.closed_at {
            if self.reduced_motion || self.exit_ms == 0 {
                return 0.0;
            }
            let elapsed = now_ms.saturating_sub(closed_at);
            if elapsed >= self.exit_ms {
                0.0
            } else {
                (entry.start_progress * (1.0 - Self::smoothstep(elapsed, self.exit_ms)))
                    .clamp(0.0, 1.0)
            }
        } else if self.reduced_motion || self.enter_ms == 0 {
            1.0
        } else {
            let elapsed = now_ms.saturating_sub(entry.opened_at);
            let eased = Self::ease_out_cubic(elapsed, self.enter_ms);
            (entry.start_progress + (1.0 - entry.start_progress) * eased).clamp(0.0, 1.0)
        }
    }

    /// Synchronizes `key` presence and returns its current progress `0.0..=1.0`.
    pub fn sync(&mut self, key: &str, present: bool, now_ms: u64) -> f32 {
        if present {
            let cur_if_reopening = self.entries.get(key).and_then(|entry| {
                entry
                    .closed_at
                    .map(|_| self.entry_progress(entry, now_ms))
            });
            let entry = self
                .entries
                .entry(key.to_owned())
                .or_insert_with(|| PresenceEntry {
                    opened_at: now_ms,
                    closed_at: None,
                    start_progress: 0.0,
                    seen: true,
                });
            entry.seen = true;
            if let Some(cur) = cur_if_reopening {
                entry.closed_at = None;
                entry.opened_at = now_ms;
                entry.start_progress = cur;
            }
            let cloned = entry.clone();
            self.entry_progress(&cloned, now_ms)
        } else if let Some(cur) = self.entries.get(key).map(|e| {
            if e.closed_at.is_none() {
                Some(self.entry_progress(e, now_ms))
            } else {
                None
            }
        }) {
            if let Some(entry) = self.entries.get_mut(key) {
                entry.seen = true;
                if let Some(start_progress) = cur {
                    entry.closed_at = Some(now_ms);
                    entry.start_progress = start_progress;
                }
                let cloned = entry.clone();
                self.entry_progress(&cloned, now_ms)
            } else {
                0.0
            }
        } else {
            0.0
        }
    }

    /// Returns the current progress `0.0..=1.0` for `key` if tracked.
    pub fn progress(&self, key: &str, now_ms: u64) -> f32 {
        self.entries
            .get(key)
            .map_or(0.0, |entry| self.entry_progress(entry, now_ms))
    }

    /// Marks unseen entries as exiting and garbage-collects expired exit entries.
    pub fn end_frame(&mut self, now_ms: u64) {
        let reduced = self.reduced_motion;
        let exit_ms = self.exit_ms;
        let unseen_starts: Vec<(String, f32)> = self
            .entries
            .iter()
            .filter(|(_, e)| !e.seen && e.closed_at.is_none())
            .map(|(k, e)| (k.clone(), self.entry_progress(e, now_ms)))
            .collect();
        for (key, start_progress) in unseen_starts {
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.closed_at = Some(now_ms);
                entry.start_progress = start_progress;
            }
        }
        self.entries.retain(|_, entry| match entry.closed_at {
            None => true,
            Some(closed_at) => !reduced && exit_ms > 0 && now_ms < closed_at.saturating_add(exit_ms),
        });
    }

    /// Returns `true` while any entry is still entering or exiting.
    pub fn is_animating(&self, now_ms: u64) -> bool {
        if self.reduced_motion {
            return false;
        }
        self.entries.values().any(|entry| match entry.closed_at {
            Some(closed_at) => self.exit_ms > 0 && now_ms < closed_at.saturating_add(self.exit_ms),
            None => self.enter_ms > 0 && now_ms < entry.opened_at.saturating_add(self.enter_ms),
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }
}

/// Verifies that the overlay surface whose hit region has `overlay_action` owns every point it
/// covers. Each region drawn after the surface that touches it must carry one of
/// `allowed_actions` and stay inside it, and on a 5 by 5 grid the topmost hit is the surface or
/// one of those regions, so nothing underneath or drawn later takes a click through it. The
/// overlay canvas or a float plate must paint a panel on the surface's bounds. `layer_after` is the
/// builder's layer once the overlay is drawn, when the caller drew it on its own builder, and it
/// must be back on the content layer.
#[cfg(test)]
pub fn assert_overlay_wins_hit_and_restores_layer(
    frame: &vf_gpui::scene::SceneFrame,
    overlay_action: &str,
    allowed_actions: &[&str],
    layer_after: Option<vf_gpui::scene::LayerId>,
) {
    assert_overlay_panel_and_hits(frame, &[], overlay_action, allowed_actions, layer_after);
}

#[cfg(test)]
pub(crate) fn assert_overlay_panel_and_hits(
    frame: &vf_gpui::scene::SceneFrame,
    float_plates: &[crate::ui::surface::FloatPlateSpec],
    overlay_action: &str,
    allowed_actions: &[&str],
    layer_after: Option<vf_gpui::scene::LayerId>,
) {
    use vf_gpui::scene::DrawCommand;
    let regions = &frame.hit_regions;
    let Some(surface_ix) = regions.iter().rposition(|r| r.action == overlay_action) else {
        panic!("{overlay_action}: no hit region");
    };
    let surface = regions[surface_ix].rect;
    let near = |a: f32, b: f32| (a - b).abs() <= 1.0;
    let matches_surface = |rect: Rect| {
        near(rect.x, surface.x) && near(rect.y, surface.y) && near(rect.w, surface.w) && near(rect.h, surface.h)
    };
    let panel = float_plates.iter().any(|plate| matches_surface(plate.rect)) || frame.overlay.iter().any(|c| match c {
        DrawCommand::FillRect { rect, .. } => {
            matches_surface(*rect)
        }
        _ => false,
    });
    assert!(panel, "{overlay_action}: the overlay paints no panel on {surface:?}");
    let inside = |r: Rect| {
        r.x >= surface.x - 0.5
            && r.y >= surface.y - 0.5
            && r.x + r.w <= surface.x + surface.w + 0.5
            && r.y + r.h <= surface.y + surface.h + 0.5
    };
    let allowed = |r: &vf_gpui::input::HitRegion| allowed_actions.contains(&r.action.as_str())
        || (r.action.is_empty() && r.cursor == vf_gpui::input::CursorKind::Default);
    let touch = surface.inset(0.5, 0.5);
    for r in &regions[surface_ix + 1..] {
        let meets = r.rect.x < touch.x + touch.w
            && touch.x < r.rect.x + r.rect.w
            && r.rect.y < touch.y + touch.h
            && touch.y < r.rect.y + r.rect.h;
        if meets {
            assert!(
                allowed(r) && inside(r.rect),
                "{overlay_action}: {} at {:?} is drawn over the surface",
                r.action,
                r.rect
            );
        }
    }
    let inner = surface.inset(1.0, 1.0);
    for i in 0..5 {
        for j in 0..5 {
            let x = inner.x + inner.w * i as f32 / 4.0;
            let y = inner.y + inner.h * j as f32 / 4.0;
            let top = regions
                .iter()
                .enumerate()
                .rev()
                .find(|(_, r)| r.rect.contains(x, y));
            let Some((ix, top)) = top else {
                panic!("{overlay_action}: ({x}, {y}) hits nothing");
            };
            let owned = ix == surface_ix || (ix > surface_ix && allowed(top));
            assert!(owned, "{overlay_action}: ({x}, {y}) goes through to {}", top.action);
        }
    }
    if let Some(layer) = layer_after {
        assert_eq!(layer, vf_gpui::scene::LayerId::Content, "{overlay_action}: the caller's layer is not given back");
    }
}

/// Whether `text` is a value `format_relative_time` can produce: `now`, `5m`, `2h`, a weekday or `Dec 8`.
#[cfg(test)]
fn is_relative_time(text: &str) -> bool {
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    text == "now"
        || DAYS.contains(&text)
        || text.strip_suffix(['m', 'h']).is_some_and(digits)
        || text.split_once(' ').is_some_and(|(month, day)| MONTHS.contains(&month) && digits(day))
}

/// Verifies that all deduplicated chrome text in `frame` (optionally scoped to `region`,
/// skipping monospaced text, non-alphabetic tokens, relative times and `fixture_data`) belongs to
/// `allowed_labels`.
#[cfg(test)]
pub fn assert_chrome_copy_whitelist(
    frame: &vf_gpui::scene::SceneFrame,
    region: Option<Rect>,
    fixture_data: &[&str],
    allowed_labels: &[&str],
) {
    use std::collections::BTreeSet;
    use vf_gpui::scene::DrawCommand;

    let mut chrome_texts = BTreeSet::new();
    for cmd in frame.commands.iter().chain(frame.overlay.iter()) {
        let (x, y, raw, mono) = match cmd {
            DrawCommand::Text {
                x, y, text, mono, ..
            } => (*x, *y, text.trim(), *mono),
            DrawCommand::TextRun {
                x,
                baseline,
                text,
                mono,
                ..
            } => (*x, *baseline, text.trim(), *mono),
            _ => continue,
        };
        if let Some(r) = region
            && !r.contains(x, y)
        {
            continue;
        }
        if raw.is_empty() || mono || !raw.chars().any(char::is_alphabetic) || is_relative_time(raw) {
            continue;
        }
        if fixture_data.iter().any(|token| !token.is_empty() && raw == token.trim()) {
            continue;
        }
        chrome_texts.insert(raw.to_owned());
    }

    let disallowed: Vec<&str> = chrome_texts
        .iter()
        .map(String::as_str)
        .filter(|label| !allowed_labels.contains(label))
        .collect();
    assert!(
        disallowed.is_empty(),
        "unexpected chrome copy outside whitelist: {disallowed:?}"
    );
}

/// Smooth 60 fps typewriter catch-up state machine for live streaming text.
/// Snaps immediately on completion or when `reduced_motion` is enabled.
#[derive(Clone, Debug, Default)]
pub struct StreamingReveal {
    active_key: Option<(i64, u64)>,
    revealed_chars: f32,
    target_chars: usize,
    streaming: bool,
    last_tick_ms: Option<u64>,
    reduced_motion: bool,
}

impl StreamingReveal {
    const BASE_CHARS_PER_SEC: f32 = 95.0;
    const CATCHUP_RATE: f32 = 42.0;

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
        if reduced {
            self.revealed_chars = self.target_chars as f32;
        }
    }

    /// Syncs the state machine with the active streaming reply `(run_id, epoch, full_text, streaming)`.
    /// Returns the UTF-8 prefix slice to display on this frame.
    pub fn reveal<'a>(
        &mut self,
        key: Option<(i64, u64)>,
        text: &'a str,
        streaming: bool,
        now_ms: u64,
    ) -> &'a str {
        self.streaming = streaming;
        let Some(key) = key else {
            self.active_key = None;
            self.revealed_chars = 0.0;
            self.target_chars = 0;
            self.last_tick_ms = None;
            return text;
        };
        let total_chars = text.chars().count();
        if self.active_key != Some(key) || total_chars < (self.revealed_chars as usize) {
            self.active_key = Some(key);
            self.revealed_chars = total_chars as f32;
            self.last_tick_ms = Some(now_ms);
        }
        self.target_chars = total_chars;
        if !streaming || self.reduced_motion {
            self.revealed_chars = total_chars as f32;
            self.last_tick_ms = Some(now_ms);
            return text;
        }
        let dt_s = self
            .last_tick_ms
            .map_or(0.016, |prev| now_ms.saturating_sub(prev).min(100) as f32 / 1000.0);
        self.last_tick_ms = Some(now_ms);
        let backlog = (total_chars as f32 - self.revealed_chars).max(0.0);
        if backlog > 0.0 {
            let step = (Self::BASE_CHARS_PER_SEC + backlog * Self::CATCHUP_RATE) * dt_s;
            self.revealed_chars = (self.revealed_chars + step.max(1.0)).min(total_chars as f32);
        }
        let count = (self.revealed_chars.ceil() as usize).min(total_chars);
        if count >= total_chars {
            text
        } else {
            let end_byte = text
                .char_indices()
                .nth(count)
                .map_or(text.len(), |(idx, _)| idx);
            &text[..end_byte]
        }
    }

    /// Returns `true` while characters are catching up or a live stream is pulsing its caret.
    pub fn is_animating(&self) -> bool {
        if self.reduced_motion {
            return false;
        }
        self.streaming || (self.revealed_chars as usize) < self.target_chars
    }

    /// Smooth alpha (`0.28..=1.0`) for the streaming caret pulse.
    pub fn caret_alpha(&self, now_ms: u64) -> f32 {
        if self.reduced_motion {
            return 0.85;
        }
        let phase = (now_ms as f32 / 1000.0) * std::f32::consts::TAU * 1.1;
        0.28 + 0.72 * (0.5 + 0.5 * phase.cos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::{FontWeight, IconId, SceneBuilder};
    use vf_gpui::text::TypeMetrics;
    use vf_gpui::theme::Color;

    #[test]
    fn lerp_rect_reaches_destination() {
        let mid = lerp_rect(
            Rect::new(0.0, 0.0, 100.0, 100.0),
            Rect::new(100.0, 0.0, 200.0, 100.0),
            1.0,
        );
        assert_eq!(mid, Rect::new(100.0, 0.0, 200.0, 100.0));
    }

    #[test]
    fn keyed_presence_animator_lifecycle_gc_and_hits_inert() {
        let mut anim = KeyedPresenceAnimator::new(160, 100);
        anim.begin_frame();
        let p0 = anim.sync("row:1", true, 1_000);
        assert_eq!(p0, 0.0);
        anim.end_frame(1_000);
        assert!(anim.is_animating(1_000));
        assert!(anim.contains("row:1"));

        anim.begin_frame();
        let p1 = anim.sync("row:1", true, 1_160);
        assert!((p1 - 1.0).abs() < 1e-6);
        anim.end_frame(1_160);
        assert!(!anim.is_animating(1_160));

        // Begin exit
        anim.begin_frame();
        let p_exit = anim.sync("row:1", false, 1_200);
        assert!((p_exit - 1.0).abs() < 1e-6);
        anim.end_frame(1_200);
        assert!(anim.is_animating(1_250));
        assert!(anim.contains("row:1"));

        // After exit completes, end_frame GCs the key and is_animating returns false.
        anim.begin_frame();
        anim.end_frame(1_300);
        assert!(!anim.contains("row:1"));
        assert!(!anim.is_animating(1_300));

        // Mid-flight reversal preserves continuous progress without jumping to 0 or 1.
        anim.begin_frame();
        let _ = anim.sync("row:rev", true, 2_000);
        anim.end_frame(2_000);
        anim.begin_frame();
        let mid_enter = anim.sync("row:rev", true, 2_080);
        assert!(mid_enter > 0.5 && mid_enter < 1.0);
        let reverse_exit = anim.sync("row:rev", false, 2_080);
        assert!((reverse_exit - mid_enter).abs() < 1e-5);
        anim.end_frame(2_080);
        let mid_exit = anim.progress("row:rev", 2_130);
        assert!(mid_exit > 0.0 && mid_exit < mid_enter);
        anim.begin_frame();
        let reverse_enter = anim.sync("row:rev", true, 2_130);
        assert!((reverse_enter - mid_exit).abs() < 1e-5);
        anim.end_frame(2_130);

        // with_hits_inert suppresses HitRegion registration only within the closure.
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        scene.with_hits_inert(|scene| {
            hit(scene, Rect::new(10.0, 10.0, 40.0, 24.0), "test:inert", "");
            scene.tooltip("test:inert", "Should not register", None);
        });
        assert_eq!(scene.hit_count(), 0);
        hit(&mut scene, Rect::new(10.0, 10.0, 40.0, 24.0), "test:live", "");
        assert_eq!(scene.hit_count(), 1);
        let frame = scene.finish();
        assert!(!frame.tooltips.contains_key("test:inert"));
    }

    #[test]
    fn all_icon_ids_match_boot_js_icons_map() {
        let boot_js = include_str!("../../../boot.js");
        let Some(start) = boot_js.find("const ICON_PATHS = {") else {
            panic!("ICON_PATHS not found in web/boot.js");
        };
        let rest = &boot_js[start..];
        let Some(end) = rest.find("};") else {
            panic!("ICON_PATHS closing brace not found in web/boot.js");
        };
        let block = &rest[..end];
        let js_keys: std::collections::BTreeSet<&str> = block
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                let (key, _) = trimmed.split_once(':')?;
                if key.starts_with("const ") {
                    None
                } else {
                    Some(key.trim())
                }
            })
            .collect();

        for &id in IconId::ALL {
            let name = id.as_str();
            assert_eq!(
                serde_json::to_value(id)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned)),
                Some(name.to_owned())
            );
            assert!(
                js_keys.contains(name),
                "IconId::{id:?} ({name}) missing from web/boot.js ICON_PATHS"
            );
        }
    }

    #[test]
    fn chrome_copy_whitelist_allows_valid_labels_and_filters_fixture_data() {
        let mut scene = SceneBuilder::new(400.0, 200.0, 1.0);
        let tm = TypeMetrics {
            size: 11.0,
            line_height: 16.0,
            mono: false,
        };
        let mono_tm = TypeMetrics {
            size: 11.0,
            line_height: 16.0,
            mono: true,
        };
        label(&mut scene, 10.0, 10.0, "Send", Color::rgb(255, 255, 255), tm, FontWeight::Regular, 100.0);
        label(&mut scene, 10.0, 30.0, "model-alpha.gguf", Color::rgb(255, 255, 255), tm, FontWeight::Regular, 200.0);
        label(&mut scene, 10.0, 50.0, "42%", Color::rgb(255, 255, 255), tm, FontWeight::Regular, 50.0);
        label(&mut scene, 10.0, 70.0, "src/main.rs", Color::rgb(255, 255, 255), mono_tm, FontWeight::Regular, 100.0);
        let frame = scene.finish();
        assert_chrome_copy_whitelist(&frame, None, &["model-alpha.gguf"], &["Send"]);
    }

    #[test]
    #[should_panic(expected = "Slop helper explanation")]
    fn chrome_copy_whitelist_rejects_unregistered_text() {
        let mut scene = SceneBuilder::new(400.0, 200.0, 1.0);
        let tm = TypeMetrics {
            size: 11.0,
            line_height: 16.0,
            mono: false,
        };
        label(
            &mut scene,
            10.0,
            10.0,
            "Slop helper explanation",
            Color::rgb(255, 255, 255),
            tm,
            FontWeight::Regular,
            200.0,
        );
        let frame = scene.finish();
        assert_chrome_copy_whitelist(&frame, None, &[], &["Send"]);
    }
}
