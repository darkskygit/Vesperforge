//! The attachment row of the Command Deck tray: 48 px thumbnails that appear the moment a file
//! is pasted, carry their upload on their lower edge and say with color and shape when they fail
//! or the model cannot read them.

use std::collections::BTreeMap;

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::app::VfWebApp;
use crate::composer::{AttachmentUploadState, DraftAttachment};
use crate::lightbox::ViewerItem;
use crate::tokens::{M_EXIT, Palette2026, R_CHIP, RectExt, TypeRole};
use crate::ui::{KeyedPresenceAnimator, block_hits, hit, hit_with_tooltip};

pub const TRAY_ATTACH_H: f32 = 56.0;
pub const THUMB: f32 = 48.0;
const GAP: f32 = 6.0;
const INSET_X: f32 = 15.0;
const TOP: f32 = 8.0;
/// Thumbnails enter over 140 ms and leave over `M_EXIT`.
const THUMB_ENTER_MS: u64 = 140;
/// The items right of a removed one close the gap over 120 ms once it has faded.
const SHIFT_MS: u64 = 120;

#[derive(Clone, Copy, Debug)]
struct Shift {
    from: f32,
    to: f32,
    start_ms: u64,
}

impl Shift {
    fn at(self, now_ms: u64) -> f32 {
        if now_ms <= self.start_ms {
            return self.from;
        }
        let t = ((now_ms - self.start_ms) as f32 / SHIFT_MS as f32).clamp(0.0, 1.0);
        let e = 1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t);
        self.from + (self.to - self.from) * e
    }

    fn done(self, now_ms: u64) -> bool {
        now_ms >= self.start_ms + SHIFT_MS
    }
}

/// Motion and scroll state of the attachment row.
#[derive(Debug)]
pub struct TrayAttachmentsState {
    presence: KeyedPresenceAnimator,
    /// Removed attachments still fading, with the slot they faded in.
    ghosts: BTreeMap<String, (DraftAttachment, f32)>,
    shifts: BTreeMap<String, Shift>,
    slots: BTreeMap<String, f32>,
    pub scroll_x: f32,
    pub(crate) max_scroll: f32,
    /// The items of the last frame, so a removed one can fade where it was.
    last: Vec<DraftAttachment>,
    reduced_motion: bool,
}

impl Default for TrayAttachmentsState {
    fn default() -> Self {
        Self {
            presence: KeyedPresenceAnimator::new(THUMB_ENTER_MS, M_EXIT),
            ghosts: BTreeMap::new(),
            shifts: BTreeMap::new(),
            slots: BTreeMap::new(),
            scroll_x: 0.0,
            max_scroll: 0.0,
            last: Vec::new(),
            reduced_motion: false,
        }
    }
}

impl TrayAttachmentsState {
    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
        self.presence.set_reduced_motion(reduced);
    }

    pub fn scroll_by(&mut self, dx: f32) {
        self.scroll_x = (self.scroll_x + dx).clamp(0.0, self.max_scroll);
    }

    pub fn is_animating(&self, now_ms: u64) -> bool {
        self.presence.is_animating(now_ms)
            || (!self.reduced_motion && self.shifts.values().any(|s| !s.done(now_ms)))
    }

    /// Lays out `items` for this frame. Returns each drawn item with its x offset in the row
    /// and its presence, ghosts included.
    fn layout(&mut self, items: &[DraftAttachment], now_ms: u64) -> Vec<(DraftAttachment, f32, f32)> {
        self.presence.begin_frame();
        let removed: Vec<String> = self
            .slots
            .keys()
            .filter(|id| !items.iter().any(|a| &a.id == *id))
            .cloned()
            .collect();
        for (i, a) in items.iter().enumerate() {
            let to = i as f32 * (THUMB + GAP);
            let cur = self.shifts.get(&a.id).map_or_else(|| self.slots.get(&a.id).copied().unwrap_or(to), |s| s.at(now_ms));
            if self.slots.get(&a.id).is_some_and(|&prev| (prev - to).abs() > 0.01) {
                let start_ms = if removed.is_empty() { now_ms } else { now_ms + M_EXIT };
                self.shifts.insert(a.id.clone(), Shift { from: cur, to, start_ms });
            }
            self.slots.insert(a.id.clone(), to);
        }
        let mut out = Vec::new();
        for id in removed {
            if let Some(x) = self.slots.remove(&id) {
                self.shifts.remove(&id);
                if let Some(last) = self.ghost_source(&id) {
                    self.ghosts.insert(id, (last, x));
                }
            }
        }
        if self.reduced_motion {
            self.shifts.clear();
        }
        self.shifts.retain(|_, s| !s.done(now_ms));
        for a in items {
            let p = self.presence.sync(&a.id, true, now_ms);
            let x = self.shifts.get(&a.id).map_or_else(|| self.slots.get(&a.id).copied().unwrap_or(0.0), |s| s.at(now_ms));
            out.push((a.clone(), x, p));
        }
        let mut gone = Vec::new();
        for (id, (a, x)) in &self.ghosts {
            let p = self.presence.sync(id, false, now_ms);
            if p <= 0.0 {
                gone.push(id.clone());
            } else {
                out.push((a.clone(), *x, p));
            }
        }
        for id in gone {
            self.ghosts.remove(&id);
        }
        self.presence.end_frame(now_ms);
        self.last = items.to_vec();
        out
    }

    fn ghost_source(&self, id: &str) -> Option<DraftAttachment> {
        self.last.iter().find(|a| a.id == id).cloned()
    }
}

/// Measures the desired height of the Command Deck attachments tray slot.
pub fn measure_height(app: &VfWebApp) -> f32 {
    let has_items = !draft_items(app).is_empty() || !app.tray_attachments.borrow().ghosts.is_empty();
    if has_items { TRAY_ATTACH_H } else { 0.0 }
}

fn draft_items(app: &VfWebApp) -> Vec<DraftAttachment> {
    #[cfg(feature = "visual-fixture")]
    if let Some(items) = &app.demo.draft_attachments {
        return items.clone();
    }
    let (Some(session), Some(branch)) = (app.state.session.as_ref(), app.state.active_branch_id()) else {
        return Vec::new();
    };
    app.composer.draft_for(&session.uid, branch).attachments
}

/// The handle a thumbnail draws: the content hash once uploaded, else the local preview.
pub fn image_handle(a: &DraftAttachment) -> Option<&str> {
    if !a.mime.starts_with("image/") {
        return None;
    }
    match &a.state {
        AttachmentUploadState::Ready { recipe_hash } if recipe_hash.len() == 64 => Some(recipe_hash),
        _ => a.preview.as_deref(),
    }
}

/// The viewer items of the draft's images, in order.
pub fn viewer_items(items: &[DraftAttachment]) -> Vec<(String, ViewerItem)> {
    items
        .iter()
        .filter_map(|a| {
            Some((
                a.id.clone(),
                ViewerItem {
                    hash: image_handle(a)?.to_owned(),
                    name: a.name.clone(),
                    size: a.size,
                    byte_len: a.byte_len,
                },
            ))
        })
        .collect()
}

/// Advances thumbnail presence and shift state before the tray slot opens its first pixel,
/// keeping thumbnail entrance in lockstep with the tray height tween.
pub fn sync(app: &VfWebApp, now_ms: u64) {
    let items = draft_items(app);
    let _ = app.tray_attachments.borrow_mut().layout(&items, now_ms);
}

/// Renders the Command Deck attachments tray slot inside `slot_rect`.
pub fn render(
    app: &VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    slot_rect: Rect,
    now_ms: u64,
) {
    let items = draft_items(app);
    let unreadable = crate::bridge::draft_blocked_by_modality(&app.state, &items);
    let mut tray = app.tray_attachments.borrow_mut();
    let drawn = tray.layout(&items, now_ms);
    let row_w = items.len() as f32 * (THUMB + GAP) - GAP;
    let view_w = (slot_rect.w - INSET_X * 2.0).max(0.0);
    // The last thumbnail's corner badge sticks out 4 px, so the row scrolls that far further.
    tray.max_scroll = (row_w + 4.0 - view_w).max(0.0);
    tray.scroll_x = tray.scroll_x.clamp(0.0, tray.max_scroll);
    let scroll_x = tray.scroll_x;
    drop(tray);

    // The row scrolls inside the input's own 15 px margins. The top keeps 4 px for the badges.
    let clip = Rect::new(slot_rect.x + INSET_X, slot_rect.y + TOP - 4.0, view_w, slot_rect.h - TOP + 4.0);
    scene.push_clip(clip);
    // The row scrolls sideways under a wheel or a trackpad. The region is not a control.
    block_hits(scene, clip, "tray:attachments");
    let y = slot_rect.y + TOP;
    for (a, x, p) in drawn {
        let r = Rect::new(slot_rect.x + INSET_X + x - scroll_x, y, THUMB, THUMB);
        if r.right() < clip.x || r.x > clip.right() {
            continue;
        }
        let ghost = !items.iter().any(|i| i.id == a.id);
        let layered = p < 0.999;
        if layered {
            let scale = 0.92 + 0.08 * p;
            scene.push_layer(p, scale, (r.x + r.w * 0.5, r.y + r.h * 0.5), (0.0, 0.0));
        }
        draw_thumb(scene, pal, measurer, &a, r, unreadable && a.mime.starts_with("image/"), !ghost, now_ms);
        if layered {
            scene.pop_layer();
        }
    }
    scene.pop_clip();
}

#[allow(clippy::too_many_arguments)]
fn draw_thumb(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    a: &DraftAttachment,
    r: Rect,
    unreadable: bool,
    live: bool,
    now_ms: u64,
) {
    let _ = now_ms;
    let uploading = matches!(a.state, AttachmentUploadState::Uploading { .. });
    let failed = matches!(a.state, AttachmentUploadState::Failed { .. });
    let alpha = if unreadable {
        0.6
    } else if uploading {
        0.5
    } else {
        1.0
    };
    let dim = alpha < 0.999;
    if dim {
        scene.push_layer(alpha, 1.0, (r.x, r.y), (0.0, 0.0));
    }
    match image_handle(a) {
        Some(handle) => {
            scene.fill_rect(r, pal.well, R_CHIP);
            scene.image_cover(handle, r, R_CHIP);
        }
        None => {
            scene.fill_rect(r, pal.well, R_CHIP);
            scene.icon(IconId::File, Rect::new(r.x + 16.0, r.y + 9.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            let ext = a
                .name
                .rsplit_once('.')
                .map(|(_, e)| e.to_ascii_lowercase())
                .filter(|e| !e.is_empty() && e.len() <= 5)
                .unwrap_or_default();
            if !ext.is_empty() {
                let tm = TypeRole::mono_meta();
                let w = measurer.measure_width(&ext, tm.size, true);
                scene.text(r.x + (r.w - w) * 0.5, r.y + 28.0, &ext, pal.fg2, tm.size, tm.line_height, true, FontWeight::Regular, false, None);
            }
        }
    }
    if dim {
        scene.pop_layer();
    }
    if failed {
        scene.fill_rect(r, pal.red_bg, R_CHIP);
        scene.stroke_rect(r, pal.red_line, 1.0, R_CHIP, false);
        // A disc under the retry mark keeps it readable on any picture.
        scene.fill_rect(Rect::new(r.x + 12.0, r.y + 12.0, 24.0, 24.0), pal.raised, 12.0);
        scene.icon(IconId::Retry, Rect::new(r.x + 16.0, r.y + 16.0, 16.0, 16.0), pal.red, ICON_STROKE);
    } else {
        scene.stroke_rect(r, pal.line, 1.0, R_CHIP, false);
    }
    if let AttachmentUploadState::Uploading { progress_pct } = a.state {
        // Direct value, no easing: it repaints only when a progress event arrives.
        let track = r.w - 8.0;
        let w = track * f32::from(progress_pct.min(100)) / 100.0;
        if w > 0.0 {
            scene.fill_rect(Rect::new(r.x + 4.0, r.bottom() - 4.0 - 2.0, w, 2.0), pal.accent, 1.0);
        }
    }
    if unreadable {
        scene.icon(IconId::Warning, Rect::new(r.right() - 14.0, r.bottom() - 14.0, 12.0, 12.0), pal.amber, ICON_STROKE);
    }
    if !live {
        return;
    }
    let thumb_id = format!("viewer:open_draft:{}", a.id);
    let remove_id = format!("composer:remove_attachment:{}", a.id);
    let badge = Rect::new(r.right() - 12.0, r.y - 4.0, 16.0, 16.0);
    let hovered = scene.motion(&thumb_id).hover.max(scene.motion(&remove_id).hover)
        .max(scene.motion(&format!("composer:retry_attachment:{}", a.id)).hover);
    if failed {
        scene.mark_hit_styled(&format!("composer:retry_attachment:{}", a.id));
        hit_with_tooltip(scene, r, "composer:retry_attachment", a.id.clone(), crate::lightbox::tooltip_caption(measurer, &viewer_item(a)), None);
    } else {
        scene.mark_hit_styled(&thumb_id);
        hit_with_tooltip(scene, r, "viewer:open_draft", a.id.clone(), crate::lightbox::tooltip_caption(measurer, &viewer_item(a)), None);
    }
    if hovered > 0.0 {
        scene.fill_rect(badge, pal.raised, 8.0);
        scene.stroke_rect(badge, pal.line2, 1.0, 8.0, false);
        scene.icon(IconId::X, Rect::new(badge.x + 3.0, badge.y + 3.0, 10.0, 10.0), pal.fg2, ICON_STROKE);
        scene.mark_hit_styled(&remove_id);
        hit(scene, badge, "composer:remove_attachment", a.id.clone());
    }
}

fn viewer_item(a: &DraftAttachment) -> ViewerItem {
    ViewerItem {
        hash: image_handle(a).unwrap_or_default().to_owned(),
        name: a.name.clone(),
        size: a.size,
        byte_len: a.byte_len,
    }
}
