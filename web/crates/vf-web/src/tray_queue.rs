use std::collections::BTreeMap;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::app::VfWebApp;
use crate::composer::{BranchDraft, can_queue};
use crate::tokens::{M_ENTER, M_EXIT, Palette2026, R_CHIP, RectExt, TypeRole, truncate_end};
use crate::ui::{ButtonHit, ButtonKind, ButtonStyle, icon_button};

/// Height of one queue row.
pub const ROW_H: f32 = 26.0;
/// Height of the `+N` row that stands for the rows a folded queue hides.
pub const MORE_ROW_H: f32 = 22.0;
/// Space above the first row.
pub const TOP_PAD: f32 = 6.0;
/// Inset of the rows from the deck edges.
pub const SIDE_INSET: f32 = 9.0;
/// Rows a folded queue shows on a wide and on a narrow screen.
pub const FOLDED_ROWS: usize = 3;
pub const FOLDED_ROWS_NARROW: usize = 2;
/// Rows an unfolded queue shows before it scrolls, on a wide and on a narrow screen.
pub const OPEN_ROWS: usize = 6;
pub const OPEN_ROWS_NARROW: usize = 4;
/// How long a row the run picked up or that was sent takes to fade out.
pub const PICKUP_FADE_MS: u64 = 240;
/// Delay between a row fading out and its prompt fading in on the stream.
pub const RELAY_DELAY_MS: u64 = 80;
/// Rise of a new row while it fades in.
const ENTER_RISE: f32 = 8.0;
/// Width of the action slot: three 22 px keys with 2 px gaps and a 2 px inset.
const SLOT_W: f32 = 3.0 * 22.0 + 2.0 * 2.0 + 2.0;

/// What a row stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueRowKind {
    /// A steer the kernel has not picked up yet.
    Sent,
    /// A follow-up that waits for the run to end.
    Queued,
    /// A follow-up held after the run failed or stopped.
    Paused,
}

/// One row of the queue tray.
#[derive(Clone, Debug, PartialEq)]
pub struct QueueRow {
    /// Stable across frames: `sent:` and the op id, or `queued:` and the queue id.
    pub key: String,
    /// The queue id the row actions name. Empty for a sent steer.
    pub id: String,
    pub kind: QueueRowKind,
    /// First line of the message.
    pub text: String,
    pub images: usize,
    pub editing: bool,
    pub plugin_run: bool,
}

#[derive(Clone, Debug)]
struct Ghost {
    row: QueueRow,
    index: usize,
    closed_at: u64,
    exit_ms: u64,
}

/// Rows of the queue tray and their enter and exit motion. Kept by the app across frames.
#[derive(Clone, Debug, Default)]
pub struct QueueTrayState {
    rows: Vec<QueueRow>,
    ghosts: Vec<Ghost>,
    entered_at: BTreeMap<String, u64>,
    /// Keys removed by the reader, which leave with the shorter exit.
    deleted: Vec<String>,
    /// Whether the reader unfolded a long queue.
    pub expanded: bool,
    /// The row a click or tap focused. It shows its keys like a row under the pointer.
    pub focused: Option<String>,
    pub scroll_y: f32,
    /// Where the tray was drawn last frame, for wheel routing.
    pub rect: Option<Rect>,
    /// Steers and follow-ups that left the tray to be sent, with when they left.
    relayed: Vec<(String, u64)>,
    narrow: bool,
    running: bool,
    reduced_motion: bool,
    seeded: bool,
}

/// Builds the rows of `draft`: steers waiting to be picked up first, then the queue.
pub fn rows_for(draft: &BranchDraft) -> Vec<QueueRow> {
    let first_line = |text: &str| text.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_owned();
    let sent = draft.sent_steers.iter().map(|s| QueueRow {
        key: format!("sent:{}", s.op_id),
        id: String::new(),
        kind: QueueRowKind::Sent,
        text: first_line(&s.text),
        images: 0,
        editing: false,
        plugin_run: false,
    });
    let queued = draft.queued.iter().map(|q| QueueRow {
        key: format!("queued:{}", q.id),
        id: q.id.clone(),
        kind: if draft.queue_paused {
            QueueRowKind::Paused
        } else {
            QueueRowKind::Queued
        },
        text: first_line(&q.text),
        images: q.attachments.len(),
        editing: draft.editing_queue_id.as_deref() == Some(q.id.as_str()),
        plugin_run: q.plugin_run.is_some(),
    });
    sent.chain(queued).collect()
}

impl QueueTrayState {
    /// Marks the row of queue item `id` as removed by the reader.
    pub fn note_deleted(&mut self, id: &str) {
        self.deleted.push(format!("queued:{id}"));
    }

    /// When text matching `body` left the tray to be sent, within the last few seconds. The
    /// stream fades in the prompt that matches it.
    pub fn take_relayed(&mut self, body: &str, now_ms: u64) -> Option<u64> {
        self.relayed.retain(|(_, at)| now_ms.saturating_sub(*at) < 10_000);
        let body = body.trim();
        let pos = self.relayed.iter().position(|(t, _)| t.trim() == body)?;
        Some(self.relayed.remove(pos).1)
    }

    /// Records text that leaves the tray to be sent.
    pub fn note_relayed(&mut self, text: &str, now_ms: u64) {
        self.relayed.push((text.to_owned(), now_ms));
    }

    /// Updates the rows from the draft and starts the motion of rows that came or went.
    pub fn sync(&mut self, rows: Vec<QueueRow>, running: bool, narrow: bool, reduced_motion: bool, now_ms: u64) {
        self.running = running;
        self.narrow = narrow;
        self.reduced_motion = reduced_motion;
        for (index, old) in self.rows.iter().enumerate() {
            if rows.iter().any(|r| r.key == old.key) {
                continue;
            }
            let deleted = self.deleted.iter().any(|k| *k == old.key);
            let exit_ms = if reduced_motion {
                0
            } else if deleted {
                M_EXIT
            } else {
                PICKUP_FADE_MS
            };
            if exit_ms > 0 {
                self.ghosts.push(Ghost {
                    row: old.clone(),
                    index,
                    closed_at: now_ms,
                    exit_ms,
                });
            }
        }
        self.deleted.clear();
        for row in &rows {
            if !self.entered_at.contains_key(&row.key) {
                // Rows present when the tray first syncs are already in place.
                let at = if self.seeded { now_ms } else { 0 };
                self.entered_at.insert(row.key.clone(), at);
            }
        }
        self.seeded = true;
        self.entered_at.retain(|k, _| rows.iter().any(|r| r.key == *k));
        self.ghosts
            .retain(|g| now_ms < g.closed_at.saturating_add(g.exit_ms) && !rows.iter().any(|r| r.key == g.row.key));
        if self.focused.as_ref().is_some_and(|k| !rows.iter().any(|r| r.key == *k)) {
            self.focused = None;
        }
        self.rows = rows;
        if self.slots() <= self.folded_limit() {
            self.expanded = false;
            self.scroll_y = 0.0;
        }
        self.scroll_y = self.scroll_y.clamp(0.0, self.max_scroll());
    }

    fn folded_limit(&self) -> usize {
        if self.narrow { FOLDED_ROWS_NARROW } else { FOLDED_ROWS }
    }

    /// Row slots in use: live rows and rows still fading out.
    fn slots(&self) -> usize {
        self.rows.len() + self.ghosts.len()
    }

    /// Visible row slots and the count a `+N` row stands for.
    fn layout(&self) -> (usize, usize) {
        let slots = self.slots();
        let limit = self.folded_limit();
        if slots == 0 {
            (0, 0)
        } else if self.expanded {
            (slots.min(if self.narrow { OPEN_ROWS_NARROW } else { OPEN_ROWS }), 0)
        } else if slots > limit {
            let shown = limit.saturating_sub(1).max(1);
            (shown, slots - shown)
        } else {
            (slots, 0)
        }
    }

    fn max_scroll(&self) -> f32 {
        if !self.expanded {
            return 0.0;
        }
        let (shown, _) = self.layout();
        (self.slots() as f32 - shown as f32).max(0.0) * ROW_H
    }

    /// Scrolls an unfolded queue.
    pub fn scroll_by(&mut self, dy: f32) {
        self.scroll_y = (self.scroll_y + dy).clamp(0.0, self.max_scroll());
    }

    /// The height the tray slot wants. Zero when there is nothing to show.
    pub fn target_height(&self) -> f32 {
        let (shown, more) = self.layout();
        if shown == 0 {
            return 0.0;
        }
        // A folded queue ends in its `+N` row, an unfolded one in the row that folds it again.
        let last = if more > 0 || self.expanded { MORE_ROW_H } else { 0.0 };
        TOP_PAD + shown as f32 * ROW_H + last
    }

    pub fn is_animating(&self, now_ms: u64) -> bool {
        if self.reduced_motion {
            return false;
        }
        self.ghosts
            .iter()
            .any(|g| now_ms < g.closed_at.saturating_add(g.exit_ms))
            || self
                .entered_at
                .values()
                .any(|&at| at > 0 && now_ms < at.saturating_add(M_ENTER))
    }

    fn enter_progress(&self, key: &str, now_ms: u64) -> f32 {
        match self.entered_at.get(key) {
            Some(&at) if at > 0 && !self.reduced_motion => {
                let t = (now_ms.saturating_sub(at) as f32 / M_ENTER as f32).clamp(0.0, 1.0);
                1.0 - (1.0 - t).powi(3)
            }
            _ => 1.0,
        }
    }

    /// Live rows and ghosts in slot order. Ghosts keep the index they had. In a folded queue the
    /// row open for editing takes the last visible slot when it would fall into `+N`.
    fn ordered(&self) -> Vec<(&QueueRow, Option<&Ghost>)> {
        let mut out: Vec<(&QueueRow, Option<&Ghost>)> = self.rows.iter().map(|r| (r, None)).collect();
        let mut ghosts: Vec<&Ghost> = self.ghosts.iter().collect();
        ghosts.sort_by_key(|g| g.index);
        for g in ghosts {
            let at = g.index.min(out.len());
            out.insert(at, (&g.row, Some(g)));
        }
        let (shown, more) = self.layout();
        if more > 0
            && shown > 0
            && let Some(pos) = out.iter().position(|(r, g)| r.editing && g.is_none())
            && pos >= shown
        {
            out.swap(pos, shown - 1);
        }
        out
    }

    pub fn rows(&self) -> &[QueueRow] {
        &self.rows
    }
}

/// Recomputes the rows from the active draft. Called once per frame before the tray measures.
pub fn sync(app: &mut VfWebApp, running: bool, narrow: bool) {
    let session_uid = app.state.session.as_ref().map_or("", |s| s.uid.as_str()).to_owned();
    let branch_id = app.state.active_branch_id().unwrap_or("main").to_owned();
    let rows = if app.team.is_some() {
        Vec::new()
    } else {
        rows_for(&app.composer.draft_for(&session_uid, &branch_id))
    };
    let (reduced, now) = (app.reduced_motion, app.now_ms);
    app.queue_tray.sync(rows, running, narrow, reduced, now);
}

/// Measures the desired height of the Command Deck queue tray slot.
pub fn measure_height(app: &VfWebApp) -> f32 {
    app.queue_tray.target_height()
}

/// The queue row under the pointer, from the hit the pointer is over.
fn hovered_key(app: &VfWebApp) -> Option<String> {
    let id = app.hovered_hit_id.as_deref()?;
    if let Some(key) = id.strip_prefix("queue:row:") {
        return Some(key.to_owned());
    }
    for action in ["composer:queue_steer:", "composer:queue_send_now:", "composer:queue_edit:", "composer:queue_delete:"] {
        if let Some(qid) = id.strip_prefix(action) {
            return Some(format!("queued:{qid}"));
        }
    }
    None
}

/// Renders the Command Deck queue tray slot inside `slot_rect`.
pub fn render(
    app: &VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    slot_rect: Rect,
    now_ms: u64,
) {
    let tray = &app.queue_tray;
    let (shown, more) = tray.layout();
    if shown == 0 {
        return;
    }
    let hovered = hovered_key(app).or_else(|| tray.focused.clone());
    let branch_id = app.state.active_branch_id().unwrap_or("main");
    let steerable = tray.running && can_queue(&app.state, branch_id) && !app.state.run_is_summary(branch_id);
    let x = slot_rect.x + SIDE_INSET;
    let w = (slot_rect.w - 2.0 * SIDE_INSET).max(80.0);
    let rows_top = slot_rect.y + TOP_PAD;
    let rows_rect = Rect::new(x, rows_top, w, shown as f32 * ROW_H);
    scene.push_clip(Rect::new(slot_rect.x, rows_top, slot_rect.w, rows_rect.h.min(slot_rect.h - TOP_PAD).max(0.0)));
    for (i, (row, ghost)) in tray.ordered().into_iter().enumerate() {
        let y = rows_top + i as f32 * ROW_H - tray.scroll_y;
        if y + ROW_H < rows_top || y > rows_rect.bottom() {
            continue;
        }
        let rect = Rect::new(x, y, w, ROW_H);
        match ghost {
            Some(g) => {
                let t = (now_ms.saturating_sub(g.closed_at) as f32 / g.exit_ms.max(1) as f32).clamp(0.0, 1.0);
                let alpha = 1.0 - t * t * (3.0 - 2.0 * t);
                scene.push_layer(alpha, 1.0, (rect.x, rect.y), (0.0, 0.0));
                scene.with_hits_inert(|scene| draw_row(scene, pal, measurer, row, rect, false, steerable));
                scene.pop_layer();
            }
            None => {
                let p = tray.enter_progress(&row.key, now_ms);
                let layered = p < 0.999;
                if layered {
                    scene.push_layer(p, 1.0, (rect.x, rect.y), (0.0, ENTER_RISE * (1.0 - p)));
                }
                let show_slot = hovered.as_deref() == Some(row.key.as_str()) || row.editing;
                draw_row(scene, pal, measurer, row, rect, show_slot, steerable);
                if layered {
                    scene.pop_layer();
                }
            }
        }
    }
    scene.pop_clip();
    if more > 0 || tray.expanded {
        let r = Rect::new(x, rows_rect.bottom(), w, MORE_ROW_H);
        let id = if tray.expanded { "composer:queue_collapse" } else { "composer:queue_expand" };
        let motion = scene.motion(id);
        if motion.hover > 0.0 {
            scene.fill_rect(r, pal.hover.faded(motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(id);
        let meta = TypeRole::Meta.metrics();
        let cy = r.y + MORE_ROW_H * 0.5;
        let icon = if tray.expanded { IconId::ArrowUp } else { IconId::ChevDown };
        scene.icon(icon, Rect::new(r.x + 8.0, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        if more > 0 {
            let label = format!("+{more}");
            scene.text(r.x + 28.0, cy - meta.line_height * 0.5, &label, pal.fg3, meta.size, meta.line_height, false, FontWeight::Regular, false, None);
        }
        scene.push_hit(HitRegion {
            id: id.to_owned(),
            rect: r,
            cursor: CursorKind::Pointer,
            action: id.to_owned(),
            payload: String::new(),
        });
    }
}

fn draw_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    row: &QueueRow,
    rect: Rect,
    show_slot: bool,
    steerable: bool,
) {
    let ui = TypeRole::Ui.metrics();
    let meta = TypeRole::Meta.metrics();
    let cy = rect.y + ROW_H * 0.5;
    let row_id = format!("queue:row:{}", row.key);
    let motion = scene.motion(&row_id);
    if row.editing {
        scene.fill_rect(rect, pal.sel, R_CHIP);
    } else if motion.hover > 0.0 && row.kind != QueueRowKind::Sent {
        scene.fill_rect(rect, pal.hover.faded(motion.hover), R_CHIP);
    }
    scene.mark_hit_styled(&row_id);
    scene.push_hit(HitRegion {
        id: row_id,
        rect,
        cursor: CursorKind::Default,
        action: "queue:focus".to_owned(),
        payload: row.key.clone(),
    });
    let (icon, icon_col) = match row.kind {
        QueueRowKind::Sent => (IconId::Check, pal.fg3),
        QueueRowKind::Queued => (IconId::Clock, pal.fg3),
        QueueRowKind::Paused => (IconId::Pause, pal.amber),
    };
    scene.icon(icon, Rect::new(rect.x + 6.0, cy - 8.0, 16.0, 16.0), icon_col, ICON_STROKE);
    let text_x = rect.x + 28.0;
    // The action slot keeps its width when hidden, so the text never reflows on hover.
    let slot_left = rect.right() - SLOT_W;
    let img_w = if row.images > 0 {
        let n = row.images.to_string();
        6.0 + 12.0 + 3.0 + measurer.measure_width(&n, meta.size, false, FontWeight::Regular)
    } else {
        0.0
    };
    let text_max = (slot_left - 6.0 - text_x - img_w).max(0.0);
    let text_col = if row.kind == QueueRowKind::Sent { pal.fg2 } else { pal.fg1 };
    let shown = truncate_end(measurer, &row.text, ui.size, false, FontWeight::Regular, text_max);
    let shown_w = measurer.measure_width(&shown, ui.size, false, FontWeight::Regular);
    scene.text(text_x, cy - ui.line_height * 0.5, &shown, text_col, ui.size, ui.line_height, false, FontWeight::Regular, false, None);
    if row.images > 0 {
        let ix = text_x + shown_w + 6.0;
        scene.icon(IconId::Image, Rect::new(ix, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        let n = row.images.to_string();
        scene.text(ix + 15.0, cy - meta.line_height * 0.5, &n, pal.fg3, meta.size, meta.line_height, false, FontWeight::Regular, false, None);
    }
    if row.kind == QueueRowKind::Sent || !show_slot {
        return;
    }
    let first = if row.kind == QueueRowKind::Paused || !steerable || row.plugin_run {
        ("composer:queue_send_now", "Send now")
    } else {
        ("composer:queue_steer", "Steer now")
    };
    let keys = [
        (IconId::ArrowUp, first.0, first.1),
        (IconId::Pencil, "composer:queue_edit", "Edit"),
        (IconId::X, "composer:queue_delete", "Delete"),
    ];
    let mut kx = slot_left;
    for (icon, action, label) in keys {
        if row.plugin_run && (action == "composer:queue_edit" || steerable && action == "composer:queue_send_now") {
            kx += 22.0;
            continue;
        }
        let key = Rect::new(kx, cy - 11.0, 22.0, 22.0);
        icon_button(scene, pal, key, ButtonStyle { tinted: true, ..ButtonKind::Ghost.style().compact() },
            icon, ButtonHit::new(action, &row.id), (label, None));
        kx += 24.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composer::{QueuedMessage, SentSteerItem};

    fn draft(queued: usize, sent: usize, paused: bool) -> BranchDraft {
        BranchDraft {
            queued: (0..queued)
                .map(|i| QueuedMessage {
                    id: format!("q-{i}"),
                    text: format!("follow up {i}\nsecond line"),
                    attachments: Vec::new(),
                    plugin_run: None,
                })
                .collect(),
            sent_steers: (0..sent)
                .map(|i| SentSteerItem {
                    op_id: format!("op-{i}"),
                    text: format!("steer {i}"),
                    confirmed: true,
                })
                .collect(),
            queue_paused: paused,
            ..BranchDraft::default()
        }
    }

    #[test]
    fn queue_tray_height_follows_folded_and_open_row_limits() {
        // (queued, narrow, expanded, height)
        let cases = [
            (0, false, false, 0.0),
            (1, false, false, TOP_PAD + ROW_H),
            (3, false, false, TOP_PAD + 3.0 * ROW_H),
            (4, false, false, TOP_PAD + 2.0 * ROW_H + MORE_ROW_H),
            (3, true, false, TOP_PAD + ROW_H + MORE_ROW_H),
            (20, false, true, TOP_PAD + 6.0 * ROW_H + MORE_ROW_H),
            (5, false, true, TOP_PAD + 5.0 * ROW_H + MORE_ROW_H),
            (9, true, true, TOP_PAD + 4.0 * ROW_H + MORE_ROW_H),
        ];
        for (n, narrow, expanded, want) in cases {
            let mut tray = QueueTrayState::default();
            tray.sync(rows_for(&draft(n, 0, false)), true, narrow, true, 0);
            tray.expanded = expanded;
            tray.sync(rows_for(&draft(n, 0, false)), true, narrow, true, 0);
            assert_eq!(tray.target_height(), want, "{n} rows narrow={narrow} expanded={expanded}");
        }
    }

    #[test]
    fn rows_show_first_line_sent_steers_first_and_paused_state() {
        let rows = rows_for(&draft(2, 1, true));
        let kinds: Vec<QueueRowKind> = rows.iter().map(|r| r.kind).collect();
        assert_eq!(kinds, [QueueRowKind::Sent, QueueRowKind::Paused, QueueRowKind::Paused]);
        assert_eq!(rows[1].text, "follow up 0");
    }

    #[test]
    fn picked_up_rows_fade_out_and_the_tray_settles_without_frames() {
        let mut tray = QueueTrayState::default();
        tray.sync(rows_for(&draft(1, 1, false)), true, false, false, 1_000);
        assert!(!tray.is_animating(1_000), "rows present at the first sync do not animate");
        tray.sync(rows_for(&draft(1, 0, false)), true, false, false, 1_100);
        assert!(tray.is_animating(1_200));
        assert_eq!(tray.target_height(), TOP_PAD + 2.0 * ROW_H, "a fading row keeps its slot");
        tray.sync(rows_for(&draft(1, 0, false)), true, false, false, 1_100 + PICKUP_FADE_MS);
        assert!(!tray.is_animating(1_100 + PICKUP_FADE_MS));
        assert_eq!(tray.target_height(), TOP_PAD + ROW_H);
        tray.sync(rows_for(&draft(2, 0, false)), true, false, false, 2_000);
        assert!(tray.is_animating(2_000 + M_ENTER - 1));
        assert!(!tray.is_animating(2_000 + M_ENTER));
    }

    #[test]
    fn deleted_rows_leave_with_the_short_exit() {
        let mut tray = QueueTrayState::default();
        tray.sync(rows_for(&draft(2, 0, false)), true, false, false, 0);
        tray.note_deleted("q-1");
        tray.sync(rows_for(&draft(1, 0, false)), true, false, false, 500);
        assert!(tray.is_animating(500 + M_EXIT - 1));
        assert!(!tray.is_animating(500 + M_EXIT));
    }
}
