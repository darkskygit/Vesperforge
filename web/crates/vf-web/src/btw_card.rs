//! The `/btw` answer card: a side question about the branch, answered above the Deck without
//! writing the branch. The card never takes keyboard focus, so the Deck stays ready to type.

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::events::BtwFrame;

use crate::tokens::{M_ENTER, M_EXIT, Palette2026, R_CARD, RectExt, TypeRole, truncate_end};
use crate::ui::{block_hits, hit_with_tooltip};

/// Space between the card and the Deck top, and between the card and the stream end.
pub const BTW_GAP: f32 = 8.0;
/// Lowest height of the card.
pub const BTW_MIN_H: f32 = 96.0;
/// Room the stream keeps above the card.
const STREAM_ROOM: f32 = 200.0;
const HEAD_H: f32 = 32.0;
const PAD: f32 = 12.0;
const KEY: f32 = 22.0;
/// Height of the fade at the bottom of a body with more text below.
const FADE_H: f32 = 16.0;
/// Time the copy key shows its check.
const COPIED_MS: u64 = 1_200;
/// Characters of the question that name a kept branch.
const BRANCH_NAME_CHARS: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BtwPhase {
    /// Sent. No token yet.
    Asking,
    Streaming,
    Done,
    /// The engine refused or the connection broke. The reason shows in the card.
    Failed(String),
}

/// One side question and its answer.
#[derive(Clone, Debug, PartialEq)]
pub struct BtwCard {
    /// Request number. Frames of an older request are dropped.
    pub req: u64,
    pub session_uid: String,
    pub branch_id: String,
    pub question: String,
    /// Branch head the question was asked at.
    pub head: Option<i64>,
    pub answer: String,
    /// Complete turn boundary the answer read up to. Keeping the answer needs it.
    pub anchor: Option<i64>,
    pub phase: BtwPhase,
    pub opened_ms: u64,
    pub scroll_y: f32,
    /// The body follows the end of a streaming answer until the reader scrolls up.
    pub follow: bool,
    pub copied_ms: Option<u64>,
    /// `KeepBtw` is out. The card stays, with a spinner on its keep key, until the kernel answers.
    pub keeping: bool,
}

impl BtwCard {
    pub fn is_live(&self) -> bool {
        matches!(self.phase, BtwPhase::Asking | BtwPhase::Streaming)
    }

    /// Name of the branch a kept answer becomes: the start of the question.
    pub fn branch_name(&self) -> String {
        let flat: String = self.question.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut name: String = flat.chars().take(BRANCH_NAME_CHARS).collect();
        if flat.chars().count() > BRANCH_NAME_CHARS {
            name = name.trim_end().to_owned();
            name.push('…');
        }
        name
    }
}

/// Geometry of a card in one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BtwLayout {
    pub rect: Rect,
    /// Height of the body content, padding included.
    pub content_h: f32,
    pub max_scroll: f32,
}

/// The card of the page. Only one card exists at a time.
#[derive(Clone, Debug, Default)]
pub struct BtwState {
    pub card: Option<BtwCard>,
    /// A card fading out: the card, its last rectangle and when its exit began.
    pub leaving: Option<(BtwCard, Rect, u64)>,
    next_req: u64,
    /// Where the visible card was drawn last frame. Wheel events over it scroll its body.
    pub rect: Option<Rect>,
    pub max_scroll: f32,
    pub reduced_motion: bool,
}

/// What `BtwState::ask` started and what it cancelled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BtwAsk {
    pub req: u64,
    pub cancelled: Option<u64>,
}

impl BtwState {
    /// Opens a card for `question`. A card already open gives way, and its stream is cancelled.
    pub fn ask(&mut self, session_uid: &str, branch_id: &str, question: &str, head: Option<i64>, now_ms: u64) -> BtwAsk {
        self.next_req += 1;
        let req = self.next_req;
        let cancelled = self.card.take().filter(BtwCard::is_live).map(|c| c.req);
        self.leaving = None;
        self.card = Some(BtwCard {
            req,
            session_uid: session_uid.to_owned(),
            branch_id: branch_id.to_owned(),
            question: question.trim().to_owned(),
            head,
            answer: String::new(),
            anchor: None,
            phase: BtwPhase::Asking,
            opened_ms: now_ms,
            scroll_y: 0.0,
            follow: true,
            copied_ms: None,
            keeping: false,
        });
        BtwAsk { req, cancelled }
    }

    /// Applies one frame of request `req`. Returns whether the card changed.
    pub fn apply_frame(&mut self, req: u64, frame: BtwFrame) -> bool {
        let Some(card) = self.card.as_mut().filter(|c| c.req == req) else {
            return false;
        };
        match frame {
            BtwFrame::Started { anchor_node_id, .. } => card.anchor = anchor_node_id,
            BtwFrame::ReasoningDelta { .. } => return false,
            BtwFrame::TokenDelta { delta } => {
                card.answer.push_str(&delta);
                card.phase = BtwPhase::Streaming;
            }
            BtwFrame::Done { anchor_node_id, text, .. } => {
                card.anchor = anchor_node_id;
                if !text.is_empty() {
                    card.answer = text;
                }
                card.phase = BtwPhase::Done;
            }
            BtwFrame::Error { message, .. } => card.phase = BtwPhase::Failed(message),
        }
        true
    }

    /// Request `req` ended without a `Done` frame.
    pub fn fail(&mut self, req: u64, message: &str) -> bool {
        let Some(card) = self.card.as_mut().filter(|c| c.req == req && c.is_live()) else {
            return false;
        };
        let reason = message.trim();
        card.phase = BtwPhase::Failed(if reason.is_empty() { "The connection closed.".to_owned() } else { reason.to_owned() });
        true
    }

    /// Fades the card out. Returns the request to cancel when it was still streaming.
    pub fn dismiss(&mut self, now_ms: u64) -> Option<u64> {
        let card = self.card.take()?;
        let cancel = card.is_live().then_some(card.req);
        if let Some(rect) = self.rect.take() {
            self.leaving = Some((card, rect, now_ms));
        }
        cancel
    }

    /// Marks the finished card `req` as being kept. Returns the card to send, or `None` when it
    /// is not finished or a keep is already out.
    pub fn begin_keep(&mut self, req: u64) -> Option<BtwCard> {
        let card = self.card.as_mut().filter(|c| c.req == req && c.phase == BtwPhase::Done && !c.keeping)?;
        card.keeping = true;
        Some(card.clone())
    }

    /// The kernel answered the keep of card `req`. A kept card leaves. A refused keep leaves the
    /// card and its answer as they were, so the reader can copy it or try again.
    pub fn finish_keep(&mut self, req: u64, ok: bool, now_ms: u64) {
        if !self.card.as_ref().is_some_and(|c| c.req == req && c.keeping) {
            return;
        }
        if ok {
            self.dismiss(now_ms);
        } else if let Some(card) = self.card.as_mut() {
            card.keeping = false;
        }
    }

    /// The card asked on `session_uid` and `branch_id`. A card of another branch stays hidden.
    pub fn visible(&self, session_uid: &str, branch_id: &str) -> Option<&BtwCard> {
        self.card.as_ref().filter(|c| c.session_uid == session_uid && c.branch_id == branch_id)
    }

    fn leaving_here(&self, session_uid: &str, branch_id: &str) -> Option<&(BtwCard, Rect, u64)> {
        self.leaving
            .as_ref()
            .filter(|(c, _, _)| c.session_uid == session_uid && c.branch_id == branch_id)
    }

    /// Room the stream keeps below its end for the card: its height and the gap. It grows in
    /// with the card over `M_ENTER`, and after the card faded out it shrinks over `M_EXIT`.
    pub fn stream_room(&self, session_uid: &str, branch_id: &str, card_h: Option<f32>, now_ms: u64) -> f32 {
        if let (Some(card), Some(h)) = (self.visible(session_uid, branch_id), card_h) {
            let full = h + BTW_GAP;
            return full * ease_out(self.progress(now_ms.saturating_sub(card.opened_ms), M_ENTER));
        }
        if let Some((_, rect, at)) = self.leaving_here(session_uid, branch_id) {
            let full = rect.h + BTW_GAP;
            let since = now_ms.saturating_sub(*at);
            if since < M_EXIT && !self.reduced_motion {
                return full;
            }
            return full * (1.0 - self.progress(since.saturating_sub(M_EXIT), M_EXIT));
        }
        0.0
    }

    fn progress(&self, elapsed: u64, dur: u64) -> f32 {
        if self.reduced_motion || dur == 0 {
            return 1.0;
        }
        (elapsed as f32 / dur as f32).clamp(0.0, 1.0)
    }

    /// Drops a card that finished fading out.
    pub fn settle(&mut self, now_ms: u64) {
        if self
            .leaving
            .as_ref()
            .is_some_and(|(_, _, at)| self.reduced_motion || now_ms >= at.saturating_add(2 * M_EXIT))
        {
            self.leaving = None;
        }
    }

    /// Whether the card needs frames: its spinner turns, it moves in or out.
    pub fn is_animating(&self, now_ms: u64) -> bool {
        let entering = self.card.as_ref().is_some_and(|c| {
            matches!(c.phase, BtwPhase::Asking)
                || c.keeping
                || (!self.reduced_motion && now_ms < c.opened_ms.saturating_add(M_ENTER))
        });
        let leaving = !self.reduced_motion
            && self.leaving.as_ref().is_some_and(|(_, _, at)| now_ms < at.saturating_add(2 * M_EXIT));
        entering || leaving
    }

    /// Milliseconds until the copy key turns back from its check.
    pub fn next_timer_ms(&self, now_ms: u64) -> Option<u64> {
        let at = self.card.as_ref()?.copied_ms?.saturating_add(COPIED_MS);
        (now_ms < at).then(|| at - now_ms)
    }

    /// Scrolls the body. Scrolling up stops following the end, reaching the end follows again.
    pub fn scroll_by(&mut self, dy: f32) {
        let max = self.max_scroll;
        if let Some(card) = self.card.as_mut() {
            card.scroll_y = (card.scroll_y + dy).clamp(0.0, max);
            card.follow = card.scroll_y >= max - 0.5;
        }
    }
}

fn ease_out(t: f32) -> f32 {
    1.0 - (1.0 - t).powi(3)
}

/// Height of the body content of `card` at `width`.
fn content_height(measurer: &dyn TextMeasurer, card: &BtwCard, width: f32) -> f32 {
    let text_w = (width - 2.0 * PAD).max(40.0);
    let inner = match &card.phase {
        BtwPhase::Failed(_) => TypeRole::Ui.metrics().line_height.max(KEY),
        _ if card.answer.trim().is_empty() => 0.0,
        _ => crate::prose::cached_layout(measurer, &card.answer, text_w).height,
    };
    inner + 2.0 * PAD
}

/// Lays the card out over `deck`: the Deck's x and width, 8 px above its top. It grows with its
/// content up to 40 percent of the stage, and never past the point that leaves the stream
/// 200 px above it.
pub fn layout(measurer: &dyn TextMeasurer, card: &BtwCard, stage: Rect, deck: Rect) -> BtwLayout {
    let deck_stack = (stage.bottom() - deck.y).max(0.0);
    let max_h = (stage.h * 0.4).min(stage.h - deck_stack - BTW_GAP - STREAM_ROOM).max(BTW_MIN_H);
    let content_h = content_height(measurer, card, deck.w);
    let h = (HEAD_H + content_h).clamp(BTW_MIN_H, max_h);
    let rect = Rect::new(deck.x, deck.y - BTW_GAP - h, deck.w, h);
    BtwLayout { rect, content_h, max_scroll: (content_h - (h - HEAD_H)).max(0.0) }
}

/// Draws the visible card, and a card that fades out, on the layer the caller is on. The card is
/// drawn after the Deck and its tray, and before the Deck's menus and the `@` and `/` popovers,
/// which cover it.
#[allow(clippy::too_many_arguments)]
pub fn render(
    state: &mut BtwState,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    session_uid: &str,
    branch_id: &str,
    layout: Option<BtwLayout>,
    now_ms: u64,
) {
    state.settle(now_ms);
    if let Some((card, rect, at)) = state.leaving_here(session_uid, branch_id).cloned() {
        let alpha = 1.0 - state.progress(now_ms.saturating_sub(at), M_EXIT);
        if alpha > 0.001 {
            scene.push_layer(alpha, 1.0, (rect.x, rect.y), (0.0, 0.0));
            scene.with_hits_inert(|scene| draw_card(scene, pal, measurer, &card, rect, card.scroll_y, now_ms));
            scene.pop_layer();
        }
    }
    let (Some(lay), Some(card)) = (layout, state.card.as_mut().filter(|c| c.session_uid == session_uid && c.branch_id == branch_id)) else {
        state.rect = None;
        return;
    };
    if card.follow {
        card.scroll_y = lay.max_scroll;
    }
    card.scroll_y = card.scroll_y.clamp(0.0, lay.max_scroll);
    state.max_scroll = lay.max_scroll;
    state.rect = Some(lay.rect);
    let t = if state.reduced_motion {
        1.0
    } else {
        ease_out((now_ms.saturating_sub(card.opened_ms) as f32 / M_ENTER as f32).clamp(0.0, 1.0))
    };
    let card = card.clone();
    if t < 0.999 {
        scene.push_layer(t, 1.0, (lay.rect.x, lay.rect.y), (0.0, (1.0 - t) * 8.0));
        draw_card(scene, pal, measurer, &card, lay.rect, card.scroll_y, now_ms);
        scene.pop_layer();
    } else {
        draw_card(scene, pal, measurer, &card, lay.rect, card.scroll_y, now_ms);
    }
}

fn draw_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    card: &BtwCard,
    rect: Rect,
    scroll_y: f32,
    now_ms: u64,
) {
    scene.shadow(rect, R_CARD, 8.0, 24.0, pal.shadow_float);
    scene.fill_rect(rect, pal.raised, R_CARD);
    scene.stroke_rect(rect, pal.line2, 1.0, R_CARD, false);
    block_hits(scene, rect, "btw:card");

    // Head: the state icon, the question and three keys at the right.
    let ui_tm = TypeRole::Ui.metrics();
    let head_cy = rect.y + HEAD_H * 0.5;
    let icon_r = Rect::new(rect.x + 12.0, head_cy - 7.0, 14.0, 14.0);
    if card.phase == BtwPhase::Asking {
        let phase = ((now_ms as f32 / 1000.0) * 360.0) % 360.0;
        scene.spinner(icon_r.x + 7.0, head_cy, 5.0, pal.fg3, phase);
    } else {
        scene.icon(IconId::Chat, icon_r, pal.fg3, ICON_STROKE);
    }
    let mut key_x = rect.right() - 5.0 - KEY;
    let key_y = head_cy - KEY * 0.5;
    draw_key(scene, pal, Rect::new(key_x, key_y, KEY, KEY), IconId::X, "btw:close", "Discard", Some("esc"), true);
    key_x -= KEY + 2.0;
    let done = card.phase == BtwPhase::Done;
    if card.keeping {
        let phase = ((now_ms as f32 / 1000.0) * 360.0) % 360.0;
        scene.spinner(key_x + KEY * 0.5, head_cy, 5.0, pal.fg3, phase);
    } else {
        draw_key(scene, pal, Rect::new(key_x, key_y, KEY, KEY), IconId::Fork, "btw:keep", "Keep as branch", None, done);
    }
    if done {
        key_x -= KEY + 2.0;
        let copied = card.copied_ms.is_some_and(|t| now_ms < t.saturating_add(COPIED_MS));
        let icon = if copied { IconId::Check } else { IconId::Copy };
        draw_key(scene, pal, Rect::new(key_x, key_y, KEY, KEY), icon, "btw:copy", "Copy", None, true);
    }
    let q_x = rect.x + 37.0;
    let q_w = (key_x - 8.0 - q_x).max(0.0);
    let question = truncate_end(measurer, &card.question, ui_tm.size, false, q_w);
    scene.text(q_x, head_cy - ui_tm.line_height * 0.5, &question, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);

    // Body: the answer in stream Markdown, scrolled inside the card.
    // The body stops short of the rounded bottom edge, so text and its fade never reach the corners.
    let body = Rect::new(rect.x + 1.0, rect.y + HEAD_H, rect.w - 2.0, (rect.h - HEAD_H - R_CARD * 0.6).max(0.0));
    scene.push_clip(body);
    let top = rect.y + HEAD_H + PAD - scroll_y;
    match &card.phase {
        BtwPhase::Failed(reason) => {
            let cy = top + KEY * 0.5;
            scene.icon(IconId::Warning, Rect::new(rect.x + PAD, cy - 7.0, 14.0, 14.0), pal.amber, ICON_STROKE);
            let retry = Rect::new(rect.right() - 5.0 - KEY, cy - KEY * 0.5, KEY, KEY);
            let tx = rect.x + PAD + 22.0;
            let reason = truncate_end(measurer, reason, ui_tm.size, false, (retry.x - 8.0 - tx).max(0.0));
            scene.text(tx, cy - ui_tm.line_height * 0.5, &reason, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            draw_key(scene, pal, retry, IconId::Retry, "btw:retry", "Retry", None, true);
        }
        _ if !card.answer.trim().is_empty() => {
            let caret = (card.phase == BtwPhase::Streaming).then_some(0.9);
            crate::prose::render(scene, pal, measurer, &card.answer, rect.x + PAD, top, (rect.w - 2.0 * PAD).max(40.0), caret);
        }
        _ => {}
    }
    // Edges of a scrolled body: a line under the head once text went under it, and a fade at the
    // bottom while more text waits below.
    let max_scroll = (content_height(measurer, card, rect.w) - (rect.h - HEAD_H)).max(0.0);
    if scroll_y > 0.5 {
        scene.line(rect.x + 1.0, body.y + 0.5, rect.right() - 1.0, body.y + 0.5, pal.line, 1.0);
    }
    if scroll_y < max_scroll - 0.5 {
        let fade = Rect::new(body.x, body.bottom() - FADE_H, body.w, FADE_H);
        scene.gradient_fill(fade, pal.raised.faded(0.0), pal.raised);
    }
    scene.pop_clip();
}

/// A 22 px icon key with a tooltip. A key that cannot act yet draws faint and takes no click.
#[allow(clippy::too_many_arguments)]
fn draw_key(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    key: Rect,
    icon: IconId,
    action: &str,
    label: &str,
    keycap: Option<&str>,
    enabled: bool,
) {
    let color = if enabled { pal.fg2 } else { pal.fg3.faded(0.5) };
    scene.icon(icon, Rect::new(key.x + 4.0, key.y + 4.0, 14.0, 14.0), color, ICON_STROKE);
    if enabled {
        hit_with_tooltip(scene, key, action, "", label, keycap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FixedMeasurer;

    impl TextMeasurer for FixedMeasurer {
        fn measure_width(&self, text: &str, size: f32, _mono: bool) -> f32 {
            text.chars().count() as f32 * size * 0.55
        }

        fn measure_weighted(&self, text: &str, size: f32, mono: bool, _weight: FontWeight) -> f32 {
            self.measure_width(text, size, mono)
        }
    }

    fn frame(delta: &str) -> BtwFrame {
        BtwFrame::TokenDelta { delta: delta.to_owned() }
    }

    #[test]
    fn a_new_question_replaces_the_card_and_cancels_its_stream() {
        let mut state = BtwState::default();
        let first = state.ask("s", "main", "why?", Some(4), 0);
        assert_eq!(first.cancelled, None);
        assert!(state.apply_frame(first.req, frame("Because")));
        let second = state.ask("s", "main", "and then?", Some(4), 10);
        assert_eq!(second.cancelled, Some(first.req), "the streaming card is cancelled");
        assert!(!state.apply_frame(first.req, frame(" late")), "frames of the old request are dropped");
        assert_eq!(state.card.as_ref().map(|c| c.answer.as_str()), Some(""));
        assert!(state.apply_frame(second.req, BtwFrame::Done { anchor_node_id: Some(3), text: "Done.".to_owned(), cached_tokens: None, output_tokens: None }));
        let third = state.ask("s", "main", "more", None, 20);
        assert_eq!(third.cancelled, None, "a finished card has nothing to cancel");
    }

    #[test]
    fn the_card_belongs_to_its_session_and_branch() {
        let mut state = BtwState::default();
        state.ask("s", "main", "q", None, 0);
        assert!(state.visible("s", "main").is_some());
        assert!(state.visible("s", "fix").is_none());
        assert!(state.visible("t", "main").is_none());
        assert!(state.card.is_some(), "switching away keeps the card for the way back");
    }

    #[test]
    fn done_keeps_the_anchor_and_the_full_text() {
        let mut state = BtwState::default();
        let ask = state.ask("s", "main", "q", Some(9), 0);
        state.apply_frame(ask.req, BtwFrame::Started { anchor_node_id: Some(7), model: "m".to_owned() });
        state.apply_frame(ask.req, frame("par"));
        state.apply_frame(ask.req, BtwFrame::Done { anchor_node_id: Some(7), text: "partial and full".to_owned(), cached_tokens: None, output_tokens: None });
        let card = state.card.as_ref().unwrap_or_else(|| panic!("card"));
        assert_eq!((card.anchor, card.answer.as_str(), &card.phase), (Some(7), "partial and full", &BtwPhase::Done));
    }

    #[test]
    fn a_broken_stream_shows_its_reason() {
        let mut state = BtwState::default();
        let ask = state.ask("s", "main", "q", None, 0);
        assert!(state.fail(ask.req, "too many concurrent side questions"));
        assert_eq!(
            state.card.as_ref().map(|c| c.phase.clone()),
            Some(BtwPhase::Failed("too many concurrent side questions".to_owned()))
        );
        assert!(!state.fail(ask.req, "again"), "a failed card stays as it is");
    }

    #[test]
    fn a_refused_keep_leaves_the_card_and_its_answer() {
        let mut state = BtwState::default();
        let ask = state.ask("s", "main", "q", None, 0);
        assert!(state.begin_keep(ask.req).is_none(), "an unfinished answer cannot be kept");
        state.apply_frame(ask.req, BtwFrame::Done { anchor_node_id: Some(2), text: "a".to_owned(), cached_tokens: None, output_tokens: None });
        assert!(state.begin_keep(ask.req).is_some());
        assert!(state.begin_keep(ask.req).is_none(), "a second click sends nothing while a keep is out");
        assert!(state.is_animating(10_000), "the keep key turns while it waits");
        state.finish_keep(ask.req, false, 10);
        let card = state.card.as_ref().unwrap_or_else(|| panic!("card stays"));
        assert!(!card.keeping && card.answer == "a");
        state.begin_keep(ask.req);
        state.rect = Some(Rect::new(0.0, 0.0, 10.0, 10.0));
        state.finish_keep(ask.req, true, 20);
        assert!(state.card.is_none() && state.leaving.is_some(), "a kept card leaves");
    }

    #[test]
    fn the_branch_name_is_the_start_of_the_question() {
        let mut state = BtwState::default();
        state.ask("s", "main", "  why does   fetch retry\nonly on timeouts and not on resets?", None, 0);
        let name = state.card.as_ref().map(BtwCard::branch_name).unwrap_or_default();
        assert_eq!(name, "why does fetch retry only on tim…");
        state.ask("s", "main", "为什么只在超时时重试", None, 0);
        assert_eq!(state.card.as_ref().map(BtwCard::branch_name).as_deref(), Some("为什么只在超时时重试"));
    }

    #[test]
    fn stream_room_grows_in_and_shrinks_after_the_fade() {
        let mut state = BtwState::default();
        state.ask("s", "main", "q", None, 1_000);
        assert_eq!(state.stream_room("s", "main", Some(100.0), 1_000), 0.0);
        assert_eq!(state.stream_room("s", "main", Some(100.0), 1_000 + M_ENTER), 108.0);
        assert_eq!(state.stream_room("t", "main", Some(100.0), 1_000 + M_ENTER), 0.0);
        state.rect = Some(Rect::new(0.0, 0.0, 300.0, 100.0));
        state.dismiss(2_000);
        assert_eq!(state.stream_room("s", "main", None, 2_000 + M_EXIT - 1), 108.0, "the room stays while the card fades");
        assert_eq!(state.stream_room("s", "main", None, 2_000 + 2 * M_EXIT), 0.0);
        assert!(state.is_animating(2_000 + 2 * M_EXIT - 1));
        assert!(!state.is_animating(2_000 + 2 * M_EXIT), "no frame after the exit");
    }

    #[test]
    fn the_card_height_stays_between_its_floor_and_its_ceiling() {
        let measurer = FixedMeasurer;
        let stage = Rect::new(0.0, 40.0, 1208.0, 860.0);
        let deck = Rect::new(456.0, 802.0, 760.0, 82.0);
        let mut state = BtwState::default();
        state.ask("s", "main", "q", None, 0);
        let card = state.card.clone().unwrap_or_else(|| panic!("card"));
        assert_eq!(layout(&measurer, &card, stage, deck).rect.h, BTW_MIN_H);
        let long = BtwCard { answer: "line\n\n".repeat(80), phase: BtwPhase::Done, ..card };
        let lay = layout(&measurer, &long, stage, deck);
        assert_eq!(lay.rect.h, 344.0, "40 percent of an 860 px stage");
        assert_eq!(lay.rect.bottom(), deck.y - BTW_GAP);
        assert!(lay.max_scroll > 0.0);
        // A tall Deck stack keeps 200 px of stream above the card.
        let tall = Rect::new(456.0, 500.0, 760.0, 384.0);
        let lay = layout(&measurer, &long, stage, tall);
        assert!(lay.rect.y - stage.y >= 200.0 - 0.5);
    }
}
