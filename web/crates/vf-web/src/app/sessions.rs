//! The session list in the session sidebar: rows from `GET /v1/sessions`, grouped by workspace,
//! with rename and archive.

use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::layout::Rect;

use vf_harness_proto::tree::NodeKind;
use vf_harness_proto::view::Tone;

use crate::state::{ClientIntent, SessionPage, SessionStatus, SessionSummary, ToastMessage};

/// How often the list refreshes while another session runs or waits for a person.
pub const LIVE_REFRESH_MS: u64 = 10_000;

/// What a row shows at its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowEnd {
    AsksYou,
    Running,
    Failed,
    /// Finished since this browser last showed the session.
    Unread,
    Time,
}

/// State of the session list. Rows keep their order on screen while the pointer is over the
/// list, so a background change never moves the row under the pointer.
#[derive(Clone, Debug, Default)]
pub struct SessionListView {
    pub rows: Vec<SessionSummary>,
    /// Row order on screen.
    pub order: Vec<String>,
    pub hovering: bool,
    pub hovered_row: Option<String>,
    pub loading: bool,
    pub loaded: bool,
    pub stale: bool,
    pub failed: bool,
    /// Wall clock time of the last page, for relative times.
    pub loaded_at_ms: u64,
    /// `now_ms` after which the list refreshes on its own.
    pub refresh_at: Option<u64>,
    /// Last `updated_ms` this browser showed for each session.
    pub seen: BTreeMap<String, i64>,
    pub menu: Option<String>,
    pub editing: Option<String>,
    /// Branch this browser last showed for each session.
    pub branch_of: BTreeMap<String, String>,
    pub list_rect: Rect,
    /// Rectangle of each row the rail drew in its last frame.
    pub row_rects: Vec<(String, Rect)>,
    pub scroll_y: f32,
    pub max_scroll_y: f32,
}

impl SessionListView {
    pub fn row(&self, uid: &str) -> Option<&SessionSummary> {
        self.rows.iter().find(|row| row.uid == uid)
    }

    /// Adopts a fresh first page. The open session counts as seen.
    pub fn apply_page(&mut self, page: SessionPage, now_ms: u64, current: Option<&str>) {
        self.loading = false;
        self.loaded = true;
        self.failed = false;
        self.loaded_at_ms = now_ms;
        self.rows = page.sessions;
        for row in &self.rows {
            let first_sight = !self.seen.contains_key(&row.uid);
            if first_sight || Some(row.uid.as_str()) == current {
                self.seen.insert(row.uid.clone(), row.updated_ms);
            }
        }
        self.sync_order();
    }

    /// Replaces one row after a change a person made. An archived row leaves the list.
    pub fn apply_update(&mut self, summary: SessionSummary) {
        if summary.archived {
            self.rows.retain(|row| row.uid != summary.uid);
            self.order.retain(|uid| *uid != summary.uid);
        } else if let Some(row) = self.rows.iter_mut().find(|row| row.uid == summary.uid) {
            *row = summary;
        } else {
            self.rows.insert(0, summary);
        }
        self.sync_order();
    }

    /// Sets the title of `uid` in place from a server event. Order and times stay.
    pub fn apply_title(&mut self, uid: &str, title: &str, meta_rev: u64) {
        if let Some(row) = self.rows.iter_mut().find(|row| row.uid == uid) {
            row.title = title.to_owned();
            row.meta_rev = row.meta_rev.max(meta_rev);
        }
    }

    /// Scrolls the list. The rename field stays where it opened, so the list holds still while
    /// it is open.
    pub fn scroll_by(&mut self, delta_y: f32) {
        if self.editing.is_none() {
            self.scroll_y = (self.scroll_y + delta_y).clamp(0.0, self.max_scroll_y);
        }
    }

    pub fn set_hovering(&mut self, hovering: bool) {
        if self.hovering != hovering {
            self.hovering = hovering;
            self.sync_order();
        }
        if !hovering {
            self.hovered_row = None;
        }
    }

    /// Takes the server order unless the pointer is over the list. Then rows keep their places,
    /// new rows go to the end and rows that left the list drop out.
    pub(crate) fn sync_order(&mut self) {
        let listed: Vec<String> = self.rows.iter().map(|row| row.uid.clone()).collect();
        if !self.hovering || self.order.is_empty() {
            self.order = listed;
            return;
        }
        let present: BTreeSet<&String> = listed.iter().collect();
        self.order.retain(|uid| present.contains(uid));
        for uid in listed {
            if !self.order.contains(&uid) {
                self.order.push(uid);
            }
        }
    }

    pub fn row_end(&self, row: &SessionSummary, current: Option<&str>) -> RowEnd {
        match row.status {
            SessionStatus::AsksYou => RowEnd::AsksYou,
            SessionStatus::Running => RowEnd::Running,
            SessionStatus::Failed => RowEnd::Failed,
            SessionStatus::Idle
                if Some(row.uid.as_str()) != current
                    && self
                        .seen
                        .get(&row.uid)
                        .is_some_and(|&seen| row.updated_ms > seen) =>
            {
                RowEnd::Unread
            }
            SessionStatus::Idle => RowEnd::Time,
        }
    }

    /// Whether another session runs or waits, so the list should refresh by itself.
    pub fn has_live_rows(&self, current: Option<&str>) -> bool {
        self.rows.iter().any(|row| {
            Some(row.uid.as_str()) != current
                && matches!(row.status, SessionStatus::AsksYou | SessionStatus::Running)
        })
    }
}



/// How long a located message keeps its wash before it fades.
pub const LOCATE_HOLD_MS: u64 = 1_200;
/// How long the wash takes to fade.
pub const LOCATE_FADE_MS: u64 = 240;
/// How long a jump waits for the branch of the hit to load.
const LOCATE_LOAD_MS: u64 = 15_000;
/// Toast when the message a hit names is gone from every branch.
pub const MESSAGE_GONE: &str = "Message no longer exists";

/// A jump from `⌘K` to a message: load its branch, open the row that holds it, scroll it to the
/// upper quarter of the viewport and wash it with `sel` for a moment.
#[derive(Clone, Debug, PartialEq)]
pub struct Locate {
    pub session_uid: String,
    pub branch_id: String,
    pub node_id: i64,
    pub started_ms: u64,
    pub phase: LocatePhase,
    /// End of the stream content last frame, for the wash of the last piece.
    pub stream_end: f32,
    /// A fixture keeps the wash on screen.
    pub hold: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LocatePhase {
    /// Waits for the branch of the hit.
    Load,
    /// The row is open. The next drawn stream says where the piece is.
    Measure { piece: (i64, i64) },
    /// The piece shows its wash since `since`.
    Wash { piece: (i64, i64), since: u64 },
}

impl super::VfWebApp {
    /// The `⌘K` rows for the current query: local matches and message hits.
    pub(crate) fn palette_list(&self) -> crate::palette::PaletteList {
        let project_cmds = self.composer.project_commands.clone();
        let items = {
            #[cfg(feature = "visual-fixture")]
            if self.demo.active && !self.demo.palette_items.is_empty() {
                self.demo.palette_items.clone()
            } else {
                crate::bridge::build_palette_items(&self.state, &self.sessions, &project_cmds, self.now_ms)
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                crate::bridge::build_palette_items(&self.state, &self.sessions, &project_cmds, self.now_ms)
            }
        };
        let local = crate::palette::filter_palette_items(&items, &self.palette_query);
        crate::palette::compose_palette(local, &self.message_search, &self.palette_query)
    }

    /// Follows the palette query and sends the message search once the query rests.
    pub(crate) fn tick_message_search(&mut self) {
        if !self.command_palette_open {
            self.message_search.reset();
            return;
        }
        self.message_search.follow(&self.palette_query, self.now_ms);
        if let Some((seq, query)) = self.message_search.take_due(self.now_ms) {
            self.frame_intents.push(ClientIntent::SearchMessages { seq, query });
        }
    }

    /// Keeps the answer to message search `seq`. The selected row stays selected when the answer
    /// moves it, as when message rows take room from the local groups.
    pub(crate) fn apply_message_search(
        &mut self,
        seq: u64,
        query: &str,
        response: Option<vf_harness_proto::search::SearchResponse>,
        wall_ms: u64,
    ) {
        let selected = self
            .palette_list()
            .rows
            .get(self.command_palette_selected)
            .map(|r| (r.action().to_owned(), r.payload()));
        if !self.message_search.apply(seq, query, response, wall_ms) {
            return;
        }
        let rows = self.palette_list().rows;
        let found = selected.and_then(|(action, payload)| rows.iter().position(|r| r.action() == action && r.payload() == payload));
        self.command_palette_selected = found.unwrap_or_else(|| self.command_palette_selected.min(rows.len().saturating_sub(1)));
    }

    /// Time a wash takes to fade. Reduced motion ends it at once.
    fn locate_fade_ms(&self) -> u64 {
        if self.reduced_motion { 0 } else { LOCATE_FADE_MS }
    }

    /// Ends a wash that faded out.
    pub(crate) fn tick_locate(&mut self) {
        let fade = self.locate_fade_ms();
        if let Some(Locate { phase: LocatePhase::Wash { since, .. }, hold: false, .. }) = &self.locate
            && self.now_ms >= since.saturating_add(LOCATE_HOLD_MS + fade)
        {
            self.locate = None;
        }
    }

    /// Opens the message a `palette:message` row names.
    pub(crate) fn open_message_hit(&mut self, payload: &str, intents: &mut Vec<ClientIntent>) {
        let Some((session_uid, branch_id, node_id)) = crate::palette::parse_message_payload(payload) else {
            return;
        };
        let current_sid = self.state.session.as_ref().map(|s| s.uid.clone()).unwrap_or_default();
        let current_bid = self.state.active_branch_id().unwrap_or("main").to_owned();
        self.locate = Some(Locate {
            session_uid: session_uid.clone(),
            branch_id: branch_id.clone(),
            node_id,
            started_ms: self.now_ms,
            phase: LocatePhase::Load,
            stream_end: 0.0,
            hold: false,
        });
        if current_sid != session_uid || current_bid != branch_id || self.team.is_some() {
            if !current_sid.is_empty() {
                self.sessions.branch_of.insert(current_sid, current_bid);
            }
            intents.push(ClientIntent::CheckoutBranch { session_uid, branch_id });
        }
    }

    /// Before the stream draws: once the branch of a jump is on screen, opens the row that holds
    /// the message, or says the message is gone.
    pub(crate) fn locate_before_stream(&mut self) {
        let Some(loc) = self.locate.clone() else { return };
        if loc.phase != LocatePhase::Load {
            return;
        }
        if self.now_ms.saturating_sub(loc.started_ms) > LOCATE_LOAD_MS {
            self.locate = None;
            return;
        }
        let here = self.state.session.as_ref().is_some_and(|s| s.uid == loc.session_uid)
            && self.state.active_branch_id() == Some(loc.branch_id.as_str());
        if self.address_loading || !here {
            return;
        }
        match self.locate_piece(loc.node_id) {
            Some(piece) => {
                self.transcript_scroll.follow_tail = false;
                if let Some(l) = self.locate.as_mut() {
                    l.phase = LocatePhase::Measure { piece };
                }
                self.needs_rerender = true;
            }
            None => {
                self.locate = None;
                self.state.toast = Some(ToastMessage { text: MESSAGE_GONE.to_owned(), tone: Tone::Default });
            }
        }
    }

    /// After the stream drew: scrolls a measured piece to the upper quarter of the stage and starts
    /// its wash. `stream_end` is the end of the stream content without the bottom room.
    pub(crate) fn locate_after_stream(&mut self, stage: Rect, total_h: f32, stream_end: f32) {
        let Some(loc) = self.locate.as_mut() else { return };
        loc.stream_end = stream_end;
        let LocatePhase::Measure { piece } = loc.phase else { return };
        let Some((top, _)) = self.fold.piece_span(piece) else { return };
        let max = (total_h - stage.h).max(0.0);
        let target = (top + 16.0 - stage.h * 0.25).clamp(0.0, max);
        loc.phase = LocatePhase::Wash { piece, since: self.now_ms };
        let scroll = &mut self.transcript_scroll;
        scroll.follow_tail = false;
        scroll.scroll_y = target;
        scroll.anchor_id = Some("stream".to_owned());
        scroll.anchor_offset_in_item = target;
        self.needs_rerender = true;
    }

    /// The wash of a located message on screen and its opacity, from where the stream drew it last
    /// frame. It spans the piece and reaches 8 px past the axis on each side.
    pub(crate) fn locate_wash(&self, stage: Rect, narrow: bool) -> Option<(Rect, f32)> {
        let loc = self.locate.as_ref()?;
        let LocatePhase::Wash { piece, since } = loc.phase else { return None };
        let here = self.state.session.as_ref().is_some_and(|s| s.uid == loc.session_uid)
            && self.state.active_branch_id() == Some(loc.branch_id.as_str());
        if !here && !loc.hold {
            return None;
        }
        let elapsed = self.now_ms.saturating_sub(since);
        let fade = self.locate_fade_ms();
        let alpha = if loc.hold || elapsed < LOCATE_HOLD_MS {
            1.0
        } else if elapsed < LOCATE_HOLD_MS + fade {
            1.0 - (elapsed - LOCATE_HOLD_MS) as f32 / fade as f32
        } else {
            0.0
        };
        if alpha <= 0.0 {
            return None;
        }
        let (top, next) = self.fold.piece_span(piece)?;
        let bottom = match next {
            Some((key, next_top)) if key.0 == piece.0 => next_top,
            Some((_, next_top)) => next_top - crate::layout_row::TURN_GAP_Y,
            None => loc.stream_end.max(top + 28.0),
        };
        let (axis_x, axis_w) = crate::tokens::single_axis_bounds(stage.x, stage.w, narrow);
        // A reply piece starts with the gap above it, so its wash moves down 4 px to sit evenly
        // around the text. A prompt starts at its block.
        let lead = if piece.1 < 0 { -4.0 } else { 4.0 };
        let y = stage.y + 16.0 - self.transcript_scroll.scroll_y + top + lead;
        Some((Rect::new(axis_x - 8.0, y, axis_w + 16.0, (bottom - top).max(28.0)), alpha))
    }

    /// Milliseconds until the wash of a located message changes.
    pub(crate) fn locate_next_timer_ms(&self) -> Option<u64> {
        let loc = self.locate.as_ref()?;
        let LocatePhase::Wash { since, .. } = loc.phase else { return None };
        if loc.hold {
            return None;
        }
        let elapsed = self.now_ms.saturating_sub(since);
        if elapsed < LOCATE_HOLD_MS {
            Some(LOCATE_HOLD_MS - elapsed)
        } else if elapsed < LOCATE_HOLD_MS + self.locate_fade_ms() {
            Some(16)
        } else {
            Some(1)
        }
    }

    /// Loads a `/btw`, message search or jump fixture over the scene it builds on. Any other scene
    /// clears them.
    #[cfg(feature = "visual-fixture")]
    pub(crate) fn load_btw_search_demo(&mut self, name: &str) {
        self.btw = crate::btw_card::BtwState::default();
        self.message_search = crate::palette::MessageSearch::default();
        self.locate = None;
        let Some(fixture) = crate::demo::btw_search_fixture(name) else { return };
        self.load_demo_state(fixture.base);
        self.demo.state_name = name.to_owned();
        let sid = self.state.session.as_ref().map(|s| s.uid.clone()).unwrap_or_default();
        let bid = self.state.active_branch_id().unwrap_or("main").to_owned();
        if let Some(card) = fixture.btw {
            self.btw.ask(&sid, &bid, &card.question, None, 0);
            if let Some(shown) = self.btw.card.as_mut() {
                shown.answer = card.answer;
                shown.phase = card.phase;
                if card.scrolled {
                    shown.follow = false;
                    shown.scroll_y = 160.0;
                }
            }
        }
        if fixture.kept_toast {
            self.undo_toast = Some(super::UndoToast {
                text: "Kept as branch".to_owned(),
                action_label: "Open".to_owned(),
                action: "toast:dismiss".to_owned(),
                payload: String::new(),
                until_ms: u64::MAX,
                tone: Tone::Success,
            });
        }
        if let Some((query, response)) = fixture.search {
            self.command_palette_open = true;
            self.demo.palette_open = true;
            self.demo.palette_query = query.clone();
            self.palette_query = query.clone();
            self.message_search.show(&query, Some(response), crate::demo::SEARCH_WALL_MS);
            if fixture.select_message {
                let first = self
                    .palette_list()
                    .rows
                    .iter()
                    .position(|r| matches!(r, crate::palette::PaletteRow::Message(_)));
                self.command_palette_selected = first.unwrap_or_default();
            }
        }
        if fixture.locate {
            // The reply of the first turn, after its work row.
            self.locate = Some(Locate {
                session_uid: sid,
                branch_id: bid,
                node_id: 7,
                started_ms: 0,
                phase: LocatePhase::Wash { piece: (1, 1), since: 0 },
                stream_end: 0.0,
                hold: true,
            });
        }
    }

    /// The drawn piece that holds `node_id` on the active branch, with its row opened. A message
    /// that folds into a work row or a step's narration opens that row first. `None` when the
    /// node is not on the branch.
    fn locate_piece(&mut self, node_id: i64) -> Option<(i64, i64)> {
        use crate::stream::{TurnBlock, TurnPiece};
        #[derive(PartialEq)]
        enum Kind {
            Thought,
            Prose,
            Other,
        }
        let path = self.state.active_branch_path();
        let target = path.iter().position(|n| n.id == node_id)?;
        let first_turn = path.iter().find(|n| n.kind == NodeKind::User).map(|n| n.id);
        let mut turn = None;
        let mut kinds: Vec<Kind> = Vec::new();
        let mut found = None;
        // Mirrors how the stream builds a turn's blocks: reasoning joins reasoning, text joins
        // text, and each tool call is a block of its own.
        for (i, n) in path.iter().enumerate() {
            let mut block = None;
            match n.kind {
                NodeKind::User => {
                    turn = Some(n.id);
                    kinds.clear();
                }
                NodeKind::Reasoning if turn.is_some() => {
                    if kinds.last() != Some(&Kind::Thought) {
                        kinds.push(Kind::Thought);
                    }
                    block = kinds.len().checked_sub(1);
                }
                NodeKind::ToolCall if turn.is_some() => {
                    kinds.push(Kind::Other);
                    block = kinds.len().checked_sub(1);
                }
                NodeKind::Assistant if turn.is_some() && !n.body.trim().is_empty() => {
                    if kinds.last() != Some(&Kind::Prose) {
                        kinds.push(Kind::Prose);
                    }
                    block = kinds.len().checked_sub(1);
                }
                _ => {}
            }
            if i == target {
                found = Some((turn.or(first_turn)?, block));
                break;
            }
        }
        let (turn_id, block) = found?;
        let Some(bi) = block else { return Some((turn_id, -1)) };
        let turns = crate::bridge::build_stream_turns(&self.state, self.now_ms);
        let st = turns.iter().find(|t| t.node_id == turn_id)?;
        for (p, piece) in crate::stream::layout_turn(st).into_iter().enumerate() {
            let key = (turn_id, p as i64);
            match piece {
                TurnPiece::Block(b) | TurnPiece::Exposed(b) if b == bi => return Some(key),
                TurnPiece::Step { idx, narration, tail, .. } => {
                    if idx == bi || tail == Some(bi) {
                        return Some(key);
                    }
                    if narration.contains(&bi) {
                        let step = match st.blocks.get(idx) {
                            Some(TurnBlock::Thought { node_id, .. }) => Some(*node_id),
                            Some(TurnBlock::Tool(t)) => Some(t.node_id),
                            _ => None,
                        };
                        if let Some(step) = step {
                            self.fold.steps.insert(step);
                        }
                        return Some(key);
                    }
                }
                TurnPiece::Work(seg) if seg.items.contains(&bi) || seg.tail == Some(bi) => {
                    self.fold.work.insert((turn_id, seg.ordinal));
                    return Some(key);
                }
                _ => {}
            }
        }
        Some((turn_id, -1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(uid: &str, updated_ms: i64, status: SessionStatus) -> SessionSummary {
        SessionSummary {
            uid: uid.to_owned(),
            workspace: "/work/demo".to_owned(),
            source_workspace: None,
            title: format!("Task {uid}"),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms,
            team: None,
            isolation: None,
        }
    }

    #[test]
    fn row_end_ranks_asks_you_over_running_failed_unread_and_time() {
        let mut view = SessionListView::default();
        let page = |rows| SessionPage {
            sessions: rows,
            archived_count: 0,
            next: None,
        };
        view.apply_page(
            page(vec![
                row("a", 5, SessionStatus::AsksYou),
                row("b", 4, SessionStatus::Running),
                row("c", 3, SessionStatus::Failed),
                row("d", 2, SessionStatus::Idle),
                row("e", 1, SessionStatus::Idle),
            ]),
            0,
            Some("e"),
        );
        // A session that finished after this browser last showed it reads as unread.
        view.apply_page(
            page(vec![
                row("a", 5, SessionStatus::AsksYou),
                row("b", 4, SessionStatus::Running),
                row("c", 3, SessionStatus::Failed),
                row("d", 9, SessionStatus::Idle),
                row("e", 8, SessionStatus::Idle),
            ]),
            0,
            Some("e"),
        );
        let ends: Vec<RowEnd> = view
            .rows
            .iter()
            .map(|r| view.row_end(r, Some("e")))
            .collect();
        assert_eq!(
            ends,
            vec![
                RowEnd::AsksYou,
                RowEnd::Running,
                RowEnd::Failed,
                RowEnd::Unread,
                RowEnd::Time
            ]
        );
        assert!(view.has_live_rows(Some("e")));
    }
}
