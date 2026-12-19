//! The session list in the session sidebar: rows from `GET /v1/sessions`, grouped by workspace,
//! with rename and archive.

use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::layout::Rect;

use vf_harness_proto::tree::NodeKind;
use crate::state::ToastTone;

use crate::state::{ClientIntent, SessionPage, SessionStatus, SessionSummary, ToastMessage};
use crate::tokens::{M_ENTER, M_EXIT};

#[derive(Clone, Copy, Debug)]
struct DisclosureMotion {
    opening: bool,
    start_ms: Option<u64>,
    dur_ms: u64,
}

impl DisclosureMotion {
    const fn new(dur_ms: u64) -> Self {
        Self {
            opening: false,
            start_ms: None,
            dur_ms,
        }
    }

    fn trigger(&mut self, opening: bool, now_ms: u64, reduced_motion: bool) {
        self.opening = opening;
        self.start_ms = if reduced_motion { None } else { Some(now_ms) };
    }

    fn is_active(&self, now_ms: u64, reduced_motion: bool) -> bool {
        if reduced_motion {
            return false;
        }
        self.start_ms
            .is_some_and(|start| now_ms.saturating_sub(start) < self.dur_ms)
    }

    /// Returns eased visibility progress in `[0.0, 1.0]`: `0.0 -> 1.0` on open, `1.0 -> 0.0` on close.
    fn progress(&self, is_open: bool, now_ms: u64, reduced_motion: bool) -> f32 {
        let target = if is_open { 1.0 } else { 0.0 };
        if reduced_motion {
            return target;
        }
        let Some(start) = self.start_ms else {
            return target;
        };
        let elapsed = now_ms.saturating_sub(start);
        if elapsed >= self.dur_ms {
            return target;
        }
        let t = (elapsed as f32 / self.dur_ms.max(1) as f32).clamp(0.0, 1.0);
        if self.opening {
            1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t)
        } else {
            1.0 - t * t * (3.0 - 2.0 * t)
        }
    }
}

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
    Processes(u32),
    Time,
}

#[derive(Clone, Copy, Debug)]
struct GroupMotion {
    animation: DisclosureMotion,
    from: f32,
}

impl GroupMotion {
    fn progress(self, now_ms: u64, reduced_motion: bool) -> f32 {
        let open = self.animation.opening;
        let t = self.animation.progress(open, now_ms, reduced_motion);
        if open {
            self.from + (1.0 - self.from) * t
        } else {
            self.from * t
        }
    }
}

/// State of the session list. Rows keep their order on screen while the pointer is over the
/// list, so a background change never moves the row under the pointer.
#[derive(Clone, Debug, Default)]
pub struct SessionListView {
    pub rows: Vec<SessionSummary>,
    /// Row order on screen.
    pub order: Vec<String>,
    pub collapsed: BTreeSet<String>,
    pub archived_rows: Vec<SessionSummary>,
    pub archived_count: u64,
    pub archived_open: bool,
    pub archived_loading: bool,
    pub archived_loaded: bool,
    pub archived_stale: bool,
    pub list_archive_changed: bool,
    group_motion: BTreeMap<Option<String>, GroupMotion>,
    pub reduced_motion: bool,
    pub hovering: bool,
    pub hovered_row: Option<String>,
    pub loading: bool,
    pub loaded: bool,
    /// The list has rows past its first page.
    pub has_more: bool,
    pub stale: bool,
    pub failed: bool,
    /// Wall clock time of the last page, for relative times.
    pub loaded_at_ms: u64,
    /// Frame clock when the wall time was sampled.
    pub clock_sample_ms: u64,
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
        self.rows
            .iter()
            .chain(&self.archived_rows)
            .find(|row| row.uid == uid)
    }

    pub fn has_archived(&self) -> bool {
        self.archived_count > 0 || !self.archived_rows.is_empty()
    }

    pub fn group_progress(&self, group: Option<&str>, open: bool, now_ms: u64) -> f32 {
        let key = group.map(str::to_owned);
        self.group_motion
            .get(&key)
            .map_or(if open { 1.0 } else { 0.0 }, |motion| motion.progress(now_ms, self.reduced_motion))
    }

    pub fn groups_animating(&self, now_ms: u64) -> bool {
        self.group_motion.values().any(|motion| motion.animation.is_active(now_ms, self.reduced_motion))
    }

    pub fn toggle_group(&mut self, group: Option<&str>, now_ms: u64) {
        let open = group.map_or(self.archived_open, |key| !self.collapsed.contains(key));
        let from = self.group_progress(group, open, now_ms);
        if let Some(key) = group {
            if open {
                self.collapsed.insert(key.to_owned());
            } else {
                self.collapsed.remove(key);
            }
        } else {
            self.archived_open = !open;
        }
        self.menu = None;
        self.group_motion.retain(|_, motion| motion.animation.is_active(now_ms, self.reduced_motion));
        let mut animation = DisclosureMotion::new(if open { M_EXIT } else { M_ENTER });
        animation.trigger(!open, now_ms, self.reduced_motion);
        self.group_motion.insert(group.map(str::to_owned), GroupMotion { animation, from });
    }

    pub fn request_archived(&mut self) -> Option<ClientIntent> {
        if self.has_archived() && self.archived_open && !self.archived_loaded && !self.archived_loading {
            self.archived_loading = true;
            self.archived_stale = false;
            Some(ClientIntent::LoadArchivedSessions)
        } else {
            None
        }
    }

    pub fn archive_changed(&mut self) {
        self.stale = true;
        self.list_archive_changed = self.loading;
        self.archived_loaded = false;
        self.archived_stale = true;
    }

    pub fn apply_archived_page(&mut self, page: SessionPage, now_ms: u64) {
        self.archived_loading = false;
        if self.archived_stale {
            return;
        }
        if self.archived_open && self.archived_rows.is_empty() && !page.sessions.is_empty() {
            let mut animation = DisclosureMotion::new(M_ENTER);
            animation.trigger(true, now_ms, self.reduced_motion);
            self.group_motion.insert(None, GroupMotion { animation, from: 0.0 });
        }
        self.archived_loaded = true;
        self.archived_count = page.archived_count;
        self.archived_rows = page.sessions;
        if !self.has_archived() {
            self.archived_open = false;
            self.group_motion.remove(&None);
        }
    }

    pub fn wall_now(&self, now_ms: u64) -> u64 {
        self.loaded_at_ms.saturating_add(now_ms.saturating_sub(self.clock_sample_ms))
    }

    /// Adopts a fresh first page. The open session counts as seen.
    pub fn apply_page(&mut self, mut page: SessionPage, now_ms: u64, current: Option<&str>) {
        self.loading = false;
        self.loaded = true;
        self.has_more = page.next.is_some();
        self.failed = false;
        self.loaded_at_ms = now_ms;
        self.archived_count = page.archived_count;
        if self.archived_count == 0 {
            self.archived_rows.clear();
            self.archived_loaded = false;
            self.archived_open = false;
            self.group_motion.remove(&None);
        } else {
            self.archived_rows.retain(|row| !page.sessions.iter().any(|live| live.uid == row.uid));
        }
        // A page fetched before a metadata event may arrive after the event.
        for row in &mut page.sessions {
            if let Some(previous) = self.rows.iter().find(|item| item.uid == row.uid)
                && previous.meta_rev > row.meta_rev
            {
                row.meta_rev = previous.meta_rev;
                row.title.clone_from(&previous.title);
                row.workspace.clone_from(&previous.workspace);
            }
        }
        self.rows = page.sessions;
        for row in &self.rows {
            let first_sight = !self.seen.contains_key(&row.uid);
            if first_sight || Some(row.uid.as_str()) == current {
                self.seen.insert(row.uid.clone(), row.updated_ms);
            }
        }
        self.sync_order();
    }

    /// Replaces one row after a change, moving it between the two lists as needed.
    pub fn apply_update(&mut self, summary: SessionSummary) {
        let previous = self.row(&summary.uid);
        if previous.is_some_and(|row| row.meta_rev > summary.meta_rev) {
            return;
        }
        let was_archived = previous.is_some_and(|row| row.archived);
        if summary.archived {
            if previous.is_some_and(|row| !row.archived) {
                self.archived_count = self.archived_count.saturating_add(1);
            }
            self.rows.retain(|row| row.uid != summary.uid);
            if let Some(row) = self.archived_rows.iter_mut().find(|row| row.uid == summary.uid) {
                *row = summary;
            } else {
                let index = self.archived_rows.partition_point(|row| row.updated_ms > summary.updated_ms);
                self.archived_rows.insert(index, summary);
            }
        } else {
            if was_archived {
                self.archived_count = self.archived_count.saturating_sub(1);
                self.archived_rows.retain(|row| row.uid != summary.uid);
                if !self.has_archived() {
                    self.archived_open = false;
                    self.archived_loaded = false;
                    self.group_motion.remove(&None);
                }
            }
            if let Some(row) = self.rows.iter_mut().find(|row| row.uid == summary.uid) {
                *row = summary;
            } else {
                let index = self.rows.partition_point(|row| row.updated_ms > summary.updated_ms);
                self.rows.insert(index, summary);
            }
        }
        self.sync_order();
    }

    /// Sets the title of `uid` in place from a server event. Order and times stay.
    pub fn apply_title(&mut self, uid: &str, title: &str, meta_rev: u64) {
        if let Some(row) = self.rows.iter_mut().chain(&mut self.archived_rows).find(|row| row.uid == uid)
            && meta_rev >= row.meta_rev
        {
            row.title = title.to_owned();
            row.meta_rev = meta_rev;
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

    pub fn is_unread(&self, row: &SessionSummary, current: Option<&str>) -> bool {
        !row.archived
            && Some(row.uid.as_str()) != current
            && self.seen.get(&row.uid).is_some_and(|&seen| row.updated_ms > seen)
    }

    pub fn row_end(&self, row: &SessionSummary, current: Option<&str>) -> RowEnd {
        if row.archived {
            return RowEnd::Time;
        }
        match row.status {
            SessionStatus::AsksYou => RowEnd::AsksYou,
            SessionStatus::Running => RowEnd::Running,
            SessionStatus::Failed => RowEnd::Failed,
            SessionStatus::Idle if self.is_unread(row, current) => RowEnd::Unread,
            SessionStatus::Idle if row.running_jobs > 0 => RowEnd::Processes(row.running_jobs),
            SessionStatus::Idle => RowEnd::Time,
        }
    }

    /// Whether another session runs or waits, so the list should refresh by itself.
    pub fn has_live_rows(&self, current: Option<&str>) -> bool {
        self.rows.iter().any(|row| {
            row.running_jobs > 0 || (Some(row.uid.as_str()) != current
                && matches!(row.status, SessionStatus::AsksYou | SessionStatus::Running))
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
    pub(super) fn unarchive_session(
        &mut self,
        uid: &str,
        undo_revision: Option<u64>,
        intents: &mut Vec<ClientIntent>,
    ) {
        self.sessions.menu = None;
        let revision = match self.sessions.row(uid) {
            Some(row) => row.archived.then_some(row.meta_rev),
            None => undo_revision,
        };
        if let Some(expected_meta_rev) = revision {
            intents.push(ClientIntent::UpdateSession {
                session_uid: uid.to_owned(),
                expected_meta_rev,
                title: None,
                archived: Some(false),
                cwd: None,
            });
        }
    }

    /// Applies the archive flag to the open session before refreshing its workspace metadata.
    pub(crate) fn update_open_session_archive(&mut self, uid: &str, archived: bool) -> bool {
        if !archived && self.undo_toast.as_ref().is_some_and(|toast| {
            toast.action == "sessions:unarchive" && toast.payload == uid
        }) {
            self.undo_toast = None;
            self.archive_undo = None;
        }
        if let Some(session) = self.state.session.as_mut().filter(|session| session.uid == uid)
            && session.archived != archived
        {
            session.archived = archived;
            self.state.worktree_info = None;
            self.frame_intents.push(ClientIntent::FetchWorktreeInfo { session_uid: uid.to_owned() });
            return true;
        }
        false
    }

    pub(crate) fn apply_archive_event(&mut self, uid: &str, archived: bool, meta_rev: Option<u64>) {
        let previous = self.sessions.row(uid);
        if meta_rev.is_some_and(|rev| previous.is_some_and(|row| row.meta_rev > rev)) {
            return;
        }
        let row_changed = previous.is_some_and(|row| row.archived != archived);
        if !archived && let Some(mut restored) = previous.filter(|row| row.archived).cloned() {
            restored.archived = false;
            restored.meta_rev = meta_rev.unwrap_or_else(|| restored.meta_rev.saturating_add(1));
            self.sessions.apply_update(restored);
        }
        if self.update_open_session_archive(uid, archived) || row_changed {
            self.sessions.archive_changed();
        }
    }

    /// The `⌘K` rows for the current query: local matches and message hits.
    pub(crate) fn palette_list(&self) -> crate::palette::PaletteList {
        let project_cmds = self.composer.project_commands.clone();
        let items = {
            #[cfg(feature = "visual-fixture")]
            if self.demo.active && !self.demo.palette_items.is_empty() {
                self.demo.palette_items.clone()
            } else {
                crate::bridge::build_palette_items(&self.state, &self.sessions, &project_cmds, self.now_ms, self.hide_solo_slash())
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                crate::bridge::build_palette_items(&self.state, &self.sessions, &project_cmds, self.now_ms, self.hide_solo_slash())
            }
        };
        let mut items = items;
        if self.team.is_some() {
            items.retain(|item| !item.action.starts_with("branch:") && item.action != "composer:select_model"
                && !(item.action == "palette:slash" && matches!(item.payload.as_str(),
                    "/tree" | "/fork" | "/rewind" | "/handoff" | "/review" | "/btw" | "/plan" | "/memory")));
        }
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
        self.jump_to_node(session_uid, branch_id, node_id, intents);
    }

    pub(super) fn jump_to_node(&mut self, session_uid: String, branch_id: String, node_id: i64, intents: &mut Vec<ClientIntent>) {
        if self.global.route.is_some() {
            self.navigate_global(None, intents);
        }
        self.snap_motion();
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
                self.state.toast = Some(ToastMessage { text: MESSAGE_GONE.to_owned(), tone: ToastTone::Default });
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
        let sid = self.state.session.as_ref().map(|s| s.uid.clone()).unwrap_or_default();
        let bid = self.state.active_branch_id().unwrap_or("main").to_owned();
        if let Some(card) = fixture.btw {
            self.btw.ask(&sid, &bid, &card.question, None);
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
                tone: ToastTone::Success,
            });
        }
        if let Some((query, response)) = fixture.search {
            self.command_palette_open = true;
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
        use crate::stream::{StreamCard, TurnBlock};
        let turns = crate::bridge::build_stream_turns(&self.state, self.job_wall_ms());
        for turn in &turns {
            let Some(block) = turn.blocks.iter().position(|block| match block {
                TurnBlock::Images(image) => image.call_node_id == node_id,
                TurnBlock::Card(StreamCard::Command { call_node_id, .. }) => *call_node_id == node_id,
                _ => false,
            }).or_else(|| turn.blocks.iter().position(|block| {
                matches!(block, TurnBlock::Tool(tool) if tool.node_id == node_id)
            })) else { continue };
            if let Some(key) = self.reveal_locate_block(turn, block) { return Some(key); }
        }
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
        let turn = turns.iter().find(|turn| turn.node_id == turn_id)?;
        self.reveal_locate_block(turn, bi).or(Some((turn_id, -1)))
    }

    fn reveal_locate_block(&mut self, turn: &crate::stream::StreamTurn, bi: usize) -> Option<(i64, i64)> {
        use crate::stream::{TurnBlock, TurnPiece};
        for (p, piece) in crate::stream::layout_turn(turn).into_iter().enumerate() {
            let key = (turn.node_id, p as i64);
            match piece {
                TurnPiece::Block(b) | TurnPiece::Exposed(b) if b == bi => return Some(key),
                TurnPiece::Step { idx, narration, tail, .. } => {
                    if idx == bi || tail == Some(bi) {
                        return Some(key);
                    }
                    if narration.contains(&bi) {
                        let step = match turn.blocks.get(idx) {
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
                    self.fold.work.insert((turn.node_id, seg.ordinal));
                    return Some(key);
                }
                _ => {}
            }
        }
        None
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
    fn row_end_ranks_asks_you_running_failed_unread_processes_and_time() {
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
                row("f", 1, SessionStatus::Idle),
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
        view.rows.push(row("f", 1, SessionStatus::Idle));
        for row in &mut view.rows[..5] {
            row.running_jobs = 2;
        }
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
                RowEnd::Processes(2),
                RowEnd::Time
            ]
        );
        assert!(view.has_live_rows(Some("e")));
        let mut archived = view.rows[0].clone();
        archived.archived = true;
        assert_eq!(view.row_end(&archived, None), RowEnd::Time);
    }

    #[test]
    fn collapsing_reverses_without_a_jump_and_respects_reduced_motion() {
        let mut view = SessionListView::default();
        let key = Some("/repo");
        assert_eq!(view.group_progress(key, true, 100), 1.0);
        view.toggle_group(key, 100);
        let part = view.group_progress(key, false, 140);
        assert!((0.0..1.0).contains(&part));
        view.toggle_group(key, 140);
        assert_eq!(view.group_progress(key, true, 140), part);
        assert_eq!(view.group_progress(key, true, 140 + M_ENTER), 1.0);
        assert!(!view.groups_animating(140 + M_ENTER));
        view.reduced_motion = true;
        view.toggle_group(key, 400);
        assert_eq!(view.group_progress(key, false, 400), 0.0);
        assert!(!view.groups_animating(400));
    }
}
