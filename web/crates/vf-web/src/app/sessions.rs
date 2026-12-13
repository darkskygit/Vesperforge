//! The session list in the session sidebar: rows from `GET /v1/sessions`, grouped by workspace,
//! with rename and archive.

use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::layout::Rect;

use crate::state::{SessionPage, SessionStatus, SessionSummary};

const ROW_H: f32 = 50.0;
const GROUP_H: f32 = 28.0;
const ROW_INSET: f32 = 8.0;
/// Space below the last row, so it clears the rounded bottom of a drawer.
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



/// Rows grouped by workspace in first-shown order. The open session's group comes first.
fn groups<'a>(
    view: &'a SessionListView,
    current: Option<&str>,
) -> Vec<(&'a str, Vec<&'a SessionSummary>)> {
    let mut out: Vec<(&str, Vec<&SessionSummary>)> = Vec::new();
    for uid in &view.order {
        let Some(row) = view.row(uid) else {
            continue;
        };
        match out.iter_mut().find(|(ws, _)| *ws == row.workspace.as_str()) {
            Some((_, rows)) => rows.push(row),
            None => out.push((row.workspace.as_str(), vec![row])),
        }
    }
    if let Some(at) = current.and_then(|uid| {
        out.iter()
            .position(|(_, rows)| rows.iter().any(|row| row.uid == uid))
    }) {
        let group = out.remove(at);
        out.insert(0, group);
    }
    out
}

/// Renders the list inside `bounds` and records where it is for hover tracking.
#[allow(clippy::too_many_arguments)]


/// Draws the end of the first line and returns its width.
#[allow(clippy::too_many_arguments)]



/// Rectangle of the title line of `uid`, for the rename field.
pub fn title_rect(view: &SessionListView, current: Option<&str>, uid: &str) -> Option<Rect> {
    let bounds = view.list_rect;
    let mut y = bounds.y - view.scroll_y;
    for (_, rows) in groups(view, current) {
        y += GROUP_H;
        for row in rows {
            if row.uid == uid {
                return Some(Rect::new(
                    bounds.x + ROW_INSET + 8.0,
                    y + 4.0,
                    bounds.w - 2.0 * ROW_INSET - 16.0,
                    24.0,
                ));
            }
            y += ROW_H + 2.0;
        }
        y += 6.0;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(uid: &str, updated_ms: i64, status: SessionStatus) -> SessionSummary {
        SessionSummary {
            uid: uid.to_owned(),
            workspace: "/work/demo".to_owned(),
            title: format!("Task {uid}"),
            archived: false,
            meta_rev: 1,
            branch_count: 1,
            preview: String::new(),
            status,
            updated_ms,
            team: None,
        }
    }

    #[test]
    fn row_end_ranks_asks_you_over_running_failed_unread_and_time() {
        let mut view = SessionListView::default();
        let page = |rows| SessionPage {
            sessions: rows,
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
