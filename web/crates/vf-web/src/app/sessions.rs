//! The session list in the session sidebar: rows from `GET /v1/sessions`, grouped by workspace,
//! with rename and archive.

use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, GlassTier, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

use crate::ring0::display_title;
use crate::state::{SessionPage, SessionStatus, SessionSummary};

const ROW_H: f32 = 50.0;
const GROUP_H: f32 = 28.0;
const ROW_INSET: f32 = 8.0;
const MENU_ROW_H: f32 = 32.0;
/// Space below the last row, so it clears the rounded bottom of a drawer.
const LIST_BOTTOM_PAD: f32 = 16.0;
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
    fn sync_order(&mut self) {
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

/// Short age of `updated_ms` at `now_ms`: `now`, minutes, hours or days.
pub fn age_label(now_ms: u64, updated_ms: i64) -> String {
    let age_s = (now_ms as i64).saturating_sub(updated_ms).max(0) / 1000;
    match age_s {
        0..60 => "now".to_owned(),
        60..3600 => format!("{}m", age_s / 60),
        3600..86_400 => format!("{}h", age_s / 3600),
        _ => format!("{}d", age_s / 86_400),
    }
}

fn workspace_name(path: &str) -> &str {
    path.rsplit('/').find(|seg| !seg.is_empty()).unwrap_or(path)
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
pub fn render_session_list(
    view: &mut SessionListView,
    current: Option<&str>,
    active_team_id: Option<i64>,
    bounds: Rect,
    interactive: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    view.list_rect = bounds;
    let geom = theme.geometry();
    let ui = type_metrics(geom.text_base, TypeStep::Base);
    let meta = type_metrics(geom.text_base, TypeStep::Sm);
    let caption = type_metrics(geom.text_base, TypeStep::Xs);
    let c = |token: &str| theme.color(mode, token);
    scene.push_clip(bounds);
    if view.rows.is_empty() {
        if view.loaded || view.failed {
            let text = if view.failed {
                "Sessions could not be loaded."
            } else {
                "No sessions yet."
            };
            crate::ui::label(
                scene,
                bounds.x + 2.0 * ROW_INSET,
                bounds.y + 8.0,
                text,
                c("ink-3"),
                meta,
                FontWeight::Regular,
                (bounds.w - 4.0 * ROW_INSET).max(0.0),
            );
        }
        scene.pop_clip();
        return;
    }
    let x = bounds.x + ROW_INSET;
    let w = (bounds.w - 2.0 * ROW_INSET).max(0.0);
    view.max_scroll_y = (content_height(view, current) - bounds.h).max(0.0);
    view.scroll_y = view.scroll_y.clamp(0.0, view.max_scroll_y);
    let mut y = bounds.y - view.scroll_y;
    let mut menu_anchor = None;
    for (workspace, rows) in groups(view, current) {
        crate::ui::label(
            scene,
            x + 6.0,
            y + (GROUP_H - caption.line_height) * 0.5 + 2.0,
            workspace_name(workspace),
            c("ink-3"),
            caption,
            FontWeight::Medium,
            (w - 12.0).max(0.0),
        );
        y += GROUP_H;
        for row in rows {
            let rect = Rect::new(x, y, w, ROW_H);
            let selected = match (active_team_id, &row.team) {
                (Some(tid), Some(t)) => t.id == tid,
                (Some(_), None) => false,
                (None, _) => Some(row.uid.as_str()) == current,
            };
            if selected {
                scene.fill_rect(rect, c("bubble"), 14.0);
            } else if view.hovered_row.as_deref() == Some(row.uid.as_str()) {
                scene.fill_rect(rect, c("ink").faded(0.05), 14.0);
            }
            // `ink-3` is too faint on the selected row's `bubble` fill.
            let faint = c(if selected { "ink-2" } else { "ink-3" });
            let end = view.row_end(row, current);
            let show_more = interactive
                && (view.hovered_row.as_deref() == Some(row.uid.as_str())
                    || view.menu.as_deref() == Some(row.uid.as_str()));
            let end_w = render_row_end(
                end,
                show_more,
                row,
                Rect::new(rect.x, rect.y + 7.0, rect.w - 12.0, ui.line_height),
                view.loaded_at_ms,
                faint,
                theme,
                mode,
                measurer,
                scene,
            );
            let (title, placeholder) = display_title(&row.title, &row.uid, None);
            crate::ui::label(
                scene,
                rect.x + 12.0,
                rect.y + 7.0,
                title,
                if placeholder { faint } else { c("ink") },
                ui,
                FontWeight::Medium,
                (rect.w - 24.0 - end_w - 8.0).max(0.0),
            );
            let second = faint;
            let mut branch_w = 0.0;
            if row.branch_count > 1 {
                let count = row.branch_count.to_string();
                let count_w = measurer.measure_width(&count, meta.size, false);
                branch_w = count_w + 16.0;
                let bx = rect.x + rect.w - 12.0 - branch_w;
                scene.icon(
                    IconId::Branch,
                    Rect::new(
                        bx,
                        rect.y + 26.0 + (meta.line_height - 12.0) * 0.5,
                        12.0,
                        12.0,
                    ),
                    second,
                    ICON_STROKE,
                );
                crate::ui::label(
                    scene,
                    bx + 14.0,
                    rect.y + 26.0,
                    count,
                    second,
                    meta,
                    FontWeight::Regular,
                    count_w + 2.0,
                );
            }
            let second_line = if let Some(team) = &row.team {
                let count = if team.members == 1 {
                    "1 member".to_owned()
                } else {
                    format!("{} members", team.members)
                };
                match (
                    team.last_from.as_deref().filter(|s| !s.is_empty()),
                    row.preview.is_empty(),
                ) {
                    (Some(who), false) => format!("{count} · {who}: {}", row.preview),
                    (Some(who), true) => format!("{count} · {who}"),
                    (None, false) => format!("{count} · {}", row.preview),
                    (None, true) => count,
                }
            } else {
                row.preview.clone()
            };
            if !second_line.is_empty() {
                crate::ui::label(
                    scene,
                    rect.x + 12.0,
                    rect.y + 26.0,
                    second_line,
                    second,
                    meta,
                    FontWeight::Regular,
                    (rect.w - 24.0 - branch_w - if branch_w > 0.0 { 8.0 } else { 0.0 }).max(0.0),
                );
            }
            if interactive {
                if show_more {
                    let more = Rect::new(rect.x + rect.w - 34.0, rect.y + 4.0, 28.0, 24.0);
                    if view.menu.as_deref() == Some(row.uid.as_str()) {
                        menu_anchor = Some((row.uid.clone(), more));
                    }
                    scene.push_hit(row_hit(rect, &row.uid));
                    scene.push_hit(HitRegion {
                        id: format!("sessions:more:{}", row.uid),
                        rect: more,
                        cursor: CursorKind::Pointer,
                        action: "sessions:menu".to_owned(),
                        payload: row.uid.clone(),
                    });
                } else {
                    scene.push_hit(row_hit(rect, &row.uid));
                }
            }
            y += ROW_H + 2.0;
        }
        y += 6.0;
    }
    scene.pop_clip();
    if let Some((uid, anchor)) = menu_anchor {
        render_row_menu(&uid, anchor, bounds, theme, mode, scene);
    }
}

fn row_hit(rect: Rect, uid: &str) -> HitRegion {
    HitRegion {
        id: format!("sessions:row:{uid}"),
        rect,
        cursor: CursorKind::Pointer,
        action: "sessions:open".to_owned(),
        payload: uid.to_owned(),
    }
}

/// Draws the end of the first line and returns its width.
#[allow(clippy::too_many_arguments)]
fn render_row_end(
    end: RowEnd,
    show_more: bool,
    row: &SessionSummary,
    line: Rect,
    now_ms: u64,
    faint: vf_gpui::theme::Color,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> f32 {
    let geom = theme.geometry();
    let caption = type_metrics(geom.text_base, TypeStep::Xs);
    let c = |token: &str| theme.color(mode, token);
    let right = line.x + line.w;
    let icon_y = line.y + (line.h - 14.0) * 0.5;
    if show_more {
        scene.icon(
            IconId::More,
            Rect::new(right - 22.0 + 2.0, icon_y - 1.0, 16.0, 16.0),
            c("ink-2"),
            ICON_STROKE,
        );
        return 24.0;
    }
    // Status words stay in `ink-2`: on `canvas` and `bubble` only the icons carry the color.
    let (icon, tone, word) = match end {
        RowEnd::AsksYou => (Some(IconId::Warning), "warn", "Asks you"),
        RowEnd::Running => (None, "accent", "Running"),
        RowEnd::Failed => (Some(IconId::X), "err", "Failed"),
        RowEnd::Unread => {
            scene.fill_rect(
                Rect::new(right - 8.0, line.y + (line.h - 8.0) * 0.5, 8.0, 8.0),
                c("accent"),
                4.0,
            );
            return 12.0;
        }
        RowEnd::Time => {
            let text = age_label(now_ms, row.updated_ms);
            let w = measurer.measure_width(&text, caption.size, false);
            crate::ui::label(
                scene,
                right - w,
                line.y + (line.h - caption.line_height) * 0.5,
                text,
                faint,
                caption,
                FontWeight::Regular,
                w + 2.0,
            );
            return w;
        }
    };
    let word_w = measurer.measure_weighted(word, caption.size, false, FontWeight::Medium);
    let total = 14.0 + 4.0 + word_w;
    let x = right - total;
    match icon {
        Some(id) => scene.icon(id, Rect::new(x, icon_y, 14.0, 14.0), c(tone), ICON_STROKE),
        None => scene.spinner(x + 7.0, icon_y + 7.0, 5.0, c(tone), 40.0),
    }
    crate::ui::label(
        scene,
        x + 18.0,
        line.y + (line.h - caption.line_height) * 0.5,
        word,
        c("ink-2"),
        caption,
        FontWeight::Medium,
        word_w + 2.0,
    );
    total
}

fn render_row_menu(
    uid: &str,
    anchor: Rect,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let ui = type_metrics(geom.text_base, TypeStep::Base);
    let w = 168.0_f32.min(bounds.w - 16.0);
    let h = 8.0 + 2.0 * MENU_ROW_H;
    let x = (anchor.x + anchor.w - w).max(bounds.x + 8.0);
    let below = anchor.y + anchor.h + 4.0;
    let y = if below + h <= bounds.y + bounds.h {
        below
    } else {
        anchor.y - 4.0 - h
    };
    let rect = Rect::new(x, y, w, h);
    scene.glass(rect, geom.radius_card, GlassTier::Thick);
    scene.push_hit(HitRegion {
        id: "sessions:menu_bg".to_owned(),
        rect,
        cursor: CursorKind::Default,
        action: "sessions:noop".to_owned(),
        payload: String::new(),
    });
    for (idx, (icon, label, action)) in [
        (IconId::Pencil, "Rename", "sessions:rename"),
        (IconId::Box, "Archive", "sessions:archive"),
    ]
    .into_iter()
    .enumerate()
    {
        let row = Rect::new(
            rect.x + 4.0,
            rect.y + 4.0 + idx as f32 * MENU_ROW_H,
            rect.w - 8.0,
            MENU_ROW_H,
        );
        scene.icon(
            icon,
            Rect::new(row.x + 10.0, row.y + 8.0, 16.0, 16.0),
            theme.color(mode, "ink-2"),
            ICON_STROKE,
        );
        crate::ui::label(
            scene,
            row.x + 34.0,
            row.y + (row.h - ui.line_height) * 0.5,
            label,
            theme.color(mode, "ink"),
            ui,
            FontWeight::Medium,
            row.w - 40.0,
        );
        scene.push_hit(HitRegion {
            id: format!("{action}:{uid}"),
            rect: row,
            cursor: CursorKind::Pointer,
            action: action.to_owned(),
            payload: uid.to_owned(),
        });
    }
}

/// Height of every group and row, with the space below the last row.
fn content_height(view: &SessionListView, current: Option<&str>) -> f32 {
    groups(view, current)
        .iter()
        .map(|(_, rows)| GROUP_H + rows.len() as f32 * (ROW_H + 2.0) + 6.0)
        .sum::<f32>()
        + LIST_BOTTOM_PAD
}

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
        assert_eq!(age_label(3_700_000, 100_000), "1h");
        assert_eq!(age_label(30_000, 0), "now");
    }
}
