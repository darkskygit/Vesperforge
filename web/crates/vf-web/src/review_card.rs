//! Review findings drawn on the Changes drawer (design system section 16): the review key in the
//! drawer head, the dots in the line number gutter, the count on a file card head and the finding
//! cards under their lines.

use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::review::{
    ReviewFinding, ReviewFindingStatus, ReviewSeverity, ReviewStatus, ReviewView,
};

use crate::inspector::ChangedFileSummary;
use crate::tokens::{M_ENTER, M_EXIT, Palette2026, R_CARD, R_CHIP, RectExt, TypeRole};
use crate::ui::{hit, hit_with_tooltip, inert_with_tooltip};

/// Text lines a finding card shows before `+N lines`, on a wide and a narrow drawer.
const CARD_LINES: usize = 6;
const CARD_LINES_NARROW: usize = 4;
const CARD_PAD_Y: f32 = 8.0;
const CARD_PAD_LEFT: f32 = 14.0;
/// Right inset of the card text: the padding and the two 24 px keys, so the keys never cover a
/// word whether they show or not.
const CARD_PAD_RIGHT: f32 = 12.0 + 24.0 + 4.0 + 24.0;
const CARD_LINE_H: f32 = 18.0;

/// Browser side state of the review on screen.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReviewUi {
    /// A start request is in flight.
    pub starting: bool,
    /// The review this page saw running, so its end shows its result once.
    pub watch: Option<String>,
    /// Findings whose card a click on their gutter dot folded away.
    pub collapsed: BTreeSet<String>,
    /// Findings whose card shows its whole text.
    pub expanded: BTreeSet<String>,
    /// Finding changes the server has not answered yet: the latest change's number and status
    /// by finding. Every review the page takes in keeps these statuses until they settle.
    pub pending_findings: BTreeMap<String, (u64, ReviewFindingStatus)>,
    /// Number of the last finding change sent.
    pub finding_seq: u64,
    /// A read of the review is in flight.
    pub fetching: bool,
    /// The finding the drawer keys act on.
    pub focus: Option<String>,
    /// Where the drawer scrolls on its next frame.
    pub scroll: Option<ReviewScroll>,
    /// When each finding arrived, for its card to open. Zero draws it open at once.
    pub seen: BTreeMap<String, u64>,
    /// When each finding was dismissed here, for its card to close.
    pub dismissed_at: BTreeMap<String, u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReviewScroll {
    /// The first finding, once a review ends with the drawer at its top.
    First,
    /// A finding the keys moved to.
    Finding(String),
}

/// What the review key in the Changes drawer head shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewKey {
    /// No changes, so no key.
    Hidden,
    Ready,
    /// A run of the session is changing the diff.
    Busy,
    Running,
    /// The last review of this diff found nothing.
    Clean,
    /// The last review of this diff found nothing but read only part of it.
    Partial,
}

/// One finding with how far its card is open (`0` closed, `1` open).
#[derive(Clone, Copy, Debug)]
pub struct ReviewItem<'a> {
    pub finding: &'a ReviewFinding,
    pub open: f32,
}

/// The findings of the review placed over the current changes.
#[derive(Clone, Debug, Default)]
pub struct ReviewOverlay<'a> {
    /// Findings without a file in the changes, drawn above the first file card.
    pub general: Vec<ReviewItem<'a>>,
    /// Findings by file, each sorted by line with file level findings first.
    pub files: BTreeMap<&'a str, Vec<ReviewItem<'a>>>,
    pub collapsed: Option<&'a BTreeSet<String>>,
    pub expanded: Option<&'a BTreeSet<String>>,
    pub focus: Option<&'a str>,
}

impl<'a> ReviewOverlay<'a> {
    pub fn file(&self, path: &str) -> &[ReviewItem<'a>] {
        self.files.get(path).map_or(&[], Vec::as_slice)
    }

    /// Whether `path` has a finding that still counts.
    pub fn file_has_findings(&self, path: &str) -> bool {
        self.file(path).iter().any(|item| counts(item.finding))
    }

    /// Finding ids in the order the drawer shows them.
    pub fn ordered_ids(&self, changes: &[ChangedFileSummary]) -> Vec<&'a str> {
        let mut ids: Vec<&str> = self
            .general
            .iter()
            .filter(|i| counts(i.finding))
            .map(|i| i.finding.id.as_str())
            .collect();
        for file in changes {
            ids.extend(
                self.file(&file.path)
                    .iter()
                    .filter(|i| counts(i.finding))
                    .map(|i| i.finding.id.as_str()),
            );
        }
        ids
    }

    pub fn is_empty(&self) -> bool {
        self.general.is_empty() && self.files.values().all(Vec::is_empty)
    }
}

/// A finding a person did not dismiss.
fn counts(finding: &ReviewFinding) -> bool {
    finding.status != ReviewFindingStatus::Dismissed
}

/// Whether a finding still describes the diff on screen: a file finding drops once the file's
/// diff hash changed or the file has no changes left. Without a diff nothing is dropped.
pub fn is_current(finding: &ReviewFinding, hashes: Option<&BTreeMap<String, String>>) -> bool {
    match (&finding.path, &finding.file_diff_hash, hashes) {
        (Some(path), _, Some(hashes)) => hashes.get(path) == finding.file_diff_hash.as_ref(),
        _ => true,
    }
}

/// The findings a person still sees: current and not dismissed.
pub fn live_findings<'a>(
    review: &'a ReviewView,
    hashes: Option<&'a BTreeMap<String, String>>,
) -> impl Iterator<Item = &'a ReviewFinding> + 'a {
    review
        .findings
        .iter()
        .filter(move |f| counts(f) && is_current(f, hashes))
}

fn open_factor(start: u64, now_ms: u64, duration: u64, reduced_motion: bool) -> f32 {
    if reduced_motion || start == 0 {
        return 1.0;
    }
    let t = (now_ms.saturating_sub(start) as f32 / duration as f32).clamp(0.0, 1.0);
    1.0 - (1.0 - t).powi(3)
}

/// Places the findings of `review` over `changes`.
pub fn build_overlay<'a>(
    review: Option<&'a ReviewView>,
    hashes: Option<&'a BTreeMap<String, String>>,
    changes: &[ChangedFileSummary],
    ui: &'a ReviewUi,
    now_ms: u64,
    reduced_motion: bool,
) -> ReviewOverlay<'a> {
    let mut overlay = ReviewOverlay {
        collapsed: Some(&ui.collapsed),
        expanded: Some(&ui.expanded),
        focus: ui.focus.as_deref(),
        ..Default::default()
    };
    let Some(review) = review else {
        return overlay;
    };
    for finding in &review.findings {
        if !is_current(finding, hashes) {
            continue;
        }
        let open = if finding.status == ReviewFindingStatus::Dismissed {
            match ui.dismissed_at.get(&finding.id) {
                Some(&at) if !reduced_motion && now_ms < at.saturating_add(M_EXIT) => {
                    1.0 - open_factor(at, now_ms, M_EXIT, false)
                }
                _ => continue,
            }
        } else {
            let seen = ui.seen.get(&finding.id).copied().unwrap_or(0);
            open_factor(seen, now_ms, M_ENTER, reduced_motion)
        };
        let item = ReviewItem { finding, open };
        match finding.path.as_deref() {
            Some(path) if changes.iter().any(|f| f.path == path) => {
                overlay.files.entry(path).or_default().push(item);
            }
            _ => overlay.general.push(item),
        }
    }
    for items in overlay.files.values_mut() {
        items.sort_by_key(|i| i.finding.line.map_or(0, |l| u64::from(l) + 1));
    }
    overlay
}

/// Whether a card is still opening or closing.
pub fn is_animating(ui: &ReviewUi, now_ms: u64) -> bool {
    ui.seen.values().any(|&at| at != 0 && now_ms < at.saturating_add(M_ENTER))
        || ui.dismissed_at.values().any(|&at| now_ms < at.saturating_add(M_EXIT))
}

/// The key for a review against the diff on screen.
pub fn review_key(
    review: Option<&ReviewView>,
    hashes: Option<&BTreeMap<String, String>>,
    has_changes: bool,
    starting: bool,
    run_busy: bool,
) -> ReviewKey {
    let running = starting || review.is_some_and(|r| r.status == ReviewStatus::Running);
    if running {
        return ReviewKey::Running;
    }
    if !has_changes {
        return ReviewKey::Hidden;
    }
    if run_busy {
        return ReviewKey::Busy;
    }
    match review {
        Some(r) if r.status == ReviewStatus::Completed && hashes.is_none_or(|h| *h == r.file_hashes) => {
            if r.diff_truncated {
                ReviewKey::Partial
            } else if r.findings.is_empty() {
                ReviewKey::Clean
            } else {
                ReviewKey::Ready
            }
        }
        _ => ReviewKey::Ready,
    }
}

fn severity_color(pal: &Palette2026, severity: ReviewSeverity) -> vf_gpui::theme::Color {
    match severity {
        ReviewSeverity::Issue => pal.amber_dot,
        ReviewSeverity::Suggestion => pal.fg3,
    }
}

/// The 28 px review key. `hovered` is the hit under the pointer.
pub fn draw_review_key(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    rect: Rect,
    key: ReviewKey,
    can_cancel: bool,
    hovered: Option<&str>,
    now_ms: u64,
    reduced_motion: bool,
) {
    let icon_r = Rect::new(rect.x + 6.0, rect.y + 6.0, 16.0, 16.0);
    let hover_bg = |scene: &mut SceneBuilder, id: &str| {
        let motion = scene.motion(id);
        if motion.hover > 0.0 {
            scene.fill_rect(rect, pal.hover.faded(motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(id);
    };
    match key {
        ReviewKey::Hidden => {}
        ReviewKey::Running => {
            let over = hovered == Some("review:cancel") || scene.motion("review:cancel").hover > 0.0;
            if can_cancel {
                hover_bg(scene, "review:cancel");
            }
            if can_cancel && over {
                scene.icon(IconId::Stop, icon_r, pal.fg2, ICON_STROKE);
            } else {
                let phase = if reduced_motion {
                    0.0
                } else {
                    ((now_ms as f32 / 900.0) * 360.0) % 360.0
                };
                scene.spinner(rect.x + 14.0, rect.y + 14.0, 5.5, pal.accent, phase);
            }
            if can_cancel {
                hit_with_tooltip(scene, rect, "review:cancel", "", "Stop review", None);
            } else {
                inert_with_tooltip(scene, rect, "review:starting", "review:starting", "Review changes");
            }
        }
        ReviewKey::Busy => {
            scene.icon(IconId::CheckCircle, icon_r, pal.fg2.faded(0.4), ICON_STROKE);
            inert_with_tooltip(scene, rect, "review:busy", "review:busy", "Running");
        }
        ReviewKey::Ready | ReviewKey::Clean | ReviewKey::Partial => {
            hover_bg(scene, "review:start");
            let color = if key == ReviewKey::Clean { pal.green } else { pal.fg2 };
            scene.icon(IconId::CheckCircle, icon_r, color, ICON_STROKE);
            let label = if key == ReviewKey::Partial {
                "Review covered part of the diff"
            } else {
                "Review changes"
            };
            hit_with_tooltip(scene, rect, "review:start", "", label, Some("r"));
        }
    }
}

/// Draws `● N` for the findings of a file card ending at `rx` and gives the new right edge.
pub fn draw_file_count(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    items: &[ReviewItem<'_>],
    rx: f32,
    cy: f32,
) -> f32 {
    let live: Vec<&ReviewFinding> = items.iter().map(|i| i.finding).filter(|f| counts(f)).collect();
    if live.is_empty() {
        return rx;
    }
    let tm = TypeRole::mono_meta();
    let n = live.len().to_string();
    let nw = measurer.measure_width(&n, tm.size, true);
    let issue = live.iter().any(|f| f.severity == ReviewSeverity::Issue);
    let color = if issue { pal.amber_dot } else { pal.fg3 };
    let tx = rx - nw;
    scene.text(tx, cy - tm.line_height * 0.5, &n, pal.fg2, tm.size, tm.line_height, true, FontWeight::Regular, false, None);
    let dot_cx = tx - 4.0 - 3.0;
    scene.fill_rect(Rect::new(dot_cx - 3.0, cy - 3.0, 6.0, 6.0), color, 3.0);
    dot_cx - 3.0 - 10.0
}

/// The 6 px dot in the gutter of a line with findings. A click folds or opens their cards.
pub fn draw_gutter_dot(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    gutter_x: f32,
    row_y: f32,
    row_h: f32,
    findings: &[&ReviewFinding],
) {
    if findings.is_empty() {
        return;
    }
    let issue = findings.iter().any(|f| f.severity == ReviewSeverity::Issue);
    let color = if issue { pal.amber_dot } else { pal.fg3 };
    let steered = findings.iter().all(|f| f.status == ReviewFindingStatus::Steered);
    let cy = row_y + row_h * 0.5;
    let dot = Rect::new(gutter_x + 3.0, cy - 3.0, 6.0, 6.0);
    if steered {
        scene.stroke_rect(dot, color, 1.0, 3.0, false);
    } else {
        scene.fill_rect(dot, color, 3.0);
    }
    let ids: Vec<&str> = findings.iter().map(|f| f.id.as_str()).collect();
    hit(scene, Rect::new(gutter_x, row_y, 14.0, row_h), "review:toggle", ids.join(","));
}

/// Card text wrapped to its width: the lines it shows and how many it hides.
#[derive(Clone, Debug, PartialEq)]
pub struct CardLayout {
    pub label: Option<String>,
    pub lines: Vec<String>,
    pub hidden: usize,
    pub h: f32,
}

/// Wraps a finding into a card `w` wide. `label` names the place of a finding drawn away from
/// its file.
pub fn card_layout(
    measurer: &dyn TextMeasurer,
    finding: &ReviewFinding,
    w: f32,
    narrow: bool,
    expanded: bool,
    label: Option<String>,
) -> CardLayout {
    let tm = TypeRole::Ui.metrics();
    let max_w = (w - CARD_PAD_LEFT - CARD_PAD_RIGHT).max(40.0);
    let mut all = Vec::new();
    for para in finding.body.trim().split('\n') {
        let para = para.trim_end();
        if para.trim().is_empty() {
            if !all.is_empty() {
                all.push(String::new());
            }
            continue;
        }
        all.extend(crate::pause_card::wrap_lines(measurer, para, tm.size, FontWeight::Regular, max_w, usize::MAX));
    }
    while all.last().is_some_and(String::is_empty) {
        all.pop();
    }
    let limit = if narrow { CARD_LINES_NARROW } else { CARD_LINES };
    let (lines, hidden) = if expanded || all.len() <= limit {
        (all, 0)
    } else {
        let keep = limit - 1;
        let hidden = all.len() - keep;
        all.truncate(keep);
        (all, hidden)
    };
    let rows = lines.len() + usize::from(hidden > 0) + usize::from(label.is_some());
    let h = 2.0 + CARD_PAD_Y * 2.0 + rows.max(1) as f32 * CARD_LINE_H;
    CardLayout { label, lines, hidden, h }
}

/// Draws one finding card at `rect`, whose height is the layout's times how far it is open.
#[allow(clippy::too_many_arguments)]
pub fn draw_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    rect: Rect,
    finding: &ReviewFinding,
    layout: &CardLayout,
    focused: bool,
    narrow: bool,
    hovered: Option<&str>,
    rounded: bool,
) {
    let radius = if rounded { R_CARD } else { 0.0 };
    let card_id = format!("review:focus:{}", finding.id);
    let steer_id = format!("review:steer:{}", finding.id);
    let dismiss_id = format!("review:dismiss:{}", finding.id);
    let over = [card_id.as_str(), steer_id.as_str(), dismiss_id.as_str()]
        .iter()
        .any(|id| hovered == Some(*id) || scene.motion(id).hover > 0.0);
    scene.push_clip(rect);
    scene.fill_rect(rect, pal.raised, radius);
    if focused {
        scene.fill_rect(rect, pal.hover, radius);
    }
    if rounded {
        scene.stroke_rect(rect, pal.line, 1.0, radius, false);
    } else {
        scene.line(rect.x, rect.y + 0.5, rect.right(), rect.y + 0.5, pal.line, 1.0);
        let full_bottom = rect.y + layout.h - 0.5;
        scene.line(rect.x, full_bottom, rect.right(), full_bottom, pal.line, 1.0);
    }
    let bar_inset = if rounded { R_CARD * 0.5 } else { 1.0 };
    scene.fill_rect(
        Rect::new(rect.x + if rounded { 1.0 } else { 0.0 }, rect.y + bar_inset, 2.0, (layout.h - bar_inset * 2.0).max(1.0)),
        severity_color(pal, finding.severity),
        0.0,
    );
    // The card itself is the focus target, under its keys.
    hit(scene, rect, "review:focus", finding.id.clone());

    let tm = TypeRole::Ui.metrics();
    let meta = TypeRole::mono_meta();
    let text_color = if finding.status == ReviewFindingStatus::Steered { pal.fg2 } else { pal.fg1 };
    let tx = rect.x + CARD_PAD_LEFT;
    let mut ty = rect.y + 1.0 + CARD_PAD_Y;
    if let Some(label) = &layout.label {
        scene.text(tx, ty + 1.0, label, pal.fg3, meta.size, meta.line_height, true, FontWeight::Regular, false, Some((rect.w - CARD_PAD_LEFT - CARD_PAD_RIGHT).max(20.0)));
        ty += CARD_LINE_H;
    }
    for line in &layout.lines {
        if !line.is_empty() {
            scene.text(tx, ty, line, text_color, tm.size, tm.line_height, false, FontWeight::Regular, false, None);
        }
        ty += CARD_LINE_H;
    }
    if layout.hidden > 0 {
        let more = format!("+{}", crate::tokens::counted(layout.hidden, "line"));
        scene.text(tx, ty + 1.0, &more, pal.fg3, meta.size, meta.line_height, true, FontWeight::Regular, false, None);
        hit(scene, Rect::new(rect.x, ty, (rect.w - CARD_PAD_RIGHT).max(0.0), CARD_LINE_H), "review:more", finding.id.clone());
    }

    // A touch screen has no hover, so a narrow drawer always shows the keys in their reserved
    // space.
    if over || focused || narrow {
        let by = rect.y + layout.h - 4.0 - 24.0;
        let dismiss = Rect::new(rect.right() - 8.0 - 24.0, by, 24.0, 24.0);
        let steer = Rect::new(dismiss.x - 4.0 - 24.0, by, 24.0, 24.0);
        for (r, icon, action, id, label, keycap) in [
            (steer, IconId::ArrowUp, "review:steer", &steer_id, "Steer", "↵"),
            (dismiss, IconId::X, "review:dismiss", &dismiss_id, "Dismiss", "⌫"),
        ] {
            let motion = scene.motion(id);
            if motion.hover > 0.0 {
                scene.fill_rect(r, pal.hover.faded(motion.hover), R_CHIP);
            }
            scene.mark_hit_styled(id);
            scene.icon(icon, Rect::new(r.x + 5.0, r.y + 5.0, 14.0, 14.0), pal.fg2, ICON_STROKE);
            hit_with_tooltip(scene, r, action, finding.id.clone(), label, Some(keycap));
        }
    }
    scene.pop_clip();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finding(id: &str, path: Option<&str>, line: Option<u32>, hash: Option<&str>) -> ReviewFinding {
        ReviewFinding {
            id: id.to_owned(),
            severity: ReviewSeverity::Issue,
            path: path.map(str::to_owned),
            line,
            end_line: None,
            body: "The delay doubles without a cap.".to_owned(),
            file_diff_hash: hash.map(str::to_owned),
            status: ReviewFindingStatus::Open,
        }
    }

    fn review(status: ReviewStatus, findings: Vec<ReviewFinding>, truncated: bool) -> ReviewView {
        ReviewView {
            review_id: "r1".to_owned(),
            status,
            model: "mock-1".to_owned(),
            base: None,
            error: None,
            started_ms: 1,
            ended_ms: None,
            findings,
            file_hashes: BTreeMap::from([("src/net.rs".to_owned(), "h1".to_owned())]),
            diff_truncated: truncated,
        }
    }

    fn file(path: &str) -> ChangedFileSummary {
        ChangedFileSummary {
            path: path.to_owned(),
            status_char: 'M',
            added: 1,
            removed: 0,
            binary: false,
            truncated: false,
            has_revert: false,
            preview_lines: Vec::new(),
        }
    }

    #[test]
    fn findings_drop_when_their_file_diff_hash_changes_or_the_file_has_no_changes() {
        let current = BTreeMap::from([("src/net.rs".to_owned(), "h1".to_owned())]);
        let changed = BTreeMap::from([("src/net.rs".to_owned(), "h2".to_owned())]);
        let gone = BTreeMap::new();
        let f = finding("a", Some("src/net.rs"), Some(42), Some("h1"));
        let general = finding("b", None, None, None);
        let unhashed = finding("c", Some("src/net.rs"), Some(1), None);
        assert!(!is_current(&unhashed, Some(&current)));
        assert!(is_current(&finding("d", Some("README.md"), None, None), Some(&current)));
        for (hashes, file_kept) in [(Some(&current), true), (Some(&changed), false), (Some(&gone), false), (None, true)] {
            assert_eq!(is_current(&f, hashes), file_kept);
            assert!(is_current(&general, hashes));
        }
    }

    #[test]
    fn the_overlay_puts_file_findings_on_their_file_and_the_rest_above_the_list() {
        let r = review(
            ReviewStatus::Running,
            vec![
                finding("late", Some("src/net.rs"), Some(42), Some("h1")),
                finding("file", Some("src/net.rs"), None, Some("h1")),
                finding("none", None, None, None),
                finding("other", Some("README.md"), Some(3), None),
            ],
            false,
        );
        let ui = ReviewUi::default();
        let changes = [file("src/net.rs")];
        let overlay = build_overlay(Some(&r), Some(&r.file_hashes), &changes, &ui, 10, false);
        let ids: Vec<&str> = overlay.file("src/net.rs").iter().map(|i| i.finding.id.as_str()).collect();
        assert_eq!(ids, ["file", "late"]);
        let general: Vec<&str> = overlay.general.iter().map(|i| i.finding.id.as_str()).collect();
        assert_eq!(general, ["none", "other"]);
        assert_eq!(overlay.ordered_ids(&changes), ["none", "other", "file", "late"]);
    }

    #[test]
    fn the_review_key_follows_the_review_and_the_diff() {
        let hashes = BTreeMap::from([("src/net.rs".to_owned(), "h1".to_owned())]);
        let moved = BTreeMap::from([("src/net.rs".to_owned(), "h9".to_owned())]);
        let clean = review(ReviewStatus::Completed, Vec::new(), false);
        let partial = review(ReviewStatus::Completed, Vec::new(), true);
        let running = review(ReviewStatus::Running, Vec::new(), false);
        let found = review(ReviewStatus::Completed, vec![finding("a", Some("src/net.rs"), Some(1), Some("h1"))], false);
        let found_partial = review(ReviewStatus::Completed, vec![finding("a", Some("src/net.rs"), Some(1), Some("h1"))], true);
        let cases = [
            (None, Some(&hashes), false, false, false, ReviewKey::Hidden),
            (None, Some(&hashes), true, false, false, ReviewKey::Ready),
            (None, Some(&hashes), true, true, false, ReviewKey::Running),
            (Some(&running), Some(&hashes), true, false, true, ReviewKey::Running),
            (None, Some(&hashes), true, false, true, ReviewKey::Busy),
            (Some(&clean), Some(&hashes), true, false, false, ReviewKey::Clean),
            (Some(&clean), Some(&moved), true, false, false, ReviewKey::Ready),
            (Some(&partial), Some(&hashes), true, false, false, ReviewKey::Partial),
            (Some(&found), Some(&hashes), true, false, false, ReviewKey::Ready),
            (Some(&found_partial), Some(&hashes), true, false, false, ReviewKey::Partial),
        ];
        for (review, hashes, has_changes, starting, busy, want) in cases {
            assert_eq!(review_key(review, hashes, has_changes, starting, busy), want);
        }
    }

    #[test]
    fn dismissed_cards_close_and_new_cards_open_over_their_motion_time() {
        let mut dismissed = finding("b", None, None, None);
        dismissed.status = ReviewFindingStatus::Dismissed;
        let r = review(ReviewStatus::Running, vec![finding("a", None, None, None), dismissed], false);
        let mut ui = ReviewUi::default();
        ui.seen.insert("a".to_owned(), 100);
        ui.dismissed_at.insert("b".to_owned(), 100);
        let at = |now: u64, reduced: bool| -> Vec<(String, f32)> {
            build_overlay(Some(&r), None, &[], &ui, now, reduced)
                .general
                .iter()
                .map(|i| (i.finding.id.clone(), i.open))
                .collect()
        };
        assert_eq!(at(100, false), [("a".to_owned(), 0.0), ("b".to_owned(), 1.0)]);
        assert_eq!(at(100 + M_ENTER, false), [("a".to_owned(), 1.0)]);
        assert_eq!(at(100, true), [("a".to_owned(), 1.0)]);
        assert!(is_animating(&ui, 150) && !is_animating(&ui, 100 + M_ENTER));
    }
}
