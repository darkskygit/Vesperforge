//! Controlled file rollback (design system section 15): the review dialog and compare drawer,
//! their keyboard contract, the "What happens" sentences and the record card of the transcript.

use std::collections::BTreeMap;

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HOST_SAFE_BOTTOM, HitHoverStyle, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::{
    TextMeasurer, TextRun, TypeMetrics, TypeStep, truncate_middle, type_metrics, wrap_text_runs,
};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};
use vf_harness_proto::rollback::{
    FileRollbackBlocked, FileRollbackChange, FileRollbackChoice, FileRollbackConflict,
    FileRollbackDiff, FileRollbackDiffLine, FileRollbackFileRow, FileRollbackFileState,
    FileRollbackImage, FileRollbackMeta, FileRollbackOutcome, FileRollbackPlan,
    FileRollbackPlanFile, FileRollbackSelection, FileRollbackStatus, FileRollbackVersion,
};
use vf_harness_proto::tree::NodeKind;

use crate::state::ClientState;
use crate::tokens::RectExt;
use crate::ui::{
    ButtonKind, Keycaps, block_hits, button, button_hover, button_width, focus_ring, format_bytes,
    hit, hit_styled, label, mono_label, short_hash,
};

pub const ARM_DELAY_MS: u64 = 500;
pub const KEY_HINT_MS: u64 = 2000;
pub const TEXT_COMPARE_MAX_BYTES: u64 = 2 * 1024 * 1024;
pub const TEXT_COMPARE_MAX_LINES: u64 = 20_000;
pub const DRAWER_NARROW_VIEWPORT: f32 = 900.0;
const ROW_H: f32 = 28.0;
const DIFF_ROW_H: f32 = 18.0;
const LIST_W: f32 = 280.0;

/// The three compare tabs of the drawer (section 15.4).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiffTab {
    IfRestored,
    SinceAgent,
    AgentsChange,
}

impl DiffTab {
    pub const ALL: [Self; 3] = [Self::IfRestored, Self::SinceAgent, Self::AgentsChange];

    /// The `(from, to)` versions this tab compares.
    pub fn versions(self) -> (FileRollbackVersion, FileRollbackVersion) {
        match self {
            Self::IfRestored => (FileRollbackVersion::Current, FileRollbackVersion::Before),
            Self::SinceAgent => (FileRollbackVersion::After, FileRollbackVersion::Current),
            Self::AgentsChange => (FileRollbackVersion::Before, FileRollbackVersion::After),
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::IfRestored => "If restored",
            Self::SinceAgent => "Since the agent",
            Self::AgentsChange => "Agent's change",
        }
    }

    pub fn from_versions(from: FileRollbackVersion, to: FileRollbackVersion) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.versions() == (from, to))
    }
}

/// Load state of one compare.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiffLoad {
    Loading,
    Ready(FileRollbackDiff),
    Failed(String),
}

/// Keyboard focus inside the rollback dialog in reading order.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RollbackFocus {
    FileList,
    DiffTabs,
    Choice,
    Details,
    Cancel,
    Approve,
}

/// Dialog lifecycle (section 15.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RollbackPhase {
    Review,
    Applying { op_id: String },
    Refused { code: String, message: String },
}

/// What a preflight asked for, kept so "Check again" can ask the same question.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RollbackRequest {
    Range { anchor: Option<i64>, tip: i64 },
    Undo { record: i64 },
}

/// Result of a key routed to the dialog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RollbackKeyOutcome {
    Nothing,
    Cancel,
    Apply,
    CheckAgain,
}

/// Step numbers of the calls that touched one file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FileSteps {
    pub first: u64,
    pub last: u64,
}

/// Open rollback review (dialog without conflicts, drawer with conflicts).
#[derive(Clone, Debug, PartialEq)]
pub struct RollbackDialog {
    pub plan: FileRollbackPlan,
    pub request: RollbackRequest,
    pub choices: BTreeMap<String, FileRollbackChoice>,
    pub selected: Option<String>,
    pub expanded: Option<String>,
    pub tab: DiffTab,
    pub diffs: BTreeMap<(String, DiffTab), DiffLoad>,
    pub focus: RollbackFocus,
    pub choice_cursor: FileRollbackChoice,
    pub opened_at_ms: u64,
    pub hint_until_ms: Option<u64>,
    pub phase: RollbackPhase,
    pub details_open: bool,
    pub already_open: bool,
    pub narrow_compare: bool,
    pub scroll_y: f32,
    pub max_scroll_y: f32,
    pub diff_scroll: f32,
    pub diff_max_scroll: f32,
    pub return_focus: Option<i64>,
    pub file_steps: BTreeMap<String, FileSteps>,
    pub range_summary: String,
    /// Content offsets of the file rows in the scrolling list and the list viewport height, so
    /// keyboard moves can scroll the selection into view.
    pub row_tops: Vec<(String, f32)>,
    pub view_h: f32,
    /// The turn a rewind moves back from. Set only for a rewind shown in the small dialog.
    pub rewind_node: Option<i64>,
    /// A rewind that restores the files and keeps the conversation.
    pub files_only: bool,
    pub stopping_jobs: bool,
}

/// Height of the `Conversation and files` / `Files only` switch of a rewind.
pub const REWIND_SWITCH_H: f32 = 28.0;

fn default_choice(file: &FileRollbackPlanFile) -> Option<FileRollbackChoice> {
    match file.status {
        FileRollbackStatus::AlreadyRestored => None,
        FileRollbackStatus::NoSavedCopy => Some(FileRollbackChoice::KeepCurrent),
        FileRollbackStatus::Conflict => Some(
            file.default_choice
                .unwrap_or(FileRollbackChoice::KeepCurrent),
        ),
        FileRollbackStatus::Clean => Some(
            file.default_choice
                .unwrap_or(FileRollbackChoice::RestoreBefore),
        ),
    }
}

/// Whether the client may ask for a text compare of this file (section 15.4 limits).
pub fn text_compare_allowed(file: &FileRollbackPlanFile) -> bool {
    if file.binary {
        return false;
    }
    [&file.before, &file.after, &file.current]
        .into_iter()
        .flatten()
        .all(|img| {
            img.bytes <= TEXT_COMPARE_MAX_BYTES
                && img.lines.is_none_or(|l| l <= TEXT_COMPARE_MAX_LINES)
        })
}

impl RollbackDialog {
    pub fn open(
        plan: FileRollbackPlan,
        request: RollbackRequest,
        state: &ClientState,
        now_ms: u64,
        return_focus: Option<i64>,
    ) -> Self {
        let choices: BTreeMap<String, FileRollbackChoice> = plan
            .files
            .iter()
            .filter_map(|f| default_choice(f).map(|c| (f.path.clone(), c)))
            .collect();
        // Steps count along the path that ends at the range tip, which may be an old tip after a
        // head move, the same way the kernel counts `first_step`.
        let path = state.path_to_node(plan.range.tip_node_id);
        let steps_path: Vec<i64> = path
            .iter()
            .filter(|n| n.kind != NodeKind::System)
            .map(|n| n.id)
            .collect();
        let step_of = |id: i64| {
            steps_path
                .iter()
                .position(|s| *s == id)
                .map(|p| p as u64 + 1)
        };
        let file_steps =
            plan.files
                .iter()
                .map(|f| {
                    let steps: Vec<u64> = f
                        .call_node_ids
                        .iter()
                        .filter_map(|id| step_of(*id))
                        .collect();
                    let fs =
                        FileSteps {
                            first: steps.iter().copied().min().unwrap_or(plan.range.first_step),
                            last: steps.iter().copied().max().unwrap_or(
                                plan.range.first_step + plan.range.steps.saturating_sub(1),
                            ),
                        };
                    (f.path.clone(), fs)
                })
                .collect();
        let first_node = plan
            .range
            .anchor_node_id
            .and_then(|a| path.iter().position(|n| n.id == a))
            .map_or(path.first().copied(), |p| path.get(p + 1).copied());
        let first_summary = first_node
            .map(|n| match n.kind {
                NodeKind::ToolCall => state
                    .execs
                    .get(&n.id)
                    .map_or_else(|| n.body.clone(), |e| format!("{} {}", e.tool_name, n.body)),
                _ => n.body.clone(),
            })
            .unwrap_or_default();
        let head = state.active_branch().and_then(|b| b.head_node_id);
        let end = if head == Some(plan.range.tip_node_id) {
            "HEAD".to_owned()
        } else {
            step_of(plan.range.tip_node_id)
                .map_or_else(|| "the old tip".to_owned(), |n| format!("step {n}"))
        };
        let range_summary = format!(
            "{} steps, \"{}\" to {end}",
            plan.range.steps,
            truncate_middle(first_summary.lines().next().unwrap_or(""), 40)
        );
        let mut dialog = Self {
            choices,
            selected: None,
            expanded: None,
            tab: DiffTab::IfRestored,
            diffs: BTreeMap::new(),
            focus: RollbackFocus::Cancel,
            choice_cursor: FileRollbackChoice::KeepCurrent,
            opened_at_ms: now_ms,
            hint_until_ms: None,
            phase: RollbackPhase::Review,
            details_open: false,
            already_open: false,
            narrow_compare: false,
            scroll_y: 0.0,
            max_scroll_y: 0.0,
            diff_scroll: 0.0,
            diff_max_scroll: 0.0,
            return_focus,
            file_steps,
            range_summary,
            row_tops: Vec::new(),
            view_h: 0.0,
            rewind_node: None,
            files_only: false,
            stopping_jobs: false,
            plan,
            request,
        };
        dialog.selected = dialog.row_order().first().cloned();
        dialog.sync_choice_cursor();
        dialog
    }

    /// Makes this review a rewind of the turn `node_id`. The conflict drawer stays a file review.
    pub fn set_rewind(&mut self, node_id: Option<i64>) {
        self.rewind_node = node_id.filter(|_| {
            !self.is_drawer() && matches!(self.request, RollbackRequest::Range { .. })
        });
        self.files_only = false;
    }

    /// The turn whose conversation moves back after the files, when the reader kept
    /// `Conversation and files`.
    pub fn rewinds_conversation(&self) -> Option<i64> {
        self.rewind_node.filter(|_| !self.files_only)
    }

    pub fn is_drawer(&self) -> bool {
        self.plan
            .files
            .iter()
            .any(|f| f.status == FileRollbackStatus::Conflict)
    }

    pub fn file(&self, path: &str) -> Option<&FileRollbackPlanFile> {
        self.plan.files.iter().find(|f| f.path == path)
    }

    pub fn selected_file(&self) -> Option<&FileRollbackPlanFile> {
        self.selected.as_deref().and_then(|p| self.file(p))
    }

    fn count(&self, status: FileRollbackStatus) -> usize {
        self.plan
            .files
            .iter()
            .filter(|f| f.status == status)
            .count()
    }

    pub fn conflict_count(&self) -> usize {
        self.count(FileRollbackStatus::Conflict)
    }

    pub fn restore_count(&self) -> usize {
        self.choices
            .values()
            .filter(|c| **c == FileRollbackChoice::RestoreBefore)
            .count()
    }

    pub fn keep_count(&self) -> usize {
        self.choices
            .values()
            .filter(|c| **c == FileRollbackChoice::KeepCurrent)
            .count()
    }

    pub fn is_applying(&self) -> bool {
        matches!(self.phase, RollbackPhase::Applying { .. })
    }

    pub fn armed(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.opened_at_ms) >= ARM_DELAY_MS
    }

    pub fn can_apply(&self, now_ms: u64) -> bool {
        self.plan.running_jobs == 0 && self.plan.other_session_running_jobs == 0
            && self.plan.blocked.is_none()
            && self.phase == RollbackPhase::Review
            && self.armed(now_ms)
            && self.restore_count() > 0
    }

    fn run_blocked(&self) -> bool {
        self.plan.blocked == Some(FileRollbackBlocked::RunActive)
    }

    fn needs_recheck(&self) -> bool {
        self.run_blocked() || matches!(self.phase, RollbackPhase::Refused { .. })
    }

    /// Choices sent with `KernelCommand::FileRollback`. Files that already match carry none.
    pub fn selections(&self) -> Vec<FileRollbackSelection> {
        self.plan
            .files
            .iter()
            .filter_map(|f| {
                self.choices.get(&f.path).map(|c| FileRollbackSelection {
                    path: f.path.clone(),
                    choice: *c,
                })
            })
            .collect()
    }

    /// Rows in list order. The drawer groups conflicts, ready files, then files with no saved copy.
    pub fn row_order(&self) -> Vec<String> {
        let mut out: Vec<String> = if self.is_drawer() {
            let group = |status: FileRollbackStatus| {
                self.plan
                    .files
                    .iter()
                    .filter(move |f| f.status == status)
                    .map(|f| f.path.clone())
            };
            group(FileRollbackStatus::Conflict)
                .chain(group(FileRollbackStatus::Clean))
                .chain(group(FileRollbackStatus::NoSavedCopy))
                .collect()
        } else {
            self.plan
                .files
                .iter()
                .filter(|f| f.status != FileRollbackStatus::AlreadyRestored)
                .map(|f| f.path.clone())
                .collect()
        };
        if self.already_open {
            out.extend(
                self.plan
                    .files
                    .iter()
                    .filter(|f| f.status == FileRollbackStatus::AlreadyRestored)
                    .map(|f| f.path.clone()),
            );
        }
        out
    }

    fn focus_targets(&self) -> Vec<RollbackFocus> {
        if self.run_blocked() {
            return vec![RollbackFocus::Cancel, RollbackFocus::Approve];
        }
        let mut out = vec![RollbackFocus::FileList];
        if self.is_drawer() {
            out.push(RollbackFocus::DiffTabs);
            if self.selected_choosable() {
                out.push(RollbackFocus::Choice);
            }
            out.push(RollbackFocus::Details);
        }
        out.push(RollbackFocus::Cancel);
        out.push(RollbackFocus::Approve);
        out
    }

    fn selected_choosable(&self) -> bool {
        self.selected_file().is_some_and(|f| {
            matches!(
                f.status,
                FileRollbackStatus::Conflict | FileRollbackStatus::Clean
            )
        })
    }

    fn sync_choice_cursor(&mut self) {
        if let Some(c) = self.selected.as_ref().and_then(|p| self.choices.get(p)) {
            self.choice_cursor = *c;
        }
    }

    /// Selects a row and resets the compare scroll.
    pub fn select(&mut self, path: &str) {
        if self.file(path).is_some() {
            self.selected = Some(path.to_owned());
            self.diff_scroll = 0.0;
            self.sync_choice_cursor();
        }
    }

    /// Sets a choice. Locked and already matching files keep theirs.
    pub fn set_choice(&mut self, path: &str, choice: FileRollbackChoice) {
        let lockable = self.file(path).map(|f| f.status);
        if matches!(
            lockable,
            Some(FileRollbackStatus::Conflict | FileRollbackStatus::Clean)
        ) && !self.is_applying()
        {
            self.choices.insert(path.to_owned(), choice);
            if self.selected.as_deref() == Some(path) {
                self.choice_cursor = choice;
            }
        }
    }

    /// Toggles restore on a ready row (`Space`, checkbox click).
    pub fn toggle_ready(&mut self, path: &str) {
        if self.file(path).map(|f| f.status) != Some(FileRollbackStatus::Clean) {
            return;
        }
        let next = match self.choices.get(path) {
            Some(FileRollbackChoice::RestoreBefore) => FileRollbackChoice::KeepCurrent,
            _ => FileRollbackChoice::RestoreBefore,
        };
        self.set_choice(path, next);
    }

    /// Opens a file: the drawer selects it, the dialog unfolds its diff below the row.
    pub fn open_file(&mut self, path: &str, viewport_w: f32) {
        self.select(path);
        if self.is_drawer() {
            if viewport_w < DRAWER_NARROW_VIEWPORT {
                self.narrow_compare = true;
            }
        } else if self.expanded.as_deref() == Some(path) {
            self.expanded = None;
        } else {
            self.expanded = Some(path.to_owned());
        }
    }

    fn move_selection(&mut self, down: bool) {
        let rows = self.row_order();
        if rows.is_empty() {
            return;
        }
        let cur = self
            .selected
            .as_ref()
            .and_then(|s| rows.iter().position(|r| r == s));
        let next = match cur {
            Some(i) if down => (i + 1).min(rows.len() - 1),
            Some(i) => i.saturating_sub(1),
            None => 0,
        };
        if let Some(p) = rows.get(next).cloned() {
            self.select(&p);
            self.scroll_into_view();
        }
    }

    /// Scrolls the list so the selected row is fully visible.
    fn scroll_into_view(&mut self) {
        let Some(sel) = self.selected.as_ref() else {
            return;
        };
        let Some(top) = self
            .row_tops
            .iter()
            .find(|(p, _)| p == sel)
            .map(|(_, t)| *t)
        else {
            return;
        };
        if top < self.scroll_y {
            self.scroll_y = top;
        } else if self.view_h > 0.0 && top + ROW_H > self.scroll_y + self.view_h {
            self.scroll_y = top + ROW_H - self.view_h;
        }
    }

    /// The compare the open view shows and its versions, when a text compare is allowed.
    pub fn wanted_diff(&self) -> Option<(String, DiffTab)> {
        let path = if self.is_drawer() {
            self.selected.clone()?
        } else {
            self.expanded.clone()?
        };
        let file = self.file(&path)?;
        if !text_compare_allowed(file) {
            return None;
        }
        let tab = if self.is_drawer() {
            self.tab
        } else {
            DiffTab::IfRestored
        };
        if self.diffs.contains_key(&(path.clone(), tab)) {
            return None;
        }
        Some((path, tab))
    }

    /// Routes one key press under the section 13 and 15.8 contract.
    pub fn handle_key(
        &mut self,
        key: &str,
        mod_primary: bool,
        shift: bool,
        repeat: bool,
        now_ms: u64,
        viewport_w: f32,
    ) -> RollbackKeyOutcome {
        if repeat || self.is_applying() {
            return RollbackKeyOutcome::Nothing;
        }
        let is_esc = key == "Escape" || key == "Esc";
        if is_esc {
            if self.narrow_compare {
                self.narrow_compare = false;
                return RollbackKeyOutcome::Nothing;
            }
            return RollbackKeyOutcome::Cancel;
        }
        if mod_primary && key == "Enter" {
            return if self.can_apply(now_ms) {
                RollbackKeyOutcome::Apply
            } else {
                RollbackKeyOutcome::Nothing
            };
        }
        if key == "Tab" {
            let targets = self.focus_targets();
            let pos = targets.iter().position(|t| *t == self.focus).unwrap_or(0);
            let next = if shift {
                pos.checked_sub(1)
                    .unwrap_or(targets.len().saturating_sub(1))
            } else {
                (pos + 1) % targets.len().max(1)
            };
            if let Some(t) = targets.get(next) {
                self.focus = *t;
            }
            return RollbackKeyOutcome::Nothing;
        }
        if mod_primary {
            return RollbackKeyOutcome::Nothing;
        }
        let is_enter = key == "Enter";
        let is_space = key == " " || key == "Spacebar";
        let choice_key = match key {
            "1" => Some(FileRollbackChoice::KeepCurrent),
            "2" => Some(FileRollbackChoice::RestoreBefore),
            _ => None,
        };
        match self.focus {
            RollbackFocus::Approve => {
                if self.needs_recheck() && (is_enter || is_space) {
                    return RollbackKeyOutcome::CheckAgain;
                }
                if is_enter || is_space {
                    self.hint_until_ms = Some(now_ms.saturating_add(KEY_HINT_MS));
                }
                RollbackKeyOutcome::Nothing
            }
            RollbackFocus::Cancel => {
                if is_enter || is_space {
                    RollbackKeyOutcome::Cancel
                } else {
                    RollbackKeyOutcome::Nothing
                }
            }
            RollbackFocus::Details => {
                if is_enter || is_space {
                    self.details_open = !self.details_open;
                }
                RollbackKeyOutcome::Nothing
            }
            RollbackFocus::FileList => {
                match key {
                    "ArrowDown" | "Down" => self.move_selection(true),
                    "ArrowUp" | "Up" => self.move_selection(false),
                    _ if is_space => {
                        if let Some(p) = self.selected.clone() {
                            self.toggle_ready(&p);
                        }
                    }
                    _ if is_enter => {
                        if let Some(p) = self.selected.clone() {
                            self.open_file(&p, viewport_w);
                        }
                    }
                    _ => self.apply_choice_key(choice_key),
                }
                RollbackKeyOutcome::Nothing
            }
            RollbackFocus::DiffTabs => {
                let idx = DiffTab::ALL
                    .iter()
                    .position(|t| *t == self.tab)
                    .unwrap_or(0);
                match key {
                    "ArrowLeft" | "Left" => {
                        self.tab = DiffTab::ALL
                            .get(idx.saturating_sub(1))
                            .copied()
                            .unwrap_or(self.tab);
                        self.diff_scroll = 0.0;
                    }
                    "ArrowRight" | "Right" => {
                        self.tab = DiffTab::ALL
                            .get((idx + 1).min(2))
                            .copied()
                            .unwrap_or(self.tab);
                        self.diff_scroll = 0.0;
                    }
                    _ => self.apply_choice_key(choice_key),
                }
                RollbackKeyOutcome::Nothing
            }
            RollbackFocus::Choice => {
                match key {
                    "ArrowUp" | "Up" => self.choice_cursor = FileRollbackChoice::KeepCurrent,
                    "ArrowDown" | "Down" => self.choice_cursor = FileRollbackChoice::RestoreBefore,
                    _ if is_enter || is_space => {
                        if let Some(p) = self.selected.clone() {
                            let c = self.choice_cursor;
                            self.set_choice(&p, c);
                        }
                    }
                    _ => self.apply_choice_key(choice_key),
                }
                RollbackKeyOutcome::Nothing
            }
        }
    }

    fn apply_choice_key(&mut self, choice: Option<FileRollbackChoice>) {
        let Some(choice) = choice else {
            return;
        };
        if let Some(p) = self.selected.clone()
            && self.file(&p).map(|f| f.status) == Some(FileRollbackStatus::Conflict)
        {
            self.set_choice(&p, choice);
        }
    }

    /// Counts for the lead sentence and the button label.
    pub fn lead(&self) -> String {
        let n = self.restore_count();
        format!(
            "Restore {n} {} to how they were before step {}.",
            plural(n, "file", "files"),
            self.plan.range.first_step
        )
    }

    pub fn approve_label(&self) -> String {
        if self.run_blocked() {
            return "Check again".to_owned();
        }
        match &self.phase {
            RollbackPhase::Applying { .. } => "Rolling back".to_owned(),
            RollbackPhase::Refused { .. } => "Check again".to_owned(),
            RollbackPhase::Review => {
                let n = self.restore_count();
                if n == 0 {
                    "Nothing to roll back".to_owned()
                } else if self.rewind_node.is_some() {
                    if self.files_only { "Roll back files" } else { "Rewind" }.to_owned()
                } else {
                    format!("Roll back {n} {}", plural(n, "file", "files"))
                }
            }
        }
    }

    /// Text of a conflict kind with its step numbers (section 15.1).
    pub fn conflict_text(&self, file: &FileRollbackPlanFile) -> String {
        let steps = self.file_steps.get(&file.path).copied().unwrap_or_default();
        match file.conflict {
            Some(FileRollbackConflict::EditedAfter) => format!("Changed after step {}", steps.last),
            Some(FileRollbackConflict::EditedBetween) => {
                format!("Changed between steps {} and {}", steps.first, steps.last)
            }
            Some(FileRollbackConflict::Recreated) => {
                format!("Created again after step {}", steps.last)
            }
            Some(FileRollbackConflict::Removed) => format!("Deleted after step {}", steps.last),
            None => String::new(),
        }
    }
}

fn plural<'a>(n: usize, one: &'a str, many: &'a str) -> &'a str {
    if n == 1 { one } else { many }
}

/// The "What happens" sentences of section 15.6, each shown only when its condition holds.
/// `with_untracked` adds the sentence about calls the rollback cannot undo. The small dialog
/// shows that warning on its own line instead.
pub fn what_happens(
    plan: &FileRollbackPlan,
    choices: &BTreeMap<String, FileRollbackChoice>,
    with_untracked: bool,
) -> Vec<String> {
    let restore: Vec<&FileRollbackPlanFile> = plan
        .files
        .iter()
        .filter(|f| choices.get(&f.path) == Some(&FileRollbackChoice::RestoreBefore))
        .collect();
    let keep = choices
        .values()
        .filter(|c| **c == FileRollbackChoice::KeepCurrent)
        .count();
    let n = restore.len();
    let mut out = vec![format!(
        "Writes {n} {}. Saves each file it overwrites first.",
        plural(n, "file", "files")
    )];
    if keep > 0 {
        out.push(format!(
            "Keeps {keep} {} as they are now.",
            plural(keep, "file", "files")
        ));
    }
    let k = plan.range.steps;
    out.push(format!(
        "The conversation stays. The {k} {} marked Files rolled back.",
        if k == 1 { "step is" } else { "steps are" }
    ));
    out.push("Every branch shares this folder and sees these files.".to_owned());
    match plan.untracked.as_slice() {
        _ if !with_untracked => {}
        [] => {}
        [one] if one.tool == "bash" => {
            out.push("The shell command above is not undone.".to_owned());
        }
        many => out.push(format!(
            "These {} {} not undone.",
            many.len(),
            if many.len() == 1 {
                "call is"
            } else {
                "calls are"
            }
        )),
    }
    let added = restore
        .iter()
        .filter(|f| f.change == FileRollbackChange::Added)
        .count();
    if added > 0 {
        out.push(format!(
            "{added} {} created in these steps {} deleted.",
            plural(added, "file", "files"),
            if added == 1 { "is" } else { "are" }
        ));
    }
    out.push("The agent is told about this rollback in its next turn.".to_owned());
    out
}

/// One sentence summary for the drawer footer.
pub fn summary_sentence(dialog: &RollbackDialog) -> String {
    let n = dialog.restore_count();
    let keep = dialog.keep_count();
    if keep > 0 {
        format!(
            "Writes {n} {}. Keeps {keep}. Saves each overwritten file first.",
            plural(n, "file", "files")
        )
    } else {
        format!(
            "Writes {n} {}. Saves each overwritten file first.",
            plural(n, "file", "files")
        )
    }
}

fn change_letter(change: FileRollbackChange) -> &'static str {
    match change {
        FileRollbackChange::Modified => "M",
        FileRollbackChange::Added => "A",
        FileRollbackChange::Deleted => "D",
    }
}

fn restore_word(change: FileRollbackChange) -> &'static str {
    match change {
        FileRollbackChange::Modified => "Restore before",
        FileRollbackChange::Added => "Delete",
        FileRollbackChange::Deleted => "Recreate",
    }
}

/// The one warning about changes the rollback cannot undo.
pub fn untracked_warning(plan: &FileRollbackPlan) -> Option<String> {
    match plan.untracked.len() {
        0 => None,
        1 => Some("1 file changed by commands is not restored.".to_owned()),
        n => Some(format!("{n} files changed by commands are not restored.")),
    }
}

fn restore_counts_text(dialog: &RollbackDialog) -> String {
    let mut by = [0_usize; 3];
    for f in &dialog.plan.files {
        if dialog.choices.get(&f.path) == Some(&FileRollbackChoice::RestoreBefore) {
            let i = match f.change {
                FileRollbackChange::Modified => 0,
                FileRollbackChange::Added => 1,
                FileRollbackChange::Deleted => 2,
            };
            if let Some(slot) = by.get_mut(i) {
                *slot += 1;
            }
        }
    }
    let mut parts = Vec::new();
    if let Some(&m) = by.first()
        && m > 0
    {
        parts.push(format!("{m} modified"));
    }
    if let Some(&a) = by.get(1)
        && a > 0
    {
        parts.push(format!("{a} added (delete)"));
    }
    if let Some(&d) = by.get(2)
        && d > 0
    {
        parts.push(format!("{d} deleted (recreate)"));
    }
    if parts.is_empty() {
        "nothing".to_owned()
    } else {
        parts.join("   ")
    }
}

/// Diff stat of the restore for one file: from the loaded compare, or from line counts when a
/// whole file is created or deleted.
fn diff_stat(dialog: &RollbackDialog, file: &FileRollbackPlanFile) -> Option<(u64, u64)> {
    if let Some(DiffLoad::Ready(FileRollbackDiff::Lines { lines })) =
        dialog.diffs.get(&(file.path.clone(), DiffTab::IfRestored))
    {
        let add = lines
            .iter()
            .filter(|l| matches!(l, FileRollbackDiffLine::Add { .. }))
            .count() as u64;
        let del = lines
            .iter()
            .filter(|l| matches!(l, FileRollbackDiffLine::Del { .. }))
            .count() as u64;
        return Some((add, del));
    }
    match file.change {
        FileRollbackChange::Added => file.current.as_ref().and_then(|c| c.lines).map(|l| (0, l)),
        FileRollbackChange::Deleted => file.before.as_ref().and_then(|b| b.lines).map(|l| (l, 0)),
        FileRollbackChange::Modified => None,
    }
}

/// Theme and metrics shared by the render functions.
struct Ctx<'a> {
    theme: &'a ThemeTokenStore,
    mode: ThemeMode,
    measurer: &'a dyn TextMeasurer,
    u: f32,
    base: TypeMetrics,
    sm: TypeMetrics,
    xs: TypeMetrics,
    lg: TypeMetrics,
    code: TypeMetrics,
    keys: Keycaps,
}

impl Ctx<'_> {
    fn c(&self, token: &str) -> Color {
        self.theme.color(self.mode, token)
    }
}

/// Renders the open dialog or drawer. `queue_total` counts every Ring 0 dialog waiting.
#[allow(clippy::too_many_arguments)]
pub fn render_rollback(
    dialog: &mut RollbackDialog,
    queue_total: usize,
    viewport_w: f32,
    viewport_h: f32,
    now_ms: u64,
    reduced_motion: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    keys: Keycaps,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry().clone();
    let ctx = Ctx {
        theme,
        mode,
        measurer,
        u: geom.space_unit,
        base: type_metrics(geom.text_base, TypeStep::Base),
        sm: type_metrics(geom.text_base, TypeStep::Sm),
        xs: type_metrics(geom.text_base, TypeStep::Xs),
        lg: type_metrics(geom.text_base, TypeStep::Lg),
        code: type_metrics(geom.text_base, TypeStep::Code),
        keys,
    };
    let scrim = Rect::new(0.0, 0.0, viewport_w, viewport_h);
    scene.fill_rect(scrim, ctx.theme.scrim(ctx.mode), 0.0);
    block_hits(scene, scrim, "rollback:noop");
    if dialog.plan.running_jobs > 0 || dialog.plan.other_session_running_jobs > 0 {
        render_process_blocked(dialog, viewport_w, viewport_h, now_ms, reduced_motion, &ctx, scene);
    } else if dialog.run_blocked() {
        render_blocked(
            dialog,
            viewport_w,
            viewport_h,
            now_ms,
            reduced_motion,
            &ctx,
            scene,
        );
    } else if dialog.is_drawer() {
        render_drawer(
            dialog,
            queue_total,
            viewport_w,
            viewport_h,
            now_ms,
            reduced_motion,
            &ctx,
            scene,
        );
    } else {
        render_small(
            dialog,
            queue_total,
            viewport_w,
            viewport_h,
            now_ms,
            reduced_motion,
            &ctx,
            scene,
        );
    }
}

fn surface(rect: Rect, ctx: &Ctx<'_>, scene: &mut SceneBuilder) {
    let geom = ctx.theme.geometry();
    if ctx.mode == ThemeMode::Light {
        scene.fill_rect(
            Rect::new(rect.x, rect.y + 4.0, rect.w, rect.h),
            Color::rgba(11, 15, 19, 41),
            geom.radius_overlay,
        );
    }
    scene.fill_rect(rect, ctx.c("card-raised"), geom.radius_overlay);
    scene.stroke_rect(rect, ctx.c("sep"), 1.0, geom.radius_overlay, false);
    block_hits(scene, rect, "rollback:noop");
}

fn render_process_blocked(
    dialog: &RollbackDialog,
    viewport_w: f32,
    viewport_h: f32,
    now_ms: u64,
    reduced_motion: bool,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let w = 520.0_f32.min(viewport_w - 32.0);
    let inner = w - 40.0;
    let mut warnings = Vec::new();
    for (count, where_running) in [
        (dialog.plan.running_jobs, "here"),
        (dialog.plan.other_session_running_jobs, "in other sessions using this workspace"),
    ] {
        if count > 0 {
            let noun = plural(count as usize, "process", "processes");
            let verb = if count == 1 { "is" } else { "are" };
            let message = format!("{count} background {noun} {verb} running {where_running}.");
            warnings.extend(ctx.measurer.wrap_lines(&message, inner, ctx.base.size, false));
        }
    }
    let warning_h = warnings.len() as f32 * ctx.base.line_height;
    let h = 116.0 + warning_h + if dialog.plan.running_jobs > 0 { 36.0 } else { 0.0 };
    let rect = Rect::new((viewport_w - w) * 0.5, (viewport_h - h) * 0.5, w, h);
    surface(rect, ctx, scene);
    title_row(dialog, 1, rect.x + 20.0, rect.y + 18.0, inner, ctx, scene);
    let mut y = rect.y + 48.0;
    for line in warnings {
        label(scene, rect.x + 20.0, y, line, ctx.c("ink"), ctx.base, FontWeight::Regular, inner);
        y += ctx.base.line_height;
    }
    if dialog.plan.running_jobs > 0 {
        let text = if dialog.stopping_jobs { "Stopping…" } else { "Stop them" };
        let stop = Rect::new(rect.x + 20.0, y + 8.0, button_width(ctx.measurer, text, ctx.base, ctx.u), 30.0);
        button(scene, ctx.theme, ctx.mode, stop, text, ctx.base, ButtonKind::Secondary, false, dialog.stopping_jobs);
        if !dialog.stopping_jobs {
            hit_styled(scene, stop, "proc:stop_for_rollback", "", button_hover(ctx.theme, stop, ButtonKind::Secondary));
        }
    }
    footer_buttons(dialog, rect.right() - 20.0, rect.bottom() - 48.0, now_ms, reduced_motion, ctx, scene);
}

fn render_blocked(
    dialog: &mut RollbackDialog,
    viewport_w: f32,
    viewport_h: f32,
    now_ms: u64,
    reduced_motion: bool,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let u = ctx.u;
    let pad = 5.0 * u;
    let width = 560.0_f32.min(viewport_w - 4.0 * u);
    let inner = width - 2.0 * pad;
    let title_h = ctx.lg.line_height + 2.0 * u;
    let lead = "Wait for these runs to stop, then check the files again.";
    let lead = ctx.measurer.wrap_lines(lead, inner, ctx.sm.size, false);
    let rows: Vec<_> = dialog
        .plan
        .blockers
        .iter()
        .map(|run| {
            let address = format!("{} / {}", run.addr.session, run.addr.branch);
            let lines = ctx
                .measurer
                .wrap_lines(&address, inner, ctx.code.size, true);
            (format!("Run {} · epoch {}", run.run_id, run.epoch), lines)
        })
        .collect();
    let body_h = lead.len() as f32 * ctx.sm.line_height
        + rows
            .iter()
            .map(|(_, lines)| {
                3.0 * u + ctx.sm.line_height + lines.len() as f32 * ctx.code.line_height
            })
            .sum::<f32>();
    let footer_h = 32.0 + 4.0 * u;
    let visible_h = body_h
        .min((viewport_h - HOST_SAFE_BOTTOM - 4.0 * u - 2.0 * pad - title_h - footer_h).max(0.0));
    let height = 2.0 * pad + title_h + visible_h + footer_h;
    let rect = Rect::new(
        (viewport_w - width) * 0.5,
        HOST_SAFE_BOTTOM + ((viewport_h - HOST_SAFE_BOTTOM - height) * 0.5).max(0.0),
        width,
        height,
    );
    surface(rect, ctx, scene);
    let x = rect.x + pad;
    label(
        scene,
        x,
        rect.y + pad,
        "Rollback blocked",
        ctx.c("ink"),
        ctx.lg,
        FontWeight::Semibold,
        inner,
    );
    let body = Rect::new(x, rect.y + pad + title_h, inner, visible_h);
    dialog.max_scroll_y = body_h - visible_h;
    dialog.scroll_y = dialog.scroll_y.clamp(0.0, dialog.max_scroll_y);
    scene.push_clip(body);
    let mut y = body.y - dialog.scroll_y;
    for line in lead {
        label(
            scene,
            x,
            y,
            line,
            ctx.c("ink"),
            ctx.sm,
            FontWeight::Regular,
            inner,
        );
        y += ctx.sm.line_height;
    }
    for (title, lines) in rows {
        y += 2.0 * u;
        scene.line(x, y, x + inner, y, ctx.c("sep"), 1.0);
        y += u;
        label(
            scene,
            x,
            y,
            title,
            ctx.c("warn"),
            ctx.sm,
            FontWeight::Medium,
            inner,
        );
        y += ctx.sm.line_height;
        for line in lines {
            mono_label(
                scene,
                x,
                y,
                line,
                ctx.c("ink"),
                ctx.code,
                FontWeight::Regular,
                inner,
            );
            y += ctx.code.line_height;
        }
    }
    scene.pop_clip();
    footer_buttons(
        dialog,
        x + inner,
        body.y + body.h + 4.0 * u,
        now_ms,
        reduced_motion,
        ctx,
        scene,
    );
}

fn title_row(
    dialog: &RollbackDialog,
    queue_total: usize,
    x: f32,
    y: f32,
    w: f32,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let title = if dialog.rewinds_conversation().is_some() {
        "Rewind?"
    } else {
        "Roll back files?"
    };
    label(
        scene,
        x,
        y,
        title,
        ctx.c("ink"),
        ctx.lg,
        FontWeight::Semibold,
        w,
    );
    let conflicts = dialog.conflict_count();
    if conflicts > 0 {
        let tw = ctx.measurer.measure_width(title, ctx.lg.size, false);
        label(
            scene,
            x + tw + 2.0 * ctx.u,
            y + (ctx.lg.line_height - ctx.sm.line_height),
            format!("{conflicts} {}", plural(conflicts, "conflict", "conflicts")),
            ctx.c("warn"),
            ctx.sm,
            FontWeight::Medium,
            160.0,
        );
    }
    if queue_total > 1 {
        let q = format!("1 of {queue_total}");
        let qw = ctx.measurer.measure_width(&q, ctx.xs.size, false);
        label(
            scene,
            x + w - qw,
            y + 3.0,
            q,
            ctx.c("ink-3"),
            ctx.xs,
            FontWeight::Medium,
            qw + 2.0,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn field_row(
    scene: &mut SceneBuilder,
    ctx: &Ctx<'_>,
    x: f32,
    y: f32,
    w: f32,
    name: &str,
    value: &str,
    color: Color,
) {
    label(
        scene,
        x,
        y + 3.0,
        name,
        ctx.c("ink-3"),
        ctx.sm,
        FontWeight::Regular,
        96.0,
    );
    mono_label(
        scene,
        x + 96.0,
        y + 3.0,
        truncate_middle(value, 72),
        color,
        ctx.sm,
        FontWeight::Regular,
        (w - 96.0).max(0.0),
    );
}

fn checkbox(scene: &mut SceneBuilder, ctx: &Ctx<'_>, rect: Rect, checked: bool, disabled: bool) {
    let outline = if ctx.mode == ThemeMode::Dark {
        ctx.c("ink").faded(0.6)
    } else {
        ctx.c("ink-3")
    };
    let a = if disabled { 0.5 } else { 1.0 };
    if checked {
        scene.fill_rect(rect, ctx.c("accent").faded(a), 4.0);
        scene.icon(
            IconId::Check,
            rect.inset(2.0, 2.0),
            ctx.c("on-accent").faded(a),
            ICON_STROKE,
        );
    } else {
        scene.stroke_rect(rect, outline.faded(a), 1.0, 4.0, false);
    }
}

fn radio(scene: &mut SceneBuilder, ctx: &Ctx<'_>, rect: Rect, on: bool) {
    let outline = if ctx.mode == ThemeMode::Dark {
        ctx.c("ink").faded(0.6)
    } else {
        ctx.c("ink-3")
    };
    scene.stroke_rect(rect, outline, 1.0, rect.w * 0.5, false);
    if on {
        scene.fill_rect(rect.inset(4.0, 4.0), ctx.c("accent"), rect.w * 0.5);
    }
}

#[allow(clippy::too_many_arguments)]
fn footer_buttons(
    dialog: &RollbackDialog,
    right: f32,
    y: f32,
    now_ms: u64,
    reduced_motion: bool,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) -> Rect {
    let geom = ctx.theme.geometry();
    let u = ctx.u;
    let applying = dialog.is_applying();
    let process_blocked = dialog.plan.running_jobs > 0 || dialog.plan.other_session_running_jobs > 0;
    let refused = !process_blocked && dialog.needs_recheck();
    let armed = dialog.armed(now_ms);
    let text = if process_blocked {
        if dialog.rewinds_conversation().is_some() { "Rewind" } else { "Roll back files" }.to_owned()
    } else if !armed && reduced_motion && !applying && !refused {
        let rem = dialog
            .opened_at_ms
            .saturating_add(ARM_DELAY_MS)
            .saturating_sub(now_ms);
        format!("Ready in {:.1} s", (rem as f32 / 1000.0).max(0.1))
    } else {
        dialog.approve_label()
    };
    let show_hint = !process_blocked && !applying && !refused && dialog.restore_count() > 0;
    let hint = ctx.keys.chord("Mod+Enter");
    let hint_w = if show_hint {
        ctx.measurer.measure_width(&hint, ctx.xs.size, false) + 2.0 * u
    } else {
        0.0
    };
    let spin_w = if applying { 18.0 } else { 0.0 };
    let approve_w = (button_width(ctx.measurer, &text, ctx.base, u) + hint_w + spin_w).max(120.0);
    let approve = Rect::new(right - approve_w, y, approve_w, 32.0);
    let cancel_label = if dialog.run_blocked() {
        "Close"
    } else {
        "Cancel"
    };
    let cancel_w = button_width(ctx.measurer, cancel_label, ctx.base, u).max(88.0);
    let cancel = Rect::new(approve.x - 2.0 * u - cancel_w, y, cancel_w, 32.0);
    button(
        scene,
        ctx.theme,
        ctx.mode,
        cancel,
        cancel_label,
        ctx.base,
        ButtonKind::Secondary,
        dialog.focus == RollbackFocus::Cancel,
        applying,
    );
    if !applying {
        hit_styled(scene, cancel, "rollback:cancel", "", button_hover(ctx.theme, cancel, ButtonKind::Secondary));
    }
    let enabled = if refused {
        true
    } else {
        dialog.can_apply(now_ms)
    };
    let kind = if refused {
        ButtonKind::Secondary
    } else {
        ButtonKind::Primary
    };
    let fill = if refused || process_blocked { "well" } else { "accent-fill" };
    let fg = if process_blocked {
        ctx.c("ink-3")
    } else if refused {
        ctx.c("ink")
    } else {
        ctx.c("on-accent")
    };
    let gate = enabled && !applying;
    scene.fill_rect(
        approve,
        ctx.c(fill).faded(if gate || refused || process_blocked { 1.0 } else { 0.45 }),
        geom.capsule(approve.h),
    );
    if kind == ButtonKind::Secondary {
        scene.stroke_rect(approve, ctx.c("sep"), 1.0, geom.capsule(approve.h), false);
    }
    if !process_blocked && !armed && !reduced_motion && !applying && !refused {
        let p = (now_ms.saturating_sub(dialog.opened_at_ms) as f32 / ARM_DELAY_MS as f32)
            .clamp(0.0, 1.0);
        scene.fill_rect(
            Rect::new(approve.x, approve.y, approve.w * p, approve.h),
            ctx.c("accent").faded(0.24),
            geom.capsule(approve.h),
        );
    }
    if dialog.focus == RollbackFocus::Approve && !applying {
        focus_ring(scene, ctx.theme, ctx.mode, approve);
    }
    let mut tx = approve.x + 2.5 * u;
    if applying {
        let phase = if reduced_motion {
            0.0
        } else {
            (now_ms % 1000) as f32 * 0.36
        };
        scene.spinner(tx + 6.0, approve.y + 16.0, 6.0, fg, phase);
        tx += spin_w;
    }
    label(
        scene,
        tx,
        approve.y + (32.0 - ctx.base.line_height) * 0.5,
        text,
        fg.faded(if gate || refused || applying {
            1.0
        } else {
            0.65
        }),
        ctx.base,
        FontWeight::Medium,
        approve.w - hint_w - 4.0 * u - spin_w,
    );
    if show_hint {
        label(
            scene,
            approve.x + approve.w - hint_w,
            approve.y + (32.0 - ctx.xs.line_height) * 0.5,
            hint.as_str(),
            fg.faded(0.7),
            ctx.xs,
            FontWeight::Regular,
            hint_w,
        );
    }
    let approve_hover = button_hover(ctx.theme, approve, kind);
    if refused {
        hit_styled(scene, approve, "rollback:check_again", "", approve_hover);
    } else if gate {
        hit_styled(scene, approve, "rollback:apply", "", approve_hover);
    }
    if dialog.hint_until_ms.is_some_and(|t| now_ms < t) {
        label(
            scene,
            approve.x,
            approve.y + 32.0 + u,
            format!("Press {hint} to confirm"),
            ctx.c("ink-2"),
            ctx.xs,
            FontWeight::Regular,
            approve.w.max(180.0),
        );
    }
    cancel
}

fn refused_line(dialog: &RollbackDialog) -> Option<String> {
    match &dialog.phase {
        RollbackPhase::Refused { code, message } => Some(match code.as_str() {
            "plan_expired" => {
                "This check expired. Check again to see the files as they are now.".to_owned()
            }
            "plan_mismatch" => {
                "The files or the branch changed since the check. Nothing was written.".to_owned()
            }
            "run_active" => {
                "Stop the run first. A running tool can write the same files.".to_owned()
            }
            "rollback_active" => "Another rollback is still writing files.".to_owned(),
            _ => format!("Could not roll back: {message}"),
        }),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_small(
    dialog: &mut RollbackDialog,
    queue_total: usize,
    viewport_w: f32,
    viewport_h: f32,
    now_ms: u64,
    reduced_motion: bool,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    if dialog.rewind_node.is_some() {
        render_rewind(dialog, queue_total, viewport_w, viewport_h, now_ms, reduced_motion, ctx, scene);
        return;
    }
    let u = ctx.u;
    let pad = 6.0 * u;
    let safe_top = HOST_SAFE_BOTTOM;
    let w = 560.0_f32.min((viewport_w - 32.0).max(260.0));
    let inner = (w - 2.0 * pad).max(120.0);
    let sentences = what_happens(&dialog.plan, &dialog.choices, false);
    let rows = dialog.row_order();
    let already = dialog
        .plan
        .files
        .iter()
        .filter(|f| f.status == FileRollbackStatus::AlreadyRestored)
        .count();
    let untracked = untracked_warning(&dialog.plan);
    let field_rows = 3;
    let mut content_h = ctx.base.line_height + 3.0 * u + field_rows as f32 * (24.0 + u) + 2.0 * u;
    content_h += rows.len() as f32 * ROW_H;
    if untracked.is_some() {
        content_h += u + ctx.sm.line_height.max(14.0);
    }
    if dialog.expanded.is_some() {
        content_h += 240.0 + u;
    }
    if already > 0 {
        content_h += ROW_H;
    }
    content_h += 3.0 * u + ctx.sm.line_height + sentences.len() as f32 * ctx.sm.line_height;
    let title_h = ctx.lg.line_height + 3.0 * u;
    let refused = refused_line(dialog);
    let err_h = if refused.is_some() {
        ctx.sm.line_height + 2.0 * u
    } else {
        0.0
    };
    let hint_h = if dialog.hint_until_ms.is_some_and(|t| now_ms < t) {
        ctx.xs.line_height + u
    } else {
        0.0
    };
    let footer_h = 6.0 * u + 32.0 + err_h + hint_h;
    let max_h = (viewport_h - safe_top - 96.0).max(200.0);
    let h = (2.0 * pad + title_h + content_h + footer_h).min(max_h);
    let body_h = (h - 2.0 * pad - title_h - footer_h).max(40.0);
    dialog.max_scroll_y = (content_h - body_h).max(0.0);
    dialog.scroll_y = dialog.scroll_y.clamp(0.0, dialog.max_scroll_y);
    let rect = Rect::new(
        ((viewport_w - w) * 0.5).max(8.0),
        safe_top
            + ((viewport_h - safe_top - h) * 0.5)
                .max(48.0)
                .min((viewport_h - safe_top - h).max(0.0)),
        w,
        h,
    );
    surface(rect, ctx, scene);
    title_row(
        dialog,
        queue_total,
        rect.x + pad,
        rect.y + pad,
        inner,
        ctx,
        scene,
    );

    let body = Rect::new(rect.x + pad, rect.y + pad + title_h, inner, body_h);
    scene.push_clip(body);
    let x = body.x;
    let mut y = body.y - dialog.scroll_y;
    label(
        scene,
        x,
        y,
        dialog.lead(),
        ctx.c("ink"),
        ctx.base,
        FontWeight::Regular,
        inner,
    );
    y += ctx.base.line_height + 3.0 * u;
    let fg = ctx.c("ink");
    field_row(scene, ctx, x, y, inner, "Range", &dialog.range_summary, fg);
    y += 24.0 + u;
    field_row(
        scene,
        ctx,
        x,
        y,
        inner,
        "Restore",
        &restore_counts_text(dialog),
        fg,
    );
    y += 24.0 + u;
    field_row(scene, ctx, x, y, inner, "Conflicts", "none", fg);
    y += 24.0 + u;
    y += 2.0 * u;
    dialog.view_h = body.h;
    dialog.row_tops.clear();
    let visible = |top: f32, h: f32| top + h > body.y && top < body.y + body.h;
    for path in &rows {
        dialog
            .row_tops
            .push((path.clone(), y - body.y + dialog.scroll_y));
        let expanded = dialog.expanded.as_deref() == Some(path.as_str());
        if visible(y, ROW_H)
            && let Some(file) = dialog.file(path).cloned()
        {
            file_row(
                dialog,
                &file,
                Rect::new(x, y, inner, ROW_H),
                true,
                ctx,
                scene,
            );
        }
        y += ROW_H;
        if expanded {
            if visible(y, 240.0)
                && let Some(file) = dialog.file(path).cloned()
            {
                let area = Rect::new(x, y, inner, 240.0);
                render_diff_area(dialog, &file, DiffTab::IfRestored, area, ctx, scene);
            }
            y += 240.0 + u;
        }
    }
    if already > 0 {
        let row = Rect::new(x, y, inner, ROW_H);
        label(
            scene,
            x,
            y + 5.0,
            format!(
                "{} {already} already match",
                if dialog.already_open { "v" } else { ">" }
            ),
            ctx.c("ink-3"),
            ctx.sm,
            FontWeight::Regular,
            inner,
        );
        hit(scene, row, "rollback:toggle_already", "");
        y += ROW_H;
    }
    if let Some(text) = &untracked {
        y += u;
        let line_h = ctx.sm.line_height.max(14.0);
        scene.icon(
            IconId::Warning,
            Rect::new(x, y + (line_h - 14.0) * 0.5, 14.0, 14.0),
            ctx.c("warn"),
            ICON_STROKE,
        );
        label(
            scene,
            x + 20.0,
            y,
            text.clone(),
            ctx.c("ink"),
            ctx.sm,
            FontWeight::Regular,
            inner - 20.0,
        );
        y += line_h;
    }
    y += 3.0 * u;
    label(
        scene,
        x,
        y,
        "What happens",
        ctx.c("ink"),
        ctx.sm,
        FontWeight::Medium,
        inner,
    );
    y += ctx.sm.line_height;
    for s in &sentences {
        label(
            scene,
            x,
            y,
            s.clone(),
            ctx.c("ink"),
            ctx.sm,
            FontWeight::Regular,
            inner,
        );
        y += ctx.sm.line_height;
    }
    scene.pop_clip();

    let fy = rect.y + rect.h - pad - 32.0 - hint_h;
    if let Some(line) = refused {
        label(
            scene,
            rect.x + pad,
            fy - err_h,
            line,
            ctx.c("err"),
            ctx.sm,
            FontWeight::Medium,
            inner,
        );
    }
    footer_buttons(
        dialog,
        rect.x + rect.w - pad,
        fy,
        now_ms,
        reduced_motion,
        ctx,
        scene,
    );
}

/// The one sentence a rewind review states, which follows the switch.
pub fn rewind_fact(dialog: &RollbackDialog) -> String {
    let n = dialog.restore_count();
    let files = format!("{n} {}", plural(n, "file", "files"));
    if dialog.files_only {
        format!("Restores {files}. The conversation stays.")
    } else {
        format!("Moves the conversation back to before this message and restores {files}.")
    }
}

/// The rewind review: title, switch, one sentence, the files, the warning about commands and
/// the buttons. A rewind with conflicts uses the compare drawer instead.
#[allow(clippy::too_many_arguments)]
fn render_rewind(
    dialog: &mut RollbackDialog,
    queue_total: usize,
    viewport_w: f32,
    viewport_h: f32,
    now_ms: u64,
    reduced_motion: bool,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let u = ctx.u;
    let pad = 6.0 * u;
    let safe_top = HOST_SAFE_BOTTOM;
    let w = 560.0_f32.min((viewport_w - 32.0).max(260.0));
    let inner = (w - 2.0 * pad).max(120.0);
    let rows = dialog.row_order();
    let already = dialog
        .plan
        .files
        .iter()
        .filter(|f| f.status == FileRollbackStatus::AlreadyRestored)
        .count();
    let untracked = untracked_warning(&dialog.plan);
    let fact = rewind_fact(dialog);
    let fact_lines = ctx.measurer.wrap_lines(&fact, inner, ctx.base.size, false);
    let warn_h = ctx.sm.line_height.max(14.0);
    let mut content_h = fact_lines.len().max(1) as f32 * ctx.base.line_height + 3.0 * u;
    content_h += rows.len() as f32 * ROW_H;
    if dialog.expanded.is_some() {
        content_h += 240.0 + u;
    }
    if already > 0 {
        content_h += ROW_H;
    }
    if untracked.is_some() {
        content_h += 2.0 * u + warn_h;
    }
    let title_h = ctx.lg.line_height + 3.0 * u + REWIND_SWITCH_H + 3.0 * u;
    let refused = refused_line(dialog);
    let err_h = if refused.is_some() {
        ctx.sm.line_height + 2.0 * u
    } else {
        0.0
    };
    let hint_h = if dialog.hint_until_ms.is_some_and(|t| now_ms < t) {
        ctx.xs.line_height + u
    } else {
        0.0
    };
    let footer_h = 6.0 * u + 32.0 + err_h + hint_h;
    let max_h = (viewport_h - safe_top - 96.0).max(200.0);
    let h = (2.0 * pad + title_h + content_h + footer_h).min(max_h);
    let body_h = (h - 2.0 * pad - title_h - footer_h).max(40.0);
    dialog.max_scroll_y = (content_h - body_h).max(0.0);
    dialog.scroll_y = dialog.scroll_y.clamp(0.0, dialog.max_scroll_y);
    let rect = Rect::new(
        ((viewport_w - w) * 0.5).max(8.0),
        safe_top
            + ((viewport_h - safe_top - h) * 0.5)
                .max(48.0)
                .min((viewport_h - safe_top - h).max(0.0)),
        w,
        h,
    );
    surface(rect, ctx, scene);
    title_row(dialog, queue_total, rect.x + pad, rect.y + pad, inner, ctx, scene);
    rewind_switch(
        dialog,
        Rect::new(rect.x + pad, rect.y + pad + ctx.lg.line_height + 3.0 * u, inner, REWIND_SWITCH_H),
        ctx,
        scene,
    );
    let body = Rect::new(rect.x + pad, rect.y + pad + title_h, inner, body_h);
    scene.push_clip(body);
    let x = body.x;
    let mut y = body.y - dialog.scroll_y;
    for line in &fact_lines {
        label(scene, x, y, line.clone(), ctx.c("ink"), ctx.base, FontWeight::Regular, inner);
        y += ctx.base.line_height;
    }
    y += 3.0 * u;
    dialog.view_h = body.h;
    dialog.row_tops.clear();
    let visible = |top: f32, h: f32| top + h > body.y && top < body.y + body.h;
    for path in &rows {
        dialog.row_tops.push((path.clone(), y - body.y + dialog.scroll_y));
        let expanded = dialog.expanded.as_deref() == Some(path.as_str());
        if visible(y, ROW_H)
            && let Some(file) = dialog.file(path).cloned()
        {
            file_row(dialog, &file, Rect::new(x, y, inner, ROW_H), true, ctx, scene);
        }
        y += ROW_H;
        if expanded {
            if visible(y, 240.0)
                && let Some(file) = dialog.file(path).cloned()
            {
                render_diff_area(dialog, &file, DiffTab::IfRestored, Rect::new(x, y, inner, 240.0), ctx, scene);
            }
            y += 240.0 + u;
        }
    }
    if already > 0 {
        let row = Rect::new(x, y, inner, ROW_H);
        label(
            scene,
            x,
            y + 5.0,
            format!("{} {already} already match", if dialog.already_open { "v" } else { ">" }),
            ctx.c("ink-3"),
            ctx.sm,
            FontWeight::Regular,
            inner,
        );
        hit(scene, row, "rollback:toggle_already", "");
        y += ROW_H;
    }
    if let Some(text) = &untracked {
        y += 2.0 * u;
        scene.icon(
            IconId::Warning,
            Rect::new(x, y + (warn_h - 14.0) * 0.5, 14.0, 14.0),
            ctx.c("warn"),
            ICON_STROKE,
        );
        label(scene, x + 20.0, y, text.clone(), ctx.c("ink"), ctx.sm, FontWeight::Regular, inner - 20.0);
    }
    scene.pop_clip();
    let fy = rect.y + rect.h - pad - 32.0 - hint_h;
    if let Some(line) = refused {
        label(scene, rect.x + pad, fy - err_h, line, ctx.c("err"), ctx.sm, FontWeight::Medium, inner);
    }
    footer_buttons(dialog, rect.x + rect.w - pad, fy, now_ms, reduced_motion, ctx, scene);
}

/// The two-way switch of a rewind: move the conversation back with the files, or only the files.
fn rewind_switch(dialog: &RollbackDialog, rect: Rect, ctx: &Ctx<'_>, scene: &mut SceneBuilder) {
    let seg_w = rect.w * 0.5;
    scene.stroke_rect(rect, ctx.c("sep"), 1.0, 6.0, false);
    for (i, (label_text, payload, on)) in [
        ("Conversation and files", "conversation", !dialog.files_only),
        ("Files only", "files", dialog.files_only),
    ]
    .into_iter()
    .enumerate()
    {
        let seg = Rect::new(rect.x + seg_w * i as f32, rect.y, seg_w, rect.h);
        if on {
            scene.fill_rect(seg.inset(1.0, 1.0), ctx.c("well"), 5.0);
        }
        let tw = ctx.measurer.measure_width(label_text, ctx.sm.size, false);
        label(
            scene,
            seg.x + ((seg.w - tw) * 0.5).max(4.0),
            seg.y + (seg.h - ctx.sm.line_height) * 0.5,
            label_text,
            if on { ctx.c("ink") } else { ctx.c("ink-3") },
            ctx.sm,
            if on { FontWeight::Medium } else { FontWeight::Regular },
            seg.w - 8.0,
        );
        hit(scene, seg, "rollback:mode", payload);
    }
}

fn file_row(
    dialog: &RollbackDialog,
    file: &FileRollbackPlanFile,
    row: Rect,
    with_stat: bool,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let u = ctx.u;
    let selected = dialog.selected.as_deref() == Some(file.path.as_str());
    let in_drawer = dialog.is_drawer();
    let highlight = selected && in_drawer;
    if highlight {
        scene.fill_rect(row, ctx.c("bubble"), ctx.theme.geometry().capsule(row.h));
    }
    if selected && dialog.focus == RollbackFocus::FileList {
        scene.stroke_rect(
            row,
            ctx.c("accent"),
            1.0,
            ctx.theme.geometry().capsule(row.h),
            false,
        );
    }
    let text_fg = if highlight {
        ctx.c("accent-ink")
    } else {
        ctx.c("ink")
    };
    let muted_fg = if highlight {
        ctx.c("accent-ink")
    } else {
        ctx.c("ink-3")
    };
    let choice = dialog.choices.get(&file.path).copied();
    let mut x = row.x + u;
    let cy = row.y + (ROW_H - ctx.sm.line_height) * 0.5;
    match file.status {
        FileRollbackStatus::Conflict => {
            label(
                scene,
                x,
                cy,
                "(!)",
                ctx.c("warn"),
                ctx.sm,
                FontWeight::Semibold,
                18.0,
            );
        }
        FileRollbackStatus::AlreadyRestored => {}
        FileRollbackStatus::Clean | FileRollbackStatus::NoSavedCopy => {
            let cb = Rect::new(x, row.y + 6.0, 16.0, 16.0);
            checkbox(
                scene,
                ctx,
                cb,
                choice == Some(FileRollbackChoice::RestoreBefore),
                file.status == FileRollbackStatus::NoSavedCopy,
            );
            if file.status == FileRollbackStatus::Clean {
                hit(scene, cb, "rollback:toggle", file.path.clone());
            }
        }
    }
    x += 22.0;
    mono_label(
        scene,
        x,
        row.y + (ROW_H - ctx.xs.line_height) * 0.5,
        change_letter(file.change),
        muted_fg,
        ctx.xs,
        FontWeight::Semibold,
        16.0,
    );
    x += 16.0 + u;
    let word = match (file.status, choice) {
        (FileRollbackStatus::NoSavedCopy, _) => "(i) No saved copy".to_owned(),
        (FileRollbackStatus::AlreadyRestored, _) => "Already matches".to_owned(),
        (FileRollbackStatus::Conflict, Some(FileRollbackChoice::RestoreBefore)) if in_drawer => {
            "Restore".to_owned()
        }
        (FileRollbackStatus::Conflict, _) if in_drawer => "Keep".to_owned(),
        (_, Some(FileRollbackChoice::RestoreBefore)) => restore_word(file.change).to_owned(),
        _ => "Keep current".to_owned(),
    };
    let word_w = ctx.measurer.measure_width(&word, ctx.sm.size, false);
    let word_x = row.x + row.w - u - word_w;
    label(
        scene,
        word_x,
        cy,
        word,
        muted_fg,
        ctx.sm,
        FontWeight::Regular,
        word_w + 2.0,
    );
    let mut path_right = word_x - 2.0 * u;
    if with_stat && let Some((add, del)) = diff_stat(dialog, file) {
        let add_s = if add > 0 {
            format!("+{add}")
        } else {
            String::new()
        };
        let del_s = if del > 0 {
            format!("-{del}")
        } else {
            String::new()
        };
        let dw = ctx.measurer.measure_width(&del_s, ctx.xs.size, true);
        let aw = ctx.measurer.measure_width(&add_s, ctx.xs.size, true);
        let sy = row.y + (ROW_H - ctx.xs.line_height) * 0.5;
        if !del_s.is_empty() {
            mono_label(
                scene,
                path_right - dw,
                sy,
                del_s,
                ctx.c("diff-del-ink"),
                ctx.xs,
                FontWeight::Regular,
                dw + 2.0,
            );
            path_right -= dw + u;
        }
        if !add_s.is_empty() {
            mono_label(
                scene,
                path_right - aw,
                sy,
                add_s,
                ctx.c("diff-add-ink"),
                ctx.xs,
                FontWeight::Regular,
                aw + 2.0,
            );
            path_right -= aw + u;
        }
        path_right -= u;
    }
    mono_label(
        scene,
        x,
        cy,
        truncate_middle(&file.path, 48),
        text_fg,
        ctx.sm,
        FontWeight::Regular,
        (path_right - x).max(24.0),
    );
    hit(
        scene,
        Rect::new(row.x + 22.0, row.y, row.w - 22.0, row.h),
        "rollback:open_file",
        file.path.clone(),
    );
}

fn image_chip_text(name: &str, img: Option<&FileRollbackImage>) -> String {
    match img {
        Some(i) => format!(
            "{name}  {}  {}",
            format_bytes(i.bytes),
            short_hash(&i.hash, 8)
        ),
        None => format!("{name}  None"),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_drawer(
    dialog: &mut RollbackDialog,
    queue_total: usize,
    viewport_w: f32,
    viewport_h: f32,
    now_ms: u64,
    reduced_motion: bool,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let u = ctx.u;
    let pad = 6.0 * u;
    let safe_top = HOST_SAFE_BOTTOM;
    let narrow = viewport_w < DRAWER_NARROW_VIEWPORT;
    let w = 1040.0_f32.min((viewport_w - 32.0).max(280.0));
    let h = (viewport_h - safe_top - 64.0).max(260.0);
    let rect = Rect::new(((viewport_w - w) * 0.5).max(8.0), safe_top + 32.0, w, h);
    surface(rect, ctx, scene);
    let inner = w - 2.0 * pad;
    title_row(
        dialog,
        queue_total,
        rect.x + pad,
        rect.y + pad,
        inner,
        ctx,
        scene,
    );
    let lead_y = rect.y + pad + ctx.lg.line_height + u;
    let lead = dialog.lead();
    let lead_w = ctx.measurer.measure_width(&lead, ctx.base.size, false);
    label(
        scene,
        rect.x + pad,
        lead_y,
        lead,
        ctx.c("ink"),
        ctx.base,
        FontWeight::Regular,
        inner,
    );
    let conflicts = dialog.conflict_count();
    if lead_w + 2.0 * u < inner {
        label(
            scene,
            rect.x + pad + lead_w + 2.0 * u,
            lead_y,
            format!(
                "{conflicts} {} changed outside these steps.",
                plural(conflicts, "file", "files")
            ),
            ctx.c("warn"),
            ctx.base,
            FontWeight::Regular,
            inner - lead_w - 2.0 * u,
        );
    }
    let header_h = pad + ctx.lg.line_height + u + ctx.base.line_height + 2.0 * u;
    let sentences = what_happens(&dialog.plan, &dialog.choices, true);
    let details_h = if dialog.details_open {
        sentences.len() as f32 * ctx.sm.line_height + 2.0 * u
    } else {
        0.0
    };
    let refused = refused_line(dialog);
    let err_h = if refused.is_some() {
        ctx.sm.line_height + u
    } else {
        0.0
    };
    let hint_h = if dialog.hint_until_ms.is_some_and(|t| now_ms < t) {
        ctx.xs.line_height + u
    } else {
        0.0
    };
    let footer_h = 2.0 * u + ctx.sm.line_height + u + 32.0 + pad + details_h + err_h + hint_h;
    let body = Rect::new(
        rect.x,
        rect.y + header_h,
        rect.w,
        (rect.h - header_h - footer_h).max(80.0),
    );
    scene.line(body.x, body.y, body.x + body.w, body.y, ctx.c("sep"), 1.0);
    scene.line(
        body.x,
        body.y + body.h,
        body.x + body.w,
        body.y + body.h,
        ctx.c("sep"),
        1.0,
    );

    let show_list = !narrow || !dialog.narrow_compare;
    let show_compare = !narrow || dialog.narrow_compare;
    let list_rect = if narrow {
        body
    } else {
        Rect::new(body.x, body.y, LIST_W, body.h)
    };
    if show_list {
        render_drawer_list(dialog, list_rect, ctx, scene);
    }
    if show_compare {
        let cmp = if narrow {
            body
        } else {
            Rect::new(body.x + LIST_W + 1.0, body.y, body.w - LIST_W - 1.0, body.h)
        };
        render_compare_pane(dialog, cmp, narrow, ctx, scene);
    }

    let mut fy = body.y + body.h + 2.0 * u;
    if dialog.details_open {
        for s in &sentences {
            label(
                scene,
                rect.x + pad,
                fy,
                s.clone(),
                ctx.c("ink"),
                ctx.sm,
                FontWeight::Regular,
                inner,
            );
            fy += ctx.sm.line_height;
        }
        fy += 2.0 * u;
    }
    let summary = summary_sentence(dialog);
    let wh = "What happens";
    let wh_w = ctx.measurer.measure_width(wh, ctx.sm.size, false);
    label(
        scene,
        rect.x + pad,
        fy,
        wh,
        ctx.c("ink"),
        ctx.sm,
        FontWeight::Medium,
        wh_w + 2.0,
    );
    let sum_w = ctx.measurer.measure_width(&summary, ctx.sm.size, false);
    label(
        scene,
        rect.x + pad + wh_w + 2.0 * u,
        fy,
        summary,
        ctx.c("ink"),
        ctx.sm,
        FontWeight::Regular,
        (inner - wh_w - 80.0).max(40.0),
    );
    let det = Rect::new(
        (rect.x + pad + wh_w + 4.0 * u + sum_w).min(rect.x + rect.w - pad - 64.0),
        fy - 3.0,
        64.0,
        24.0,
    );
    button(
        scene,
        ctx.theme,
        ctx.mode,
        det,
        "Details",
        ctx.sm,
        ButtonKind::Ghost,
        dialog.focus == RollbackFocus::Details,
        false,
    );
    hit_styled(scene, det, "rollback:toggle_details", "", button_hover(ctx.theme, det, ButtonKind::Ghost));
    fy += ctx.sm.line_height + u;
    if let Some(line) = refused {
        label(
            scene,
            rect.x + pad,
            fy,
            line,
            ctx.c("err"),
            ctx.sm,
            FontWeight::Medium,
            inner,
        );
        fy += err_h;
    }
    footer_buttons(
        dialog,
        rect.x + rect.w - pad,
        fy,
        now_ms,
        reduced_motion,
        ctx,
        scene,
    );
}

/// One entry of the drawer file list.
enum ListEntry {
    Group(&'static str),
    File(String),
    Already(usize),
}

fn render_drawer_list(
    dialog: &mut RollbackDialog,
    rect: Rect,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let u = ctx.u;
    scene.fill_rect(rect, ctx.c("card"), 0.0);
    scene.line(
        rect.x + rect.w,
        rect.y,
        rect.x + rect.w,
        rect.y + rect.h,
        ctx.c("sep"),
        1.0,
    );
    let mut entries = Vec::new();
    let push_files = |entries: &mut Vec<ListEntry>, status: FileRollbackStatus| {
        for f in dialog.plan.files.iter().filter(|f| f.status == status) {
            entries.push(ListEntry::File(f.path.clone()));
        }
    };
    if dialog.conflict_count() > 0 {
        entries.push(ListEntry::Group("CONFLICTS"));
        push_files(&mut entries, FileRollbackStatus::Conflict);
    }
    if dialog.count(FileRollbackStatus::Clean) > 0 {
        entries.push(ListEntry::Group("READY"));
        push_files(&mut entries, FileRollbackStatus::Clean);
    }
    let already = dialog.count(FileRollbackStatus::AlreadyRestored);
    if already > 0 {
        entries.push(ListEntry::Already(already));
        if dialog.already_open {
            push_files(&mut entries, FileRollbackStatus::AlreadyRestored);
        }
    }
    if dialog.count(FileRollbackStatus::NoSavedCopy) > 0 {
        entries.push(ListEntry::Group("NO SAVED COPY"));
        push_files(&mut entries, FileRollbackStatus::NoSavedCopy);
    }
    let group_h = ctx.xs.line_height + u;
    let height = |e: &ListEntry| match e {
        ListEntry::Group(_) => group_h,
        ListEntry::File(_) | ListEntry::Already(_) => ROW_H,
    };
    let content_h: f32 = entries.iter().map(height).sum::<f32>() + 4.0 * u;
    dialog.max_scroll_y = (content_h - rect.h).max(0.0);
    dialog.scroll_y = dialog.scroll_y.clamp(0.0, dialog.max_scroll_y);
    dialog.view_h = rect.h;
    dialog.row_tops.clear();

    scene.push_clip(rect);
    let mut top = 2.0 * u;
    for entry in &entries {
        let h = height(entry);
        let y = rect.y + top - dialog.scroll_y;
        if let ListEntry::File(path) = entry {
            dialog.row_tops.push((path.clone(), top));
        }
        let visible = y + h > rect.y && y < rect.y + rect.h;
        if visible {
            match entry {
                ListEntry::Group(name) => label(
                    scene,
                    rect.x + 3.0 * u,
                    y,
                    *name,
                    ctx.c("ink-3"),
                    ctx.xs,
                    FontWeight::Semibold,
                    rect.w,
                ),
                ListEntry::File(path) => {
                    if let Some(f) = dialog.file(path) {
                        file_row(
                            dialog,
                            f,
                            Rect::new(rect.x + u, y, rect.w - 2.0 * u, ROW_H),
                            false,
                            ctx,
                            scene,
                        );
                    }
                }
                ListEntry::Already(n) => {
                    let row = Rect::new(rect.x + u, y, rect.w - 2.0 * u, ROW_H);
                    label(
                        scene,
                        row.x + 2.0 * u,
                        y + 5.0,
                        format!(
                            "{} {n} already match",
                            if dialog.already_open { "v" } else { ">" }
                        ),
                        ctx.c("ink-3"),
                        ctx.sm,
                        FontWeight::Regular,
                        row.w,
                    );
                    hit(scene, row, "rollback:toggle_already", "");
                }
            }
        }
        top += h;
    }
    scene.pop_clip();
}

fn render_compare_pane(
    dialog: &mut RollbackDialog,
    rect: Rect,
    narrow: bool,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let u = ctx.u;
    let geom = ctx.theme.geometry().clone();
    scene.fill_rect(rect, ctx.c("card-raised"), 0.0);
    let Some(file) = dialog.selected_file().cloned() else {
        return;
    };
    let inner = rect.inset(3.0 * u, 3.0 * u);
    let mut y = inner.y;
    let mut x = inner.x;
    if narrow {
        let back = Rect::new(x, y, 56.0, 24.0);
        button(
            scene,
            ctx.theme,
            ctx.mode,
            back,
            "Back",
            ctx.sm,
            ButtonKind::Ghost,
            false,
            false,
        );
        hit_styled(scene, back, "rollback:back", "", button_hover(ctx.theme, back, ButtonKind::Ghost));
        x += 64.0;
    }
    let kind = dialog.conflict_text(&file);
    let kind_w = ctx.measurer.measure_width(&kind, ctx.sm.size, false);
    mono_label(
        scene,
        x,
        y,
        truncate_middle(&file.path, 64),
        ctx.c("ink"),
        ctx.base,
        FontWeight::Medium,
        (inner.x + inner.w - x - kind_w - 2.0 * u).max(40.0),
    );
    label(
        scene,
        inner.x + inner.w - kind_w,
        y + 1.0,
        kind,
        ctx.c("warn"),
        ctx.sm,
        FontWeight::Regular,
        kind_w + 2.0,
    );
    y += ctx.base.line_height + 2.0 * u;

    let steps = dialog
        .file_steps
        .get(&file.path)
        .copied()
        .unwrap_or_default();
    let chips = [
        (
            image_chip_text(
                &format!("Before step {}", dialog.plan.range.first_step),
                file.before.as_ref(),
            ),
            file.before.as_ref().map(|i| i.hash.clone()),
        ),
        (
            image_chip_text(&format!("After step {}", steps.last), file.after.as_ref()),
            file.after.as_ref().map(|i| i.hash.clone()),
        ),
        (
            image_chip_text("Now on disk", file.current.as_ref()),
            file.current.as_ref().map(|i| i.hash.clone()),
        ),
    ];
    let mut cx = inner.x;
    for (text, hash) in chips {
        let cw = ctx.measurer.measure_width(&text, ctx.xs.size, true) + 4.0 * u;
        if cx + cw > inner.x + inner.w && cx > inner.x {
            cx = inner.x;
            y += 24.0 + u;
        }
        let chip = Rect::new(cx, y, cw, 24.0);
        scene.fill_rect(chip, ctx.c("well"), geom.capsule(chip.h));
        mono_label(
            scene,
            chip.x + 2.0 * u,
            chip.y + (24.0 - ctx.xs.line_height) * 0.5,
            text,
            ctx.c("ink"),
            ctx.xs,
            FontWeight::Regular,
            cw,
        );
        if let Some(h) = hash {
            hit_styled(scene, chip, "rollback:copy_hash", h, HitHoverStyle::Neutral { radius: geom.capsule(chip.h) });
        }
        cx += cw + 2.0 * u;
    }
    y += 24.0 + 3.0 * u;

    let mut tx = inner.x;
    for tab in DiffTab::ALL {
        let title = tab.title();
        let tw = ctx.measurer.measure_width(title, ctx.sm.size, false) + 6.0 * u;
        let tr = Rect::new(tx, y, tw, 32.0);
        let active = dialog.tab == tab;
        label(
            scene,
            tr.x + 3.0 * u,
            tr.y + (32.0 - ctx.sm.line_height) * 0.5,
            title,
            ctx.c(if active { "ink" } else { "ink-3" }),
            ctx.sm,
            FontWeight::Medium,
            tw,
        );
        if active {
            scene.fill_rect(
                Rect::new(tr.x, tr.y + 30.0, tr.w, 2.0),
                ctx.c("accent"),
                0.0,
            );
            if dialog.focus == RollbackFocus::DiffTabs {
                focus_ring(scene, ctx.theme, ctx.mode, tr.inset(2.0, 4.0));
            }
        }
        let payload = match tab {
            DiffTab::IfRestored => "if_restored",
            DiffTab::SinceAgent => "since_agent",
            DiffTab::AgentsChange => "agents_change",
        };
        hit(scene, tr, "rollback:tab", payload);
        tx += tw + u;
    }
    y += 32.0;
    scene.line(inner.x, y, inner.x + inner.w, y, ctx.c("sep"), 1.0);
    y += u;

    let choosable = matches!(
        file.status,
        FileRollbackStatus::Conflict | FileRollbackStatus::Clean
    );
    let choice_h = if choosable { 3.0 * ROW_H + u } else { 0.0 };
    let diff_rect = Rect::new(
        inner.x,
        y,
        inner.w,
        (inner.y + inner.h - y - choice_h).max(40.0),
    );
    let tab = dialog.tab;
    render_diff_area(dialog, &file, tab, diff_rect, ctx, scene);
    if choosable {
        let mut ry = diff_rect.y + diff_rect.h + u;
        let current = dialog.choices.get(&file.path).copied();
        let options = [
            (
                FileRollbackChoice::KeepCurrent,
                "Keep current",
                "Leave the file as it is now.".to_owned(),
                None,
            ),
            (
                FileRollbackChoice::RestoreBefore,
                "Restore before",
                format!(
                    "Overwrite with the step {} version.",
                    dialog.plan.range.first_step
                ),
                Some("The current version is saved first."),
            ),
        ];
        for (choice, name, what, extra) in options {
            let row = Rect::new(inner.x, ry, inner.w, ROW_H);
            radio(
                scene,
                ctx,
                Rect::new(row.x, row.y + 6.0, 16.0, 16.0),
                current == Some(choice),
            );
            if dialog.focus == RollbackFocus::Choice && dialog.choice_cursor == choice {
                focus_ring(
                    scene,
                    ctx.theme,
                    ctx.mode,
                    Rect::new(row.x, row.y + 6.0, 16.0, 16.0),
                );
            }
            let nw = ctx.measurer.measure_width(name, ctx.base.size, false);
            label(
                scene,
                row.x + 24.0,
                row.y + 4.0,
                name,
                ctx.c("ink"),
                ctx.base,
                FontWeight::Medium,
                nw + 2.0,
            );
            let cx = row.x + 24.0 + nw.max(112.0) + 3.0 * u;
            label(
                scene,
                cx,
                row.y + 5.0,
                what,
                ctx.c("ink-3"),
                ctx.sm,
                FontWeight::Regular,
                (row.x + row.w - cx).max(40.0),
            );
            if let Some(extra) = extra {
                label(
                    scene,
                    cx,
                    row.y + 5.0 + ctx.sm.line_height,
                    extra,
                    ctx.c("ink-3"),
                    ctx.sm,
                    FontWeight::Regular,
                    (row.x + row.w - cx).max(40.0),
                );
            }
            let payload = match choice {
                FileRollbackChoice::KeepCurrent => "keep_current",
                FileRollbackChoice::RestoreBefore => "restore_before",
            };
            hit(
                scene,
                row,
                "rollback:choose",
                format!("{payload}|{}", file.path),
            );
            ry += ROW_H + if extra.is_some() { ROW_H * 0.6 } else { 0.0 };
        }
    }
}

fn render_diff_area(
    dialog: &mut RollbackDialog,
    file: &FileRollbackPlanFile,
    tab: DiffTab,
    rect: Rect,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let u = ctx.u;
    let geom = ctx.theme.geometry().clone();
    let message = |scene: &mut SceneBuilder, text: String, color: Color| {
        label(
            scene,
            rect.x,
            rect.y + u,
            text,
            color,
            ctx.sm,
            FontWeight::Regular,
            rect.w,
        );
    };
    if !text_compare_allowed(file) {
        no_text_compare(file, rect, ctx, scene);
        return;
    }
    match dialog.diffs.get(&(file.path.clone(), tab)) {
        None | Some(DiffLoad::Loading) => {
            message(scene, "Loading compare".to_owned(), ctx.c("ink-3"));
        }
        Some(DiffLoad::Failed(err)) => {
            message(
                scene,
                format!("Could not load the compare: {err}"),
                ctx.c("err"),
            );
        }
        Some(DiffLoad::Ready(FileRollbackDiff::TooLarge { .. })) => {
            no_text_compare(file, rect, ctx, scene);
        }
        Some(DiffLoad::Ready(FileRollbackDiff::Lines { lines })) => {
            let lines = lines.clone();
            let total_h = lines.len() as f32 * DIFF_ROW_H;
            dialog.diff_max_scroll = (total_h - rect.h).max(0.0);
            dialog.diff_scroll = dialog.diff_scroll.clamp(0.0, dialog.diff_max_scroll);
            scene.fill_rect(rect, ctx.c("well"), geom.radius_block);
            scene.push_clip(rect);
            let first = (dialog.diff_scroll / DIFF_ROW_H).floor() as usize;
            let visible = (rect.h / DIFF_ROW_H).ceil() as usize + 1;
            for (i, line) in lines.iter().enumerate().skip(first).take(visible) {
                let y = rect.y + i as f32 * DIFF_ROW_H - dialog.diff_scroll;
                let (old, new, sign, text, bg, sign_fg) = match line {
                    FileRollbackDiffLine::Context {
                        old_ln,
                        new_ln,
                        text,
                    } => (Some(*old_ln), Some(*new_ln), " ", text, None, "ink-3"),
                    FileRollbackDiffLine::Add { new_ln, text } => (
                        None,
                        Some(*new_ln),
                        "+",
                        text,
                        Some("diff-add"),
                        "diff-add-ink",
                    ),
                    FileRollbackDiffLine::Del { old_ln, text } => (
                        Some(*old_ln),
                        None,
                        "-",
                        text,
                        Some("diff-del"),
                        "diff-del-ink",
                    ),
                };
                if let Some(bg) = bg {
                    scene.fill_rect(Rect::new(rect.x, y, rect.w, DIFF_ROW_H), ctx.c(bg), 0.0);
                }
                let ln_col = ctx.c(sign_fg);
                if let Some(o) = old {
                    mono_label(
                        scene,
                        rect.x + u,
                        y,
                        o.to_string(),
                        ln_col,
                        ctx.code,
                        FontWeight::Regular,
                        36.0,
                    );
                }
                if let Some(n) = new {
                    mono_label(
                        scene,
                        rect.x + 40.0 + u,
                        y,
                        n.to_string(),
                        ln_col,
                        ctx.code,
                        FontWeight::Regular,
                        36.0,
                    );
                }
                mono_label(
                    scene,
                    rect.x + 80.0 + u,
                    y,
                    sign,
                    ln_col,
                    ctx.code,
                    FontWeight::Regular,
                    12.0,
                );
                mono_label(
                    scene,
                    rect.x + 96.0 + u,
                    y,
                    text.clone(),
                    ctx.c("ink"),
                    ctx.code,
                    FontWeight::Regular,
                    (rect.w - 96.0 - 2.0 * u).max(0.0),
                );
            }
            scene.pop_clip();
            hit_styled(scene, rect, "rollback:diff_area", "", HitHoverStyle::None);
        }
    }
}

fn no_text_compare(
    file: &FileRollbackPlanFile,
    rect: Rect,
    ctx: &Ctx<'_>,
    scene: &mut SceneBuilder,
) {
    let mut y = rect.y + ctx.u;
    label(
        scene,
        rect.x,
        y,
        "No text compare for this file.",
        ctx.c("ink-3"),
        ctx.sm,
        FontWeight::Regular,
        rect.w,
    );
    y += ctx.sm.line_height + ctx.u;
    for (name, img) in [
        ("Before", file.before.as_ref()),
        ("After", file.after.as_ref()),
        ("Now on disk", file.current.as_ref()),
    ] {
        mono_label(
            scene,
            rect.x,
            y,
            image_chip_text(name, img),
            ctx.c("ink"),
            ctx.xs,
            FontWeight::Regular,
            rect.w,
        );
        y += ctx.xs.line_height;
    }
}

/// Outcome word of one record row and its color token (section 15.6).
pub fn outcome_word(
    row: Option<&FileRollbackFileRow>,
    choice: FileRollbackChoice,
) -> (String, &'static str) {
    if let Some(r) = row {
        if r.state == FileRollbackFileState::Unknown {
            return ("unknown after a crash".to_owned(), "warn");
        }
        if let Some(outcome) = r.outcome {
            return match outcome {
                FileRollbackOutcome::Restored => ("restored".to_owned(), "ink"),
                FileRollbackOutcome::Deleted => ("deleted".to_owned(), "ink"),
                FileRollbackOutcome::Recreated => ("recreated".to_owned(), "ink"),
                FileRollbackOutcome::Kept => ("kept".to_owned(), "ink-3"),
                FileRollbackOutcome::Stale => (
                    match r.error.as_deref().filter(|error| !error.trim().is_empty()) {
                        Some(error) => format!("Write conflict. {error}"),
                        None => "changed during review, not touched".to_owned(),
                    },
                    "warn",
                ),
                FileRollbackOutcome::Failed => (
                    match &r.error {
                        Some(e) => format!("failed: {e}"),
                        None => "failed".to_owned(),
                    },
                    "err",
                ),
                FileRollbackOutcome::Pending => ("pending".to_owned(), "accent"),
            };
        }
    }
    match choice {
        FileRollbackChoice::KeepCurrent => ("kept".to_owned(), "ink-3"),
        FileRollbackChoice::RestoreBefore => ("pending".to_owned(), "accent"),
    }
}

/// Row model of one file of a record card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordRow {
    pub path: String,
    pub change: FileRollbackChange,
    pub word: String,
    pub color: &'static str,
    pub restored: bool,
    pub partial: bool,
    versions: Vec<SavedVersion>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SavedVersion {
    hash: String,
    label: String,
    download_path: String,
}

/// Rows of a record card from its immutable meta and the projected file rows.
pub fn record_rows(meta: &FileRollbackMeta, rows: &[FileRollbackFileRow]) -> Vec<RecordRow> {
    meta.files
        .iter()
        .map(|f| {
            let row = rows.iter().find(|r| r.path == f.path);
            let (word, color) = outcome_word(row, f.choice);
            let outcome = row.and_then(|r| r.outcome);
            let mut versions = Vec::new();
            if let Some(hash) = row
                .and_then(|r| r.saved_blob_hash.as_ref())
                .or(f.saved_blob_hash.as_ref())
            {
                versions.push(SavedVersion {
                    hash: hash.clone(),
                    label: "Before rollback".to_owned(),
                    download_path: f.path.clone(),
                });
            }
            if let Some(row) = row {
                for (index, image) in row.preserved.iter().enumerate() {
                    let version = index + 1;
                    versions.push(SavedVersion {
                        hash: image.hash.clone(),
                        label: format!("Displaced version {version}"),
                        download_path: format!("{}.displaced-{version}", f.path),
                    });
                }
            }
            RecordRow {
                path: f.path.clone(),
                change: f.change,
                word,
                color,
                versions,
                restored: matches!(
                    outcome,
                    Some(
                        FileRollbackOutcome::Restored
                            | FileRollbackOutcome::Deleted
                            | FileRollbackOutcome::Recreated
                    )
                ),
                partial: matches!(
                    outcome,
                    Some(FileRollbackOutcome::Stale | FileRollbackOutcome::Failed)
                ) || row.is_some_and(|row| row.state == FileRollbackFileState::Unknown),
            }
        })
        .collect()
}

const RECORD_SAVE: &str = "Save replaced version as";
const RECORD_UNDO: &str = "Undo rollback";
const RECORD_FILE_H: f32 = 20.0;
const RECORD_ACTION_H: f32 = 28.0;
const RECORD_VERSION_H: f32 = 40.0;

pub(crate) fn fitted_label(
    scene: &mut SceneBuilder,
    measurer: &dyn TextMeasurer,
    bounds: Rect,
    run: TextRun<'_>,
) {
    if bounds.w <= 0.0 || run.text.is_empty() {
        return;
    }
    let width = |text: &str| {
        measurer.measure_weighted(text, run.metrics.size, run.metrics.mono, run.weight)
    };
    let mut fitted = run.text.to_owned();
    if width(&fitted) > bounds.w {
        let mut low = 5;
        let mut high = fitted.chars().count();
        fitted.clear();
        while low <= high {
            let keep = low + (high - low) / 2;
            let trial = truncate_middle(run.text, keep);
            if width(&trial) <= bounds.w {
                fitted = trial;
                low = keep + 1;
            } else {
                high = keep - 1;
            }
        }
        if fitted.is_empty() && width("…") <= bounds.w {
            fitted.push('…');
        }
    }
    if let Some(line) = wrap_text_runs(
        measurer,
        &[TextRun {
            text: &fitted,
            ..run
        }],
        f32::INFINITY,
    )
    .first()
    {
        scene.text_run_line(bounds.x, bounds.y + (bounds.h - line.height) * 0.5, line);
    }
}

struct RecordLayout {
    body_width: f32,
    file_details: Vec<Vec<String>>,
    files_height: f32,
    save_width: Option<f32>,
    undo_width: Option<f32>,
    wrap_actions: bool,
}

impl RecordLayout {
    fn new(
        rows: &[RecordRow],
        allow_undo: bool,
        width: f32,
        u: f32,
        sm: TypeMetrics,
        measurer: &dyn TextMeasurer,
    ) -> Self {
        let body_width = (width - 6.0 * u).max(1.0);
        let file_details: Vec<_> = rows
            .iter()
            .map(|row| {
                if row.partial {
                    measurer.wrap_lines(&row.word, (body_width - 16.0).max(1.0), sm.size, false)
                } else {
                    Vec::new()
                }
            })
            .collect();
        let files_height = file_details
            .iter()
            .map(|lines| RECORD_FILE_H + lines.len() as f32 * sm.line_height + u)
            .sum();
        let save_width = rows
            .iter()
            .any(|r| !r.versions.is_empty())
            .then(|| button_width(measurer, RECORD_SAVE, sm, u).min(body_width));
        let undo_width = (allow_undo && rows.iter().any(|r| r.restored))
            .then(|| button_width(measurer, RECORD_UNDO, sm, u).min(body_width));
        let wrap_actions = save_width
            .zip(undo_width)
            .is_some_and(|(save, undo)| save + undo + 2.0 * u > body_width);
        Self {
            body_width,
            file_details,
            files_height,
            save_width,
            undo_width,
            wrap_actions,
        }
    }

    fn actions_height(&self) -> f32 {
        if self.wrap_actions {
            2.0 * RECORD_ACTION_H
        } else if self.save_width.is_some() || self.undo_width.is_some() {
            RECORD_ACTION_H
        } else {
            0.0
        }
    }
}

/// Height of a record card.
pub fn measure_record_card(
    rows: &[RecordRow],
    save_open: bool,
    allow_undo: bool,
    width: f32,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
) -> f32 {
    let geom = theme.geometry();
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let layout = RecordLayout::new(rows, allow_undo, width, geom.space_unit, sm, measurer);
    let saves = if save_open {
        rows.iter().map(|r| r.versions.len()).sum::<usize>() as f32 * RECORD_VERSION_H
    } else {
        0.0
    };
    32.0 + geom.space_unit
        + 22.0
        + layout.files_height
        + 8.0
        + layout.actions_height()
        + saves
        + 8.0
}

/// Renders the `file_rollback` record card in the transcript.
#[allow(clippy::too_many_arguments)]
pub fn render_record_card(
    node_id: i64,
    meta: &FileRollbackMeta,
    rows: &[RecordRow],
    time_label: &str,
    focused: bool,
    save_open: bool,
    allow_undo: bool,
    bounds: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry().clone();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let c = |t: &str| theme.color(mode, t);
    scene.fill_rect(bounds, c("card"), geom.radius_card);
    scene.stroke_rect(
        bounds,
        if focused { c("accent") } else { c("sep") },
        1.0,
        geom.radius_card,
        false,
    );
    hit_styled(scene, bounds, "card:focus", node_id.to_string(), HitHoverStyle::None);
    let partial = rows.iter().any(|r| r.partial);
    let (cap_text, cap_color) = if partial {
        ("(!) Partly rolled back", c("warn"))
    } else {
        ("(o) Files rolled back", c("ok"))
    };
    let cap_w = measurer.measure_weighted(cap_text, xs.size, false, FontWeight::Medium) + 4.0 * u;
    let cap = Rect::new(bounds.x + 3.0 * u, bounds.y + 6.0, cap_w, 20.0);
    scene.stroke_rect(cap, cap_color, 1.0, 10.0, false);
    label(
        scene,
        cap.x + 2.0 * u,
        cap.y + 2.0,
        cap_text,
        cap_color,
        xs,
        FontWeight::Medium,
        cap_w,
    );
    let tw = measurer.measure_width(time_label, xs.size, false);
    let time_x = bounds.x + bounds.w - 3.0 * u - tw;
    let step = format!("to before step {}", meta.range.first_step);
    let step_x = cap.x + cap.w + 2.0 * u;
    fitted_label(
        scene,
        measurer,
        Rect::new(step_x, bounds.y + 6.0, time_x - step_x - u, 20.0),
        TextRun {
            text: &step,
            metrics: sm,
            weight: FontWeight::Medium,
            color: c("ink"),
            background: None,
        },
    );
    label(
        scene,
        time_x,
        bounds.y + 9.0,
        time_label,
        c("ink-3"),
        xs,
        FontWeight::Regular,
        tw + 2.0,
    );
    scene.line(
        bounds.x + 2.0,
        bounds.y + 31.5,
        bounds.x + bounds.w - 2.0,
        bounds.y + 31.5,
        c("sep"),
        1.0,
    );

    let layout = RecordLayout::new(rows, allow_undo, bounds.w, u, sm, measurer);
    let body_x = bounds.x + 3.0 * u;
    let mut y = bounds.y + 32.0 + u;
    let restored = rows.iter().filter(|r| r.restored).count();
    let kept = rows.iter().filter(|r| r.word == "kept").count();
    let needs_review = rows.iter().filter(|r| r.partial).count();
    let mut counts = format!("Restored {restored}   Kept {kept}");
    if needs_review > 0 {
        counts.push_str(&format!("   Needs review {needs_review}"));
    }
    label(
        scene,
        body_x,
        y,
        counts,
        c("ink-3"),
        sm,
        FontWeight::Regular,
        layout.body_width,
    );
    y += 22.0;
    let code = type_metrics(geom.text_base, TypeStep::Code);
    let right = body_x + layout.body_width;
    for (r, details) in rows.iter().zip(&layout.file_details) {
        let path_x = body_x + 16.0;
        let status_w = if details.is_empty() {
            measurer.measure_width(&r.word, sm.size, false)
        } else {
            0.0
        };
        let path_width = (right - path_x - status_w - u).max(0.0);
        mono_label(
            scene,
            body_x,
            y,
            change_letter(r.change),
            c("ink-3"),
            xs,
            FontWeight::Semibold,
            12.0,
        );
        fitted_label(
            scene,
            measurer,
            Rect::new(path_x, y, path_width, RECORD_FILE_H),
            TextRun {
                text: &r.path,
                metrics: code,
                weight: FontWeight::Regular,
                color: c("ink"),
                background: None,
            },
        );
        if details.is_empty() {
            label(
                scene,
                right - status_w,
                y,
                &r.word,
                c(r.color),
                sm,
                FontWeight::Regular,
                status_w,
            );
        }
        y += RECORD_FILE_H;
        for line in details {
            label(
                scene,
                path_x,
                y,
                line,
                c(r.color),
                sm,
                FontWeight::Regular,
                right - path_x,
            );
            y += sm.line_height;
        }
        y += u;
    }
    y = bounds.y + 32.0 + u + 22.0 + layout.files_height + 8.0;

    if let Some(w) = layout.undo_width {
        let r = Rect::new(body_x, y, w, 24.0);
        button(
            scene,
            theme,
            mode,
            r,
            RECORD_UNDO,
            sm,
            ButtonKind::Secondary,
            false,
            false,
        );
        hit_styled(scene, r, "rollback:undo", node_id.to_string(), button_hover(theme, r, ButtonKind::Secondary));
    }
    if let Some(w) = layout.save_width {
        let (x, y) = if layout.wrap_actions {
            (body_x, y + RECORD_ACTION_H)
        } else {
            (
                body_x + layout.undo_width.map_or(0.0, |width| width + 2.0 * u),
                y,
            )
        };
        let r = Rect::new(x, y, w, 24.0);
        button(
            scene,
            theme,
            mode,
            r,
            RECORD_SAVE,
            sm,
            ButtonKind::Ghost,
            false,
            false,
        );
        hit_styled(scene, r, "rollback:save_menu", node_id.to_string(), button_hover(theme, r, ButtonKind::Ghost));
    }
    y += layout.actions_height();
    if save_open {
        let download = "Download";
        let download_width = measurer.measure_width(download, sm.size, false) + 4.0;
        for r in rows {
            for version in &r.versions {
                let row = Rect::new(body_x, y, layout.body_width, RECORD_VERSION_H);
                mono_label(
                    scene,
                    row.x,
                    row.y + 2.0,
                    &r.path,
                    c("ink"),
                    sm,
                    FontWeight::Regular,
                    row.w,
                );
                label(
                    scene,
                    row.x,
                    row.y + 20.0,
                    format!("{} ({})", version.label, short_hash(&version.hash, 8)),
                    c("ink-3"),
                    xs,
                    FontWeight::Regular,
                    (row.w - download_width - u).max(1.0),
                );
                label(
                    scene,
                    right - download_width,
                    row.y + 18.0,
                    download,
                    c("accent"),
                    sm,
                    FontWeight::Medium,
                    download_width,
                );
                hit(
                    scene,
                    row,
                    "rollback:save_blob",
                    format!("{}|{}", version.hash, version.download_path),
                );
                y += RECORD_VERSION_H;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn must<T, E: std::fmt::Display>(res: Result<T, E>) -> T {
        match res {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        }
    }

    fn sample_plan() -> FileRollbackPlan {
        must(serde_json::from_value(json!({
            "kind": "file_rollback_plan",
            "plan_id": "rbp_7c1e90ab", "plan_fp": "c2d40e81a7f93b55",
            "range": {"anchor_node_id": 812, "tip_node_id": 845, "steps": 6, "first_step": 3},
            "files": [
              {"path": "src/net.rs", "change": "modified", "status": "conflict", "conflict": "edited_after",
               "default_choice": "keep_current", "call_node_ids": [815, 830], "binary": false,
               "before": {"hash": "a41d0c9e11", "bytes": 1843, "lines": 61},
               "after": {"hash": "71be04d922", "bytes": 2410, "lines": 79},
               "current": {"hash": "3f9a1c2b33", "bytes": 2502, "lines": 82, "modified_ms": 1796940000000u64}},
              {"path": "src/retry.rs", "change": "added", "status": "clean", "default_choice": "restore_before",
               "call_node_ids": [818], "binary": false, "before": null,
               "after": {"hash": "0b8e", "bytes": 1520, "lines": 58},
               "current": {"hash": "0b8e", "bytes": 1520, "lines": 58}},
              {"path": "tests/old.rs", "change": "deleted", "status": "clean", "default_choice": "restore_before",
               "call_node_ids": [820], "binary": false,
               "before": {"hash": "77aa", "bytes": 900, "lines": 31}, "after": null, "current": null},
              {"path": "img/logo.png", "change": "modified", "status": "no_saved_copy",
               "default_choice": "keep_current", "call_node_ids": [821], "binary": true,
               "before": null, "after": {"hash": "99", "bytes": 3000000, "lines": null},
               "current": {"hash": "99", "bytes": 3000000, "lines": null}},
              {"path": "README.md", "change": "modified", "status": "already_restored",
               "call_node_ids": [822], "binary": false,
               "before": {"hash": "11", "bytes": 10, "lines": 1}, "after": {"hash": "22", "bytes": 12, "lines": 1},
               "current": {"hash": "11", "bytes": 10, "lines": 1}}
            ],
            "untracked": [{"call_node_id": 820, "tool": "bash", "summary": "cargo fmt"}],
            "blocked": null
        })))
    }

    fn open(plan: FileRollbackPlan) -> RollbackDialog {
        RollbackDialog::open(
            plan,
            RollbackRequest::Range {
                anchor: Some(812),
                tip: 845,
            },
            &ClientState::new(false),
            1000,
            None,
        )
    }

    #[test]
    fn plan_defaults_drive_choices_selections_and_what_happens() {
        let d = open(sample_plan());
        assert!(d.is_drawer());
        assert_eq!(d.restore_count(), 2);
        assert_eq!(d.keep_count(), 2);
        assert_eq!(d.selected.as_deref(), Some("src/net.rs"));
        assert_eq!(
            d.row_order(),
            vec!["src/net.rs", "src/retry.rs", "tests/old.rs", "img/logo.png"]
        );
        let sel = d.selections();
        assert_eq!(sel.len(), 4);
        assert!(sel.iter().all(|s| s.path != "README.md"));
        assert_eq!(
            what_happens(&d.plan, &d.choices, true),
            vec![
                "Writes 2 files. Saves each file it overwrites first.",
                "Keeps 2 files as they are now.",
                "The conversation stays. The 6 steps are marked Files rolled back.",
                "Every branch shares this folder and sees these files.",
                "The shell command above is not undone.",
                "1 file created in these steps is deleted.",
                "The agent is told about this rollback in its next turn.",
            ]
        );
        assert_eq!(d.lead(), "Restore 2 files to how they were before step 3.");
        assert_eq!(d.approve_label(), "Roll back 2 files");
        assert_eq!(
            d.file("img/logo.png").map(text_compare_allowed),
            Some(false)
        );
        assert_eq!(d.file("src/net.rs").map(text_compare_allowed), Some(true));
    }

    #[test]
    fn a_rewind_in_the_conflict_drawer_stays_a_file_review() {
        let mut d = open(sample_plan());
        d.set_rewind(Some(9));
        assert_eq!((d.rewind_node, d.rewinds_conversation()), (None, None));
        assert_eq!(d.approve_label(), "Roll back 2 files");
        assert_eq!(
            untracked_warning(&d.plan).as_deref(),
            Some("1 file changed by commands is not restored.")
        );
    }

    #[test]
    fn confirm_needs_arming_and_mod_enter_while_enter_on_approve_only_hints() {
        let mut d = open(sample_plan());
        assert_eq!(d.focus, RollbackFocus::Cancel);
        assert_eq!(
            d.handle_key("Enter", true, false, false, 1200, 1400.0),
            RollbackKeyOutcome::Nothing
        );
        assert_eq!(
            d.handle_key("Enter", true, false, false, 1500, 1400.0),
            RollbackKeyOutcome::Apply
        );
        assert_eq!(
            d.handle_key("Enter", true, false, true, 1600, 1400.0),
            RollbackKeyOutcome::Nothing
        );

        d.focus = RollbackFocus::Approve;
        for key in ["Enter", " "] {
            assert_eq!(
                d.handle_key(key, false, false, false, 2000, 1400.0),
                RollbackKeyOutcome::Nothing
            );
            assert_eq!(d.hint_until_ms, Some(4000));
        }
        d.focus = RollbackFocus::Cancel;
        assert_eq!(
            d.handle_key("Enter", false, false, false, 2000, 1400.0),
            RollbackKeyOutcome::Cancel
        );

        d.phase = RollbackPhase::Applying {
            op_id: "op-1".to_owned(),
        };
        assert_eq!(
            d.handle_key("Escape", false, false, false, 2000, 1400.0),
            RollbackKeyOutcome::Nothing
        );
        assert!(!d.can_apply(5000));

        d.phase = RollbackPhase::Refused {
            code: "plan_expired".to_owned(),
            message: "expired".to_owned(),
        };
        assert!(!d.can_apply(5000));
        d.focus = RollbackFocus::Approve;
        assert_eq!(
            d.handle_key("Enter", false, false, false, 5000, 1400.0),
            RollbackKeyOutcome::CheckAgain
        );
    }

    #[test]
    fn list_keys_move_toggle_choose_and_never_cancel_on_controls() {
        let mut d = open(sample_plan());
        d.focus = RollbackFocus::FileList;
        assert_eq!(
            d.handle_key("2", false, false, false, 2000, 1400.0),
            RollbackKeyOutcome::Nothing
        );
        assert_eq!(
            d.choices.get("src/net.rs"),
            Some(&FileRollbackChoice::RestoreBefore)
        );
        assert_eq!(
            d.handle_key("1", false, false, false, 2000, 1400.0),
            RollbackKeyOutcome::Nothing
        );
        assert_eq!(
            d.choices.get("src/net.rs"),
            Some(&FileRollbackChoice::KeepCurrent)
        );
        assert_eq!(
            d.handle_key("Enter", false, false, false, 2000, 1400.0),
            RollbackKeyOutcome::Nothing
        );

        d.handle_key("ArrowDown", false, false, false, 2000, 1400.0);
        assert_eq!(d.selected.as_deref(), Some("src/retry.rs"));
        d.handle_key("2", false, false, false, 2000, 1400.0);
        d.handle_key(" ", false, false, false, 2000, 1400.0);
        assert_eq!(
            d.choices.get("src/retry.rs"),
            Some(&FileRollbackChoice::KeepCurrent)
        );
        assert_eq!(d.approve_label(), "Roll back 1 file");

        d.handle_key("ArrowDown", false, false, false, 2000, 1400.0);
        d.handle_key("ArrowDown", false, false, false, 2000, 1400.0);
        assert_eq!(d.selected.as_deref(), Some("img/logo.png"));
        d.handle_key(" ", false, false, false, 2000, 1400.0);
        d.set_choice("img/logo.png", FileRollbackChoice::RestoreBefore);
        assert_eq!(
            d.choices.get("img/logo.png"),
            Some(&FileRollbackChoice::KeepCurrent)
        );

        d.focus = RollbackFocus::DiffTabs;
        d.handle_key("ArrowRight", false, false, false, 2000, 1400.0);
        assert_eq!(d.tab, DiffTab::SinceAgent);
        assert_eq!(
            d.handle_key("Enter", false, false, false, 2000, 1400.0),
            RollbackKeyOutcome::Nothing
        );

        d.select("src/net.rs");
        assert_eq!(
            d.wanted_diff(),
            Some(("src/net.rs".to_owned(), DiffTab::SinceAgent))
        );
        assert_eq!(
            DiffTab::from_versions(FileRollbackVersion::After, FileRollbackVersion::Current),
            Some(DiffTab::SinceAgent)
        );
        d.focus = RollbackFocus::Choice;
        d.handle_key("ArrowDown", false, false, false, 2000, 1400.0);
        d.handle_key("Enter", false, false, false, 2000, 1400.0);
        assert_eq!(
            d.choices.get("src/net.rs"),
            Some(&FileRollbackChoice::RestoreBefore)
        );
        let net = d.file("src/net.rs").cloned();
        assert_eq!(
            net.map(|f| d.conflict_text(&f)),
            Some("Changed after step 8".to_owned())
        );
    }

    #[test]
    fn record_rows_merge_settled_outcomes_and_unknown_after_crash() {
        let meta: FileRollbackMeta = must(serde_json::from_value(json!({
            "range": {"anchor_node_id": 812, "tip_node_id": 845, "steps": 6, "first_step": 3},
            "plan_fp": "c2d4",
            "files": [
                {"path": "src/net.rs", "change": "modified", "choice": "restore_before"},
                {"path": "src/retry.rs", "change": "added", "choice": "keep_current"},
                {"path": "tests/old.rs", "change": "deleted", "choice": "restore_before"},
                {"path": "src/lib.rs", "change": "modified", "choice": "restore_before"}
            ]
        })));
        let rows: Vec<FileRollbackFileRow> = must(serde_json::from_value(json!([
            {"node_id": 900, "path": "src/net.rs", "state": "done", "outcome": "restored", "saved_blob_hash": "ab12"},
            {"node_id": 900, "path": "tests/old.rs", "state": "unknown", "outcome": null},
            {"node_id": 900, "path": "src/lib.rs", "state": "done", "outcome": "failed", "error": "symlink"}
        ])));
        let out = record_rows(&meta, &rows);
        let words: Vec<&str> = out.iter().map(|r| r.word.as_str()).collect();
        assert_eq!(
            words,
            vec![
                "restored",
                "kept",
                "unknown after a crash",
                "failed: symlink"
            ]
        );
        assert_eq!(
            out.first()
                .and_then(|r| r.versions.first())
                .map(|v| v.hash.as_str()),
            Some("ab12")
        );
        assert!(out.iter().any(|r| r.partial));
        let theme = ThemeTokenStore::from_embedded();
        let measurer = vf_gpui::text::CachedTextMeasurer::new();
        assert!(
            measure_record_card(&out, true, true, 600.0, &theme, &measurer)
                > measure_record_card(&out, false, true, 600.0, &theme, &measurer)
        );
    }

    fn stale_record(
        mut row: serde_json::Value,
        width: f32,
        save_open: bool,
    ) -> vf_gpui::scene::SceneFrame {
        let Some(fields) = row.as_object_mut() else {
            panic!("rollback fixture must be an object");
        };
        fields.insert("node_id".to_owned(), json!(900));
        fields.insert("path".to_owned(), json!("src/net.rs"));
        fields.insert("state".to_owned(), json!("done"));
        fields.insert("outcome".to_owned(), json!("stale"));
        let row = must(serde_json::from_value(row));
        let meta: FileRollbackMeta = must(serde_json::from_value(json!({
            "range": {"anchor_node_id": 812, "tip_node_id": 845, "steps": 6, "first_step": 3},
            "plan_fp": "c2d4",
            "files": [
                {"path": "src/net.rs", "change": "modified", "choice": "restore_before"}
            ]
        })));
        let rows = record_rows(&meta, &[row]);
        let theme = ThemeTokenStore::from_embedded();
        let measurer = vf_gpui::text::CachedTextMeasurer::new();
        let height = measure_record_card(&rows, save_open, true, width, &theme, &measurer);
        let mut scene = SceneBuilder::new(width, height, 2.0);
        render_record_card(
            900,
            &meta,
            &rows,
            "10:15",
            false,
            save_open,
            true,
            Rect::new(0.0, 0.0, width, height),
            &theme,
            ThemeMode::Light,
            &measurer,
            &mut scene,
        );
        scene.finish()
    }

    fn scene_text(scene: &vf_gpui::scene::SceneFrame) -> String {
        scene
            .commands
            .iter()
            .filter_map(|command| match command {
                vf_gpui::scene::DrawCommand::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn record_card_reports_precheck_stale_as_untouched() {
        let card = stale_record(json!({}), 320.0, true);
        let text = scene_text(&card);
        assert!(text.contains("changed during review, not touched"));
        assert!(!text.contains("Write conflict"));
        assert!(
            card.hit_regions
                .iter()
                .all(|hit| hit.action != "rollback:save_blob")
        );
    }

    #[test]
    fn diff_tail_preserves_raw_and_blockers_in_read_only_review() {
        let mut plan = sample_plan();
        plan.files.clear();
        plan.blocked = Some(FileRollbackBlocked::RunActive);
        plan.blockers = must(serde_json::from_value(json!([
            {"addr": {"session": "another-session", "branch": "main"}, "run_id": 17, "epoch": 3},
            {"addr": {"session": "second-session", "branch": "review"}, "run_id": 21, "epoch": 2}
        ])));
        let mut dialog = open(plan);
        let theme = ThemeTokenStore::from_embedded();
        let measurer = vf_gpui::text::CachedTextMeasurer::new();
        for width in [390.0, 1440.0] {
            let mut scene = SceneBuilder::new(width, 700.0, 2.0);
            render_rollback(
                &mut dialog,
                1,
                width,
                700.0,
                2000,
                false,
                &theme,
                ThemeMode::Light,
                &measurer,
                Keycaps::default(),
                &mut scene,
            );
            let frame = scene.finish();
            let text = scene_text(&frame);
            for visible in [
                "Rollback blocked",
                "Run 17 · epoch 3",
                "another-session / main",
                "Run 21 · epoch 2",
                "second-session / review",
                "Close",
                "Check again",
            ] {
                assert!(text.contains(visible), "{visible} missing from {text}");
            }
            let actions: Vec<_> = frame
                .hit_regions
                .iter()
                .filter(|hit| hit.action != "rollback:noop")
                .map(|hit| hit.action.as_str())
                .collect();
            assert_eq!(actions, ["rollback:cancel", "rollback:check_again"]);
        }
        assert!(!dialog.can_apply(2000));
        assert_eq!(
            dialog.handle_key("Enter", true, false, false, 2000, 390.0),
            RollbackKeyOutcome::Nothing
        );
        dialog.handle_key("Tab", false, false, false, 2000, 390.0);
        assert_eq!(
            dialog.handle_key("Enter", false, false, false, 2000, 390.0),
            RollbackKeyOutcome::CheckAgain
        );
        assert_eq!(
            dialog.handle_key("Escape", false, false, false, 2000, 390.0),
            RollbackKeyOutcome::Cancel
        );
    }

    #[test]
    fn record_card_shows_write_conflict_and_links_every_preserved_version() {
        let error = "File changed during rollback. File retained as .vf-rollback-0123456789abcdef.";
        let settled = must(serde_json::from_value(json!({
            "path": "src/net.rs",
            "outcome": "stale",
            "error": error,
            "saved_blob_hash": "01234567aaaa",
            "preserved": [
                {"hash": "00000001bbbb", "bytes": 100, "lines": 2},
                {"hash": "00000002cccc", "bytes": 200, "lines": 4}
            ]
        })));
        let pending = must(serde_json::from_value(json!({
            "path": "src/net.rs",
            "outcome": "pending",
            "saved_blob_hash": "01234567aaaa"
        })));
        let mut state = ClientState::new(false);
        state.apply_rollback_outcomes(900, &[settled]);
        state.apply_rollback_outcomes(900, &[pending]);
        let Some(row) = state.rollback_rows.get(&900).and_then(|rows| rows.first()) else {
            panic!("missing rollback row");
        };
        assert_eq!(row.outcome, Some(FileRollbackOutcome::Stale));
        assert_eq!(row.error.as_deref(), Some(error));
        let card = stale_record(json!(row), 320.0, true);
        let text = scene_text(&card);
        assert!(!text.to_lowercase().contains("not touched"));
        assert!(text.contains(&format!("Write conflict. {error}")), "{text}");
        for label in [
            "Before rollback (01234567)",
            "Displaced version 1 (00000001)",
            "Displaced version 2 (00000002)",
        ] {
            assert!(text.contains(label), "{text}");
        }
        let downloads: Vec<_> = card
            .hit_regions
            .iter()
            .filter(|hit| hit.action == "rollback:save_blob")
            .map(|hit| {
                assert!(hit.rect.y + hit.rect.h <= card.height);
                hit.payload.as_str()
            })
            .collect();
        assert_eq!(
            downloads,
            [
                "01234567aaaa|src/net.rs",
                "00000001bbbb|src/net.rs.displaced-1",
                "00000002cccc|src/net.rs.displaced-2",
            ]
        );
    }

    #[test]
    fn long_drawer_list_scrolls_follows_the_keyboard_and_skips_rows_out_of_view() {
        let mut files = vec![json!({
            "path": "src/net.rs", "change": "modified", "status": "conflict", "conflict": "edited_after",
            "default_choice": "keep_current", "call_node_ids": [2], "binary": false,
            "before": {"hash": "a", "bytes": 1, "lines": 1}, "after": {"hash": "b", "bytes": 1, "lines": 1},
            "current": {"hash": "c", "bytes": 1, "lines": 1}
        })];
        for i in 0..300 {
            files.push(json!({
                "path": format!("gen/file{i:03}.rs"), "change": "modified", "status": "clean",
                "default_choice": "restore_before", "call_node_ids": [2], "binary": false,
                "before": {"hash": "a", "bytes": 1, "lines": 1}, "after": {"hash": "b", "bytes": 1, "lines": 1},
                "current": {"hash": "b", "bytes": 1, "lines": 1}
            }));
        }
        let plan: FileRollbackPlan = must(serde_json::from_value(json!({
            "kind": "file_rollback_plan", "plan_id": "p", "plan_fp": "f",
            "range": {"anchor_node_id": 1, "tip_node_id": 2, "steps": 1, "first_step": 1},
            "files": files, "untracked": [], "blocked": null
        })));
        let mut d = open(plan);
        let theme = ThemeTokenStore::from_embedded();
        let measurer = vf_gpui::text::CachedTextMeasurer::new();
        let render = |d: &mut RollbackDialog| {
            let mut scene = SceneBuilder::new(1400.0, 900.0, 1.0);
            render_rollback(
                d,
                1,
                1400.0,
                900.0,
                2000,
                false,
                &theme,
                ThemeMode::Dark,
                &measurer,
                Keycaps::default(),
                &mut scene,
            );
            scene.finish()
        };
        let frame = render(&mut d);
        let rows = frame
            .hit_regions
            .iter()
            .filter(|h| h.action == "rollback:open_file")
            .count();
        assert!(rows > 5 && rows < 60, "{rows}");
        assert!(d.max_scroll_y > 0.0);
        d.focus = RollbackFocus::FileList;
        for _ in 0..60 {
            d.handle_key("ArrowDown", false, false, false, 2000, 1400.0);
        }
        assert!(d.scroll_y > 0.0);
        let sel = d.selected.clone().unwrap_or_default();
        let top = d
            .row_tops
            .iter()
            .find(|(p, _)| *p == sel)
            .map_or(-1.0, |(_, t)| *t);
        assert!(top >= d.scroll_y && top + ROW_H <= d.scroll_y + d.view_h);
        let frame = render(&mut d);
        assert!(
            frame
                .hit_regions
                .iter()
                .any(|h| h.action == "rollback:open_file" && h.payload == sel)
        );
    }
}
