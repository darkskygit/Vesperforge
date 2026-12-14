//! The review of the branch's changes: starting and stopping it, reading its answers, and what a
//! person does with each finding.

use vf_harness_proto::review::{
    ReviewFindingStatus, ReviewStarted, ReviewStatus, ReviewView,
};

/// Whether `incoming` would step the review on screen back: an older review, fewer findings
/// of the same one, or an ended review turning running again.
fn is_behind(local: &ReviewView, incoming: &ReviewView) -> bool {
    if local.review_id != incoming.review_id {
        return local.started_ms > incoming.started_ms;
    }
    incoming.findings.len() < local.findings.len()
        || (local.status != ReviewStatus::Running && incoming.status == ReviewStatus::Running)
}

use super::*;
use crate::review_card::{ReviewKey, ReviewScroll};

/// Which review request an answer belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewReply {
    Start,
    Cancel,
    Finding,
    Fetch,
}

impl ReviewReply {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "start" => Self::Start,
            "cancel" => Self::Cancel,
            "finding" => Self::Finding,
            "fetch" => Self::Fetch,
            _ => return None,
        })
    }
}

impl VfWebApp {
    fn review_addr(&self) -> Option<(String, String)> {
        let session = self.state.session.as_ref().filter(|s| !s.uid.is_empty())?;
        Some((session.uid.clone(), session.active_branch.clone()))
    }

    /// The review key for the diff on screen.
    pub(crate) fn review_key(&self, has_changes: bool) -> ReviewKey {
        crate::review_card::review_key(
            self.state.review.as_ref(),
            self.state.workspace_diff.as_ref().map(|d| &d.file_hashes),
            has_changes,
            self.review_ui.starting,
            self.run_busy(),
        )
    }

    pub(crate) fn review_running(&self) -> bool {
        self.review_ui.starting
            || self
                .state
                .review
                .as_ref()
                .is_some_and(|r| r.status == ReviewStatus::Running)
    }

    /// `/review`, the drawer key and `r`: reviews the changes unless there are none or a run is
    /// changing them.
    pub(crate) fn start_review(&mut self, focus: Option<String>, intents: &mut Vec<ClientIntent>) {
        let Some((session_uid, branch_id)) = self.review_addr() else {
            return;
        };
        if self.is_offline() || self.review_running() {
            return;
        }
        let (_, files) = crate::bridge::build_changes(&self.state);
        if files.is_empty() {
            self.state.toast = Some(ToastMessage {
                text: "No changes to review".to_owned(),
                tone: Tone::Default,
            });
            self.state.toast_action = None;
            return;
        }
        if self.run_busy() {
            self.state.toast = Some(ToastMessage {
                text: "Wait for the run to finish".to_owned(),
                tone: Tone::Default,
            });
            self.state.toast_action = None;
            return;
        }
        self.review_ui.starting = true;
        intents.push(ClientIntent::StartReview {
            session_uid,
            branch_id,
            focus: focus.map(|f| f.trim().to_owned()).filter(|f| !f.is_empty()),
        });
    }

    fn set_finding_status(
        &mut self,
        finding_id: &str,
        status: ReviewFindingStatus,
        intents: &mut Vec<ClientIntent>,
    ) -> bool {
        let Some((session_uid, branch_id)) = self.review_addr() else {
            return false;
        };
        let Some(finding) = self
            .state
            .review
            .as_mut()
            .and_then(|r| r.findings.iter_mut().find(|f| f.id == finding_id))
        else {
            return false;
        };
        finding.status = status;
        self.review_ui.finding_seq += 1;
        let seq = self.review_ui.finding_seq;
        self.review_ui.pending_findings.insert(finding_id.to_owned(), (seq, status));
        intents.push(ClientIntent::SetReviewFinding {
            session_uid,
            branch_id,
            finding_id: finding_id.to_owned(),
            status,
            seq,
        });
        true
    }

    /// Puts a finding into the Deck draft after what is there, with a line reference when it
    /// names a place, and marks it steered. Nothing is sent.
    pub(crate) fn steer_finding(&mut self, finding_id: &str, intents: &mut Vec<ClientIntent>) {
        let Some((session_uid, branch_id)) = self.review_addr() else {
            return;
        };
        let Some(finding) = self
            .state
            .review
            .as_ref()
            .and_then(|r| r.findings.iter().find(|f| f.id == finding_id))
            .cloned()
        else {
            return;
        };
        let reference = match (&finding.path, finding.line, finding.end_line) {
            (Some(path), Some(line), Some(end)) if end > line => format!("@{path}:L{line}-{end} "),
            (Some(path), Some(line), _) => format!("@{path}:L{line} "),
            (Some(path), None, _) => format!("@{path} "),
            (None, _, _) => String::new(),
        };
        let addition = format!("{reference}{}", finding.body.trim());
        let draft = self.composer.draft_for(&session_uid, &branch_id).text;
        let text = if draft.trim().is_empty() {
            addition
        } else {
            format!("{}\n\n{addition}", draft.trim_end())
        };
        self.composer.set_draft_text(&session_uid, &branch_id, text);
        self.last_mention = None;
        self.set_finding_status(finding_id, ReviewFindingStatus::Steered, intents);
        if self.last_viewport.0 < crate::tokens::NARROW_BREAKPOINT && self.right_stage.is_drawer() {
            self.right_stage = crate::inspector::RightStageMode::Closed;
            self.drawer_anim.trigger(false, self.now_ms, self.reduced_motion);
        }
        self.composer.focused = true;
        self.deck_pulse_started_ms = Some(self.now_ms);
        intents.push(ClientIntent::FocusComposerAtEnd);
    }

    /// Hides a finding and offers `Undo` for six seconds. The focus moves to the next finding.
    pub(crate) fn dismiss_finding(&mut self, finding_id: &str, intents: &mut Vec<ClientIntent>) {
        let next = if self.review_ui.focus.as_deref() == Some(finding_id) {
            let order = self.review_order();
            let at = order.iter().position(|id| id == finding_id);
            at.and_then(|i| order.get(i + 1).or_else(|| i.checked_sub(1).and_then(|p| order.get(p))))
                .cloned()
        } else {
            self.review_ui.focus.clone()
        };
        if !self.set_finding_status(finding_id, ReviewFindingStatus::Dismissed, intents) {
            return;
        }
        self.review_ui.focus = next;
        self.review_ui.dismissed_at.insert(finding_id.to_owned(), self.now_ms);
        self.state.toast = None;
        self.state.toast_action = None;
        self.undo_toast = Some(UndoToast {
            text: "Dismissed".to_owned(),
            action_label: "Undo".to_owned(),
            action: "review:undo".to_owned(),
            payload: finding_id.to_owned(),
            until_ms: self.now_ms.saturating_add(UNDO_TOAST_MS),
            tone: Tone::Default,
        });
    }

    /// Finding ids in the order the drawer shows them.
    pub(crate) fn review_order(&self) -> Vec<String> {
        let (_, files) = crate::bridge::build_changes(&self.state);
        let overlay = crate::review_card::build_overlay(
            self.state.review.as_ref(),
            self.state.workspace_diff.as_ref().map(|d| &d.file_hashes),
            &files,
            &self.review_ui,
            self.now_ms,
            true,
        );
        overlay.ordered_ids(&files).into_iter().map(str::to_owned).collect()
    }

    /// Whether a file of the changes has findings that still count, which opens its card in
    /// full.
    pub(crate) fn file_has_review(&self, path: &str) -> bool {
        self.state.review.as_ref().is_some_and(|review| {
            crate::review_card::live_findings(
                review,
                self.state.workspace_diff.as_ref().map(|d| &d.file_hashes),
            )
            .any(|f| f.path.as_deref() == Some(path))
        })
    }

    /// `n` and `p`: moves the focus to the next or previous finding and scrolls to it.
    pub(crate) fn step_review_focus(&mut self, forward: bool) -> bool {
        let order = self.review_order();
        if order.is_empty() {
            return false;
        }
        let at = self
            .review_ui
            .focus
            .as_ref()
            .and_then(|id| order.iter().position(|o| o == id));
        let next = match (at, forward) {
            (None, true) => 0,
            (None, false) => order.len() - 1,
            (Some(i), true) => (i + 1).min(order.len() - 1),
            (Some(i), false) => i.saturating_sub(1),
        };
        let Some(id) = order.get(next).cloned() else {
            return false;
        };
        self.focused_diff_line = None;
        self.review_ui.collapsed.remove(&id);
        self.review_ui.scroll = Some(ReviewScroll::Finding(id.clone()));
        self.review_ui.focus = Some(id);
        true
    }

    /// The `review:*` actions of the Changes drawer and its toast.
    pub(super) fn handle_review_action(
        &mut self,
        action: &str,
        payload: &str,
        intents: &mut Vec<ClientIntent>,
    ) {
        match action {
            "review:start" => self.start_review(None, intents),
            "review:cancel" => {
                if let Some((session_uid, branch_id)) = self.review_addr()
                    && let Some(review) = self
                        .state
                        .review
                        .as_ref()
                        .filter(|r| r.status == ReviewStatus::Running)
                {
                    intents.push(ClientIntent::CancelReview {
                        session_uid,
                        branch_id,
                        review_id: review.review_id.clone(),
                    });
                }
            }
            "review:steer" => self.steer_finding(payload, intents),
            "review:dismiss" => self.dismiss_finding(payload, intents),
            "review:undo" => {
                self.undo_toast = None;
                if self.set_finding_status(payload, ReviewFindingStatus::Open, intents) {
                    self.review_ui.dismissed_at.remove(payload);
                    self.review_ui.seen.insert(payload.to_owned(), self.now_ms);
                }
            }
            "review:toggle" => {
                let ids: Vec<&str> = payload.split(',').filter(|id| !id.is_empty()).collect();
                let fold = ids.iter().any(|id| !self.review_ui.collapsed.contains(*id));
                for id in ids {
                    if fold {
                        self.review_ui.collapsed.insert(id.to_owned());
                    } else {
                        self.review_ui.collapsed.remove(id);
                    }
                }
            }
            "review:more" => {
                self.review_ui.expanded.insert(payload.to_owned());
            }
            "review:focus" => {
                self.focused_diff_line = None;
                self.review_ui.focus = Some(payload.to_owned());
            }
            _ => {}
        }
    }

    /// Shows a review that came from an answer unless it is behind the one on screen.
    pub(crate) fn show_review(&mut self, review: Option<ReviewView>) {
        if let (Some(local), Some(incoming)) = (self.state.review.as_ref(), review.as_ref())
            && is_behind(local, incoming)
        {
            return;
        }
        let previous = self.state.review.as_ref().map(|r| r.review_id.clone());
        self.state.review = review;
        self.after_review_change(previous.as_deref(), false);
    }

    /// Takes a review the event stream replaced on screen, keeping `previous` when the event is
    /// behind it.
    pub(crate) fn settle_review_event(&mut self, previous: Option<ReviewView>) {
        if let (Some(local), Some(incoming)) = (previous.as_ref(), self.state.review.as_ref())
            && is_behind(local, incoming)
        {
            self.state.review = previous;
            self.overlay_pending_findings();
            return;
        }
        self.after_review_change(previous.as_ref().map(|r| r.review_id.as_str()), false);
    }

    /// Lays the finding changes still in flight over the review on screen, so an answer or
    /// event that left before them never undoes them.
    fn overlay_pending_findings(&mut self) {
        let Some(review) = self.state.review.as_mut() else {
            return;
        };
        for f in &mut review.findings {
            if let Some((_, status)) = self.review_ui.pending_findings.get(&f.id) {
                f.status = *status;
            }
        }
    }

    /// Settles the review state after `state.review` changed from `previous`, and announces how
    /// a review this page saw running ended. A snapshot draws the findings it brings at once.
    pub(crate) fn after_review_change(&mut self, previous: Option<&str>, from_snapshot: bool) {
        let current = self.state.review.as_ref().map(|r| r.review_id.as_str());
        if current != previous {
            self.review_ui.pending_findings.clear();
            // Another review replaced the one on screen: its folds and focus no longer apply.
            self.review_ui.collapsed.clear();
            self.review_ui.expanded.clear();
            self.review_ui.focus = None;
            self.review_ui.seen.clear();
            self.review_ui.dismissed_at.clear();
        }
        self.overlay_pending_findings();
        let Some(review) = self.state.review.clone() else {
            self.review_ui.watch = None;
            return;
        };
        let animate = !from_snapshot && review.status == ReviewStatus::Running;
        for f in &review.findings {
            self.review_ui
                .seen
                .entry(f.id.clone())
                .or_insert(if animate { self.now_ms.max(1) } else { 0 });
        }
        if review.status == ReviewStatus::Running {
            self.review_ui.watch = Some(review.review_id.clone());
            return;
        }
        if self.review_ui.watch.take().as_deref() != Some(review.review_id.as_str()) {
            return;
        }
        // The findings are checked against the diff on screen, so read it as the review ends.
        if let Some((session_uid, _)) = self.review_addr() {
            self.frame_intents.push(ClientIntent::FetchSessionDiff { session_uid });
        }
        match review.status {
            ReviewStatus::Completed => {
                if review.findings.is_empty() {
                    if !review.diff_truncated {
                        self.state.toast = Some(ToastMessage {
                            text: "No findings".to_owned(),
                            tone: Tone::Success,
                        });
                        self.state.toast_action = None;
                    }
                } else if matches!(self.right_stage, crate::inspector::RightStageMode::Changes)
                    && self.diff_scroll_y <= 0.0
                {
                    self.review_ui.scroll = Some(ReviewScroll::First);
                }
            }
            ReviewStatus::Failed => {
                self.state.toast = Some(ToastMessage {
                    text: review
                        .error
                        .clone()
                        .filter(|e| !e.trim().is_empty())
                        .unwrap_or_else(|| "Review failed".to_owned()),
                    tone: Tone::Danger,
                });
                self.state.toast_action = None;
            }
            ReviewStatus::Cancelled | ReviewStatus::Running => {}
        }
    }

    /// Reads the answer of a review request. A failed finding change reads the review again,
    /// so the drawer shows what the server kept.
    /// `seq` names the finding change a `Finding` answer settles.
    #[allow(clippy::too_many_arguments)]
    pub fn handle_review_reply(
        &mut self,
        reply: ReviewReply,
        session_uid: &str,
        branch_id: &str,
        ok: bool,
        status: u16,
        raw: &str,
        seq: u64,
        intents: &mut Vec<ClientIntent>,
    ) {
        if !self.is_active_branch(session_uid, branch_id) {
            return;
        }
        match reply {
            ReviewReply::Start => self.review_ui.starting = false,
            ReviewReply::Fetch => self.review_ui.fetching = false,
            ReviewReply::Finding => self.review_ui.pending_findings.retain(|_, (s, _)| *s != seq),
            ReviewReply::Cancel => {}
        }
        // While a new review starts, answers about the old one only get in its way.
        if self.review_ui.starting && reply != ReviewReply::Start {
            return;
        }
        if !ok {
            if status != 401 {
                let message = serde_json::from_str::<Value>(raw)
                    .ok()
                    .and_then(|v| v.get("message").and_then(Value::as_str).map(str::to_owned))
                    .filter(|m| !m.trim().is_empty())
                    .unwrap_or_else(|| format!("HTTP {status}"));
                self.state.toast = Some(ToastMessage {
                    text: message,
                    tone: Tone::Danger,
                });
                self.state.toast_action = None;
            }
            if matches!(reply, ReviewReply::Finding | ReviewReply::Cancel) && status != 401 {
                self.fetch_review(intents);
            }
            return;
        }
        match reply {
            ReviewReply::Start => {
                let Ok(started) = serde_json::from_str::<ReviewStarted>(raw) else {
                    return;
                };
                if started.empty_diff {
                    self.state.toast = Some(ToastMessage {
                        text: "No changes to review".to_owned(),
                        tone: Tone::Default,
                    });
                    self.state.toast_action = None;
                } else if let Some(review) = started.review {
                    // Events of this review can beat its start answer: keep what they brought.
                    self.show_review(Some(review));
                    intents.push(ClientIntent::FetchSessionDiff {
                        session_uid: session_uid.to_owned(),
                    });
                }
            }
            ReviewReply::Cancel | ReviewReply::Finding => {
                if let Ok(review) = serde_json::from_str::<ReviewView>(raw) {
                    self.show_review(Some(review));
                }
            }
            ReviewReply::Fetch => {
                #[derive(Deserialize)]
                struct Latest {
                    review: Option<ReviewView>,
                }
                if let Ok(latest) = serde_json::from_str::<Latest>(raw) {
                    self.show_review(latest.review);
                }
            }
        }
    }

    /// Reads the review again when the event stream reopened or the page came back, so a review
    /// whose end event was missed stops spinning.
    pub(crate) fn resync_review(&mut self, intents: &mut Vec<ClientIntent>) {
        if self
            .state
            .review
            .as_ref()
            .is_some_and(|r| r.status == ReviewStatus::Running)
        {
            self.fetch_review(intents);
        }
    }

    /// Reads the review once: a read already in flight answers for this one too.
    fn fetch_review(&mut self, intents: &mut Vec<ClientIntent>) {
        if self.review_ui.fetching {
            return;
        }
        if let Some((session_uid, branch_id)) = self.review_addr() {
            self.review_ui.fetching = true;
            intents.push(ClientIntent::FetchReview {
                session_uid,
                branch_id,
            });
        }
    }

    /// Scrolls the Changes drawer to the finding a review end or a key asked for, once the
    /// frame placed it.
    pub(crate) fn settle_review_scroll(&mut self) {
        let Some(target) = self.review_ui.scroll.take() else {
            return;
        };
        if !matches!(self.right_stage, crate::inspector::RightStageMode::Changes) {
            return;
        }
        let metrics = &self.right_stage_metrics;
        let top = match &target {
            ReviewScroll::First => metrics.review_tops.first().map(|t| t.1),
            ReviewScroll::Finding(id) => metrics.review_tops.iter().find(|t| &t.0 == id).map(|t| t.1),
        };
        let Some(top) = top else {
            return;
        };
        let visible = top >= self.diff_scroll_y && top + 60.0 <= self.diff_scroll_y + metrics.viewport_h - 16.0;
        if matches!(target, ReviewScroll::Finding(_)) && visible {
            return;
        }
        let want = if matches!(target, ReviewScroll::First) { top } else { top - 40.0 };
        self.diff_scroll_y = want.clamp(0.0, metrics.max_scroll_y);
        self.needs_rerender = true;
    }
}
