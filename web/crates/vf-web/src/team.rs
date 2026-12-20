use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
#[cfg(test)]
pub use vf_harness_proto::team::TeamMemberView;
use vf_harness_proto::team::TeamPostView;
pub use vf_harness_proto::team::{
    TeamEvent, TeamFeedEntry as TeamMainEntry, TeamMemberRun, TeamSnapshot,
};

/// Permission preset shown in the team composer.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamPresetOption {
    ReadOnly,
    #[default]
    WorkspaceWrite,
    Full,
}

impl TeamPresetOption {
    pub const ALL: [Self; 3] = [Self::ReadOnly, Self::WorkspaceWrite, Self::Full];

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "read_only" => Some(Self::ReadOnly),
            "workspace_write" => Some(Self::WorkspaceWrite),
            "full" => Some(Self::Full),
            _ => None,
        }
    }

    pub fn sandbox(self) -> &'static str {
        match self {
            Self::ReadOnly => "read only, network off",
            Self::WorkspaceWrite => "workspace write, network off",
            Self::Full => "none, network on",
        }
    }

    pub fn from_proto(preset: vf_harness_proto::events::TeamPreset) -> Self {
        use vf_harness_proto::events::TeamPreset;
        match preset {
            TeamPreset::ReadOnly => Self::ReadOnly,
            TeamPreset::WorkspaceWrite => Self::WorkspaceWrite,
            TeamPreset::Full => Self::Full,
        }
    }

    pub fn to_proto(self) -> vf_harness_proto::events::TeamPreset {
        match self {
            Self::ReadOnly => vf_harness_proto::events::TeamPreset::ReadOnly,
            Self::WorkspaceWrite => vf_harness_proto::events::TeamPreset::WorkspaceWrite,
            Self::Full => vf_harness_proto::events::TeamPreset::Full,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::WorkspaceWrite => "workspace_write",
            Self::Full => "full",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ReadOnly => "Read-only",
            Self::WorkspaceWrite => "Workspace write",
            Self::Full => "Full",
        }
    }
}

/// Live client state for an open team view.
#[derive(Clone, Debug)]
pub struct TeamState {
    pub snapshot: TeamSnapshot,
    pub question_focus: Option<i64>,
    pub question_cursor: usize,
    pub question_choices: BTreeMap<i64, BTreeSet<String>>,
    question_arms: BTreeMap<i64, u64>,
    answered_at: BTreeMap<i64, u64>,
    pub located_post: Option<(i64, u64)>,
    pub sticky_shown: bool,
    pub previous_scroll_y: f32,
    pub sticky_started_ms: Option<u64>,
    pub question_out_of_view: Option<(i64, String)>,
    pub activity_open: bool,
    pub(crate) recipient_flash_at: Option<u64>,
    pub retired_open: bool,
    pub activity_read: usize,
    pub activity_expanded: std::collections::BTreeSet<i64>,
    pub pending_posts: Vec<(String, TeamPostView)>,
    /// The draft files of each pending post, by its op, so a refused post gives them back.
    pub(crate) pending_files: BTreeMap<String, Vec<crate::composer::DraftAttachment>>,
    /// Active reply target `(message_id, sender_label)` selected from a published post.
    pub reply_to: Option<(i64, String)>,
    /// Selected post recipients (local `lead`, `everyone`, member uids, or external team leads).
    pub selected_targets: Vec<String>,
    /// Currently inspected member patch in the `Changes` tab.
    pub selected_patch_member: Option<String>,
    pub selected_patch_text: Option<String>,
    pub selected_patch_error: Option<String>,
    /// On-demand fetched member peek cache keyed by member `session_uid`.
    pub peek_cache: BTreeMap<String, Vec<crate::inspector::ChangedFileSummary>>,
    /// The earliest step start seen for each member run, in server wall ms.
    run_starts: BTreeMap<i64, i64>,
}

impl TeamState {
    pub fn new(snapshot: TeamSnapshot) -> Self {
        let mut team = Self {
            question_focus: None,
            question_cursor: 0,
            question_choices: Default::default(),
            question_arms: BTreeMap::new(),
            answered_at: BTreeMap::new(),
            located_post: None,
            sticky_shown: false,
            previous_scroll_y: 0.0,
            sticky_started_ms: None,
            question_out_of_view: None,
            activity_open: false,
            recipient_flash_at: None,
            retired_open: false,
            activity_read: snapshot.activity.len(),
            activity_expanded: Default::default(),
            pending_posts: Vec::new(),
            pending_files: BTreeMap::new(),
            reply_to: None,
            selected_targets: vec!["lead".to_owned()],
            selected_patch_member: None,
            selected_patch_text: None,
            selected_patch_error: None,
            peek_cache: std::collections::BTreeMap::new(),
            run_starts: BTreeMap::new(),
            snapshot,
        };
        team.note_run_starts();
        team
    }

    /// Records the first step start of each active member run. A run outlives its steps, so
    /// the team timer counts from the earliest of these.
    pub fn note_run_starts(&mut self) {
        let active: Vec<i64> = self.active_runs().map(|run| run.id).collect();
        self.run_starts.retain(|id, _| active.contains(id));
        for member in &self.snapshot.members {
            if let (Some(run), Some(activity)) = (member.run.as_ref(), member.activity.as_ref())
                && Self::is_timed_run(run)
            {
                let start = self.run_starts.entry(run.id).or_insert(activity.started_ms);
                *start = (*start).min(activity.started_ms);
            }
        }
    }

    pub fn wave_start_ms(&self) -> Option<i64> {
        self.snapshot.wave_started_ms.or_else(|| self.earliest_run_start())
    }

    fn earliest_run_start(&self) -> Option<i64> {
        self.active_runs().filter_map(|run| self.run_starts.get(&run.id).copied()).min()
    }

    fn is_timed_run(run: &TeamMemberRun) -> bool {
        run.id > 0 && matches!(run.status.as_str(), "running" | "parked" | "stopping")
    }

    fn active_runs(&self) -> impl Iterator<Item = &TeamMemberRun> {
        self.snapshot.members.iter().filter(|m| m.status != "exited").filter_map(|m| m.run.as_ref()).filter(|run| Self::is_timed_run(run))
    }

    pub fn toggle_recipient(&mut self, target: &str) {
        if let Some(pos) = self.selected_targets.iter().position(|t| t == target) {
            self.selected_targets.remove(pos);
            if self.selected_targets.is_empty() {
                self.selected_targets.push("lead".to_owned());
            }
        } else {
            self.selected_targets.push(target.to_owned());
        }
    }

    pub fn question(&self, id: i64) -> Option<&TeamPostView> {
        self.snapshot.main.iter().find_map(|entry| match entry {
            TeamMainEntry::Post(post) if post.message == id => Some(post),
            _ => None,
        })
    }

    pub(crate) fn can_answer(&self, post: &TeamPostView) -> bool {
        !self.snapshot.archived && post.needs_reply && !post.answered
    }

    pub(crate) fn sync_questions(&mut self, now: u64) {
        self.selected_targets.retain(|target| {
            target == "lead"
                || target == "everyone"
                || self
                    .snapshot
                    .members
                    .iter()
                    .any(|member| member.session == *target && member.status != "exited")
                || self
                    .snapshot
                    .external_leads
                    .iter()
                    .any(|lead| lead.lead_session == *target)
        });
        if self.selected_targets.is_empty() {
            self.selected_targets.push("lead".to_owned());
        }
        self.pending_posts.retain(|(_, pending)| {
            pending.message <= 0 || !self.snapshot.main.iter().any(|entry|
            matches!(entry, TeamMainEntry::Post(post) if post.message == pending.message))
        });
        let pending = &self.pending_posts;
        self.pending_files.retain(|op, _| pending.iter().any(|(id, _)| id == op));
        let unanswered: BTreeSet<_> = self
            .snapshot
            .main
            .iter()
            .filter_map(|entry| match entry {
                TeamMainEntry::Post(post) if self.can_answer(post) => {
                    Some(post.message)
                }
                _ => None,
            })
            .collect();
        let closed = self
            .question_arms
            .keys()
            .copied()
            .filter(|id| !unanswered.contains(id))
            .collect::<Vec<_>>();
        for id in closed {
            self.question_arms.remove(&id);
            if !self.snapshot.archived && self.question(id).is_some_and(|post| post.answered) {
                self.answered_at.insert(id, now);
            }
            self.question_choices.remove(&id);
        }
        if self
            .question_focus
            .is_some_and(|id| !unanswered.contains(&id))
        {
            self.question_focus = None;
        }
        if self
            .reply_to
            .as_ref()
            .is_some_and(|(id, _)| !unanswered.contains(id))
        {
            self.reply_to = None;
        }
        for id in unanswered {
            self.question_arms
                .entry(id)
                .or_insert(now.saturating_add(500));
        }
        self.answered_at.retain(|_, started| {
            !self.snapshot.archived && now.saturating_sub(*started) < 220
        });
    }

    pub(crate) fn question_armed(&self, id: i64, now: u64) -> bool {
        self.question_arms.get(&id).is_none_or(|at| now >= *at)
    }

    pub(crate) fn collapse_progress(&self, id: i64, now: u64, reduced_motion: bool) -> Option<f32> {
        let start = self.answered_at.get(&id)?;
        let elapsed = now.saturating_sub(*start);
        (!reduced_motion && elapsed < 220).then_some(elapsed as f32 / 220.0)
    }

    pub(crate) fn is_collapsing(&self, now: u64, reduced_motion: bool) -> bool {
        !reduced_motion
            && self
                .answered_at
                .values()
                .any(|start| now.saturating_sub(*start) < 220)
    }

    pub(crate) fn next_timer(&self, now: u64, reduced_motion: bool) -> Option<u64> {
        let arm = self
            .question_arms
            .values()
            .filter(|&&at| now < at)
            .map(|at| at - now)
            .min();
        let moving = !reduced_motion
            && (self
                .answered_at
                .values()
                .any(|start| now.saturating_sub(*start) < 220)
                || self.recipient_flash_at.is_some_and(|start| now.saturating_sub(start) < 400)
                || self
                    .located_post
                    .is_some_and(|(_, start)| now.saturating_sub(start) < 400)
                || self.sticky_started_ms.is_some_and(|start| {
                    now.saturating_sub(start) < if self.sticky_shown { 160 } else { 100 }
                }));
        arm.into_iter().chain(moving.then_some(16)).min()
    }

    pub fn latest_question(&self) -> Option<i64> {
        self.snapshot
            .main
            .iter()
            .rev()
            .find_map(|entry| match entry {
                TeamMainEntry::Post(post) if self.can_answer(post) => {
                    Some(post.message)
                }
                _ => None,
            })
    }

    pub(crate) fn composer_placeholder(&self) -> String {
        if self.snapshot.archived {
            return String::new();
        }
        if self.reply_to.is_some() {
            return "Reply".to_owned();
        }
        match self.selected_targets.as_slice() {
            [target] if target != "everyone" && (target != "lead" || self.recipient_flash_at.is_some()) => {
                format!("Message {}", self.recipient_label(target))
            }
            _ => "Direct the team".to_owned(),
        }
    }

    pub fn recipient_chips(&self) -> Vec<crate::composer::TeamRecipientChip> {
        let mut out = vec![
            crate::composer::TeamRecipientChip {
                target: "lead".to_owned(),
                label: "Lead".to_owned(),
                selected: self.selected_targets.iter().any(|t| t == "lead"),
                external: false,
            },
            crate::composer::TeamRecipientChip {
                target: "everyone".to_owned(),
                label: "Everyone".to_owned(),
                selected: self.selected_targets.iter().any(|t| t == "everyone"),
                external: false,
            },
        ];
        for member in &self.snapshot.members {
            if member.lead || member.status == "exited" {
                continue;
            }
            out.push(crate::composer::TeamRecipientChip {
                target: member.session.clone(),
                label: member.name.clone(),
                selected: self.selected_targets.iter().any(|t| t == &member.session),
                external: false,
            });
        }
        for ext in &self.snapshot.external_leads {
            out.push(crate::composer::TeamRecipientChip {
                target: ext.lead_session.clone(),
                label: format!("{} ↗", ext.name),
                selected: self.selected_targets.iter().any(|t| t == &ext.lead_session),
                external: true,
            });
        }
        out
    }

    pub fn recipient_label(&self, target: &str) -> String {
        if target == "lead" || target == self.snapshot.lead {
            return "Lead".to_owned();
        }
        if target == "everyone" {
            return "Everyone".to_owned();
        }
        if let Some(ext) = self
            .snapshot
            .external_leads
            .iter()
            .find(|e| e.lead_session == target)
        {
            return ext.name.clone();
        }
        self.member_name(target).to_owned()
    }

    /// Only active local runs (`running` or `parked`) are eligible targets for `StopMembers`.
    pub fn is_active_local_run(run: &TeamMemberRun) -> bool {
        run.id > 0 && matches!(run.status.as_str(), "running" | "parked")
    }

    pub(crate) fn member_is_running(&self, member: &vf_harness_proto::team::TeamMemberView) -> bool {
        !self.snapshot.archived
            && member.status != "exited"
            && member.run.as_ref().is_some_and(|run| matches!(run.status.as_str(), "running" | "stopping"))
            && !self.snapshot.wait_for.iter().any(|wait| wait.member == member.session)
            && !self.snapshot.main.iter().any(|entry| {
                matches!(entry, TeamMainEntry::Post(post) if self.can_answer(post)
                    && post.from.as_deref() == Some(member.session.as_str()))
            })
    }

    pub(crate) fn running_count(&self) -> usize {
        self.snapshot.members.iter().filter(|member| self.member_is_running(member)).count()
    }

    /// Returns `StopTarget` for every member currently running or parked locally.
    pub fn active_local_stop_targets(&self) -> Vec<vf_harness_proto::events::StopTarget> {
        self.snapshot
            .members
            .iter()
            .filter_map(|m| {
                let run = m.run.as_ref().filter(|r| Self::is_active_local_run(r))?;
                Some(vf_harness_proto::events::StopTarget {
                    session: m.session.clone(),
                    run: run.id,
                    epoch: run.epoch,
                })
            })
            .collect()
    }

    /// Returns `StopTarget` for a single member if it has an active local run.
    pub fn stop_target_for_member(
        &self,
        session_uid: &str,
    ) -> Option<vf_harness_proto::events::StopTarget> {
        let member = self
            .snapshot
            .members
            .iter()
            .find(|m| m.session == session_uid)?;
        let run = member
            .run
            .as_ref()
            .filter(|r| Self::is_active_local_run(r))?;
        Some(vf_harness_proto::events::StopTarget {
            session: member.session.clone(),
            run: run.id,
            epoch: run.epoch,
        })
    }

    /// Applies an incremental team event. Returns true when a snapshot refresh is needed
    /// (for example `post`, which carries ids without the committed body).
    pub fn apply_event(&mut self, ev: TeamEvent) -> bool {
        let event = match &ev {
            TeamEvent::MemberActivity(pulse) => {
                if !self.snapshot.archived
                    && let Some(member) = self.snapshot.members.iter_mut().find(|member| {
                        member.session == pulse.subject.session_uid && member.status == "active"
                    })
                {
                    member.activity = pulse.subject.activity.clone();
                    member.diff_stats = pulse.subject.diff_stats;
                    member.speed = pulse.subject.speed.or(member.speed);
                }
                self.note_run_starts();
                return false;
            }
            TeamEvent::Journal(event) => event,
        };
        if event.seq <= self.snapshot.last_seq {
            return false;
        }
        self.snapshot.last_seq = event.seq;
        let mut needs_refresh = matches!(event.kind.as_str(), "wake_limit" | "run");
        if let Some(raw) = event.subject.get("post")
            && let Ok(mut post) = serde_json::from_value::<TeamPostView>(raw.clone())
        {
            post.seq.get_or_insert(event.seq);
            let is_main = is_published_main_post(&post);
            if post.from.is_none()
                && let Some(reply_to) = post.reply_to
            {
                for entry in &mut self.snapshot.main {
                    if let TeamMainEntry::Post(question) = entry
                        && question.message == reply_to
                    {
                        question.answered = true;
                    }
                }
            }
            if event.kind == "post" {
                // A new member's first post can reach the stream before its roster row.
                needs_refresh |= post.deliveries.iter().any(|delivery| {
                    !self
                        .snapshot
                        .members
                        .iter()
                        .any(|member| member.session == delivery.to)
                        && !self
                            .snapshot
                            .external_leads
                            .iter()
                            .any(|lead| lead.lead_session == delivery.to)
                });
            }
            if is_main {
                if let Some(previous) =
                    self.snapshot.main.iter_mut().find_map(|entry| match entry {
                        TeamMainEntry::Post(previous) if previous.message == post.message => {
                            Some(previous)
                        }
                        _ => None,
                    })
                {
                    *previous = post;
                } else {
                    self.snapshot.main.push(TeamMainEntry::Post(post));
                }
            } else if let Some(previous) = self.snapshot.activity.iter_mut().find(|entry| {
                entry.kind.as_deref() != Some("handoff") && entry.message == post.message
            }) {
                *previous = post;
            } else {
                self.snapshot.activity.push(post);
            }
        } else if matches!(event.kind.as_str(), "post" | "picked_up" | "refused") {
            needs_refresh = true;
        }
        if let Some(raw) = event.subject.get("entry")
            && let Ok(mut entry) = serde_json::from_value::<TeamMainEntry>(raw.clone())
        {
            entry.set_seq(entry.seq().or(Some(event.seq)));
            if !self.snapshot.main.contains(&entry) {
                self.snapshot.main.push(entry);
            }
        }
        let uid = event.subject["member"].as_str();
        if let Some(member) = self
            .snapshot
            .members
            .iter_mut()
            .find(|member| Some(member.session.as_str()) == uid)
        {
            match event.kind.as_str() {
                "stopping" => {
                    if let Some(run) = member.run.as_mut() {
                        run.status = "stopping".to_owned();
                    }
                }
                "run_closed" => {
                    if member
                        .run
                        .as_ref()
                        .is_some_and(|run| Some(run.id) == event.subject["run"].as_i64())
                    {
                        member.run = None;
                    }
                }
                "member_retired" => {
                    member.status = "exited".to_owned();
                    member.run = None;
                    member.activity = None;
                    member.has_copy = false;
                    self.snapshot
                        .wait_for
                        .retain(|wait| wait.member != member.session);
                    for entry in &mut self.snapshot.main {
                        if let TeamMainEntry::Post(post) = entry
                            && post.from.as_deref() == Some(member.session.as_str())
                        {
                            post.answered |= post.needs_reply;
                        }
                    }
                }
                "patch_state" => {
                    if let Ok(state) = serde_json::from_value(event.subject["patch_state"].clone())
                    {
                        member.patch_state = state;
                    }
                    if let Ok(stats) = serde_json::from_value(event.subject["diff_stats"].clone()) {
                        member.diff_stats = stats;
                    }
                    needs_refresh = true;
                }
                _ => {}
            }
        }
        // Run state and waits can change between post adoption and the next snapshot.
        needs_refresh |= matches!(
            event.kind.as_str(),
            "picked_up"
                | "run_closed"
                | "wait"
                | "member_retired"
                | "member_context"
                | "team_handoff"
                | "archived"
                | "unarchived"
        );
        if self.snapshot.archived || (self.active_runs().next().is_none() && self.snapshot.wait_for.is_empty()) {
            self.snapshot.wave_started_ms = None;
            self.run_starts.clear();
        }
        needs_refresh
    }

    pub fn member_name<'a>(&'a self, session_uid: &'a str) -> &'a str {
        self.snapshot
            .members
            .iter()
            .find(|m| m.session == session_uid)
            .map(|m| {
                if m.name.is_empty() && m.lead {
                    "Lead"
                } else {
                    m.name.as_str()
                }
            })
            .unwrap_or(session_uid)
    }
}

/// Strict publication filter for the team main window: only human posts (`from.is_none()`)
/// or posts explicitly addressed to `user` appear in main.
/// Member-to-member posts (including `everyone`), tool calls, reasoning, and handoffs stay out of main.
pub fn is_published_main_post(post: &TeamPostView) -> bool {
    if post.kind.as_deref() == Some("handoff") || post.to.trim() == "handoff" {
        return false;
    }
    if post.from.is_none() {
        return true;
    }
    post.to
        .split(',')
        .map(str::trim)
        .any(|target| target == "user")
}
