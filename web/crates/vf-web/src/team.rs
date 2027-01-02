use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
#[cfg(test)]
pub use vf_harness_proto::team::TeamMemberView;
use vf_harness_proto::team::TeamPostView;
pub use vf_harness_proto::team::{
    TeamActivityKind, TeamEvent, TeamFeedEntry as TeamMainEntry, TeamLiveStage, TeamLiveTelemetry,
    TeamMemberRun, TeamSnapshot,
};

/// Number of samples kept in per-member and team-wide rate sparklines.
pub const TEAM_SPARK_LEN: usize = 24;
/// Minimum interval in ms between consecutive rate sparkline samples.
pub const TEAM_SPARK_SAMPLE_MS: u64 = 250;
/// Live member rates expire after this span without a fresh telemetry update.
pub const TEAM_RATE_STALE_MS: u64 = 1500;

/// Fixed-capacity ring buffer of rate samples in chronological order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RateRing {
    samples: [f32; TEAM_SPARK_LEN],
    head: usize,
    len: usize,
}

impl RateRing {
    pub fn push(&mut self, value: f32) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        if self.len < TEAM_SPARK_LEN {
            let idx = (self.head + self.len) % TEAM_SPARK_LEN;
            self.samples[idx] = value;
            self.len += 1;
        } else {
            self.samples[self.head] = value;
            self.head = (self.head + 1) % TEAM_SPARK_LEN;
        }
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for offset in 0..self.len {
            out.push(self.samples[(self.head + offset) % TEAM_SPARK_LEN]);
        }
        out
    }
}

/// Aggregated live inference telemetry across all running team members.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TeamTelemetrySummary {
    /// Summed `(pp_completed, pp_total)` across running members currently prefilling with known total.
    pub prefill_progress: Option<(u64, u64)>,
    /// Summed prefill rate in tok/s across running members reporting a positive prefill rate.
    pub prefill_tok_s: Option<f32>,
    /// Summed decode rate in tok/s across running members reporting a positive decode rate.
    pub decode_tok_s: Option<f32>,
    /// Up to 24 team-wide summed decode rate samples.
    pub decode_sparkline: Vec<f32>,
    /// Running members currently waiting in the queue.
    pub queued_count: usize,
}

impl TeamTelemetrySummary {
    pub fn is_empty(&self) -> bool {
        self.prefill_progress.is_none()
            && self.prefill_tok_s.is_none()
            && self.decode_tok_s.is_none()
            && self.decode_sparkline.is_empty()
            && self.queued_count == 0
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct MemberLiveState {
    telemetry: TeamLiveTelemetry,
    queued_since_ms: Option<u64>,
    last_sample_ms: Option<u64>,
    last_update_ms: Option<u64>,
    dirty: bool,
    sparkline: RateRing,
}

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
    /// Live per-member telemetry and 24-point rate rings keyed by `session_uid`.
    member_live: BTreeMap<String, MemberLiveState>,
    /// Team-wide summed decode rate 24-point ring buffer.
    team_decode_sparkline: RateRing,
    /// Client monotonic time of the last team-wide decode rate sample.
    team_last_sample_ms: Option<u64>,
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
            member_live: BTreeMap::new(),
            team_decode_sparkline: RateRing::default(),
            team_last_sample_ms: None,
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
        self.prune_live_telemetry();
    }

    fn prune_live_telemetry(&mut self) {
        let running_uids: BTreeSet<String> = self
            .snapshot
            .members
            .iter()
            .filter(|member| self.member_is_running(member))
            .map(|member| member.session.clone())
            .collect();
        if running_uids.is_empty() {
            self.member_live.clear();
            self.team_decode_sparkline.clear();
            self.team_last_sample_ms = None;
            return;
        }
        self.member_live.retain(|uid, _| running_uids.contains(uid));
    }

    /// Samples fresh per-member and team-wide decode rates into the 24-point ring buffers at
    /// most once every `TEAM_SPARK_SAMPLE_MS` (250 ms), expiring stale frozen rates.
    pub fn sample_telemetry(&mut self, now_ms: u64) {
        self.prune_live_telemetry();
        if self.running_count() == 0 {
            return;
        }
        let mut any_fresh_decode = false;
        for live in self.member_live.values_mut() {
            if live.telemetry.stage == Some(TeamLiveStage::Queued) {
                live.queued_since_ms.get_or_insert(now_ms);
            } else {
                live.queued_since_ms = None;
            }
            if live.dirty {
                live.dirty = false;
                live.last_update_ms = Some(now_ms);
                let sample = match live.telemetry.stage {
                    Some(TeamLiveStage::Decoding) => {
                        let rate = live.telemetry.tg_tok_s.filter(|v| v.is_finite() && *v > 0.0);
                        if rate.is_some() {
                            any_fresh_decode = true;
                        }
                        rate
                    }
                    Some(TeamLiveStage::Prefilling) => {
                        live.telemetry.pp_tok_s.filter(|v| v.is_finite() && *v > 0.0)
                    }
                    _ => None,
                };
                if let Some(value) = sample
                    && live
                        .last_sample_ms
                        .is_none_or(|last| now_ms.saturating_sub(last) >= TEAM_SPARK_SAMPLE_MS)
                {
                    live.last_sample_ms = Some(now_ms);
                    live.sparkline.push(value);
                }
            } else if live
                .last_update_ms
                .is_some_and(|last| now_ms.saturating_sub(last) > TEAM_RATE_STALE_MS)
            {
                live.telemetry.tg_tok_s = None;
                live.telemetry.pp_tok_s = None;
            }
        }
        if let Some(total_decode) = self.team_decode_tok_s() {
            if any_fresh_decode
                && self
                    .team_last_sample_ms
                    .is_none_or(|last| now_ms.saturating_sub(last) >= TEAM_SPARK_SAMPLE_MS)
            {
                self.team_last_sample_ms = Some(now_ms);
                self.team_decode_sparkline.push(total_decode);
            }
        } else {
            self.team_decode_sparkline.clear();
            self.team_last_sample_ms = None;
        }
    }

    fn team_decode_tok_s(&self) -> Option<f32> {
        let mut sum = 0.0_f32;
        let mut any = false;
        for member in &self.snapshot.members {
            if !self.member_is_running(member) {
                continue;
            }
            if let Some(live) = self.member_live.get(&member.session)
                && live.telemetry.stage == Some(TeamLiveStage::Decoding)
                && let Some(rate) = live.telemetry.tg_tok_s.filter(|v| v.is_finite() && *v > 0.0)
            {
                sum += rate;
                any = true;
            }
        }
        any.then_some(sum)
    }

    /// Returns aggregated live telemetry across all currently running members.
    pub fn live_telemetry_summary(&self) -> TeamTelemetrySummary {
        let mut summary = TeamTelemetrySummary::default();
        let mut pp_done = 0_u64;
        let mut pp_total = 0_u64;
        let mut pp_rate_sum = 0.0_f32;
        let mut any_pp_rate = false;
        let mut tg_rate_sum = 0.0_f32;
        let mut any_tg_rate = false;
        for member in &self.snapshot.members {
            if !self.member_is_running(member) {
                continue;
            }
            let Some(live) = self.member_live.get(&member.session) else {
                continue;
            };
            match live.telemetry.stage {
                Some(TeamLiveStage::Queued) => summary.queued_count += 1,
                Some(TeamLiveStage::Prefilling) => {
                    if let (Some(done), Some(total)) =
                        (live.telemetry.pp_completed, live.telemetry.pp_total)
                        && total > 0
                    {
                        pp_done = pp_done.saturating_add(done.min(total));
                        pp_total = pp_total.saturating_add(total);
                    }
                    if let Some(rate) =
                        live.telemetry.pp_tok_s.filter(|v| v.is_finite() && *v > 0.0)
                    {
                        pp_rate_sum += rate;
                        any_pp_rate = true;
                    }
                }
                Some(TeamLiveStage::Decoding) => {
                    if let Some(rate) =
                        live.telemetry.tg_tok_s.filter(|v| v.is_finite() && *v > 0.0)
                    {
                        tg_rate_sum += rate;
                        any_tg_rate = true;
                    }
                }
                Some(TeamLiveStage::LoadingWeights) | None => {}
            }
        }
        if pp_total > 0 {
            summary.prefill_progress = Some((pp_done, pp_total));
        }
        if any_pp_rate {
            summary.prefill_tok_s = Some(pp_rate_sum);
        }
        if any_tg_rate {
            summary.decode_tok_s = Some(tg_rate_sum);
            summary.decode_sparkline = self.team_decode_sparkline.to_vec();
        }
        summary
    }

    /// Returns the effective context usage for a member: while prefilling a prompt larger than
    /// `context_used`, uses `pp_total` so cards and popovers match the live prefill row.
    pub fn effective_member_context_used(
        &self,
        member: &vf_harness_proto::team::TeamMemberView,
    ) -> Option<u64> {
        let live_total = self
            .member_live_telemetry(&member.session)
            .filter(|t| t.stage == Some(TeamLiveStage::Prefilling))
            .and_then(|t| t.pp_total)
            .filter(|&total| total > 0);
        match (member.context_used, live_total) {
            (Some(used), Some(total)) => Some(used.max(total)),
            (Some(used), None) => Some(used),
            (None, Some(total)) => Some(total),
            (None, None) => None,
        }
    }

    /// Returns the latest live telemetry snapshot for a single running member.
    pub fn member_live_telemetry(&self, session_uid: &str) -> Option<TeamLiveTelemetry> {
        let member = self
            .snapshot
            .members
            .iter()
            .find(|m| m.session == session_uid)?;
        if !self.member_is_running(member) {
            return None;
        }
        self.member_live.get(session_uid).map(|live| live.telemetry)
    }

    /// Returns up to 24 rate samples for a single running member.
    pub fn member_sparkline(&self, session_uid: &str) -> Vec<f32> {
        let Some(member) = self
            .snapshot
            .members
            .iter()
            .find(|m| m.session == session_uid)
        else {
            return Vec::new();
        };
        if !self.member_is_running(member) {
            return Vec::new();
        }
        self.member_live
            .get(session_uid)
            .map_or_else(Vec::new, |live| live.sparkline.to_vec())
    }

    /// Returns the roster status phrase for a running member, merging live inference stages
    /// (`Prefilling 62%`, `Queued 12s`, `Loading`) with `fallback_action` when decoding or running tools.
    pub fn member_live_status(
        &self,
        session_uid: &str,
        now_ms: u64,
        fallback_action: &str,
    ) -> Option<String> {
        let member = self
            .snapshot
            .members
            .iter()
            .find(|m| m.session == session_uid)?;
        if !self.member_is_running(member) {
            return None;
        }
        if let Some(live) = self.member_live.get(session_uid) {
            match live.telemetry.stage {
                Some(TeamLiveStage::Prefilling) => {
                    if let (Some(done), Some(total)) =
                        (live.telemetry.pp_completed, live.telemetry.pp_total)
                        && total > 0
                    {
                        let pct = ((done as f64 / total as f64) * 100.0)
                            .clamp(0.0, 100.0)
                            .round() as u64;
                        return Some(format!("Prefilling {pct}%"));
                    }
                    return Some("Prefilling".to_owned());
                }
                Some(TeamLiveStage::Decoding) => {
                    return Some(if fallback_action.is_empty() {
                        "Decoding".to_owned()
                    } else {
                        fallback_action.to_owned()
                    });
                }
                Some(TeamLiveStage::Queued) => {
                    if let Some(since) = live.queued_since_ms {
                        let secs = now_ms.saturating_sub(since) / 1000;
                        if secs >= 60 {
                            return Some(format!("Queued {}m {:02}s", secs / 60, secs % 60));
                        }
                        if secs > 0 {
                            return Some(format!("Queued {secs}s"));
                        }
                    }
                    return Some("Queued".to_owned());
                }
                Some(TeamLiveStage::LoadingWeights) => return Some("Loading".to_owned()),
                None => {}
            }
        }
        if !fallback_action.is_empty() {
            return Some(fallback_action.to_owned());
        }
        let activity = member.activity.as_ref()?;
        let summary = activity.summary.trim();
        if !summary.is_empty() {
            return Some(summary.to_owned());
        }
        Some(
            match activity.kind {
                TeamActivityKind::Tool => "Tool",
                TeamActivityKind::Thinking => "Thinking",
                TeamActivityKind::Writing => "Writing",
                TeamActivityKind::Waiting => "Waiting",
            }
            .to_owned(),
        )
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
        self.sample_telemetry(now);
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
        let sample_timer = if self.running_count() > 0 {
            let member_wait = self.snapshot.members.iter().filter_map(|member| {
                if !self.member_is_running(member) {
                    return None;
                }
                let live = self.member_live.get(&member.session)?;
                let has_rate = match live.telemetry.stage {
                    Some(TeamLiveStage::Prefilling) => {
                        live.telemetry.pp_tok_s.is_some_and(|v| v.is_finite() && v > 0.0)
                    }
                    Some(TeamLiveStage::Decoding) => {
                        live.telemetry.tg_tok_s.is_some_and(|v| v.is_finite() && v > 0.0)
                    }
                    _ => false,
                };
                if !has_rate {
                    return None;
                }
                Some(live.last_sample_ms.map_or(1, |last| {
                    last.saturating_add(TEAM_SPARK_SAMPLE_MS).saturating_sub(now).max(1)
                }))
            });
            let team_wait = self.team_decode_tok_s().map(|_| {
                self.team_last_sample_ms.map_or(1, |last| {
                    last.saturating_add(TEAM_SPARK_SAMPLE_MS).saturating_sub(now).max(1)
                })
            });
            member_wait.chain(team_wait).min()
        } else {
            None
        };
        arm.into_iter()
            .chain(moving.then_some(16))
            .chain(sample_timer)
            .min()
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

    /// Whether any currently targeted recipient has an active running turn that a post will steer.
    pub(crate) fn selected_target_running(&self) -> bool {
        if self.snapshot.archived {
            return false;
        }
        let target_running = |target: &str| match target {
            "everyone" => self.snapshot.members.iter().any(|m| self.member_is_running(m)),
            "lead" => self
                .snapshot
                .members
                .iter()
                .any(|m| (m.lead || m.session == self.snapshot.lead) && self.member_is_running(m)),
            uid => self
                .snapshot
                .members
                .iter()
                .find(|m| m.session == uid)
                .is_some_and(|m| self.member_is_running(m)),
        };
        if let Some((id, _)) = &self.reply_to {
            return self
                .question(*id)
                .and_then(|post| post.from.as_deref())
                .is_some_and(target_running);
        }
        if self.selected_targets.is_empty() {
            return target_running("lead");
        }
        self.selected_targets.iter().any(|t| target_running(t))
    }

    pub(crate) fn composer_placeholder(&self) -> String {
        self.composer_placeholder_for(self.selected_target_running())
    }

    pub(crate) fn composer_placeholder_for(&self, target_running: bool) -> String {
        if self.snapshot.archived {
            return String::new();
        }
        if self.reply_to.is_some() {
            return if target_running { "Steer reply" } else { "Reply" }.to_owned();
        }
        if target_running {
            return match self.selected_targets.as_slice() {
                [] => "Steer @Lead".to_owned(),
                [target] if target != "everyone" => {
                    format!("Steer @{}", self.recipient_label(target))
                }
                _ => "Steer the team".to_owned(),
            };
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
                let mut updated_active = false;
                if !self.snapshot.archived
                    && let Some(member) = self.snapshot.members.iter_mut().find(|member| {
                        member.session == pulse.subject.session_uid && member.status == "active"
                    })
                {
                    member.activity = pulse.subject.activity.clone();
                    member.diff_stats = pulse.subject.diff_stats;
                    member.speed = pulse.subject.speed.or(member.speed);
                    if pulse.subject.context_used.is_some() {
                        member.context_used = pulse.subject.context_used;
                    }
                    if pulse.subject.cache_read_tokens.is_some() {
                        member.cache_read_tokens = pulse.subject.cache_read_tokens;
                    }
                    if pulse.subject.prompt_tokens.is_some() {
                        member.prompt_tokens = pulse.subject.prompt_tokens;
                    }
                    if pulse.subject.last_turn_speed.is_some() {
                        member.last_turn_speed = pulse.subject.last_turn_speed;
                    }
                    updated_active = true;
                }
                if updated_active && let Some(telemetry) = pulse.subject.telemetry {
                    let live = self
                        .member_live
                        .entry(pulse.subject.session_uid.clone())
                        .or_default();
                    if live.telemetry.stage != telemetry.stage {
                        live.sparkline.clear();
                        live.last_sample_ms = None;
                        if telemetry.stage != Some(TeamLiveStage::Queued) {
                            live.queued_since_ms = None;
                        }
                    }
                    if live.telemetry != telemetry {
                        live.telemetry = telemetry;
                        live.dirty = true;
                    }
                } else {
                    self.member_live.remove(&pulse.subject.session_uid);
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
                "picked_up" => {
                    self.snapshot
                        .wait_for
                        .retain(|wait| wait.member != member.session);
                }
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
                        self.member_live.remove(&member.session);
                    }
                }
                "member_retired" => {
                    member.status = "exited".to_owned();
                    member.run = None;
                    member.activity = None;
                    member.has_copy = false;
                    self.member_live.remove(&member.session);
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
                "member_model" => {
                    if let Some(model) = event.subject["model"].as_str().map(str::trim).filter(|m| !m.is_empty()) {
                        member.model = Some(model.to_owned());
                    }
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
                | "member_model"
                | "team_handoff"
                | "archived"
                | "unarchived"
        );
        if self.snapshot.archived || (self.active_runs().next().is_none() && self.snapshot.wait_for.is_empty()) {
            self.snapshot.wave_started_ms = None;
            self.run_starts.clear();
        }
        self.prune_live_telemetry();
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pulse_event(
        uid: &str,
        activity: serde_json::Value,
        telemetry: serde_json::Value,
    ) -> TeamEvent {
        serde_json::from_value(json!({
            "seq": 0,
            "kind": "member_pulse",
            "subject": {
                "session_uid": uid,
                "member": uid,
                "activity": activity,
                "diff_stats": {"files": 0, "added": 0, "removed": 0},
                "telemetry": telemetry
            }
        }))
        .unwrap()
    }

    fn running_team() -> TeamState {
        let snap: TeamSnapshot = serde_json::from_value(json!({
            "team": 7,
            "lead": "lead",
            "wave_started_ms": 1_000,
            "members": [
                {
                    "session": "lead",
                    "name": "Lead",
                    "lead": true,
                    "status": "active",
                    "run": {"id": 1, "epoch": 1, "status": "running"},
                    "activity": {"kind": "thinking", "summary": "", "started_ms": 1_000}
                },
                {
                    "session": "w1",
                    "name": "Worker 1",
                    "status": "active",
                    "run": {"id": 2, "epoch": 1, "status": "running"},
                    "activity": {"kind": "tool", "summary": "cargo test", "started_ms": 2_000}
                },
                {
                    "session": "w2",
                    "name": "Worker 2",
                    "status": "active",
                    "run": {"id": 3, "epoch": 1, "status": "running"},
                    "activity": {"kind": "thinking", "summary": "", "started_ms": 3_000}
                }
            ]
        }))
        .unwrap();
        TeamState::new(snap)
    }

    #[test]
    fn ring_buffer_advances_every_250ms_and_wraps_at_24_samples() {
        let mut team = running_team();
        // Send 30 pulses spaced 250ms apart, plus an intermediate 100ms pulse that must not sample.
        for i in 0..30_u64 {
            let now = 1_000 + i * TEAM_SPARK_SAMPLE_MS;
            let rate = 10.0 + i as f32;
            team.apply_event(pulse_event(
                "lead",
                json!({"kind": "writing", "summary": "", "started_ms": 1_000}),
                json!({"stage": "decoding", "tg_tok_s": rate}),
            ));
            team.sample_telemetry(now);
            // 100ms later is inside the 250ms window and must not push an extra sample.
            team.sample_telemetry(now + 100);
        }
        let member_line = team.member_sparkline("lead");
        let team_line = team.live_telemetry_summary().decode_sparkline;
        assert_eq!(member_line.len(), TEAM_SPARK_LEN);
        assert_eq!(team_line.len(), TEAM_SPARK_LEN);
        assert_eq!(member_line[0], 16.0);
        assert_eq!(member_line[TEAM_SPARK_LEN - 1], 39.0);
        assert_eq!(team_line, member_line);
    }

    #[test]
    fn concurrent_members_aggregate_prefill_decode_and_queued_states() {
        let mut team = running_team();
        team.apply_event(pulse_event(
            "lead",
            json!({"kind": "writing", "summary": "", "started_ms": 1_000}),
            json!({"stage": "decoding", "pp_tok_s": 2_400.0, "tg_tok_s": 47.3}),
        ));
        team.apply_event(pulse_event(
            "w1",
            json!({"kind": "thinking", "summary": "", "started_ms": 2_000}),
            json!({"stage": "prefilling", "pp_completed": 6_200, "pp_total": 10_000, "pp_tok_s": 3_200.0}),
        ));
        team.apply_event(pulse_event(
            "w2",
            json!({"kind": "thinking", "summary": "", "started_ms": 3_000}),
            json!({"stage": "queued"}),
        ));
        team.sample_telemetry(10_000);

        let summary = team.live_telemetry_summary();
        assert_eq!(summary.prefill_progress, Some((6_200, 10_000)));
        assert_eq!(summary.prefill_tok_s, Some(3_200.0));
        assert_eq!(summary.decode_tok_s, Some(47.3));
        assert_eq!(summary.queued_count, 1);
        assert_eq!(summary.decode_sparkline, vec![47.3]);
        assert_eq!(team.member_sparkline("w1"), vec![3_200.0]);

        // 12s later with no new pulses: queued timer advances, frozen rates decay without
        // appending flatline duplicates.
        team.sample_telemetry(22_000);
        assert_eq!(team.member_live_status("lead", 22_000, "Writing").as_deref(), Some("Writing"));
        assert_eq!(team.member_live_status("lead", 22_000, "").as_deref(), Some("Decoding"));
        assert_eq!(team.member_live_status("w1", 22_000, "").as_deref(), Some("Prefilling 62%"));
        assert_eq!(team.member_live_status("w2", 22_000, "").as_deref(), Some("Queued 12s"));
        assert_eq!(team.member_sparkline("w1"), vec![3_200.0]);
        assert_eq!(team.live_telemetry_summary().decode_tok_s, None);
        assert!(team.live_telemetry_summary().decode_sparkline.is_empty());

        // Once all running members are decoding (carrying stale pp_tok_s from their prior prefill),
        // team summary must not report an active prefill rate.
        team.apply_event(pulse_event(
            "lead",
            json!({"kind": "writing", "summary": "", "started_ms": 1_000}),
            json!({"stage": "decoding", "pp_tok_s": 2_400.0, "tg_tok_s": 47.3}),
        ));
        team.apply_event(pulse_event(
            "w1",
            json!({"kind": "writing", "summary": "", "started_ms": 2_000}),
            json!({"stage": "decoding", "pp_tok_s": 3_200.0, "tg_tok_s": 52.7}),
        ));
        team.apply_event(pulse_event(
            "w2",
            json!({"kind": "writing", "summary": "", "started_ms": 3_000}),
            json!({"stage": "decoding", "pp_tok_s": 1_800.0, "tg_tok_s": 40.0}),
        ));
        let all_decoding = team.live_telemetry_summary();
        assert_eq!(all_decoding.prefill_tok_s, None);
        assert_eq!(all_decoding.prefill_progress, None);
        assert_eq!(all_decoding.decode_tok_s, Some(140.0));
    }

    #[test]
    fn telemetry_none_and_member_idle_clear_live_state_immediately() {
        let mut team = running_team();
        team.apply_event(pulse_event(
            "lead",
            json!({"kind": "writing", "summary": "", "started_ms": 1_000}),
            json!({"stage": "decoding", "tg_tok_s": 52.0}),
        ));
        team.apply_event(pulse_event(
            "w1",
            json!({"kind": "writing", "summary": "", "started_ms": 2_000}),
            json!({"stage": "decoding", "tg_tok_s": 48.0}),
        ));
        team.sample_telemetry(1_000);
        assert_eq!(team.live_telemetry_summary().decode_tok_s, Some(100.0));

        // Entering a tool step sends telemetry: null and keeps the tool summary.
        team.apply_event(pulse_event(
            "w1",
            json!({"kind": "tool", "summary": "cargo test", "started_ms": 2_500}),
            json!(null),
        ));
        team.sample_telemetry(1_250);
        assert_eq!(team.member_live_telemetry("w1"), None);
        assert!(team.member_sparkline("w1").is_empty());
        assert_eq!(team.member_live_status("w1", 1_250, "").as_deref(), Some("cargo test"));
        assert_eq!(team.live_telemetry_summary().decode_tok_s, Some(52.0));

        // member_idle clears activity and telemetry.
        team.apply_event(pulse_event("lead", json!(null), json!(null)));
        team.sample_telemetry(1_500);
        assert_eq!(team.member_live_telemetry("lead"), None);
        assert!(team.live_telemetry_summary().is_empty());
    }

    #[test]
    fn idle_team_drives_no_timer_and_clears_telemetry() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let snap: TeamSnapshot = serde_json::from_value(json!({
            "team": 8,
            "lead": "lead",
            "last_seq": 1,
            "wave_started_ms": 1_000,
            "members": [
                {
                    "session": "lead",
                    "name": "Lead",
                    "lead": true,
                    "status": "active",
                    "run": {"id": 1, "epoch": 1, "status": "running"},
                    "activity": {"kind": "writing", "summary": "", "started_ms": 1_000}
                }
            ]
        }))
        .unwrap();
        app.load_team_snapshot(snap);
        app.set_now_ms(1_000);
        app.ingest_team_event(pulse_event(
            "lead",
            json!({"kind": "writing", "summary": "", "started_ms": 1_000}),
            json!({"stage": "decoding", "tg_tok_s": 60.0}),
        ));
        assert_eq!(app.team.as_ref().unwrap().live_telemetry_summary().decode_tok_s, Some(60.0));

        // Close the only run: running_count drops to 0 and compute_next_timer_ms must be None.
        let close: TeamEvent = serde_json::from_value(json!({
            "seq": 2,
            "kind": "run_closed",
            "subject": {"member": "lead", "run": 1}
        }))
        .unwrap();
        app.set_now_ms(1_250);
        app.ingest_team_event(close);
        let team = app.team.as_ref().unwrap();
        assert_eq!(team.running_count(), 0);
        assert!(team.live_telemetry_summary().is_empty());
        assert_eq!(team.next_timer(1_250, false), None);
        assert_eq!(app.compute_next_timer_ms(), None);
    }
}

#[cfg(test)]
#[path = "team_context_tests.rs"]
mod context_tests;

#[cfg(test)]
#[path = "team_steer_tests.rs"]
mod steer_tests;
