//! Read-only team views and events shared by the kernel and its clients.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Read-only team snapshot for a team.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamSnapshot {
    pub team: i64,
    #[serde(default)]
    pub name: Option<String>,
    pub lead: String,
    #[serde(default)]
    pub preset: crate::events::TeamPreset,
    #[serde(default)]
    pub allow_full_preset: bool,
    #[serde(default)]
    pub archived: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wave_started_ms: Option<i64>,
    #[serde(default)]
    pub last_seq: u64,
    #[serde(default)]
    pub receive_external: bool,
    #[serde(default)]
    pub members: Vec<TeamMemberView>,
    #[serde(default)]
    pub wait_for: Vec<TeamWait>,
    #[serde(default)]
    pub main: Vec<TeamFeedEntry>,
    #[serde(default)]
    pub activity: Vec<TeamPostView>,
    #[serde(default)]
    pub changes: Vec<TeamChangeRow>,
    /// Other teams' leads available in the same harness for cross-team multi-lead sends.
    #[serde(default)]
    pub external_leads: Vec<ExternalLeadOption>,
}

/// Another team's lead selectable as a cross-team post recipient (never stoppable locally).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalLeadOption {
    pub team: i64,
    pub name: String,
    pub lead_session: String,
    #[serde(default = "default_true")]
    pub receive_external: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TeamMemberView {
    pub session: String,
    pub name: String,
    #[serde(default)]
    pub lead: bool,
    #[serde(default)]
    /// `active` can take new posts. `exited` keeps the history of a retired member.
    pub status: String,
    #[serde(default)]
    pub run: Option<TeamMemberRun>,
    #[serde(default)]
    pub context_used: Option<u64>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub context_effective: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_ratio: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_pending_ratio: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_speed: Option<crate::session::SpeedTotals>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub brief_summary: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub activity: Option<TeamMemberActivity>,
    #[serde(default)]
    pub diff_stats: TeamDiffStats,
    #[serde(default)]
    pub patch_state: TeamPatchState,
    #[serde(default)]
    pub has_copy: bool,
    /// Speed sums over every model call of the member session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<crate::session::SpeedTotals>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamMemberRun {
    pub id: i64,
    pub epoch: i64,
    /// `running`, `parked` or `fenced`. Clients may project `stopping` from the journal.
    #[serde(default)]
    pub status: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamWait {
    pub member: String,
    /// `inbox` waits for a message reply. `approval` waits for a tool decision.
    pub kind: String,
    #[serde(default)]
    /// Canonical recipient session id, or a reserved target such as `user`.
    pub target: Option<String>,
    #[serde(default)]
    pub request_id: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamPostView {
    pub message: i64,
    /// Global commit order across posts, runs and handoffs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub from_team: Option<i64>,
    #[serde(default)]
    /// Canonical session ids or reserved targets, joined with commas for a fanout.
    pub to: String,
    #[serde(default)]
    pub body: String,
    #[serde(default)]
    pub reply_to: Option<i64>,
    #[serde(default)]
    pub needs_reply: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<TeamQuestionOption>,
    #[serde(default)]
    pub multiple: bool,
    #[serde(default)]
    pub allow_custom: bool,
    #[serde(default)]
    pub answered: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected_ids: Vec<String>,
    #[serde(default)]
    pub created_ms: i64,
    #[serde(default)]
    pub deliveries: Vec<TeamDeliveryView>,
    /// Optional entry kind: `"handoff"` stays out of the main feed and shows in sidebar Activity,
    /// and `"system"` marks a notice the harness posts about a member, never the member's own words.
    #[serde(default)]
    pub kind: Option<String>,
    /// Blobs a person attached to the post, in slot order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blobs: Vec<crate::tree::BlobRef>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamDeliveryView {
    pub to: String,
    /// `delivered`, `picked_up`, `answered` or `refused`.
    pub status: String,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TeamFeedEntry {
    Post(TeamPostView),
    Run {
        member: String,
        /// The run id, or zero for a retirement record.
        run: i64,
        /// `aborted` and `failed` close runs. `retired` records member retirement.
        status: String,
        at_ms: i64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seq: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        applied: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diff_stats: Option<TeamDiffStats>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
}

impl TeamFeedEntry {
    pub fn seq(&self) -> Option<u64> {
        match self {
            Self::Post(post) => post.seq,
            Self::Run { seq, .. } => *seq,
        }
    }

    pub fn set_seq(&mut self, order: Option<u64>) {
        match self {
            Self::Post(post) => post.seq = order,
            Self::Run { seq, .. } => *seq = order,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamChangeRow {
    pub path: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub member: Option<String>,
    #[serde(default)]
    pub session: Option<String>,
}

/// One ordered event in a team.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TeamEvent {
    MemberActivity(TeamMemberActivityEvent),
    Journal(TeamJournalEvent),
}

impl TeamEvent {
    pub fn seq(&self) -> u64 {
        match self {
            Self::MemberActivity(_) => 0,
            Self::Journal(event) => event.seq,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamJournalEvent {
    pub seq: u64,
    /// `post` commits a message. `picked_up` and `refused` record a delivery.
    /// `wait` records an open wait and `wake_limit` records a refused wake.
    /// `stopping` and `run_closed` record run lifecycle changes. `member_retired`
    /// records a retirement and `patch_state` records a successful merge.
    pub kind: String,
    #[serde(default)]
    pub subject: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamQuestionOption {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamMemberActivity {
    pub kind: TeamActivityKind,
    pub summary: String,
    pub started_ms: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamActivityKind {
    Tool,
    Thinking,
    Writing,
    Waiting,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamDiffStats {
    pub files: u64,
    pub added: u64,
    pub removed: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamPatchState {
    #[default]
    Clean,
    Pending,
    Applied,
    Conflict,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamLiveStage {
    Queued,
    LoadingWeights,
    Prefilling,
    Decoding,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TeamLiveTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<TeamLiveStage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp_completed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp_total: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp_tok_s: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tg_tok_s: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamMemberActivityEvent {
    pub seq: u64,
    pub kind: TeamActivityEventKind,
    pub subject: TeamMemberActivityUpdate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamActivityEventKind {
    #[serde(rename = "member_pulse", alias = "member_activity")]
    MemberActivity,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamMemberActivityUpdate {
    pub session_uid: String,
    pub member: String,
    pub activity: Option<TeamMemberActivity>,
    pub diff_stats: TeamDiffStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<crate::session::SpeedTotals>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<TeamLiveTelemetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_used: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_turn_speed: Option<crate::session::SpeedTotals>,
}
