//! Shared session snapshots, list pages and related wire data.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::events::{ApprovalId, ApprovalSource, SessionRuleView, WaitFor};
use crate::ext::SandboxMode;
use crate::layout::StageLayoutRef;
use crate::models::{Effort, ModelStatus};
use crate::plan::{AskUserRequest, PermissionMode, PlanSnapshot};
use crate::rollback::FileRollbackFileRow;
use crate::tree::{Branch, ExecClass, Node, SessionAddr, TurnSummary};
use crate::workspace::IsolationKind;

pub use crate::models::ModelSelection;

/// What a row shows at its end, strongest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionStatus {
    /// A tool call, team post or plan waits for the person.
    AsksYou,
    Running,
    /// The last run failed.
    Failed,
    Idle,
}

/// One row of the session list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub uid: String,
    pub workspace: String,
    /// Where the session's own isolated workspace came from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_workspace: Option<String>,
    /// The title a person set, else the start of the first user message, else empty.
    pub title: String,
    pub archived: bool,
    pub meta_rev: u64,
    pub branch_count: u64,
    /// The latest user or assistant text on the active branch.
    pub preview: String,
    pub status: SessionStatus,
    #[serde(default)]
    pub running_jobs: u32,
    /// Start time of the newest run that is still running.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_started_ms: Option<i64>,
    /// The last time a branch of the session moved. Titles and archiving never change it.
    pub updated_ms: i64,
    /// The team the row stands for, when the session leads one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub team: Option<TeamListing>,
    /// What the session works in when it has an isolated workspace.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub isolation: Option<IsolationKind>,
}

/// What a team row adds. The row's preview, status and time cover every member, and its preview
/// is the newest post of the main view, never a member's own output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamListing {
    pub id: i64,
    pub members: u64,
    #[serde(default)]
    pub running_members: u32,
    /// The member session that wrote the post in the preview, or `None` for a person.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_from: Option<String>,
}

/// One page of the list, newest first. `next` continues it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionPage {
    pub sessions: Vec<SessionSummary>,
    /// Total archived rows across all pages of the session list.
    #[serde(default)]
    pub archived_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
}

/// Why the latest run of a branch failed, so a reload still shows the reason.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunFailure {
    pub run: i64,
    pub message: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RunView {
    pub id: i64,
    pub epoch: i64,
    pub status: String,
    pub turn_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_turn_key: Option<String>,
    #[serde(default)]
    pub owner: String,
    /// The guard identity of the run, as in `ApprovalRequested.principal`.
    #[serde(default)]
    pub principal: String,
    #[serde(default, deserialize_with = "started_ms_or_zero")]
    pub started_ms: i64,
}

fn started_ms_or_zero<'de, D: serde::Deserializer<'de>>(input: D) -> Result<i64, D::Error> {
    Option::<i64>::deserialize(input).map(Option::unwrap_or_default)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ApprovalView {
    pub approval: ApprovalId,
    pub tool: String,
    #[serde(default)]
    pub args: Value,
    pub source: ApprovalSource,
    /// What allowing this call for the rest of the session would cover. `None` when the call
    /// can only be allowed once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_rule: Option<SessionRuleView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scope_tags: Vec<String>,
    #[serde(skip)]
    pub class: Option<ExecClass>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SteerView {
    pub seq: u64,
    pub op_id: String,
    pub status: String,
    pub reason: Option<String>,
    pub applied_node_id: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowSource {
    ModelMetadata,
    Unknown,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageView {
    pub used: u64,
    pub size: Option<u64>,
    pub window_source: Option<WindowSource>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_tokens: Option<u64>,
    pub cache_write_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f32>,
}

/// Token weighted speed sums over model calls. A call adds its prefill pair only when it
/// prefilled tokens in measured time, and its decode pair only when it wrote tokens in measured
/// time, so each rate divides tokens by the time those same tokens took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeedTotals {
    /// Prompt tokens the engine prefilled, without tokens read from the cache.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub prefill_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub prefill_ms: u64,
    /// Output tokens.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub decode_tokens: u64,
    /// Time from the first output token to the last one.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub decode_ms: u64,
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

impl SpeedTotals {
    /// Adds one model call.
    pub fn add_call(&mut self, prefill_tokens: u64, prefill_ms: u64, tokens_out: u64, decode_ms: u64) {
        if prefill_tokens > 0 && prefill_ms > 0 {
            self.prefill_tokens = self.prefill_tokens.saturating_add(prefill_tokens);
            self.prefill_ms = self.prefill_ms.saturating_add(prefill_ms);
        }
        if tokens_out > 0 && decode_ms > 0 {
            self.decode_tokens = self.decode_tokens.saturating_add(tokens_out);
            self.decode_ms = self.decode_ms.saturating_add(decode_ms);
        }
    }

    /// `None` when no call added a pair.
    pub fn nonzero(self) -> Option<Self> {
        (self != Self::default()).then_some(self)
    }

    /// Prefill tokens per second, rounded to one decimal.
    pub fn prefill_tok_s(&self) -> Option<f64> {
        rate_tok_s(self.prefill_tokens, self.prefill_ms)
    }

    /// Decode tokens per second, rounded to one decimal.
    pub fn decode_tok_s(&self) -> Option<f64> {
        rate_tok_s(self.decode_tokens, self.decode_ms)
    }
}

fn rate_tok_s(tokens: u64, ms: u64) -> Option<f64> {
    (tokens > 0 && ms > 0).then(|| (tokens as f64 / (ms as f64 / 1000.0) * 10.0).round() / 10.0)
}

impl std::ops::AddAssign for SpeedTotals {
    fn add_assign(&mut self, rhs: Self) {
        self.prefill_tokens = self.prefill_tokens.saturating_add(rhs.prefill_tokens);
        self.prefill_ms = self.prefill_ms.saturating_add(rhs.prefill_ms);
        self.decode_tokens = self.decode_tokens.saturating_add(rhs.decode_tokens);
        self.decode_ms = self.decode_ms.saturating_add(rhs.decode_ms);
    }
}

/// Read-only team membership metadata attached when a session belongs to a team.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberDetailMeta {
    pub team_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub team_name: Option<String>,
    pub session_uid: String,
    pub name: String,
    #[serde(default)]
    pub lead: bool,
    #[serde(default)]
    pub status: String,
}

/// The session's approval mode and the workspace sandbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionsView {
    pub mode: PermissionMode,
    pub sandbox: SandboxMode,
    pub allow_network: bool,
    #[serde(default)]
    pub allow_full_access: bool,
    #[serde(default)]
    pub has_wider_project_guards: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pre_plan_mode: Option<PermissionMode>,
    /// Whether the host has an OS sandbox, which `Sandbox auto` needs.
    #[serde(default = "default_true")]
    pub sandbox_available: bool,
}

impl PermissionsView {
    /// The sandbox and network a call runs under in this mode. Plan reads only, and sandbox auto
    /// writes the workspace at most, both without network, whatever the host allows.
    pub fn effective_boundary(&self) -> (SandboxMode, bool) {
        match self.mode {
            PermissionMode::Plan => (SandboxMode::ReadOnly, false),
            PermissionMode::SandboxAuto => (self.sandbox.min(SandboxMode::WorkspaceWrite), false),
            PermissionMode::Ask | PermissionMode::FullAccess => (self.sandbox, self.allow_network),
        }
    }
}

/// The name a person sees for an approval mode, everywhere it shows.
pub fn permission_label(mode: PermissionMode) -> &'static str {
    match mode {
        PermissionMode::Plan => "Plan",
        PermissionMode::Ask => "Ask",
        PermissionMode::SandboxAuto => "Sandbox auto",
        PermissionMode::FullAccess => "Full access",
    }
}

/// The limits one layer sets. A missing field keeps the value of the layer below.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextLimits {
    /// Absolute soft line in tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cap: Option<u64>,
    /// Soft line as a percentage of the window, from 1 to 100.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ratio: Option<u8>,
    /// Tokens the hard line keeps free below the window.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reserve: Option<u64>,
}

impl ContextLimits {
    /// Rejects a ratio outside 1 to 100 and a zero cap.
    pub fn check(&self) -> Result<(), &'static str> {
        if self.ratio.is_some_and(|ratio| !(1..=100).contains(&ratio)) {
            return Err("ratio must be from 1 to 100");
        }
        if self.cap == Some(0) {
            return Err("cap must be positive");
        }
        Ok(())
    }

    /// `self` with each field that `over` sets replaced.
    pub fn merged(self, over: Self) -> Self {
        Self {
            cap: over.cap.or(self.cap),
            ratio: over.ratio.or(self.ratio),
            reserve: over.reserve.or(self.reserve),
        }
    }
}

/// Resolved context fullness and threshold lines for the active branch model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextView {
    #[serde(default)]
    pub model: String,
    pub used: Option<u64>,
    pub window: Option<u64>,
    pub soft: Option<u64>,
    pub hard: Option<u64>,
    pub effective: Option<u64>,
    pub cap: Option<u64>,
    #[serde(default = "default_context_ratio")]
    pub ratio: u8,
    #[serde(default = "default_context_reserve")]
    pub reserve: u64,
    #[serde(default)]
    pub source: String,
    pub pending: Option<ContextLimits>,
    pub limits_error: Option<String>,
}

fn default_context_ratio() -> u8 {
    60
}

fn default_context_reserve() -> u64 {
    16_384
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct ModelOption {
    pub id: String,
    /// Encodable named values. A nonempty list also permits Auto.
    #[serde(default)]
    pub efforts: Vec<Effort>,
    /// What the inference server last reported for the model. Empty for a server without a
    /// model lifecycle.
    #[serde(flatten, default)]
    pub status: ModelStatus,
}

/// `GET /v1/models`: the catalog with fresh status and the server's wired memory limit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelCatalogPage {
    #[serde(default)]
    pub models: Vec<ModelOption>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wired_limit_bytes: Option<u64>,
    #[serde(default = "default_true")]
    pub reachable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_path: Option<String>,
}

impl Default for ModelCatalogPage {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            wired_limit_bytes: None,
            reachable: true,
            error: None,
            models_dir: None,
            endpoint: None,
            config_path: None,
        }
    }
}

/// One directory entry returned by `GET /v1/fs/dirs`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsDirEntry {
    pub path: String,
    pub display: String,
    #[serde(default = "default_true")]
    pub selectable: bool,
}

/// Response returned by `GET /v1/fs/dirs`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsDirsResponse {
    #[serde(default)]
    pub dirs: Vec<FsDirEntry>,
    #[serde(default)]
    pub has_more: bool,
}

fn default_true() -> bool {
    true
}

/// One workspace skill returned by `GET /v1/sessions/{uid}/skills`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillEntry {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub path: String,
}

/// Result status of a read-only context cache probe.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheProbeStatus {
    Estimated,
    Disabled,
    #[default]
    Unknown,
}

/// Read-only context cache probe response returned by `POST /v1/sessions/{s}/branches/{b}/context/probe`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextProbeResult {
    pub status: CacheProbeStatus,
    pub input_tokens: Option<u64>,
    pub reusable_tokens: Option<u64>,
    pub head_node_id: Option<i64>,
    #[serde(default)]
    pub branch_rev: u64,
    pub model: Option<String>,
}

/// Execution carrier tier for a workspace or global plugin.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PluginTier {
    #[default]
    #[serde(alias = "tier_a", alias = "Tier A", alias = "a")]
    A,
    #[serde(alias = "tier_b", alias = "Tier B", alias = "b")]
    B,
    #[serde(alias = "tier_c1", alias = "Tier C1", alias = "c1")]
    C1,
    #[serde(alias = "tier_c2", alias = "Tier C2", alias = "c2")]
    C2,
}

/// Kernel-computed risk level for a plugin manifest permission entry.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionRisk {
    High = 0,
    Elevated = 1,
    #[default]
    Plain = 2,
}

/// Single manifest permission row rendered in the workspace trust modal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginPermission {
    pub verb: String,
    pub detail: String,
    #[serde(default)]
    pub risk: PermissionRisk,
}

/// Capability or permission change entry shown when a trusted plugin's hash changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginPermissionDiff {
    pub detail: String,
    #[serde(default)]
    pub risk: PermissionRisk,
}

/// Previous trust record attached when a workspace plugin's `content_hash` changes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviousTrustInfo {
    pub content_hash: String,
    pub trusted_at: String,
    #[serde(default)]
    pub adds: Vec<PluginPermissionDiff>,
    #[serde(default)]
    pub removes: Vec<String>,
}

/// Pending trust-pinning payload for a Tier B or Tier C1 workspace plugin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustRequest {
    pub plugin_id: String,
    pub content_hash: String,
    pub manifest_path: String,
    pub tier: PluginTier,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub permissions: Vec<PluginPermission>,
    #[serde(default)]
    pub sandbox_summary: String,
    pub previous_trust: Option<PreviousTrustInfo>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ManifestDiagnostic {
    pub pointer: String,
    pub message: String,
}

impl ManifestDiagnostic {
    pub fn new(pointer: impl Into<String>, message: impl fmt::Display) -> Self {
        Self {
            pointer: pointer.into(),
            message: message.to_string(),
        }
    }
}

impl fmt::Display for ManifestDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.pointer, self.message)
    }
}

impl std::error::Error for ManifestDiagnostic {}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeybindingSpec {
    pub chord: KeyChordSpec,
    pub command: String,
}

#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct KeyChordSpec {
    #[serde(default)]
    pub mod_primary: bool,
    #[serde(default)]
    pub ctrl: bool,
    #[serde(default)]
    pub alt: bool,
    #[serde(default)]
    pub shift: bool,
    pub key: String,
}

/// Where one branch stands against the path a snapshot reads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchSummary {
    pub id: String,
    pub name: String,
    /// The deepest node this branch shares with the snapshot's path. `None` when it shares
    /// none. For the snapshot's own branch it is the head.
    pub fork_node_id: Option<i64>,
    /// User prompts on the branch.
    pub turns: u64,
    /// User prompts on the branch after `fork_node_id`.
    pub ahead: u64,
    /// First line of the branch's latest user prompt.
    pub latest_prompt: Option<String>,
    pub updated_ms: i64,
}

/// Wire snapshot returned by `GET /v1/sessions/{session}/branches/{branch}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(deserialize = "P: Deserialize<'de>"))]
pub struct PathSnapshot<P = Value> {
    pub addr: SessionAddr,
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub title: String,
    pub head: Option<i64>,
    pub rev: u64,
    #[serde(default)]
    pub view_revision: u64,
    #[serde(default)]
    pub last_seq: u64,
    #[serde(default)]
    pub nodes: Vec<Node>,
    pub run: Option<RunView>,
    /// The latest run of the branch when it failed, with the logged reason.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure: Option<RunFailure>,
    #[serde(default)]
    pub approvals: Vec<ApprovalView>,
    #[serde(default)]
    pub session_rules: Vec<SessionRuleView>,
    #[serde(default)]
    pub steer: Vec<SteerView>,
    #[serde(default)]
    pub branch_map: Vec<BranchSummary>,
    /// What the active run waits for while it is parked.
    #[serde(default)]
    pub wait_for: Vec<WaitFor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlanSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub questions: Vec<AskUserRequest>,
    #[serde(default)]
    pub plugins: Vec<P>,
    #[serde(default)]
    pub branches: Vec<Branch>,
    #[serde(default)]
    pub stage_layout: StageLayoutRef,
    #[serde(default)]
    pub file_rollback_files: Vec<FileRollbackFileRow>,
    pub usage: Option<UsageView>,
    pub permissions: Option<PermissionsView>,
    #[serde(default)]
    pub models: Vec<ModelOption>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wired_limit_bytes: Option<u64>,
    pub selection: Option<ModelSelection>,
    pub context: Option<ContextView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub can_sign_out: Option<bool>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub member: Option<MemberDetailMeta>,
    #[serde(default)]
    pub jobs: Vec<crate::jobs::JobView>,
    /// The latest review of the branch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub review: Option<crate::review::ReviewView>,
    /// Per-turn telemetry and file change summaries along this branch path.
    #[serde(default)]
    pub turn_summaries: Vec<TurnSummary>,
    /// Speed sums over every model call of the session, on any branch and before any compaction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_speed: Option<SpeedTotals>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::DeserializeOwned;
    use serde_json::json;

    fn roundtrip<T: DeserializeOwned + Serialize + PartialEq + fmt::Debug>(
        value: Value,
    ) -> Result<T, serde_json::Error> {
        let model = serde_json::from_value::<T>(value)?;
        assert_eq!(serde_json::from_value::<T>(serde_json::to_value(&model)?)?, model);
        Ok(model)
    }

    #[test]
    fn session_wire_types_preserve_legacy_and_current_fields() -> Result<(), serde_json::Error> {
        assert!(!include_str!("../Cargo.toml").contains("vf-gpui"));
        let _: SessionPage = roundtrip(json!({"sessions":[{
            "uid":"example","workspace":"/project","title":"Notes","archived":false,
            "meta_rev":1,"branch_count":2,"preview":"Draft","status":"asks_you","updated_ms":10,
            "team":{"id":1,"members":2}
        }]}))?;
        let path: PathSnapshot = roundtrip(json!({
            "addr":{"session":"example","branch":"main"},"rev":1,"last_seq":14,
            "failure":{"run":1,"message":"The model stopped."},
            "run":{"id":2,"epoch":1,"status":"running"},
            "approvals":[{"approval":{"call_node_id":1,"fingerprint":"receipt"},"tool":"write",
                "source":{"addr":{"session":"example","branch":"main"},"run_id":2,"principal":"user"}}],
            "steer":[{"seq":12,"op_id":"example","status":"queued"}],
            "usage":{"used":32,"window_source":"model_metadata","prefill_ms":7,"decode_tok_s":42.0},
            "member":{"team_id":1,"session_uid":"example","name":"Lead","lead":true},
            "permissions":{"mode":"plan","sandbox":"workspace-write","allow_network":true},
            "context":{"used":32,"pending":{"ratio":75}},
            "selection":{"model":"example","effort":""},
            "models":[{"id":"example","efforts":["high"]}]
        }))?;
        assert_eq!(path.usage.and_then(|usage| usage.prefill_ms), Some(7));
        assert_eq!(path.selection.map(|selection| selection.effort), Some(Effort::Auto));
        assert_eq!(path.permissions.map(|permissions| permissions.effective_boundary()), Some((SandboxMode::ReadOnly, false)));
        let _: ModelCatalogPage = roundtrip(json!({"models":[{"id":"example","state":"cold"}]}))?;
        let _: FsDirsResponse = roundtrip(json!({"dirs":[{"path":"/project","display":"Project"}],"has_more":true}))?;
        let _: SkillEntry = roundtrip(json!({"name":"example"}))?;
        let _: ContextProbeResult = roundtrip(json!({"status":"estimated","reusable_tokens":24}))?;
        let _: ManifestDiagnostic = roundtrip(json!({"pointer":"runner","message":"Missing runner"}))?;
        let _: TrustRequest = roundtrip(json!({
            "plugin_id":"example","content_hash":"hash","manifest_path":"/project/plugin.toml",
            "tier":"B","permissions":[{"verb":"Reads","detail":"Notes"}],
            "previous_trust":{"content_hash":"old","trusted_at":"2000-01-01",
                "adds":[{"detail":"Reads Notes","risk":"plain"}]}
        }))?;
        let _: KeybindingSpec = roundtrip(json!({
            "command":"example","chord":{"mod_primary":true,"key":"N"}
        }))?;
        Ok(())
    }

    #[test]
    fn speed_totals_pair_each_rate_weigh_by_tokens_and_omit_zero_fields() -> Result<(), serde_json::Error> {
        assert_eq!(serde_json::to_value(SpeedTotals::default())?, json!({}));
        assert_eq!(
            serde_json::to_value(SpeedTotals { decode_tokens: 7, ..SpeedTotals::default() })?,
            json!({"decode_tokens": 7})
        );
        assert_eq!(serde_json::from_value::<SpeedTotals>(json!({}))?, SpeedTotals::default());
        assert_eq!(SpeedTotals::default().nonzero(), None);
        // `(prefill_tokens, prefill_ms, tokens_out, decode_ms)` of each call.
        let mut speed = SpeedTotals::default();
        for (prefill_tokens, prefill_ms, tokens_out, decode_ms) in [
            (200, 1_000, 50, 500),
            (40_000, 10_000, 4_000, 80_000),
            (0, 900, 0, 700),
            (300, 0, 20, 0),
        ] {
            speed.add_call(prefill_tokens, prefill_ms, tokens_out, decode_ms);
        }
        let expected = SpeedTotals { prefill_tokens: 40_200, prefill_ms: 11_000, decode_tokens: 4_050, decode_ms: 80_500 };
        assert_eq!(speed, expected);
        // A mean of the two rates would give 2,100 tok/s prefill. The sums follow the long call.
        assert_eq!((speed.prefill_tok_s(), speed.decode_tok_s()), (Some(3654.5), Some(50.3)));
        let mut twice = speed;
        twice += speed;
        assert_eq!((twice.prefill_tok_s(), twice.decode_tok_s()), (speed.prefill_tok_s(), speed.decode_tok_s()));
        let path: PathSnapshot = serde_json::from_value(json!({"addr":{"session":"example","branch":"main"},"rev":1}))?;
        assert_eq!(path.session_speed, None);
        assert!(serde_json::to_value(&path)?.get("session_speed").is_none());
        Ok(())
    }
}
