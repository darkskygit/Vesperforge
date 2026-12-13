use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, IconId, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

use crate::composer::format_tokens;

/// Active right-sidebar tab in the team view.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamSidebarTab {
    #[default]
    Members,
    Activity,
    Changes,
}

/// Read-only team snapshot returned by `GET /v1/teams/{id}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamSnapshot {
    pub team: i64,
    #[serde(default)]
    pub name: Option<String>,
    pub lead: String,
    #[serde(default)]
    pub last_seq: u64,
    #[serde(default)]
    pub receive_external: bool,
    #[serde(default)]
    pub members: Vec<TeamMemberView>,
    #[serde(default)]
    pub wait_for: Vec<TeamWait>,
    #[serde(default)]
    pub main: Vec<TeamMainEntry>,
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamMemberView {
    pub session: String,
    pub name: String,
    #[serde(default)]
    pub lead: bool,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub run: Option<TeamMemberRun>,
    #[serde(default)]
    pub context_used: Option<u64>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub context_effective: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamMemberRun {
    pub id: i64,
    pub epoch: i64,
    #[serde(default)]
    pub status: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamWait {
    pub member: String,
    pub kind: String,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub request_id: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamPostView {
    pub message: i64,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub from_team: Option<i64>,
    #[serde(default)]
    pub to: String,
    #[serde(default)]
    pub body: String,
    #[serde(default)]
    pub reply_to: Option<i64>,
    #[serde(default)]
    pub needs_reply: bool,
    #[serde(default)]
    pub created_ms: i64,
    #[serde(default)]
    pub deliveries: Vec<TeamDeliveryView>,
    /// Optional entry kind (e.g. `"handoff"`), kept out of the main feed and shown in sidebar Activity.
    #[serde(default)]
    pub kind: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamDeliveryView {
    pub to: String,
    pub status: String,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TeamMainEntry {
    Post(TeamPostView),
    Run {
        member: String,
        run: i64,
        status: String,
        at_ms: i64,
    },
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

/// Incremental team SSE event from `GET /v1/teams/{id}/events?after=…`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeamEvent {
    pub seq: u64,
    pub kind: String,
    #[serde(default)]
    pub subject: Value,
}

/// Permission preset offered in the CreateTeam dialog (matches kernel `TeamPreset`).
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

/// Modal state for creating a new team.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateTeamDialogState {
    pub open: bool,
    pub preset: TeamPresetOption,
    pub workspace: String,
    pub brief: String,
    pub has_wider_project_guards: bool,
}

/// On-demand peek data fetched for a team member (`branches/main` + `diff`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemberPeekCache {
    pub bash_cmd: Option<String>,
    pub bash_running: bool,
    pub bash_elapsed: Option<String>,
    pub bash_tail: Vec<String>,
    pub files: Vec<crate::inspector::ChangedFileSummary>,
}

/// Live client state for an open team view.
#[derive(Clone, Debug)]
pub struct TeamState {
    pub snapshot: TeamSnapshot,
    pub active_tab: TeamSidebarTab,
    pub live_events: Vec<TeamEvent>,
    /// Active reply target `(message_id, sender_label)` selected from a published post.
    pub reply_to: Option<(i64, String)>,
    /// Selected post recipients (local `lead`, `everyone`, member uids, or external team leads).
    pub selected_targets: Vec<String>,
    /// Currently inspected member patch in the `Changes` tab.
    pub selected_patch_member: Option<String>,
    pub selected_patch_text: Option<String>,
    pub selected_patch_error: Option<String>,
    /// On-demand fetched member peek cache keyed by member `session_uid`.
    pub peek_cache: std::collections::BTreeMap<String, MemberPeekCache>,
}

impl TeamState {
    pub fn new(snapshot: TeamSnapshot) -> Self {
        Self {
            snapshot,
            active_tab: TeamSidebarTab::Members,
            live_events: Vec::new(),
            reply_to: None,
            selected_targets: vec!["lead".to_owned()],
            selected_patch_member: None,
            selected_patch_text: None,
            selected_patch_error: None,
            peek_cache: std::collections::BTreeMap::new(),
        }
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
            if member.lead {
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
        if target == "lead" {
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
        if ev.seq > 0 && ev.seq <= self.snapshot.last_seq {
            return false;
        }
        if ev.seq > self.snapshot.last_seq {
            self.snapshot.last_seq = ev.seq;
        }
        let needs_refresh = matches!(
            ev.kind.as_str(),
            "post" | "picked_up" | "refused" | "wake_limit" | "run" | "run_closed" | "wait"
        );
        if ev.kind == "stopping"
            && let Some(member) = ev.subject.get("member").and_then(Value::as_str)
            && let Some(m) = self
                .snapshot
                .members
                .iter_mut()
                .find(|m| m.session == member)
            && let Some(run) = m.run.as_mut()
        {
            run.status = "stopping".to_owned();
        }
        self.live_events.push(ev);
        if self.live_events.len() > 64 {
            let drop_n = self.live_events.len() - 64;
            self.live_events.drain(..drop_n);
        }
        needs_refresh
    }

    pub fn member_name<'a>(&'a self, session_uid: &'a str) -> &'a str {
        self.snapshot
            .members
            .iter()
            .find(|m| m.session == session_uid)
            .map(|m| m.name.as_str())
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

fn format_status_label(raw: &str) -> String {
    match raw {
        "picked_up" => "picked up".to_owned(),
        "wake_limit" => "wake limit".to_owned(),
        "run_closed" => "run closed".to_owned(),
        other => other.replace('_', " "),
    }
}

/// Formats an explicit wait chain starting at `member_session`, detecting and terminating cycles.
pub fn format_wait_chain(state: &TeamState, member_session: &str) -> Option<String> {
    let first = state
        .snapshot
        .wait_for
        .iter()
        .find(|w| w.member == member_session)?;
    let mut visited = BTreeSet::new();
    visited.insert(member_session);
    let mut parts = Vec::new();
    let mut current = first;
    for _ in 0..8 {
        match current.target.as_deref() {
            Some(target) if !target.is_empty() => {
                let name = state.member_name(target);
                if !visited.insert(target) {
                    parts.push(format!("{name} (cycle)"));
                    break;
                }
                parts.push(name.to_owned());
                match state.snapshot.wait_for.iter().find(|w| w.member == target) {
                    Some(next) => current = next,
                    None => break,
                }
            }
            _ => {
                parts.push(current.kind.clone());
                break;
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("waiting → {}", parts.join(" → ")))
    }
}

/// Read-only team main pane and right-sidebar (`Members` / `Activity` / `Changes`) renderer.
pub struct TeamView;

impl TeamView {
    #[allow(clippy::too_many_arguments)]
    pub fn render_main(
        team: &TeamState,
        bounds: Rect,
        top_y: f32,
        theme: &ThemeTokenStore,
        mode: ThemeMode,
        measurer: &dyn TextMeasurer,
        scene: &mut SceneBuilder,
    ) {
        let geom = theme.geometry();
        let u = geom.space_unit;
        let prose = type_metrics(geom.text_base, TypeStep::Body);
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);

        let pad_x = (bounds.w - 720.0).max(24.0) * 0.5;
        let col_x = bounds.x + pad_x;
        let col_w = (bounds.w - 2.0 * pad_x).max(200.0);

        // Compact team header strip
        let header_h = 40.0;
        let header_rect = Rect::new(bounds.x, top_y, bounds.w, header_h);
        scene.fill_rect(header_rect, theme.color(mode, "paper"), 0.0);
        scene.line(
            header_rect.x,
            header_rect.y + header_rect.h - 1.0,
            header_rect.x + header_rect.w,
            header_rect.y + header_rect.h - 1.0,
            theme.color(mode, "sep"),
            1.0,
        );
        let title = team
            .snapshot
            .name
            .clone()
            .unwrap_or_else(|| format!("Team #{}", team.snapshot.team));
        let active_targets = team.active_local_stop_targets();
        let meta = format!(
            "{} members · {} running",
            team.snapshot.members.len(),
            active_targets.len()
        );
        let title_w = measurer.measure_width(&title, sm.size, false);
        scene.text(
            col_x,
            top_y + (header_h - sm.line_height) * 0.5,
            title,
            theme.color(mode, "ink"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some((col_w - 280.0).max(80.0)),
        );
        scene.text(
            col_x + title_w + 12.0,
            top_y + (header_h - xs.line_height) * 0.5,
            meta,
            theme.color(mode, "ink-3"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(160.0),
        );

        // Right-aligned team header controls: independent External inbox toggle + group Stop all.
        let mut right_x = col_x + col_w;
        if !active_targets.is_empty() {
            let stop_lbl = "Stop all";
            let stop_w = (measurer.measure_width(stop_lbl, xs.size, false) + 28.0).max(74.0);
            let stop_rect = Rect::new(right_x - stop_w, top_y + 8.0, stop_w, 24.0);
            let r = geom.capsule(stop_rect.h);
            scene.fill_rect(stop_rect, theme.color(mode, "ink"), r);
            scene.icon(
                IconId::Stop,
                Rect::new(stop_rect.x + 8.0, stop_rect.y + 6.0, 12.0, 12.0),
                theme.color(mode, "canvas"),
                1.5,
            );
            scene.text(
                stop_rect.x + 23.0,
                stop_rect.y + (stop_rect.h - xs.line_height) * 0.5,
                stop_lbl,
                theme.color(mode, "canvas"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((stop_rect.w - 28.0).max(20.0)),
            );
            scene.push_hit(HitRegion {
                id: "team:stop_all".to_owned(),
                rect: stop_rect,
                cursor: CursorKind::Pointer,
                action: "team:stop_all".to_owned(),
                payload: String::new(),
            });
            right_x = stop_rect.x - 8.0;
        }
        let ext_on = team.snapshot.receive_external;
        let ext_lbl = if ext_on {
            "External: On"
        } else {
            "External: Off"
        };
        let ext_w = (measurer.measure_width(ext_lbl, xs.size, false) + 18.0).max(86.0);
        let ext_rect = Rect::new(right_x - ext_w, top_y + 8.0, ext_w, 24.0);
        let ext_r = geom.capsule(ext_rect.h);
        scene.fill_rect(
            ext_rect,
            theme.color(mode, if ext_on { "bubble" } else { "well" }),
            ext_r,
        );
        scene.stroke_rect(ext_rect, theme.color(mode, "sep"), 1.0, ext_r, false);
        let ext_tw = measurer.measure_width(ext_lbl, xs.size, false);
        scene.text(
            ext_rect.x + ((ext_rect.w - ext_tw) * 0.5).max(6.0),
            ext_rect.y + (ext_rect.h - xs.line_height) * 0.5,
            ext_lbl,
            theme.color(mode, if ext_on { "accent-ink" } else { "ink-2" }),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((ext_rect.w - 8.0).max(20.0)),
        );
        scene.push_hit(HitRegion {
            id: "team:external_inbox_toggle".to_owned(),
            rect: ext_rect,
            cursor: CursorKind::Pointer,
            action: "team:toggle_external_inbox".to_owned(),
            payload: if ext_on { "off" } else { "on" }.to_owned(),
        });

        let mut cy = top_y + header_h + 16.0;
        let bottom = bounds.y + bounds.h - 16.0;
        let mut rendered_any = false;

        for entry in &team.snapshot.main {
            if cy >= bottom {
                break;
            }
            match entry {
                TeamMainEntry::Post(post) => {
                    if !is_published_main_post(post) {
                        continue;
                    }
                    rendered_any = true;
                    let sender = match post.from.as_deref() {
                        None => "You".to_owned(),
                        Some(sid) => team.member_name(sid).to_owned(),
                    };
                    let header_line = if post.from.is_none() && !post.to.is_empty() {
                        format!("{sender} → {}", post.to)
                    } else if post.needs_reply {
                        format!("{sender} · reply needed")
                    } else {
                        sender
                    };
                    let is_reply_target = team
                        .reply_to
                        .as_ref()
                        .is_some_and(|(id, _)| *id == post.message);
                    let reply_lbl = if is_reply_target { "Replying" } else { "Reply" };
                    let reply_w =
                        (measurer.measure_width(reply_lbl, xs.size, false) + 14.0).max(46.0);
                    let reply_rect = Rect::new(col_x + col_w - reply_w, cy - 2.0, reply_w, 20.0);
                    scene.fill_rect(
                        reply_rect,
                        theme.color(mode, if is_reply_target { "bubble" } else { "well" }),
                        geom.capsule(reply_rect.h),
                    );
                    let rlw = measurer.measure_width(reply_lbl, xs.size, false);
                    scene.text(
                        reply_rect.x + ((reply_rect.w - rlw) * 0.5).max(5.0),
                        reply_rect.y + (reply_rect.h - xs.line_height) * 0.5,
                        reply_lbl,
                        theme.color(
                            mode,
                            if is_reply_target {
                                "accent-ink"
                            } else {
                                "ink-2"
                            },
                        ),
                        xs.size,
                        xs.line_height,
                        false,
                        FontWeight::Medium,
                        false,
                        Some((reply_rect.w - 6.0).max(16.0)),
                    );
                    scene.push_hit(HitRegion {
                        id: format!("team:reply:{}", post.message),
                        rect: reply_rect,
                        cursor: CursorKind::Pointer,
                        action: "team:reply_to".to_owned(),
                        payload: post.message.to_string(),
                    });
                    scene.text(
                        col_x,
                        cy,
                        header_line,
                        theme.color(mode, if post.needs_reply { "accent" } else { "ink-3" }),
                        xs.size,
                        xs.line_height,
                        false,
                        FontWeight::Semibold,
                        false,
                        Some((col_w - reply_w - 8.0).max(60.0)),
                    );
                    cy += xs.line_height + 4.0;
                    let lines = measurer.wrap_lines(&post.body, col_w, prose.size, false);
                    for line in lines {
                        if cy >= bottom {
                            break;
                        }
                        scene.text(
                            col_x,
                            cy,
                            line,
                            theme.color(mode, "ink"),
                            prose.size,
                            prose.line_height,
                            false,
                            FontWeight::Regular,
                            false,
                            Some(col_w),
                        );
                        cy += prose.line_height;
                    }
                    // Per-target delivery receipts (never collapsed into a single status; never has Stop)
                    if !post.deliveries.is_empty() && cy + 22.0 < bottom {
                        cy += 4.0;
                        let mut dx = col_x;
                        let max_x = col_x + col_w;
                        for del in &post.deliveries {
                            let target_lbl = team.recipient_label(&del.to);
                            let status_lbl = format_status_label(&del.status);
                            let chip_txt = match del.reason.as_deref().filter(|r| !r.is_empty()) {
                                Some(reason) => format!("{target_lbl}: {status_lbl} · {reason}"),
                                None => format!("{target_lbl}: {status_lbl}"),
                            };
                            let cw = (measurer.measure_width(&chip_txt, xs.size, false) + 14.0)
                                .min(col_w);
                            if dx + cw > max_x && dx > col_x {
                                dx = col_x;
                                cy += 22.0;
                                if cy + 20.0 >= bottom {
                                    break;
                                }
                            }
                            let pill = Rect::new(dx, cy, cw, 18.0);
                            let tone = match del.status.as_str() {
                                "delivered" | "picked_up" => "ok",
                                "refused" => "err",
                                _ => "warn",
                            };
                            let pr = geom.capsule(pill.h);
                            scene.fill_rect(pill, theme.color(mode, "well"), pr);
                            scene.stroke_rect(pill, theme.color(mode, "sep"), 1.0, pr, false);
                            scene.text(
                                pill.x + 7.0,
                                pill.y + (pill.h - xs.line_height) * 0.5,
                                chip_txt,
                                theme.color(mode, tone),
                                xs.size,
                                xs.line_height,
                                false,
                                FontWeight::Medium,
                                false,
                                Some((pill.w - 10.0).max(16.0)),
                            );
                            dx += cw + 6.0;
                        }
                        cy += 22.0;
                    }
                    cy += 16.0;
                }
                TeamMainEntry::Run { member, status, .. } => {
                    rendered_any = true;
                    let row = Rect::new(col_x, cy, col_w, 28.0);
                    scene.fill_rect(row, theme.color(mode, "well"), geom.radius_block);
                    scene.icon(
                        IconId::Warning,
                        Rect::new(row.x + 8.0, row.y + 7.0, 14.0, 14.0),
                        theme.color(mode, "warn"),
                        1.5,
                    );
                    let notice = format!(
                        "{} · run {}",
                        team.member_name(member),
                        format_status_label(status)
                    );
                    scene.text(
                        row.x + 28.0,
                        row.y + (row.h - xs.line_height) * 0.5,
                        notice,
                        theme.color(mode, "ink-2"),
                        xs.size,
                        xs.line_height,
                        false,
                        FontWeight::Medium,
                        false,
                        Some((row.w - 36.0).max(40.0)),
                    );
                    cy += 36.0 + u;
                }
            }
        }

        if !rendered_any {
            scene.text(
                col_x,
                cy,
                "No team posts yet.",
                theme.color(mode, "ink-3"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(col_w),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_sidebar(
        team: &TeamState,
        bounds: Rect,
        theme: &ThemeTokenStore,
        mode: ThemeMode,
        measurer: &dyn TextMeasurer,
        scene: &mut SceneBuilder,
    ) {
        let geom = theme.geometry();
        let u = geom.space_unit;
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);

        let left = bounds.x + 3.0 * u;
        let width = (bounds.w - 6.0 * u).max(120.0);
        let mut cy = bounds.y + 3.0 * u;

        // Three-tab bar: Members / Activity / Changes
        let tabs = [
            ("Members", "members", TeamSidebarTab::Members),
            ("Activity", "activity", TeamSidebarTab::Activity),
            ("Changes", "changes", TeamSidebarTab::Changes),
        ];
        let mut tx = left;
        for (lbl, payload, tab) in tabs {
            let active = team.active_tab == tab;
            let tw = (measurer.measure_width(lbl, xs.size, false) + 16.0).max(54.0);
            let pill = Rect::new(tx, cy, tw, 24.0);
            let r = geom.capsule(pill.h);
            if active {
                scene.fill_rect(pill, theme.color(mode, "bubble"), r);
            }
            let lw = measurer.measure_width(lbl, xs.size, false);
            scene.text(
                pill.x + ((pill.w - lw) * 0.5).max(4.0),
                pill.y + (pill.h - xs.line_height) * 0.5,
                lbl,
                theme.color(mode, if active { "accent-ink" } else { "ink-3" }),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(pill.w - 4.0),
            );
            scene.push_hit(HitRegion {
                id: format!("team:tab:{payload}"),
                rect: pill,
                cursor: CursorKind::Pointer,
                action: "team:tab".to_owned(),
                payload: payload.to_owned(),
            });
            tx += tw + 6.0;
        }
        cy += 34.0;
        let bottom = bounds.y + bounds.h - 12.0;

        match team.active_tab {
            TeamSidebarTab::Members => {
                for m in &team.snapshot.members {
                    if cy + 44.0 > bottom {
                        break;
                    }
                    let wait_chain = format_wait_chain(team, &m.session);
                    let has_bar = m.context_used.is_some();
                    let row_h = 34.0
                        + if has_bar { 14.0 } else { 0.0 }
                        + if wait_chain.is_some() { 16.0 } else { 0.0 };
                    let row = Rect::new(left, cy, width, row_h);
                    scene.fill_rect(row, theme.color(mode, "well"), geom.radius_block);
                    scene.push_hit(HitRegion {
                        id: format!("team:member:{}", m.session),
                        rect: row,
                        cursor: CursorKind::Pointer,
                        action: "team:open_member".to_owned(),
                        payload: m.session.clone(),
                    });

                    // Line 1: name + Lead pill + status + optional per-member Stop (active local runs only)
                    let can_stop_member =
                        m.run.as_ref().is_some_and(TeamState::is_active_local_run);
                    let status_str = m
                        .run
                        .as_ref()
                        .map(|r| r.status.as_str())
                        .unwrap_or(m.status.as_str());
                    let (st_lbl, st_tok) = match status_str {
                        "running" => ("Running", "accent"),
                        "parked" => ("Waiting", "warn"),
                        "stopping" => ("Stopping", "warn"),
                        "exited" => ("Exited", "ink-3"),
                        _ => ("Active", "ok"),
                    };
                    let mut right_edge = row.x + row.w - 8.0;
                    if can_stop_member {
                        let stop_w = 40.0;
                        let stop_rect = Rect::new(right_edge - stop_w, row.y + 6.0, stop_w, 18.0);
                        let sr = geom.capsule(stop_rect.h);
                        scene.fill_rect(stop_rect, theme.color(mode, "paper"), sr);
                        scene.stroke_rect(stop_rect, theme.color(mode, "sep"), 1.0, sr, false);
                        let slw = measurer.measure_width("Stop", xs.size, false);
                        scene.text(
                            stop_rect.x + ((stop_rect.w - slw) * 0.5).max(4.0),
                            stop_rect.y + (stop_rect.h - xs.line_height) * 0.5,
                            "Stop",
                            theme.color(mode, "err"),
                            xs.size,
                            xs.line_height,
                            false,
                            FontWeight::Medium,
                            false,
                            Some(stop_rect.w - 4.0),
                        );
                        scene.push_hit(HitRegion {
                            id: format!("team:stop_member:{}", m.session),
                            rect: stop_rect,
                            cursor: CursorKind::Pointer,
                            action: "team:stop_member".to_owned(),
                            payload: m.session.clone(),
                        });
                        right_edge = stop_rect.x - 6.0;
                    }
                    let st_w = measurer.measure_width(st_lbl, xs.size, false);
                    scene.text(
                        right_edge - st_w,
                        row.y + 8.0,
                        st_lbl,
                        theme.color(mode, st_tok),
                        xs.size,
                        xs.line_height,
                        false,
                        FontWeight::Medium,
                        false,
                        Some(st_w + 4.0),
                    );
                    let lead_reserve = if m.lead { 46.0 } else { 8.0 };
                    let name_max_w = (right_edge - st_w - (row.x + 10.0) - lead_reserve).max(40.0);
                    let name_w = measurer
                        .measure_width(&m.name, sm.size, false)
                        .min(name_max_w);
                    scene.text(
                        row.x + 10.0,
                        row.y + 7.0,
                        m.name.clone(),
                        theme.color(mode, "ink"),
                        sm.size,
                        sm.line_height,
                        false,
                        FontWeight::Semibold,
                        false,
                        Some(name_max_w),
                    );
                    if m.lead {
                        let lx = row.x + 10.0 + name_w + 6.0;
                        if lx + 34.0 < right_edge - st_w - 4.0 {
                            let badge = Rect::new(lx, row.y + 7.0, 34.0, 16.0);
                            scene.fill_rect(
                                badge,
                                theme.color(mode, "bubble"),
                                geom.capsule(badge.h),
                            );
                            scene.text(
                                badge.x + 5.0,
                                badge.y + (badge.h - xs.line_height) * 0.5,
                                "Lead",
                                theme.color(mode, "accent-ink"),
                                xs.size,
                                xs.line_height,
                                false,
                                FontWeight::Medium,
                                false,
                                Some(26.0),
                            );
                        }
                    }

                    let mut iy = row.y + 28.0;
                    // Short linear context bar (never a ring)
                    if let Some(used) = m.context_used {
                        if let Some(win) = m.context_window.filter(|&w| w > 0) {
                            let bar_w = (row.w - 92.0).clamp(40.0, 120.0);
                            let track = Rect::new(row.x + 10.0, iy + 4.0, bar_w, 4.0);
                            scene.fill_rect(track, theme.color(mode, "sep"), 2.0);
                            let frac = (used as f32 / win as f32).clamp(0.0, 1.0);
                            let fw = (track.w * frac).max(if used > 0 { 2.0 } else { 0.0 });
                            let past = m.context_effective.is_some_and(|e| used >= e);
                            scene.fill_rect(
                                Rect::new(track.x, track.y, fw.min(track.w), track.h),
                                theme.color(mode, if past { "warn" } else { "accent" }),
                                2.0,
                            );
                            if let Some(eff) = m.context_effective {
                                let tf = (eff as f32 / win as f32).clamp(0.0, 1.0);
                                let tx = track.x + (track.w * tf).round();
                                scene.line(
                                    tx,
                                    track.y - 2.0,
                                    tx,
                                    track.y + track.h + 2.0,
                                    theme.color(mode, "ink-2"),
                                    1.5,
                                );
                            }
                            let label = format!("{} / {}", format_tokens(used), format_tokens(win));
                            scene.text(
                                track.x + track.w + 8.0,
                                iy,
                                label,
                                theme.color(mode, "ink-3"),
                                xs.size,
                                xs.line_height,
                                true,
                                FontWeight::Regular,
                                false,
                                Some((row.x + row.w - track.x - track.w - 16.0).max(24.0)),
                            );
                        } else {
                            scene.text(
                                row.x + 10.0,
                                iy,
                                format!("{} tok", format_tokens(used)),
                                theme.color(mode, "ink-3"),
                                xs.size,
                                xs.line_height,
                                true,
                                FontWeight::Regular,
                                false,
                                Some(row.w - 20.0),
                            );
                        }
                        iy += 14.0;
                    }

                    if let Some(chain) = wait_chain {
                        scene.text(
                            row.x + 10.0,
                            iy,
                            truncate_middle(&chain, 40),
                            theme.color(mode, "warn"),
                            xs.size,
                            xs.line_height,
                            false,
                            FontWeight::Medium,
                            false,
                            Some(row.w - 20.0),
                        );
                    }
                    cy += row_h + 8.0;
                }
            }
            TeamSidebarTab::Activity => {
                if team.snapshot.activity.is_empty() && team.live_events.is_empty() {
                    scene.text(
                        left,
                        cy,
                        "No activity yet.",
                        theme.color(mode, "ink-3"),
                        sm.size,
                        sm.line_height,
                        false,
                        FontWeight::Regular,
                        false,
                        Some(width),
                    );
                } else {
                    for post in team.snapshot.activity.iter().rev() {
                        if cy + 44.0 > bottom {
                            break;
                        }
                        let from = post
                            .from
                            .as_deref()
                            .map(|s| team.member_name(s))
                            .unwrap_or("User");
                        let is_handoff =
                            post.kind.as_deref() == Some("handoff") || post.to.trim() == "handoff";
                        let route = if is_handoff {
                            format!("Handoff · {from}")
                        } else {
                            format!("{from} → {}", post.to)
                        };
                        let row = Rect::new(left, cy, width, 44.0);
                        scene.fill_rect(row, theme.color(mode, "well"), geom.radius_block);
                        scene.text(
                            row.x + 10.0,
                            row.y + 6.0,
                            route,
                            theme.color(mode, if is_handoff { "accent" } else { "ink-3" }),
                            xs.size,
                            xs.line_height,
                            false,
                            FontWeight::Medium,
                            false,
                            Some(row.w - 20.0),
                        );
                        scene.text(
                            row.x + 10.0,
                            row.y + 22.0,
                            truncate_middle(&post.body, 44),
                            theme.color(mode, "ink"),
                            sm.size,
                            sm.line_height,
                            false,
                            FontWeight::Regular,
                            false,
                            Some(row.w - 20.0),
                        );
                        cy += 50.0;
                    }
                    for ev in team.live_events.iter().rev() {
                        if cy + 24.0 > bottom {
                            break;
                        }
                        scene.text(
                            left + 4.0,
                            cy,
                            format!("#{} · {}", ev.seq, format_status_label(&ev.kind)),
                            theme.color(mode, "ink-3"),
                            xs.size,
                            xs.line_height,
                            true,
                            FontWeight::Regular,
                            false,
                            Some(width - 8.0),
                        );
                        cy += 20.0;
                    }
                }
            }
            TeamSidebarTab::Changes => {
                // Member patch selector pills so any member's workspace diff can be inspected.
                if !team.snapshot.members.is_empty() && cy + 28.0 <= bottom {
                    let mut px = left;
                    let max_x = left + width;
                    for m in &team.snapshot.members {
                        let active =
                            team.selected_patch_member.as_deref() == Some(m.session.as_str());
                        let lbl = format!("Patch: {}", m.name);
                        let pw = (measurer.measure_width(&lbl, xs.size, false) + 14.0).min(width);
                        if px + pw > max_x && px > left {
                            px = left;
                            cy += 24.0;
                            if cy + 24.0 > bottom {
                                break;
                            }
                        }
                        let pill = Rect::new(px, cy, pw, 20.0);
                        let pr = geom.capsule(pill.h);
                        scene.fill_rect(
                            pill,
                            theme.color(mode, if active { "bubble" } else { "well" }),
                            pr,
                        );
                        scene.stroke_rect(pill, theme.color(mode, "sep"), 1.0, pr, false);
                        scene.text(
                            pill.x + 7.0,
                            pill.y + (pill.h - xs.line_height) * 0.5,
                            lbl,
                            theme.color(mode, if active { "accent-ink" } else { "ink-2" }),
                            xs.size,
                            xs.line_height,
                            false,
                            FontWeight::Medium,
                            false,
                            Some((pill.w - 10.0).max(16.0)),
                        );
                        scene.push_hit(HitRegion {
                            id: format!("team:load_patch:{}", m.session),
                            rect: pill,
                            cursor: CursorKind::Pointer,
                            action: "team:load_patch".to_owned(),
                            payload: m.session.clone(),
                        });
                        px += pw + 6.0;
                    }
                    cy += 28.0;
                }

                if team.snapshot.changes.is_empty() {
                    if team.selected_patch_member.is_none() {
                        scene.text(
                            left,
                            cy,
                            "No workspace changes.",
                            theme.color(mode, "ink-3"),
                            sm.size,
                            sm.line_height,
                            false,
                            FontWeight::Regular,
                            false,
                            Some(width),
                        );
                        cy += sm.line_height + 8.0;
                    }
                } else {
                    for ch in &team.snapshot.changes {
                        if cy + 28.0 > bottom {
                            break;
                        }
                        let row = Rect::new(left, cy, width, 26.0);
                        scene.fill_rect(row, theme.color(mode, "well"), geom.radius_block);
                        let member_uid = ch.session.as_deref().or_else(|| {
                            ch.member.as_deref().and_then(|name| {
                                team.snapshot
                                    .members
                                    .iter()
                                    .find(|m| m.session == name || m.name == name)
                                    .map(|m| m.session.as_str())
                            })
                        });
                        if let Some(uid) = member_uid {
                            scene.push_hit(HitRegion {
                                id: format!("team:change_patch:{uid}:{}", ch.path),
                                rect: row,
                                cursor: CursorKind::Pointer,
                                action: "team:load_patch".to_owned(),
                                payload: uid.to_owned(),
                            });
                        }
                        let lbl = match ch.member.as_deref() {
                            Some(m) => format!("{} · {}", truncate_middle(&ch.path, 26), m),
                            None => truncate_middle(&ch.path, 34),
                        };
                        scene.text(
                            row.x + 10.0,
                            row.y + (row.h - xs.line_height) * 0.5,
                            lbl,
                            theme.color(mode, "ink"),
                            xs.size,
                            xs.line_height,
                            true,
                            FontWeight::Regular,
                            false,
                            Some(row.w - 20.0),
                        );
                        cy += 32.0;
                    }
                }

                if let Some(member_uid) = &team.selected_patch_member
                    && cy + 48.0 < bottom
                {
                    let patch_h = (bottom - cy).min(240.0);
                    let box_rect = Rect::new(left, cy, width, patch_h);
                    scene.fill_rect(box_rect, theme.color(mode, "well"), geom.radius_block);
                    scene.stroke_rect(
                        box_rect,
                        theme.color(mode, "sep"),
                        1.0,
                        geom.radius_block,
                        false,
                    );
                    let mut py = box_rect.y + 8.0;
                    let hdr = format!("Patch · {}", team.member_name(member_uid));
                    scene.text(
                        box_rect.x + 10.0,
                        py,
                        hdr,
                        theme.color(mode, "ink-2"),
                        xs.size,
                        xs.line_height,
                        false,
                        FontWeight::Semibold,
                        false,
                        Some(box_rect.w - 20.0),
                    );
                    py += xs.line_height + 4.0;
                    if let Some(err) = &team.selected_patch_error {
                        scene.text(
                            box_rect.x + 10.0,
                            py,
                            err.clone(),
                            theme.color(mode, "err"),
                            xs.size,
                            xs.line_height,
                            false,
                            FontWeight::Regular,
                            false,
                            Some(box_rect.w - 20.0),
                        );
                    } else if let Some(patch) = &team.selected_patch_text {
                        if patch.trim().is_empty() {
                            scene.text(
                                box_rect.x + 10.0,
                                py,
                                "No uncommitted changes.",
                                theme.color(mode, "ink-3"),
                                xs.size,
                                xs.line_height,
                                false,
                                FontWeight::Regular,
                                false,
                                Some(box_rect.w - 20.0),
                            );
                        } else {
                            for line in patch.lines() {
                                if py + xs.line_height > box_rect.y + box_rect.h - 6.0 {
                                    break;
                                }
                                let tone = if line.starts_with('+') && !line.starts_with("+++") {
                                    "ok"
                                } else if line.starts_with('-') && !line.starts_with("---") {
                                    "err"
                                } else {
                                    "ink-2"
                                };
                                scene.text(
                                    box_rect.x + 10.0,
                                    py,
                                    line.to_owned(),
                                    theme.color(mode, tone),
                                    xs.size,
                                    xs.line_height,
                                    true,
                                    FontWeight::Regular,
                                    false,
                                    Some(box_rect.w - 20.0),
                                );
                                py += xs.line_height;
                            }
                        }
                    } else {
                        scene.text(
                            box_rect.x + 10.0,
                            py,
                            "Loading patch…",
                            theme.color(mode, "ink-3"),
                            xs.size,
                            xs.line_height,
                            false,
                            FontWeight::Regular,
                            false,
                            Some(box_rect.w - 20.0),
                        );
                    }
                }
            }
        }
    }

    /// Renders the CreateTeam modal dialog with editable brief, preset selector,
    /// and a single-line warning only when `Full` is chosen or project guards are wider.
    pub fn render_create_dialog(
        dialog: &CreateTeamDialogState,
        viewport: Rect,
        theme: &ThemeTokenStore,
        mode: ThemeMode,
        measurer: &dyn TextMeasurer,
        scene: &mut SceneBuilder,
    ) {
        if !dialog.open {
            return;
        }
        let geom = theme.geometry();
        let lg = type_metrics(geom.text_base, TypeStep::Lg);
        let sm = type_metrics(geom.text_base, TypeStep::Sm);
        let xs = type_metrics(geom.text_base, TypeStep::Xs);

        let scrim = match mode {
            ThemeMode::Light => vf_gpui::theme::Color::rgba(0, 0, 0, 96),
            ThemeMode::Dark => vf_gpui::theme::Color::rgba(0, 0, 0, 152),
        };
        scene.fill_rect(viewport, scrim, 0.0);
        scene.push_hit(HitRegion {
            id: "team:create_scrim".to_owned(),
            rect: viewport,
            cursor: CursorKind::Default,
            action: "team:create_cancel".to_owned(),
            payload: String::new(),
        });

        let show_full_warn = dialog.preset == TeamPresetOption::Full;
        let show_guard_warn = !show_full_warn
            && dialog.has_wider_project_guards
            && matches!(
                dialog.preset,
                TeamPresetOption::ReadOnly | TeamPresetOption::WorkspaceWrite
            );
        let has_warn = show_full_warn || show_guard_warn;
        let card_w = (viewport.w - 32.0).clamp(320.0, 480.0);
        let card_h = if has_warn { 346.0 } else { 306.0 };
        let card = Rect::new(
            viewport.x + (viewport.w - card_w) * 0.5,
            viewport.y + ((viewport.h - card_h) * 0.5).max(16.0),
            card_w,
            card_h,
        );
        scene.fill_rect(card, theme.color(mode, "card"), geom.radius_card);
        scene.stroke_rect(card, theme.color(mode, "sep"), 1.0, geom.radius_card, false);
        scene.push_hit(HitRegion {
            id: "team:create_card".to_owned(),
            rect: card,
            cursor: CursorKind::Default,
            action: "dialog:noop".to_owned(),
            payload: String::new(),
        });

        let pad = 20.0;
        let inner_w = card.w - 2.0 * pad;
        let mut cy = card.y + pad;

        scene.text(
            card.x + pad,
            cy,
            "Create team",
            theme.color(mode, "ink"),
            lg.size,
            lg.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some(inner_w - 28.0),
        );
        let close_rect = Rect::new(card.x + card.w - pad - 24.0, cy, 24.0, 24.0);
        scene.icon(
            IconId::X,
            close_rect.inset(5.0, 5.0),
            theme.color(mode, "ink-3"),
            1.5,
        );
        scene.push_hit(HitRegion {
            id: "team:create_close".to_owned(),
            rect: close_rect,
            cursor: CursorKind::Pointer,
            action: "team:create_cancel".to_owned(),
            payload: String::new(),
        });
        cy += lg.line_height + 10.0;

        // Task brief input
        scene.text(
            card.x + pad,
            cy,
            "Brief",
            theme.color(mode, "ink-2"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(inner_w),
        );
        cy += xs.line_height + 5.0;

        let brief_box = Rect::new(card.x + pad, cy, inner_w, 36.0);
        scene.fill_rect(brief_box, theme.color(mode, "well"), geom.radius_block);
        scene.stroke_rect(
            brief_box,
            theme.color(mode, "accent"),
            1.0,
            geom.radius_block,
            false,
        );
        let brief_empty = dialog.brief.trim().is_empty();
        let brief_display = if brief_empty {
            "Describe what the team should work on…"
        } else {
            dialog.brief.as_str()
        };
        scene.text(
            brief_box.x + 10.0,
            brief_box.y + (brief_box.h - sm.line_height) * 0.5,
            brief_display,
            theme.color(mode, if brief_empty { "ink-3" } else { "ink" }),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((brief_box.w - 20.0).max(20.0)),
        );
        scene.push_hit(HitRegion {
            id: "team:create_brief_focus".to_owned(),
            rect: brief_box,
            cursor: CursorKind::Text,
            action: "team:create_brief_focus".to_owned(),
            payload: String::new(),
        });
        cy += 44.0;

        // Compact preset row selector (no redundant subtitles)
        scene.text(
            card.x + pad,
            cy,
            "Permission preset",
            theme.color(mode, "ink-2"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(inner_w),
        );
        cy += xs.line_height + 6.0;

        for preset in TeamPresetOption::ALL {
            let selected = dialog.preset == preset;
            let row = Rect::new(card.x + pad, cy, inner_w, 32.0);
            scene.fill_rect(
                row,
                theme.color(mode, if selected { "bubble" } else { "well" }),
                geom.radius_block,
            );
            scene.stroke_rect(
                row,
                theme.color(mode, if selected { "accent" } else { "sep" }),
                1.0,
                geom.radius_block,
                false,
            );
            scene.text(
                row.x + 12.0,
                row.y + (row.h - sm.line_height) * 0.5,
                preset.label(),
                theme.color(mode, if selected { "accent-ink" } else { "ink" }),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(row.w - 24.0),
            );
            scene.push_hit(HitRegion {
                id: format!("team:create_preset:{}", preset.as_str()),
                rect: row,
                cursor: CursorKind::Pointer,
                action: "team:create_preset".to_owned(),
                payload: preset.as_str().to_owned(),
            });
            cy += 38.0;
        }

        if has_warn {
            cy += 4.0;
            let warn_tone = if show_full_warn { "err" } else { "warn" };
            let warn_text = if show_full_warn {
                "Full preset grants unrestricted host and network access."
            } else {
                "Project guards allow wider access than this preset."
            };
            let warn_box = Rect::new(card.x + pad, cy, inner_w, 30.0);
            scene.fill_rect(warn_box, theme.color(mode, "well"), geom.radius_block);
            scene.stroke_rect(
                warn_box,
                theme.color(mode, warn_tone),
                1.0,
                geom.radius_block,
                false,
            );
            scene.icon(
                IconId::Warning,
                Rect::new(warn_box.x + 8.0, warn_box.y + 8.0, 14.0, 14.0),
                theme.color(mode, warn_tone),
                1.5,
            );
            scene.text(
                warn_box.x + 28.0,
                warn_box.y + (warn_box.h - xs.line_height) * 0.5,
                warn_text,
                theme.color(mode, warn_tone),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((warn_box.w - 36.0).max(20.0)),
            );
        }

        // Footer buttons
        let can_submit = !dialog.brief.trim().is_empty() && !dialog.workspace.trim().is_empty();
        let btn_y = card.y + card.h - pad - 30.0;
        let submit_lbl = "Create team";
        let submit_w = (measurer.measure_width(submit_lbl, sm.size, false) + 28.0).max(102.0);
        let submit_rect = Rect::new(card.x + card.w - pad - submit_w, btn_y, submit_w, 30.0);
        let submit_bg = if !can_submit {
            "well"
        } else if show_full_warn {
            "err"
        } else {
            "accent"
        };
        let submit_fg = if can_submit { "on-accent" } else { "ink-3" };
        scene.fill_rect(
            submit_rect,
            theme.color(mode, submit_bg),
            geom.capsule(submit_rect.h),
        );
        let stw = measurer.measure_width(submit_lbl, sm.size, false);
        scene.text(
            submit_rect.x + ((submit_rect.w - stw) * 0.5).max(8.0),
            submit_rect.y + (submit_rect.h - sm.line_height) * 0.5,
            submit_lbl,
            theme.color(mode, submit_fg),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(submit_rect.w - 12.0),
        );
        if can_submit {
            scene.push_hit(HitRegion {
                id: "team:create_submit".to_owned(),
                rect: submit_rect,
                cursor: CursorKind::Pointer,
                action: "team:create_submit".to_owned(),
                payload: String::new(),
            });
        }

        let cancel_lbl = "Cancel";
        let cancel_w = (measurer.measure_width(cancel_lbl, sm.size, false) + 24.0).max(74.0);
        let cancel_rect = Rect::new(submit_rect.x - 8.0 - cancel_w, btn_y, cancel_w, 30.0);
        let cr = geom.capsule(cancel_rect.h);
        scene.fill_rect(cancel_rect, theme.color(mode, "well"), cr);
        scene.stroke_rect(cancel_rect, theme.color(mode, "sep"), 1.0, cr, false);
        let ctw = measurer.measure_width(cancel_lbl, sm.size, false);
        scene.text(
            cancel_rect.x + ((cancel_rect.w - ctw) * 0.5).max(8.0),
            cancel_rect.y + (cancel_rect.h - sm.line_height) * 0.5,
            cancel_lbl,
            theme.color(mode, "ink"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(cancel_rect.w - 12.0),
        );
        scene.push_hit(HitRegion {
            id: "team:create_cancel".to_owned(),
            rect: cancel_rect,
            cursor: CursorKind::Pointer,
            action: "team:create_cancel".to_owned(),
            payload: String::new(),
        });
    }
}
