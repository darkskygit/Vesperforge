use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, IconId, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

/// Active right-sidebar tab in the team view.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamSidebarTab {
    #[default]
    Members,
    Activity,
    Changes,
}

#[cfg(any(test, feature = "visual-fixture"))]
pub use vf_harness_proto::team::TeamMemberView;
use vf_harness_proto::team::TeamPostView;
pub use vf_harness_proto::team::{
    TeamEvent, TeamFeedEntry as TeamMainEntry, TeamMemberRun, TeamSnapshot,
};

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
        let event = match &ev {
            TeamEvent::MemberActivity(pulse) => {
                if !self.snapshot.archived && let Some(member) = self
                    .snapshot
                    .members
                    .iter_mut()
                    .find(|member| member.session == pulse.subject.session_uid && member.status == "active")
                {
                    member.activity = pulse.subject.activity.clone();
                    member.diff_stats = pulse.subject.diff_stats;
                }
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
            && let Ok(post) = serde_json::from_value::<TeamPostView>(raw.clone())
        {
            let is_main = is_published_main_post(&post);
            if let Some(reply_to) = post.reply_to {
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
            && let Ok(entry) = serde_json::from_value::<TeamMainEntry>(raw.clone())
            && !self.snapshot.main.contains(&entry)
        {
            self.snapshot.main.push(entry);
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
        needs_refresh |= matches!(event.kind.as_str(), "picked_up" | "run_closed" | "wait");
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

/// Team modal dialog renderer.
pub struct TeamView;

impl TeamView {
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
            let hover_id = format!("team:create_preset:{}", preset.as_str());
            scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.radius_block });
            scene.push_hit(HitRegion {
                id: hover_id,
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
            "accent-fill"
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
            let hover_id = "team:create_submit".to_owned();
            scene.set_hit_hover(&hover_id, HitHoverStyle::Solid { radius: geom.capsule(submit_rect.h) });
            scene.push_hit(HitRegion {
                id: hover_id,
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
        let hover_id = "team:create_cancel".to_owned();
        scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(cancel_rect.h) });
        scene.push_hit(HitRegion {
            id: hover_id,
            rect: cancel_rect,
            cursor: CursorKind::Pointer,
            action: "team:create_cancel".to_owned(),
            payload: String::new(),
        });
    }
}
