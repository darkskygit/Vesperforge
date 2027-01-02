use crate::app::team::TeamState;
use crate::inspector::{ChangedFileSummary, MemberPeekData};
use vf_harness_proto::team::{
    TeamActivityKind, TeamDiffStats, TeamFeedEntry, TeamMemberRun, TeamMemberView, TeamPatchState,
};

use super::format_ctx_short;

fn is_timed_run(run: &TeamMemberRun) -> bool {
    run.id > 0 && matches!(run.status.as_str(), "running" | "parked" | "stopping")
}

pub(crate) fn member_has_live_run(member: &TeamMemberView) -> bool {
    member.run.as_ref().is_some_and(is_timed_run)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberShape {
    Idle,
    Asking,
    Failed,
    Running,
    Waiting,
    Retired,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BentoAgentCard {
    pub session_uid: String,
    pub name: String,
    pub is_lead: bool,
    pub running: bool,
    pub shape: MemberShape,
    pub action_text: String,
    pub activity_started_ms: Option<i64>,
    pub has_context_window: bool,
    pub context_fraction: f32,
    pub handoff_fraction: f32,
    pub context_label: String,
    pub diff_stats: TeamDiffStats,
    pub has_copy: bool,
    pub patch_state: TeamPatchState,
    pub selected: bool,
}

pub(crate) fn build_bento_agents(
    team: &TeamState,
    peeked_uid: Option<&str>,
) -> Vec<BentoAgentCard> {
    let mut cards: Vec<_> = team
        .snapshot
        .members
        .iter()
        .filter(|m| m.status != "exited")
        .filter_map(|m| build_agent(team, &m.session, peeked_uid))
        .collect();
    cards.sort_by_key(|card| !card.is_lead);
    cards
}

pub(crate) fn build_agent(
    team: &TeamState,
    uid: &str,
    peeked_uid: Option<&str>,
) -> Option<BentoAgentCard> {
    let m = team
        .snapshot
        .members
        .iter()
        .find(|member| member.session == uid)?;
    let ask = team
        .snapshot
        .main
        .iter()
        .rev()
        .find_map(|entry| match entry {
            TeamFeedEntry::Post(post)
                if team.can_answer(post) && post.from.as_deref() == Some(uid) =>
            {
                Some(post.body.as_str())
            }
            _ => None,
        });
    let wait = team
        .snapshot
        .wait_for
        .iter()
        .find(|wait| wait.member == uid);
    let run = m.run.as_ref();
    let running = run.is_some_and(TeamState::is_active_local_run);
    let failed_error = (!run.is_some_and(is_timed_run))
        .then(|| {
            team.snapshot
                .main
                .iter()
                .rev()
                .find_map(|entry| match entry {
                    TeamFeedEntry::Run {
                        member,
                        status,
                        at_ms,
                        seq,
                        error,
                        ..
                    } if member == uid => {
                        let active_fail = status == "failed"
                            && !team.snapshot.activity.iter().any(|post| {
                                post.from.as_deref() == Some(uid)
                                    && post.kind.as_deref() != Some("system")
                                    && match (post.seq, seq) {
                                        (Some(post), Some(run)) => post > *run,
                                        _ => post.created_ms > *at_ms,
                                    }
                            });
                        Some(active_fail.then(|| {
                            error
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .and_then(|s| s.lines().next())
                                .map(str::trim)
                                .unwrap_or("Failed")
                                .to_owned()
                        }))
                    }
                    TeamFeedEntry::Post(post)
                        if post.from.as_deref() == Some(uid) && post.kind.as_deref() != Some("system") =>
                    {
                        Some(None)
                    }
                    _ => None,
                })
                .flatten()
        })
        .flatten();
    let failed = failed_error.is_some();
    let shape = if ask.is_some() {
        MemberShape::Asking
    } else if failed && m.status != "exited" {
        MemberShape::Failed
    } else if team.member_is_running(m) {
        MemberShape::Running
    } else if wait.is_some() || run.is_some_and(|r| r.status == "parked") {
        MemberShape::Waiting
    } else if m.status == "exited" {
        MemberShape::Retired
    } else {
        MemberShape::Idle
    };
    let activity = m.activity.as_ref().filter(|_| shape == MemberShape::Running);
    let brief = m.brief_summary.as_deref().unwrap_or("");
    let action_text = if let Some(ask) = ask {
        ask.lines().next().unwrap_or("").to_owned()
    } else if shape == MemberShape::Failed {
        failed_error.unwrap_or_else(|| "Failed".to_owned())
    } else if shape == MemberShape::Running {
        match activity {
            Some(step) if step.kind == TeamActivityKind::Tool => step.summary.clone(),
            Some(step) if step.kind == TeamActivityKind::Writing => "Writing".to_owned(),
            _ => "Thinking".to_owned(),
        }
    } else if shape == MemberShape::Waiting {
        wait.and_then(|wait| wait.target.as_deref()).map_or_else(
            || "Waiting".to_owned(),
            |target| format!("Waiting for {}", team.recipient_label(target)),
        )
    } else if let Some(post) = last_post(team, uid)
    {
        super::plain_preview_line(post)
    } else {
        brief.to_owned()
    };
    let used = team.effective_member_context_used(m).unwrap_or(0);
    let window = m.context_window.unwrap_or(0);
    let effective = m
        .context_effective
        .unwrap_or(window.saturating_mul(60) / 100);
    let context = if window > 0 {
        format!("{} of {}", format_ctx_short(used), format_ctx_short(window))
    } else {
        format_ctx_short(used)
    };
    let context_label = format!("Context {context}");
    Some(BentoAgentCard {
        session_uid: m.session.clone(),
        name: team.member_name(uid).to_owned(),
        is_lead: m.lead,
        running,
        shape,
        action_text,
        activity_started_ms: activity.map(|a| a.started_ms),
        has_context_window: window > 0,
        context_fraction: (used as f32 / window.max(1) as f32).clamp(0.0, 1.0),
        handoff_fraction: (effective as f32 / window.max(1) as f32).clamp(0.1, 0.95),
        context_label,
        diff_stats: m.diff_stats,
        has_copy: m.has_copy,
        patch_state: m.patch_state,
        selected: peeked_uid == Some(uid),
    })
}

/// The body of the newest message `uid` sent, to the team or to a person.
fn last_post<'a>(team: &'a TeamState, uid: &str) -> Option<&'a str> {
    let main = team.snapshot.main.iter().filter_map(|entry| match entry {
        TeamFeedEntry::Post(post) => Some(post),
        TeamFeedEntry::Run { .. } => None,
    });
    main.chain(&team.snapshot.activity)
        .filter(|post| post.from.as_deref() == Some(uid) && post.kind.as_deref() != Some("system"))
        .filter(|post| !post.body.trim().is_empty())
        .max_by_key(|post| (post.seq, post.created_ms, post.message))
        .map(|post| post.body.as_str())
}

/// Builds `MemberPeekData` for a team member, with the current activity and the on-demand workspace diff.
pub fn build_member_peek(team: &TeamState, session_uid: &str) -> Option<MemberPeekData> {
    let member = team
        .snapshot
        .members
        .iter()
        .find(|m| m.session == session_uid)?;
    let cached = team.peek_cache.get(session_uid);
    let files: Vec<ChangedFileSummary> = if let Some(cache) = cached {
        cache.clone()
    } else {
        team.snapshot
            .changes
            .iter()
            .filter(|c| c.session.as_deref() == Some(session_uid))
            .map(|c| ChangedFileSummary {
                path: c.path.clone(),
                status_char: match c.kind.as_str() {
                    "added" | "untracked" => 'A',
                    "deleted" => 'D',
                    _ => 'M',
                },
                added: 0,
                removed: 0,
                binary: false,
                truncated: false,
                has_revert: false,
                preview_lines: Vec::new(),
            })
            .collect()
    };
    Some(MemberPeekData {
        running: team.member_is_running(member),
        files,
    })
}

#[cfg(feature = "visual-fixture")]
pub(crate) fn fixture_team_listing(team: &TeamState) -> crate::state::SessionSummary {
    use crate::state::{SessionStatus, SessionSummary, TeamListing};
    let running = team.active_local_stop_targets().len() as u32;
    let status = if team.latest_question().is_some() {
        SessionStatus::AsksYou
    } else if running > 0 {
        SessionStatus::Running
    } else if team
        .snapshot
        .main
        .iter()
        .any(|entry| matches!(entry, TeamFeedEntry::Run { status, .. } if status == "failed"))
    {
        SessionStatus::Failed
    } else {
        SessionStatus::Idle
    };
    let title = team
        .snapshot
        .name
        .clone()
        .or_else(|| {
            team.snapshot.main.iter().find_map(|entry| match entry {
                TeamFeedEntry::Post(post) if post.from.is_none() => {
                    Some(post.body.chars().take(40).collect())
                }
                _ => None,
            })
        })
        .unwrap_or_else(|| "Team".to_owned());
    SessionSummary {
        uid: team.snapshot.lead.clone(),
        workspace: "Release".to_owned(),
        source_workspace: None,
        title,
        archived: team.snapshot.archived,
        meta_rev: 0,
        branch_count: 0,
        preview: String::new(),
        status,
        running_jobs: 0,
        run_started_ms: None,
        updated_ms: 0,
        team: Some(TeamListing {
            id: team.snapshot.team,
            members: team
                .snapshot
                .members
                .iter()
                .filter(|m| m.status != "exited")
                .count() as u64,
            running_members: running,
            last_from: None,
        }),
        isolation: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_harness_proto::team::{TeamEvent, TeamSnapshot};

    #[test]
    fn newer_logical_activity_clears_failure_after_the_clock_rolls_back() {
        let snapshot: TeamSnapshot = serde_json::from_value(serde_json::json!({
            "team":1, "lead":"lead", "last_seq":1,
            "members":[{"session":"worker","name":"Worker","status":"active"}],
            "main":[{"type":"run","member":"worker","run":2,"status":"failed","at_ms":5000,"seq":10}],
            "activity":[{"message":3,"from":"worker","created_ms":6000,"seq":9,"body":"Older activity"}]
        })).unwrap();
        let mut team = TeamState::new(snapshot);
        assert_eq!(build_agent(&team, "worker", None).unwrap().shape, MemberShape::Failed);
        for kind in ["handoff", "post"] {
            let event: TeamEvent = serde_json::from_value(serde_json::json!({
                "seq":team.snapshot.last_seq + 1, "kind":"post",
                "subject":{"post":{"message":4,"from":"worker","created_ms":4000,
                    "seq":11,"body":kind,"kind":kind}}
            })).unwrap();
            team.apply_event(event);
            assert_eq!(build_agent(&team, "worker", None).unwrap().shape, MemberShape::Idle);
            assert_eq!(last_post(&team, "worker"), Some(kind));
            team.snapshot.activity.retain(|post| post.seq != Some(11));
        }
    }

    #[test]
    fn a_system_notice_about_a_failed_member_keeps_its_error_line() {
        let snapshot: TeamSnapshot = serde_json::from_value(serde_json::json!({
            "team":1, "lead":"lead", "last_seq":1,
            "members":[{"session":"worker","name":"Worker","status":"active"}],
            "main":[{"type":"run","member":"worker","run":2,"status":"failed","at_ms":5000,"seq":10,
                "error":"model: HTTP 503: l3_exhausted\nretry later"}],
            "activity":[{"message":4,"from":"worker","to":"lead","created_ms":6000,"seq":11,"kind":"system",
                "body":"[System: member worker ended run (failed: model: HTTP 503) without replying to message #3]"}]
        })).unwrap();
        let team = TeamState::new(snapshot);
        let card = build_agent(&team, "worker", None).unwrap();
        assert_eq!((card.shape, card.action_text.as_str()), (MemberShape::Failed, "model: HTTP 503: l3_exhausted"));
        assert_eq!(last_post(&team, "worker"), None);
    }
}

#[cfg(test)]
mod activity_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn team_cards_show_the_current_phase_and_its_start() {
        for (kind, summary) in [("thinking", "Thinking"), ("writing", "Writing"), ("tool", "*.rs in src")] {
            let team = TeamState::new(serde_json::from_value(json!({
                "team": 1, "lead": "lead", "members": [{
                    "session": "lead", "lead": true, "name": "Lead", "status": "active",
                    "brief_summary": "Review the build",
                    "run": {"id": 9, "epoch": 1, "status": "running"},
                    "activity": {"kind": kind, "summary": summary, "started_ms": 1700}
                }]
            })).unwrap());
            let card = build_agent(&team, "lead", None).unwrap();
            assert_eq!(card.action_text, summary);
            assert_eq!(card.activity_started_ms, Some(1700));
        }
    }
}
