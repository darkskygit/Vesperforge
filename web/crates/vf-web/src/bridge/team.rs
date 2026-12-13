use crate::app::team::TeamState;
use crate::inspector::{ChangedFileSummary, MemberPeekData};
use crate::stream::BentoAgentCard;

use super::format_ctx_short;

/// Builds Bento agent cards from `TeamState`.
pub fn build_bento_agents(team: &TeamState, peeked_uid: Option<&str>) -> Vec<BentoAgentCard> {
    team.snapshot
        .members
        .iter()
        .map(|m| {
            let running = m.run.as_ref().is_some_and(|r| r.status == "running");
            let needs_approval = team
                .snapshot
                .wait_for
                .iter()
                .any(|w| w.member == m.session && w.kind == "approval");
            let used = m.context_used.unwrap_or(0);
            let win = m.context_window.unwrap_or(1).max(1);
            let eff = m.context_effective.unwrap_or((win * 60) / 100);
            let action_text = if needs_approval {
                "Needs approval".to_owned()
            } else if running {
                "Running".to_owned()
            } else {
                m.status.clone()
            };
            BentoAgentCard {
                session_uid: m.session.clone(),
                name: m.name.clone(),
                is_lead: m.lead,
                running,
                needs_approval,
                action_text,
                action_mono: false,
                context_fraction: (used as f32 / win as f32).clamp(0.0, 1.0),
                handoff_fraction: (eff as f32 / win as f32).clamp(0.1, 0.95),
                tokens_label: format_ctx_short(used),
                added: 0,
                removed: 0,
                selected: peeked_uid == Some(m.session.as_str()),
            }
        })
        .collect()
}

/// Builds `MemberPeekData` for a team member.
pub fn build_member_peek(team: &TeamState, session_uid: &str) -> Option<MemberPeekData> {
    let member = team
        .snapshot
        .members
        .iter()
        .find(|m| m.session == session_uid)?;
    let files: Vec<ChangedFileSummary> = team
        .snapshot
        .changes
        .iter()
        .filter(|c| c.session.as_deref() == Some(session_uid))
        .map(|c| ChangedFileSummary {
            path: c.path.clone(),
            status_char: 'M',
            added: 0,
            removed: 0,
            preview_lines: Vec::new(),
        })
        .collect();
    Some(MemberPeekData {
        name: member.name.clone(),
        badge: "copy".to_owned(),
        session_uid: member.session.clone(),
        read_summary: None,
        read_elapsed: None,
        diff_card: None,
        bash_cmd: None,
        bash_running: member.run.as_ref().is_some_and(|r| r.status == "running"),
        bash_elapsed: None,
        bash_tail: Vec::new(),
        patch_added: 0,
        patch_removed: 0,
        files,
    })
}
