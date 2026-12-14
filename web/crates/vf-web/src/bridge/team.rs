use crate::app::team::TeamState;
use crate::inspector::{ChangedFileSummary, MemberPeekData};
use crate::stream::BentoAgentCard;

use super::format_ctx_short;

/// Builds Bento agent cards from `TeamState` in fixed order (Lead first, then join order).
pub fn build_bento_agents(team: &TeamState, peeked_uid: Option<&str>) -> Vec<BentoAgentCard> {
    let mut cards: Vec<(bool, usize, BentoAgentCard)> = team
        .snapshot
        .members
        .iter()
        .enumerate()
        .map(|(idx, m)| {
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
            (
                !m.lead,
                idx,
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
                    added: usize::try_from(m.diff_stats.added).unwrap_or(usize::MAX),
                    removed: usize::try_from(m.diff_stats.removed).unwrap_or(usize::MAX),
                    selected: peeked_uid == Some(m.session.as_str()),
                },
            )
        })
        .collect();
    cards.sort_by_key(|(not_lead, idx, _)| (*not_lead, *idx));
    cards.into_iter().map(|(_, _, card)| card).collect()
}

/// Builds `MemberPeekData` for a team member, preferring on-demand fetched `branches/main` + `diff`.
pub fn build_member_peek(team: &TeamState, session_uid: &str) -> Option<MemberPeekData> {
    let member = team
        .snapshot
        .members
        .iter()
        .find(|m| m.session == session_uid)?;
    let running = member.run.as_ref().is_some_and(|r| r.status == "running");
    let cached = team.peek_cache.get(session_uid);

    let files: Vec<ChangedFileSummary> = if let Some(cache) = cached {
        cache.files.clone()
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
    let (patch_added, patch_removed) = if cached.is_some() {
        (
            files.iter().map(|f| f.added).sum(),
            files.iter().map(|f| f.removed).sum(),
        )
    } else {
        (
            usize::try_from(member.diff_stats.added).unwrap_or(usize::MAX),
            usize::try_from(member.diff_stats.removed).unwrap_or(usize::MAX),
        )
    };

    Some(MemberPeekData {
        name: member.name.clone(),
        badge: member.status.clone(),
        session_uid: member.session.clone(),
        read_summary: None,
        read_elapsed: None,
        diff_card: None,
        bash_cmd: cached.and_then(|c| c.bash_cmd.clone()),
        bash_running: cached.map_or(running, |c| c.bash_running),
        bash_elapsed: cached.and_then(|c| c.bash_elapsed.clone()),
        bash_tail: cached.map_or_else(Vec::new, |c| c.bash_tail.clone()),
        patch_added,
        patch_removed,
        files,
    })
}
