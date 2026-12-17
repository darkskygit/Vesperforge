//! Live member pulses. Subscribers coalesce updates independently of the replayable journal.

use std::collections::HashMap;
use std::sync::Mutex;

use vf_harness_proto::team::{
    TeamActivityKind, TeamDiffStats, TeamMemberActivity, TeamMemberActivityUpdate,
};
use vf_harness_proto::session::SpeedTotals;
use vf_harness_proto::tree::SessionAddr;

use crate::kernel::driver::RunStart;
use crate::kernel::{SessionKernel, TeamSignal, db, lock, tree};

#[derive(Clone)]
struct Pulse {
    run: i64,
    update: TeamMemberActivityUpdate,
}

#[derive(Default)]
pub(in crate::kernel) struct Pulses {
    states: Mutex<HashMap<i64, HashMap<String, Pulse>>>,
}

impl Pulses {
    pub(super) fn team(&self, team: i64) -> Vec<TeamMemberActivityUpdate> {
        lock(&self.states)
            .get(&team)
            .into_iter()
            .flat_map(|members| members.values())
            .map(|pulse| pulse.update.clone())
            .collect()
    }

    fn set(
        &self,
        team: i64,
        uid: &str,
        name: &str,
        run: i64,
        activity: Option<(TeamActivityKind, &str)>,
        stats: Option<TeamDiffStats>,
        speed: Option<SpeedTotals>,
    ) -> Option<TeamMemberActivityUpdate> {
        let mut states = lock(&self.states);
        let pulse = states
            .entry(team)
            .or_default()
            .entry(uid.to_owned())
            .or_insert_with(|| Pulse {
                run,
                update: TeamMemberActivityUpdate {
                    session_uid: uid.to_owned(),
                    member: name.to_owned(),
                    activity: None,
                    diff_stats: TeamDiffStats::default(),
                    speed: None,
                },
            });
        if pulse.run > run {
            return None;
        }
        pulse.run = run;
        let previous = pulse.update.clone();
        let summary = activity.map(|(kind, text)| {
            (
                kind,
                text.lines()
                    .next()
                    .unwrap_or_default()
                    .chars()
                    .take(120)
                    .collect::<String>(),
            )
        });
        if pulse.update.activity.as_ref().map(|a| (a.kind, &a.summary))
            != summary.as_ref().map(|(kind, text)| (*kind, text))
        {
            pulse.update.activity = summary.map(|(kind, summary)| TeamMemberActivity {
                kind,
                summary,
                started_ms: db::now_ms(),
            });
        }
        if let Some(stats) = stats {
            pulse.update.diff_stats = stats;
        }
        pulse.update.speed = speed;
        (previous != pulse.update).then(|| pulse.update.clone())
    }
}

impl SessionKernel {
    pub(in crate::kernel) fn member_activity(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        activity: Option<(TeamActivityKind, &str)>,
        stats: Option<TeamDiffStats>,
    ) {
        if addr.branch != "main" {
            return;
        }
        if let Ok(Some((team, name, speed))) = self.with_db(|conn| {
            use rusqlite::OptionalExtension as _;
            let member = conn.query_row(
                "SELECT m.team_id, CASE WHEN t.lead_session_id = s.id THEN 'lead' ELSE s.title END
                 FROM member m JOIN team t ON t.id = m.team_id JOIN session s ON s.id = m.session_id
                 WHERE m.session_id = ?1",
                [start.session_id], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
            ).optional()?;
            let Some((team, name)) = member else { return Ok(None) };
            Ok(Some((team, name, tree::session_speed(conn, start.session_id)?)))
        }) {
            if let Some(update) = self.inner.team_pulses.set(team, &addr.session, &name, start.run_id, activity, stats, speed) {
                self.inner.bus.teams.send(&team, || TeamSignal::Pulse(update));
            }
        }
    }

    pub(in crate::kernel) async fn member_write_stats(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
    ) -> Option<TeamDiffStats> {
        if addr.branch != "main" || !self.is_member(start.session_id).unwrap_or(false) {
            return None;
        }
        let (kernel, uid, session) = (self.clone(), addr.session.clone(), start.session_id);
        tokio::task::spawn_blocking(move || {
            if let Some(diff) = kernel.member_copy_diff(&uid).ok().flatten() {
                return Some(super::copies::diff_stats(&diff));
            }
            kernel
                .with_db(|conn| super::feed::recorded_stats(conn, session))
                .ok()
        })
        .await
        .ok()
        .flatten()
    }

    pub(in crate::kernel) fn member_idle(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        stats: Option<TeamDiffStats>,
    ) {
        let wait = self.with_db(|conn| {
            Ok(conn.query_row(
                "SELECT status = 'active' AND wait_for IS NOT NULL FROM member WHERE session_id = ?1",
                [start.session_id], |row| row.get::<_, bool>(0),
            )?)
        }).unwrap_or(false);
        self.member_activity(
            addr,
            start,
            wait.then_some((TeamActivityKind::Waiting, "Waiting for a reply")),
            stats,
        );
    }
}
