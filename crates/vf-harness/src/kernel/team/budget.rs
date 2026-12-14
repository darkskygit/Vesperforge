//! What a team may spend together: how many members work at once, how many tokens the team uses
//! in all, and its share of the model streams when the host bounds them.
//!
//! A member holds a lane of its team only while it works: during a model step and while one of
//! its tools runs. It gives the lane back while it waits for the write lease, for a post or after
//! a cancel. When the host bounds the streams, model steps of team runs take one, and free streams
//! pass from team to team in turn, so no team starves another. The tokens a team spent come from
//! the generations its members recorded, so a restart keeps them. Only the tokens a running step
//! holds before its usage is known live in memory.

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use rusqlite::{Connection, OptionalExtension};
use serde::Deserialize;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

use super::super::{KernelError, SessionKernel, lock};

/// The limits a team sets in `team.budget`. A missing limit does not bound the team.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Limits {
    /// Members that work at the same time.
    #[serde(default)]
    pub concurrency: Option<usize>,
    /// Tokens the team may spend in all.
    #[serde(default)]
    pub tokens: Option<u64>,
    /// Runs that posts of members may start since a person last wrote to the team.
    #[serde(default)]
    pub wakes: Option<u64>,
}

impl Limits {
    pub(crate) fn parse(budget: &str) -> Result<Self, String> {
        let invalid = |err: serde_json::Error| format!("invalid team budget: {err}");
        let fields: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(budget).map_err(invalid)?;
        let limits: Self =
            serde_json::from_value(serde_json::Value::Object(fields)).map_err(invalid)?;
        if limits.concurrency == Some(0) {
            return Err("a team needs at least one lane".to_owned());
        }
        Ok(limits)
    }
}

/// Counts a run that a post of a member starts, in the transaction that opens the run. Returns the
/// limit instead when the team used its wakes, and counts nothing then. The count is a column of
/// the team, so a restart keeps it.
pub(in crate::kernel) fn charge_wake(
    tx: &rusqlite::Transaction<'_>,
    team: i64,
) -> Result<Result<(), u64>, KernelError> {
    let (budget, wakes): (String, i64) = tx.query_row(
        "SELECT budget, wakes FROM team WHERE id = ?1",
        [team],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    let limits = Limits::parse(&budget).map_err(KernelError::Invalid)?;
    if let Some(limit) = limits.wakes
        && wakes.max(0) as u64 >= limit
    {
        return Ok(Err(limit));
    }
    tx.execute("UPDATE team SET wakes = wakes + 1 WHERE id = ?1", [team])?;
    Ok(Ok(()))
}

/// Whether the team used every wake its limit allows. A post of a model from another team is
/// refused then, so the sender learns it at once instead of the post waiting.
pub(in crate::kernel) fn wakes_used(
    tx: &rusqlite::Transaction<'_>,
    team: i64,
) -> Result<bool, KernelError> {
    let (budget, wakes): (String, i64) = tx.query_row(
        "SELECT budget, wakes FROM team WHERE id = ?1",
        [team],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    let limits = Limits::parse(&budget).map_err(KernelError::Invalid)?;
    Ok(limits
        .wakes
        .is_some_and(|limit| wakes.max(0) as u64 >= limit))
}

/// A person wrote to the team, so its members may wake each other again.
pub(in crate::kernel) fn reset_wakes(
    tx: &rusqlite::Transaction<'_>,
    team: i64,
) -> Result<(), KernelError> {
    tx.execute("UPDATE team SET wakes = 0 WHERE id = ?1", [team])?;
    Ok(())
}

/// Tokens a model step holds until its usage is known.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Reservation {
    pub tokens: u64,
}

/// What a settled step gives back and what it spent.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Settlement {
    pub released: u64,
    pub spent: u64,
}

/// Holds `estimate` tokens for a step when the team has room for them. `spent` is what the team
/// used and `held` what its running steps hold. A step always holds at least one token, so a team
/// that spent its budget starts no step.
pub(crate) fn reserve(
    limits: &Limits,
    spent: u64,
    held: u64,
    estimate: u64,
) -> Option<Reservation> {
    let tokens = estimate.max(1);
    let fits = limits
        .tokens
        .is_none_or(|limit| spent.saturating_add(held).saturating_add(tokens) <= limit);
    fits.then_some(Reservation { tokens })
}

/// Every token a call used counts toward the team budget, cached ones included.
pub(crate) fn spent_tokens(usage: &crate::kernel::model::Usage) -> u64 {
    [
        usage.input,
        usage.output,
        usage.cache_read,
        usage.cache_write,
    ]
    .into_iter()
    .flatten()
    .fold(0, u64::saturating_add)
}

/// Settles a step that used `used` tokens: it gives back what it held, and what it spent becomes
/// part of the team's record.
pub(crate) fn settle(reservation: Reservation, used: u64) -> Settlement {
    Settlement {
        released: reservation.tokens,
        spent: used,
    }
}

#[derive(Default)]
struct TeamState {
    lanes: Option<(usize, Arc<Semaphore>)>,
    held: u64,
}

/// The budgets of the teams this process drives.
pub(crate) struct Teams {
    teams: Mutex<HashMap<i64, TeamState>>,
    streams: Option<Arc<Streams>>,
}

impl Teams {
    /// `streams` bounds the model steps of team runs that run at once. `None` leaves them to the
    /// model backend, which serves concurrent streams in one batch.
    pub(crate) fn new(streams: Option<NonZeroUsize>) -> Self {
        Self {
            teams: Mutex::new(HashMap::new()),
            streams: streams.map(|streams| {
                Arc::new(Streams {
                    state: Mutex::new(StreamState {
                        free: streams.get(),
                        turns: VecDeque::new(),
                        waiting: HashMap::new(),
                    }),
                    #[cfg(test)]
                    queued: tokio::sync::watch::Sender::new(0),
                })
            }),
        }
    }

    /// Waits for a stream for a model step of `team`. Without a bound it returns at once.
    pub(crate) async fn stream_turn(&self, team: i64) -> Option<StreamPermit> {
        match &self.streams {
            Some(streams) => Some(streams.acquire(team).await),
            None => None,
        }
    }

    /// Takes a stream for a request that would rather not run than wait: only when one is free
    /// and no step waits for one. Without a bound it always succeeds.
    pub(crate) fn try_stream_turn(&self) -> Option<StreamPermit> {
        match &self.streams {
            Some(streams) => streams.try_acquire(),
            None => Some(StreamPermit { streams: None }),
        }
    }

    /// The number of steps that wait for a stream, so a test can wait until a request queued.
    #[cfg(test)]
    pub(crate) fn queued_streams(&self) -> tokio::sync::watch::Receiver<usize> {
        self.streams
            .as_ref()
            .expect("a bounded stream")
            .queued
            .subscribe()
    }

    fn lanes(&self, team: i64, lanes: usize) -> Arc<Semaphore> {
        let mut teams = lock(&self.teams);
        let state = teams.entry(team).or_default();
        match &state.lanes {
            Some((count, semaphore)) if *count == lanes => semaphore.clone(),
            // A changed budget applies to the lanes taken from now on.
            _ => {
                let semaphore = Arc::new(Semaphore::new(lanes));
                state.lanes = Some((lanes, semaphore.clone()));
                semaphore
            }
        }
    }
}

/// Model steps of team runs that run at once, when the host bounds them. The free streams pass
/// from team to team in turn, and within a team from its longest waiting step on, so no team
/// starves another.
struct Streams {
    state: Mutex<StreamState>,
    #[cfg(test)]
    queued: tokio::sync::watch::Sender<usize>,
}

struct StreamState {
    free: usize,
    /// Teams with waiting steps, in the order they get the next stream.
    turns: VecDeque<i64>,
    waiting: HashMap<i64, VecDeque<oneshot::Sender<StreamPermit>>>,
}

/// One stream for one model step. Dropping it hands the stream on.
pub(crate) struct StreamPermit {
    streams: Option<Arc<Streams>>,
}

impl Drop for StreamPermit {
    fn drop(&mut self) {
        let Some(streams) = self.streams.take() else {
            return;
        };
        loop {
            let next = {
                let mut state = lock(&streams.state);
                let next = state.turns.pop_front().and_then(|team| {
                    let queue = state.waiting.get_mut(&team)?;
                    let waiter = queue.pop_front();
                    if queue.is_empty() {
                        state.waiting.remove(&team);
                    } else {
                        state.turns.push_back(team);
                    }
                    waiter
                });
                #[cfg(test)]
                streams.count_queued(&state);
                if next.is_none() && state.turns.is_empty() {
                    state.free += 1;
                    return;
                }
                next
            };
            let Some(waiter) = next else { continue };
            match waiter.send(StreamPermit {
                streams: Some(streams.clone()),
            }) {
                Ok(()) => return,
                // The step stopped waiting. The stream goes on to the next one.
                Err(mut permit) => {
                    permit.streams = None;
                }
            }
        }
    }
}

impl Streams {
    #[cfg(test)]
    fn count_queued(&self, state: &StreamState) {
        self.queued
            .send_replace(state.waiting.values().map(VecDeque::len).sum());
    }

    fn try_acquire(self: &Arc<Self>) -> Option<StreamPermit> {
        let mut state = lock(&self.state);
        (state.free > 0 && state.turns.is_empty()).then(|| {
            state.free -= 1;
            StreamPermit {
                streams: Some(self.clone()),
            }
        })
    }

    async fn acquire(self: &Arc<Self>, team: i64) -> StreamPermit {
        let waiting = {
            let mut state = lock(&self.state);
            if state.free > 0 {
                state.free -= 1;
                None
            } else {
                let (tx, rx) = oneshot::channel();
                if !state.waiting.contains_key(&team) {
                    state.turns.push_back(team);
                }
                state.waiting.entry(team).or_default().push_back(tx);
                #[cfg(test)]
                self.count_queued(&state);
                Some(rx)
            }
        };
        match waiting {
            None => StreamPermit {
                streams: Some(self.clone()),
            },
            Some(rx) => rx
                .await
                .expect("a released stream reaches each waiter it removes"),
        }
    }
}

/// The lane a run of a team member works in. Its model step and its running tools share it, and
/// the run holds it only while one of them works.
pub(crate) struct RunLane {
    team: i64,
    lanes: Option<usize>,
    /// Pieces at work and the lane they hold.
    work: Mutex<(usize, Option<OwnedSemaphorePermit>)>,
    /// Keeps a second piece from taking a second lane while the first one waits for it.
    entering: tokio::sync::Mutex<()>,
}

/// One piece of work in the lane. The lane goes back when the last piece ends.
pub(crate) struct LaneUse<'a> {
    lane: &'a RunLane,
}

impl Drop for LaneUse<'_> {
    fn drop(&mut self) {
        let mut work = lock(&self.lane.work);
        work.0 -= 1;
        if work.0 == 0 {
            work.1 = None;
        }
    }
}

impl RunLane {
    /// Starts a piece of work. The first piece waits for a free lane of the team.
    pub(crate) async fn enter(&self, teams: &Teams) -> LaneUse<'_> {
        let _entering = self.entering.lock().await;
        let free = {
            let mut work = lock(&self.work);
            if work.0 > 0 || self.lanes.is_none() {
                work.0 += 1;
                true
            } else {
                false
            }
        };
        if !free && let Some(lanes) = self.lanes {
            let permit = teams
                .lanes(self.team, lanes)
                .acquire_owned()
                .await
                .expect("team lanes are never closed");
            let mut work = lock(&self.work);
            work.0 += 1;
            work.1 = Some(permit);
        }
        LaneUse { lane: self }
    }
}

/// What a team run reads of its team when a step starts.
pub(crate) struct TeamBudget {
    pub team: i64,
    pub limits: Limits,
    pub spent: u64,
}

fn team_budget(conn: &Connection, session: i64) -> Result<Option<TeamBudget>, KernelError> {
    let row: Option<(i64, String)> = conn
        .query_row(
            "SELECT t.id, t.budget FROM member m JOIN team t ON t.id = m.team_id
             WHERE m.session_id = ?1",
            [session],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let Some((team, budget)) = row else {
        return Ok(None);
    };
    let limits = Limits::parse(&budget).map_err(KernelError::Invalid)?;
    let spent: i64 = conn.query_row(
        "SELECT COALESCE(SUM(COALESCE(g.tokens_in, 0) + COALESCE(g.tokens_out, 0)
             + COALESCE(g.cache_read, 0) + COALESCE(g.cache_write, 0)), 0)
         FROM generation g JOIN member m ON m.session_id = g.session_id WHERE m.team_id = ?1",
        [team],
        |row| row.get(0),
    )?;
    Ok(Some(TeamBudget {
        team,
        limits,
        spent: spent.max(0) as u64,
    }))
}

/// Tokens a step holds. Dropping it unsettled, after a failure or a cancel, gives them back.
pub(crate) struct TokenHold<'a> {
    teams: &'a Teams,
    team: i64,
    reservation: Option<Reservation>,
}

impl TokenHold<'_> {
    /// Settles the step with the tokens it used, and returns them as the estimate of the next.
    pub(crate) fn settle(mut self, used: u64) -> u64 {
        let reservation = self.reservation.take().expect("a hold settles once");
        let settlement = settle(reservation, used);
        self.release(settlement.released);
        settlement.spent
    }

    fn release(&self, tokens: u64) {
        if let Some(state) = lock(&self.teams.teams).get_mut(&self.team) {
            state.held = state.held.saturating_sub(tokens);
        }
    }
}

impl Drop for TokenHold<'_> {
    fn drop(&mut self) {
        if let Some(reservation) = self.reservation.take() {
            self.release(reservation.tokens);
        }
    }
}

impl SessionKernel {
    /// The team of a member session with its limits and spent tokens, or `None` outside a team.
    pub(in crate::kernel) fn team_budget(
        &self,
        session: i64,
    ) -> Result<Option<TeamBudget>, KernelError> {
        self.with_db(|conn| team_budget(conn, session))
    }

    /// The lane of a run in `budget`'s team.
    pub(in crate::kernel) fn run_lane(budget: &TeamBudget) -> RunLane {
        RunLane {
            team: budget.team,
            lanes: budget.limits.concurrency,
            work: Mutex::new((0, None)),
            entering: tokio::sync::Mutex::new(()),
        }
    }

    pub(in crate::kernel) fn teams(&self) -> &Teams {
        &self.inner.teams
    }

    /// Holds the tokens of the next model step of a team run, or fails when the team spent its
    /// budget. `estimate` is what the run's step before used.
    pub(in crate::kernel) fn hold_tokens(
        &self,
        budget: &TeamBudget,
        estimate: u64,
    ) -> Result<TokenHold<'_>, KernelError> {
        let teams = &self.inner.teams;
        let mut states = lock(&teams.teams);
        let state = states.entry(budget.team).or_default();
        let reservation = reserve(&budget.limits, budget.spent, state.held, estimate).ok_or(
            KernelError::Rejected {
                code: "team_budget",
                message: "the team spent its token budget",
            },
        )?;
        state.held = state.held.saturating_add(reservation.tokens);
        Ok(TokenHold {
            teams,
            team: budget.team,
            reservation: Some(reservation),
        })
    }
}
