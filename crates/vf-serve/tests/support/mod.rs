//! A scripted text device for daemon tests. It records every call by request tag (the first
//! prompt token) and charges each call to a virtual clock, so scheduling is deterministic.
//! Lane `t` emits `t * 1000 + n` as its n-th output token whatever runs beside it.

#![allow(dead_code)]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use vesperforge::{
    precision::{Plan, PrecisionMode},
    text::{CohortPrefill, CopyStep, MtpStep, TextError, MTP_VERIFY_ROWS},
    text_engine::{Device, Facts, Opened, Readout, SessionOpen},
};

/// Prompt rows that one prefill step adds to a lane.
pub const CHUNK: usize = 100;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Call {
    Open(u32),
    Close(u32),
    Retire(u32),
    /// The retired lanes that the device frees.
    Release(Vec<u32>),
    Prefill(u32),
    Cohort(Vec<u32>),
    Decode(Vec<u32>),
    Sampled(u32),
    Draft(u32),
    Verify(Vec<u32>),
    Capture(u32, bool),
    Evict,
}

/// Where the device thread stops until the test opens the gate.
#[derive(Clone, Copy, Debug)]
pub enum Hold {
    /// Inside the first open.
    Open,
    /// Before running a cohort prefill of `width` lanes.
    BeforeCohort { width: usize },
    /// After lane `tag` has prefilled `rows` prompt rows.
    Rows { tag: u32, rows: usize },
    /// After lane `tag` has produced `tokens` output tokens.
    Tokens { tag: u32, tokens: u64 },
}

#[derive(Default)]
pub struct Gate {
    state: Mutex<(usize, usize)>,
    changed: Condvar,
}

impl Gate {
    /// The device thread waits at the hold.
    pub fn reached(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.0 > state.1
    }

    pub fn open(&self) {
        let mut state = self.state.lock().unwrap();
        state.1 = state.1.saturating_add(1);
        self.changed.notify_all();
    }

    fn wait(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 += 1;
        let target = state.0;
        while state.1 < target {
            state = self.changed.wait(state).unwrap();
        }
    }
}

/// What a test reads back from the device.
#[derive(Clone, Default)]
pub struct Probe {
    pub calls: Arc<Mutex<Vec<Call>>>,
    pub open: Arc<AtomicUsize>,
    pub gate: Arc<Gate>,
    pub evictions: Arc<AtomicUsize>,
    pub context_limits: Arc<Mutex<Vec<(u32, usize)>>>,
    pub restored: Arc<Mutex<Vec<(u32, bool)>>>,
}

impl Probe {
    pub fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    pub fn open_lanes(&self) -> usize {
        self.open.load(Ordering::Relaxed)
    }

    /// Lanes that each batched decode tick advanced, in order.
    pub fn verify_widths(&self) -> Vec<usize> {
        self.calls()
            .iter()
            .filter_map(|call| match call {
                Call::Verify(tags) => Some(tags.len()),
                _ => None,
            })
            .collect()
    }

    pub fn cohort_widths(&self) -> Vec<usize> {
        self.calls()
            .iter()
            .filter_map(|call| match call {
                Call::Cohort(tags) => Some(tags.len()),
                _ => None,
            })
            .collect()
    }
}

struct Lane {
    tag: u32,
    prompt: usize,
    cursor: usize,
    mode: PrecisionMode,
    plan: Plan,
    mtp: bool,
    produced: u64,
    context: usize,
    capture: bool,
    exported: Option<usize>,
    cohort: Option<u64>,
}

/// Deferred cohort state as the DeepSeek device keeps it. A cohort keeps its width,
/// continues only when the same lanes run together again, and lives until every lane
/// takes its state back. Replaying a cohort for one lane drains it, and its other lanes
/// take their state back before their next cohort.
#[derive(Default)]
struct Cohorts {
    next: u64,
    widths: BTreeMap<u64, usize>,
    drained: BTreeSet<u64>,
}

impl Lane {
    fn token(&mut self) -> u32 {
        assert!(self.prompt + self.produced as usize <= self.context);
        self.produced += 1;
        self.tag * 1000 + self.produced as u32
    }

    fn chunk(&mut self) -> Option<u32> {
        self.cursor = (self.cursor + CHUNK).min(self.prompt);
        (self.cursor == self.prompt).then(|| self.token())
    }
}

pub struct Mock {
    lanes: Vec<Option<Lane>>,
    probe: Probe,
    holds: VecDeque<Hold>,
    /// Lanes with this tag report non-finite logits in every batched decode.
    fail: Option<u32>,
    /// Resident bytes freed once on the first `evict()` call.
    evict_bytes: u64,
    streamed_bytes: u64,
    forward_eviction: bool,
    evicted_on_forward: u64,
    cohorts: Option<Cohorts>,
    /// Lanes that ended and whose state the device keeps (freed at once when unset).
    retired: Option<Vec<u32>>,
    on_release: Option<Box<dyn FnMut() + Send>>,
    clock: Duration,
}

impl Mock {
    pub fn new() -> (Self, Probe) {
        Self::with(None, None)
    }

    pub fn with(hold: Option<Hold>, fail: Option<u32>) -> (Self, Probe) {
        Self::with_evict(hold, fail, 0)
    }

    pub fn with_evict(hold: Option<Hold>, fail: Option<u32>, evict_bytes: u64) -> (Self, Probe) {
        let probe = Probe::default();
        let mut holds = VecDeque::new();
        if let Some(hold) = hold {
            holds.push_back(hold);
        }
        let mock = Self {
            lanes: Vec::new(), probe: probe.clone(), holds, fail, evict_bytes, clock: Duration::ZERO,
            streamed_bytes: 0, forward_eviction: false, evicted_on_forward: 0, cohorts: None,
            retired: None, on_release: None,
        };
        (mock, probe)
    }

    #[allow(dead_code)]
    pub fn then_hold(&mut self, hold: Hold) {
        self.holds.push_back(hold);
    }

    /// Keep deferred state in multi-lane prefill cohorts until the lanes flush them.
    #[allow(dead_code)]
    pub fn defer_cohorts(&mut self) {
        self.cohorts = Some(Cohorts::default());
    }

    /// Keep the state of lanes that ended until the engine frees it.
    #[allow(dead_code)]
    pub fn keep_retired(&mut self) {
        self.retired = Some(Vec::new());
    }

    #[allow(dead_code)]
    pub fn on_release(&mut self, hook: impl FnMut() + Send + 'static) {
        self.on_release = Some(Box::new(hook));
    }

    #[allow(dead_code)]
    pub fn stream_at_load(&mut self, bytes: u64) {
        self.streamed_bytes = bytes;
    }

    #[allow(dead_code)]
    pub fn evict_on_prefill(&mut self) {
        self.forward_eviction = true;
    }

    fn lane(&mut self, slot: usize) -> &mut Lane {
        self.lanes[slot].as_mut().expect("open mock lane")
    }

    fn tag(&self, slot: usize) -> u32 {
        self.lanes[slot].as_ref().expect("open mock lane").tag
    }

    fn record(&self, call: Call) {
        self.probe.calls.lock().unwrap().push(call);
    }

    fn charge(&mut self, millis: u64) {
        self.clock += Duration::from_millis(millis);
    }

    /// Replay the lane's cohort and give the lane its state back.
    fn flush(&mut self, slot: usize) {
        if let Some(id) = self.lane(slot).cohort.take()
            && let Some(cohorts) = &mut self.cohorts
        {
            cohorts.drained.insert(id);
        }
    }

    /// Run one shared chunk of `slots` and return each lane's seed.
    fn cohort_chunk(&mut self, slots: &[usize]) -> Vec<Option<u32>> {
        let Some(cohorts) = &self.cohorts else {
            return slots.iter().map(|&slot| self.lane(slot).chunk()).collect();
        };
        let drained = cohorts.drained.clone();
        for &slot in slots {
            let lane = self.lane(slot);
            if lane.cohort.is_some_and(|id| drained.contains(&id)) {
                lane.cohort = None;
            }
        }
        let first = self.lane(slots[0]).cohort;
        let width = first.map(|id| self.cohorts.as_ref().unwrap().widths[&id]);
        let keep = slots.iter().all(|&slot| self.lanes[slot].as_ref().unwrap().cohort == first)
            && width.is_none_or(|width| width == slots.len());
        if !keep {
            for &slot in slots {
                self.flush(slot);
            }
        }
        let seeds: Vec<Option<u32>> = slots.iter().map(|&slot| self.lane(slot).chunk()).collect();
        if seeds.iter().any(Option::is_some) {
            for &slot in slots {
                self.flush(slot);
            }
        } else if keep && first.is_none() {
            let cohorts = self.cohorts.as_mut().unwrap();
            cohorts.next += 1;
            let id = cohorts.next;
            cohorts.widths.insert(id, slots.len());
            for &slot in slots {
                self.lane(slot).cohort = Some(id);
            }
        }
        seeds
    }

    /// Stop at the hold once its condition holds.
    fn check(&mut self, slot: usize) {
        let lane = self.lanes[slot].as_ref().expect("open mock lane");
        let reached = match self.holds.front().copied() {
            Some(Hold::Rows { tag, rows }) => lane.tag == tag && lane.cursor >= rows,
            Some(Hold::Tokens { tag, tokens }) => lane.tag == tag && lane.produced >= tokens,
            _ => false,
        };
        if reached {
            self.holds.pop_front();
            self.probe.gate.wait();
        }
    }
}

impl Device for Mock {
    fn defers_prefill(&self) -> bool {
        false
    }
    fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
        if matches!(self.holds.front(), Some(Hold::Open)) {
            self.holds.pop_front();
            self.probe.gate.wait();
        }
        let tag = open.prompt[0];
        let has_restored = open.snapshots.as_ref().is_some_and(|snapshots| snapshots.restored.is_some());
        self.probe.restored.lock().unwrap().push((tag, has_restored));
        self.record(Call::Open(tag));
        if let Some(context) = open.context {
            self.probe.context_limits.lock().unwrap().push((tag, context));
        }
        self.probe.open.fetch_add(1, Ordering::Relaxed);
        if slot >= self.lanes.len() {
            self.lanes.resize_with(slot + 1, || None);
        }
        self.lanes[slot] = Some(Lane {
            tag,
            prompt: open.prompt.len(),
            cursor: 0,
            mode: open.mode,
            plan: open.plan,
            mtp: open.mtp,
            produced: 0,
            context: open.context.unwrap_or(1 << 20),
            capture: open.snapshots.is_some(),
            exported: None,
            cohort: None,
        });
        Ok(Opened::default())
    }

    fn close(&mut self, slot: usize) {
        self.record(Call::Close(self.tag(slot)));
        self.probe.open.fetch_sub(1, Ordering::Relaxed);
        self.lanes[slot] = None;
    }

    fn retire(&mut self, slot: usize) -> bool {
        let tag = self.tag(slot);
        let Some(retired) = &mut self.retired else {
            self.close(slot);
            return false;
        };
        retired.push(tag);
        self.record(Call::Retire(tag));
        self.lanes[slot] = None;
        true
    }

    fn retired_due(&self, _: &[usize]) -> Option<&'static str> {
        None
    }

    fn release_retired(&mut self, _: &'static str) {
        if let Some(hook) = &mut self.on_release {
            hook();
        }
        let tags = self.retired.as_mut().map(std::mem::take).unwrap_or_default();
        self.probe.open.fetch_sub(tags.len(), Ordering::Relaxed);
        self.record(Call::Release(tags));
    }

    fn set_context_limit(&mut self, slot: usize, context_len: usize) -> Result<(), TextError> {
        let lane = self.lane(slot);
        assert!(context_len > lane.context);
        lane.context = context_len;
        let tag = lane.tag;
        self.probe.context_limits.lock().unwrap().push((tag, context_len));
        Ok(())
    }

    fn facts(&self, slot: usize) -> Facts {
        let lane = self.lanes[slot].as_ref().expect("open mock lane");
        Facts {
            plan: lane.plan,
            plain_plan: lane.plan,
            guard_nax_width: false,
            mode: lane.mode,
            context_left: lane.context - lane.prompt - lane.produced as usize,
            prefill_remaining: lane.prompt.saturating_sub(lane.cursor),
            mtp_ready: lane.mtp && lane.cursor == lane.prompt, dflash2_ready: false,
            copy_ready: false,
            capture_due: lane.capture
                && lane.cursor == CHUNK
                && lane.cursor < lane.prompt
                && lane.exported != Some(lane.cursor),
            prefill_cohort: lane.cohort,
            has_media: false,
        }
        }

    fn prefill(&mut self, slot: usize, _: &Readout) -> Result<Option<u32>, TextError> {
        self.record(Call::Prefill(self.tag(slot)));
        self.charge(50);
        self.flush(slot);
        let token = self.lane(slot).chunk();
        if self.forward_eviction {
            self.evicted_on_forward = std::mem::take(&mut self.evict_bytes);
            self.forward_eviction = false;
        }
        self.check(slot);
        Ok(token)
    }

    fn prefill_cohort(&mut self, slots: &[usize], _readouts: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
        if matches!(self.holds.front(), Some(Hold::BeforeCohort { width }) if *width == slots.len()) {
            self.holds.pop_front();
            self.probe.gate.wait();
        }
        self.record(Call::Cohort(slots.iter().map(|&slot| self.tag(slot)).collect()));
        self.charge(50);
        let outcomes = self
            .cohort_chunk(slots)
            .into_iter()
            .map(|seed| Ok(CohortPrefill { chunks: vec![CHUNK], seed }))
            .collect();
        for &slot in slots {
            self.check(slot);
        }
        outcomes
    }

    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
        self.record(Call::Decode(lanes.iter().map(|&(slot, _)| self.tag(slot)).collect()));
        self.charge(10);
        let fail = self.fail;
        let outcomes = lanes
            .iter()
            .map(|&(slot, _)| {
                let lane = self.lane(slot);
                if Some(lane.tag) == fail {
                    Err(TextError::from("non-finite logits"))
                } else {
                    Ok(lane.token())
                }
            })
            .collect();
        for &(slot, _) in lanes {
            if self.lanes[slot].is_some() {
                self.check(slot);
            }
        }
        outcomes
    }

    fn decode_one(&mut self, slot: usize, _: u32, _: &Readout) -> Result<u32, TextError> {
        self.record(Call::Sampled(self.tag(slot)));
        self.charge(10);
        let token = self.lane(slot).token();
        self.check(slot);
        Ok(token)
    }

    fn mtp_draft(&mut self, slot: usize, _: u32) -> Result<u32, TextError> {
        self.record(Call::Draft(self.tag(slot)));
        self.charge(2);
        Ok(0)
    }

    fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
        self.record(Call::Verify(lanes.iter().map(|&(slot, _, _, _)| self.tag(slot)).collect()));
        self.charge(12);
        let outcomes = lanes
            .iter()
            .map(|&(slot, _, _, _)| {
                let lane = self.lane(slot);
                let mut tokens = [0; MTP_VERIFY_ROWS];
                tokens[0] = lane.token();
                tokens[1] = lane.token();
                Ok(MtpStep { tokens, count: 2, draft: 0 })
            })
            .collect();
        for &(slot, _, _, _) in lanes {
            self.check(slot);
        }
        outcomes
    }

    fn mtp_verify_constrained(
        &mut self,
        _: usize,
        _: u32,
        _: u32,
        _: usize,
        _: &mut vesperforge::grammar::Constraint,
    ) -> Result<MtpStep, TextError> {
        Err(TextError::from("mock device does not support constrained MTP"))
    }

    fn dflash2_verify_constrained(
        &mut self,
        _: usize,
        _: u32,
        _: usize,
        _: &Readout,
        _: &mut vesperforge::grammar::Constraint,
    ) -> Result<vesperforge::text::DFlash2Step, TextError> {
        Err(TextError::from("mock device does not support constrained DFlash2"))
    }

    fn copy_step(&mut self, slot: usize, _: u32, _: usize) -> Result<CopyStep, TextError> {
        let mut tokens = [0; 8];
        tokens[0] = self.lane(slot).token();
        self.check(slot);
        Ok(CopyStep { tokens, count: 1 })
    }

    fn capture(&mut self, slot: usize, ragged: bool) -> Result<Option<[u8; 32]>, TextError> {
        self.record(Call::Capture(self.tag(slot), ragged));
        self.flush(slot);
        let lane = self.lane(slot);
        lane.exported = Some(lane.cursor);
        Ok(Some([lane.tag as u8; 32]))
    }

    fn streamed_table_bytes(&self) -> u64 {
        self.streamed_bytes
    }

    fn take_evicted_table_bytes(&mut self) -> u64 {
        std::mem::take(&mut self.evicted_on_forward)
    }

    fn evict(&mut self) -> u64 {
        self.record(Call::Evict);
        self.probe.evictions.fetch_add(1, Ordering::Relaxed);
        std::mem::take(&mut self.evict_bytes)
    }

    fn now(&self) -> Duration {
        self.clock
    }
}
