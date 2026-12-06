//! A scripted text device for daemon tests. It records every call by request tag (the first
//! prompt token) and charges each call to a virtual clock, so scheduling is deterministic.
//! Lane `t` emits `t * 1000 + n` as its n-th output token whatever runs beside it.

#![allow(dead_code)]

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use vesperforge::{
    precision::{Plan, PrecisionMode},
    text::{CohortPrefill, MtpStep, TextError, MTP_VERIFY_ROWS},
    text_engine::{Device, Facts, Opened, Readout, SessionOpen},
};

/// Prompt rows that one prefill step adds to a lane.
pub const CHUNK: usize = 100;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Call {
    Open(u32),
    Close(u32),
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
    /// After lane `tag` has prefilled `rows` prompt rows.
    Rows { tag: u32, rows: usize },
    /// After lane `tag` has produced `tokens` output tokens.
    Tokens { tag: u32, tokens: u64 },
}

#[derive(Default)]
pub struct Gate {
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl Gate {
    /// The device thread waits at the hold.
    pub fn reached(&self) -> bool {
        self.state.lock().unwrap().0
    }

    pub fn open(&self) {
        self.state.lock().unwrap().1 = true;
        self.changed.notify_all();
    }

    fn wait(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 = true;
        while !state.1 {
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
    hold: Option<Hold>,
    /// Lanes with this tag report non-finite logits in every batched decode.
    fail: Option<u32>,
    /// Resident bytes freed once on the first `evict()` call.
    evict_bytes: u64,
    streamed_bytes: u64,
    forward_eviction: bool,
    evicted_on_forward: u64,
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
        let mock = Self {
            lanes: Vec::new(), probe: probe.clone(), hold, fail, evict_bytes, clock: Duration::ZERO,
            streamed_bytes: 0, forward_eviction: false, evicted_on_forward: 0,
        };
        (mock, probe)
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

    /// Stop at the hold once its condition holds.
    fn check(&mut self, slot: usize) {
        let lane = self.lanes[slot].as_ref().expect("open mock lane");
        let reached = match self.hold {
            Some(Hold::Rows { tag, rows }) => lane.tag == tag && lane.cursor >= rows,
            Some(Hold::Tokens { tag, tokens }) => lane.tag == tag && lane.produced >= tokens,
            _ => false,
        };
        if reached {
            self.hold = None;
            self.probe.gate.wait();
        }
    }
}

impl Device for Mock {
    fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
        if matches!(self.hold, Some(Hold::Open)) {
            self.hold = None;
            self.probe.gate.wait();
        }
        let tag = open.prompt[0];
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
        });
        Ok(Opened::default())
    }

    fn close(&mut self, slot: usize) {
        self.record(Call::Close(self.tag(slot)));
        self.probe.open.fetch_sub(1, Ordering::Relaxed);
        self.lanes[slot] = None;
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
            mode: lane.mode,
            context_left: lane.context - lane.prompt - lane.produced as usize,
            mtp_ready: lane.mtp && lane.cursor == lane.prompt,
            capture_due: lane.capture
                && lane.cursor == CHUNK
                && lane.cursor < lane.prompt
                && lane.exported != Some(lane.cursor),
        }
    }

    fn prefill(&mut self, slot: usize, _: &Readout) -> Result<Option<u32>, TextError> {
        self.record(Call::Prefill(self.tag(slot)));
        self.charge(50);
        let token = self.lane(slot).chunk();
        if self.forward_eviction {
            self.evicted_on_forward = std::mem::take(&mut self.evict_bytes);
            self.forward_eviction = false;
        }
        self.check(slot);
        Ok(token)
    }

    fn prefill_cohort(&mut self, slots: &[usize]) -> Vec<Result<CohortPrefill, TextError>> {
        self.record(Call::Cohort(slots.iter().map(|&slot| self.tag(slot)).collect()));
        self.charge(50);
        let outcomes = slots
            .iter()
            .map(|&slot| Ok(CohortPrefill { chunks: vec![CHUNK], seed: self.lane(slot).chunk() }))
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

    fn capture(&mut self, slot: usize, ragged: bool) -> Option<[u8; 32]> {
        self.record(Call::Capture(self.tag(slot), ragged));
        let lane = self.lane(slot);
        lane.exported = Some(lane.cursor);
        Some([lane.tag as u8; 32])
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
