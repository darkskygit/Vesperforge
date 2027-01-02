//! Device-thread scheduler for concurrent text lanes.
//!
//! A [`TextEngine`] owns the lanes of one model and advances them one tick at a time. A tick
//! first exports due snapshots, then runs one decode step or one prefill step. A prefill tick
//! exports every due snapshot, so lanes that reach a boundary together prefill on together. A
//! decode tick exports at most one, which bounds the copy work between two decode steps.
//! Wall-clock deficit round robin picks the step: decode and prefill get equal device time
//! while both have work, and all of it goes to the side that has work when the other has
//! none. Prefill that has run for [`PREFILL_SLICE`] since the last decode step gives the device
//! back even when decode owes it more time. A ready lane therefore waits for that slice and the
//! rest of a running layer or step. A mixed prefill queue gives short prompts priority for a
//! bounded number of steps.
//!
//! A device can stop a prefill step between two layers and hold it. Any step stops when its
//! slice ends while other lanes decode, and when a running request is cancelled. A step of long
//! prompts also stops when other work arrives, unless its long turn follows a burst of short
//! steps. The engine holds at most one stopped step of short prompts and one of long prompts.
//! The next turn of a class finishes its held step before any other step of that class, so every
//! step that runs can stop. A step that nothing waits for runs whole.
//!
//! - Decode takes the ready lanes of one precision plan, up to the model's decode width from a
//!   rotating cursor. Greedy lanes on their MTP timeline verify `2W` rows in one exact trunk pass,
//!   the other greedy lanes decode in one batched step, and sampled or constrained lanes read
//!   one row each through the sampling readout.
//! - Prefill runs up to four `auto` lanes of one prefill plan as one ragged cohort, drawing each
//!   finishing lane's seed token through its own greedy or sampled readout. An `exact` lane, a
//!   media lane and a lone lane run their own chunks on the model's grid, so their state matches a
//!   prefill from zero. On a device that defers cohort work, short and long lanes of a mixed queue
//!   take separate steps. Otherwise a mixed cohort keeps one slot for the next compatible long
//!   lane so short bursts advance alongside long prompts without starvation.
//!
//! The device state of a lane that ends while others decode waits on this thread, so its
//! release stalls no stream. It is freed before any admission, prefill or capture, before a
//! decode step that can grow memory, under memory pressure, once no lane decodes and when the
//! device drops. Such state therefore never overlaps new device state.
//!
//! Release, masks and stalls take effect between ticks and never inside a device call. A
//! failed lane fails alone: devices report each lane's outcome, and a device call that fails
//! as a whole fails only the lanes it carried.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{
    context_store::BlockKey,
    grammar::{Constraint, TokenMask},
    precision::{self, ModelKind, Plan, PrecisionMode, VfHealth},
    protocol::SamplingSpec,
    scheduler::{Rotation, decode_width, MAX_PREFILL_LANES},
    session_cache::{BlockChain, CacheScope, Domain, Restored, SnapshotPlan, shared_prefix_boundary},
    text::{
        CONCURRENT_PREFILL_CHUNK_CAP, CohortOrder, CohortPrefill, CopyStep, DFlash2Step,
        DeepSeekCopyStep, MTP_VERIFY_ROWS, MtpStep, OwnedVisionSpan, PrefillPause, PrefillUntil,
        SNAPSHOT_BLOCK, SavepointId, StreamingWeights, TextError, TextModel, TextSession,
        current_concurrent_prefill_cap, with_concurrent_prefill_cap,
    },
    vision::{DecodedImageInput, ImageEmbedding, VisionEncoder, VisionSpec},
};

/// Lanes that one batched device call takes.
pub const MAX_BATCH: usize = MAX_PREFILL_LANES;

/// At most this many remaining prompt tokens qualify for short prefill priority.
pub const PREFILL_SHORT_TOKENS: usize = 2048;

/// Consecutive mixed prefill steps without progress at the head of the long-lane rotation.
pub const PREFILL_SHORT_BURST_LIMIT: u32 = 3;

/// Device time that prefill takes after a decode step before the lanes that decode run again. A
/// step that the device cannot stop runs to its end first.
pub const PREFILL_SLICE: Duration = Duration::from_millis(100);

/// Symmetric clamp on decode and prefill fairness credit (2 * PREFILL_SLICE = 200 ms).
const BALANCE_CAP: i128 = (2 * PREFILL_SLICE.as_nanos()) as i128;

/// Resolve a lane's precision plan and report an invalid candidate override.
pub fn try_lane_plan(
    kind: ModelKind,
    mode: PrecisionMode,
    context: usize,
    max_width: usize,
) -> Result<Plan, String> {
    precision::try_resolve(mode, kind, context, max_width)
}

/// Whether a session folds its MTP head during prefill for lossless verification
/// in narrow or mixed exact decode groups.
pub fn session_mtp(kind: ModelKind, mtp_loaded: bool, plan: Plan, greedy: bool) -> bool {
    mtp_loaded && plan.for_decode_width(1).allows_mtp(kind) && greedy
}

/// Whether a decode tick can verify MTP pairs under its effective cohort plan.
pub fn lane_mtp(kind: ModelKind, mtp_loaded: bool, effective_plan: Plan, greedy: bool) -> bool {
    mtp_loaded && effective_plan.allows_mtp(kind) && greedy
}

/// Why retired sessions must be freed before the next decode step, or `None` while they can
/// wait. `decoded` tells for each lane that decodes whether it took a decode step before: a
/// first step still allocates. `device` checks cache room and memory.
pub fn retired_due(
    decoded: impl IntoIterator<Item = bool>,
    device: impl FnOnce() -> Option<&'static str>,
) -> Option<&'static str> {
    let mut lanes = 0;
    for decoded in decoded {
        if !decoded {
            return Some("growth");
        }
        lanes += 1;
    }
    if lanes == 0 { Some("idle") } else { device() }
}

/// Sessions of finished lanes whose release waits. They stay on the device thread, because MLX
/// state must not be freed on another one. Dropping the collection frees them.
pub struct Retired<T> {
    sessions: Vec<T>,
    stats: std::collections::BTreeMap<&'static str, (usize, f64)>,
}

impl<T> Default for Retired<T> {
    fn default() -> Self {
        Self { sessions: Vec::new(), stats: std::collections::BTreeMap::new() }
    }
}

impl<T> Retired<T> {
    pub fn push(&mut self, session: T) {
        self.sessions.push(session);
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    pub fn stats(&self) -> &std::collections::BTreeMap<&'static str, (usize, f64)> {
        &self.stats
    }

    /// Free every session now and record the count and wall milliseconds under `reason`.
    pub fn release(&mut self, reason: &'static str) {
        if self.sessions.is_empty() {
            return;
        }
        let (count, start) = (self.sessions.len(), Instant::now());
        self.sessions.clear();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let entry = self.stats.entry(reason).or_insert((0, 0.0));
        entry.0 += count;
        entry.1 += ms;
    }
}
impl<'model> Retired<TextSession<'model>> {
    /// Finish reporting the completed lane and defer freeing its native buffers.
    pub fn retire(&mut self, session: TextSession<'model>) {
        session.finish_generation_profile();
        self.push(session);
    }
}

/// How a lane draws its next token.
#[derive(Clone, Debug)]
pub struct Readout {
    pub spec: SamplingSpec,
    /// Tokens the output grammar allows next.
    pub mask: Option<Arc<TokenMask>>,
}

impl Readout {
    #[cfg(test)]
    fn greedy(&self) -> bool {
        !self.spec.uses_sampled_readout(self.mask.is_some())
    }

    fn mask_words(&self) -> Option<&[u32]> {
        self.mask.as_ref().map(|mask| mask.words.as_slice())
    }
}

/// Where a lane reads and writes prompt snapshots.
pub struct Snapshots {
    pub scope: CacheScope,
    /// Keys of state from chunks that ran alone on the model's grid.
    pub canonical: Domain,
    /// Keys of state that a cohort shaped.
    pub ragged: Domain,
    /// Winning snapshot located by metadata probe; loaded off the device thread after admission.
    pub plan: Option<(SnapshotPlan, bool)>,
    /// A snapshot read ahead of time, and whether it came from the ragged domain.
    pub restored: Option<(Restored, bool)>,
    /// Streamed files of the model whose keys these are.
    pub weights: StreamingWeights,
}

/// Admission-bound QSA live paging policy for a text lane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QsaPagingPolicy {
    /// Decide dynamically at open time based on scope and host memory.
    #[default]
    Auto,
    /// Admission billed this lane for monolithic KV and forbids live QSA paging.
    Disabled,
    /// Admission already billed the lane for live QSA paging with this exact page pool.
    Required { pages: usize },
}

impl Snapshots {
    /// Load the probed winning snapshot from disk. Safe to run on a worker thread after
    /// admission so rejected requests never read snapshot payloads. A changed streamed weight
    /// file is an error, not a miss.
    pub fn load_restored(&mut self) -> Result<(), TextError> {
        self.load_restored_for_policy(QsaPagingPolicy::Auto)
    }

    /// Load the probed winning snapshot while honoring an admission-bound QSA paging policy.
    pub fn load_restored_for_policy(&mut self, policy: QsaPagingPolicy) -> Result<(), TextError> {
        self.weights.verify()?;
        if self.restored.is_none()
            && let Some((plan, from_ragged)) = self.plan.take()
        {
            let restored = match policy {
                QsaPagingPolicy::Auto => self.scope.load(&plan),
                QsaPagingPolicy::Disabled => self.scope.load_resident(&plan),
                QsaPagingPolicy::Required { .. } => self.scope.load_paged(&plan),
            };
            if let Some(restored) = restored {
                self.restored = Some((restored, from_ragged));
            }
        }
        Ok(())
    }
}

/// One decoded, resized image attached to a prompt at token index `offset`.
#[derive(Clone, Debug)]
pub struct MediaAttachment {
    pub input: Arc<DecodedImageInput>,
    pub offset: usize,
    pub first_row: usize,
    pub rows: usize,
}

/// Bounded wait for a suspended prefill snapshot to reach disk durability.
pub const SUSPEND_DURABLE_TIMEOUT: Duration = Duration::from_secs(5);

/// Off-thread Phase 1 preparation task for resuming a suspended lane.
pub type ResumePrepTask = Box<dyn FnOnce() -> Result<Option<Restored>, TextError> + Send>;

/// Off-thread Phase 2 task that waits for disk durability and verifies a queued suspend plan.
pub type SuspendVerifyTask =
    Box<dyn FnOnce(std::sync::Arc<std::sync::atomic::AtomicBool>) -> Result<bool, TextError> + Send>;

/// Device-side state prepared by Phase 1 of an asynchronous slot suspend while Phase 2
/// verifies disk durability off the device thread.
pub struct PreparedSuspendDevice {
    pub state: SuspendedDeviceState,
    pub verify: SuspendVerifyTask,
}

/// Device-side state saved when a paused prefill lane is spilled to disk.
pub struct SuspendedDeviceState {
    pub plan: SnapshotPlan,
    pub prompt: Vec<u32>,
    pub mode: PrecisionMode,
    pub scheduled_plan: Plan,
    pub stop_ids: Vec<u32>,
    pub mtp: bool,
    pub dflash2: bool,
    pub scope: CacheScope,
    pub canonical: Domain,
    pub ragged_domain: Domain,
    pub anchor_at: Option<usize>,
    pub from_ragged: bool,
    pub live_qsa_paging_disabled: bool,
    pub qsa_paging: QsaPagingPolicy,
}

/// Scheduler-side state saved alongside [`SuspendedDeviceState`] while a lane is on disk.
pub struct SuspendedLaneState {
    pub readout: Readout,
    pub constraint: Option<Constraint>,
    pub prompt: u64,
    pub limit: u64,
    pub produced: u64,
    pub prefilled: u64,
    pub draft: Option<u32>,
    pub dflash2_armed: bool,
    pub ragged: bool,
    pub long: bool,
    pub snapshot_restarted: bool,
    pub device: SuspendedDeviceState,
}

/// What a device needs to open a lane.
pub struct SessionOpen {
    pub prompt: Vec<u32>,
    /// Initial cache capacity limit, or `None` for an unbounded allocator.
    pub context: Option<usize>,
    pub stop_ids: Vec<u32>,
    pub mode: PrecisionMode,
    pub plan: Plan,
    /// Start an MTP head timeline.
    pub mtp: bool,
    /// Enable external DFlash2 drafting on this session.
    pub dflash2: bool,
    pub snapshots: Option<Snapshots>,
    /// Optional decoded images to encode on the device host thread and bind into prefill.
    pub media: Vec<MediaAttachment>,
    /// Admission-bound QSA live paging requirement.
    pub qsa_paging: QsaPagingPolicy,
}

/// What opening a lane found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Opened {
    /// Prompt tokens restored from a snapshot instead of prefilled.
    pub cached_tokens: usize,
    /// Anchor key of the restored snapshot.
    pub tip: Option<[u8; 32]>,
    /// The restored snapshot holds state that a cohort shaped.
    pub ragged: bool,
}

/// Pick the snapshot a lane restores: the deeper of its canonical and ragged candidates,
/// canonical on a tie. An `exact` lane reads canonical state only.
pub fn pick_snapshot<T>(
    mode: PrecisionMode,
    canonical: Option<T>,
    ragged: impl FnOnce() -> Option<T>,
    end: impl Fn(&T) -> usize,
) -> Option<(T, bool)> {
    if mode == PrecisionMode::Exact {
        return canonical.map(|snapshot| (snapshot, false));
    }
    match (canonical, ragged()) {
        (Some(canonical), Some(ragged)) if end(&ragged) > end(&canonical) => Some((ragged, true)),
        (Some(canonical), _) => Some((canonical, false)),
        (None, ragged) => ragged.map(|snapshot| (snapshot, true)),
    }
}

/// The state of an open lane that decides which device call it can join.
#[derive(Clone, Copy, Debug)]
pub struct Facts {
    pub plan: Plan,
    /// The precision plan used when this lane runs ordinary (non-DFlash2) decode.
    pub plain_plan: Plan,
    /// Whether the scheduled NAX plan needs a second lane.
    pub guard_nax_width: bool,
    pub mode: PrecisionMode,
    /// Context slots left for decoded tokens.
    pub context_left: usize,
    /// Prompt tokens remaining across snapshot boundaries.
    pub prefill_remaining: usize,
    /// The next decode step can verify an MTP pair.
    pub mtp_ready: bool,
    /// The session has an active external DFlash2 draft timeline.
    pub dflash2_ready: bool,
    /// The next lone greedy decode step can use lossless n-gram copy drafting.
    pub copy_ready: bool,
    /// The prefill sits at a boundary whose snapshot records are not exported yet.
    pub capture_due: bool,
    /// The shared prefill cohort whose deferred device state the lane still holds. The device
    /// frees that state once no open lane reports the id.
    pub prefill_cohort: Option<u64>,
    /// True while the lane carries visual spans and must stay out of shared prefill cohorts.
    pub has_media: bool,
}

/// The device side of a [`TextEngine`]: sessions in numbered slots. Every batched call
/// reports one outcome per lane, in the order of its input.
pub trait Device {
    /// Drain and release model memory before acknowledging eviction.
    fn unload(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError>;
    fn close(&mut self, slot: usize);
    /// Empty the slot of a lane that finished its prefill. Returns true when the device keeps
    /// the state until [`Self::release_retired`].
    fn retire(&mut self, slot: usize) -> bool {
        self.close(slot);
        false
    }
    /// Why retired state must be freed before `slots` decode again, or `None` while it can wait.
    fn retired_due(&self, _slots: &[usize]) -> Option<&'static str> {
        Some("device")
    }
    /// Free all retired state.
    fn release_retired(&mut self, _reason: &'static str) {}
    /// Raise the capacity limit of an open slot after its lease grows.
    fn set_context_limit(&mut self, slot: usize, context_len: usize) -> Result<(), TextError>;
    fn facts(&self, slot: usize) -> Facts;
    /// Maximum width of a decode call on the loaded model.
    fn decode_width(&self) -> usize { MAX_BATCH }
    /// Whether a prefill cohort defers work that a change of its lanes forces the device to replay.
    fn defers_prefill(&self) -> bool;
    /// Whether the device can verify multiple draft pairs in one trunk pass.
    fn batch_mtp(&self) -> bool { true }
    /// Whether the device can run batched copy or DSpark steps across multiple lanes.
    fn batch_copy(&self) -> bool { false }
    fn allows_mtp(&self, plan: Plan) -> bool { plan.for_decode().is_exact() }
    /// Whether the device can verify external DFlash2 drafts under `plan` at `width`.
    fn allows_dflash2(&self, plan: Plan, width: usize) -> bool {
        plan.for_decode().is_exact() && width == 1
    }
    /// Run the next chunk of one lane's own prefill. The last chunk returns the first token.
    fn prefill(&mut self, slot: usize, readout: &Readout) -> Result<Option<u32>, TextError>;
    /// Run one cohort step of two to four lanes with per-lane readouts.
    fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<Result<CohortPrefill, TextError>>;
    /// Run the next prefill step of `slots`: [`Self::prefill`] for one lane, whose outcome lists no
    /// chunks, and [`Self::prefill_cohort`] for more. A device that can stop between two layers
    /// calls `stop` there with the current time. When `stop` returns true, the device holds the
    /// step and returns `None`. The next call must name the same slots, and it runs the rest.
    /// Until then the device runs other slots, whose steps it can hold too. Closing a held slot
    /// drops its step.
    fn prefill_until(
        &mut self, slots: &[usize], readouts: &[Readout], _stop: &mut dyn FnMut(Duration) -> bool,
    ) -> Option<Vec<Result<CohortPrefill, TextError>>> {
        Some(match slots {
            &[slot] => vec![self.prefill(slot, &readouts[0]).map(|seed| CohortPrefill { chunks: Vec::new(), seed })],
            _ => self.prefill_cohort(slots, readouts),
        })
    }
    /// Decode one greedy token for each lane. A lossy lane with non-finite logits replays the step
    /// with the exact plan. A lane that stays non-finite fails.
    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>>;
    /// Decode one token through the lane's sampling readout.
    fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> Result<u32, TextError>;
    /// Decode one token per lane with its own sampling readout.
    fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<Result<u32, TextError>> {
        lanes.iter().map(|(slot, token, readout)| self.decode_one(*slot, *token, readout)).collect()
    }
    /// Draft the token after `token` with the MTP head.
    fn mtp_draft(&mut self, slot: usize, token: u32) -> Result<u32, TextError>;
    /// Draft one speculative token per lane, sharing a single batched pass when supported.
    fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
        lanes.iter().map(|&(slot, token)| self.mtp_draft(slot, token)).collect()
    }
    /// Verify one `(slot, token, draft, max_rows)` pair for each lane in one trunk pass.
    /// `max_rows` counts the tokens the lane can still take within its limit and context.
    fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>>;
    /// Verify one greedy MTP step with lazy `0-ULP` grammar enforcement.
    fn mtp_verify_constrained(
        &mut self,
        slot: usize,
        token: u32,
        draft: u32,
        max_rows: usize,
        constraint: &mut Constraint,
    ) -> Result<MtpStep, TextError>;
    /// Whether this device supports lossless rejection-sampling MTP for sampled decode.
    fn supports_sampled_mtp(&self) -> bool {
        false
    }
    /// Propose a sampled draft token for `slot` at `token` under `readout`.
    fn mtp_draft_sampled(&mut self, _slot: usize, _token: u32, _readout: &Readout) -> Result<u32, TextError> {
        Err(TextError::other("this device does not support sampled MTP drafting".into()))
    }
    /// Verify one sampled `[token, draft]` pair for `slot` with exact rejection sampling.
    fn mtp_verify_sampled(
        &mut self,
        _slot: usize,
        _token: u32,
        _draft: u32,
        _max_rows: usize,
        _readout: &Readout,
        _constraint: Option<&mut Constraint>,
    ) -> Result<MtpStep, TextError> {
        Err(TextError::other("this device does not support sampled MTP verification".into()))
    }
    /// Verify 1 to 4 unconstrained sampled MTP lanes in one trunk pass under `Plan::EXACT`.
    fn mtp_verify_sampled_batch(
        &mut self,
        lanes: &[(usize, u32, u32, usize, Readout)],
    ) -> Vec<Result<MtpStep, TextError>> {
        lanes
            .iter()
            .map(|(slot, token, draft, max_rows, readout)| {
                self.mtp_verify_sampled(*slot, *token, *draft, *max_rows, readout, None)
            })
            .collect()
    }
    /// Propose an external DFlash2 draft block anchored at `token`. Returns whether a draft is armed.
    fn dflash2_propose(&mut self, _slot: usize, _token: u32, _readout: &Readout) -> Result<bool, TextError> {
        Ok(false)
    }
    /// Verify one external DFlash2 step for `slot` at `token` within `max_rows`.
    fn dflash2_verify(
        &mut self,
        _slot: usize,
        _token: u32,
        _max_rows: usize,
        _readout: &Readout,
    ) -> Result<DFlash2Step, TextError> {
        Err(TextError::other("this device does not support DFlash2 verification".into()))
    }
    /// Verify one greedy DFlash2 step with lazy `0-ULP` grammar enforcement.
    fn dflash2_verify_constrained(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
        constraint: &mut Constraint,
    ) -> Result<DFlash2Step, TextError>;
    /// Replay a rejected speculative step at its restored input frontier.
    fn replay_exact(&mut self, _slot: usize, _token: u32) -> Result<u32, TextError> {
        Err(TextError::other("this device does not support exact replay".into()))
    }
    /// Run one lossless single-lane n-gram copy-draft step for a lane reporting `copy_ready`.
    fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> Result<CopyStep, TextError>;
    /// Run one batched copy or DSpark step across multiple greedy lanes.
    fn copy_batch(&mut self, _lanes: &[(usize, u32, usize)]) -> Result<Vec<DeepSeekCopyStep>, TextError> {
        Err(TextError::other("this device does not support batched copy steps".into()))
    }
    /// Whether this device supports lossless sampled copy or DSpark drafting.
    fn supports_sampled_copy(&self) -> bool {
        false
    }
    /// Whether `slot` can run lossless sampled copy or DSpark drafting on the next step.
    fn copy_sampled_ready(&self, _slot: usize) -> bool {
        false
    }
    /// Run one lossless single-lane sampled copy or DSpark step.
    fn copy_step_sampled(
        &mut self,
        _slot: usize,
        _token: u32,
        _max_rows: usize,
        _readout: &Readout,
    ) -> Result<Option<DeepSeekCopyStep>, TextError> {
        Ok(None)
    }
    /// Run one batched sampled copy or DSpark step across two to four lanes.
    fn copy_batch_sampled(
        &mut self,
        _lanes: &[(usize, u32, usize, Readout)],
    ) -> Result<Vec<DeepSeekCopyStep>, TextError> {
        Err(TextError::other("this device does not support batched sampled copy steps".into()))
    }
    /// Discard partial prefill state after a cold read failed.
    fn restart_snapshot_prefill(&mut self, _slot: usize) -> Result<(), TextError> {
        Err(TextError::other("this device cannot restart snapshot prefill".into()))
    }

    /// Whether `slot` is eligible to be spilled to disk at its current prefill boundary.
    fn can_suspend_slot(&self, _slot: usize) -> bool {
        false
    }
    /// Whether this device supports 2-phase asynchronous suspend via [`begin_suspend_slot`](Self::begin_suspend_slot).
    fn supports_async_suspend(&self) -> bool {
        false
    }
    /// Phase 1 of asynchronous suspend: queue the slot's snapshot into the write-behind ring
    /// without closing the slot or blocking on disk durability. Any failure keeps the slot intact.
    fn begin_suspend_slot(
        &mut self,
        _slot: usize,
        _ragged: bool,
        _deadline: std::time::Instant,
    ) -> Result<Option<PreparedSuspendDevice>, TextError> {
        Ok(None)
    }
    /// Phase 3 of asynchronous suspend: close `slot` (never retire) and release device cache
    /// after Phase 2 disk verification succeeds.
    fn finish_suspend_slot(&mut self, slot: usize) {
        self.close(slot);
    }
    /// Abort an in-flight asynchronous suspend after Phase 2 failure, timeout, or cancellation,
    /// keeping `slot` intact.
    fn abort_suspend_slot(&mut self, _slot: usize) {}
    /// Durably capture `slot` to the disk context store, verify it, close the slot and
    /// release device cache. Returns `Ok(None)` leaving the slot untouched if ineligible
    /// or if capture or verification fails.
    fn suspend_slot(
        &mut self,
        _slot: usize,
        _ragged: bool,
        _deadline: std::time::Instant,
    ) -> Result<Option<SuspendedDeviceState>, TextError> {
        Ok(None)
    }
    /// Build an off-thread preparation job for resuming a suspended slot. Returning `None`
    /// keeps resume synchronous on the device thread.
    fn prepare_resume(&self, _state: &SuspendedDeviceState) -> Option<ResumePrepTask> {
        None
    }
    /// Restore a previously suspended slot from its disk snapshot. Non-required lanes fall back
    /// to recomputing the prompt from zero if disk blocks were externally damaged, while
    /// `QsaPagingPolicy::Required` lanes fail closed with an error instead of falling back to
    /// monolithic recomputation without topping up their lease.
    fn resume_slot(
        &mut self,
        _slot: usize,
        _state: SuspendedDeviceState,
        _context: Option<usize>,
    ) -> Result<Opened, TextError> {
        Err(TextError::other("this device does not support resuming suspended slots".into()))
    }
    /// Restore a previously suspended slot using an off-thread prepared snapshot handle.
    fn resume_slot_prepared(
        &mut self,
        slot: usize,
        state: SuspendedDeviceState,
        _restored: Option<Restored>,
        context: Option<usize>,
    ) -> Result<Opened, TextError> {
        self.resume_slot(slot, state, context)
    }
    /// Export the snapshot records due at the lane's prefill boundary, under the ragged keys
    /// when `ragged`. Returns the final anchor key once it is stored or queued. A
    /// full write ring skips the export. A lane whose model weights changed on disk fails.
    fn capture(&mut self, slot: usize, ragged: bool) -> Result<Option<[u8; 32]>, TextError>;
    /// Actual resident weight bytes loaded into device memory after subtracting tables
    /// streamed at load time, when known by the device implementation.
    fn resident_weight_bytes(&self) -> Option<u64> {
        None
    }
    /// Host cache limit and currently allocated bytes, if a separate cache is present.
    fn host_cache_memory(&self) -> Option<(u64, u64)> {
        None
    }
    /// Checkpoint bytes that the loader streams from disk.
    fn streamed_table_bytes(&self) -> u64 {
        0
    }
    /// Take the bytes that stopped being resident since the last synchronization.
    fn take_evicted_table_bytes(&mut self) -> u64 {
        0
    }
    fn vision_resident_bytes(&self) -> u64 {
        0
    }
    fn needs_vision_load(&self, _open: &SessionOpen) -> bool {
        false
    }
    fn unloaded_vision_bytes(&self, _open: &SessionOpen) -> u64 {
        0
    }
    fn evict_idle_vision(&mut self, _idle_for: Duration) -> u64 {
        0
    }
    /// Release streamable tables and take all eviction bytes since the last synchronization.
    fn evict(&mut self) -> u64;
    /// Release streamable tables while keeping a resident vision encoder.
    fn evict_tables_only(&mut self) -> u64 {
        self.evict()
    }

    /// Monotonic time that the scheduler charges each step with.
    fn now(&self) -> Duration;
}

/// A lane in the engine. A slot is reused, so the generation tells apart its occupants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LaneId {
    slot: u32,
    generation: u32,
}

/// One request to admit.
pub struct LaneSpec {
    pub open: SessionOpen,
    pub readout: Readout,
    /// Output tokens the lane may produce, counting the first. Zero only prefills.
    pub limit: u64,
}

/// What a tick produced for one lane, in order.
#[derive(Debug)]
pub enum Event {
    /// A prefill chunk finished. `completed` counts the prompt tokens in the lane state, out of
    /// `total`. It only grows: after a snapshot miss restarts prefill, the lane reports again once
    /// it passes the last reported count.
    Prefilled { lane: LaneId, completed: u64, total: u64 },
    /// The prompt is prefilled and its first token drawn.
    Started { lane: LaneId, token: u32 },
    /// Tokens committed after the first: one, or two from a verified MTP pair.
    Tokens { lane: LaneId, tokens: Vec<u32> },
    /// A complete prompt snapshot is stored or queued under this anchor key.
    Captured { lane: LaneId, tip: [u8; 32] },
    /// A cold read failed and the lane restarted prefill from zero.
    SnapshotMiss { lane: LaneId },
    /// A live-paged lane hit a snapshot fault and must top up to a monolithic budget before
    /// restarting prefill from zero.
    RestartRequiresMonolithic { lane: LaneId },
    /// The lane failed and is closed.
    Failed { lane: LaneId, error: TextError },
}

impl Event {
    pub fn lane(&self) -> LaneId {
        match *self {
            Self::Prefilled { lane, .. } | Self::Started { lane, .. } | Self::Tokens { lane, .. }
            | Self::Captured { lane, .. } | Self::SnapshotMiss { lane }
            | Self::RestartRequiresMonolithic { lane } | Self::Failed { lane, .. } => lane,
        }
    }
}

enum Phase {
    Prefill,
    /// The next decode input.
    Decode(u32),
}

struct Lane {
    generation: u32,
    phase: Phase,
    readout: Readout,
    /// Optional multi-step grammar constraint for greedy constrained speculative verification.
    constraint: Option<Constraint>,
    prompt: u64,
    limit: u64,
    produced: u64,
    /// The last prompt count a [`Event::Prefilled`] reported.
    prefilled: u64,
    draft: Option<u32>,
    dflash2_armed: bool,
    stalled: bool,
    /// A multi-lane cohort shaped some chunk of this lane's state.
    ragged: bool,
    /// The lane prefills in the long class.
    long: bool,
    /// True after one `SnapshotFault` already restarted this lane from zero.
    snapshot_restarted: bool,
    /// True when admission bound this lane to live QSA paging and has not yet upgraded to monolithic.
    qsa_paging_required: bool,
    /// True after a `SnapshotFault` on a required-paged lane while awaiting host monolithic top-up.
    pending_monolithic_restart: bool,
    /// True while Phase 2 disk durability verification is running off the device thread.
    suspending: bool,
    /// Prefilled token count at which an async suspend verification failed on this lane.
    failed_suspend_prefilled: Option<u64>,
}

impl Lane {
    fn greedy_speculative(&self) -> bool {
        self.readout.spec.temperature.is_finite()
            && self.readout.spec.temperature == 0.0
            && self.readout.spec.presence_penalty == 0.0
            && (self.readout.mask.is_none() || self.constraint.is_some())
    }

    fn sampled_speculative(&self, mode: PrecisionMode) -> bool {
        mode.allows_certified_defaults()
            && self.readout.spec.temperature.is_finite()
            && self.readout.spec.temperature > 0.0
            && self.readout.spec.presence_penalty.is_finite()
            && (self.readout.mask.is_none() || self.constraint.is_some())
    }

    fn sampled_copy_eligible(&self) -> bool {
        self.constraint.is_none()
            && self.readout.mask.is_none()
            && self.readout.spec.supports_dflash2()
            && self.readout.spec.temperature.is_finite()
            && self.readout.spec.temperature > 0.0
    }
}

/// What the caller can only handle between ticks. A prefill step asks between two layers.
#[derive(Clone, Copy)]
pub struct Interrupts<'a> {
    /// A new request waits for admission.
    pub arrived: &'a dyn Fn() -> bool,
    /// A running request was cancelled.
    pub cancelled: &'a dyn Fn() -> bool,
}

/// The ready prefill lanes of each class, as one step sees them.
#[derive(Default)]
struct PrefillQueue {
    /// Remaining tokens, whether the slot is before the prefill cursor, and the slot.
    short: Vec<(usize, bool, usize)>,
    short_slots: Vec<usize>,
    long: Vec<usize>,
}

/// A prefill step that the device holds between two layers.
struct PausedPrefill {
    slots: Vec<usize>,
    /// The step ran in the turn of the long class. Its lanes keep that class while it is held.
    long: bool,
    /// The step is the long turn after a burst of short steps, so arrivals do not stop it.
    forced: bool,
}

impl Lane {
    fn remaining(&self) -> u64 {
        self.limit.saturating_sub(self.produced)
    }
}

pub struct TextEngine {
    device: Box<dyn Device>,
    lanes: Vec<Option<Lane>>,
    generation: u32,
    rotation: Rotation,
    decode_cursors: BTreeMap<Plan, usize>,
    /// Past the last slot that led a step. It orders short prompts of equal length.
    prefill_cursor: usize,
    short_prefill_cursor: usize,
    short_skip_streak: u32,
    long_prefill_cursor: usize,
    short_prefill_streak: u32,
    /// At most one held step of each class.
    paused: Vec<PausedPrefill>,
    /// Events of a held step that finished between ticks. The next tick reports them.
    settled: Vec<Event>,
    capture_cursor: usize,
    /// Decode minus prefill device time while both have work, in nanoseconds.
    balance: i128,
    /// Prefill device time since the last decode step while lanes decode.
    prefill_run: Duration,
    /// Set when prefill hits `PREFILL_SLICE` while decode lanes are ready, ensuring one decode
    /// heartbeat runs next without discarding positive prefill credit still owed in `balance`.
    decode_due: bool,
    /// Lanes that failed in the last tick while their prefill cohort stayed held by peers.
    failed_cohorts: Vec<(LaneId, u64)>,
    /// The device keeps state of lanes that ended.
    retired: bool,
    /// Lanes whose device state was retired rather than closed immediately.
    retired_lanes: Vec<LaneId>,
}

impl TextEngine {
    pub fn new(device: Box<dyn Device>) -> Self {
        Self {
            device,
            lanes: Vec::new(),
            generation: 0,
            rotation: Rotation::default(),
            decode_cursors: BTreeMap::new(),
            prefill_cursor: 0,
            short_prefill_cursor: 0,
            short_skip_streak: 0,
            long_prefill_cursor: 0,
            short_prefill_streak: 0,
            paused: Vec::new(),
            settled: Vec::new(),
            capture_cursor: 0,
            balance: 0,
            prefill_run: Duration::ZERO,
            decode_due: false,
            failed_cohorts: Vec::new(),
            retired: false,
            retired_lanes: Vec::new(),
        }
    }

    pub fn unload(&mut self) -> Result<(), String> {
        self.device.unload()
    }

    /// Open a lane in a free slot.
    pub fn admit(&mut self, spec: LaneSpec) -> Result<(LaneId, Opened), TextError> {
        let slot = self.lanes.iter().position(Option::is_none).unwrap_or(self.lanes.len());
        let slot_id = u32::try_from(slot).map_err(|_| TextError::other("too many text lanes".into()))?;
        let prompt = spec.open.prompt.len() as u64;
        let qsa_paging_required = matches!(spec.open.qsa_paging, QsaPagingPolicy::Required { .. });
        self.release_retired("admission");
        let opened = self.device.open(slot, spec.open)?;
        if slot == self.lanes.len() {
            self.lanes.push(None);
        }
        self.generation = self.generation.wrapping_add(1);
        self.lanes[slot] = Some(Lane {
            generation: self.generation,
            phase: Phase::Prefill,
            readout: spec.readout,
            constraint: None,
            prompt,
            limit: spec.limit,
            produced: 0,
            prefilled: 0,
            draft: None,
            dflash2_armed: false,
            stalled: false,
            ragged: opened.ragged,
            long: false,
            snapshot_restarted: false,
            qsa_paging_required,
            pending_monolithic_restart: false,
            suspending: false,
            failed_suspend_prefilled: None,
        });
        Ok((LaneId { slot: slot_id, generation: self.generation }, opened))
    }

    /// Close a lane. Returns its shared prefill cohort id if surviving peers still
    /// retain that cohort's deferred workspace. A held step that other lanes share runs to its
    /// end first, because those lanes cannot continue without it. That run counts against the slice
    /// and the class turns like the rest of the step. No later tick reports an event of a released
    /// lane.
    pub fn release(&mut self, lane: LaneId) -> Option<u64> {
        let slot = lane.slot as usize;
        if self.lane(lane).is_some()
            && let Some(at) = self.paused.iter().position(|paused| paused.slots.contains(&slot))
        {
            let ready = self.ready_prefill();
            let queue = self.prefill_queue(&ready);
            let paused = self.paused.swap_remove(at);
            if paused.slots.len() > 1 {
                let both = self.decoding();
                let start = self.device.now();
                let readouts: Vec<Readout> = paused.slots.iter().map(|&slot| self.slot(slot).readout.clone()).collect();
                let outcomes = self.device.prefill_until(&paused.slots, &readouts, &mut |_| false)
                    .expect("a step that nothing stops");
                let mut events = std::mem::take(&mut self.settled);
                let forced = paused.forced && !queue.short.is_empty();
                self.finish_prefill(&paused.slots, outcomes, &queue, forced, false, &mut events);
                self.settled = events;
                self.charge(self.device.now().saturating_sub(start), both, false);
            } else if !paused.long && !queue.long.is_empty() {
                // The dropped step took a turn that the long lanes waited for.
                self.short_prefill_streak += 1;
            }
        }
        // The step can also have finished in the release of another lane.
        self.settled.retain(|event| event.lane() != lane);
        if self.lane(lane).is_none() {
            return self.take_retained_cohort(lane);
        }
        self.close(slot)
    }

    /// The lanes of the prefill steps that the device holds between two layers.
    pub fn paused(&self) -> impl Iterator<Item = LaneId> + '_ {
        self.paused.iter().flat_map(|paused| &paused.slots).map(|&slot| self.id(slot))
    }

    fn holds(&self, slot: usize) -> bool {
        self.held_long(slot).is_some()
    }

    /// Whether the held step of `slot` is in the long class, or `None` when no step holds it.
    fn held_long(&self, slot: usize) -> Option<bool> {
        self.paused.iter().find(|paused| paused.slots.contains(&slot)).map(|paused| paused.long)
    }

    /// Whether the device still keeps state of lanes that ended.
    pub fn holds_retired(&self) -> bool {
        self.retired
    }

    /// Free the state of lanes that ended. Call before other work allocates on the device.
    pub fn release_retired(&mut self, reason: &'static str) {
        if std::mem::take(&mut self.retired) {
            self.retired_lanes.clear();
            self.device.release_retired(reason);
        }
    }

    /// Take whether `lane`'s device state was retired on close (rather than freed immediately).
    pub fn take_retired(&mut self, lane: LaneId) -> bool {
        let Some(pos) = self.retired_lanes.iter().position(|&id| id == lane) else {
            return false;
        };
        self.retired_lanes.swap_remove(pos);
        true
    }

    /// Free the state of lanes that ended once no lane decodes. Call after the events of a
    /// tick are handled, when every lane that ended in it is released.
    pub fn settle(&mut self) {
        if !self.decoding() {
            self.decode_due = false;
            if self.retired {
                self.release_retired("idle");
            }
        }
    }

    /// Take the retained cohort id of a lane that failed during the last tick.
    pub fn take_retained_cohort(&mut self, lane: LaneId) -> Option<u64> {
        let pos = self.failed_cohorts.iter().position(|&(id, _)| id == lane)?;
        let (_, cid) = self.failed_cohorts.swap_remove(pos);
        self.cohort_active(cid).then_some(cid)
    }

    /// Whether any open lane still holds the deferred device state of `cohort`.
    pub fn cohort_active(&self, cohort: u64) -> bool {
        self.open_slots().any(|slot| self.device.facts(slot).prefill_cohort == Some(cohort))
    }

    /// A stalled lane joins no device call until it is resumed.
    pub fn set_stalled(&mut self, lane: LaneId, stalled: bool) {
        if let Some(lane) = self.lane_mut(lane) {
            lane.stalled = stalled;
        }
    }

    /// Set the grammar mask of the lane's next readout.
    /// Clears any multi-step engine constraint so explicit mask updates always take precedence.
    pub fn set_mask(&mut self, lane: LaneId, mask: Option<Arc<TokenMask>>) {
        if let Some(lane) = self.lane_mut(lane) {
            let was_greedy = lane.greedy_speculative();
            let had_mask_or_constraint = lane.readout.mask.is_some() || lane.constraint.is_some();
            lane.constraint = None;
            lane.readout.mask = mask;
            if (was_greedy && !lane.greedy_speculative())
                || (lane.readout.mask.is_some() && (had_mask_or_constraint || lane.readout.spec.temperature > 0.0))
            {
                lane.draft = None;
                lane.dflash2_armed = false;
            }
        }
    }

    /// Attach or clear a multi-step grammar constraint for greedy or sampled speculative verification.
    /// Keeps `readout.mask` in sync so single-row fallbacks stay constrained.
    pub fn set_constraint(&mut self, lane: LaneId, constraint: Option<Constraint>) {
        if let Some(lane) = self.lane_mut(lane) {
            lane.readout.mask = constraint.as_ref().map(Constraint::mask);
            lane.constraint = constraint;
            let keep_draft = lane.greedy_speculative()
                || (lane.readout.spec.temperature.is_finite()
                    && lane.readout.spec.temperature > 0.0
                    && lane.readout.spec.presence_penalty.is_finite()
                    && (lane.readout.mask.is_none() || lane.constraint.is_some()));
            if !keep_draft {
                lane.draft = None;
            }
            if !lane.greedy_speculative() {
                lane.dflash2_armed = false;
            }
        }
    }

    /// Raise the capacity limit of an open lane between device calls.
    pub fn set_context_limit(&mut self, lane: LaneId, context_len: usize) -> Result<(), TextError> {
        if self.lane(lane).is_none() {
            return Err(TextError::from("cannot grow a closed lane"));
        }
        self.device.set_context_limit(lane.slot as usize, context_len)
    }

    /// The prompt and generated tokens that count against the lane's context.
    pub fn tokens(&self, lane: LaneId) -> Option<u64> {
        self.lane(lane).map(|lane| lane.prompt + lane.produced)
    }

    pub fn host_cache_memory(&self) -> Option<(u64, u64)> {
        self.device.host_cache_memory()
    }

    pub fn resident_weight_bytes(&self) -> Option<u64> {
        self.device.resident_weight_bytes()
    }

    pub fn streamed_table_bytes(&self) -> u64 {
        self.device.streamed_table_bytes()
    }

    pub fn take_evicted_table_bytes(&mut self) -> u64 {
        self.device.take_evicted_table_bytes()
    }

    pub fn vision_resident_bytes(&self) -> u64 {
        self.device.vision_resident_bytes()
    }

    pub fn unloaded_vision_bytes(&self, open: &SessionOpen) -> u64 {
        self.device.unloaded_vision_bytes(open)
    }

    pub fn evict_idle_vision(&mut self, idle_for: Duration) -> u64 {
        self.device.evict_idle_vision(idle_for)
    }

    /// Release streamable resident tables and lazy vision weights. Call between ticks.
    pub fn evict(&mut self) -> u64 {
        self.release_retired("memory");
        self.device.evict()
    }

    pub fn evict_tables_only(&mut self) -> u64 {
        self.release_retired("memory");
        self.device.evict_tables_only()
    }

    /// Number of currently open lanes in the engine.
    #[cfg(test)]
    pub fn active_lane_count(&self) -> usize {
        self.lanes.iter().filter(|lane| lane.is_some()).count()
    }

    /// Eligible paused prefill lanes with at least `min_tokens` prefilled, sorted by
    /// prefilled token count descending.
    pub fn suspend_candidates(&self, exclude: Option<LaneId>, min_tokens: u64) -> Vec<(LaneId, u64)> {
        let mut candidates = Vec::new();
        for (slot, entry) in self.lanes.iter().enumerate() {
            let Some(lane) = entry else { continue };
            let id = LaneId { slot: slot as u32, generation: lane.generation };
            if exclude == Some(id) {
                continue;
            }
            if !matches!(lane.phase, Phase::Prefill)
                || lane.pending_monolithic_restart
                || lane.suspending
                || self.holds(slot)
            {
                continue;
            }
            let facts = self.device.facts(slot);
            if facts.has_media || facts.prefill_cohort.is_some() {
                continue;
            }
            if !self.device.can_suspend_slot(slot) {
                continue;
            }
            let prefilled = lane.prompt.saturating_sub(facts.prefill_remaining as u64);
            if lane.failed_suspend_prefilled == Some(prefilled) {
                continue;
            }
            if prefilled >= min_tokens {
                candidates.push((id, prefilled));
            }
        }
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        candidates
    }

    /// Whether the underlying device supports 2-phase asynchronous slot suspend.
    pub fn supports_async_suspend(&self) -> bool {
        self.device.supports_async_suspend()
    }

    /// Phase 1 of asynchronous suspend: queue the lane's snapshot into the disk write-behind
    /// ring without closing the slot or removing the lane, marking it as suspending until
    /// [`finish_suspend_lane`](Self::finish_suspend_lane) or [`abort_suspend_lane`](Self::abort_suspend_lane).
    pub fn begin_suspend_lane(
        &mut self,
        lane_id: LaneId,
        deadline: std::time::Instant,
    ) -> Result<Option<PreparedSuspendDevice>, TextError> {
        if std::time::Instant::now() >= deadline {
            return Ok(None);
        }
        let slot = lane_id.slot as usize;
        let Some(lane) = self.lane(lane_id) else {
            return Ok(None);
        };
        if !matches!(lane.phase, Phase::Prefill)
            || lane.pending_monolithic_restart
            || lane.suspending
            || self.holds(slot)
        {
            return Ok(None);
        }
        let facts = self.device.facts(slot);
        if facts.has_media || facts.prefill_cohort.is_some() {
            return Ok(None);
        }
        let ragged = lane.ragged;
        let Some(prepared) = self.device.begin_suspend_slot(slot, ragged, deadline)? else {
            return Ok(None);
        };
        self.slot(slot).suspending = true;
        Ok(Some(prepared))
    }

    /// Phase 3 of asynchronous suspend: close the device slot and move the lane out of active
    /// slots after Phase 2 disk verification succeeds.
    pub fn finish_suspend_lane(
        &mut self,
        lane_id: LaneId,
        device: SuspendedDeviceState,
    ) -> Option<SuspendedLaneState> {
        let slot = lane_id.slot as usize;
        let lane = self.lane(lane_id)?;
        if !lane.suspending {
            return None;
        }
        self.device.finish_suspend_slot(slot);
        let lane = self.lanes[slot].take().expect("open lane");
        self.settled.retain(|event| event.lane() != lane_id);
        Some(SuspendedLaneState {
            readout: lane.readout,
            constraint: lane.constraint,
            prompt: lane.prompt,
            limit: lane.limit,
            produced: lane.produced,
            prefilled: lane.prefilled,
            draft: lane.draft,
            dflash2_armed: lane.dflash2_armed,
            ragged: lane.ragged,
            long: lane.long,
            snapshot_restarted: lane.snapshot_restarted,
            device,
        })
    }

    /// Clear the suspending mark and keep the lane intact after Phase 2 failure, timeout,
    /// or cancellation. When `mark_failed_boundary` is true, skip this lane at its current
    /// prefilled boundary until prefill advances or the slot closes.
    pub fn abort_suspend_lane(&mut self, lane_id: LaneId, mark_failed_boundary: bool) {
        let slot = lane_id.slot as usize;
        let prompt = {
            let Some(lane) = self.lane_mut(lane_id) else {
                return;
            };
            if !lane.suspending {
                return;
            }
            lane.suspending = false;
            lane.prompt
        };
        if mark_failed_boundary {
            let prefilled = prompt.saturating_sub(self.device.facts(slot).prefill_remaining as u64);
            if let Some(lane) = self.lane_mut(lane_id) {
                lane.failed_suspend_prefilled = Some(prefilled);
            }
        }
        self.device.abort_suspend_slot(slot);
    }

    /// Spill an eligible paused prefill lane to the disk context store before `deadline` and
    /// remove it from active slots. Returns `Ok(None)` leaving the lane intact if ineligible,
    /// timed out, or capture fails.
    pub fn suspend_lane(
        &mut self,
        lane_id: LaneId,
        deadline: std::time::Instant,
    ) -> Result<Option<SuspendedLaneState>, TextError> {
        if std::time::Instant::now() >= deadline {
            return Ok(None);
        }
        let slot = lane_id.slot as usize;
        let Some(lane) = self.lane(lane_id) else {
            return Ok(None);
        };
        if !matches!(lane.phase, Phase::Prefill)
            || lane.pending_monolithic_restart
            || lane.suspending
            || self.holds(slot)
        {
            return Ok(None);
        }
        let facts = self.device.facts(slot);
        if facts.has_media || facts.prefill_cohort.is_some() {
            return Ok(None);
        }
        let ragged = lane.ragged;
        let Some(device) = self.device.suspend_slot(slot, ragged, deadline)? else {
            return Ok(None);
        };
        let lane = self.lanes[slot].take().expect("open lane");
        self.settled.retain(|event| event.lane() != lane_id);
        Ok(Some(SuspendedLaneState {
            readout: lane.readout,
            constraint: lane.constraint,
            prompt: lane.prompt,
            limit: lane.limit,
            produced: lane.produced,
            prefilled: lane.prefilled,
            draft: lane.draft,
            dflash2_armed: lane.dflash2_armed,
            ragged: lane.ragged,
            long: lane.long,
            snapshot_restarted: lane.snapshot_restarted,
            device,
        }))
    }

    /// Build an off-thread preparation job for resuming `state`, if the device supports it.
    pub fn prepare_resume(&self, state: &SuspendedDeviceState) -> Option<ResumePrepTask> {
        self.device.prepare_resume(state)
    }

    /// Restore a previously suspended lane into a free slot with `reserved` context limit.
    pub fn resume_lane(
        &mut self,
        suspended: SuspendedLaneState,
        reserved: Option<usize>,
    ) -> Result<(LaneId, Opened), TextError> {
        self.resume_lane_inner(suspended, None, reserved)
    }

    /// Restore a previously suspended lane using an off-thread prepared snapshot handle.
    pub fn resume_lane_prepared(
        &mut self,
        suspended: SuspendedLaneState,
        restored: Option<Restored>,
        reserved: Option<usize>,
    ) -> Result<(LaneId, Opened), TextError> {
        self.resume_lane_inner(suspended, Some(restored), reserved)
    }

    fn resume_lane_inner(
        &mut self,
        suspended: SuspendedLaneState,
        prepared: Option<Option<Restored>>,
        reserved: Option<usize>,
    ) -> Result<(LaneId, Opened), TextError> {
        let slot = self.lanes.iter().position(Option::is_none).unwrap_or(self.lanes.len());
        let slot_id = u32::try_from(slot).map_err(|_| TextError::other("too many text lanes".into()))?;
        self.release_retired("admission");
        let qsa_paging_required = matches!(suspended.device.qsa_paging, QsaPagingPolicy::Required { .. })
            && !suspended.device.live_qsa_paging_disabled;
        let opened = match prepared {
            Some(restored) => self.device.resume_slot_prepared(slot, suspended.device, restored, reserved)?,
            None => self.device.resume_slot(slot, suspended.device, reserved)?,
        };
        if opened.cached_tokens == 0 && suspended.snapshot_restarted {
            self.device.close(slot);
            return Err(TextError::other(
                "repeated snapshot fault after disabling live QSA paging".into(),
            ));
        }
        if slot == self.lanes.len() {
            self.lanes.push(None);
        }
        self.generation = self.generation.wrapping_add(1);
        self.lanes[slot] = Some(Lane {
            generation: self.generation,
            phase: Phase::Prefill,
            readout: suspended.readout,
            constraint: suspended.constraint,
            prompt: suspended.prompt,
            limit: suspended.limit,
            produced: suspended.produced,
            prefilled: suspended.prefilled,
            draft: suspended.draft,
            dflash2_armed: suspended.dflash2_armed,
            stalled: false,
            ragged: opened.cached_tokens > 0 && opened.ragged,
            long: suspended.long,
            snapshot_restarted: suspended.snapshot_restarted || opened.cached_tokens == 0,
            qsa_paging_required: qsa_paging_required && opened.cached_tokens > 0,
            pending_monolithic_restart: false,
            suspending: false,
            failed_suspend_prefilled: None,
        });
        Ok((LaneId { slot: slot_id, generation: self.generation }, opened))
    }

    /// Complete a deferred monolithic snapshot restart after the host topped up the lane budget.
    pub fn complete_monolithic_restart(&mut self, id: LaneId) -> Result<(), TextError> {
        let Some(lane) = self.lane_mut(id) else {
            return Err(TextError::from("cannot restart a closed lane"));
        };
        if !lane.pending_monolithic_restart {
            return Err(TextError::from("lane is not awaiting monolithic restart"));
        }
        lane.pending_monolithic_restart = false;
        lane.qsa_paging_required = false;
        self.device.restart_snapshot_prefill(id.slot as usize)?;
        if let Some(lane) = self.lane_mut(id) {
            lane.ragged = false;
        }
        Ok(())
    }

    /// Some lane can decode now.
    pub fn decoding(&self) -> bool {
        !self.ready_decode().is_empty()
    }

    /// The next tick has work.
    pub fn has_work(&self) -> bool {
        !self.paused.is_empty() || !self.settled.is_empty() || self.decoding() || self.open_slots().any(|slot| {
            let lane = self.lanes[slot].as_ref().expect("open lane");
            matches!(lane.phase, Phase::Prefill)
                && !lane.stalled
                && !lane.pending_monolithic_restart
                && !lane.suspending
        })
    }

    pub fn tick(&mut self) -> Vec<Event> {
        self.tick_until(Interrupts { arrived: &|| false, cancelled: &|| false })
    }

    /// Run one tick. Any prefill step can stop early for a cancelled request, and a step of long
    /// prompts for an arrival. A tick that has events of a step that finished in
    /// [`Self::release`] reports them and runs no step.
    pub fn tick_until(&mut self, interrupts: Interrupts<'_>) -> Vec<Event> {
        let mut events = std::mem::take(&mut self.settled);
        if !events.is_empty() {
            return events;
        }
        // Prefill runs this tick when nothing decodes or prefill is owed device time without a
        // pending decode heartbeat. Read the ready lanes again after exports, which can close lanes.
        let prefill_turn = self.ready_decode().is_empty() || (!self.decode_due && self.balance > 0);
        self.capture(prefill_turn, &mut events);
        let decode = self.ready_decode();
        let prefill = self.ready_prefill();
        let both = !decode.is_empty() && !prefill.is_empty();
        let run_decode = match (decode.is_empty(), prefill.is_empty()) {
            (true, true) => {
                self.balance = 0;
                self.prefill_run = Duration::ZERO;
                self.decode_due = false;
                self.settle();
                return events;
            }
            (false, true) => true,
            (true, false) => false,
            (false, false) => self.decode_due || self.balance <= 0,
        };
        if !run_decode {
            self.release_retired("prefill");
        } else if self.retired {
            let decoded = decode.iter().map(|&slot| self.lanes[slot].as_ref().expect("open lane").produced > 1);
            if let Some(reason) = retired_due(decoded, || self.device.retired_due(&decode)) {
                self.release_retired(reason);
            }
        }
        let start = self.device.now();
        if run_decode {
            self.decode_step(&decode, &mut events);
        } else {
            let slice = both.then(|| PREFILL_SLICE.saturating_sub(self.prefill_run));
            self.prefill_step(&prefill, slice, interrupts, &mut events);
        }
        self.charge(self.device.now().saturating_sub(start), both, run_decode);
        events
    }

    /// Account the device time of a step. `both` tells whether decode and prefill had work.
    fn charge(&mut self, spent: Duration, both: bool, run_decode: bool) {
        let nanos = spent.as_nanos() as i128;
        self.prefill_run = if both && !run_decode { self.prefill_run + spent } else { Duration::ZERO };
        self.balance = match (both, run_decode) {
            (false, _) => 0,
            (true, true) => (self.balance + nanos).clamp(-BALANCE_CAP, BALANCE_CAP),
            (true, false) => (self.balance - nanos).clamp(-BALANCE_CAP, BALANCE_CAP),
        };
        self.decode_due = both && !run_decode && self.prefill_run >= PREFILL_SLICE;
    }

    fn lane(&self, id: LaneId) -> Option<&Lane> {
        self.lanes
            .get(id.slot as usize)
            .and_then(Option::as_ref)
            .filter(|lane| lane.generation == id.generation)
    }

    fn lane_mut(&mut self, id: LaneId) -> Option<&mut Lane> {
        self.lanes
            .get_mut(id.slot as usize)
            .and_then(Option::as_mut)
            .filter(|lane| lane.generation == id.generation)
    }

    fn id(&self, slot: usize) -> LaneId {
        let generation = self.lanes[slot].as_ref().expect("open lane").generation;
        LaneId { slot: slot as u32, generation }
    }

    fn open_slots(&self) -> impl Iterator<Item = usize> + '_ {
        self.lanes.iter().enumerate().filter(|(_, lane)| lane.is_some()).map(|(slot, _)| slot)
    }

    fn slot(&mut self, slot: usize) -> &mut Lane {
        self.lanes[slot].as_mut().expect("open lane")
    }

    /// Close a slot. Returns its prefill cohort id if open peers still hold that cohort.
    fn close(&mut self, slot: usize) -> Option<u64> {
        let cohort = self.device.facts(slot).prefill_cohort;
        let lane = self.lanes[slot].as_ref().expect("open lane");
        let id = LaneId { slot: slot as u32, generation: lane.generation };
        let prefilled = matches!(lane.phase, Phase::Decode(_));
        if prefilled && cohort.is_none() {
            if self.device.retire(slot) {
                self.retired = true;
                self.retired_lanes.push(id);
            }
        } else {
            self.device.close(slot);
        }
        self.lanes[slot] = None;
        cohort.filter(|&cid| self.cohort_active(cid))
    }

    fn fail(&mut self, slot: usize, error: TextError, events: &mut Vec<Event>) {
        let id = self.id(slot);
        events.push(Event::Failed { lane: id, error });
        if let Some(cid) = self.close(slot) {
            self.failed_cohorts.push((id, cid));
        }
    }

    fn ready_decode(&self) -> Vec<usize> {
        self.open_slots()
            .filter(|&slot| {
                let lane = self.lanes[slot].as_ref().expect("open lane");
                matches!(lane.phase, Phase::Decode(_))
                    && !lane.stalled
                    && !lane.suspending
                    && lane.remaining() > 0
            })
            .collect()
    }

    fn ready_prefill(&self) -> Vec<usize> {
        self.open_slots()
            .filter(|&slot| {
                let lane = self.lanes[slot].as_ref().expect("open lane");
                // A held step finishes even when one of its lanes stalls.
                matches!(lane.phase, Phase::Prefill)
                    && !lane.pending_monolithic_restart
                    && !lane.suspending
                    && (!lane.stalled || self.holds(slot))
                    && !self.device.facts(slot).capture_due
            })
            .collect()
    }

    /// Export the snapshots of lanes at their prefill boundaries. `drain` exports every due
    /// lane, so a cohort that reached a boundary together prefills its next chunk together.
    /// Otherwise one lane exports and the others wait for a later tick, which bounds the copy
    /// work before a decode step. A stalled lane exports once it resumes, before its next chunk.
    fn capture(&mut self, drain: bool, events: &mut Vec<Event>) {
        let due: Vec<usize> = self
            .open_slots()
            .filter(|&slot| {
                let lane = self.lanes[slot].as_ref().expect("open lane");
                matches!(lane.phase, Phase::Prefill)
                    && !lane.stalled
                    && !lane.pending_monolithic_restart
                    && !lane.suspending
                    && self.device.facts(slot).capture_due
            })
            .collect();
        let order: Vec<usize> = rotated(&due, self.capture_cursor).take(if drain { due.len() } else { 1 }).collect();
        if order.is_empty() {
            return;
        }
        self.release_retired("prefill");
        for slot in order {
            self.capture_cursor = slot + 1;
            let ragged = self.slot(slot).ragged;
            match self.device.capture(slot, ragged) {
                Ok(Some(tip)) => events.push(Event::Captured { lane: self.id(slot), tip }),
                Ok(None) => {}
                // A failure closes or restarts only this lane.
                Err(error) => self.prefill_error(slot, error, events),
            }
        }
    }

    fn report_prefill(&mut self, slot: usize, events: &mut Vec<Event>) {
        let remaining = self.device.facts(slot).prefill_remaining as u64;
        let id = self.id(slot);
        let lane = self.slot(slot);
        let completed = lane.prompt.saturating_sub(remaining);
        if completed > lane.prefilled {
            lane.prefilled = completed;
            events.push(Event::Prefilled { lane: id, completed, total: lane.prompt });
        }
    }

    fn start(&mut self, slot: usize, token: u32, events: &mut Vec<Event>) {
        if let Some(constraint) = &mut self.slot(slot).constraint {
            if let Err(err) = constraint.advance(token) {
                self.fail(slot, TextError::other(err.to_string()), events);
                return;
            }
            let mask = constraint.mask();
            self.slot(slot).readout.mask = Some(mask);
        }
        let lane = self.slot(slot);
        lane.phase = Phase::Decode(token);
        lane.produced = 1;
        events.push(Event::Started { lane: self.id(slot), token });
    }

    fn commit(&mut self, slot: usize, tokens: &[u32], events: &mut Vec<Event>) {
        let lane = self.slot(slot);
        lane.produced += tokens.len() as u64;
        lane.phase = Phase::Decode(*tokens.last().expect("committed token"));
        events.push(Event::Tokens { lane: self.id(slot), tokens: tokens.to_vec() });
    }

    fn prefill_error(&mut self, slot: usize, error: TextError, events: &mut Vec<Event>) {
        if error.is_snapshot_fault() && !self.slot(slot).snapshot_restarted {
            self.slot(slot).snapshot_restarted = true;
            if self.slot(slot).qsa_paging_required {
                self.slot(slot).pending_monolithic_restart = true;
                events.push(Event::RestartRequiresMonolithic { lane: self.id(slot) });
                return;
            }
            match self.device.restart_snapshot_prefill(slot) {
                Ok(()) => {
                    self.slot(slot).ragged = false;
                    events.push(Event::SnapshotMiss { lane: self.id(slot) });
                }
                Err(error) => self.fail(slot, error, events),
            }
        } else {
            self.fail(slot, error, events);
        }
    }

    /// Report the outcome of a prefill step for each lane.
    fn settle_prefill(
        &mut self, outcomes: Vec<(usize, Result<CohortPrefill, TextError>)>, events: &mut Vec<Event>,
    ) {
        let alone = outcomes.len() == 1;
        for (slot, outcome) in outcomes {
            match outcome {
                Ok(CohortPrefill { chunks, seed }) => {
                    self.slot(slot).ragged |= !chunks.is_empty();
                    if alone || seed.is_some() || !chunks.is_empty() {
                        self.report_prefill(slot, events);
                    }
                    if let Some(token) = seed {
                        self.start(slot, token, events);
                    }
                }
                Err(error) => self.prefill_error(slot, error, events),
            }
        }
    }

    /// Split the ready prefill lanes by class.
    fn prefill_queue(&mut self, ready: &[usize]) -> PrefillQueue {
        let mut queue = PrefillQueue::default();
        for &slot in ready {
            let facts = self.device.facts(slot);
            let is_short = (1..=PREFILL_SHORT_TOKENS).contains(&facts.prefill_remaining);
            let held = self.held_long(slot);
            let lane = self.slot(slot);
            // A long lane keeps its class while it holds a cohort. Leaving the cohort near the
            // end of the prompt would make the device replay the deferred work of every lane.
            // The class of a held step decides when it resumes, so its lanes keep that class.
            lane.long = held.unwrap_or(!is_short || (lane.long && facts.prefill_cohort.is_some()));
            if lane.long {
                queue.long.push(slot);
            } else {
                queue.short.push((facts.prefill_remaining, slot < self.prefill_cursor, slot));
                queue.short_slots.push(slot);
            }
        }
        queue
    }

    /// Settle a prefill step that ran to its end and advance the turns of both classes.
    fn finish_prefill(
        &mut self, group: &[usize], outcomes: Vec<Result<CohortPrefill, TextError>>, queue: &PrefillQueue,
        forced_long: bool, forced_short: bool, events: &mut Vec<Event>,
    ) {
        let PrefillQueue { short_slots, long, .. } = queue;
        let mut advanced_short = Vec::new();
        let mut advanced_long = Vec::new();
        let outcomes = lanes_with(group, outcomes);
        for &(slot, ref outcome) in &outcomes {
            // A cohort lane without chunks did not run. Failed lanes leave the queue, so they count
            // as served for rotation.
            if group.len() == 1 || !matches!(outcome, Ok(prefill) if prefill.chunks.is_empty()) {
                if short_slots.binary_search(&slot).is_ok() {
                    advanced_short.push(slot);
                } else if long.binary_search(&slot).is_ok() {
                    advanced_long.push(slot);
                }
            }
        }
        self.settle_prefill(outcomes, events);
        if advance_rotation(short_slots, &mut self.short_prefill_cursor, &advanced_short) {
            self.short_skip_streak = 0;
        } else if !short_slots.is_empty() && !forced_long && !forced_short {
            self.short_skip_streak += 1;
        }
        if advance_rotation(long, &mut self.long_prefill_cursor, &advanced_long) {
            self.short_prefill_streak = 0;
        } else if !long.is_empty() && !forced_long {
            self.short_prefill_streak += 1;
        }
        // Lanes that change class together keep their rotation. The other class has no lane to wait.
        if long.is_empty() {
            self.long_prefill_cursor = self.short_prefill_cursor;
        } else if short_slots.is_empty() {
            self.short_prefill_cursor = self.long_prefill_cursor;
        }
    }

    /// Run one prefill step. `slice` is the device time it takes before it stops for the lanes that
    /// decode.
    fn prefill_step(
        &mut self, ready: &[usize], slice: Option<Duration>, interrupts: Interrupts<'_>, events: &mut Vec<Event>,
    ) {
        let mut queue = self.prefill_queue(ready);
        let PrefillQueue { short, short_slots, long } = &mut queue;
        let mixed = !short.is_empty() && !long.is_empty();
        let forced = self.paused.iter().any(|paused| paused.forced);
        let forced_long = mixed && (forced || self.short_prefill_streak >= PREFILL_SHORT_BURST_LIMIT);
        let forced_short = mixed && !forced_long && self.short_skip_streak >= PREFILL_SHORT_BURST_LIMIT;
        let long_turn = short.is_empty() || forced_long;
        let mut candidates: Vec<_> = if long_turn {
            rotated(long, self.long_prefill_cursor).collect()
        } else if forced_short || !mixed {
            rotated(short_slots, self.short_prefill_cursor).collect()
        } else {
            // Sort by remaining work. For equal prompts, put slots before the cursor last.
            short.sort_unstable();
            short.iter().map(|&(_, _, slot)| slot).collect()
        };
        if forced_long {
            self.short_prefill_streak = 0;
        } else if forced_short {
            self.short_skip_streak = 0;
        }
        // Short lanes that join or leave a cohort of long lanes make the device replay it. Run
        // each class in its own steps there, so the long lanes keep one cohort. A held step
        // keeps its lanes, so no other lane can join them.
        let split = mixed && (!self.paused.is_empty() || self.device.defers_prefill());
        if mixed && !split {
            if long_turn {
                candidates.extend(rotated(short_slots, self.short_prefill_cursor));
            } else {
                candidates.extend(rotated(long, self.long_prefill_cursor));
            }
        }
        let resumed = self.paused.iter().position(|paused| paused.long == long_turn)
            .map(|at| self.paused.swap_remove(at));
        let wide_prefill = ready.len() > MAX_BATCH && self.device.decode_width() > MAX_BATCH;
        let lead = if wide_prefill && (!mixed || (split && long_turn)) {
            candidates.iter().copied().find(|&slot| {
                self.device.facts(slot).prefill_cohort.is_some()
            }).unwrap_or(candidates[0])
        } else {
            candidates[0]
        };
        let facts = self.device.facts(lead);
        let cohort = !facts.has_media && facts.mode.allows_certified_defaults();
        let group: Vec<usize> = if let Some(resumed) = &resumed {
            resumed.slots.clone()
        } else if cohort {
            let compatible = |slot: usize| {
                let other = self.device.facts(slot);
                (!wide_prefill || other.prefill_cohort == facts.prefill_cohort)
                    && !other.has_media
                    && other.mode.allows_certified_defaults()
                    && other.plan.for_prefill() == facts.plan.for_prefill()
            };
            if mixed && !split && !long_turn {
                // Keep one cohort slot for the next compatible long lane so short bursts
                // advance alongside long prompts without starving them across three steps.
                let long_head = rotated(long, self.long_prefill_cursor).find(|&slot| compatible(slot));
                let short_limit = MAX_BATCH - usize::from(long_head.is_some());
                let extra_shorts = candidates.iter().copied().filter(|&slot| {
                    slot != lead && short_slots.binary_search(&slot).is_ok() && compatible(slot)
                });
                let mut group = Vec::with_capacity(MAX_BATCH);
                group.push(lead);
                if slice.is_some() {
                    // Under concurrent decode the tightened row budget fits two 1024-row lanes,
                    // so place long_head right after lead to advance both classes on every step.
                    if let Some(long_slot) = long_head {
                        group.push(long_slot);
                    }
                    group.extend(extra_shorts.take(short_limit.saturating_sub(1)));
                    if let Some(long_slot) = long_head {
                        for slot in rotated(long, self.long_prefill_cursor) {
                            if group.len() == MAX_BATCH {
                                break;
                            }
                            if slot != long_slot && compatible(slot) {
                                group.push(slot);
                            }
                        }
                    }
                } else {
                    group.extend(extra_shorts.take(short_limit.saturating_sub(1)));
                    if let Some(long_slot) = long_head {
                        group.push(long_slot);
                        for slot in rotated(long, self.long_prefill_cursor) {
                            if group.len() == MAX_BATCH {
                                break;
                            }
                            if slot != long_slot && compatible(slot) {
                                group.push(slot);
                            }
                        }
                    }
                }
                group
            } else {
                std::iter::once(lead).chain(candidates.into_iter().filter(|&slot| slot != lead))
                    .filter(|&slot| compatible(slot))
                    .take(MAX_BATCH)
                    .collect()
            }
        } else {
            vec![lead]
        };
        if !forced_long && resumed.is_none() {
            self.prefill_cursor = lead + 1;
        }
        let readouts: Vec<Readout> = group.iter().map(|&slot| self.slot(slot).readout.clone()).collect();
        let forced = long_turn && (forced || forced_long);
        let start = self.device.now();
        let mut stop = |now: Duration| {
            (interrupts.cancelled)()
                || (long_turn && !forced && (interrupts.arrived)())
                || slice.is_some_and(|slice| now.saturating_sub(start) >= slice)
        };
        let cap = slice.map(|_| CONCURRENT_PREFILL_CHUNK_CAP);
        let Some(outcomes) = with_concurrent_prefill_cap(cap, || {
            self.device.prefill_until(&group, &readouts, &mut stop)
        }) else {
            self.paused.push(PausedPrefill { slots: group, long: long_turn, forced });
            return;
        };
        self.finish_prefill(&group, outcomes, &queue, forced_long, forced_short, events);
    }

    fn decode_step(&mut self, ready: &[usize], events: &mut Vec<Event>) {
        let facts: Vec<_> = ready.iter().map(|&slot| self.device.facts(slot)).collect();
        let dflash2_nax_ready = ready.iter().zip(&facts).filter(|&(&slot, facts)| {
            let lane = self.lanes[slot].as_ref().expect("open lane");
            facts.dflash2_ready
                && lane.greedy_speculative()
                && facts.plan == Plan::DFLASH2_NAX_VERIFY
                && facts.context_left >= 2
                && lane.remaining() >= 2
        }).count();
        let is_solo_dflash2_nax = |i: usize| -> bool {
            let lane = self.lanes[ready[i]].as_ref().expect("open lane");
            dflash2_nax_ready == 1
                && facts[i].dflash2_ready
                && lane.greedy_speculative()
                && facts[i].plan == Plan::DFLASH2_NAX_VERIFY
                && facts[i].context_left >= 2
                && lane.remaining() >= 2
        };
        let plans: Vec<_> = ready.iter().zip(&facts).enumerate().map(|(i, (&slot, facts))| {
            let lane = self.lanes[slot].as_ref().expect("open lane");
            if is_solo_dflash2_nax(i) {
                facts.plan
            } else if lane.greedy_speculative() {
                facts.plain_plan
            } else {
                facts.plain_plan.for_sampled_decode()
            }
        }).collect();
        let effective = precision::effective_decode_plans_with_nax_guard(&plans, |i| {
            facts[i].guard_nax_width && !is_solo_dflash2_nax(i)
        });
        let plan = self.rotation.choose(&effective).expect("a ready lane");
        let cursor = self.decode_cursors.get(&plan).copied().unwrap_or(0);
        let group: Vec<usize> = rotated(ready, cursor)
            .filter(|&slot| {
                let idx = ready.iter().position(|&s| s == slot).expect("ready slot");
                effective[idx] == plan
            })
            .take(self.device.decode_width())
            .collect();
        self.decode_cursors.insert(plan, group.last().expect("a ready lane") + 1);
        let plan_allows_mtp = self.device.allows_mtp(plan);
        let plan_allows_single_dflash2 = self.device.allows_dflash2(plan, 1);
        let device_supports_sampled_mtp = self.device.supports_sampled_mtp();
        let device_supports_sampled_copy = self.device.supports_sampled_copy();
        let (mut sampled, mut verify_sampled, mut copy_sampled, mut verify, mut dflash2, mut plain) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for slot in group {
            let facts = self.device.facts(slot);
            if facts.context_left == 0 {
                self.fail(slot, TextError::context_limit("the lane reached the end of its context".into()), events);
                continue;
            }
            let copy_sampled_ready = device_supports_sampled_copy && self.device.copy_sampled_ready(slot);
            let lane = self.slot(slot);
            let Phase::Decode(token) = lane.phase else { unreachable!("decode lane") };
            if !lane.greedy_speculative() {
                if device_supports_sampled_mtp
                    && plan_allows_mtp
                    && lane.sampled_speculative(facts.mode)
                    && facts.mtp_ready
                    && facts.context_left >= 2
                    && lane.remaining() >= 2
                {
                    lane.dflash2_armed = false;
                    let max_rows = usize::try_from(lane.remaining()).unwrap_or(usize::MAX).min(facts.context_left);
                    verify_sampled.push((slot, token, max_rows));
                } else if copy_sampled_ready
                    && plan.for_decode().is_exact()
                    && facts.mode.allows_certified_defaults()
                    && lane.sampled_copy_eligible()
                    && facts.context_left >= 2
                    && lane.remaining() >= 2
                {
                    lane.draft = None;
                    lane.dflash2_armed = false;
                    let max_rows = usize::try_from(lane.remaining()).unwrap_or(usize::MAX).min(facts.context_left);
                    copy_sampled.push((slot, token, max_rows));
                } else {
                    lane.draft = None;
                    lane.dflash2_armed = false;
                    sampled.push((slot, token));
                }
            } else if plan_allows_single_dflash2
                && facts.dflash2_ready
                && facts.context_left >= 2
                && lane.remaining() >= 2
            {
                lane.draft = None;
                let max_rows = usize::try_from(lane.remaining()).unwrap_or(usize::MAX).min(facts.context_left);
                dflash2.push((slot, token, max_rows));
            } else if plan_allows_mtp && facts.mtp_ready && facts.context_left >= 2 && lane.remaining() >= 2 {
                lane.dflash2_armed = false;
                let max_rows = usize::try_from(lane.remaining()).unwrap_or(usize::MAX).min(facts.context_left);
                verify.push((slot, token, max_rows));
            } else if lane.constraint.is_some() {
                lane.draft = None;
                lane.dflash2_armed = false;
                sampled.push((slot, token));
            } else {
                lane.draft = None;
                lane.dflash2_armed = false;
                plain.push((slot, token));
            }
        }
        let mut batch_verify_sampled = Vec::new();
        let solo_sampled_mtp = if verify_sampled.len() == 1 && sampled.is_empty() {
            verify_sampled.pop()
        } else if verify_sampled.len() >= 2 && self.device.batch_mtp() {
            let mut unconstrained = Vec::with_capacity(verify_sampled.len());
            for (slot, token, max_rows) in verify_sampled.drain(..) {
                if self.slot(slot).constraint.is_none() && self.slot(slot).readout.mask.is_none() {
                    unconstrained.push((slot, token, max_rows));
                } else {
                    self.slot(slot).draft = None;
                    sampled.push((slot, token));
                }
            }
            if unconstrained.len() >= 2 {
                batch_verify_sampled = unconstrained;
                None
            } else if unconstrained.len() == 1 && sampled.is_empty() {
                unconstrained.pop()
            } else {
                for (slot, token, _) in unconstrained {
                    self.slot(slot).draft = None;
                    sampled.push((slot, token));
                }
                None
            }
        } else {
            for (slot, token, _) in verify_sampled.drain(..) {
                self.slot(slot).draft = None;
                sampled.push((slot, token));
            }
            None
        };
        if let Some((slot, token, max_rows)) = solo_sampled_mtp {
            self.verify_sampled(slot, token, max_rows, events);
        }
        if !batch_verify_sampled.is_empty() {
            self.verify_sampled_batch(batch_verify_sampled, events);
        }
        if !copy_sampled.is_empty() {
            if copy_sampled.len() == 1 {
                let (slot, token, max_rows) = copy_sampled[0];
                self.run_copy_step_sampled(slot, token, max_rows, events);
            } else if self.device.batch_copy() {
                for chunk in copy_sampled.chunks(MAX_BATCH) {
                    if chunk.len() == 1 {
                        let (slot, token, max_rows) = chunk[0];
                        self.run_copy_step_sampled(slot, token, max_rows, events);
                    } else {
                        self.run_copy_batch_sampled(chunk, events);
                    }
                }
            } else {
                for (slot, token, _) in copy_sampled {
                    sampled.push((slot, token));
                }
            }
        }
        let solo_dflash2 = if dflash2.len() == 1 && verify.is_empty() && plain.is_empty() {
            dflash2.pop()
        } else {
            for (slot, token, _) in dflash2.drain(..) {
                self.slot(slot).dflash2_armed = false;
                if self.slot(slot).constraint.is_some() {
                    sampled.push((slot, token));
                } else {
                    plain.push((slot, token));
                }
            }
            None
        };
        if verify.len() > 1 {
            let has_constrained_verify = verify.iter().any(|&(slot, _, _)| self.slot(slot).constraint.is_some());
            if !self.device.batch_mtp() || has_constrained_verify {
                for (slot, token, _) in verify.drain(..) {
                    self.slot(slot).draft = None;
                    if self.slot(slot).constraint.is_some() {
                        sampled.push((slot, token));
                    } else {
                        plain.push((slot, token));
                    }
                }
            }
        }
        if !sampled.is_empty() {
            let copy_eligible = |slot: usize| -> bool {
                let facts = self.device.facts(slot);
                let remaining = usize::try_from(
                    self.lanes[slot].as_ref().expect("open lane").remaining(),
                )
                .unwrap_or(usize::MAX);
                facts.copy_ready && facts.context_left >= 2 && remaining >= 2
            };
            let (copy_plain, single_plain): (Vec<_>, Vec<_>) =
                plain.drain(..).partition(|&(slot, _)| copy_eligible(slot));
            // Only decouple copy-capable greedy lanes when the device can run copy_step or
            // copy_batch for them. Otherwise merge into decode_sampled to share one weight read.
            let can_run_copy = copy_plain.len() == 1
                || (copy_plain.len() >= 2 && self.device.batch_copy());
            if can_run_copy {
                plain = copy_plain;
                sampled.extend(single_plain);
            } else {
                sampled.extend(copy_plain);
                sampled.extend(single_plain);
            }
            let inputs: Vec<_> = sampled.iter().map(|&(slot, token)| {
                (slot, token, self.slot(slot).readout.clone())
            }).collect();
            let outcomes = self.device.decode_sampled(&inputs);
            let slots: Vec<_> = sampled.iter().map(|&(slot, _)| slot).collect();
            for (slot, outcome) in lanes_with(&slots, outcomes) {
                match outcome {
                    Ok(next) => {
                        let mut advance_err = None;
                        if let Some(constraint) = &mut self.slot(slot).constraint {
                            if let Err(err) = constraint.advance(next) {
                                advance_err = Some(TextError::other(err.to_string()));
                            } else {
                                let mask = constraint.mask();
                                self.slot(slot).readout.mask = Some(mask);
                            }
                        }
                        if let Some(error) = advance_err {
                            self.fail(slot, error, events);
                        } else {
                            self.commit(slot, &[next], events);
                        }
                    }
                    Err(error) => self.fail(slot, error, events),
                }
            }
        }
        if let Some((slot, token, max_rows)) = solo_dflash2 {
            self.dflash2_step(slot, token, max_rows, events);
            return;
        }
        self.verify(verify, events);
        if plain.len() == 1 {
            let (slot, token) = plain[0];
            let facts = self.device.facts(slot);
            let remaining = usize::try_from(self.slot(slot).remaining()).unwrap_or(usize::MAX);
            if facts.copy_ready && facts.context_left >= 2 && remaining >= 2 {
                let max_rows = remaining.min(facts.context_left);
                match self.device.copy_step(slot, token, max_rows) {
                    Ok(step) if step.count > 0 => self.commit(slot, step.committed(), events),
                    Ok(_) => self.fail(slot, TextError::other("copy step emitted no tokens".into()), events),
                    Err(error) => self.fail_copy_step(slot, token, error, events),
                }
                return;
            }
        } else if plain.len() >= 2 && self.device.batch_copy() {
            let mut any_ready = false;
            let mut inputs = Vec::with_capacity(plain.len());
            for &(slot, token) in &plain {
                let facts = self.device.facts(slot);
                let remaining = usize::try_from(self.slot(slot).remaining()).unwrap_or(usize::MAX);
                let eligible = facts.copy_ready && facts.context_left >= 2 && remaining >= 2;
                any_ready |= eligible;
                let max_rows = if eligible { remaining.min(facts.context_left) } else { 1 };
                inputs.push((slot, token, max_rows));
            }
            if any_ready {
                let slots: Vec<usize> = inputs.iter().map(|&(slot, _, _)| slot).collect();
                match self.device.copy_batch(&inputs) {
                    Ok(steps) => {
                        let outcomes: Vec<Result<DeepSeekCopyStep, TextError>> = steps.into_iter().map(Ok).collect();
                        for (slot, outcome) in lanes_with(&slots, outcomes) {
                            match outcome {
                                Ok(step) if step.count > 0 => self.commit(slot, step.committed(), events),
                                Ok(_) => self.fail(
                                    slot,
                                    TextError::other("copy batch emitted no tokens".into()),
                                    events,
                                ),
                                Err(error) => self.fail(slot, error, events),
                            }
                        }
                    }
                    Err(error) => {
                        for (slot, token, _) in inputs {
                            self.fail_copy_step(slot, token, error.clone(), events);
                        }
                    }
                }
                return;
            }
        }
        if !plain.is_empty() {
            let outcomes = self.device.decode(&plain);
            let slots: Vec<usize> = plain.iter().map(|&(slot, _)| slot).collect();
            for (slot, outcome) in lanes_with(&slots, outcomes) {
                match outcome {
                    Ok(next) => self.commit(slot, &[next], events),
                    Err(error) => self.fail(slot, error, events),
                }
            }
        }
    }

    fn dflash2_step(&mut self, slot: usize, token: u32, max_rows: usize, events: &mut Vec<Event>) {
        let readout = self.slot(slot).readout.clone();
        if !self.slot(slot).dflash2_armed {
            match self.device.dflash2_propose(slot, token, &readout) {
                Ok(armed) => self.slot(slot).dflash2_armed = armed,
                Err(error) => {
                    self.slot(slot).dflash2_armed = false;
                    self.fail(slot, error, events);
                    return;
                }
            }
            if !self.device.facts(slot).dflash2_ready {
                self.slot(slot).dflash2_armed = false;
                let outcomes = if self.slot(slot).constraint.is_some() {
                    self.device.decode_sampled(&[(slot, token, readout)])
                } else {
                    self.device.decode(&[(slot, token)])
                };
                for (slot, outcome) in lanes_with(&[slot], outcomes) {
                    match outcome {
                        Ok(next) => {
                            let mut advance_err = None;
                            if let Some(constraint) = &mut self.slot(slot).constraint {
                                if let Err(err) = constraint.advance(next) {
                                    advance_err = Some(TextError::other(err.to_string()));
                                } else {
                                    let mask = constraint.mask();
                                    self.slot(slot).readout.mask = Some(mask);
                                }
                            }
                            if let Some(error) = advance_err {
                                self.fail(slot, error, events);
                            } else {
                                self.commit(slot, &[next], events);
                            }
                        }
                        Err(error) => self.fail(slot, error, events),
                    }
                }
                return;
            }
        }
        self.slot(slot).dflash2_armed = false;
        let outcome = if let Some(mut constraint) = self.slot(slot).constraint.take() {
            let res = self.device.dflash2_verify_constrained(slot, token, max_rows, &readout, &mut constraint);
            let mask = constraint.mask();
            self.slot(slot).readout.mask = Some(mask);
            self.slot(slot).constraint = Some(constraint);
            res
        } else {
            self.device.dflash2_verify(slot, token, max_rows, &readout)
        };
        match outcome {
            Ok(step) if !step.nonfinite && step.count > 0 => {
                let active = self.device.facts(slot).dflash2_ready;
                self.slot(slot).dflash2_armed = active && step.next_armed && !step.stopped;
                self.commit(slot, step.committed(), events);
            }
            Ok(_) => {
                self.fail(
                    slot,
                    TextError::other("the lane produced non-finite DFlash2 verification logits".into()),
                    events,
                );
            }
            Err(error) => {
                self.fail(slot, error, events);
            }
        }
    }

    fn fail_copy_step(&mut self, slot: usize, token: u32, error: TextError, events: &mut Vec<Event>) {
        if error.copy_nonfinite_rows().is_some() && !self.device.facts(slot).plan.for_decode().is_exact() {
            match self.device.replay_exact(slot, token) {
                Ok(next) => self.commit(slot, &[next], events),
                Err(error) => self.fail(slot, error, events),
            }
        } else {
            self.fail(slot, error, events);
        }
    }

    fn run_copy_step_sampled(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        events: &mut Vec<Event>,
    ) {
        let readout = self.slot(slot).readout.clone();
        match self.device.copy_step_sampled(slot, token, max_rows, &readout) {
            Ok(Some(step)) if step.count > 0 => self.commit(slot, step.committed(), events),
            Ok(_) => self.decode_sampled_fallback(slot, token, readout, events),
            Err(error) if error.copy_nonfinite_rows().is_some() => {
                self.decode_sampled_fallback(slot, token, readout, events);
            }
            Err(error) => self.fail(slot, error, events),
        }
    }

    fn run_copy_batch_sampled(
        &mut self,
        chunk: &[(usize, u32, usize)],
        events: &mut Vec<Event>,
    ) {
        let inputs: Vec<(usize, u32, usize, Readout)> = chunk
            .iter()
            .map(|&(slot, token, max_rows)| (slot, token, max_rows, self.slot(slot).readout.clone()))
            .collect();
        let slots: Vec<usize> = inputs.iter().map(|&(slot, _, _, _)| slot).collect();
        match self.device.copy_batch_sampled(&inputs) {
            Ok(steps) => {
                let outcomes: Vec<Result<DeepSeekCopyStep, TextError>> = steps.into_iter().map(Ok).collect();
                for ((slot, outcome), &(_, token, _, ref readout)) in
                    lanes_with(&slots, outcomes).into_iter().zip(&inputs)
                {
                    match outcome {
                        Ok(step) if step.count > 0 => self.commit(slot, step.committed(), events),
                        Ok(_) => self.decode_sampled_fallback(slot, token, readout.clone(), events),
                        Err(error) => self.fail(slot, error, events),
                    }
                }
            }
            Err(error) if error.copy_nonfinite_rows().is_some() => {
                for (slot, token, _, readout) in inputs {
                    self.decode_sampled_fallback(slot, token, readout, events);
                }
            }
            Err(error) => {
                for slot in slots {
                    self.fail(slot, error.clone(), events);
                }
            }
        }
    }

    fn decode_sampled_fallback(&mut self, slot: usize, token: u32, readout: Readout, events: &mut Vec<Event>) {
        let outcomes = self.device.decode_sampled(&[(slot, token, readout)]);
        for (slot, outcome) in lanes_with(&[slot], outcomes) {
            match outcome {
                Ok(next) => {
                    let mut advance_err = None;
                    if let Some(constraint) = &mut self.slot(slot).constraint {
                        if let Err(err) = constraint.advance(next) {
                            advance_err = Some(TextError::other(err.to_string()));
                        } else {
                            let mask = constraint.mask();
                            self.slot(slot).readout.mask = Some(mask);
                        }
                    }
                    if let Some(error) = advance_err {
                        self.fail(slot, error, events);
                    } else {
                        self.commit(slot, &[next], events);
                    }
                }
                Err(error) => self.fail(slot, error, events),
            }
        }
    }

    fn verify_sampled(&mut self, slot: usize, token: u32, max_rows: usize, events: &mut Vec<Event>) {
        let readout = self.slot(slot).readout.clone();
        let draft = match self.slot(slot).draft.take() {
            Some(draft) => draft,
            None => match self.device.mtp_draft_sampled(slot, token, &readout) {
                Ok(draft) => draft,
                Err(_) => {
                    self.decode_sampled_fallback(slot, token, readout, events);
                    return;
                }
            },
        };
        let mut constraint = self.slot(slot).constraint.take();
        let outcome = self.device.mtp_verify_sampled(
            slot,
            token,
            draft,
            max_rows,
            &readout,
            constraint.as_mut(),
        );
        if let Some(constraint) = constraint {
            let mask = constraint.mask();
            self.slot(slot).readout.mask = Some(mask);
            self.slot(slot).constraint = Some(constraint);
        }
        match outcome {
            Ok(step) if step.count > 0 => {
                self.slot(slot).draft = step.proposal();
                self.commit(slot, step.committed(), events);
            }
            Ok(_) | Err(_) => {
                self.slot(slot).draft = None;
                let fallback_readout = self.slot(slot).readout.clone();
                self.decode_sampled_fallback(slot, token, fallback_readout, events);
            }
        }
    }

    fn verify_sampled_batch(&mut self, lanes: Vec<(usize, u32, usize)>, events: &mut Vec<Event>) {
        let mut ready_pairs = Vec::with_capacity(lanes.len());
        for (slot, token, max_rows) in lanes {
            let readout = self.slot(slot).readout.clone();
            let draft = match self.slot(slot).draft.take() {
                Some(draft) => draft,
                None => match self.device.mtp_draft_sampled(slot, token, &readout) {
                    Ok(draft) => draft,
                    Err(_) => {
                        self.decode_sampled_fallback(slot, token, readout, events);
                        continue;
                    }
                },
            };
            ready_pairs.push((slot, token, draft, max_rows, readout));
        }
        if ready_pairs.is_empty() {
            return;
        }
        for chunk in ready_pairs.chunks(MAX_BATCH) {
            let outcomes = self.device.mtp_verify_sampled_batch(chunk);
            let slots: Vec<usize> = chunk.iter().map(|&(slot, _, _, _, _)| slot).collect();
            for ((slot, outcome), &(_, token, _, _, ref readout)) in
                lanes_with(&slots, outcomes).into_iter().zip(chunk)
            {
                match outcome {
                    Ok(step) if step.count > 0 => {
                        self.slot(slot).draft = step.proposal();
                        self.commit(slot, step.committed(), events);
                    }
                    Ok(_) | Err(_) => {
                        self.slot(slot).draft = None;
                        self.decode_sampled_fallback(slot, token, readout.clone(), events);
                    }
                }
            }
        }
    }

    /// A lane drafts on its own only on its first verified step (or on every step for Bailing
    /// NextN). Lanes without a cached draft are drafted together in one batched call.
    fn verify(&mut self, lanes: Vec<(usize, u32, usize)>, events: &mut Vec<Event>) {
        let mut resolved: Vec<Option<(usize, u32, u32, usize)>> = vec![None; lanes.len()];
        let mut need_indices = Vec::new();
        let mut need_inputs = Vec::new();
        for (idx, &(slot, token, max_rows)) in lanes.iter().enumerate() {
            if let Some(draft) = self.slot(slot).draft.take() {
                resolved[idx] = Some((slot, token, draft, max_rows));
            } else {
                need_indices.push(idx);
                need_inputs.push((slot, token));
            }
        }
        if !need_inputs.is_empty() {
            let outcomes = self.device.mtp_draft_batch(&need_inputs);
            let slots: Vec<usize> = need_inputs.iter().map(|&(slot, _)| slot).collect();
            for (idx, (slot, outcome)) in need_indices.into_iter().zip(lanes_with(&slots, outcomes)) {
                let (_, token, max_rows) = lanes[idx];
                match outcome {
                    Ok(draft) => resolved[idx] = Some((slot, token, draft, max_rows)),
                    Err(error) => self.fail(slot, error, events),
                }
            }
        }
        let pairs: Vec<_> = resolved.into_iter().flatten().collect();
        if pairs.is_empty() {
            return;
        }
        if pairs.len() == 1 && self.slot(pairs[0].0).constraint.is_some() {
            let (slot, token, draft, max_rows) = pairs[0];
            let mut constraint = self.slot(slot).constraint.take().expect("constraint");
            let outcome = self.device.mtp_verify_constrained(slot, token, draft, max_rows, &mut constraint);
            let mask = constraint.mask();
            self.slot(slot).readout.mask = Some(mask);
            self.slot(slot).constraint = Some(constraint);
            match outcome {
                Ok(step) if step.count > 0 => {
                    self.slot(slot).draft = step.proposal();
                    self.commit(slot, step.committed(), events);
                }
                Ok(_) => self.fail(slot, TextError::other("the lane produced non-finite MTP verification logits".into()), events),
                Err(error) => self.fail(slot, error, events),
            }
            return;
        }
        for chunk in pairs.chunks(MAX_BATCH) {
            let outcomes = self.device.mtp_verify(chunk);
            let slots: Vec<usize> = chunk.iter().map(|&(slot, _, _, _)| slot).collect();
            for (slot, outcome) in lanes_with(&slots, outcomes) {
                match outcome {
                    Ok(step) if step.count > 0 => {
                        self.slot(slot).draft = step.proposal();
                        self.commit(slot, step.committed(), events);
                    }
                    Ok(_) => self.fail(slot, TextError::other("the lane produced non-finite MTP verification logits".into()), events),
                    Err(error) => self.fail(slot, error, events),
                }
            }
        }
    }
}

/// `slots` from the first at or after `cursor`, wrapping around. `slots` is ascending.
fn rotated(slots: &[usize], cursor: usize) -> impl Iterator<Item = usize> + '_ {
    let start = slots.partition_point(|&slot| slot < cursor);
    slots[start..].iter().chain(&slots[..start]).copied()
}

/// Advance `cursor` past every contiguous slot from its rotation head that ran in this step.
/// When all of them ran, only the head moves on, so each lane leads a step in turn.
fn advance_rotation(slots: &[usize], cursor: &mut usize, advanced: &[usize]) -> bool {
    if !slots.is_empty() && slots.iter().all(|slot| advanced.contains(slot)) {
        *cursor = rotated(slots, *cursor).next().expect("a slot") + 1;
        return true;
    }
    let mut head_advanced = false;
    for slot in rotated(slots, *cursor) {
        if !advanced.contains(&slot) {
            break;
        }
        *cursor = slot + 1;
        head_advanced = true;
    }
    head_advanced
}

/// Pair each lane with its outcome. A device that returns too few outcomes fails the rest.
fn lanes_with<T>(slots: &[usize], outcomes: Vec<Result<T, TextError>>) -> Vec<(usize, Result<T, TextError>)> {
    let mut outcomes = outcomes.into_iter();
    slots
        .iter()
        .map(|&slot| {
            let outcome = outcomes
                .next()
                .unwrap_or_else(|| Err(TextError::other("the device returned no outcome for the lane".into())));
            (slot, outcome)
        })
        .collect()
}

/// Snapshot state of an open model lane.
pub struct Capture {
    scope: CacheScope,
    canonical: Domain,
    ragged: Domain,
    canonical_chain: BlockChain,
    ragged_chain: BlockChain,
    /// Canonical snapshot boundary where the prompt's final anchor belongs.
    anchor_at: Option<usize>,
    /// Leading tokens whose attention blocks are already stored under `canonical`.
    canonical_prefix: usize,
    /// The boundary whose records were exported last, or the restored boundary.
    exported: Option<usize>,
}

impl Capture {
    pub fn from_opened(
        scope: CacheScope,
        canonical: Domain,
        ragged: Domain,
        anchor_at: Option<usize>,
        cached_tokens: usize,
        canonical_prefix: usize,
    ) -> Self {
        Self {
            scope,
            canonical,
            ragged,
            canonical_chain: BlockChain::default(),
            ragged_chain: BlockChain::default(),
            anchor_at,
            canonical_prefix,
            exported: (cached_tokens > 0).then_some(cached_tokens),
        }
    }

    fn due(&self, boundary: Option<(usize, bool)>) -> bool {
        boundary.is_some_and(|(at, _)| self.exported != Some(at))
    }

    pub fn restart(&mut self) {
        self.canonical_chain.clear();
        self.ragged_chain.clear();
        self.canonical_prefix = 0;
        self.exported = None;
    }

    fn writes_anchor(&self, at: usize, is_canonical_boundary: impl FnOnce() -> bool) -> bool {
        Some(at) == self.anchor_at || (shared_prefix_boundary(at) && is_canonical_boundary())
    }

    fn block_keys_for_range(&self, ragged: bool, start: usize, end: usize) -> Vec<BlockKey> {
        if ragged {
            self.ragged_chain.exported_keys_range(start, end)
        } else {
            self.canonical_chain.exported_keys_range(start, end)
        }
    }

    pub fn write_boundary(
        &mut self,
        session: &mut TextSession<'_>,
        prompt: &[u32],
        ragged: bool,
        required_pool_pages: Option<usize>,
    ) -> Result<Option<[u8; 32]>, TextError> {
        let Some((at, _)) = session.snapshot_boundary() else { return Ok(None) };
        if self.exported == Some(at) {
            return Ok(None);
        }
        self.exported = Some(at);
        // Cohort segments can end off the canonical grid. Keep reusable anchors only
        // where a later prompt can restore them.
        let write_anchor = self.writes_anchor(at, || session.prefill_boundaries(at + 1).contains(&at));
        let tip = if ragged {
            self.scope.capture_at_with_chains(
                &self.ragged,
                Some(&mut self.ragged_chain),
                Some((&self.canonical, Some(&mut self.canonical_chain), self.canonical_prefix)),
                session,
                prompt,
                write_anchor,
            )?
        } else {
            let stored = self.scope.capture_at_with_chains(
                &self.canonical,
                Some(&mut self.canonical_chain),
                None,
                session,
                prompt,
                write_anchor,
            )?;
            if stored.is_some() {
                self.canonical_prefix = self.canonical_prefix.max(at);
            }
            stored
        };
        if let Some(pool_pages) = required_pool_pages {
            if !session.has_qsa_paging() {
                return Err(TextError::snapshot_fault(
                    "live QSA paging inactive on required paged lane".into(),
                ));
            }
            if at.is_multiple_of(SNAPSHOT_BLOCK) {
                let promoted = session.qsa_promoted_blocks();
                let target = at / SNAPSHOT_BLOCK;
                if target > promoted {
                    let keys = self.block_keys_for_range(ragged, promoted, target);
                    if keys.len() != target - promoted {
                        return Err(TextError::snapshot_fault(
                            "live QSA boundary capture missing block keys for required paged lane".into(),
                        ));
                    }
                    let _ = session.promote_qsa_cold(&self.scope, at, &keys)?;
                }
            }
            let promoted_after = session.qsa_promoted_blocks();
            let next_chunk_rows = session.next_prefill_chunk_tokens().unwrap_or(0);
            if !crate::text::qsa_required_pool_fits(at, promoted_after, next_chunk_rows, pool_pages) {
                return Err(TextError::snapshot_fault(
                    "live QSA unpromoted dirty pages exceed required page pool".into(),
                ));
            }
        } else if session.has_qsa_paging() && at.is_multiple_of(SNAPSHOT_BLOCK) {
            let promoted = session.qsa_promoted_blocks();
            let target = at / SNAPSHOT_BLOCK;
            if target > promoted {
                let keys = self.block_keys_for_range(ragged, promoted, target);
                if keys.len() == target - promoted {
                    let _ = session.promote_qsa_cold(&self.scope, at, &keys)?;
                }
            }
        }
        Ok(tip.filter(|_| Some(at) == self.anchor_at).map(|key| key.0))
    }
}

struct ModelLane<'m> {
    session: TextSession<'m>,
    prompt: Vec<u32>,
    capture: Option<Capture>,
    live_qsa_paging_disabled: bool,
    qsa_paging: QsaPagingPolicy,
    mode: PrecisionMode,
    scheduled_plan: Plan,
    stop_ids: Vec<u32>,
    mtp: bool,
    dflash2: bool,
}

impl ModelLane<'_> {
    fn check_required_qsa_pool_before_prefill(&self, step_rows: usize) -> Result<(), TextError> {
        let QsaPagingPolicy::Required { pages } = self.qsa_paging else {
            return Ok(());
        };
        if !self.session.has_qsa_paging() {
            return Err(TextError::snapshot_fault(
                "live QSA paging inactive on required paged lane".into(),
            ));
        }
        let cursor = self.prompt.len().saturating_sub(self.session.prefill_remaining());
        let promoted_blocks = self.session.qsa_promoted_blocks();
        if !crate::text::qsa_required_pool_fits(cursor, promoted_blocks, step_rows, pages) {
            return Err(TextError::snapshot_fault(
                "live QSA paging dirty backlog exceeds bound pool".into(),
            ));
        }
        Ok(())
    }

    fn restart_prefill(&mut self) -> Result<(), TextError> {
        if self.live_qsa_paging_disabled {
            return Err(TextError::other(
                "repeated snapshot fault after disabling live QSA paging".into(),
            ));
        }
        self.live_qsa_paging_disabled = true;
        self.qsa_paging = QsaPagingPolicy::Disabled;
        self.session.model().verify_streaming_weights()?;
        self.session.start_text_prefill(self.prompt.clone())?;
        if let Some(capture) = &mut self.capture {
            capture.restart();
            self.session.hold_snapshot_point();
        }
        Ok(())
    }
}

/// Bounded LRU cache for device-resident visual embeddings keyed by `(sha256, grid_thw)`.
pub struct MediaLruCache<V> {
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<([u8; 32], [usize; 3]), (V, usize)>,
    order: VecDeque<([u8; 32], [usize; 3])>,
    hits: usize,
    misses: usize,
}

impl<V: Clone> MediaLruCache<V> {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn get(&mut self, key: &([u8; 32], [usize; 3])) -> Option<V> {
        if let Some((val, _)) = self.entries.get(key) {
            let cloned = val.clone();
            self.order.retain(|k| k != key);
            self.order.push_back(*key);
            self.hits += 1;
            Some(cloned)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: ([u8; 32], [usize; 3]), value: V, bytes: usize) {
        if self.max_entries == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some((_, old_bytes)) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            self.order.retain(|k| k != &key);
        }
        while self.entries.len() >= self.max_entries
            || self.used_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(evict_key) = self.order.pop_front() else {
                break;
            };
            if let Some((_, evicted_bytes)) = self.entries.remove(&evict_key) {
                self.used_bytes = self.used_bytes.saturating_sub(evicted_bytes);
            }
        }
        self.entries.insert(key, (value, bytes));
        self.order.push_back(key);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn hits(&self) -> usize {
        self.hits
    }

    pub fn misses(&self) -> usize {
        self.misses
    }
}

/// [`Device`] over the sessions of one loaded model.
pub struct ModelDevice<'m> {
    model: &'m TextModel,
    vision: Option<VisionEncoder>,
    vision_spec: Option<Arc<VisionSpec>>,
    vision_last_used: Option<Instant>,
    #[cfg(test)]
    pub(crate) vision_load_count: usize,
    media_cache: MediaLruCache<Arc<ImageEmbedding>>,
    lanes: Vec<Option<ModelLane<'m>>>,
    retired: Retired<TextSession<'m>>,
    /// The prefill steps held between two layers, with their slots.
    paused: Vec<(Vec<usize>, PrefillPause)>,
    origin: Instant,
}

impl<'m> ModelDevice<'m> {
    const MEDIA_CACHE_MAX_ENTRIES: usize = 16;
    const MEDIA_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

    pub fn new(model: &'m TextModel) -> Self {
        Self::with_vision(model, None)
    }

    pub fn with_vision(model: &'m TextModel, vision: Option<VisionEncoder>) -> Self {
        Self {
            model,
            vision,
            vision_spec: None,
            vision_last_used: None,
            #[cfg(test)]
            vision_load_count: 0,
            media_cache: MediaLruCache::new(Self::MEDIA_CACHE_MAX_ENTRIES, Self::MEDIA_CACHE_MAX_BYTES),
            lanes: Vec::new(),
            retired: Retired::default(),
            paused: Vec::new(),
            origin: Instant::now(),
        }
    }

    pub fn with_lazy_vision(model: &'m TextModel, vision_spec: Option<Arc<VisionSpec>>) -> Self {
        Self { vision_spec, ..Self::new(model) }
    }

    fn encode_media(&mut self, input: &DecodedImageInput) -> Result<Arc<ImageEmbedding>, TextError> {
        if self.vision.is_none()
            && let Some(spec) = &self.vision_spec
        {
            self.vision = Some(VisionEncoder::from_spec(spec).map_err(TextError::other)?);
            #[cfg(test)]
            {
                self.vision_load_count += 1;
            }
        }
        let vision = self.vision.as_ref().ok_or_else(|| {
            TextError::other("vision encoder is not available on this device".into())
        })?;
        let prepared = vision.spec().preprocess_resized(input).map_err(TextError::other)?;
        let encoded = vision.encode_prepared(&prepared).map_err(TextError::other)?;
        self.vision_last_used = Some(Instant::now());
        Ok(Arc::new(encoded))
    }

    pub fn needs_vision_load(&self, open: &SessionOpen) -> bool {
        self.vision.is_none() && open.media.iter().any(|media| {
            !self.media_cache.entries.contains_key(&(media.input.sha256, media.input.grid_thw))
        })
    }

    fn evict_vision(&mut self) -> u64 {
        if self.vision_spec.is_none() {
            return 0;
        }
        let Some(encoder) = self.vision.take() else { return 0; };
        let bytes = encoder.weight_bytes();
        if let Err(encoder) = encoder.try_release() {
            self.vision_last_used.get_or_insert_with(Instant::now);
            self.vision = Some(encoder);
            return 0;
        }
        self.vision_last_used = None;
        bytes
    }

    fn lane(&self, slot: usize) -> &ModelLane<'m> {
        self.lanes[slot].as_ref().expect("open model lane")
    }

    fn lane_mut(&mut self, slot: usize) -> &mut ModelLane<'m> {
        self.lanes[slot].as_mut().expect("open model lane")
    }

    #[cfg(test)]
    pub(crate) fn lane_session(&self, slot: usize) -> &TextSession<'m> {
        &self.lane(slot).session
    }

    #[cfg(test)]
    pub(crate) fn lane_session_mut(&mut self, slot: usize) -> &mut TextSession<'m> {
        &mut self.lane_mut(slot).session
    }

    /// The lanes of `slots`, in that order.
    fn group(&mut self, slots: &[usize]) -> Vec<&mut ModelLane<'m>> {
        let mut open: Vec<Option<&mut ModelLane<'m>>> =
            self.lanes.iter_mut().map(Option::as_mut).collect();
        slots.iter().map(|&slot| open[slot].take().expect("distinct open lanes")).collect()
    }

    fn resume_slot_with_restored(
        &mut self,
        slot: usize,
        state: SuspendedDeviceState,
        restored: Option<Restored>,
        context: Option<usize>,
    ) -> Result<Opened, TextError> {
        let mut session = match context {
            Some(context) => {
                let mut session = self.model.session(context)?;
                session.set_context_limit(context)?;
                session
            }
            None => self.model.session_unbounded()?,
        };
        session.set_precision_mode(state.mode);
        session.set_scheduled_plan(state.scheduled_plan)?;
        session.set_stop_ids(&state.stop_ids);
        if state.dflash2 {
            session.enable_dflash2()?;
        } else if state.mtp {
            session.enable_mtp()?;
        }
        let mut opened = Opened::default();
        let mut canonical_prefix = 0;
        let mut live_qsa_paging_disabled = state.live_qsa_paging_disabled;
        if let Some(restored) = restored {
            let start_result = if live_qsa_paging_disabled
                || matches!(state.qsa_paging, QsaPagingPolicy::Disabled)
            {
                restored.start_resident(&mut session, state.prompt.clone())
            } else {
                let forced_pages = match state.qsa_paging {
                    QsaPagingPolicy::Required { pages } => Some(pages),
                    QsaPagingPolicy::Auto | QsaPagingPolicy::Disabled => None,
                };
                restored.start_live_paged_with_pages(&mut session, state.prompt.clone(), forced_pages)
            };
            match start_result {
                Ok(()) => {
                    canonical_prefix = restored.canonical_prefix;
                    opened = Opened {
                        cached_tokens: restored.end,
                        tip: Some(restored.tip.0),
                        ragged: state.from_ragged,
                    };
                }
                Err(_) => self.model.verify_streaming_weights()?,
            }
        }
        if opened.cached_tokens == 0 {
            if live_qsa_paging_disabled {
                return Err(TextError::other(
                    "repeated snapshot fault after disabling live QSA paging".into(),
                ));
            }
            if matches!(state.qsa_paging, QsaPagingPolicy::Required { .. }) {
                return Err(TextError::other(
                    "suspended snapshot missing for required live QSA paging lane".into(),
                ));
            }
            live_qsa_paging_disabled = true;
            session.start_text_prefill(state.prompt.clone())?;
        }
        let capture = Some(Capture::from_opened(
            state.scope,
            state.canonical,
            state.ragged_domain,
            state.anchor_at,
            opened.cached_tokens,
            canonical_prefix,
        ));
        session.hold_snapshot_point();
        if slot >= self.lanes.len() {
            self.lanes.resize_with(slot + 1, || None);
        }
        self.lanes[slot] = Some(ModelLane {
            session,
            prompt: state.prompt,
            capture,
            live_qsa_paging_disabled,
            qsa_paging: state.qsa_paging,
            mode: state.mode,
            scheduled_plan: state.scheduled_plan,
            stop_ids: state.stop_ids,
            mtp: state.mtp,
            dflash2: state.dflash2,
        });
        Ok(opened)
    }
}

/// Session operations of a lossy decode step. Tests drive the step logic with a fake.
trait StepSession {
    type Savepoint: Copy;
    fn step_savepoint(&mut self) -> Result<Self::Savepoint, TextError>;
    fn rollback(&mut self, savepoint: Self::Savepoint) -> Result<(), TextError>;
    fn commit(&mut self, savepoint: Self::Savepoint) -> Result<(), TextError>;
    /// Switch to the exact plan at the step frontier and decode `input` with it.
    fn replay_exact(&mut self, input: u32) -> Result<u32, TextError>;
}

impl StepSession for TextSession<'_> {
    type Savepoint = SavepointId;

    fn step_savepoint(&mut self) -> Result<SavepointId, TextError> {
        TextSession::step_savepoint(self)
    }

    fn rollback(&mut self, savepoint: SavepointId) -> Result<(), TextError> {
        TextSession::rollback(self, savepoint)
    }

    fn commit(&mut self, savepoint: SavepointId) -> Result<(), TextError> {
        TextSession::commit(self, savepoint)
    }

    fn replay_exact(&mut self, input: u32) -> Result<u32, TextError> {
        self.set_plan(Plan::EXACT)?;
        let mut health = VfHealth::default();
        let token = self.decode_greedy_observed(input, Some(&mut health))?;
        if health.is_finite() {
            Ok(token)
        } else {
            Err(TextError::other("the lane produced non-finite logits after exact replay".into()))
        }
    }
}

/// Settle one external DFlash2 verification call. On a lossy NAX plan, a non-finite failure
/// downgrades the session to `Plan::EXACT` and retries the full block once.
fn settle_dflash2_step<T>(
    target: &mut T,
    plan: Plan,
    mut verify: impl FnMut(&mut T) -> Result<DFlash2Step, TextError>,
    set_exact: impl FnOnce(&mut T) -> Result<(), TextError>,
) -> Result<DFlash2Step, TextError> {
    let result = verify(target);
    let nonfinite = match &result {
        Ok(step) => step.nonfinite || step.count == 0,
        Err(err) => err.is_dflash2_nonfinite(),
    };
    if plan.intersects(Plan::DFLASH2_NAX_VERIFY) && nonfinite {
        set_exact(target)?;
        return verify(target);
    }
    result
}

/// Whether each lane of one plain-decode call runs a lossy plan, with the normalization the call uses.
fn lossy_lanes(plans: &[Plan], guards: &[bool]) -> Vec<bool> {
    precision::effective_plain_decode_plans(plans, |lane| guards[lane])
        .into_iter()
        .map(|plan| !plan.for_decode().is_exact())
        .collect()
}

/// Take a step savepoint for each lane that decodes with a lossy plan. A lane whose savepoint
/// fails leaves the call with that error, and the other lanes are planned again without it.
fn step_savepoints<S: StepSession + ?Sized>(
    sessions: &mut [&mut S], plans: &[Plan], guards: &[bool],
) -> (Vec<Option<S::Savepoint>>, Vec<Option<TextError>>) {
    let mut failed: Vec<Option<TextError>> = sessions.iter().map(|_| None).collect();
    loop {
        let live: Vec<usize> = (0..sessions.len()).filter(|&lane| failed[lane].is_none()).collect();
        let live_plans: Vec<Plan> = live.iter().map(|&lane| plans[lane]).collect();
        let live_guards: Vec<bool> = live.iter().map(|&lane| guards[lane]).collect();
        let mut savepoints: Vec<Option<S::Savepoint>> = sessions.iter().map(|_| None).collect();
        let mut replan = false;
        for (&lane, lossy) in live.iter().zip(lossy_lanes(&live_plans, &live_guards)) {
            if lossy {
                match sessions[lane].step_savepoint() {
                    Ok(savepoint) => savepoints[lane] = Some(savepoint),
                    Err(error) => {
                        failed[lane] = Some(error);
                        replan = true;
                    }
                }
            }
        }
        if !replan {
            return (savepoints, failed);
        }
        for (session, savepoint) in sessions.iter_mut().zip(savepoints) {
            if let Some(savepoint) = savepoint {
                let _ = session.commit(savepoint);
            }
        }
    }
}

/// Finish one decode step. A lossy lane with non-finite logits rolls back to its step savepoint
/// without a copy and replays `input` with the exact plan.
fn settle_decode_step<S: StepSession + ?Sized>(
    session: &mut S, input: u32, token: u32, finite: bool, savepoint: Option<S::Savepoint>,
) -> Result<u32, TextError> {
    let Some(savepoint) = savepoint else {
        return if finite { Ok(token) } else { Err(TextError::other("the lane produced non-finite logits".into())) };
    };
    if finite {
        session.commit(savepoint)?;
        return Ok(token);
    }
    session.rollback(savepoint)?;
    session.commit(savepoint)?;
    session.replay_exact(input)
}

/// Finish one MTP step. A non-finite lane returns `count == 0` at its input frontier, so a lossy
/// lane replays `token` with the exact plan.
fn settle_mtp_step<S: StepSession + ?Sized>(
    session: &mut S, token: u32, step: MtpStep, lossy: bool,
) -> Result<MtpStep, TextError> {
    if step.count > 0 || !lossy {
        return Ok(step);
    }
    session.replay_exact(token).map(|next| {
        let mut tokens = [0; MTP_VERIFY_ROWS];
        tokens[0] = next;
        MtpStep { tokens, count: 1, draft: u32::MAX }
    })
}

/// Finish one constrained MTP step. A non-finite lossy lane returns `count == 0` at its input
/// frontier, so it replays `token` with `Plan::EXACT` and `constraint.mask()` rather than
/// unconstrained `replay_exact`.
fn settle_constrained_mtp_step(
    plan_for_width_1: Plan,
    step: MtpStep,
    constraint: &mut Constraint,
    mut replay_masked: impl FnMut(&[u32]) -> Result<u32, TextError>,
) -> Result<MtpStep, TextError> {
    let lossy = !plan_for_width_1.for_decode().is_exact();
    if step.count > 0 || !lossy {
        return Ok(step);
    }
    let mask = constraint.mask();
    let next = replay_masked(mask.words.as_slice())?;
    constraint
        .advance(next)
        .map_err(|err| TextError::other(err.to_string()))?;
    let mut tokens = [0; MTP_VERIFY_ROWS];
    tokens[0] = next;
    Ok(MtpStep { tokens, count: 1, draft: u32::MAX })
}

impl Device for ModelDevice<'_> {
    fn decode_width(&self) -> usize {
        decode_width(self.model.kind())
    }

    fn defers_prefill(&self) -> bool {
        self.model.defers_prefill()
    }

    fn allows_mtp(&self, plan: Plan) -> bool {
        plan.allows_mtp(self.model.kind())
    }

    fn allows_dflash2(&self, plan: Plan, width: usize) -> bool {
        width == 1 && plan.allows_single_dflash2(self.model.kind())
    }

    fn batch_mtp(&self) -> bool {
        !matches!(self.model.kind(), ModelKind::Ernie55)
    }

    fn batch_copy(&self) -> bool {
        match self.model.kind() {
            ModelKind::Inkling2 | ModelKind::Ernie55 => true,
            ModelKind::DeepSeek41 => {
                std::env::var_os("VESPERFORGE_DSV41_COPY_BATCH").as_deref()
                    != Some(std::ffi::OsStr::new("0"))
            }
            _ => false,
        }
    }

    fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
        self.model.verify_streaming_weights()?;
        let mut session = match open.context {
            Some(context) => {
                let mut session = self.model.session(context)?;
                session.set_context_limit(context)?;
                session
            }
            None => self.model.session_unbounded()?,
        };
        session.set_precision_mode(open.mode);
        session.set_scheduled_plan(open.plan)?;
        // An MTP verification whose row 0 is terminal commits only row 0.
        session.set_stop_ids(&open.stop_ids);
        let has_media = !open.media.is_empty();
        if has_media && matches!(open.qsa_paging, QsaPagingPolicy::Required { .. }) {
            return Err(TextError::other(
                "live QSA paging is not supported for multimodal prompts".into(),
            ));
        }
        if open.dflash2 {
            if has_media {
                return Err(TextError::other("external DFlash2 requires a text-only prompt".into()));
            }
            session.enable_dflash2()?;
        } else if open.mtp {
            session.enable_mtp()?;
        }
        let mut opened = Opened::default();
        let anchor_at = self.model.layout().snapshot_point(open.prompt.len());
        let capture = if has_media {
            // M1 double-guard: media sessions never read or write ContextStore snapshots.
            None
        } else {
            match open.snapshots {
                Some(Snapshots { scope, canonical, ragged, restored, .. }) => {
                    let mut canonical_prefix = 0;
                    if let Some((restored, from_ragged)) = restored {
                        let start_result = match open.qsa_paging {
                            QsaPagingPolicy::Disabled => {
                                restored.start_resident(&mut session, open.prompt.clone())
                            }
                            QsaPagingPolicy::Auto => restored.start_live_paged_with_pages(
                                &mut session,
                                open.prompt.clone(),
                                None,
                            ),
                            QsaPagingPolicy::Required { pages } => restored
                                .start_live_paged_with_pages(
                                    &mut session,
                                    open.prompt.clone(),
                                    Some(pages),
                                ),
                        };
                        match start_result {
                            Ok(()) => {
                                canonical_prefix = restored.canonical_prefix;
                                opened = Opened { cached_tokens: restored.end, tip: Some(restored.tip.0), ragged: from_ragged };
                            }
                            // A snapshot that does not fit prefills from zero. Changed weights fail the lane.
                            Err(_) => self.model.verify_streaming_weights()?,
                        }
                    }
                    Some(Capture::from_opened(scope, canonical, ragged, anchor_at, opened.cached_tokens, canonical_prefix))
                }
                None => None,
            }
        };
        if has_media {
            let was_resident = self.vision.is_some();
            let mut spans = Vec::with_capacity(open.media.len());
            let mut encoded_in_open: std::collections::HashMap<([u8; 32], [usize; 3]), Arc<ImageEmbedding>> =
                std::collections::HashMap::new();
            for attachment in &open.media {
                let key = (attachment.input.sha256, attachment.input.grid_thw);
                let embedding = if let Some(cached) = encoded_in_open.get(&key) {
                    Arc::clone(cached)
                } else if let Some(cached) = self.media_cache.get(&key) {
                    encoded_in_open.insert(key, Arc::clone(&cached));
                    cached
                } else {
                    let encoded = self.encode_media(&attachment.input).inspect_err(|_| {
                        if !was_resident {
                            self.evict_vision();
                        }
                    })?;
                    self.media_cache.insert(key, Arc::clone(&encoded), encoded.byte_size());
                    encoded_in_open.insert(key, Arc::clone(&encoded));
                    encoded
                };
                spans.push(OwnedVisionSpan {
                    offset: attachment.offset,
                    first_row: attachment.first_row,
                    rows: attachment.rows,
                    grid_thw: [1, attachment.input.grid_thw[1], attachment.input.grid_thw[2]],
                    embedding,
                });
            }
            session.start_multimodal_prefill(open.prompt.clone(), spans).inspect_err(|_| {
                if !was_resident {
                    self.evict_vision();
                }
            })?;
        } else if opened.cached_tokens == 0 {
            session.start_text_prefill(open.prompt.clone())?;
            match open.qsa_paging {
                QsaPagingPolicy::Required { pages } => {
                    let cap = capture.as_ref().ok_or_else(|| {
                        TextError::other("live QSA paging required without snapshot capture".into())
                    })?;
                    session.enable_live_qsa_paging_exact(&cap.scope, pages)?;
                }
                QsaPagingPolicy::Disabled => {}
                QsaPagingPolicy::Auto => {
                    if let Some(ref cap) = capture {
                        session.maybe_enable_live_qsa_paging(&cap.scope, open.prompt.len())?;
                    }
                }
            }
        }
        if capture.is_some() {
            session.hold_snapshot_point();
        }
        if slot >= self.lanes.len() {
            self.lanes.resize_with(slot + 1, || None);
        }
        self.lanes[slot] = Some(ModelLane {
            session,
            prompt: open.prompt,
            capture,
            live_qsa_paging_disabled: false,
            qsa_paging: open.qsa_paging,
            mode: open.mode,
            scheduled_plan: open.plan,
            stop_ids: open.stop_ids,
            mtp: open.mtp,
            dflash2: open.dflash2,
        });
        Ok(opened)
    }

    fn close(&mut self, slot: usize) {
        self.paused.retain(|(slots, _)| !slots.contains(&slot));
        self.lanes[slot] = None;
    }

    fn retire(&mut self, slot: usize) -> bool {
        let session = self.lanes[slot].take().expect("open model lane").session;
        self.retired.retire(session);
        true
    }

    fn retired_due(&self, slots: &[usize]) -> Option<&'static str> {
        self.model.retired_due(slots.iter().map(|&slot| &self.lane(slot).session))
    }

    fn release_retired(&mut self, reason: &'static str) {
        self.retired.release(reason);
    }

    fn set_context_limit(&mut self, slot: usize, context_len: usize) -> Result<(), TextError> {
        self.lane_mut(slot).session.set_context_limit(context_len)
    }

    fn facts(&self, slot: usize) -> Facts {
        let lane = self.lane(slot);
        let session = &lane.session;
        let capture_due = lane.capture.as_ref().is_some_and(|capture| capture.due(session.snapshot_boundary()));
        Facts {
            plan: session.plan(),
            plain_plan: session.plain_decode_plan(),
            guard_nax_width: session.guards_nax_width(),
            mode: session.precision_mode(),
            context_left: session.context_left(),
            prefill_remaining: session.prefill_remaining(),
            mtp_ready: session.mtp_ready(),
            dflash2_ready: session.dflash2_active(),
            copy_ready: session.copy_ready(),
            capture_due,
            prefill_cohort: session.prefill_cohort_id(),
            has_media: session.has_media_prefill(),
        }
    }

    fn prefill(&mut self, slot: usize, readout: &Readout) -> Result<Option<u32>, TextError> {
        let lane = self.lane(slot);
        let step_rows = lane.session.next_prefill_chunk_tokens().unwrap_or(0);
        lane.check_required_qsa_pool_before_prefill(step_rows)?;
        self.lane_mut(slot).session.prefill_step_sampled(&readout.spec, readout.mask_words())
    }

    fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
        let planned_rows = {
            let refs: Vec<&TextSession<'_>> = slots.iter().map(|&slot| &self.lane(slot).session).collect();
            self.model
                .plan_cohort_lane_rows(&refs, CohortOrder::Fair)
                .unwrap_or_else(|_| refs.iter().map(|s| s.next_prefill_chunk_tokens().unwrap_or(0)).collect())
        };
        let checks: Vec<Result<(), TextError>> = slots
            .iter()
            .zip(planned_rows)
            .map(|(&slot, step_rows)| self.lane(slot).check_required_qsa_pool_before_prefill(step_rows))
            .collect();
        if checks.iter().any(Result::is_err) {
            return checks
                .into_iter()
                .map(|check| match check {
                    Ok(()) => Ok(CohortPrefill { chunks: Vec::new(), seed: None }),
                    Err(error) => Err(error),
                })
                .collect();
        }
        let model = self.model;
        let sampling: Vec<(&SamplingSpec, Option<&[u32]>)> = readouts
            .iter()
            .map(|readout| (&readout.spec, readout.mask_words()))
            .collect();
        let mut lanes = self.group(slots);
        let mut sessions: Vec<&mut TextSession<'_>> = lanes.iter_mut().map(|lane| &mut lane.session).collect();
        match model.prefill_cohort_until_sampled(&mut sessions, CohortOrder::Fair, None, Some(&sampling)) {
            Ok(Some(outcomes)) => outcomes.into_iter().map(Ok).collect(),
            Ok(None) => unreachable!("a step without a pause"),
            Err(error) => slots.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    fn prefill_until(
        &mut self, slots: &[usize], readouts: &[Readout], stop: &mut dyn FnMut(Duration) -> bool,
    ) -> Option<Vec<Result<CohortPrefill, TextError>>> {
        let (origin, model) = (self.origin, self.model);
        let cap = current_concurrent_prefill_cap();
        let mut poll = || stop(origin.elapsed());
        let held = self.paused.iter().position(|(held, _)| held == slots);
        if held.is_none() {
            let planned_rows = if let &[slot] = slots {
                vec![self.lane(slot).session.next_prefill_chunk_tokens_with_cap(cap).unwrap_or(0)]
            } else {
                let refs: Vec<&TextSession<'_>> = slots.iter().map(|&slot| &self.lane(slot).session).collect();
                model
                    .plan_cohort_lane_rows_with_cap(&refs, CohortOrder::Fair, cap)
                    .unwrap_or_else(|_| {
                        refs.iter()
                            .map(|s| s.next_prefill_chunk_tokens_with_cap(cap).unwrap_or(0))
                            .collect()
                    })
            };
            let checks: Vec<Result<(), TextError>> = slots
                .iter()
                .zip(planned_rows)
                .map(|(&slot, step_rows)| self.lane(slot).check_required_qsa_pool_before_prefill(step_rows))
                .collect();
            if checks.iter().any(Result::is_err) {
                return Some(
                    checks
                        .into_iter()
                        .map(|check| match check {
                            Ok(()) => Ok(CohortPrefill { chunks: Vec::new(), seed: None }),
                            Err(error) => Err(error),
                        })
                        .collect(),
                );
            }
        }
        let mut pause = held.map(|at| self.paused.swap_remove(at).1).unwrap_or_default();
        let until = PrefillUntil { pause: &mut pause, poll: &mut poll };
        let outcomes = if let &[slot] = slots {
            let readout = &readouts[0];
            self.lane_mut(slot)
                .session
                .prefill_step_until_capped(&readout.spec, readout.mask_words(), until, cap)
                .map(|outcome| outcome.map(|outcome| vec![outcome]))
        } else {
            let sampling: Vec<(&SamplingSpec, Option<&[u32]>)> = readouts
                .iter()
                .map(|readout| (&readout.spec, readout.mask_words()))
                .collect();
            let mut lanes = self.group(slots);
            let mut sessions: Vec<&mut TextSession<'_>> = lanes.iter_mut().map(|lane| &mut lane.session).collect();
            model.prefill_cohort_until_sampled_with_cap(
                &mut sessions,
                CohortOrder::Fair,
                Some(until),
                Some(&sampling),
                cap,
            )
        };
        match outcomes {
            Ok(Some(outcomes)) => Some(outcomes.into_iter().map(Ok).collect()),
            Ok(None) => {
                self.paused.push((slots.to_vec(), pause));
                None
            }
            Err(error) => Some(slots.iter().map(|_| Err(error.clone())).collect()),
        }
    }

    fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> {
        self.lane_mut(slot).restart_prefill()
    }

    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
        let model = self.model;
        let mut outcomes = Vec::with_capacity(lanes.len());
        for part in lanes.chunks(self.decode_width()) {
            let width = part.len();
            let slots: Vec<usize> = part.iter().map(|&(slot, _)| slot).collect();
            let mut group = self.group(&slots);
            let mut sessions: Vec<&mut TextSession<'_>> = group.iter_mut().map(|lane| &mut lane.session).collect();
            let plans: Vec<Plan> = sessions.iter().map(|session| session.plain_decode_plan()).collect();
            let guards: Vec<bool> = sessions.iter().map(|session| session.guards_nax_width()).collect();
            // Only lanes that decode with a lossy plan in this call pay for a step savepoint.
            let (savepoints, failed) = step_savepoints(&mut sessions, &plans, &guards);
            let mut results: Vec<Option<Result<u32, TextError>>> = failed.into_iter().map(|error| error.map(Err)).collect();
            let mut live = Vec::with_capacity(width);
            let mut inputs: Vec<(&mut TextSession<'_>, u32)> = Vec::with_capacity(width);
            for (lane, (session, &(_, token))) in sessions.into_iter().zip(part).enumerate() {
                if results[lane].is_none() {
                    live.push(lane);
                    inputs.push((session, token));
                }
            }
            if !inputs.is_empty() {
                let mut health = vec![VfHealth::default(); inputs.len()];
                match model.decode_batch_observed(&mut inputs, None, &mut health) {
                    Ok(tokens) => {
                        for (((session, input), token), (&lane, health)) in
                            inputs.iter_mut().zip(tokens).zip(live.iter().zip(&health))
                        {
                            results[lane] =
                                Some(settle_decode_step(&mut **session, *input, token, health.is_finite(), savepoints[lane]));
                        }
                    }
                    Err(error) => {
                        for ((session, _), &lane) in inputs.iter_mut().zip(&live) {
                            if let Some(savepoint) = savepoints[lane] {
                                let _ = session.rollback(savepoint);
                                let _ = session.commit(savepoint);
                            }
                            results[lane] = Some(Err(error.clone()));
                        }
                    }
                }
            }
            outcomes.extend(results.into_iter().map(|result| result.expect("every lane has an outcome")));
        }
        outcomes
    }

    fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<Result<u32, TextError>> {
        if lanes.is_empty() {
            return Vec::new();
        }
        let model = self.model;
        let slots: Vec<_> = lanes.iter().map(|lane| lane.0).collect();
        let mut group = self.group(&slots);
        let mut inputs: Vec<_> = group.iter_mut().zip(lanes).map(|(lane, (_, token, _))| {
            (&mut lane.session, *token)
        }).collect();
        let sampling: Vec<_> = lanes.iter().map(|(_, _, readout)| (&readout.spec, readout.mask_words())).collect();
        model.decode_sampled_batch(&mut inputs, &sampling)
            .unwrap_or_else(|error| lanes.iter().map(|_| Err(error.clone())).collect())
    }

    fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> Result<u32, TextError> {
        self.lane_mut(slot).session.decode_sampled(token, &readout.spec, readout.mask_words(), None)
    }

    fn mtp_draft(&mut self, slot: usize, token: u32) -> Result<u32, TextError> {
        self.lane_mut(slot).session.mtp_draft(token)
    }

    fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
        if self.model.kind() == ModelKind::Bailing && lanes.len() >= 2 {
            let model = self.model;
            let slots: Vec<usize> = lanes.iter().map(|&(slot, _)| slot).collect();
            let mut group = self.group(&slots);
            let mut inputs: Vec<(&mut TextSession<'_>, u32)> = group
                .iter_mut()
                .zip(lanes)
                .map(|(lane, &(_, token))| (&mut lane.session, token))
                .collect();
            return match model.mtp_draft_batch(&mut inputs) {
                Ok(drafts) => drafts.into_iter().map(Ok).collect(),
                Err(error) => lanes.iter().map(|_| Err(error.clone())).collect(),
            };
        }
        lanes.iter().map(|&(slot, token)| self.mtp_draft(slot, token)).collect()
    }

    fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
        let model = self.model;
        let slots: Vec<usize> = lanes.iter().map(|&(slot, _, _, _)| slot).collect();
        let mut group = self.group(&slots);
        let mut inputs: Vec<(&mut TextSession<'_>, u32, u32, usize)> = group
            .iter_mut()
            .zip(lanes)
            .map(|(lane, &(_, token, draft, max_rows))| (&mut lane.session, token, draft, max_rows))
            .collect();
        let plans: Vec<Plan> = inputs.iter().map(|(session, _, _, _)| session.plan()).collect();
        let guards: Vec<bool> = inputs.iter().map(|(session, _, _, _)| session.guards_nax_width()).collect();
        let lossy = lossy_lanes(&plans, &guards);
        match model.mtp_verify_batch(&mut inputs) {
            Ok(steps) => inputs
                .iter_mut()
                .zip(steps)
                .zip(lossy)
                .map(|(((session, token, _, _), step), lossy)| settle_mtp_step(&mut **session, *token, step, lossy))
                .collect(),
            Err(error) => lanes.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    fn mtp_verify_constrained(
        &mut self,
        slot: usize,
        token: u32,
        draft: u32,
        max_rows: usize,
        constraint: &mut Constraint,
    ) -> Result<MtpStep, TextError> {
        let session = &mut self.lane_mut(slot).session;
        let plan_w1 = session.decode_plan_for_width(1);
        let step = session.mtp_verify_constrained(token, draft, max_rows, constraint)?;
        settle_constrained_mtp_step(plan_w1, step, constraint, |mask_words| {
            session.set_plan(Plan::EXACT)?;
            session.decode_sampled(token, &SamplingSpec::default(), Some(mask_words), None)
        })
    }

    fn supports_sampled_mtp(&self) -> bool {
        self.model.supports_sampled_mtp()
    }

    fn mtp_draft_sampled(&mut self, slot: usize, token: u32, readout: &Readout) -> Result<u32, TextError> {
        self.lane_mut(slot)
            .session
            .mtp_draft_sampled(token, &readout.spec, readout.mask_words())
    }

    fn mtp_verify_sampled(
        &mut self,
        slot: usize,
        token: u32,
        draft: u32,
        max_rows: usize,
        readout: &Readout,
        constraint: Option<&mut Constraint>,
    ) -> Result<MtpStep, TextError> {
        self.lane_mut(slot)
            .session
            .mtp_verify_sampled(token, draft, max_rows, &readout.spec, constraint)
    }

    fn mtp_verify_sampled_batch(
        &mut self,
        lanes: &[(usize, u32, u32, usize, Readout)],
    ) -> Vec<Result<MtpStep, TextError>> {
        let model = self.model;
        let slots: Vec<usize> = lanes.iter().map(|&(slot, _, _, _, _)| slot).collect();
        let mut group = self.group(&slots);
        let mut inputs: Vec<(&mut TextSession<'_>, u32, u32, usize, &SamplingSpec)> = group
            .iter_mut()
            .zip(lanes)
            .map(|(lane, &(_, token, draft, max_rows, ref readout))| {
                (&mut lane.session, token, draft, max_rows, &readout.spec)
            })
            .collect();
        match model.mtp_verify_sampled_batch(&mut inputs) {
            Ok(steps) => steps.into_iter().map(Ok).collect(),
            Err(error) => lanes.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    fn dflash2_propose(&mut self, slot: usize, token: u32, readout: &Readout) -> Result<bool, TextError> {
        self.lane_mut(slot).session.dflash2_propose(token, &readout.spec)
    }

    fn dflash2_verify(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
    ) -> Result<DFlash2Step, TextError> {
        let session = &mut self.lane_mut(slot).session;
        let plan = session.plan();
        settle_dflash2_step(
            session,
            plan,
            |session| session.dflash2_verify_step(token, max_rows, &readout.spec),
            |session| session.set_plan(Plan::EXACT),
        )
    }

    fn dflash2_verify_constrained(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
        constraint: &mut Constraint,
    ) -> Result<DFlash2Step, TextError> {
        let session = &mut self.lane_mut(slot).session;
        let plan = session.plan();
        settle_dflash2_step(
            session,
            plan,
            |session| session.dflash2_verify_step_constrained(token, max_rows, &readout.spec, constraint),
            |session| session.set_plan(Plan::EXACT),
        )
    }

    fn replay_exact(&mut self, slot: usize, token: u32) -> Result<u32, TextError> {
        self.lane_mut(slot).session.replay_exact(token)
    }

    fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> Result<CopyStep, TextError> {
        self.lane_mut(slot).session.copy_step(token, max_rows)
    }

    fn copy_batch(&mut self, lanes: &[(usize, u32, usize)]) -> Result<Vec<DeepSeekCopyStep>, TextError> {
        let model = self.model;
        let slots: Vec<usize> = lanes.iter().map(|&(slot, _, _)| slot).collect();
        let mut group = self.group(&slots);
        let mut inputs: Vec<(&mut TextSession<'_>, u32, usize)> = group
            .iter_mut()
            .zip(lanes)
            .map(|(lane, &(_, token, max_rows))| (&mut lane.session, token, max_rows))
            .collect();
        model
            .decode_copy_batch(&mut inputs)
            .map(|steps| steps[..lanes.len()].iter().map(|step| step.into_copy_step()).collect())
    }

    fn supports_sampled_copy(&self) -> bool {
        self.model.supports_sampled_copy()
    }

    fn copy_sampled_ready(&self, slot: usize) -> bool {
        self.lane(slot).session.copy_sampled_ready()
    }

    fn copy_step_sampled(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
    ) -> Result<Option<DeepSeekCopyStep>, TextError> {
        self.lane_mut(slot)
            .session
            .copy_step_sampled(token, max_rows, &readout.spec)
    }

    fn copy_batch_sampled(
        &mut self,
        lanes: &[(usize, u32, usize, Readout)],
    ) -> Result<Vec<DeepSeekCopyStep>, TextError> {
        let model = self.model;
        let slots: Vec<usize> = lanes.iter().map(|&(slot, _, _, _)| slot).collect();
        let mut group = self.group(&slots);
        let mut inputs: Vec<(&mut TextSession<'_>, u32, usize, &SamplingSpec)> = group
            .iter_mut()
            .zip(lanes)
            .map(|(lane, &(_, token, max_rows, ref readout))| {
                (&mut lane.session, token, max_rows, &readout.spec)
            })
            .collect();
        model.decode_copy_sampled_batch(&mut inputs)
    }

    fn can_suspend_slot(&self, slot: usize) -> bool {
        if self.paused.iter().any(|(slots, _)| slots.contains(&slot)) {
            return false;
        }
        let Some(lane) = self.lanes.get(slot).and_then(Option::as_ref) else {
            return false;
        };
        if lane.session.has_media_prefill() || lane.session.prefill_cohort_id().is_some() {
            return false;
        }
        let Some(capture) = lane.capture.as_ref() else {
            return false;
        };
        if !capture.scope.can_persist_cold_blocks() {
            return false;
        }
        let Some((at, _)) = lane.session.snapshot_boundary() else {
            return false;
        };
        at > 0 && lane.session.prefill_boundaries(lane.prompt.len()).contains(&at)
    }

    fn supports_async_suspend(&self) -> bool {
        true
    }

    fn begin_suspend_slot(
        &mut self,
        slot: usize,
        ragged: bool,
        deadline: std::time::Instant,
    ) -> Result<Option<PreparedSuspendDevice>, TextError> {
        // Phase 1: check eligibility and queue the snapshot into the write-behind ring
        // without blocking on disk durability or closing the slot.
        if std::time::Instant::now() >= deadline || !self.can_suspend_slot(slot) {
            return Ok(None);
        }
        let (pending, scope, canonical, ragged_domain, anchor_at, from_ragged) = {
            let lane = self.lane_mut(slot);
            if lane.session.model().verify_streaming_weights().is_err() {
                return Ok(None);
            }
            let Some(capture) = lane.capture.as_mut() else {
                return Ok(None);
            };
            let queued = if ragged {
                capture.scope.queue_durable_at_with_chains(
                    &capture.ragged,
                    Some(&mut capture.ragged_chain),
                    Some((
                        &capture.canonical,
                        Some(&mut capture.canonical_chain),
                        capture.canonical_prefix,
                    )),
                    &mut lane.session,
                    &lane.prompt,
                    deadline,
                )
            } else {
                capture.scope.queue_durable_at_with_chains(
                    &capture.canonical,
                    Some(&mut capture.canonical_chain),
                    None,
                    &mut lane.session,
                    &lane.prompt,
                    deadline,
                )
            };
            let Ok(Some(pending)) = queued else {
                return Ok(None);
            };
            (
                pending,
                capture.scope.clone(),
                capture.canonical.clone(),
                capture.ragged.clone(),
                capture.anchor_at,
                ragged,
            )
        };
        let (prompt, mode, scheduled_plan, stop_ids, mtp, dflash2, live_qsa_paging_disabled, qsa_paging) = {
            let lane = self.lane(slot);
            (
                lane.prompt.clone(),
                lane.mode,
                lane.scheduled_plan,
                lane.stop_ids.clone(),
                lane.mtp,
                lane.dflash2,
                lane.live_qsa_paging_disabled,
                lane.qsa_paging,
            )
        };
        let plan = pending.plan().clone();
        let verify: SuspendVerifyTask = Box::new(move |cancel| {
            Ok(pending.wait_and_verify_before(deadline, Some(&cancel)))
        });
        Ok(Some(PreparedSuspendDevice {
            state: SuspendedDeviceState {
                plan,
                prompt,
                mode,
                scheduled_plan,
                stop_ids,
                mtp,
                dflash2,
                scope,
                canonical,
                ragged_domain,
                anchor_at,
                from_ragged,
                live_qsa_paging_disabled,
                qsa_paging,
            },
            verify,
        }))
    }

    fn finish_suspend_slot(&mut self, slot: usize) {
        self.close(slot);
        crate::text::mlx_synchronize_and_clear_cache();
    }

    fn suspend_slot(
        &mut self,
        slot: usize,
        ragged: bool,
        deadline: std::time::Instant,
    ) -> Result<Option<SuspendedDeviceState>, TextError> {
        let Some(prepared) = self.begin_suspend_slot(slot, ragged, deadline)? else {
            return Ok(None);
        };
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        match (prepared.verify)(cancel) {
            Ok(true) => {
                self.finish_suspend_slot(slot);
                Ok(Some(prepared.state))
            }
            Ok(false) | Err(_) => {
                self.abort_suspend_slot(slot);
                Ok(None)
            }
        }
    }

    fn prepare_resume(&self, state: &SuspendedDeviceState) -> Option<ResumePrepTask> {
        let streaming = self.model.streaming_weights();
        let scope = state.scope.clone();
        let plan = state.plan.clone();
        let live_qsa_paging_disabled = state.live_qsa_paging_disabled;
        let qsa_paging = state.qsa_paging;
        Some(Box::new(move || {
            streaming.verify()?;
            let restored = if live_qsa_paging_disabled || matches!(qsa_paging, QsaPagingPolicy::Disabled) {
                scope.load_resident(&plan)
            } else if matches!(qsa_paging, QsaPagingPolicy::Required { .. }) {
                scope.load_paged(&plan)
            } else {
                scope.load(&plan)
            };
            Ok(restored)
        }))
    }

    fn resume_slot(
        &mut self,
        slot: usize,
        state: SuspendedDeviceState,
        context: Option<usize>,
    ) -> Result<Opened, TextError> {
        self.model.verify_streaming_weights()?;
        let restored = if state.live_qsa_paging_disabled || matches!(state.qsa_paging, QsaPagingPolicy::Disabled) {
            state.scope.load_resident(&state.plan)
        } else if matches!(state.qsa_paging, QsaPagingPolicy::Required { .. }) {
            state.scope.load_paged(&state.plan)
        } else {
            state.scope.load(&state.plan)
        };
        self.resume_slot_with_restored(slot, state, restored, context)
    }

    fn resume_slot_prepared(
        &mut self,
        slot: usize,
        state: SuspendedDeviceState,
        restored: Option<Restored>,
        context: Option<usize>,
    ) -> Result<Opened, TextError> {
        self.resume_slot_with_restored(slot, state, restored, context)
    }

    fn capture(&mut self, slot: usize, ragged: bool) -> Result<Option<[u8; 32]>, TextError> {
        let lane = self.lane_mut(slot);
        let required_pool_pages = match lane.qsa_paging {
            QsaPagingPolicy::Required { pages } => Some(pages),
            QsaPagingPolicy::Auto | QsaPagingPolicy::Disabled => None,
        };
        let Some(capture) = lane.capture.as_mut() else { return Ok(None) };
        capture.write_boundary(&mut lane.session, &lane.prompt, ragged, required_pool_pages)
    }

    fn host_cache_memory(&self) -> Option<(u64, u64)> {
        self.model.host_cache_memory()
    }

    fn resident_weight_bytes(&self) -> Option<u64> {
        Some(self.model.resident_weight_bytes())
    }

    fn streamed_table_bytes(&self) -> u64 {
        self.model.streamed_table_bytes()
    }

    fn take_evicted_table_bytes(&mut self) -> u64 {
        self.model.take_evicted_table_bytes()
    }

    fn vision_resident_bytes(&self) -> u64 {
        self.vision.as_ref().map_or(0, VisionEncoder::weight_bytes)
    }

    fn evict_idle_vision(&mut self, idle_for: Duration) -> u64 {
        if self.vision_last_used.is_some_and(|last| last.elapsed() >= idle_for) {
            return self.evict_vision();
        }
        0
    }

    fn evict(&mut self) -> u64 {
        self.evict_tables_only().saturating_add(self.evict_vision())
    }

    fn evict_tables_only(&mut self) -> u64 {
        // In-memory snapshots are the cheapest memory, so they go before the tables.
        crate::context_store::memory::clear_all();
        let _ = self.model.evict_resident_tables_bytes();
        self.take_evicted_table_bytes()
    }

    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::RefCell,
        collections::{BTreeMap, BTreeSet},
        rc::Rc,
    };

    /// What the device was asked to do, in order.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Call {
        Prefill(usize),
        Cohort(Vec<usize>),
        /// The slots of a step that stopped and the layers it ran so far.
        Pause(Vec<usize>, usize),
        Decode(Vec<usize>),
        Sampled(usize),
        SampledBatch(Vec<usize>),
        Draft(usize),
        DraftBatch(Vec<usize>),
        /// Slot and `max_rows` of each lane.
        Verify(Vec<(usize, usize)>),
        VerifyConstrained(usize, usize),
        Copy(usize),
        CopyBatch(Vec<(usize, usize)>),
        DFlash2Propose(usize),
        DFlash2Verify(usize, usize),
        DFlash2VerifyConstrained(usize, usize),
        ReplayExact(usize),
        Capture(usize, bool),
        Open(usize),
        Close(usize),
        Retire(usize),
        /// The reason and the retired slots it frees.
        Release(&'static str, Vec<usize>),
        Evict,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum SnapshotFaultAt {
        Prefill,
        Cohort,
        Capture,
    }

    struct FakeLane {
        mode: PrecisionMode,
        plan: Plan,
        prompt: usize,
        cursor: usize,
        mtp: bool,
        dflash2: bool,
        dflash2_loaded: bool,
        drafted: bool,
        next: u32,
        boundary: Option<usize>,
        /// With snapshots, every multiple of this many rows is a boundary instead of `boundary`.
        every: Option<usize>,
        exported: Option<usize>,
        cohort: Option<u64>,
        has_media: bool,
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
        /// A capture exports the snapshot and so replays the lane's cohort. When unset, the
        /// snapshot store already holds the records and the capture leaves the cohort alone.
        capture_replays: bool,
    }

    /// Prompts default to 100-token chunks. Each lane emits `slot * 1000 + n` for its
    /// n-th token. Prefill costs 50 ms and decode costs 10 ms.
    #[derive(Default)]
    struct Fake {
        lanes: Vec<Option<FakeLane>>,
        chunk_rows: Option<usize>,
        /// Limit how many lanes advance in a cohort step.
        cohort_width: Option<usize>,
        calls: Rc<RefCell<Vec<Call>>>,
        clock: Duration,
        fail_decode: Option<usize>,
        /// Tokens one verification commits within its `max_rows` (2 when unset).
        verify_commits: Option<usize>,
        /// Context slots each lane has left (unbounded when unset).
        context_left: Option<usize>,
        /// Model deferred cohort state (no lane reports a cohort when unset).
        cohorts: Option<Cohorts>,
        /// Optional per-mode plan override for mixed-precision decode grouping tests.
        wide_m4_auto: bool,
        wide_m4_fast_kv: bool,
        /// The slot whose snapshot export finds changed weights.
        fail_capture: Option<usize>,
        snapshot_fault_at: Option<SnapshotFaultAt>,
        persistent_snapshot_fault: bool,
        fail_snapshot_restart: bool,
        /// The slot whose cohort chunk fails once it reaches the cursor.
        fail_cohort: Option<(usize, usize)>,
        /// Whether lanes report `copy_ready`.
        copy_ready: bool,
        /// Whether `Fake` advertises batched speculative copy decode.
        batch_copy: bool,
        /// Whether `Fake` disables batched MTP verification across multiple greedy lanes.
        single_lane_mtp: bool,
        /// Whether `Fake` records `DraftBatch` instead of falling back to per-lane `Draft`.
        batch_draft: bool,
        /// The slot whose draft fails in `mtp_draft_batch`.
        fail_draft: Option<usize>,
        /// Whether `copy_batch` returns an error.
        fail_copy_batch: bool,
        nonfinite_copy: bool,
        dflash2_guard_nax_width: bool,
        dflash2_loaded: bool,
        dflash2_checked_plans: Rc<RefCell<Vec<Plan>>>,
        dflash2_verify_commits: Option<usize>,
        dflash2_verify_stopped: bool,
        dflash2_verify_next_armed: Option<bool>,
        dflash2_nonfinite_verify: bool,
        dflash2_exact_retry_fails: bool,
        dflash2_deactivate_on_propose: bool,
        fail_dflash2_propose: Option<usize>,
        wide_decode: bool,
        decode_kind: Option<ModelKind>,
        /// Whether `copy_batch` returns zero-count steps.
        zero_copy_batch: bool,
        /// Keep the state of lanes that ended, and record opens and evictions (off when unset).
        retired: Option<Vec<usize>>,
        /// What the device answers when asked whether retired state can wait.
        due: Rc<RefCell<Option<&'static str>>>,
        /// Lanes with snapshots capture at every multiple of this many rows (only at row 100
        /// when unset).
        snapshot_every: Option<usize>,
        /// The id of every cohort the device starts, in order.
        started_cohorts: Rc<RefCell<Vec<u64>>>,
        /// The id of every cohort whose deferred work the device ran before a lane finished.
        replayed_cohorts: Rc<RefCell<Vec<u64>>>,
        /// Layers of a prefill step that can stop between them. Each costs 10 ms (off when zero).
        layers: usize,
        /// What a greedy decode step costs (10 ms when unset).
        decode_cost: Option<Duration>,
        /// Optional sequence of decode step costs consumed in order before falling back to `decode_cost`.
        decode_costs: std::collections::VecDeque<Duration>,
        /// What a prefill step costs when `layers == 0` (50 ms when unset).
        prefill_cost: Option<Duration>,
        /// The slots of each stopped step and the layers it ran.
        held: Vec<(Vec<usize>, usize)>,
        /// How often a prefill step asked whether to stop.
        polls: Rc<RefCell<usize>>,
        /// When true, fold per-lane sampling parameters into synthetic prefill seeds.
        apply_sampled_seed: bool,
    }

    impl Fake {
        fn lane(&mut self, slot: usize) -> &mut FakeLane {
            self.lanes[slot].as_mut().unwrap()
        }

        fn check_snapshot(&mut self, slot: usize, at: SnapshotFaultAt) -> Result<(), TextError> {
            if slot == 0 && self.snapshot_fault_at == Some(at) {
                if !self.persistent_snapshot_fault {
                    self.snapshot_fault_at = None;
                }
                return Err(TextError::snapshot_fault("cold cell read failed".into()));
            }
            Ok(())
        }

        fn apply_prefill_readout(&self, seed: Option<u32>, readout: &Readout) -> Option<u32> {
            let mut token = seed?;
            if let Some(mask) = &readout.mask
                && let Some(allowed) = pick_masked_token(mask)
            {
                return Some(allowed);
            }
            if self.apply_sampled_seed && readout.spec.temperature > 0.0 {
                let top_k = readout.spec.top_k.unwrap_or(0);
                let mix = (readout.spec.seed as u32)
                    .wrapping_mul(31)
                    .wrapping_add(readout.spec.temperature.to_bits() & 0xff)
                    .wrapping_add(readout.spec.top_p.to_bits() & 0xff)
                    .wrapping_add(top_k.wrapping_mul(7));
                token = token.wrapping_add((mix % 97) + 1);
            }
            Some(token)
        }

        fn chunk(&mut self, slot: usize) -> Option<u32> {
            let rows = self.chunk_rows.unwrap_or(100);
            self.chunk_with_rows(slot, rows)
        }

        fn chunk_with_rows(&mut self, slot: usize, rows: usize) -> Option<u32> {
            let lane = self.lane(slot);
            lane.cursor = (lane.cursor + rows).min(lane.prompt);
            (lane.cursor == lane.prompt).then(|| {
                lane.next += 1;
                slot as u32 * 1000 + lane.next
            })
        }

        /// Replay the lane's cohort and give the lane its state back.
        fn flush(&mut self, slot: usize) {
            if let Some(id) = self.lane(slot).cohort.take()
                && let Some(cohorts) = &mut self.cohorts
            {
                cohorts.drained.insert(id);
            }
        }

        /// The lanes whose upper layers the device still has to run, with their cohort.
        fn deferred(&self) -> Vec<(u64, usize)> {
            let drained = &self.cohorts.as_ref().unwrap().drained;
            self.lanes.iter().enumerate()
                .filter_map(|(slot, lane)| Some((lane.as_ref()?.cohort?, slot)))
                .filter(|(id, _)| !drained.contains(id))
                .collect()
        }

        /// Replay the lane's cohort before any of its lanes finished.
        fn replay(&mut self, slot: usize) {
            if let Some(&(id, _)) = self.deferred().iter().find(|&&(_, lane)| lane == slot) {
                self.replayed_cohorts.borrow_mut().push(id);
            }
            self.flush(slot);
        }

        /// Run one shared chunk of `slots` as the device does.
        fn cohort_chunk(&mut self, slots: &[usize]) -> Vec<Option<u32>> {
            let Some(cohorts) = &self.cohorts else {
                return slots.iter().map(|&slot| self.chunk(slot)).collect();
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
                    self.replay(slot);
                }
            }
            let short = slots.iter().all(|&slot| {
                let lane = self.lanes[slot].as_ref().unwrap();
                lane.prompt - lane.cursor <= PREFILL_SHORT_TOKENS
            });
            let seeds: Vec<Option<u32>> = slots.iter().map(|&slot| self.chunk(slot)).collect();
            if seeds.iter().any(Option::is_some) {
                for &slot in slots {
                    self.flush(slot);
                }
            } else if keep && first.is_none() && (!short || self.deferred().len() + slots.len() <= MAX_BATCH) {
                // A new cohort replays the oldest ones until its lanes fit.
                while let Some(&(_, oldest)) = self.deferred().iter().min_by_key(|(id, _)| id)
                    && self.deferred().len() + slots.len() > MAX_BATCH
                {
                    self.replay(oldest);
                }
                let cohorts = self.cohorts.as_mut().unwrap();
                cohorts.next += 1;
                let id = cohorts.next;
                cohorts.widths.insert(id, slots.len());
                self.started_cohorts.borrow_mut().push(id);
                for &slot in slots {
                    self.lane(slot).cohort = Some(id);
                }
            }
            seeds
        }

        fn token(&mut self, slot: usize) -> u32 {
            let lane = self.lane(slot);
            lane.next += 1;
            slot as u32 * 1000 + lane.next
        }
    }

    fn pick_masked_token(mask: &TokenMask) -> Option<u32> {
        // Prefer deterministic JSON/ThinkTags progression tokens before whitespace/other bytes
        // so constrained Fake tests drive real grammar state transitions instead of `\t` loops.
        const PREFERRED: &[u32] = &[
            256, // <think>
            257, // </think>
            b'{' as u32,
            b'"' as u32,
            b'o' as u32,
            b'k' as u32,
            b':' as u32,
            b't' as u32,
            b'r' as u32,
            b'u' as u32,
            b'e' as u32,
            b'}' as u32,
            258, // EOS
        ];
        if let Some(&id) = PREFERRED.iter().find(|&&id| mask.allows(id)) {
            return Some(id);
        }
        (0u32..(mask.words.len() as u32 * 32)).find(|&id| mask.allows(id))
    }

    impl Device for Fake {
        fn decode_width(&self) -> usize {
            decode_width(self.decode_kind.unwrap_or(if self.wide_decode {
                ModelKind::DeepSeek41
            } else {
                ModelKind::Inkling2
            }))
        }

        fn defers_prefill(&self) -> bool {
            self.cohorts.is_some()
        }

        fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
            if self.retired.is_some() {
                self.calls.borrow_mut().push(Call::Open(slot));
            }
            if slot >= self.lanes.len() {
                self.lanes.resize_with(slot + 1, || None);
            }
            self.lanes[slot] = Some(FakeLane {
                mode: open.mode,
                plan: open.plan,
                prompt: open.prompt.len(),
                cursor: 0,
                mtp: open.mtp,
                dflash2: open.dflash2,
                dflash2_loaded: open.dflash2 || self.dflash2_loaded,
                drafted: false,
                next: 0,
                boundary: open.context.map(|_| 100),
                every: open.context.and(self.snapshot_every),
                exported: None,
                cohort: None,
                has_media: !open.media.is_empty(),
            });
            Ok(Opened::default())
        }
        fn close(&mut self, slot: usize) {
            self.calls.borrow_mut().push(Call::Close(slot));
            self.held.retain(|(slots, _)| !slots.contains(&slot));
            self.lanes[slot] = None;
        }
        fn retire(&mut self, slot: usize) -> bool {
            let Some(retired) = &mut self.retired else {
                self.close(slot);
                return false;
            };
            retired.push(slot);
            self.calls.borrow_mut().push(Call::Retire(slot));
            self.lanes[slot] = None;
            true
        }
        fn retired_due(&self, _: &[usize]) -> Option<&'static str> {
            *self.due.borrow()
        }
        fn release_retired(&mut self, reason: &'static str) {
            let slots = self.retired.as_mut().map(std::mem::take).unwrap_or_default();
            self.calls.borrow_mut().push(Call::Release(reason, slots));
        }
        fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> {
            Ok(())
        }

        fn facts(&self, slot: usize) -> Facts {
            let lane = self.lanes[slot].as_ref().unwrap();
            let plan = match lane.mode {
                PrecisionMode::Auto if self.wide_m4_auto => Plan::C_VERIFY_NAX_QMV,
                PrecisionMode::Fast if self.wide_m4_fast_kv => Plan::C_QWEN_DFLASH_QMM,
                _ => lane.plan,
            };
            let plain_plan = if plan.contains(Plan::C_VERIFY_NAX_QMV)
                && (lane.dflash2 || lane.dflash2_loaded || self.dflash2_loaded)
            {
                Plan::EXACT
            } else {
                plan
            };
            Facts {
                plan,
                plain_plan,
                guard_nax_width: self.dflash2_guard_nax_width,
                mode: lane.mode,
                context_left: self.context_left.unwrap_or(1 << 20),
                prefill_remaining: lane.prompt.saturating_sub(lane.cursor),
                mtp_ready: lane.mtp && lane.cursor == lane.prompt,
                dflash2_ready: lane.dflash2 && lane.cursor == lane.prompt,
                copy_ready: self.copy_ready && lane.cursor == lane.prompt,
                capture_due: match lane.every {
                    Some(every) => lane.cursor > 0
                        && lane.cursor.is_multiple_of(every)
                        && lane.cursor < lane.prompt
                        && lane.exported != Some(lane.cursor),
                    None => lane.boundary.is_some_and(|at| lane.cursor == at && lane.exported != Some(at)),
                },
                prefill_cohort: lane.cohort,
                has_media: lane.has_media && lane.cursor < lane.prompt,
            }
        }
        fn prefill_until(
            &mut self, slots: &[usize], readouts: &[Readout], stop: &mut dyn FnMut(Duration) -> bool,
        ) -> Option<Vec<Result<CohortPrefill, TextError>>> {
            let held = self.held.iter().position(|(held, _)| held == slots);
            let mut layer = held.map_or(0, |at| self.held.swap_remove(at).1);
            assert!(
                !self.held.iter().any(|(held, _)| slots.iter().any(|slot| held.contains(slot))),
                "a held lane joined another step",
            );
            while layer + 1 < self.layers {
                layer += 1;
                self.clock += Duration::from_millis(10);
                *self.polls.borrow_mut() += 1;
                if stop(self.clock) {
                    self.calls.borrow_mut().push(Call::Pause(slots.to_vec(), layer));
                    self.held.push((slots.to_vec(), layer));
                    return None;
                }
            }
            Some(match slots {
                &[slot] => {
                    let cap = (self.layers == 0)
                        .then(current_concurrent_prefill_cap)
                        .flatten();
                    let natural_rows = self.chunk_rows.unwrap_or(100);
                    let lane = self.lanes[slot].as_ref().unwrap();
                    let remaining = lane.prompt.saturating_sub(lane.cursor);
                    let natural_step = remaining.min(natural_rows);
                    let can_cap = cap.is_some_and(|cap| {
                        cap > 0
                            && !lane.has_media
                            && lane.mode.allows_certified_defaults()
                            && natural_step > cap
                    });
                    if can_cap {
                        let capped_rows = cap.unwrap();
                        self.calls.borrow_mut().push(Call::Prefill(slot));
                        self.clock += self.prefill_cost.unwrap_or(Duration::from_millis(50));
                        let outcome = self.check_snapshot(slot, SnapshotFaultAt::Prefill).map(|()| {
                            let seed = self.chunk_with_rows(slot, capped_rows);
                            let seed = self.apply_prefill_readout(seed, &readouts[0]);
                            CohortPrefill { chunks: vec![capped_rows], seed }
                        });
                        vec![outcome]
                    } else {
                        vec![self.prefill(slot, &readouts[0]).map(|seed| CohortPrefill { chunks: Vec::new(), seed })]
                    }
                }
                _ => self.prefill_cohort(slots, readouts),
            })
        }
        fn prefill(&mut self, slot: usize, readout: &Readout) -> Result<Option<u32>, TextError> {
            self.calls.borrow_mut().push(Call::Prefill(slot));
            self.clock += self.prefill_cost.unwrap_or(Duration::from_millis(50));
            self.check_snapshot(slot, SnapshotFaultAt::Prefill)?;
            let seed = self.cohort_chunk(&[slot])[0];
            Ok(self.apply_prefill_readout(seed, readout))
        }
        fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
            self.calls.borrow_mut().push(Call::Cohort(slots.to_vec()));
            self.clock += Duration::from_millis(50);
            let width = self.cohort_width.unwrap_or(slots.len()).min(slots.len());
            let (active, skipped) = slots.split_at(width);
            let rows: Vec<_> = active.iter().map(|&slot| {
                let lane = self.lane(slot);
                lane.prompt.saturating_sub(lane.cursor)
            }).collect();
            let rows_per_chunk = self.chunk_rows.unwrap_or(100);
            let seeds = self.cohort_chunk(active);
            let applied: Vec<Option<u32>> = seeds
                .into_iter()
                .zip(&readouts[..width])
                .map(|(seed, readout)| self.apply_prefill_readout(seed, readout))
                .collect();
            active.iter().zip(applied).zip(rows)
                .map(|((&slot, seed), remaining)| {
                    self.check_snapshot(slot, SnapshotFaultAt::Cohort)?;
                    if self.fail_cohort == Some((slot, self.lanes[slot].as_ref().unwrap().cursor)) {
                        Err(TextError::other("non-finite".into()))
                    } else {
                        Ok(CohortPrefill { chunks: vec![remaining.min(rows_per_chunk)], seed })
                    }
                })
                .chain(skipped.iter().map(|_| Ok(CohortPrefill::default())))
                .collect()
        }
        fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
            self.calls.borrow_mut().push(Call::Decode(lanes.iter().map(|l| l.0).collect()));
            self.clock += self
                .decode_costs
                .pop_front()
                .or(self.decode_cost)
                .unwrap_or(Duration::from_millis(10));
            let plans: Vec<Plan> = lanes.iter().map(|&(slot, _)| self.facts(slot).plain_plan).collect();
            let effective = precision::effective_decode_plans_with_nax_guard(
                &plans,
                |_| self.dflash2_guard_nax_width,
            );
            if let Some(&first) = effective.first()
                && !effective.iter().all(|&plan| plan == first)
            {
                return lanes
                    .iter()
                    .map(|_| Err(TextError::other("decode lanes must share one precision plan".into())))
                    .collect();
            }
            if lanes.len() > 1 {
                for &(slot, _) in lanes {
                    self.lane(slot).dflash2 = false;
                }
            }
            lanes.iter().map(|&(slot, _)| {
                if self.fail_decode == Some(slot) {
                    Err(TextError::other("non-finite".into()))
                } else {
                    Ok(self.token(slot))
                }
            }).collect()
        }
        fn batch_mtp(&self) -> bool {
            !self.single_lane_mtp
        }
        fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<Result<u32, TextError>> {
            self.calls.borrow_mut().push(Call::SampledBatch(lanes.iter().map(|lane| lane.0).collect()));
            let mut plans: Vec<Plan> = lanes.iter().map(|&(slot, _, _)| self.facts(slot).plain_plan).collect();
            for (plan, &(_, _, ref readout)) in plans.iter_mut().zip(lanes) {
                if !readout.greedy() {
                    *plan = plan.for_sampled_decode();
                }
            }
            let effective = precision::effective_decode_plans_with_nax_guard(
                &plans,
                |_| self.dflash2_guard_nax_width,
            );
            if let Some(&first) = effective.first()
                && !effective.iter().all(|&plan| plan == first)
            {
                return lanes
                    .iter()
                    .map(|_| Err(TextError::other("decode lanes must share one precision plan".into())))
                    .collect();
            }
            if lanes.len() > 1 {
                for &(slot, _, _) in lanes {
                    self.lane(slot).dflash2 = false;
                }
            }
            lanes.iter().map(|(slot, token, readout)| self.decode_one(*slot, *token, readout)).collect()
        }
        fn decode_one(&mut self, slot: usize, _: u32, readout: &Readout) -> Result<u32, TextError> {
            self.calls.borrow_mut().push(Call::Sampled(slot));
            self.clock += Duration::from_millis(10);
            if let Some(mask) = &readout.mask
                && let Some(allowed) = pick_masked_token(mask)
            {
                return Ok(allowed);
            }
            Ok(self.token(slot))
        }
        fn mtp_draft(&mut self, slot: usize, _: u32) -> Result<u32, TextError> {
            self.calls.borrow_mut().push(Call::Draft(slot));
            self.lane(slot).drafted = true;
            Ok(7)
        }
        fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
            if !self.batch_draft {
                return lanes.iter().map(|&(slot, token)| self.mtp_draft(slot, token)).collect();
            }
            self.calls.borrow_mut().push(Call::DraftBatch(lanes.iter().map(|l| l.0).collect()));
            lanes.iter().map(|&(slot, _)| {
                if self.fail_draft == Some(slot) {
                    Err(TextError::other("draft failed".into()))
                } else {
                    self.lane(slot).drafted = true;
                    Ok(7)
                }
            }).collect()
        }
        fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
            self.calls.borrow_mut().push(Call::Verify(lanes.iter().map(|l| (l.0, l.3)).collect()));
            self.clock += Duration::from_millis(12);
            let commits = self.verify_commits.unwrap_or(2);
            lanes.iter().map(|&(slot, _, _, max_rows)| {
                let count = commits.min(max_rows).min(crate::text::MTP_VERIFY_ROWS);
                let mut tokens = [0; crate::text::MTP_VERIFY_ROWS];
                for token in &mut tokens[..count] {
                    *token = self.token(slot);
                }
                Ok(MtpStep { tokens, count, draft: 7 })
            }).collect()
        }
        fn batch_copy(&self) -> bool {
            self.batch_copy
        }
        fn allows_dflash2(&self, plan: Plan, width: usize) -> bool {
            self.dflash2_checked_plans.borrow_mut().push(plan);
            width == 1 && plan.allows_single_dflash2(ModelKind::Qwen27)
        }
        fn dflash2_propose(&mut self, slot: usize, _: u32, _: &Readout) -> Result<bool, TextError> {
            self.calls.borrow_mut().push(Call::DFlash2Propose(slot));
            if self.fail_dflash2_propose == Some(slot) {
                return Err(TextError::other("dflash2 propose failed".into()));
            }
            if self.dflash2_deactivate_on_propose {
                self.lane(slot).dflash2 = false;
                return Ok(false);
            }
            Ok(true)
        }
        fn dflash2_verify(
            &mut self, slot: usize, _: u32, max_rows: usize, _: &Readout,
        ) -> Result<DFlash2Step, TextError> {
            let plan = self.lane(slot).plan;
            settle_dflash2_step(
                self,
                plan,
                |fake| {
                    fake.calls.borrow_mut().push(Call::DFlash2Verify(slot, max_rows));
                    fake.clock += Duration::from_millis(12);
                    let cur_plan = fake.lane(slot).plan;
                    if fake.dflash2_nonfinite_verify
                        && (!cur_plan.is_exact() || fake.dflash2_exact_retry_fails)
                    {
                        return Err(TextError::other("non-finite text logits".into()));
                    }
                    let commits = fake.dflash2_verify_commits.unwrap_or(3).min(max_rows).min(8);
                    let mut tokens = [0u32; crate::text::DFLASH2_SINGLE_VERIFY_ROWS];
                    for token in &mut tokens[..commits] {
                        *token = fake.token(slot);
                    }
                    Ok(DFlash2Step {
                        tokens,
                        count: commits,
                        stopped: fake.dflash2_verify_stopped,
                        nonfinite: false,
                        next_armed: fake.dflash2_verify_next_armed.unwrap_or(true),
                    })
                },
                |fake| {
                    fake.lane(slot).plan = Plan::EXACT;
                    Ok(())
                },
            )
        }
        fn mtp_verify_constrained(
            &mut self,
            slot: usize,
            _: u32,
            _: u32,
            max_rows: usize,
            constraint: &mut Constraint,
        ) -> Result<MtpStep, TextError> {
            self.calls.borrow_mut().push(Call::VerifyConstrained(slot, max_rows));
            self.clock += Duration::from_millis(12);
            let commits = self.verify_commits.unwrap_or(2).min(max_rows).min(crate::text::MTP_VERIFY_ROWS);
            let mut tokens = [0u32; crate::text::MTP_VERIFY_ROWS];
            let mut count = 0usize;
            for item in &mut tokens[..commits] {
                let mask = constraint.mask();
                let Some(next) = pick_masked_token(&mask) else {
                    break;
                };
                constraint.advance(next).map_err(|err| TextError::other(err.to_string()))?;
                *item = next;
                count += 1;
                if constraint.finished() || next == 258 {
                    break;
                }
            }
            Ok(MtpStep { tokens, count, draft: 7 })
        }
        fn dflash2_verify_constrained(
            &mut self,
            slot: usize,
            _: u32,
            max_rows: usize,
            _: &Readout,
            constraint: &mut Constraint,
        ) -> Result<DFlash2Step, TextError> {
            self.calls.borrow_mut().push(Call::DFlash2VerifyConstrained(slot, max_rows));
            self.clock += Duration::from_millis(12);
            let commits = self.dflash2_verify_commits.unwrap_or(3).min(max_rows).min(8);
            let mut tokens = [0u32; crate::text::DFLASH2_SINGLE_VERIFY_ROWS];
            let mut count = 0usize;
            for item in &mut tokens[..commits] {
                let mask = constraint.mask();
                let Some(next) = pick_masked_token(&mask) else {
                    break;
                };
                constraint.advance(next).map_err(|err| TextError::other(err.to_string()))?;
                *item = next;
                count += 1;
                if constraint.finished() || next == 258 {
                    break;
                }
            }
            Ok(DFlash2Step {
                tokens,
                count,
                stopped: constraint.finished() || self.dflash2_verify_stopped,
                nonfinite: false,
                next_armed: self.dflash2_verify_next_armed.unwrap_or(true),
            })
        }
        fn replay_exact(&mut self, slot: usize, _: u32) -> Result<u32, TextError> {
            self.calls.borrow_mut().push(Call::ReplayExact(slot));
            self.lane(slot).plan = Plan::EXACT;
            Ok(self.token(slot))
        }

        fn copy_step(&mut self, slot: usize, _: u32, max_rows: usize) -> Result<CopyStep, TextError> {
            self.calls.borrow_mut().push(Call::Copy(slot));
            self.clock += Duration::from_millis(10);
            if self.nonfinite_copy {
                return Err(TextError::copy_nonfinite(1, "non-finite text logits"));
            }
            let count = 2usize.min(max_rows);
            let mut tokens = [0; 8];
            for item in &mut tokens[..count] {
                *item = self.token(slot);
            }
            Ok(CopyStep { tokens, count })
        }
        fn copy_batch(&mut self, lanes: &[(usize, u32, usize)]) -> Result<Vec<DeepSeekCopyStep>, TextError> {
            self.calls.borrow_mut().push(Call::CopyBatch(lanes.iter().map(|&(s, _, m)| (s, m)).collect()));
            self.clock += Duration::from_millis(10);
            if self.nonfinite_copy {
                return Err(TextError::copy_nonfinite(lanes.len(), "non-finite DeepSeek copy batch logits"));
            }
            if self.fail_copy_batch {
                return Err(TextError::other("copy batch failed".into()));
            }
            if self.zero_copy_batch {
                return Ok(lanes.iter().map(|_| CopyStep { tokens: [0; 16], count: 0 }).collect());
            }
            Ok(lanes.iter().map(|&(slot, _, max_rows)| {
                let count = 2usize.min(max_rows);
                let mut tokens = [0; 16];
                for item in &mut tokens[..count] {
                    *item = self.token(slot);
                }
                CopyStep { tokens, count }
            }).collect())
        }
        fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> {
            if self.fail_snapshot_restart {
                return Err(TextError::other("snapshot restart failed".into()));
            }
            self.flush(slot);
            let lane = self.lane(slot);
            lane.cursor = 0;
            lane.exported = None;
            Ok(())
        }
        fn capture(&mut self, slot: usize, ragged: bool) -> Result<Option<[u8; 32]>, TextError> {
            self.calls.borrow_mut().push(Call::Capture(slot, ragged));
            if self.cohorts.as_ref().is_some_and(|cohorts| cohorts.capture_replays) {
                self.flush(slot);
            }
            self.check_snapshot(slot, SnapshotFaultAt::Capture)?;
            let lane = self.lane(slot);
            lane.exported = if lane.every.is_some() { Some(lane.cursor) } else { lane.boundary };
            if self.fail_capture == Some(slot) {
                return Err(TextError::other("changed weights".into()));
            }
            Ok(Some([slot as u8; 32]))
        }
        fn evict(&mut self) -> u64 {
            if self.retired.is_some() {
                self.calls.borrow_mut().push(Call::Evict);
            }
            0
        }
        fn now(&self) -> Duration {
            self.clock
        }
    }

    type Due = Rc<RefCell<Option<&'static str>>>;

    /// `count` greedy lanes that each decoded twice on a device that keeps retired state.
    fn decoding_lanes(count: usize) -> (TextEngine, Rc<RefCell<Vec<Call>>>, Due, Vec<LaneId>) {
        let device = Fake { retired: Some(Vec::new()), ..Fake::default() };
        let due = device.due.clone();
        let (mut engine, calls) = engine_with(device);
        let lanes: Vec<_> = (0..count)
            .map(|_| engine.admit(spec(100, 100, PrecisionMode::Auto, true, false)).unwrap().0)
            .collect();
        while lanes.iter().any(|&lane| engine.tokens(lane) < Some(103)) {
            engine.tick();
        }
        calls.borrow_mut().clear();
        (engine, calls, due, lanes)
    }

    fn spec(prompt: usize, limit: u64, mode: PrecisionMode, greedy: bool, mtp: bool) -> LaneSpec {
        LaneSpec {
            open: SessionOpen {
                prompt: vec![1; prompt],
                context: None,
                stop_ids: Vec::new(),
                mode,
                plan: Plan::EXACT,
                mtp, dflash2: false,
                qsa_paging: Default::default(),
                snapshots: None, media: Vec::new() },
            readout: Readout {
                spec: SamplingSpec { temperature: if greedy { 0.0 } else { 0.7 }, ..SamplingSpec::default() },
                mask: None,
            },
            limit,
        }
    }

    fn engine() -> (TextEngine, Rc<RefCell<Vec<Call>>>) {
        engine_with(Fake::default())
    }

    fn engine_with(device: Fake) -> (TextEngine, Rc<RefCell<Vec<Call>>>) {
        let calls = device.calls.clone();
        (TextEngine::new(Box::new(device)), calls)
    }

    fn run(engine: &mut TextEngine) -> Vec<Event> {
        let mut events = Vec::new();
        while engine.has_work() {
            events.extend(engine.tick());
        }
        events
    }

    /// The events of a tick other than prefill progress.
    fn without_progress(events: Vec<Event>) -> Vec<Event> {
        events.into_iter().filter(|event| !matches!(event, Event::Prefilled { .. })).collect()
    }

    fn tokens_of(events: &[Event], lane: LaneId) -> Vec<u32> {
        events.iter().flat_map(|event| match event {
            Event::Started { lane: id, token } if *id == lane => vec![*token],
            Event::Tokens { lane: id, tokens } if *id == lane => tokens.clone(),
            _ => Vec::new(),
        }).collect()
    }

    /// A device with 40-layer prefill steps of 1024 tokens that can stop between layers.
    fn layered() -> Fake {
        Fake { chunk_rows: Some(1024), layers: 40, ..Fake::default() }
    }

    fn on_arrival(arrived: &dyn Fn() -> bool) -> Interrupts<'_> {
        Interrupts { arrived, cancelled: &|| false }
    }

    fn auto(prompt: usize, limit: u64) -> LaneSpec {
        spec(prompt, limit, PrecisionMode::Auto, true, false)
    }

    #[test]
    fn a_long_step_runs_whole_while_nothing_waits() {
        let (mut engine, calls) = engine_with(layered());
        let long = engine.admit(auto(5000, 3)).unwrap().0;
        let events = run(&mut engine);
        assert_eq!(tokens_of(&events, long), [1, 2, 3]);
        let calls = calls.borrow();
        assert_eq!(calls[..5], [0; 5].map(Call::Prefill));
        assert!(calls[5..].iter().all(|call| *call == Call::Decode(vec![0])));
    }

    #[test]
    fn an_arrival_stops_a_long_step_and_a_short_prompt_runs_first() {
        for (lanes, held) in [(1, vec![0]), (3, vec![0, 1, 2])] {
            let device = layered();
            let polls = device.polls.clone();
            let (mut engine, calls) = engine_with(device);
            let long: Vec<_> = (0..lanes).map(|_| engine.admit(auto(5000, 1)).unwrap().0).collect();
            let events = engine.tick_until(on_arrival(&|| *polls.borrow() >= 5));
            assert!(events.is_empty());
            assert_eq!(engine.paused().collect::<Vec<_>>(), long);
            let short = engine.admit(auto(300, 1)).unwrap().0;
            // Another long prompt waits until the held step ends.
            engine.admit(auto(5000, 1)).unwrap();
            assert_eq!(tokens_of(&engine.tick(), short), [lanes as u32 * 1000 + 1]);
            assert_eq!(engine.paused().count(), lanes);
            engine.release(short);
            engine.tick();
            assert_eq!(engine.paused().count(), 0);
            let step = if lanes == 1 { Call::Prefill(0) } else { Call::Cohort(held.clone()) };
            assert_eq!(calls.borrow()[..], [
                Call::Pause(held, 5), Call::Prefill(lanes), Call::Close(lanes), step,
            ]);
            let events = run(&mut engine);
            for lane in long {
                assert_eq!(tokens_of(&events, lane), [lane.slot * 1000 + 1]);
            }
        }
    }

    #[test]
    fn a_stream_of_short_arrivals_leaves_long_steps_their_turn() {
        let (mut engine, calls) = engine_with(Fake { cohorts: Some(Cohorts::default()), ..layered() });
        engine.admit(auto(5000, 1)).unwrap();
        for _ in 0..60 {
            for event in engine.tick_until(on_arrival(&|| true)) {
                if let Event::Started { lane, .. } = event {
                    engine.release(lane);
                }
            }
            if engine.open_slots().count() == 0 {
                break;
            }
            if engine.open_slots().all(|slot| slot == 0) {
                engine.admit(auto(300, 1)).unwrap();
            }
        }
        let calls = calls.borrow();
        let long: Vec<_> = calls.iter().enumerate().filter(|(_, call)| **call == Call::Prefill(0)).map(|(i, _)| i).collect();
        assert_eq!(long.len(), 5, "{calls:?}");
        for pair in long.windows(2) {
            let shorts = calls[pair[0] + 1..pair[1]].iter().filter(|call| **call == Call::Prefill(1)).count();
            assert!(shorts <= PREFILL_SHORT_BURST_LIMIT as usize, "{calls:?}");
        }
    }

    #[test]
    fn a_prefill_step_stops_for_decode_after_its_share_of_device_time() {
        let (mut engine, calls) = engine_with(layered());
        let live = engine.admit(auto(100, 1000)).unwrap().0;
        engine.tick();
        // The last chunk leaves the long class, because this device holds no cohort.
        let long = engine.admit(auto(5000, 1)).unwrap().0;
        let (mut prefill, mut decode) = (Duration::ZERO, Duration::ZERO);
        let mut events = Vec::new();
        while tokens_of(&events, long).is_empty() {
            let before = (engine.device.now(), calls.borrow().len());
            events.extend(engine.tick());
            let spent = engine.device.now() - before.0;
            if matches!(calls.borrow()[before.1], Call::Decode(_)) {
                decode += spent;
            } else {
                // The final layer of a step costs the fake device 50 ms.
                assert!(spent <= PREFILL_SLICE + Duration::from_millis(60), "{spent:?}");
                prefill += spent;
            }
        }
        assert!(prefill.abs_diff(decode) <= 2 * PREFILL_SLICE, "{prefill:?} {decode:?}");
        assert!(!tokens_of(&events, live).is_empty());
        assert_eq!(calls.borrow().iter().filter(|call| **call == Call::Prefill(1)).count(), 5);
    }

    /// A decode step longer than the slice leaves prefill with owed time. Decode still runs after
    /// each slice, also while a short and a long step are both held.
    #[test]
    fn decode_runs_after_each_slice_when_it_costs_more_than_one() {
        let (mut engine, calls) = engine_with(Fake { decode_cost: Some(Duration::from_millis(300)), ..layered() });
        let live = engine.admit(auto(100, 1000)).unwrap().0;
        engine.tick();
        let long = engine.admit(auto(5000, 1)).unwrap().0;
        let mut short = None;
        let (mut events, mut waited, mut both_held) = (Vec::new(), Duration::ZERO, false);
        while tokens_of(&events, long).is_empty() {
            if short.is_none() && engine.paused().count() == 1 {
                short = Some(engine.admit(auto(300, 1)).unwrap().0);
            }
            let before = (engine.device.now(), calls.borrow().len());
            events.extend(engine.tick());
            if matches!(calls.borrow()[before.1], Call::Decode(_)) {
                waited = Duration::ZERO;
            } else {
                waited += engine.device.now() - before.0;
                // The final layer of a step costs the fake device 50 ms.
                assert!(waited <= PREFILL_SLICE + Duration::from_millis(50), "{waited:?}");
            }
            both_held |= engine.paused().count() == 2;
        }
        assert!(both_held, "{:?}", calls.borrow());
        assert_eq!(tokens_of(&events, short.unwrap()), [2001]);
        assert!(!tokens_of(&events, live).is_empty());
    }

    /// The long turn after a burst of short steps ignores an arrival and stops for a cancelled
    /// client at the same layer.
    #[test]
    fn a_forced_long_step_stops_for_a_cancelled_request_and_not_for_an_arrival() {
        for cancel in [false, true] {
            let device = Fake { cohorts: Some(Cohorts::default()), ..layered() };
            let polls = device.polls.clone();
            let (mut engine, calls) = engine_with(device);
            let long = engine.admit(auto(5000, 1)).unwrap().0;
            engine.tick_until(on_arrival(&|| true));
            engine.admit(auto(8000, 1)).unwrap();
            engine.short_prefill_streak = PREFILL_SHORT_BURST_LIMIT;
            engine.admit(auto(300, 1)).unwrap();
            calls.borrow_mut().clear();
            let at = *polls.borrow() + 5;
            let signal = || *polls.borrow() >= at;
            let quiet = || false;
            let interrupts = if cancel {
                Interrupts { arrived: &quiet, cancelled: &signal }
            } else {
                Interrupts { arrived: &signal, cancelled: &quiet }
            };
            engine.tick_until(interrupts);
            if cancel {
                assert_eq!(calls.borrow()[..], [Call::Pause(vec![0], 6)]);
                engine.release(long);
                assert_eq!(engine.paused().count(), 0);
                assert_eq!(calls.borrow()[1..], [Call::Close(0)]);
            } else {
                assert_eq!(calls.borrow()[..], [Call::Prefill(0)]);
            }
        }
    }

    #[test]
    fn a_cancelled_request_stops_a_short_step() {
        let (mut engine, calls) = engine_with(layered());
        let lane = engine.admit(auto(300, 1)).unwrap().0;
        engine.tick_until(on_arrival(&|| true));
        assert_eq!(calls.borrow()[..], [Call::Prefill(0)]);
        engine.release(lane);
        let lane = engine.admit(auto(300, 1)).unwrap().0;
        calls.borrow_mut().clear();
        engine.tick_until(Interrupts { arrived: &|| false, cancelled: &|| true });
        assert_eq!(engine.paused().collect::<Vec<_>>(), [lane]);
        engine.release(lane);
        assert_eq!(calls.borrow()[..], [Call::Pause(vec![0], 1), Call::Close(0)]);
        assert!(!engine.has_work());
    }

    /// The first release finishes the held step for the other lanes. A later release drops the
    /// events of its own lane, and the next tick reports the rest before it runs a step.
    #[test]
    fn repeated_releases_of_a_held_cohort_leave_only_the_events_of_open_lanes() {
        // The last chunk gives every lane its first token, and lane 2 can fail in it.
        for fail in [None, Some((2, 3000))] {
            let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(3000), fail_cohort: fail, ..layered() });
            let lanes: Vec<_> = (0..4).map(|_| engine.admit(auto(3000, 1)).unwrap().0).collect();
            engine.tick_until(on_arrival(&|| true));
            assert_eq!(engine.paused().count(), 4);
            for lane in &lanes[..3] {
                assert_eq!(engine.release(*lane), None);
                assert_eq!(engine.release(*lane), None, "a second release of one lane");
            }
            engine.admit(auto(3000, 1)).unwrap();
            let steps = calls.borrow().len();
            let events = engine.tick();
            assert_eq!(calls.borrow().len(), steps, "a step ran before the settled events");
            assert!(events.iter().all(|event| event.lane() == lanes[3]), "{events:?}");
            assert_eq!(tokens_of(&events, lanes[3]), [3001]);
        }
    }

    /// The rest of a held step that a release runs counts against the slice, so decode runs next.
    #[test]
    fn decode_runs_after_a_release_that_finished_a_held_step() {
        let (mut engine, calls) = engine_with(Fake { decode_cost: Some(Duration::from_millis(300)), ..layered() });
        engine.admit(auto(100, 1000)).unwrap();
        engine.tick();
        let lanes: Vec<_> = (0..2).map(|_| engine.admit(auto(5000, 1)).unwrap().0).collect();
        calls.borrow_mut().clear();
        engine.tick();
        engine.tick_until(Interrupts { arrived: &|| false, cancelled: &|| true });
        assert!(engine.balance > 0, "decode owes prefill device time");
        engine.release(lanes[0]);
        while calls.borrow().len() < 5 {
            engine.tick();
        }
        assert_eq!(calls.borrow()[..], [
            Call::Decode(vec![0]), Call::Pause(vec![1, 2], 1), Call::Cohort(vec![1, 2]), Call::Close(1),
            Call::Decode(vec![0]),
        ]);
    }

    /// Short steps that end in a release count toward the burst limit, whether the release
    /// finishes the step for a peer or drops it.
    #[test]
    fn short_steps_that_a_release_ends_leave_the_long_lane_its_turn() {
        for width in [1, 2] {
            let (mut engine, calls) = engine_with(Fake { cohorts: Some(Cohorts::default()), ..layered() });
            engine.admit(auto(5000, 1)).unwrap();
            for burst in 1..=PREFILL_SHORT_BURST_LIMIT {
                let lanes: Vec<_> = (0..width).map(|_| engine.admit(auto(300, 1)).unwrap().0).collect();
                engine.tick_until(Interrupts { arrived: &|| false, cancelled: &|| true });
                // The rotation decides which lane leads the step.
                assert_eq!(engine.paused().count(), width);
                assert!(engine.paused().all(|lane| lanes.contains(&lane)));
                engine.release(lanes[0]);
                assert_eq!(engine.short_prefill_streak, burst, "width {width}");
                for lane in &lanes[1..] {
                    assert_eq!(tokens_of(&engine.tick(), *lane).len(), 1);
                    engine.release(*lane);
                }
            }
            for _ in 0..width {
                engine.admit(auto(300, 1)).unwrap();
            }
            calls.borrow_mut().clear();
            engine.tick();
            assert_eq!(calls.borrow()[..], [Call::Prefill(0)], "width {width}");
        }
    }

    #[test]
    fn releasing_a_held_lane_drops_its_step_or_finishes_it_for_its_peers() {
        let (mut engine, calls) = engine_with(layered());
        let lone = engine.admit(auto(5000, 1)).unwrap().0;
        engine.tick_until(on_arrival(&|| true));
        engine.release(lone);
        assert!(!engine.has_work());
        assert_eq!(calls.borrow()[..], [Call::Pause(vec![0], 1), Call::Close(0)]);

        let (mut engine, calls) = engine_with(layered());
        let lanes: Vec<_> = (0..3).map(|_| engine.admit(auto(5000, 1)).unwrap().0).collect();
        engine.tick_until(on_arrival(&|| true));
        engine.release(lanes[1]);
        assert_eq!(calls.borrow()[..], [Call::Pause(vec![0, 1, 2], 1), Call::Cohort(vec![0, 1, 2]), Call::Close(1)]);
        assert_eq!(engine.paused().count(), 0);
        let events = run(&mut engine);
        assert!(events.iter().all(|event| event.lane() != lanes[1]));
        for lane in [lanes[0], lanes[2]] {
            let progress: Vec<_> = events.iter().filter_map(|event| match event {
                Event::Prefilled { lane: id, completed, .. } if *id == lane => Some(*completed),
                _ => None,
            }).collect();
            assert_eq!(progress, [1024, 2048, 3072, 4096, 5000]);
            assert_eq!(tokens_of(&events, lane), [lane.slot * 1000 + 1]);
        }

        // A lane that fails while the step finishes leaves its peer running.
        let (mut engine, _) = engine_with(Fake { fail_cohort: Some((0, 1024)), ..layered() });
        let lanes: Vec<_> = (0..2).map(|_| engine.admit(auto(5000, 1)).unwrap().0).collect();
        engine.tick_until(on_arrival(&|| true));
        assert_eq!(engine.release(lanes[0]), None);
        assert_eq!(tokens_of(&run(&mut engine), lanes[1]), [1001]);
    }

    #[test]
    fn a_held_step_finishes_after_its_lane_stalls() {
        let (mut engine, calls) = engine_with(layered());
        let lane = engine.admit(auto(5000, 1)).unwrap().0;
        engine.tick_until(on_arrival(&|| true));
        engine.set_stalled(lane, true);
        assert!(engine.has_work());
        engine.tick();
        assert_eq!(calls.borrow()[..], [Call::Pause(vec![0], 1), Call::Prefill(0)]);
        assert!(!engine.has_work());
        engine.set_stalled(lane, false);
        assert_eq!(tokens_of(&run(&mut engine), lane), [1]);
    }

    #[test]
    fn prefill_reports_each_chunk_before_the_first_token() {
        for (mode, greedy, lanes) in [(PrecisionMode::Exact, true, 1), (PrecisionMode::Auto, true, 3)] {
            let (mut engine, _) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
            let ids: Vec<_> = (0..lanes).map(|_| engine.admit(spec(3000, 2, mode, greedy, false)).unwrap().0).collect();
            let events = run(&mut engine);
            for id in ids {
                let lane: Vec<_> = events.iter().filter_map(|event| match event {
                    Event::Prefilled { lane, completed, total } if *lane == id => Some((*completed, *total)),
                    Event::Started { lane, .. } if *lane == id => Some((u64::MAX, u64::MAX)),
                    _ => None,
                }).collect();
                assert_eq!(lane, [(1024, 3000), (2048, 3000), (3000, 3000), (u64::MAX, u64::MAX)], "{mode:?} x{lanes}");
            }
        }
    }

    #[test]
    fn bimodal_1k_and_three_64k_finishes_short_lane_first() {
        for lane_count in [4, 7] {
            for short_slot in 0..lane_count {
                for (mode, greedy) in [
                    (PrecisionMode::Auto, true),
                    (PrecisionMode::Fast, true),
                    (PrecisionMode::Exact, true),
                    (PrecisionMode::Auto, false),
                    (PrecisionMode::Fast, false),
                ] {
                    let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
                    let lanes: Vec<_> = (0..lane_count).map(|slot| {
                        let request = if slot == short_slot {
                            spec(1024, 1, mode, greedy, false)
                        } else {
                            spec(64 * 1024, 1, PrecisionMode::Auto, true, false)
                        };
                        engine.admit(request).unwrap().0
                    }).collect();
                    let events = engine.tick();
                    let started: Vec<_> = events.iter().filter_map(|event| match event {
                        Event::Started { lane, .. } => Some(*lane),
                        _ => None,
                    }).collect();
                    assert_eq!(started, [lanes[short_slot]]);
                    let calls = calls.borrow();
                    if mode.allows_certified_defaults() {
                        let mut group = vec![short_slot];
                        group.extend((0..lane_count).filter(|&slot| slot != short_slot).take(MAX_BATCH - 1));
                        assert_eq!(calls[0], Call::Cohort(group));
                    } else {
                        assert_eq!(calls[0], Call::Prefill(short_slot));
                    }
                }
            }
        }

        // Prefer the shortest remaining prompt, then the next tied slot in rotation.
        let (mut engine, calls) = engine_with(Fake {
            chunk_rows: Some(1024),
            cohort_width: Some(1),
            ..Fake::default()
        });
        for len in [64 * 1024, 2048, 512, 512] {
            engine.admit(spec(len, 1, PrecisionMode::Auto, true, false)).unwrap();
        }
        let first = engine.id(2);
        assert_eq!(tokens_of(&engine.tick(), first).len(), 1);
        engine.release(first);
        engine.admit(spec(512, 1, PrecisionMode::Auto, true, false)).unwrap();
        assert_eq!(tokens_of(&engine.tick(), engine.id(3)).len(), 1);
        let calls = calls.borrow();
        assert_eq!(calls[0], Call::Cohort(vec![2, 3, 1, 0]));
        assert_eq!(calls[2], Call::Cohort(vec![3, 2, 1, 0]));
    }

    #[test]
    fn auto_and_fast_share_prefill_cohort_only_when_prefill_plans_match() {
        // Matching prefill plans (`C_BAILING_PREFILL`) form one ragged cohort across Auto and Fast.
        let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
        let mut auto_lane = spec(1024, 1, PrecisionMode::Auto, true, false);
        auto_lane.open.plan = Plan::C_BAILING_PREFILL;
        let mut fast_lane = spec(2048, 1, PrecisionMode::Fast, true, false);
        fast_lane.open.plan = Plan::C_BAILING_PREFILL | Plan::C_QWEN_DFLASH_QMM;
        engine.admit(auto_lane).unwrap();
        engine.admit(fast_lane).unwrap();
        engine.tick();
        assert_eq!(calls.borrow()[0], Call::Cohort(vec![0, 1]));

        // Divergent prefill plans (`EXACT` vs `C_DS41_PREFILL`) stay isolated.
        let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
        let mut auto_lane = spec(1024, 1, PrecisionMode::Auto, true, false);
        auto_lane.open.plan = Plan::EXACT;
        let mut fast_lane = spec(2048, 1, PrecisionMode::Fast, true, false);
        fast_lane.open.plan = Plan::C_DS41_PREFILL;
        engine.admit(auto_lane).unwrap();
        engine.admit(fast_lane).unwrap();
        engine.tick();
        assert_eq!(calls.borrow()[0], Call::Prefill(0));
    }

    #[test]
    fn equal_4x16k_rotates_fairly_without_throughput_regression() {
        let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
        let lanes: Vec<_> = (0..4).map(|_| {
            engine.admit(spec(16 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap().0
        }).collect();
        for lead in 0..16 {
            calls.borrow_mut().clear();
            let events = engine.tick();
            let group = (lead..lead + 4).map(|slot| slot % 4).collect();
            assert_eq!(calls.borrow()[0], Call::Cohort(group));
            if lead < 15 {
                for &lane in &lanes {
                    assert_eq!(engine.device.facts(lane.slot as usize).prefill_remaining, (15 - lead) * 1024);
                    assert!(tokens_of(&events, lane).is_empty());
                }
            } else {
                assert!(lanes.iter().all(|&lane| tokens_of(&events, lane).len() == 1));
            }
        }
        assert!(!engine.has_work());
    }

    #[test]
    fn continuous_short_arrivals_do_not_starve_long_lane() {
        for width in [1, 2] {
            let (mut engine, calls) = engine_with(Fake {
                chunk_rows: Some(1024),
                cohort_width: Some(width),
                ..Fake::default()
            });
            let long = engine.admit(spec(64 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap().0;
            let mut short = engine.admit(spec(1024, 1, PrecisionMode::Auto, true, false)).unwrap().0;
            let mut remaining = 64 * 1024;
            let mut skipped = 0;
            for _ in 0..12 {
                calls.borrow_mut().clear();
                let events = engine.tick();
                let forced = skipped == PREFILL_SHORT_BURST_LIMIT;
                let group = if forced { vec![0, 1] } else { vec![1, 0] };
                assert_eq!(calls.borrow()[0], Call::Cohort(group));
                if width == 2 || forced {
                    remaining -= 1024;
                    skipped = 0;
                } else {
                    skipped += 1;
                }
                assert_eq!(engine.device.facts(0).prefill_remaining, remaining);
                assert_eq!(engine.lane(long).unwrap().ragged, remaining < 64 * 1024);
                if !tokens_of(&events, short).is_empty() {
                    engine.release(short);
                    short = engine.admit(spec(1024, 1, PrecisionMode::Auto, true, false)).unwrap().0;
                }
            }
            assert!(remaining < 64 * 1024);
        }
    }

    #[test]
    fn short_lanes_leave_the_deferred_cohort_of_long_lanes_whole() {
        // One, two and four short lanes beside one to four long lanes, on both decode widths.
        for (longs, shorts, wide_decode) in [(3, 1, false), (2, 2, false), (2, 4, true), (3, 3, true), (4, 2, true)] {
            let device = Fake {
                chunk_rows: Some(1024), cohorts: Some(Cohorts::default()), wide_decode, ..Fake::default()
            };
            let (started, replayed) = (device.started_cohorts.clone(), device.replayed_cohorts.clone());
            let (mut engine, calls) = engine_with(device);
            let long: Vec<_> = (0..longs)
                .map(|_| engine.admit(spec(16 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap().0)
                .collect();
            engine.tick();
            assert_eq!(started.borrow().len(), 1);
            let group = |call: &Call| match call {
                Call::Cohort(slots) => slots.iter().copied().collect(),
                Call::Prefill(slot) => BTreeSet::from([*slot]),
                call => panic!("{call:?}"),
            };
            // Two chunks per short prompt, so the first one could defer work.
            let admit = |engine: &mut TextEngine| {
                engine.admit(spec(2048, 1, PrecisionMode::Auto, true, false)).unwrap().0
            };
            let mut flood: Vec<_> = (0..shorts).map(|_| admit(&mut engine)).collect();
            let mut events = Vec::new();
            let mut long_steps = 0;
            for _ in 0..24 {
                calls.borrow_mut().clear();
                let tick = engine.tick();
                let slots: BTreeSet<usize> = group(&calls.borrow()[0]);
                if slots.contains(&0) {
                    assert_eq!(slots, (0..longs).collect());
                    long_steps += 1;
                } else {
                    assert!(slots.iter().all(|&slot| slot >= longs), "{slots:?}");
                }
                for lane in &mut flood {
                    if !tokens_of(&tick, *lane).is_empty() {
                        engine.release(*lane);
                        *lane = admit(&mut engine);
                    }
                }
                events.extend(tick);
            }
            assert_eq!(long_steps, 24 / (PREFILL_SHORT_BURST_LIMIT + 1));
            for lane in flood {
                engine.release(lane);
            }
            events.extend(run(&mut engine));
            let replayed = replayed.borrow();
            assert!(!replayed.contains(&1), "{longs} long and {shorts} short lanes: {replayed:?}");
            for lane in long {
                assert_eq!(tokens_of(&events, lane), [lane.slot * 1000 + 1]);
            }
        }
    }

    #[test]
    fn a_long_lane_stays_in_its_cohort_through_its_last_short_rows() {
        let device = Fake { chunk_rows: Some(1024), cohorts: Some(Cohorts::default()), ..Fake::default() };
        let (started, replayed) = (device.started_cohorts.clone(), device.replayed_cohorts.clone());
        let (mut engine, calls) = engine_with(device);
        for prompt in [6 * 1024, 16 * 1024] {
            engine.admit(spec(prompt, 1, PrecisionMode::Auto, true, false)).unwrap();
        }
        for _ in 0..6 {
            engine.tick();
        }
        assert!(calls.borrow().iter().all(|call| matches!(call, Call::Cohort(slots) if slots.len() == 2)));
        run(&mut engine);
        // The second lane starts its own cohort only after the first lane finished.
        assert_eq!(*started.borrow(), [1, 2]);
        assert!(replayed.borrow().is_empty());
    }

    #[test]
    fn a_short_prompt_beside_four_deferred_lanes_replays_none_of_them() {
        // The four long lanes sit out, so only the short lane is ready.
        let device = Fake {
            chunk_rows: Some(1024), cohorts: Some(Cohorts::default()), wide_decode: true, ..Fake::default()
        };
        let (started, replayed) = (device.started_cohorts.clone(), device.replayed_cohorts.clone());
        let (mut engine, _) = engine_with(device);
        for mode in [PrecisionMode::Exact, PrecisionMode::Exact, PrecisionMode::Auto, PrecisionMode::Auto] {
            engine.admit(spec(16 * 1024, 1, mode, true, false)).unwrap();
        }
        for _ in 0..3 {
            engine.tick();
        }
        assert_eq!(*started.borrow(), [1, 2, 3]);
        let short = engine.admit(spec(2048, 1, PrecisionMode::Auto, true, false)).unwrap().0;
        let mut events = Vec::new();
        for _ in 0..2 {
            engine.prefill_step(&[short.slot as usize], None, on_arrival(&|| false), &mut events);
        }
        assert_eq!(tokens_of(&events, short).len(), 1);
        assert_eq!(*started.borrow(), [1, 2, 3]);
        assert!(replayed.borrow().is_empty());
        // A long prompt still gets a cone, and pays with the oldest one.
        let long = engine.admit(spec(16 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap().0;
        engine.prefill_step(&[long.slot as usize], None, on_arrival(&|| false), &mut events);
        assert_eq!(*started.borrow(), [1, 2, 3, 4]);
        assert_eq!(*replayed.borrow(), [1]);
    }

    #[test]
    fn a_wide_queue_resumes_the_deferred_long_cohort_after_short_steps() {
        let device = Fake {
            chunk_rows: Some(1024), cohorts: Some(Cohorts::default()), wide_decode: true, ..Fake::default()
        };
        let (started, replayed) = (device.started_cohorts.clone(), device.replayed_cohorts.clone());
        let (mut engine, calls) = engine_with(device);
        let long: Vec<_> = (0..6)
            .map(|_| engine.admit(spec(8 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap().0)
            .collect();
        engine.tick();
        let mut events = Vec::new();
        for _ in 0..12 {
            let short = engine.admit(spec(1024, 1, PrecisionMode::Auto, true, false)).unwrap().0;
            while engine.tokens(short) == Some(1024) {
                events.extend(engine.tick());
            }
            engine.release(short);
        }
        events.extend(run(&mut engine));
        // Four lanes finish as one cohort before the other two start theirs.
        assert_eq!(*started.borrow(), [1, 2], "{:?}", calls.borrow());
        assert!(replayed.borrow().is_empty());
        for lane in long {
            assert_eq!(tokens_of(&events, lane).len(), 1);
        }
    }

    #[test]
    fn a_long_head_advances_when_short_lanes_come_and_go_between_its_turns() {
        for defers in [false, true] {
            let (mut engine, _) = engine_with(Fake {
                chunk_rows: Some(1024), cohorts: defers.then(Cohorts::default), ..Fake::default()
            });
            // Exact lanes prefill alone. The short lane sits between the two long ones.
            for prompt in [64 * 1024, 128, 64 * 1024] {
                engine.admit(spec(prompt, 1, PrecisionMode::Exact, true, false)).unwrap();
            }
            for _ in 0..12 {
                // One mixed step for the short lane, then one step with long lanes only.
                let started = engine.tick().into_iter().find_map(|event| match event {
                    Event::Started { lane, .. } => Some(lane),
                    _ => None,
                }).expect("the short lane runs first");
                engine.release(started);
                engine.tick();
                engine.admit(spec(128, 1, PrecisionMode::Exact, true, false)).unwrap();
            }
            for slot in [0, 2] {
                assert_eq!(engine.device.facts(slot).prefill_remaining, 58 * 1024, "slot {slot}, defers {defers}");
            }
        }
    }

    #[test]
    fn a_short_head_advances_when_long_lanes_come_and_go_between_its_turns() {
        for defers in [false, true] {
            let (mut engine, _) = engine_with(Fake {
                chunk_rows: Some(100), cohorts: defers.then(Cohorts::default), ..Fake::default()
            });
            let head = engine.admit(spec(2000, 1, PrecisionMode::Exact, true, false)).unwrap().0;
            let mut events = Vec::new();
            for _ in 0..40 {
                let admit = |engine: &mut TextEngine, prompt| {
                    engine.admit(spec(prompt, 1, PrecisionMode::Exact, true, false)).unwrap().0
                };
                // One mixed step runs the smallest short lane, then the long lane is cancelled.
                let lanes = [admit(&mut engine, 100), admit(&mut engine, 100), admit(&mut engine, 64 * 1024)];
                events.extend(engine.tick());
                engine.release(lanes[2]);
                events.extend(engine.tick());
                for lane in &lanes[..2] {
                    engine.release(*lane);
                }
                if !tokens_of(&events, head).is_empty() {
                    break;
                }
            }
            assert_eq!(tokens_of(&events, head).len(), 1, "defers {defers}");
        }
    }

    #[test]
    fn two_long_lanes_rotate_fairly_under_continuous_short_bursts() {
        let (mut engine, calls) = engine_with(Fake {
            chunk_rows: Some(1024),
            cohort_width: Some(1),
            ..Fake::default()
        });
        for _ in 0..2 {
            engine.admit(spec(8 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap();
        }
        let mut short = engine.admit(spec(1024, 1, PrecisionMode::Exact, true, false)).unwrap().0;
        let mut remaining = [8 * 1024; 2];
        for lead in [0, 1, 0, 1, 0, 1] {
            for _ in 0..PREFILL_SHORT_BURST_LIMIT {
                calls.borrow_mut().clear();
                let events = engine.tick();
                assert_eq!(calls.borrow()[0], Call::Prefill(2));
                assert_eq!(tokens_of(&events, short).len(), 1);
                engine.release(short);
                short = engine.admit(spec(1024, 1, PrecisionMode::Exact, true, false)).unwrap().0;
                assert_eq!(short.slot, 2);
            }
            calls.borrow_mut().clear();
            let events = engine.tick();
            assert_eq!(calls.borrow()[0], Call::Cohort(vec![lead, 1 - lead]));
            assert!(without_progress(events).is_empty());
            remaining[lead] -= 1024;
            for (slot, &rows) in remaining.iter().enumerate() {
                assert_eq!(engine.device.facts(slot).prefill_remaining, rows);
            }
        }
    }

    #[test]
    fn compatible_long_lane_cannot_skip_the_incompatible_long_head() {
        for (mode, plan) in [(PrecisionMode::Exact, Plan::EXACT), (PrecisionMode::Auto, Plan::C_DS41_PREFILL)] {
            let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
            let mut head = spec(64 * 1024, 1, mode, true, false);
            head.open.plan = plan;
            engine.admit(head).unwrap();
            engine.admit(spec(64 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap();
            let admit_short = |engine: &mut TextEngine| {
                engine.admit(spec(1024, 1, PrecisionMode::Auto, true, false)).unwrap().0
            };
            let mut short = admit_short(&mut engine);
            let mut remaining = [64 * 1024; 2];
            // After the first forced step, slot 1 leads the long rotation. It advances
            // on the next short step, then slot 0 is at the head again for a full burst.
            for short_steps in [PREFILL_SHORT_BURST_LIMIT, PREFILL_SHORT_BURST_LIMIT + 1,
                PREFILL_SHORT_BURST_LIMIT + 1]
            {
                for _ in 0..short_steps {
                    calls.borrow_mut().clear();
                    let events = engine.tick();
                    assert_eq!(calls.borrow()[0], Call::Cohort(vec![2, 1]));
                    assert_eq!(tokens_of(&events, short).len(), 1);
                    remaining[1] -= 1024;
                    assert_eq!(engine.device.facts(0).prefill_remaining, remaining[0]);
                    assert_eq!(engine.device.facts(1).prefill_remaining, remaining[1]);
                    engine.release(short);
                    short = admit_short(&mut engine);
                }
                calls.borrow_mut().clear();
                assert!(without_progress(engine.tick()).is_empty());
                assert_eq!(calls.borrow()[0], Call::Prefill(0));
                remaining[0] -= 1024;
                assert_eq!(engine.device.facts(0).prefill_remaining, remaining[0]);
                assert_eq!(engine.device.facts(1).prefill_remaining, remaining[1]);
            }
        }
    }

    #[test]
    fn continuous_128_tok_arrivals_do_not_starve_1800_tok_short_lane() {
        for (longer_mode, batch_saturated) in [
            (PrecisionMode::Auto, true),
            (PrecisionMode::Exact, false),
        ] {
            let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
            let long = engine.admit(spec(64 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap().0;
            let longer_short = engine.admit(spec(1800, 1, longer_mode, true, false)).unwrap().0;
            let burst_count = if batch_saturated { MAX_BATCH } else { 2 };
            let mut flood: Vec<LaneId> = (0..burst_count)
                .map(|_| engine.admit(spec(128, 1, PrecisionMode::Auto, true, false)).unwrap().0)
                .collect();

            // The initial burst still favors the shorter 128-tok prompts for low TTFT.
            let first = engine.tick();
            assert!(tokens_of(&first, longer_short).is_empty());
            assert_eq!(tokens_of(&first, flood[0]).len(), 1);

            let mut finished_at = None;
            for step in 1..=24 {
                for lane in &mut flood {
                    if engine.tokens(*lane).is_none_or(|n| n > 128) {
                        engine.release(*lane);
                        *lane = engine.admit(spec(128, 1, PrecisionMode::Auto, true, false)).unwrap().0;
                    }
                }
                let events = engine.tick();
                if !tokens_of(&events, longer_short).is_empty() {
                    finished_at = Some(step);
                    break;
                }
            }
            assert!(
                finished_at.is_some(),
                "1800-tok short lane ({longer_mode:?}) starved under continuous 128-tok arrivals: {:?}",
                calls.borrow()
            );
            assert!(engine.tokens(long).is_some());
        }
    }

    #[test]
    fn live_decode_itl_stays_bounded_when_64k_and_1k_injected() {
        let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
        let live = engine.admit(spec(1024, 1000, PrecisionMode::Exact, true, false)).unwrap().0;
        assert_eq!(tokens_of(&engine.tick(), live).len(), 1);
        assert_eq!(tokens_of(&engine.tick(), live).len(), 1);
        let long = engine.admit(spec(64 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap().0;
        let short = engine.admit(spec(1024, 1, PrecisionMode::Auto, true, false)).unwrap().0;
        calls.borrow_mut().clear();

        assert_eq!(tokens_of(&engine.tick(), live).len(), 1);
        let events = engine.tick();
        assert_eq!(tokens_of(&events, short).len(), 1);
        assert!(tokens_of(&events, long).is_empty());
        for _ in 0..20 {
            engine.tick();
        }
        let prefill: Vec<bool> = calls.borrow().iter().filter_map(|call| match call {
            Call::Prefill(_) | Call::Cohort(_) => Some(true),
            Call::Decode(_) => Some(false),
            _ => None,
        }).collect();
        assert!(prefill.iter().filter(|&&is_prefill| is_prefill).count() > 2);
        assert!(prefill.windows(2).all(|steps| steps != [true, true]));
    }

    #[test]
    fn staggered_64k_arrivals_never_freeze_earlier_lane() {
        let (mut engine, _) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
        let admit = |engine: &mut TextEngine| {
            engine.admit(spec(64 * 1024, 1, PrecisionMode::Auto, true, false)).unwrap().0
        };
        let first = admit(&mut engine);
        let mut later = Vec::new();
        for step in 1..=64 {
            if [9, 17, 25].contains(&step) {
                later.push(admit(&mut engine));
            }
            let events = engine.tick();
            assert!(later.iter().all(|&lane| tokens_of(&events, lane).is_empty()));
            if step < 64 {
                assert_eq!(engine.device.facts(0).prefill_remaining, (64 - step) * 1024);
            } else {
                assert_eq!(tokens_of(&events, first).len(), 1);
            }
        }
        let events = run(&mut engine);
        assert!(later.iter().all(|&lane| tokens_of(&events, lane).len() == 1));
    }

    #[test]
    fn exact_lanes_restore_only_canonical_snapshots_and_auto_lanes_the_deeper_one() {
        let pick = |mode, canonical: Option<usize>, ragged: Option<usize>| {
            pick_snapshot(mode, canonical, || ragged, |end| *end)
        };
        assert_eq!(pick(PrecisionMode::Exact, Some(256), Some(4096)), Some((256, false)));
        assert_eq!(pick(PrecisionMode::Exact, None, Some(4096)), None);
        assert_eq!(pick(PrecisionMode::Auto, Some(256), Some(4096)), Some((4096, true)));
        assert_eq!(pick(PrecisionMode::Auto, Some(4096), Some(4096)), Some((4096, false)));
        assert_eq!(pick(PrecisionMode::Auto, None, Some(512)), Some((512, true)));
        assert_eq!(pick(PrecisionMode::Auto, None, None), None);
    }

    #[test]
    fn cohort_lanes_capture_ragged_state_and_lone_lanes_canonical_state() {
        let (mut engine, calls) = engine();
        let lane = |engine: &mut TextEngine, mode| {
            let mut spec = spec(300, 1, mode, true, false);
            spec.open.context = Some(400);
            engine.admit(spec).unwrap().0
        };
        lane(&mut engine, PrecisionMode::Auto);
        lane(&mut engine, PrecisionMode::Auto);
        lane(&mut engine, PrecisionMode::Exact);
        run(&mut engine);
        lane(&mut engine, PrecisionMode::Auto);
        run(&mut engine);
        let captures: Vec<Call> = calls.borrow().iter().filter(|call| matches!(call, Call::Capture(..))).cloned().collect();
        assert_eq!(
            captures,
            [Call::Capture(0, true), Call::Capture(1, true), Call::Capture(2, false), Call::Capture(3, false)],
        );
    }

    #[test]
    fn a_lane_whose_capture_finds_changed_weights_fails() {
        let (mut engine, _) = engine_with(Fake { fail_capture: Some(0), ..Fake::default() });
        let mut open = spec(300, 1, PrecisionMode::Exact, true, false);
        open.open.context = Some(400);
        let lane = engine.admit(open).unwrap().0;
        let events = without_progress(run(&mut engine));
        assert!(matches!(&events[..], [Event::Failed { lane: id, error }]
            if *id == lane && error.to_string() == "changed weights"));
    }

    #[test]
    fn snapshot_faults_restart_prefill_or_fail_the_lane() {
        use SnapshotFaultAt::{Capture, Cohort, Prefill};

        for at in [Prefill, Cohort, Capture] {
            for fail_snapshot_restart in [false, true] {
                let (mut engine, _) = engine_with(Fake {
                    snapshot_fault_at: Some(at),
                    fail_snapshot_restart,
                    ..Fake::default()
                });
                let mode = if at == Cohort { PrecisionMode::Auto } else { PrecisionMode::Exact };
                let mut request = spec(300, 1, mode, true, false);
                if at == Capture {
                    request.open.context = Some(400);
                }
                let lane = engine.admit(request).unwrap().0;
                let peer = (at == Cohort)
                    .then(|| engine.admit(spec(300, 1, mode, true, false)).unwrap().0);

                let mut events = Vec::new();
                for _ in 0..8 {
                    if !engine.has_work() {
                        break;
                    }
                    events.extend(engine.tick());
                }
                assert!(!engine.has_work(), "{at:?}");

                let recovery: Vec<_> = events.iter().filter(|event| match event {
                    Event::SnapshotMiss { lane: id } | Event::Failed { lane: id, .. } => *id == lane,
                    _ => false,
                }).collect();
                if fail_snapshot_restart {
                    assert!(matches!(
                        recovery.as_slice(),
                        [Event::Failed { error, .. }] if error.to_string() == "snapshot restart failed"
                    ), "{at:?}: {recovery:?}");
                    assert!(tokens_of(&events, lane).is_empty(), "{at:?}");
                } else {
                    assert!(matches!(recovery.as_slice(), [Event::SnapshotMiss { .. }]),
                        "{at:?}: {recovery:?}");
                    assert_eq!(tokens_of(&events, lane), [1], "{at:?}");
                }
                if let Some(peer) = peer {
                    assert_eq!(tokens_of(&events, peer), [1001], "{at:?}");
                }
            }
        }
    }

    #[test]
    fn repeated_snapshot_fault_fails_lane_instead_of_looping() {
        let (mut engine, _) = engine_with(Fake {
            snapshot_fault_at: Some(SnapshotFaultAt::Prefill),
            persistent_snapshot_fault: true,
            ..Fake::default()
        });
        let lane = engine
            .admit(spec(300, 1, PrecisionMode::Exact, true, false))
            .unwrap()
            .0;

        let mut events = Vec::new();
        for _ in 0..8 {
            if !engine.has_work() {
                break;
            }
            events.extend(engine.tick());
        }
        assert!(!engine.has_work(), "lane must terminate after repeated snapshot fault");

        let recovery: Vec<_> = events
            .iter()
            .filter(|event| match event {
                Event::SnapshotMiss { lane: id } | Event::Failed { lane: id, .. } => *id == lane,
                _ => false,
            })
            .collect();
        assert!(
            matches!(
                recovery.as_slice(),
                [Event::SnapshotMiss { .. }, Event::Failed { .. }]
            ),
            "expected exactly one restart followed by failure, got {recovery:?}"
        );
    }

    #[test]
    fn released_lanes_report_the_cohort_their_peers_still_hold() {
        // Four lanes share cohort 1 in the first tick. Lane 0 alone captures at row 100.
        // A capture that finds the snapshot stored keeps cohort 1, so the lanes continue it.
        // A capture that exports replays cohort 1, so the next shared chunk starts cohort 2.
        for (capture_replays, held) in [(false, 1), (true, 2)] {
            let (mut engine, _) = engine_with(Fake {
                cohorts: Some(Cohorts { capture_replays, ..Cohorts::default() }),
                ..Fake::default()
            });
            let lanes: Vec<LaneId> = (0..4)
                .map(|slot| {
                    let mut spec = spec(300, 1, PrecisionMode::Auto, true, false);
                    spec.open.context = (slot == 0).then_some(400);
                    engine.admit(spec).unwrap().0
                })
                .collect();
            engine.tick();
            assert!(engine.cohort_active(1));
            engine.tick();
            assert_eq!(engine.cohort_active(1), held == 1, "replays {capture_replays}");
            assert!(engine.cohort_active(held), "replays {capture_replays}");
            // The released lane's state stays with cohort `held` while its peers hold it.
            assert_eq!(engine.release(lanes[0]), Some(held), "replays {capture_replays}");
            assert!(engine.cohort_active(held));
            // The three peers no longer match the width of cohort `held` and flush it.
            engine.tick();
            assert!(!engine.cohort_active(held), "replays {capture_replays}");
            assert_eq!(engine.release(lanes[1]), None);
        }
    }

    #[test]
    fn a_failed_cohort_lane_reports_its_cohort_until_the_peers_flush() {
        let (mut engine, _) = engine_with(Fake {
            cohorts: Some(Cohorts::default()),
            fail_cohort: Some((2, 200)),
            ..Fake::default()
        });
        let lanes: Vec<LaneId> =
            (0..3).map(|_| engine.admit(spec(300, 1, PrecisionMode::Auto, true, false)).unwrap().0).collect();
        engine.tick();
        let events = without_progress(engine.tick());
        assert!(matches!(events[..], [Event::Failed { lane, .. }] if lane == lanes[2]));
        assert_eq!(engine.take_retained_cohort(lanes[2]), Some(1));
        assert_eq!(engine.take_retained_cohort(lanes[2]), None);
        // The two peers no longer match the width of cohort 1 and flush it.
        engine.tick();
        assert!(!engine.cohort_active(1));
        assert_eq!(engine.release(lanes[0]), None);
    }

    #[test]
    fn wide_engine_finishes_a_deferred_prefill_cohort_before_opening_another() {
        let fake = Fake { wide_decode: true, chunk_rows: Some(400), cohorts: Some(Cohorts::default()), ..Fake::default() };
        let (mut engine, calls) = engine_with(fake);
        for _ in 0..8 {
            engine.admit(spec(1600, 3, PrecisionMode::Auto, true, false)).unwrap();
        }
        let mut events = Vec::new();
        for _ in 0..8 {
            let ready: Vec<_> = (0..8).filter(|&slot| matches!(engine.slot(slot).phase, Phase::Prefill)).collect();
            engine.prefill_step(&ready, None, on_arrival(&|| false), &mut events);
        }
        let groups: Vec<_> = calls.borrow().iter().filter_map(|call| match call {
            Call::Cohort(slots) => Some(slots.clone()),
            _ => None,
        }).collect();
        assert_eq!(groups[0..4], std::array::from_fn::<_, 4, _>(|_| vec![0, 1, 2, 3]));
        for group in &groups[4..8] {
            let mut slots = group.clone();
            slots.sort_unstable();
            assert_eq!(slots, [4, 5, 6, 7]);
        }
    }

    #[test]
    fn wide_engine_prefills_four_lanes_and_verifies_all_ready_lanes() {
        for width in [8, 16, 32] {
            let fake = Fake { copy_ready: true, batch_copy: true, wide_decode: true, ..Fake::default() };
            let (mut engine, calls) = engine_with(fake);
            let slots: Vec<_> = (0..width).collect();
            for _ in &slots {
                engine.admit(spec(100, 6, PrecisionMode::Auto, true, false)).unwrap();
            }
            let mut events = Vec::new();
            for group in slots.chunks(MAX_PREFILL_LANES) {
                engine.prefill_step(group, None, on_arrival(&|| false), &mut events);
            }
            assert!(calls.borrow().iter().filter_map(|call| {
                if let Call::Cohort(slots) = call { Some(slots.len()) } else { None }
            }).eq(std::iter::repeat_n(4, width / 4)));
            calls.borrow_mut().clear();
            engine.decode_step(&slots, &mut events);
            assert_eq!(*calls.borrow(), [Call::CopyBatch(slots.into_iter().map(|s| (s, 5)).collect())]);
        }
    }

    #[test]
    fn decode_width_is_model_specific() {
        assert_eq!(decode_width(ModelKind::DeepSeek41), 32);
        for kind in [
            ModelKind::Qwen4Moe35B,
            ModelKind::FlashNext,
            ModelKind::Qwen27,
            ModelKind::Glm53,
            ModelKind::NemoChonk,
        ] {
            assert_eq!(decode_width(kind), 8, "{kind:?} should decode up to 8 lanes");
        }
        for kind in [ModelKind::Bailing, ModelKind::Inkling2, ModelKind::Ernie55, ModelKind::Moss] {
            assert_eq!(decode_width(kind), 4, "{kind:?} should stay capped at 4 lanes");
        }
    }

    #[test]
    fn five_concurrent_lanes_batch_plain_and_sampled_decode_in_one_tick_for_eight_lane_models() {
        for kind in [
            ModelKind::Qwen4Moe35B,
            ModelKind::FlashNext,
            ModelKind::Qwen27,
            ModelKind::Glm53,
            ModelKind::NemoChonk,
        ] {
            let device = Fake { decode_kind: Some(kind), ..Fake::default() };
            let (mut engine, calls) = engine_with(device);
            let mut events = Vec::new();
            for slot in 0..5 {
                engine.admit(spec(100, 4, PrecisionMode::Exact, true, false)).unwrap();
                engine.start(slot, 1, &mut events);
            }
            calls.borrow_mut().clear();
            engine.decode_step(&[0, 1, 2, 3, 4], &mut events);
            assert_eq!(*calls.borrow(), [Call::Decode(vec![0, 1, 2, 3, 4])], "{kind:?} plain");

            let device = Fake { decode_kind: Some(kind), ..Fake::default() };
            let (mut engine, calls) = engine_with(device);
            let mut events = Vec::new();
            for slot in 0..5 {
                let mut lane = spec(100, 4, PrecisionMode::Exact, false, false);
                lane.readout.spec.temperature = 0.7;
                lane.readout.spec.seed = slot as u64 + 1;
                engine.admit(lane).unwrap();
                engine.start(slot, 1, &mut events);
            }
            calls.borrow_mut().clear();
            engine.decode_step(&[0, 1, 2, 3, 4], &mut events);
            let sampled_batches: Vec<Vec<usize>> = calls
                .borrow()
                .iter()
                .filter_map(|call| match call {
                    Call::SampledBatch(slots) => Some(slots.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(sampled_batches, vec![vec![0, 1, 2, 3, 4]], "{kind:?} sampled");
        }
    }

    #[test]
    fn mtp_verify_and_four_lane_models_keep_four_lane_cap() {
        let device = Fake { decode_kind: Some(ModelKind::Qwen27), ..Fake::default() };
        let (mut engine, calls) = engine_with(device);
        let mut events = Vec::new();
        for _ in 0..5 {
            start_mtp_lane(&mut engine, PrecisionMode::Exact, Plan::EXACT);
        }
        calls.borrow_mut().clear();
        engine.decode_step(&[0, 1, 2, 3, 4], &mut events);
        let verify_widths: Vec<usize> = calls
            .borrow()
            .iter()
            .filter_map(|call| match call {
                Call::Verify(slots) => Some(slots.len()),
                _ => None,
            })
            .collect();
        assert_eq!(verify_widths, [4, 1], "MTP verification must stay capped at 4 lanes per call");

        for kind in [ModelKind::Bailing, ModelKind::Inkling2, ModelKind::Ernie55] {
            let device = Fake { decode_kind: Some(kind), ..Fake::default() };
            let (mut engine, calls) = engine_with(device);
            let mut events = Vec::new();
            for slot in 0..5 {
                engine.admit(spec(100, 4, PrecisionMode::Exact, true, false)).unwrap();
                engine.start(slot, 1, &mut events);
            }
            calls.borrow_mut().clear();
            engine.decode_step(&[0, 1, 2, 3, 4], &mut events);
            assert_eq!(*calls.borrow(), [Call::Decode(vec![0, 1, 2, 3])], "{kind:?} must stay at 4");
        }
    }

    #[test]
    fn distinct_decode_plans_stay_separated_in_decode_cohorts() {
        // Four NAX QMV lanes stay in their own width-4 cohort separate from an exact lane.
        let device = Fake { wide_m4_auto: true, ..Fake::default() };
        let (mut engine, calls) = engine_with(device);
        let mut events = Vec::new();
        for slot in 0..4 {
            engine.admit(spec(100, 4, PrecisionMode::Auto, true, false)).unwrap();
            engine.start(slot, 1, &mut events);
        }
        engine.admit(spec(100, 4, PrecisionMode::Exact, true, false)).unwrap();
        engine.start(4, 1, &mut events);
        engine.decode_step(&[0, 1, 2, 3, 4], &mut events);
        engine.decode_step(&[0, 1, 2, 3, 4], &mut events);
        assert_eq!(*calls.borrow(), [Call::Decode(vec![4]), Call::Decode(vec![0, 1, 2, 3])]);

        // Incompatible decode bits stay separated even below width 4.
        let device = Fake { wide_m4_auto: true, wide_m4_fast_kv: true, ..Fake::default() };
        let (mut engine, calls) = engine_with(device);
        let mut events = Vec::new();
        engine.admit(spec(100, 4, PrecisionMode::Fast, true, false)).unwrap();
        engine.start(0, 1, &mut events);
        engine.admit(spec(100, 4, PrecisionMode::Exact, true, false)).unwrap();
        engine.start(1, 1, &mut events);
        engine.decode_step(&[0, 1], &mut events);
        engine.decode_step(&[0, 1], &mut events);
        assert_eq!(*calls.borrow(), [Call::Decode(vec![1]), Call::Decode(vec![0])]);
    }

    fn start_mtp_lane(engine: &mut TextEngine, mode: PrecisionMode, plan: Plan) -> LaneId {
        let mut lane = spec(100, 12, mode, true, session_mtp(ModelKind::Qwen27, true, plan, true));
        assert!(lane.open.mtp);
        lane.open.plan = plan;
        let readout = lane.readout.clone();
        let id = engine.admit(lane).unwrap().0;
        let slot = id.slot as usize;
        let seed = engine.device.prefill(slot, &readout).unwrap().unwrap();
        engine.start(slot, seed, &mut Vec::new());
        assert!(engine.device.facts(slot).mtp_ready);
        id
    }

    #[test]
    fn qwen27_mtp_verifies_exact_and_decodes_non_exact_plan_under_default_device() {
        let nax = Plan::C_VERIFY_NAX_QMV;
        for plans in [
            vec![Plan::EXACT; 2],
            vec![nax],
            vec![nax; 2],
            vec![nax; 4],
        ] {
            let (mut engine, calls) = engine();
            for &plan in &plans {
                start_mtp_lane(&mut engine, PrecisionMode::Auto, plan);
            }
            calls.borrow_mut().clear();
            let slots: Vec<_> = (0..plans.len()).collect();
            engine.decode_step(&slots, &mut Vec::new());
            let expected = if plans[0] == Plan::EXACT {
                let mut expected: Vec<_> = slots.iter().copied().map(Call::Draft).collect();
                expected.push(Call::Verify(slots.into_iter().map(|slot| (slot, 11)).collect()));
                expected
            } else {
                vec![Call::Decode(slots)]
            };
            assert_eq!(*calls.borrow(), expected, "plans {plans:?}");
        }
    }

    #[test]
    fn qwen27_sampled_lane_stays_out_of_the_nax_group() {
        let nax = Plan::C_VERIFY_NAX_QMV;
        let (mut engine, calls) = engine();
        for _ in 0..3 {
            start_mtp_lane(&mut engine, PrecisionMode::Auto, nax);
        }
        let mut sampled = spec(100, 12, PrecisionMode::Auto, false, false);
        sampled.open.plan = nax;
        let readout = sampled.readout.clone();
        let id = engine.admit(sampled).unwrap().0;
        let slot = id.slot as usize;
        let seed = engine.device.prefill(slot, &readout).unwrap().unwrap();
        let mut events = Vec::new();
        engine.start(slot, seed, &mut events);
        calls.borrow_mut().clear();

        engine.decode_step(&[0, 1, 2, 3], &mut events);
        engine.decode_step(&[0, 1, 2, 3], &mut events);
        assert_eq!(*calls.borrow(), [
            Call::SampledBatch(vec![3]),
            Call::Sampled(3),
            Call::Decode(vec![0, 1, 2]),
        ]);
    }

    #[test]
    fn qwen27_alternates_exact_verification_with_nax_decode() {
        let (mut engine, calls) = engine();
        for _ in 0..4 {
            start_mtp_lane(&mut engine, PrecisionMode::Auto, Plan::C_VERIFY_NAX_QMV);
        }
        start_mtp_lane(&mut engine, PrecisionMode::Exact, Plan::EXACT);
        calls.borrow_mut().clear();
        for _ in 0..4 {
            engine.decode_step(&[0, 1, 2, 3, 4], &mut Vec::new());
        }
        assert_eq!(*calls.borrow(), [
            Call::Draft(4),
            Call::Verify(vec![(4, 11)]),
            Call::Decode(vec![0, 1, 2, 3]),
            Call::Verify(vec![(4, 9)]),
            Call::Decode(vec![0, 1, 2, 3]),
        ]);
    }

    #[test]
    fn sampled_lane_preserves_single_lane_mtp_and_releases_within_two_ticks() {
        let (mut engine, calls) = engine_with(Fake { single_lane_mtp: true, ..Fake::default() });
        let greedy = start_mtp_lane(&mut engine, PrecisionMode::Exact, Plan::EXACT);
        let sampled_id = engine.admit(spec(100, 12, PrecisionMode::Exact, false, false)).unwrap().0;
        let sampled_slot = sampled_id.slot as usize;
        let readout = engine.slot(sampled_slot).readout.clone();
        let seed = engine.device.prefill(sampled_slot, &readout).unwrap().unwrap();
        let mut events = Vec::new();
        engine.start(sampled_slot, seed, &mut events);
        calls.borrow_mut().clear();

        // Mixing one sampled lane with one greedy MTP lane keeps the greedy lane on verify.
        engine.decode_step(&[greedy.slot as usize, sampled_slot], &mut events);
        assert_eq!(*calls.borrow(), [
            Call::SampledBatch(vec![sampled_slot]),
            Call::Sampled(sampled_slot),
            Call::Draft(greedy.slot as usize),
            Call::Verify(vec![(greedy.slot as usize, 11)]),
        ]);
        assert!(engine.device.facts(greedy.slot as usize).mtp_ready);
        assert!(engine.slot(greedy.slot as usize).draft.is_some());

        // Cancelling the sampled lane frees its slot immediately and leaves W=1 on MTP.
        assert_eq!(engine.release(sampled_id), None);
        assert!(engine.lanes[sampled_slot].is_none());
        calls.borrow_mut().clear();
        let tick_events = engine.tick();
        assert!(!tick_events.is_empty());
        assert_eq!(*calls.borrow(), [Call::Verify(vec![(greedy.slot as usize, 9)])]);
    }

    #[test]
    fn set_mask_clears_cached_draft_and_redrafts_on_restore_without_disturbing_sibling() {
        let (mut engine, calls) = engine();
        let l0 = start_mtp_lane(&mut engine, PrecisionMode::Exact, Plan::EXACT);
        let l1 = start_mtp_lane(&mut engine, PrecisionMode::Exact, Plan::EXACT);
        let mut events = Vec::new();
        engine.decode_step(&[l0.slot as usize, l1.slot as usize], &mut events);
        assert!(engine.slot(l0.slot as usize).draft.is_some());
        assert!(engine.slot(l1.slot as usize).draft.is_some());

        // Attach a mask to lane 0 so it runs sampled while lane 1 keeps verifying with its cache.
        let mut mask = TokenMask::empty(64);
        mask.set(42);
        engine.set_mask(l0, Some(Arc::new(mask)));
        calls.borrow_mut().clear();
        engine.decode_step(&[l0.slot as usize, l1.slot as usize], &mut events);
        assert_eq!(*calls.borrow(), [
            Call::SampledBatch(vec![l0.slot as usize]),
            Call::Sampled(l0.slot as usize),
            Call::Verify(vec![(l1.slot as usize, 9)]),
        ]);
        assert_eq!(engine.slot(l0.slot as usize).draft, None);
        assert!(engine.slot(l1.slot as usize).draft.is_some());

        // Clear the mask on lane 0: lane 0 must redraft before verify while lane 1 reuses its cache.
        engine.set_mask(l0, None);
        calls.borrow_mut().clear();
        engine.decode_step(&[l0.slot as usize, l1.slot as usize], &mut events);
        assert_eq!(*calls.borrow(), [
            Call::Draft(l0.slot as usize),
            Call::Verify(vec![(l0.slot as usize, 8), (l1.slot as usize, 7)]),
        ]);
    }

    #[test]
    fn single_lane_mtp_falls_back_to_plain_when_two_greedy_lanes_verify_together() {
        let (mut engine, calls) = engine_with(Fake { single_lane_mtp: true, ..Fake::default() });
        let l0 = start_mtp_lane(&mut engine, PrecisionMode::Exact, Plan::EXACT);
        let l1 = start_mtp_lane(&mut engine, PrecisionMode::Exact, Plan::EXACT);
        let mut events = Vec::new();
        calls.borrow_mut().clear();

        engine.decode_step(&[l0.slot as usize, l1.slot as usize], &mut events);
        assert_eq!(*calls.borrow(), [Call::Decode(vec![l0.slot as usize, l1.slot as usize])]);
        assert_eq!(engine.slot(l0.slot as usize).draft, None);
        assert_eq!(engine.slot(l1.slot as usize).draft, None);

        // Once concurrency drops back to W=1, the surviving lane redrafts and resumes verify.
        assert_eq!(engine.release(l1), None);
        calls.borrow_mut().clear();
        engine.decode_step(&[l0.slot as usize], &mut events);
        assert_eq!(*calls.borrow(), [
            Call::Draft(l0.slot as usize),
            Call::Verify(vec![(l0.slot as usize, 10)]),
        ]);
    }

    #[test]
    fn mixed_plan_decode_rotates_each_plan_without_starvation() {
        let (mut engine, calls) = engine();
        let non_mtp = Plan::C_QWEN_DFLASH_QMM;
        for _ in 0..5 {
            let mut lane = spec(100, 12, PrecisionMode::Auto, true, false);
            lane.open.plan = non_mtp;
            let readout = lane.readout.clone();
            let id = engine.admit(lane).unwrap().0;
            let slot = id.slot as usize;
            let seed = engine.device.prefill(slot, &readout).unwrap().unwrap();
            engine.start(slot, seed, &mut Vec::new());
        }
        let sampled = engine
            .admit(spec(1, 20, PrecisionMode::Auto, false, false))
            .unwrap()
            .0;
        assert_eq!(sampled.slot, 5);
        while !matches!(engine.slot(5).phase, Phase::Decode(_)) {
            let _ = engine.tick();
        }
        engine.decode_cursors.clear();
        calls.borrow_mut().clear();

        let mut events = Vec::new();
        for _ in 0..6 {
            engine.decode_step(&[0, 1, 2, 3, 4, 5], &mut events);
        }
        let decoded: Vec<Vec<usize>> = calls
            .borrow()
            .iter()
            .filter_map(|call| match call {
                Call::Decode(slots) => Some(slots.clone()),
                _ => None,
            })
            .collect();
        assert!(
            decoded.iter().any(|slots| slots.contains(&4)),
            "lane 4 must not starve under mixed plans: {decoded:?}"
        );
        assert!(
            decoded.len() >= 2 && decoded[0] == vec![0, 1, 2, 3] && decoded[1] == vec![4, 0, 1, 2],
            "wide plan cursor must advance independently of exact sampled turns: {decoded:?}"
        );
    }

    #[test]
    fn auto_lanes_share_cohorts_and_exact_lanes_prefill_alone() {
        let (mut engine, calls) = engine();
        let auto: Vec<_> = (0..3).map(|_| engine.admit(spec(200, 1, PrecisionMode::Auto, true, false)).unwrap().0).collect();
        let exact = engine.admit(spec(100, 1, PrecisionMode::Exact, true, false)).unwrap().0;
        let sampled = engine.admit(spec(100, 1, PrecisionMode::Auto, false, false)).unwrap().0;
        let events = run(&mut engine);
        let calls = calls.borrow();
        assert_eq!(calls[0], Call::Cohort(vec![0, 1, 2, 4]));
        assert!(calls.contains(&Call::Prefill(3)));
        assert!(!calls.iter().any(|call| matches!(call, Call::Cohort(slots) if slots.contains(&3))));
        for lane in auto.into_iter().chain([exact, sampled]) {
            assert_eq!(tokens_of(&events, lane).len(), 1);
        }
    }

    #[test]
    fn sampled_and_constrained_five_way_prefill_uses_cohort_and_matches_serial_seeds() {
        let mask_for = |allowed: usize| {
            let mut words = vec![0u32; 4];
            words[allowed / 32] |= 1u32 << (allowed % 32);
            Arc::new(TokenMask { words })
        };
        let specs = [
            (0.7f32, 0.9f32, Some(40u32), 11u64, None),
            (0.9f32, 0.95f32, None, 23u64, None),
            (0.6f32, 0.9f32, Some(16u32), 37u64, Some(mask_for(42))),
            (0.0f32, 1.0f32, None, 41u64, Some(mask_for(77))),
            (0.8f32, 0.85f32, Some(20u32), 51u64, None),
        ];
        let build_lane = |slot_prompt: usize, (temperature, top_p, top_k, seed, mask): (f32, f32, Option<u32>, u64, Option<Arc<TokenMask>>)| {
            let mut lane = spec(slot_prompt, 1, PrecisionMode::Auto, temperature <= 0.0 && mask.is_none(), false);
            lane.readout.spec.temperature = temperature;
            lane.readout.spec.top_p = top_p;
            lane.readout.spec.top_k = top_k;
            lane.readout.spec.seed = seed;
            lane.readout.mask = mask;
            lane
        };

        // Run all five lanes concurrently through cohort prefill.
        let (mut engine, calls) = engine_with(Fake {
            chunk_rows: Some(1024),
            apply_sampled_seed: true,
            ..Fake::default()
        });
        let lanes: Vec<_> = specs.iter().cloned().map(|cfg| {
            engine.admit(build_lane(3072, cfg)).unwrap().0
        }).collect();
        let events = run(&mut engine);
        let calls = calls.borrow();
        let max_cohort_width = calls.iter().filter_map(|call| match call {
            Call::Cohort(slots) => Some(slots.len()),
            _ => None,
        }).max().unwrap_or(0);
        assert_eq!(max_cohort_width, MAX_BATCH, "five sampled lanes must fill MAX_PREFILL_LANES: {calls:?}");
        assert!(
            calls.iter().filter(|call| matches!(call, Call::Cohort(slots) if slots.len() > 1)).count() >= 3,
            "intermediate chunks must batch across sampled lanes: {calls:?}"
        );

        // Compare each lane's first token against an isolated single-lane prefill at the same slot.
        for (idx, (&lane, cfg)) in lanes.iter().zip(specs.iter().cloned()).enumerate() {
            let (mut solo_engine, solo_calls) = engine_with(Fake {
                chunk_rows: Some(1024),
                apply_sampled_seed: true,
                ..Fake::default()
            });
            // Occupy earlier slots so the synthetic base token matches the concurrent slot index.
            let mut fillers = Vec::new();
            for _ in 0..idx {
                fillers.push(solo_engine.admit(spec(1024, 1, PrecisionMode::Exact, true, false)).unwrap().0);
            }
            let solo_lane = solo_engine.admit(build_lane(3072, cfg)).unwrap().0;
            for filler in fillers {
                solo_engine.release(filler);
            }
            solo_calls.borrow_mut().clear();
            let solo_events = run(&mut solo_engine);
            assert!(solo_calls.borrow().iter().all(|call| matches!(call, Call::Prefill(_))));
            assert_eq!(
                tokens_of(&events, lane),
                tokens_of(&solo_events, solo_lane),
                "cohort first token differed from single-lane prefill on lane {idx}"
            );
        }
    }

    #[test]
    fn four_short_arrivals_co_batch_with_long_lane_without_starvation() {
        let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
        let long = engine.admit(spec(8 * 1024, 1, PrecisionMode::Auto, false, false)).unwrap().0;
        let mut shorts: Vec<_> = (0..4)
            .map(|_| engine.admit(spec(1024, 1, PrecisionMode::Auto, false, false)).unwrap().0)
            .collect();
        let mut long_started = false;
        let mut short_completions = 0usize;
        let mut prefill_ticks = 0usize;
        for _ in 0..8 {
            calls.borrow_mut().clear();
            let events = engine.tick();
            prefill_ticks += 1;
            let call = calls.borrow()[0].clone();
            match call {
                Call::Cohort(slots) => {
                    assert_eq!(slots.len(), MAX_BATCH, "mixed cohort must stay full: {slots:?}");
                    assert!(
                        slots.contains(&(long.slot as usize)),
                        "long lane must co-batch on every tick instead of waiting 3:1: {slots:?}"
                    );
                }
                other => panic!("expected mixed cohort call, got {other:?}"),
            }
            if !tokens_of(&events, long).is_empty() {
                long_started = true;
            }
            for lane in &mut shorts {
                if !tokens_of(&events, *lane).is_empty() {
                    short_completions += 1;
                    engine.release(*lane);
                    *lane = engine.admit(spec(1024, 1, PrecisionMode::Auto, false, false)).unwrap().0;
                }
            }
        }
        assert!(long_started, "8k long lane must finish in exactly 8 ticks with 1k chunks");
        assert_eq!(prefill_ticks, 8);
        assert!(short_completions >= 20, "short lanes must keep completing alongside long lane: {short_completions}");
    }

    #[test]
    fn exact_mode_stays_isolated_from_sampled_and_greedy_auto_cohorts() {
        for exact_first in [false, true] {
            let (mut engine, calls) = engine_with(Fake { chunk_rows: Some(1024), ..Fake::default() });
            let mut exact_slots = Vec::new();
            let mut auto_slots = Vec::new();
            if exact_first {
                exact_slots.push(engine.admit(spec(2048, 1, PrecisionMode::Exact, true, false)).unwrap().0);
                exact_slots.push(engine.admit(spec(2048, 1, PrecisionMode::Exact, false, false)).unwrap().0);
            }
            auto_slots.push(engine.admit(spec(2048, 1, PrecisionMode::Auto, true, false)).unwrap().0);
            auto_slots.push(engine.admit(spec(2048, 1, PrecisionMode::Auto, false, false)).unwrap().0);
            let mut constrained = spec(2048, 1, PrecisionMode::Auto, false, false);
            constrained.readout.mask = Some(Arc::new(TokenMask { words: vec![1u32 << 5; 4] }));
            auto_slots.push(engine.admit(constrained).unwrap().0);
            if !exact_first {
                exact_slots.push(engine.admit(spec(2048, 1, PrecisionMode::Exact, true, false)).unwrap().0);
                exact_slots.push(engine.admit(spec(2048, 1, PrecisionMode::Exact, false, false)).unwrap().0);
            }
            let events = run(&mut engine);
            let calls = calls.borrow();
            for exact in &exact_slots {
                let slot = exact.slot as usize;
                assert!(calls.contains(&Call::Prefill(slot)), "exact slot {slot} must run alone: {calls:?}");
                assert!(
                    !calls.iter().any(|call| matches!(call, Call::Cohort(slots) if slots.contains(&slot))),
                    "exact slot {slot} must never enter a cohort: {calls:?}"
                );
                assert_eq!(tokens_of(&events, *exact).len(), 1);
            }
            assert!(
                calls.iter().any(|call| matches!(call, Call::Cohort(slots) if auto_slots.iter().all(|lane| slots.contains(&(lane.slot as usize))))),
                "auto greedy, sampled and constrained lanes must batch together: {calls:?}"
            );
            for lane in &auto_slots {
                assert_eq!(tokens_of(&events, *lane).len(), 1);
            }
        }
    }

    #[test]
    fn verification_rows_stop_at_the_lane_limit_and_the_context_left() {
        // (verify commits, context left, the max_rows of each verification)
        let cases: [(usize, Option<usize>, &[usize]); 3] = [
            (8, None, &[6]),
            (8, Some(3), &[3, 3]),
            (4, None, &[6, 2]),
        ];
        for (commits, context_left, expected) in cases {
            let (mut engine, calls) = engine_with(Fake {
                verify_commits: Some(commits),
                context_left,
                ..Fake::default()
            });
            let lane = engine.admit(spec(100, 7, PrecisionMode::Auto, true, true)).unwrap().0;
            let events = run(&mut engine);
            let rows: Vec<usize> = calls
                .borrow()
                .iter()
                .filter_map(|call| match call {
                    Call::Verify(lanes) => Some(lanes[0].1),
                    _ => None,
                })
                .collect();
            assert_eq!(rows, expected, "commits {commits}, context {context_left:?}");
            assert_eq!(tokens_of(&events, lane), (1..=7).collect::<Vec<u32>>());
        }
    }

    #[test]
    fn greedy_mtp_lanes_verify_pairs_together_and_draft_only_once() {
        let (mut engine, calls) = engine();
        let lanes: Vec<_> = (0..3).map(|_| engine.admit(spec(100, 7, PrecisionMode::Auto, true, true)).unwrap().0).collect();
        let events = run(&mut engine);
        let calls = calls.borrow();
        assert_eq!(calls.iter().filter(|call| matches!(call, Call::Draft(_))).count(), 3);
        let verified = |call: &Call| matches!(call, Call::Verify(lanes) if lanes.iter().map(|l| l.0).eq([0, 1, 2]));
        assert_eq!(calls.iter().filter(|call| verified(call)).count(), 3);
        // Three verified pairs after the first token reach the limit of seven.
        assert_eq!(calls.iter().filter(|call| **call == Call::Decode(vec![0, 1, 2])).count(), 0);
        for (slot, lane) in lanes.into_iter().enumerate() {
            let expected: Vec<u32> = (1..=7).map(|n| slot as u32 * 1000 + n).collect();
            assert_eq!(tokens_of(&events, lane), expected);
        }
    }

    #[test]
    fn more_than_four_ready_lanes_rotate_so_each_lane_advances() {
        let (mut engine, calls) = engine();
        let lanes: Vec<_> = (0..7).map(|_| engine.admit(spec(100, 4, PrecisionMode::Auto, true, false)).unwrap().0).collect();
        let events = run(&mut engine);
        let decodes: Vec<Vec<usize>> = calls.borrow().iter().filter_map(|call| match call {
            Call::Decode(slots) => Some(slots.clone()),
            _ => None,
        }).collect();
        assert!(decodes.iter().all(|slots| slots.len() <= 4));
        assert_eq!(decodes[0], [0, 1, 2, 3]);
        assert_eq!(decodes[1], [4, 5, 6, 0]);
        for lane in lanes {
            assert_eq!(tokens_of(&events, lane).len(), 4);
        }
    }

    #[test]
    fn decode_and_prefill_share_device_time() {
        let (mut engine, calls) = engine();
        let long = engine.admit(spec(100, 1000, PrecisionMode::Exact, true, false)).unwrap().0;
        while engine.tokens(long) == Some(100) {
            engine.tick();
        }
        // A 1000-token prompt arrives while the long lane decodes.
        engine.admit(spec(1000, 1, PrecisionMode::Exact, true, false)).unwrap();
        calls.borrow_mut().clear();
        for _ in 0..60 {
            engine.tick();
        }
        let calls = calls.borrow();
        let prefills = calls.iter().filter(|call| matches!(call, Call::Prefill(_))).count();
        assert_eq!(prefills, 10, "the new prompt finishes within the window");
        // A decode step separates every two prefill steps: the decode lane never waits for
        // more than one prefill step.
        let order: Vec<bool> = calls.iter().map(|call| matches!(call, Call::Prefill(_))).collect();
        assert!(order.windows(2).all(|pair| !(pair[0] && pair[1])));
    }

    #[test]
    fn released_lanes_close_once_and_their_ids_go_stale() {
        let (mut engine, calls) = engine();
        let lanes: Vec<_> = (0..3).map(|_| engine.admit(spec(100, 3, PrecisionMode::Exact, true, false)).unwrap().0).collect();
        let mut events = Vec::new();
        while lanes.iter().any(|&lane| engine.tokens(lane) == Some(100)) {
            events.extend(engine.tick());
        }
        engine.release(lanes[2]);
        engine.release(lanes[2]);
        events.extend(run(&mut engine));
        assert_eq!(tokens_of(&events, lanes[0]).len(), 3);
        assert_eq!(tokens_of(&events, lanes[1]).len(), 3);
        assert_eq!(engine.tokens(lanes[2]), None);
        assert_eq!(calls.borrow().iter().filter(|call| **call == Call::Close(2)).count(), 1);
        let reused = engine.admit(spec(100, 1, PrecisionMode::Exact, true, false)).unwrap().0;
        assert_eq!(reused.slot, lanes[2].slot);
        assert_ne!(reused, lanes[2]);
        engine.set_stalled(lanes[2], true);
        assert!(engine.has_work(), "a stale id leaves the new lane alone");
    }

    #[test]
    fn retired_state_waits_while_settled_lanes_decode_and_goes_once_none_does() {
        let (mut engine, calls, _, lanes) = decoding_lanes(3);
        engine.release(lanes[1]);
        engine.settle();
        engine.tick();
        engine.release(lanes[0]);
        engine.settle();
        engine.tick();
        assert!(engine.holds_retired());
        assert_eq!(*calls.borrow(), [
            Call::Retire(1), Call::Decode(vec![0, 2]), Call::Retire(0), Call::Decode(vec![2]),
        ]);
        calls.borrow_mut().clear();
        // The host delivers the last lane's end before the device frees anything.
        engine.release(lanes[2]);
        assert_eq!(*calls.borrow(), [Call::Retire(2)]);
        engine.settle();
        assert_eq!(calls.borrow()[1..], [Call::Release("idle", vec![1, 0, 2])]);
        assert!(!engine.holds_retired());
        engine.settle();
        assert_eq!(calls.borrow().len(), 2, "an empty engine frees nothing twice");
    }

    #[test]
    fn a_stalled_peer_does_not_hold_retired_state() {
        let (mut engine, calls, _, lanes) = decoding_lanes(2);
        engine.release(lanes[0]);
        engine.set_stalled(lanes[1], true);
        engine.tick();
        assert_eq!(*calls.borrow(), [Call::Retire(0), Call::Release("idle", vec![0])]);
    }

    #[test]
    fn retired_state_goes_before_admission_prefill_first_decode_and_eviction() {
        let (mut engine, calls, _, lanes) = decoding_lanes(4);
        engine.release(lanes[0]);
        let mut joined = spec(300, 100, PrecisionMode::Auto, true, false);
        joined.open.context = Some(400);
        let joined = engine.admit(joined).unwrap().0;
        assert_eq!(*calls.borrow(), [Call::Retire(0), Call::Release("admission", vec![0]), Call::Open(0)]);

        // A lane ends between the new lane's steps. Every prefill step and capture finds no
        // retired state, whatever decode steps run between them.
        calls.borrow_mut().clear();
        engine.release(lanes[1]);
        while engine.tokens(joined) == Some(300) {
            engine.tick();
        }
        let first = calls.borrow().iter().position(|call| matches!(call, Call::Prefill(_) | Call::Capture(..))).unwrap();
        assert_eq!(calls.borrow()[first - 1], Call::Release("prefill", vec![1]));

        // The new lane's first decode step still allocates.
        calls.borrow_mut().clear();
        engine.release(lanes[2]);
        engine.tick();
        assert_eq!(*calls.borrow(), [
            Call::Retire(2), Call::Release("growth", vec![2]), Call::Decode(vec![0, 3]),
        ]);

        calls.borrow_mut().clear();
        engine.release(lanes[3]);
        engine.evict();
        assert_eq!(*calls.borrow(), [Call::Retire(3), Call::Release("memory", vec![3]), Call::Evict]);
    }

    #[test]
    fn a_capture_finds_no_retired_state() {
        let (mut engine, calls, _, lanes) = decoding_lanes(2);
        let mut open = spec(300, 100, PrecisionMode::Exact, true, false);
        open.open.context = Some(400);
        engine.admit(open).unwrap();
        while !calls.borrow().contains(&Call::Prefill(2)) {
            engine.tick();
        }
        calls.borrow_mut().clear();
        engine.release(lanes[0]);
        engine.tick();
        assert_eq!(calls.borrow()[..3], [
            Call::Retire(0), Call::Release("prefill", vec![0]), Call::Capture(2, false),
        ]);
    }

    #[test]
    fn retired_state_goes_before_the_decode_step_that_finds_pressure_or_growth() {
        for reason in ["memory", "growth"] {
            let (mut engine, calls, due, lanes) = decoding_lanes(2);
            engine.release(lanes[0]);
            engine.tick();
            assert_eq!(*calls.borrow(), [Call::Retire(0), Call::Decode(vec![1])]);
            *due.borrow_mut() = Some(reason);
            engine.tick();
            assert_eq!(calls.borrow()[2..], [Call::Release(reason, vec![0]), Call::Decode(vec![1])]);
        }
    }

    #[test]
    fn failed_decode_lanes_retire_and_prefilling_lanes_close_at_once() {
        let device = Fake { retired: Some(Vec::new()), fail_decode: Some(1), ..Fake::default() };
        let (mut engine, calls) = engine_with(device);
        let first = engine.admit(spec(100, 9, PrecisionMode::Auto, true, false)).unwrap().0;
        let failed = engine.admit(spec(100, 9, PrecisionMode::Auto, true, false)).unwrap().0;
        let prefilling = engine.admit(spec(900, 9, PrecisionMode::Auto, true, false)).unwrap().0;
        while !calls.borrow().contains(&Call::Retire(1)) {
            engine.tick();
        }
        assert!(engine.take_retired(failed));
        assert!(!engine.take_retired(failed));
        assert!(!engine.take_retired(first));
        engine.release(prefilling);
        assert_eq!(calls.borrow().last(), Some(&Call::Close(2)));
        assert!(!engine.take_retired(prefilling));
    }

    #[test]
    fn retired_due_frees_without_decoding_lanes_and_before_first_steps() {
        let cases: [(&[bool], Option<&'static str>, Option<&'static str>); 5] = [
            (&[], None, Some("idle")),
            (&[true, false], None, Some("growth")),
            (&[true, true], None, None),
            (&[true], Some("memory"), Some("memory")),
            (&[false], Some("memory"), Some("growth")),
        ];
        for (decoded, device, expected) in cases {
            assert_eq!(retired_due(decoded.iter().copied(), || device), expected, "{decoded:?} {device:?}");
        }
    }

    #[test]
    fn retired_sessions_are_freed_by_release_and_by_drop_on_their_own_thread() {
        struct Session(Rc<RefCell<Vec<u32>>>, u32);
        impl Drop for Session {
            fn drop(&mut self) {
                self.0.borrow_mut().push(self.1);
            }
        }
        // `Rc` keeps `Retired` on one thread, as the native sessions require.
        let freed = Rc::new(RefCell::new(Vec::new()));
        let mut retired = Retired::default();
        assert!(retired.is_empty());
        retired.push(Session(freed.clone(), 1));
        retired.push(Session(freed.clone(), 2));
        assert!(freed.borrow().is_empty() && !retired.is_empty());
        retired.release("admission");
        assert_eq!(*freed.borrow(), [1, 2]);
        assert!(retired.is_empty());
        assert_eq!(retired.stats().get("admission").map(|&(sessions, _)| sessions), Some(2));
        retired.push(Session(freed.clone(), 3));
        drop(retired);
        assert_eq!(*freed.borrow(), [1, 2, 3]);
    }

    #[test]
    fn non_finite_lane_fails_without_its_siblings() {
        let device = Fake { fail_decode: Some(1), ..Fake::default() };
        let mut engine = TextEngine::new(Box::new(device));
        let lanes: Vec<_> = (0..3).map(|_| engine.admit(spec(100, 3, PrecisionMode::Exact, true, false)).unwrap().0).collect();
        let events = run(&mut engine);
        let failed: Vec<LaneId> = events.iter().filter_map(|event| match event {
            Event::Failed { lane, .. } => Some(*lane),
            _ => None,
        }).collect();
        assert_eq!(failed, [lanes[1]]);
        assert_eq!(tokens_of(&events, lanes[0]).len(), 3);
        assert_eq!(tokens_of(&events, lanes[2]).len(), 3);
    }

    #[derive(Default)]
    struct StepFake {
        fail_savepoint: bool,
        replay: Option<Result<u32, TextError>>,
        calls: Vec<&'static str>,
    }

    impl StepSession for StepFake {
        type Savepoint = u8;

        fn step_savepoint(&mut self) -> Result<u8, TextError> {
            self.calls.push("step_savepoint");
            if self.fail_savepoint { Err(TextError::other("savepoint failed".into())) } else { Ok(0) }
        }

        fn rollback(&mut self, _: u8) -> Result<(), TextError> {
            self.calls.push("rollback");
            Ok(())
        }

        fn commit(&mut self, _: u8) -> Result<(), TextError> {
            self.calls.push("commit");
            Ok(())
        }

        fn replay_exact(&mut self, _: u32) -> Result<u32, TextError> {
            self.calls.push("replay");
            self.replay.clone().expect("no replay expected")
        }
    }

    fn plan_steps(lanes: &mut [StepFake], plans: &[Plan], guards: &[bool]) -> (Vec<Option<u8>>, Vec<Option<String>>) {
        let mut sessions: Vec<&mut StepFake> = lanes.iter_mut().collect();
        let (savepoints, failed) = step_savepoints(&mut sessions, plans, guards);
        (savepoints, failed.into_iter().map(|error| error.map(|error| error.to_string())).collect())
    }

    #[test]
    fn lossy_lane_without_a_savepoint_fails_alone_and_its_siblings_settle() {
        let nax = Plan::C_VERIFY_NAX_QMV;
        let failing = || StepFake { fail_savepoint: true, ..StepFake::default() };
        let mut lanes = [StepFake::default(), failing(), StepFake::default()];
        let (savepoints, failed) = plan_steps(&mut lanes, &[nax; 3], &[false; 3]);
        assert_eq!(savepoints, [Some(0), None, Some(0)]);
        assert_eq!(failed, [None, Some("savepoint failed".to_owned()), None]);
        for lane in [0, 2] {
            assert_eq!(settle_decode_step(&mut lanes[lane], 5, 7, true, savepoints[lane]).unwrap(), 7);
            // The first plan releases its savepoint before the lanes are planned again.
            assert_eq!(lanes[lane].calls, ["step_savepoint", "commit", "step_savepoint", "commit"]);
        }
        assert_eq!(lanes[1].calls, ["step_savepoint"]);

        // A guarded lane left alone decodes exact, so it keeps no savepoint and never replays.
        let mut lanes = [StepFake::default(), failing()];
        let (savepoints, failed) = plan_steps(&mut lanes, &[nax; 2], &[true; 2]);
        assert_eq!(savepoints, [None, None]);
        assert_eq!(failed, [None, Some("savepoint failed".to_owned())]);
        let error = settle_decode_step(&mut lanes[0], 5, 7, false, None).unwrap_err();
        assert_eq!(error.to_string(), "the lane produced non-finite logits");
        assert_eq!(lanes[0].calls, ["step_savepoint", "commit"]);
    }

    #[test]
    fn guarded_nax_beside_exact_takes_no_savepoint_and_keeps_replay_errors() {
        let nax = Plan::C_VERIFY_NAX_QMV;
        assert_eq!(lossy_lanes(&[nax, Plan::EXACT], &[true, true]), [false, false]);
        assert_eq!(lossy_lanes(&[nax, nax], &[true, true]), [true, true]);
        assert_eq!(lossy_lanes(&[nax], &[false]), [true]);

        let mut lanes = [StepFake::default(), StepFake::default()];
        let (savepoints, failed) = plan_steps(&mut lanes, &[nax, Plan::EXACT], &[true, true]);
        assert_eq!(savepoints, [None, None]);
        assert_eq!(failed, [None, None]);
        let error = settle_decode_step(&mut lanes[0], 5, 7, false, savepoints[0]).unwrap_err();
        assert_eq!(error.to_string(), "the lane produced non-finite logits");
        assert!(lanes.iter().all(|lane| lane.calls.is_empty()));

        // A replay error reaches the caller unchanged.
        let mut lane = StepFake { replay: Some(Err(TextError::other("device lost".into()))), ..StepFake::default() };
        assert_eq!(settle_decode_step(&mut lane, 5, 7, false, Some(0)).unwrap_err().to_string(), "device lost");
        assert_eq!(lane.calls, ["rollback", "commit", "replay"]);
        let failed_step = MtpStep { tokens: [0; MTP_VERIFY_ROWS], count: 0, draft: u32::MAX };
        assert_eq!(settle_mtp_step(&mut lane, 5, failed_step, true).unwrap_err().to_string(), "device lost");
        assert_eq!(settle_mtp_step(&mut StepFake::default(), 5, failed_step, false).unwrap(), failed_step);
        let mut lane = StepFake { replay: Some(Ok(9)), ..StepFake::default() };
        let replayed = settle_mtp_step(&mut lane, 5, failed_step, true).unwrap();
        assert_eq!((replayed.committed(), replayed.proposal()), (&[9][..], None));

        // C_VERIFY_NAX_SDPA stays active at W=1 regardless of the QMV width guard.
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        assert_eq!(lossy_lanes(&[sdpa], &[true]), [true]);
        assert_eq!(lossy_lanes(&[nax | sdpa], &[true]), [true]);
        assert_eq!((nax | sdpa).for_sampled_decode(), Plan::EXACT);
    }

    #[test]
    fn stalled_lanes_join_no_call_and_export_before_their_next_chunk() {
        let (mut engine, calls) = engine();
        let capture = |engine: &mut TextEngine| {
            let mut spec = spec(300, 2, PrecisionMode::Exact, true, false);
            spec.open.context = Some(400);
            engine.admit(spec).unwrap().0
        };
        let a = capture(&mut engine);
        let b = capture(&mut engine);
        engine.set_stalled(b, true);
        let events = run(&mut engine);
        assert!(!calls.borrow().iter().any(|call| matches!(call, Call::Prefill(1) | Call::Capture(1, _))));
        assert_eq!(tokens_of(&events, a).len(), 2);
        assert!(events.iter().any(|event| matches!(event, Event::Captured { lane, .. } if *lane == a)));
        engine.set_stalled(b, false);
        let c = capture(&mut engine);
        calls.borrow_mut().clear();
        let events = run(&mut engine);
        let calls = calls.borrow();
        let captures: Vec<usize> = calls.iter().enumerate().filter(|(_, call)| matches!(call, Call::Capture(..))).map(|(i, _)| i).collect();
        assert_eq!(captures.len(), 2);
        // A due lane waits for its export: no chunk of it runs before its capture.
        for (slot, lane) in [(1, b), (2, c)] {
            let exported = calls.iter().position(|call| *call == Call::Capture(slot, false)).unwrap();
            let chunks: Vec<usize> = calls.iter().enumerate()
                .filter(|(_, call)| **call == Call::Prefill(slot)).map(|(i, _)| i).collect();
            assert!(chunks[0] < exported && chunks[1] > exported);
            assert_eq!(tokens_of(&events, lane).len(), 2);
        }
    }

    /// A greedy `auto` lane of `prompt` tokens that writes snapshots.
    fn snapshot_spec(prompt: usize, limit: u64) -> LaneSpec {
        let mut lane = spec(prompt, limit, PrecisionMode::Auto, true, false);
        lane.open.context = Some(prompt + limit as usize + 8);
        lane
    }

    /// The captures that run between two device steps, for each run of captures.
    fn capture_runs(calls: &[Call]) -> Vec<(Vec<usize>, Option<Call>)> {
        let mut runs = Vec::new();
        let mut run = Vec::new();
        for call in calls {
            match call {
                Call::Capture(slot, _) => run.push(*slot),
                other if !run.is_empty() => runs.push((std::mem::take(&mut run), Some(other.clone()))),
                _ => {}
            }
        }
        if !run.is_empty() {
            runs.push((run, None));
        }
        runs
    }

    #[test]
    fn a_snapshot_cohort_exports_every_boundary_and_never_splits() {
        // With and without the DeepSeek deferred cohort model.
        for cohorts in [Some(Cohorts::default()), None] {
            let modeled = cohorts.is_some();
            let device = Fake { snapshot_every: Some(100), cohorts, ..Fake::default() };
            let started = device.started_cohorts.clone();
            let (mut engine, calls) = engine_with(device);
            let lanes: Vec<_> = (0..4).map(|_| engine.admit(snapshot_spec(500, 2)).unwrap().0).collect();
            let events = run(&mut engine);
            let calls = calls.borrow();
            assert!(!calls.iter().any(|call| matches!(call, Call::Prefill(_))), "{calls:?}");
            let cohorts: Vec<&Call> = calls.iter().filter(|call| matches!(call, Call::Cohort(_))).collect();
            assert_eq!(cohorts.len(), 5);
            assert!(cohorts.iter().all(|call| matches!(call, Call::Cohort(slots) if slots.len() == 4)));
            // Each of the four inner boundaries exports every lane once, before the next chunk.
            let runs = capture_runs(&calls);
            assert_eq!(runs.len(), 4);
            for (slots, next) in runs {
                assert_eq!(slots.iter().copied().collect::<BTreeSet<_>>(), BTreeSet::from([0, 1, 2, 3]));
                assert!(matches!(next, Some(Call::Cohort(_))));
            }
            for lane in lanes {
                assert_eq!(tokens_of(&events, lane).len(), 2);
            }
            if modeled {
                assert_eq!(started.borrow().len(), 1, "the lanes keep one cohort");
            }
        }
    }

    #[test]
    fn snapshot_exports_keep_the_decode_and_prefill_balance() {
        // Two lanes decode while four lanes prefill. Snapshots must not change how many decode
        // steps run between two prefill steps, and a decode tick exports at most one snapshot.
        let schedule = |snapshots: bool| {
            let (mut engine, calls) = engine_with(Fake { snapshot_every: Some(100), ..Fake::default() });
            let decoders: Vec<_> = (0..2)
                .map(|_| engine.admit(spec(100, 80, PrecisionMode::Auto, true, false)).unwrap().0)
                .collect();
            while decoders.iter().any(|&lane| engine.tokens(lane) < Some(102)) {
                engine.tick();
            }
            calls.borrow_mut().clear();
            for _ in 0..4 {
                let lane = if snapshots { snapshot_spec(600, 1) } else { spec(600, 1, PrecisionMode::Auto, true, false) };
                engine.admit(lane).unwrap();
            }
            run(&mut engine);
            let calls = calls.borrow().clone();
            calls
        };
        let decode_between = |calls: &[Call]| {
            let mut gaps = Vec::new();
            let mut decodes = 0;
            for call in calls {
                match call {
                    Call::Decode(_) => decodes += 1,
                    Call::Cohort(_) | Call::Prefill(_) => gaps.push(std::mem::take(&mut decodes)),
                    _ => {}
                }
            }
            gaps
        };
        let with = schedule(true);
        let without = schedule(false);
        assert!(!with.iter().any(|call| matches!(call, Call::Prefill(_))), "{with:?}");
        assert_eq!(decode_between(&with), decode_between(&without));
        for (slots, next) in capture_runs(&with) {
            if matches!(next, Some(Call::Decode(_))) {
                assert_eq!(slots.len(), 1, "a decode tick exports one snapshot");
            }
        }
    }

    #[test]
    fn a_failed_cancelled_or_stalled_due_lane_leaves_its_peers_one_cohort() {
        for case in ["changed weights", "snapshot fault", "cancel", "stall"] {
            let device = Fake {
                snapshot_every: Some(100),
                fail_capture: (case == "changed weights").then_some(0),
                snapshot_fault_at: (case == "snapshot fault").then_some(SnapshotFaultAt::Capture),
                ..Fake::default()
            };
            let (mut engine, calls) = engine_with(device);
            let lanes: Vec<_> = (0..4).map(|_| engine.admit(snapshot_spec(400, 1)).unwrap().0).collect();
            // The first cohort chunk takes every lane to its first boundary.
            engine.tick();
            match case {
                "cancel" => {
                    engine.release(lanes[0]);
                }
                "stall" => engine.set_stalled(lanes[0], true),
                _ => {}
            }
            engine.tick();
            {
                let calls = calls.borrow();
                // The peers keep prefilling together. A lane restarted from zero may join them.
                let last = calls.iter().rev().find(|call| matches!(call, Call::Cohort(_) | Call::Prefill(_)));
                assert!(
                    matches!(last, Some(Call::Cohort(slots)) if [1, 2, 3].iter().all(|slot| slots.contains(slot))),
                    "{case}: {calls:?}"
                );
            }
            if case == "stall" {
                engine.set_stalled(lanes[0], false);
            }
            let mut ticks = 0;
            while engine.has_work() {
                engine.tick();
                ticks += 1;
                assert!(ticks < 100, "{case}: the engine must finish");
            }
            let calls = calls.borrow();
            let singles: Vec<_> = calls.iter().filter(|call| matches!(call, Call::Prefill(slot) if *slot != 0)).collect();
            assert!(singles.is_empty(), "{case}: {calls:?}");
            if case == "stall" {
                // The resumed lane exports its boundary before its next chunk.
                let exported = calls.iter().position(|call| *call == Call::Capture(0, true)).unwrap();
                let first = calls.iter().position(|call| matches!(call, Call::Cohort(_))).unwrap();
                let next = first + 1 + calls[first + 1..].iter().position(|call| match call {
                    Call::Cohort(slots) => slots.contains(&0),
                    Call::Prefill(slot) => *slot == 0,
                    _ => false,
                }).unwrap();
                assert!(exported < next, "{calls:?}");
            }
        }
    }

    #[test]
    fn restored_boundary_is_not_reexported_before_prefill_advances() {
        let dir = std::env::temp_dir().join(format!("vf-capture-restored-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = std::sync::Arc::new(crate::session_cache::SessionCache::open(&dir).unwrap());
        let mut capture = Capture::from_opened(
            CacheScope::durable(cache),
            Domain::new([1; 32], vec![0]),
            Domain::new([1; 32], vec![0, 1]),
            Some(8192),
            4096,
            4096,
        );
        assert!(!capture.due(Some((4096, true))));
        assert!(capture.due(Some((8192, true))));
        capture.exported = Some(8192);
        assert!(!capture.due(Some((8192, true))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_prefix_restores_at_its_deepest_anchor() {
        use crate::{context_store::memory::MemoryStore, text::SnapshotRecord};

        let scope = CacheScope::memory(MemoryStore::new(1 << 20));
        let canonical = Domain::new([1; 32], vec![0]);
        let ragged = Domain::new([1; 32], vec![0, 1]);
        let capture = Capture::from_opened(scope.clone(), canonical.clone(), ragged, Some(3072), 0, 0);
        let first = vec![1; 3092];
        let second = [vec![1; 2915], vec![2; 177]].concat();
        let canonical_boundaries = [1024, 2048, 3072];
        for at in canonical_boundaries {
            let write_anchor = capture.writes_anchor(at, || canonical_boundaries.contains(&at));
            let export = |ends: &[u64], sink: &mut dyn FnMut(SnapshotRecord<'_>) -> bool| {
                ends.iter().all(|&end| sink(SnapshotRecord::Block {
                    end: end as usize,
                    bytes: b"attention",
                    cells: 0,
                })) && (!write_anchor || sink(SnapshotRecord::Anchor { end: at, bytes: b"recurrent" }))
            };
            if write_anchor {
                assert!(scope.store(&canonical, &first, at, export).is_some());
            } else {
                assert!(scope.store_blocks(&canonical, &first, at, export));
            }
        }
        assert!(scope.probe(&canonical, &first, &[1024]).is_none());
        assert_eq!(scope.probe(&canonical, &first, &canonical_boundaries).unwrap().end, 3072);
        let restored = scope.load(&scope.probe(&canonical, &second, &canonical_boundaries).unwrap()).unwrap();
        assert_eq!(restored.end, 2048);
        assert_eq!(restored.anchor(), b"recurrent");
    }

    #[test]
    fn shared_prefix_anchors_only_use_early_canonical_boundaries() {
        use crate::context_store::memory::MemoryStore;

        let capture = Capture::from_opened(
            CacheScope::memory(MemoryStore::new(1 << 20)),
            Domain::new([1; 32], vec![0]),
            Domain::new([1; 32], vec![0, 1]),
            Some(200 * 1024),
            0,
            0,
        );
        for (off_grid, expected) in [
            (None, &[2048, 4096, 200 * 1024][..]),
            (Some(2048), &[4096, 200 * 1024][..]),
            (Some(4096), &[2048, 200 * 1024][..]),
        ] {
            let anchors: Vec<_> = (256..=200 * 1024)
                .step_by(256)
                .filter(|&at| capture.writes_anchor(at, || Some(at) != off_grid))
                .collect();
            assert_eq!(anchors, expected);
        }
    }

    #[test]
    fn sampled_and_plain_lanes_share_one_decode_call() {
        let (mut engine, calls) = engine();
        let mut events = Vec::new();
        for slot in 0..3 {
            let mut lane = spec(100, 6, PrecisionMode::Exact, slot != 1, false);
            if slot == 2 {
                lane.readout.mask = Some(Arc::new(TokenMask { words: vec![1] }));
            }
            engine.admit(lane).unwrap();
            engine.start(slot, 1, &mut events);
        }
        engine.decode_step(&[0, 1, 2], &mut events);
        assert!(calls.borrow().contains(&Call::SampledBatch(vec![1, 2, 0])));
    }

    #[test]
    fn set_mask_switches_admitted_greedy_lane_off_copy_step_to_masked_readout() {
        let mut fake = Fake::default();
        fake.copy_ready = true;
        let calls = fake.calls.clone();
        let mut engine = TextEngine::new(Box::new(fake));
        let lane = engine.admit(spec(100, 6, PrecisionMode::Exact, true, false)).unwrap().0;
        let mut events = Vec::new();
        // Prefill emits first token.
        events.extend(engine.tick());
        assert_eq!(tokens_of(&events, lane).len(), 1);
        // Without a mask, lone greedy lane takes copy_step (2 tokens in one step).
        events.extend(engine.tick());
        assert_eq!(calls.borrow().last(), Some(&Call::Copy(0)));
        assert_eq!(tokens_of(&events, lane).len(), 3);
        // Dynamically attach a mask excluding the greedy argmax -> must switch to single-row readout.
        let mut mask = TokenMask::empty(64);
        mask.set(42);
        engine.set_mask(lane, Some(Arc::new(mask)));
        events.extend(engine.tick());
        assert_eq!(calls.borrow().last(), Some(&Call::Sampled(0)));
        assert_eq!(tokens_of(&events, lane).last(), Some(&42));
        assert_eq!(tokens_of(&events, lane).len(), 4);
        // Clearing the mask restores copy_step cleanly.
        engine.set_mask(lane, None);
        events.extend(engine.tick());
        assert_eq!(calls.borrow().last(), Some(&Call::Copy(0)));
        assert_eq!(tokens_of(&events, lane).len(), 6);
    }

    #[test]
    fn verify_batches_uncached_drafts_and_isolates_draft_errors() {
        let fake = Fake { batch_draft: true, fail_draft: Some(1), ..Fake::default() };
        let (mut engine, calls) = engine_with(fake);
        let l0 = engine.admit(spec(100, 6, PrecisionMode::Exact, true, true)).unwrap().0;
        let l1 = engine.admit(spec(100, 6, PrecisionMode::Exact, true, true)).unwrap().0;
        let l2 = engine.admit(spec(100, 6, PrecisionMode::Exact, true, true)).unwrap().0;
        let mut events = Vec::new();
        for slot in 0..3 {
            engine.start(slot, 1, &mut events);
        }
        // Pre-cache a draft on slot 0 so only slots 1 and 2 need batched drafting.
        engine.slot(0).draft = Some(9);
        calls.borrow_mut().clear();
        engine.verify(vec![(0, 1, 5), (1, 1, 5), (2, 1, 5)], &mut events);
        assert_eq!(
            *calls.borrow(),
            vec![
                Call::DraftBatch(vec![1, 2]),
                Call::Close(1),
                Call::Verify(vec![(0, 5), (2, 5)]),
            ]
        );
        assert!(events.iter().any(|e| matches!(e, Event::Failed { lane, .. } if *lane == l1)));
        assert_eq!(tokens_of(&events, l0).len(), 3);
        assert_eq!(tokens_of(&events, l2).len(), 3);
    }

    #[test]
    fn copy_batch_handles_mixed_eligible_and_hitchhiker_lanes() {
        let fake = Fake { copy_ready: true, batch_copy: true, ..Fake::default() };
        let (mut engine, calls) = engine_with(fake);
        let l0 = engine.admit(spec(100, 6, PrecisionMode::Auto, true, false)).unwrap().0;
        let l1 = engine.admit(spec(100, 2, PrecisionMode::Auto, true, false)).unwrap().0;
        let l2 = engine.admit(spec(100, 5, PrecisionMode::Auto, true, false)).unwrap().0;
        let mut events = Vec::new();
        // Prefill all 3 lanes in one cohort tick (each emits 1 seed token, leaving remaining = 5, 1, 4).
        events.extend(engine.tick());
        calls.borrow_mut().clear();
        // One decode tick: l1 has remaining == 1 so it hitches a ride with max_rows = 1.
        events.extend(engine.tick());
        assert_eq!(
            *calls.borrow(),
            vec![Call::CopyBatch(vec![(0, 5), (1, 1), (2, 4)])]
        );
        assert_eq!(tokens_of(&events, l0).len(), 3);
        assert_eq!(tokens_of(&events, l1).len(), 2);
        assert_eq!(tokens_of(&events, l2).len(), 3);
    }

    #[test]
    fn copy_batch_falls_back_when_disabled_or_no_lane_has_two_tokens_left() {
        // batch_copy = false falls back to ordinary decode.
        let fake = Fake { copy_ready: true, batch_copy: false, ..Fake::default() };
        let (mut engine, calls) = engine_with(fake);
        let _l0 = engine.admit(spec(100, 6, PrecisionMode::Auto, true, false)).unwrap().0;
        let _l1 = engine.admit(spec(100, 6, PrecisionMode::Auto, true, false)).unwrap().0;
        let _ = engine.tick();
        calls.borrow_mut().clear();
        let _ = engine.tick();
        assert_eq!(*calls.borrow(), vec![Call::Decode(vec![0, 1])]);

        // batch_copy = true but all lanes only have 1 token remaining -> ordinary decode.
        let fake2 = Fake { copy_ready: true, batch_copy: true, ..Fake::default() };
        let (mut engine2, calls2) = engine_with(fake2);
        let _a = engine2.admit(spec(100, 2, PrecisionMode::Auto, true, false)).unwrap().0;
        let _b = engine2.admit(spec(100, 2, PrecisionMode::Auto, true, false)).unwrap().0;
        let _ = engine2.tick();
        calls2.borrow_mut().clear();
        let _ = engine2.tick();
        assert_eq!(*calls2.borrow(), vec![Call::Decode(vec![0, 1])]);
    }

    #[test]
    fn set_mask_switches_multi_lane_copy_batch_to_sampled_readout() {
        let fake = Fake { copy_ready: true, batch_copy: true, ..Fake::default() };
        let (mut engine, calls) = engine_with(fake);
        let l0 = engine.admit(spec(100, 7, PrecisionMode::Auto, true, false)).unwrap().0;
        let l1 = engine.admit(spec(100, 7, PrecisionMode::Auto, true, false)).unwrap().0;
        let mut events = Vec::new();
        events.extend(engine.tick());
        calls.borrow_mut().clear();
        // Both greedy without mask -> copy_batch.
        events.extend(engine.tick());
        assert_eq!(*calls.borrow(), vec![Call::CopyBatch(vec![(0, 6), (1, 6)])]);
        assert_eq!(tokens_of(&events, l0).len(), 3);
        assert_eq!(tokens_of(&events, l1).len(), 3);
        // Attach mask to l0 -> l0 switches to sampled readout while copy-ready l1 keeps copy_step.
        let mut mask = TokenMask::empty(64);
        mask.set(42);
        engine.set_mask(l0, Some(Arc::new(mask)));
        calls.borrow_mut().clear();
        events.extend(engine.tick());
        assert_eq!(*calls.borrow(), vec![Call::SampledBatch(vec![0]), Call::Sampled(0), Call::Copy(1)]);
        assert_eq!(tokens_of(&events, l0).last(), Some(&42));
        assert_eq!(tokens_of(&events, l1).len(), 5);
        // Clear mask -> restores copy_batch.
        engine.set_mask(l0, None);
        calls.borrow_mut().clear();
        events.extend(engine.tick());
        assert_eq!(*calls.borrow(), vec![Call::CopyBatch(vec![(0, 3), (1, 2)])]);
    }

    #[test]
    fn charge_preserves_positive_credit_across_decode_heartbeat_and_clamps_negative_debt() {
        // Part 1: Decode burst (250 ms) followed by 40 ms decode steps and 100 ms prefill steps.
        let mut decode_costs = std::collections::VecDeque::from([
            Duration::from_millis(250),
            Duration::from_millis(40),
            Duration::from_millis(40),
        ]);
        let mut fake = Fake {
            chunk_rows: Some(1024),
            decode_cost: Some(Duration::from_millis(40)),
            prefill_cost: Some(Duration::from_millis(100)),
            ..Fake::default()
        };
        fake.decode_costs.append(&mut decode_costs);
        let (mut engine, calls) = engine_with(fake);
        let _live = engine.admit(auto(100, 1000)).unwrap().0;
        engine.tick();
        let _prefilling = engine.admit(auto(4096, 1)).unwrap().0;
        calls.borrow_mut().clear();

        // Tick 1: decode runs 250 ms -> balance clamps to +BALANCE_CAP (+200 ms), decode_due = false.
        engine.tick();
        assert!(matches!(calls.borrow().last(), Some(Call::Decode(_))));
        assert_eq!(engine.balance, BALANCE_CAP);
        assert!(!engine.decode_due);

        // Tick 2: prefill runs 100 ms -> balance = +100 ms (not zeroed), decode_due = true.
        engine.tick();
        assert_eq!(calls.borrow().last(), Some(&Call::Prefill(1)));
        assert_eq!(engine.balance, PREFILL_SLICE.as_nanos() as i128);
        assert!(engine.decode_due);

        // Tick 3: decode_due forces one 40 ms decode heartbeat -> balance = +140 ms, decode_due = false.
        engine.tick();
        assert!(matches!(calls.borrow().last(), Some(Call::Decode(_))));
        assert_eq!(engine.balance, Duration::from_millis(140).as_nanos() as i128);
        assert!(!engine.decode_due);

        // Tick 4: positive credit was preserved, so prefill runs immediately after the heartbeat.
        engine.tick();
        assert_eq!(calls.borrow().last(), Some(&Call::Prefill(1)));
        assert_eq!(engine.balance, Duration::from_millis(40).as_nanos() as i128);
        assert!(engine.decode_due);

        // Part 2: Large uninterruptible prefill (600 ms) clamps negative debt at -BALANCE_CAP (-200 ms).
        let fake2 = Fake {
            chunk_rows: Some(1024),
            decode_cost: Some(Duration::from_millis(100)),
            prefill_cost: Some(Duration::from_millis(600)),
            ..Fake::default()
        };
        let (mut engine2, calls2) = engine_with(fake2);
        let _live2 = engine2.admit(auto(100, 1000)).unwrap().0;
        engine2.tick();
        let _long2 = engine2.admit(auto(4096, 1)).unwrap().0;
        calls2.borrow_mut().clear();

        // Decode 100 ms -> balance = +100 ms.
        engine2.tick();
        assert!(matches!(calls2.borrow().last(), Some(Call::Decode(_))));
        // Prefill 600 ms -> balance clamps to -200 ms instead of -500 ms.
        engine2.tick();
        assert_eq!(calls2.borrow().last(), Some(&Call::Prefill(1)));
        assert_eq!(engine2.balance, -BALANCE_CAP);
        assert!(engine2.decode_due);

        // Decode only runs 3 steps (300 ms) to cross > 0, never 6 steps (600 ms).
        for _ in 0..3 {
            engine2.tick();
            assert!(matches!(calls2.borrow().last(), Some(Call::Decode(_))));
        }
        engine2.tick();
        assert_eq!(calls2.borrow().last(), Some(&Call::Prefill(1)));
    }

    #[test]
    fn concurrent_prefill_caps_non_exact_lane_and_marks_ragged_without_affecting_exact_or_solo() {
        // Solo W=1 Auto keeps full 4096 chunk and ragged == false.
        let (mut solo_engine, _) = engine_with(Fake { chunk_rows: Some(4096), ..Fake::default() });
        let solo = solo_engine.admit(auto(8192, 1)).unwrap().0;
        solo_engine.tick();
        let solo_lane = solo_engine.lane(solo).unwrap();
        assert_eq!(solo_lane.prefilled, 4096);
        assert!(!solo_lane.ragged);

        // Concurrent Auto (both == true) caps chunk to 1024 and marks ragged == true.
        let (mut auto_engine, _) = engine_with(Fake { chunk_rows: Some(4096), ..Fake::default() });
        let _live = auto_engine.admit(auto(100, 1000)).unwrap().0;
        auto_engine.tick();
        let auto_lane_id = auto_engine.admit(auto(8192, 1)).unwrap().0;
        // Tick 1 runs decode (+10 ms balance), Tick 2 runs capped prefill.
        auto_engine.tick();
        auto_engine.tick();
        let auto_lane = auto_engine.lane(auto_lane_id).unwrap();
        assert_eq!(auto_lane.prefilled, CONCURRENT_PREFILL_CHUNK_CAP as u64);
        assert!(auto_lane.ragged);

        // Concurrent Exact (both == true) stays uncapped at 4096 with ragged == false.
        let (mut exact_engine, _) = engine_with(Fake { chunk_rows: Some(4096), ..Fake::default() });
        let _live = exact_engine.admit(auto(100, 1000)).unwrap().0;
        exact_engine.tick();
        let exact_lane_id = exact_engine.admit(spec(8192, 1, PrecisionMode::Exact, true, false)).unwrap().0;
        exact_engine.tick();
        exact_engine.tick();
        let exact_lane = exact_engine.lane(exact_lane_id).unwrap();
        assert_eq!(exact_lane.prefilled, 4096);
        assert!(!exact_lane.ragged);
    }

    #[test]
    fn decode_step_decouples_copy_ready_greedy_from_sampled_while_merging_plain_greedy() {
        // Case 1: sampled + 1 copy_ready greedy -> SampledBatch([0]) + Copy(1) with multi-token commit.
        {
            let (mut engine, calls) = engine_with(Fake { copy_ready: true, ..Fake::default() });
            let mut events = Vec::new();
            let s0 = engine.admit(spec(100, 6, PrecisionMode::Exact, false, false)).unwrap().0;
            let g1 = engine.admit(spec(100, 6, PrecisionMode::Exact, true, false)).unwrap().0;
            // Prefill both Exact lanes so `lane.cursor == lane.prompt` and `copy_ready` activates.
            while tokens_of(&events, g1).is_empty() {
                events.extend(engine.tick());
            }
            calls.borrow_mut().clear();
            let before_s0 = tokens_of(&events, s0).len();
            let before_g1 = tokens_of(&events, g1).len();
            engine.decode_step(&[0, 1], &mut events);
            assert_eq!(
                *calls.borrow(),
                vec![Call::SampledBatch(vec![0]), Call::Sampled(0), Call::Copy(1)]
            );
            assert_eq!(tokens_of(&events, s0).len(), before_s0 + 1);
            assert_eq!(tokens_of(&events, g1).len(), before_g1 + 2);
        }

        // Case 2: sampled + 2 copy_ready greedy + batch_copy = true -> SampledBatch([0]) + CopyBatch([1, 2]).
        {
            let (mut engine, calls) = engine_with(Fake {
                copy_ready: true,
                batch_copy: true,
                ..Fake::default()
            });
            let mut events = Vec::new();
            let s0 = engine.admit(spec(100, 20, PrecisionMode::Exact, false, false)).unwrap().0;
            let g1 = engine.admit(spec(100, 20, PrecisionMode::Exact, true, false)).unwrap().0;
            let g2 = engine.admit(spec(100, 20, PrecisionMode::Exact, true, false)).unwrap().0;
            while tokens_of(&events, g2).is_empty() {
                events.extend(engine.tick());
            }
            calls.borrow_mut().clear();
            let before_s0 = tokens_of(&events, s0).len();
            let before_g1 = tokens_of(&events, g1).len();
            let before_g2 = tokens_of(&events, g2).len();
            let rem1 = usize::try_from(engine.lane(g1).unwrap().remaining()).unwrap();
            let rem2 = usize::try_from(engine.lane(g2).unwrap().remaining()).unwrap();
            assert!(rem1 >= 2 && rem2 >= 2);
            engine.decode_step(&[0, 1, 2], &mut events);
            assert_eq!(
                *calls.borrow(),
                vec![
                    Call::SampledBatch(vec![0]),
                    Call::Sampled(0),
                    Call::CopyBatch(vec![(1, rem1), (2, rem2)]),
                ]
            );
            assert_eq!(tokens_of(&events, s0).len(), before_s0 + 1);
            assert_eq!(tokens_of(&events, g1).len(), before_g1 + 2);
            assert_eq!(tokens_of(&events, g2).len(), before_g2 + 2);
        }

        // Case 3: sampled + 2 copy_ready greedy + batch_copy = false -> merged into SampledBatch.
        {
            let (mut engine, calls) = engine_with(Fake {
                copy_ready: true,
                batch_copy: false,
                ..Fake::default()
            });
            let mut events = Vec::new();
            engine.admit(spec(100, 20, PrecisionMode::Exact, false, false)).unwrap();
            engine.admit(spec(100, 20, PrecisionMode::Exact, true, false)).unwrap();
            let g2 = engine.admit(spec(100, 20, PrecisionMode::Exact, true, false)).unwrap().0;
            while tokens_of(&events, g2).is_empty() {
                events.extend(engine.tick());
            }
            calls.borrow_mut().clear();
            engine.decode_step(&[0, 1, 2], &mut events);
            assert_eq!(
                *calls.borrow(),
                vec![
                    Call::SampledBatch(vec![0, 1, 2]),
                    Call::Sampled(0),
                    Call::Sampled(1),
                    Call::Sampled(2),
                ]
            );
        }
    }

    #[test]
    fn concurrent_mixed_prefill_places_long_head_second_so_tight_budget_never_starves_long() {
        // Simulate 1 active decode + 3 short (1024) + 1 long (8192) under a 2-lane (2048-row)
        // concurrent cohort budget: every prefill step must advance the long lane.
        let (mut engine, calls) = engine_with(Fake {
            chunk_rows: Some(1024),
            cohort_width: Some(2),
            decode_cost: Some(Duration::from_millis(120)),
            prefill_cost: Some(Duration::from_millis(100)),
            ..Fake::default()
        });
        let _live = engine.admit(auto(100, 1000)).unwrap().0;
        engine.tick();
        let _s1 = engine.admit(auto(1024, 100)).unwrap().0;
        let _s2 = engine.admit(auto(1024, 100)).unwrap().0;
        let _s3 = engine.admit(auto(1024, 100)).unwrap().0;
        let long = engine.admit(auto(8192, 100)).unwrap().0;
        calls.borrow_mut().clear();

        let mut prefill_steps = 0usize;
        let mut prev_long_prefilled = 0u64;
        while prefill_steps < 3 {
            let before = calls.borrow().len();
            engine.tick();
            if let Some(Call::Cohort(group)) = calls.borrow().get(before).cloned() {
                prefill_steps += 1;
                assert_eq!(group[1], long.slot as usize, "step {prefill_steps}: {group:?}");
                let now_prefilled = engine.lane(long).unwrap().prefilled;
                assert_eq!(
                    now_prefilled,
                    prev_long_prefilled + 1024,
                    "long lane must advance on every concurrent mixed prefill step"
                );
                prev_long_prefilled = now_prefilled;
            }
        }
        assert_eq!(prefill_steps, 3);
    }

    #[test]
    fn dsv41_copy_nonfinite_replays_only_lossy_lanes() {
        for (width, plan) in [
            (1, Plan::C_VERIFY_NAX_SDPA),
            (2, Plan::C_VERIFY_NAX_SDPA),
            (1, Plan::K_INKLING2_ROT4_KV),
            (2, Plan::C_VERIFY_NAX_SDPA | Plan::K_INKLING2_ROT4_KV),
            (1, Plan::EXACT),
        ] {
            let (mut engine, calls) = engine_with(Fake {
                copy_ready: true,
                batch_copy: true,
                nonfinite_copy: true,
                ..Fake::default()
            });
            let lanes: Vec<_> = (0..width).map(|_| {
                let mut lane = spec(100, 4, PrecisionMode::Auto, true, false);
                lane.open.plan = plan;
                engine.admit(lane).unwrap().0
            }).collect();
            engine.tick();
            let events = engine.tick();
            for (slot, lane) in lanes.into_iter().enumerate() {
                assert_eq!(calls.borrow().contains(&Call::ReplayExact(slot)), !plan.is_exact());
                if plan.is_exact() {
                    assert!(events.iter().any(|event| matches!(event, Event::Failed { lane: failed, .. } if *failed == lane)));
                } else {
                    assert_eq!(tokens_of(&events, lane).len(), 1);
                    assert_eq!(engine.device.facts(slot).plan, Plan::EXACT);
                }
            }
        }
    }

    #[test]
    fn inkling2_rot4_kv_preserves_decode_grouping_and_dspark_admission() {
        let rot4 = Plan::K_INKLING2_ROT4_KV;
        let combined = Plan::C_VERIFY_NAX_SDPA | rot4;
        assert!(session_mtp(ModelKind::Inkling2, true, rot4, true));
        assert!(session_mtp(ModelKind::Inkling2, true, combined, true));
        assert!(lane_mtp(ModelKind::Inkling2, true, rot4, true));
        assert!(lane_mtp(ModelKind::Inkling2, true, combined, true));

        for (width, plan) in [(1, rot4), (2, rot4), (4, combined)] {
            let (mut engine, calls) = engine_with(Fake {
                copy_ready: true,
                batch_copy: true,
                ..Fake::default()
            });
            let lanes: Vec<_> = (0..width).map(|_| {
                let mut lane = spec(100, 4, PrecisionMode::Auto, true, false);
                lane.open.plan = plan;
                engine.admit(lane).unwrap().0
            }).collect();
            engine.tick();
            let events = engine.tick();
            for (slot, lane) in lanes.iter().copied().enumerate() {
                assert_eq!(engine.device.facts(slot).plan, plan);
                assert!(!tokens_of(&events, lane).is_empty());
            }
            if width == 1 {
                assert!(calls.borrow().iter().any(|call| matches!(call, Call::Copy(0))));
            } else {
                assert!(calls.borrow().iter().any(|call| matches!(call, Call::CopyBatch(slots) if slots.len() == width)));
            }
        }
    }

    #[test]
    fn copy_batch_error_and_zero_count_fail_all_lanes_in_batch() {
        for (fail_copy_batch, zero_copy_batch) in [(true, false), (false, true)] {
            let fake = Fake {
                copy_ready: true,
                batch_copy: true,
                fail_copy_batch,
                zero_copy_batch,
                ..Fake::default()
            };
            let (mut engine, calls) = engine_with(fake);
            let l0 = engine.admit(spec(100, 6, PrecisionMode::Auto, true, false)).unwrap().0;
            let l1 = engine.admit(spec(100, 6, PrecisionMode::Auto, true, false)).unwrap().0;
            let _ = engine.tick();
            calls.borrow_mut().clear();
            let events = engine.tick();
            assert_eq!(
                *calls.borrow(),
                vec![Call::CopyBatch(vec![(0, 5), (1, 5)]), Call::Close(0), Call::Close(1)]
            );
            assert!(events.iter().any(|e| matches!(e, Event::Failed { lane, .. } if *lane == l0)));
            assert!(events.iter().any(|e| matches!(e, Event::Failed { lane, .. } if *lane == l1)));
        }
    }

    #[test]
    fn media_lru_cache_hits_and_evicts_by_count_and_bytes() {
        let mut cache: MediaLruCache<u32> = MediaLruCache::new(2, 100);
        let k1 = ([1u8; 32], [1, 4, 4]);
        let k2 = ([2u8; 32], [1, 4, 4]);
        let k3 = ([3u8; 32], [1, 4, 4]);
        assert_eq!(cache.get(&k1), None);
        assert_eq!(cache.misses(), 1);
        cache.insert(k1, 10, 40);
        cache.insert(k2, 20, 40);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 80);
        // Touch k1 so k2 becomes least-recently-used.
        assert_eq!(cache.get(&k1), Some(10));
        assert_eq!(cache.hits(), 1);
        // Inserting k3 (40 bytes) exceeds max_entries=2 and max_bytes=100, evicting k2.
        cache.insert(k3, 30, 40);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 80);
        assert_eq!(cache.get(&k2), None);
        assert_eq!(cache.get(&k1), Some(10));
        assert_eq!(cache.get(&k3), Some(30));
    }

    #[test]
    fn media_lane_stays_out_of_prefill_cohort_while_text_lanes_batch() {
        let (mut engine, calls) = engine_with(Fake::default());
        let mut media_spec = spec(200, 1, PrecisionMode::Auto, true, false);
        media_spec.open.media.push(MediaAttachment {
            input: Arc::new(DecodedImageInput {
                width: 32,
                height: 32,
                rgb: Arc::from(vec![0u8; 32 * 32 * 3]),
                sha256: [9u8; 32],
                grid_thw: [1, 2, 2],
                rows: 1,
                is_video: false,
            }),
            offset: 5,
            first_row: 0,
            rows: 1,
        });
        engine.admit(spec(200, 1, PrecisionMode::Auto, true, false)).unwrap();
        engine.admit(media_spec).unwrap();
        engine.admit(spec(200, 1, PrecisionMode::Auto, true, false)).unwrap();
        // Tick 1: lead=0 (text) batches with slot=2 (text) in Cohort([0, 2]), skipping media slot=1.
        let _ = engine.tick();
        // Tick 2: lead=1 (media) runs solo Prefill(1).
        let _ = engine.tick();
        let recorded = calls.borrow();
        assert!(
            recorded.iter().any(|c| matches!(c, Call::Cohort(slots) if slots == &[0, 2])),
            "expected text lanes [0, 2] to cohort together, got {recorded:?}"
        );
        assert!(
            recorded.iter().any(|c| matches!(c, Call::Prefill(1))),
            "expected media lane 1 to prefill solo, got {recorded:?}"
        );
        assert!(
            recorded.iter().all(|c| !matches!(c, Call::Cohort(slots) if slots.contains(&1))),
            "media lane 1 must never join a prefill cohort: {recorded:?}"
        );
    }

    fn dflash2_spec(prompt: usize, limit: u64, mode: PrecisionMode, plan: Plan, greedy: bool) -> LaneSpec {
        let mut lane = spec(prompt, limit, mode, greedy, false);
        lane.open.plan = plan;
        lane.open.dflash2 = true;
        lane
    }

    #[test]
    fn dflash2_single_lane_greedy_lifecycle_and_tail_degradation() {
        let fake = Fake {
            dflash2_verify_commits: Some(3),
            ..Fake::default()
        };
        let (mut engine, calls) = engine_with(fake);
        let lane = engine
            .admit(dflash2_spec(100, 6, PrecisionMode::Exact, Plan::EXACT, true))
            .unwrap()
            .0;
        let mut events = Vec::new();
        // Tick 1: prefill emits 1 seed token (remaining = 5).
        events.extend(engine.tick());
        assert_eq!(tokens_of(&events, lane).len(), 1);
        calls.borrow_mut().clear();

        // Tick 2: proposes then verifies (commits 3 tokens, remaining = 2, next_armed = true).
        events.extend(engine.tick());
        assert_eq!(
            *calls.borrow(),
            vec![Call::DFlash2Propose(0), Call::DFlash2Verify(0, 5)]
        );
        assert_eq!(tokens_of(&events, lane).len(), 4);

        // Tick 3: already armed, skips propose and verifies with max_rows = 2.
        calls.borrow_mut().clear();
        events.extend(engine.tick());
        assert_eq!(*calls.borrow(), vec![Call::DFlash2Verify(0, 2)]);
        assert_eq!(tokens_of(&events, lane).len(), 6);
        assert!(!engine.has_work());

        // Tail degradation when remaining == 1 clears the armed draft and finishes via plain decode.
        let fake2 = Fake {
            dflash2_verify_commits: Some(3),
            ..Fake::default()
        };
        let (mut engine2, calls2) = engine_with(fake2);
        let lane2 = engine2
            .admit(dflash2_spec(100, 5, PrecisionMode::Exact, Plan::EXACT, true))
            .unwrap()
            .0;
        let mut events2 = Vec::new();
        events2.extend(engine2.tick());
        events2.extend(engine2.tick());
        assert_eq!(tokens_of(&events2, lane2).len(), 4);
        calls2.borrow_mut().clear();
        events2.extend(engine2.tick());
        assert_eq!(*calls2.borrow(), vec![Call::Decode(vec![0])]);
        assert!(!engine2.slot(0).dflash2_armed);
        assert_eq!(tokens_of(&events2, lane2).len(), 5);
    }

    #[test]
    fn dflash2_single_lane_mask_and_sampled_bypass_preserve_dflash2() {
        let fake = Fake {
            dflash2_verify_commits: Some(2),
            ..Fake::default()
        };
        let (mut engine, calls) = engine_with(fake);
        let l0 = engine
            .admit(dflash2_spec(100, 12, PrecisionMode::Exact, Plan::EXACT, true))
            .unwrap()
            .0;
        let mut events = Vec::new();
        events.extend(engine.tick());
        events.extend(engine.tick());
        assert!(engine.slot(0).dflash2_armed);

        // Dynamic mask switches the single lane to sampled readout and clears armed state on step.
        calls.borrow_mut().clear();
        let mut mask = TokenMask::empty(64);
        mask.set(42);
        engine.set_mask(l0, Some(Arc::new(mask)));
        events.extend(engine.tick());
        assert_eq!(
            *calls.borrow(),
            vec![Call::SampledBatch(vec![0]), Call::Sampled(0)]
        );
        assert!(!engine.slot(0).dflash2_armed);
        assert_eq!(tokens_of(&events, l0).last(), Some(&42));

        // Clearing the mask cleanly re-proposes and verifies on single-lane greedy.
        calls.borrow_mut().clear();
        engine.set_mask(l0, None);
        events.extend(engine.tick());
        assert_eq!(
            *calls.borrow(),
            vec![Call::DFlash2Propose(0), Call::DFlash2Verify(0, 8)]
        );
        assert!(engine.slot(0).dflash2_armed);

        // A concurrent sampled lane runs independently without pulling the lone greedy DFlash2 lane
        // into decode_sampled_batch or deactivating DFlash2.
        let l1 = engine
            .admit(spec(100, 4, PrecisionMode::Exact, false, false))
            .unwrap()
            .0;
        for _ in 0..8 {
            let tick = engine.tick();
            assert!(
                tick.iter().all(|e| !matches!(e, Event::Failed { .. })),
                "unexpected failure during sampled bypass: {tick:?}"
            );
            events.extend(tick);
            if engine.tokens(l1).is_some_and(|t| t > 100) {
                break;
            }
        }
        assert!(engine.tokens(l1).is_some_and(|t| t > 100));
        calls.borrow_mut().clear();
        let tick = engine.tick();
        assert!(tick.iter().all(|e| !matches!(e, Event::Failed { .. })));
        assert_eq!(
            *calls.borrow(),
            vec![
                Call::SampledBatch(vec![1]),
                Call::Sampled(1),
                Call::DFlash2Verify(0, 4),
            ]
        );
        assert!(engine.device.facts(0).dflash2_ready);
    }

    #[test]
    fn dflash2_multi_lane_batch_deactivates_one_way_and_handles_a_b_to_a_c_mix() {
        let fake = Fake {
            dflash2_verify_commits: Some(2),
            dflash2_guard_nax_width: true,
            ..Fake::default()
        };
        let (mut engine, calls) = engine_with(fake);
        let a = engine
            .admit(dflash2_spec(100, 12, PrecisionMode::Auto, Plan::DFLASH2_NAX_VERIFY, true))
            .unwrap()
            .0;
        let b = engine
            .admit(dflash2_spec(100, 6, PrecisionMode::Auto, Plan::DFLASH2_NAX_VERIFY, true))
            .unwrap()
            .0;
        let mut events = Vec::new();
        // Prefill A and B in one cohort tick.
        events.extend(engine.tick());
        assert!(events.iter().all(|e| !matches!(e, Event::Failed { .. })));

        // W = 2 greedy decode runs batched plain Decode and deactivates DFlash2 one-way on A and B.
        calls.borrow_mut().clear();
        let tick = engine.tick();
        assert!(tick.iter().all(|e| !matches!(e, Event::Failed { .. })));
        events.extend(tick);
        assert!(
            calls.borrow().iter().any(|c| matches!(c, Call::Decode(slots) if {
                let mut sorted = slots.clone();
                sorted.sort_unstable();
                sorted == vec![0, 1]
            })),
            "expected batched plain decode at W = 2, got {:?}",
            calls.borrow()
        );
        assert!(
            calls.borrow().iter().all(|c| !matches!(c, Call::DFlash2Verify(_, _))),
            "must not run DFlash2 verify at W = 2"
        );
        assert!(!engine.device.facts(0).dflash2_ready);
        assert!(!engine.device.facts(1).dflash2_ready);

        // Release B: A remains one-way on plain Decode and never re-proposes DFlash2.
        engine.release(b);
        calls.borrow_mut().clear();
        let tick = engine.tick();
        assert!(tick.iter().all(|e| !matches!(e, Event::Failed { .. })));
        events.extend(tick);
        assert_eq!(*calls.borrow(), vec![Call::Decode(vec![0])]);

        // Admit new active C with DFLASH2_NAX_VERIFY alongside deactivated A (A + C mix).
        let c = engine
            .admit(dflash2_spec(100, 6, PrecisionMode::Auto, Plan::DFLASH2_NAX_VERIFY, true))
            .unwrap()
            .0;
        let mut saw_c_dflash2 = false;
        let mut saw_a_plain = false;
        calls.borrow_mut().clear();
        for _ in 0..32 {
            if !engine.has_work() {
                break;
            }
            let tick = engine.tick();
            assert!(
                tick.iter().all(|e| !matches!(e, Event::Failed { .. })),
                "A + C mix must never fail: {tick:?}"
            );
            events.extend(tick);
            for call in calls.borrow().iter() {
                if matches!(call, Call::DFlash2Verify(1, _)) {
                    saw_c_dflash2 = true;
                }
                if matches!(call, Call::Decode(slots) if slots.contains(&0)) {
                    saw_a_plain = true;
                }
            }
        }
        assert!(!engine.has_work());
        assert!(saw_c_dflash2, "expected active lane C to run DFlash2 verify");
        assert!(saw_a_plain, "expected deactivated lane A to continue plain decode");
        assert_eq!(tokens_of(&events, a).len(), 12);
        assert_eq!(tokens_of(&events, c).len(), 6);
    }

    #[test]
    fn dflash2_native_deactivation_and_nonfinite_rollback_and_failure_isolation() {
        // Native deactivation inside propose falls back to plain decode without verify.
        let fake = Fake {
            dflash2_deactivate_on_propose: true,
            ..Fake::default()
        };
        let (mut engine, calls) = engine_with(fake);
        let lane = engine
            .admit(dflash2_spec(100, 4, PrecisionMode::Exact, Plan::EXACT, true))
            .unwrap()
            .0;
        let mut events = Vec::new();
        events.extend(engine.tick());
        calls.borrow_mut().clear();
        events.extend(engine.tick());
        assert_eq!(*calls.borrow(), vec![Call::DFlash2Propose(0), Call::Decode(vec![0])]);
        assert!(!engine.slot(0).dflash2_armed);
        calls.borrow_mut().clear();
        events.extend(engine.tick());
        assert_eq!(*calls.borrow(), vec![Call::Decode(vec![0])]);
        assert_eq!(tokens_of(&events, lane).len(), 3);

        // Lossy NAX nonfinite downgrades in place to Plan::EXACT, retries full block once,
        // commits all tokens and synchronizes next_armed without calling replay_exact.
        let fake_lossy = Fake {
            dflash2_nonfinite_verify: true,
            dflash2_verify_commits: Some(3),
            dflash2_guard_nax_width: true,
            ..Fake::default()
        };
        let (mut engine_lossy, calls_lossy) = engine_with(fake_lossy);
        let lane_lossy = engine_lossy
            .admit(dflash2_spec(100, 6, PrecisionMode::Auto, Plan::DFLASH2_NAX_VERIFY, true))
            .unwrap()
            .0;
        let _ = engine_lossy.tick();
        calls_lossy.borrow_mut().clear();
        let events_lossy = engine_lossy.tick();
        assert_eq!(
            *calls_lossy.borrow(),
            vec![
                Call::DFlash2Propose(0),
                Call::DFlash2Verify(0, 5),
                Call::DFlash2Verify(0, 5),
            ]
        );
        assert!(!calls_lossy.borrow().contains(&Call::ReplayExact(0)));
        assert_eq!(tokens_of(&events_lossy, lane_lossy).len(), 3);
        assert_eq!(engine_lossy.device.facts(0).plan, Plan::EXACT);
        assert!(engine_lossy.slot(0).dflash2_armed);

        // When the exact full-block retry is still nonfinite, the error returns directly without
        // a second retry or replay_exact call.
        let fake_both_fail = Fake {
            dflash2_nonfinite_verify: true,
            dflash2_exact_retry_fails: true,
            dflash2_guard_nax_width: true,
            ..Fake::default()
        };
        let (mut engine_both_fail, calls_both_fail) = engine_with(fake_both_fail);
        let lane_both_fail = engine_both_fail
            .admit(dflash2_spec(100, 4, PrecisionMode::Auto, Plan::DFLASH2_NAX_VERIFY, true))
            .unwrap()
            .0;
        let _ = engine_both_fail.tick();
        calls_both_fail.borrow_mut().clear();
        let events_both_fail = engine_both_fail.tick();
        assert!(
            events_both_fail
                .iter()
                .any(|e| matches!(e, Event::Failed { lane, .. } if *lane == lane_both_fail))
        );
        assert_eq!(
            *calls_both_fail.borrow(),
            vec![
                Call::DFlash2Propose(0),
                Call::DFlash2Verify(0, 3),
                Call::DFlash2Verify(0, 3),
                Call::Close(0),
            ]
        );

        // Exact nonfinite fails the lane immediately without retry or replay_exact.
        let fake_exact = Fake {
            dflash2_nonfinite_verify: true,
            dflash2_exact_retry_fails: true,
            ..Fake::default()
        };
        let (mut engine_exact, calls_exact) = engine_with(fake_exact);
        let lane_exact = engine_exact
            .admit(dflash2_spec(100, 4, PrecisionMode::Exact, Plan::EXACT, true))
            .unwrap()
            .0;
        let _ = engine_exact.tick();
        calls_exact.borrow_mut().clear();
        let events_exact = engine_exact.tick();
        assert!(events_exact.iter().any(|e| matches!(e, Event::Failed { lane, .. } if *lane == lane_exact)));
        assert_eq!(
            *calls_exact.borrow(),
            vec![
                Call::DFlash2Propose(0),
                Call::DFlash2Verify(0, 3),
                Call::Close(0),
            ]
        );

        // Propose failure closes the lane cleanly.
        let fake_err = Fake {
            fail_dflash2_propose: Some(0),
            ..Fake::default()
        };
        let (mut engine_err, calls_err) = engine_with(fake_err);
        let lane_err = engine_err
            .admit(dflash2_spec(100, 4, PrecisionMode::Exact, Plan::EXACT, true))
            .unwrap()
            .0;
        let _ = engine_err.tick();
        calls_err.borrow_mut().clear();
        let events_err = engine_err.tick();
        assert!(events_err.iter().any(|e| matches!(e, Event::Failed { lane, .. } if *lane == lane_err)));
        assert_eq!(*calls_err.borrow(), vec![Call::DFlash2Propose(0), Call::Close(0)]);

        // Stopped verify step leaves dflash2_armed false so the next step re-proposes.
        let fake_stop = Fake {
            dflash2_verify_commits: Some(2),
            dflash2_verify_stopped: true,
            ..Fake::default()
        };
        let (mut engine_stop, calls_stop) = engine_with(fake_stop);
        let _ = engine_stop
            .admit(dflash2_spec(100, 6, PrecisionMode::Exact, Plan::EXACT, true))
            .unwrap()
            .0;
        let _ = engine_stop.tick();
        calls_stop.borrow_mut().clear();
        let _ = engine_stop.tick();
        assert!(!engine_stop.slot(0).dflash2_armed);
        calls_stop.borrow_mut().clear();
        let _ = engine_stop.tick();
        assert_eq!(
            *calls_stop.borrow(),
            vec![Call::DFlash2Propose(0), Call::DFlash2Verify(0, 3)]
        );
    }

    #[test]
    fn dflash2_nax_verify_preserves_single_lane_plan_when_guard_enabled() {
        let checked = Rc::new(RefCell::new(Vec::new()));
        let fake = Fake {
            dflash2_guard_nax_width: true,
            dflash2_checked_plans: Rc::clone(&checked),
            dflash2_verify_commits: Some(2),
            ..Fake::default()
        };
        let (mut engine, calls) = engine_with(fake);
        let _lane = engine
            .admit(dflash2_spec(100, 6, PrecisionMode::Auto, Plan::DFLASH2_NAX_VERIFY, true))
            .unwrap()
            .0;
        let _ = engine.tick();
        calls.borrow_mut().clear();
        checked.borrow_mut().clear();
        let _ = engine.tick();
        assert_eq!(*checked.borrow(), vec![Plan::DFLASH2_NAX_VERIFY]);
        assert_eq!(
            *calls.borrow(),
            vec![Call::DFlash2Propose(0), Call::DFlash2Verify(0, 5)]
        );
    }

    #[test]
    fn non_dflash2_qwen27_auto_greedy_tail_and_sampled_do_not_misbatch() {
        for mtp in [false, true] {
            let fake = Fake {
                dflash2_guard_nax_width: true,
                dflash2_loaded: false,
                ..Fake::default()
            };
            let (mut engine, calls) = engine_with(fake);
            // Non-DFlash2 Qwen27 Auto uses the same bitmask as DFLASH2_NAX_VERIFY.
            let mut greedy_spec = spec(100, 2, PrecisionMode::Auto, true, mtp);
            greedy_spec.open.plan = Plan::DFLASH2_NAX_VERIFY;
            let greedy = engine.admit(greedy_spec).unwrap().0;

            let mut events = Vec::new();
            // Prefill A (seed token emitted, 1 tail token remaining), then pause A while B prefills.
            let tick = engine.tick();
            assert!(tick.iter().all(|e| !matches!(e, Event::Failed { .. })));
            events.extend(tick);
            engine.set_stalled(greedy, true);

            let sampled = engine
                .admit(spec(100, 4, PrecisionMode::Auto, false, false))
                .unwrap()
                .0;
            let tick = engine.tick();
            assert!(tick.iter().all(|e| !matches!(e, Event::Failed { .. })));
            events.extend(tick);

            engine.set_stalled(greedy, false);
            assert_eq!(engine.ready_decode(), vec![0, 1]);
            calls.borrow_mut().clear();

            for _ in 0..16 {
                if !engine.has_work() {
                    break;
                }
                let tick = engine.tick();
                assert!(
                    tick.iter().all(|e| !matches!(e, Event::Failed { .. })),
                    "non-DFlash2 Qwen27 Auto tail + sampled failed (mtp={mtp}): {tick:?}"
                );
                events.extend(tick);
            }
            assert!(!engine.has_work());
            assert_eq!(tokens_of(&events, greedy).len(), 2);
            assert_eq!(tokens_of(&events, sampled).len(), 4);
            assert!(
                calls.borrow().contains(&Call::Decode(vec![0])),
                "expected plain Decode([0]) for greedy tail (mtp={mtp}): {:?}",
                calls.borrow()
            );
            assert!(
                calls.borrow().contains(&Call::SampledBatch(vec![1])),
                "expected SampledBatch([1]) for sampled lane (mtp={mtp}): {:?}",
                calls.borrow()
            );
            assert!(
                calls.borrow().iter().all(|c| !matches!(c, Call::SampledBatch(slots) if slots.len() > 1)),
                "greedy Qwen27 Auto NAX tail must not batch with sampled lane (mtp={mtp}): {:?}",
                calls.borrow()
            );
        }
    }

    fn byte_grammar_vocab() -> Arc<crate::grammar::Vocabulary> {
        let mut pieces: Vec<Option<Vec<u8>>> = (0u8..=255).map(|b| Some(vec![b])).collect();
        pieces.push(None); // 256 = <think> special
        pieces.push(None); // 257 = </think> special
        pieces.push(None); // 258 = EOS special
        Arc::new(crate::grammar::Vocabulary::new(pieces))
    }

    #[test]
    fn greedy_json_schema_and_think_json_use_constrained_speculative_verify_with_exact_parity() {
        let vocab = byte_grammar_vocab();
        let schema: serde_json::Value = serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        });
        let gspec = crate::grammar::GrammarSpec::Json {
            schema: Some(schema),
            strict: true,
        };
        let cases = [
            crate::grammar::JsonReasoning::None,
            crate::grammar::JsonReasoning::ThinkTags {
                starts_in_reasoning: false,
                open: Some(256),
                close: Some(257),
            },
        ];

        for reasoning in cases {
            let grammar = Arc::new(
                crate::grammar::Grammar::compile_with_reasoning(
                    &gspec,
                    None,
                    vocab.clone(),
                    &[258],
                    reasoning,
                )
                .unwrap(),
            );

            // Reference: plain single-token masked greedy decode (no DFlash2, no MTP).
            let limit = 16;
            let (mut ref_engine, ref_calls) = engine();
            let mut ref_spec = spec(16, limit, PrecisionMode::Exact, false, false);
            ref_spec.readout.spec.temperature = 0.0;
            let ref_lane = ref_engine.admit(ref_spec).unwrap().0;
            ref_engine.set_constraint(ref_lane, Some(Constraint::new(grammar.clone())));
            let mut ref_events = Vec::new();
            for _ in 0..32 {
                if !ref_engine.has_work() {
                    break;
                }
                let tick = ref_engine.tick();
                let hit_eos = tick.iter().any(|e| match e {
                    Event::Started { token, .. } => *token == 258,
                    Event::Tokens { tokens, .. } => tokens.contains(&258),
                    _ => false,
                });
                ref_events.extend(tick);
                if hit_eos {
                    break;
                }
            }
            let ref_tokens = tokens_of(&ref_events, ref_lane);
            assert!(ref_tokens.contains(&258), "expected grammar to reach EOS terminal: {ref_tokens:?}");
            // Verify real JSON Schema output parses as valid JSON matching `{"ok": true}`!
            let json_bytes: Vec<u8> = ref_tokens
                .iter()
                .copied()
                .filter(|&id| id < 256)
                .map(|id| id as u8)
                .collect();
            let parsed: serde_json::Value = serde_json::from_slice(&json_bytes)
                .unwrap_or_else(|e| panic!("invalid JSON {:?}: {e}", String::from_utf8_lossy(&json_bytes)));
            assert_eq!(parsed, serde_json::json!({"ok": true}));
            if matches!(reasoning, crate::grammar::JsonReasoning::ThinkTags { .. }) {
                assert_eq!(ref_tokens[0], 256, "ThinkTags must start with <think>");
                assert_eq!(ref_tokens[1], 257, "ThinkTags must close with </think>");
            }
            assert!(ref_calls.borrow().iter().any(|c| matches!(c, Call::SampledBatch(_))));

            // Speculative DFlash2 greedy constrained decode: must match plain token-for-token.
            let (mut df_engine, df_calls) = engine_with(Fake {
                dflash2_verify_commits: Some(4),
                ..Fake::default()
            });
            let df_lane = df_engine
                .admit(dflash2_spec(16, limit, PrecisionMode::Exact, Plan::EXACT, true))
                .unwrap()
                .0;
            df_engine.set_constraint(df_lane, Some(Constraint::new(grammar.clone())));
            let mut df_events = Vec::new();
            for _ in 0..32 {
                if !df_engine.has_work() {
                    break;
                }
                let tick = df_engine.tick();
                let hit_eos = tick.iter().any(|e| match e {
                    Event::Started { token, .. } => *token == 258,
                    Event::Tokens { tokens, .. } => tokens.contains(&258),
                    _ => false,
                });
                df_events.extend(tick);
                if hit_eos {
                    break;
                }
            }
            let df_tokens = tokens_of(&df_events, df_lane);
            assert_eq!(df_tokens, ref_tokens);
            assert!(df_calls
                .borrow()
                .iter()
                .any(|c| matches!(c, Call::DFlash2VerifyConstrained(0, _))));

            // Speculative MTP greedy constrained decode: must also match plain token-for-token.
            let (mut mtp_engine, mtp_calls) = engine();
            let mut mtp_spec = spec(16, limit, PrecisionMode::Exact, true, true);
            mtp_spec.readout.spec.temperature = 0.0;
            let mtp_lane = mtp_engine.admit(mtp_spec).unwrap().0;
            mtp_engine.set_constraint(mtp_lane, Some(Constraint::new(grammar.clone())));
            let mut mtp_events = Vec::new();
            for _ in 0..32 {
                if !mtp_engine.has_work() {
                    break;
                }
                let tick = mtp_engine.tick();
                let hit_eos = tick.iter().any(|e| match e {
                    Event::Started { token, .. } => *token == 258,
                    Event::Tokens { tokens, .. } => tokens.contains(&258),
                    _ => false,
                });
                mtp_events.extend(tick);
                if hit_eos {
                    break;
                }
            }
            let mtp_tokens = tokens_of(&mtp_events, mtp_lane);
            assert_eq!(mtp_tokens, ref_tokens);
            assert!(mtp_calls
                .borrow()
                .iter()
                .any(|c| matches!(c, Call::VerifyConstrained(0, _))));

            // Non-greedy (temperature > 0) with constraint must keep the plain sampled path.
            let (mut samp_engine, samp_calls) = engine_with(Fake {
                dflash2_verify_commits: Some(4),
                ..Fake::default()
            });
            let mut samp_spec = dflash2_spec(16, 6, PrecisionMode::Exact, Plan::EXACT, true);
            samp_spec.readout.spec.temperature = 0.7;
            let samp_lane = samp_engine.admit(samp_spec).unwrap().0;
            samp_engine.set_constraint(samp_lane, Some(Constraint::new(grammar)));
            for _ in 0..12 {
                if !samp_engine.has_work() {
                    break;
                }
                let _ = samp_engine.tick();
            }
            assert!(samp_calls
                .borrow()
                .iter()
                .all(|c| !matches!(c, Call::DFlash2VerifyConstrained(_, _) | Call::DFlash2Verify(_, _))));
            assert!(samp_calls.borrow().iter().any(|c| matches!(c, Call::SampledBatch(_))));
        }
    }

    #[test]
    fn set_constraint_and_set_mask_isolation_and_negative_temp_guard() {
        let vocab = byte_grammar_vocab();
        let gspec = crate::grammar::GrammarSpec::Json {
            schema: None,
            strict: true,
        };
        let grammar = Arc::new(
            crate::grammar::Grammar::compile_with_reasoning(
                &gspec,
                None,
                vocab,
                &[258],
                crate::grammar::JsonReasoning::None,
            )
            .unwrap(),
        );

        // 1. set_constraint -> set_mask(Some(custom)) clears constraint & dflash2_armed and routes to SampledBatch.
        let (mut eng, calls) = engine_with(Fake {
            dflash2_verify_commits: Some(4),
            ..Fake::default()
        });
        let lane = eng
            .admit(dflash2_spec(16, 12, PrecisionMode::Exact, Plan::EXACT, true))
            .unwrap()
            .0;
        eng.set_constraint(lane, Some(Constraint::new(grammar.clone())));
        let _ = eng.tick(); // prefill -> Started
        let _ = eng.tick(); // DFlash2VerifyConstrained
        assert!(calls.borrow().iter().any(|c| matches!(c, Call::DFlash2VerifyConstrained(0, _))));

        calls.borrow_mut().clear();
        let mut words = vec![0u32; 9];
        words[0] = 1u32 << 5; // allow only token 5
        let custom_mask = Arc::new(TokenMask { words });
        eng.set_mask(lane, Some(custom_mask));
        let evs = eng.tick();
        assert!(calls.borrow().iter().any(|c| matches!(c, Call::SampledBatch(_))));
        assert!(calls.borrow().iter().all(|c| !matches!(c, Call::DFlash2VerifyConstrained(_, _))));
        assert_eq!(tokens_of(&evs, lane), vec![5]);

        // 2. set_mask(None) returns lane to unconstrained greedy DFlash2.
        calls.borrow_mut().clear();
        eng.set_mask(lane, None);
        let _ = eng.tick();
        assert!(calls.borrow().iter().any(|c| matches!(c, Call::DFlash2Verify(0, _))));

        // 3. Negative temperature (-0.1) is never treated as greedy_speculative.
        let (mut neg_eng, neg_calls) = engine_with(Fake {
            dflash2_verify_commits: Some(4),
            ..Fake::default()
        });
        let mut neg_spec = dflash2_spec(16, 4, PrecisionMode::Exact, Plan::EXACT, true);
        neg_spec.readout.spec.temperature = -0.1;
        let neg_lane = neg_eng.admit(neg_spec).unwrap().0;
        neg_eng.set_constraint(neg_lane, Some(Constraint::new(grammar)));
        for _ in 0..8 {
            if !neg_eng.has_work() {
                break;
            }
            let _ = neg_eng.tick();
        }
        assert!(neg_calls
            .borrow()
            .iter()
            .all(|c| !matches!(c, Call::DFlash2VerifyConstrained(_, _) | Call::DFlash2Verify(_, _))));
        assert!(neg_calls.borrow().iter().any(|c| matches!(c, Call::SampledBatch(_))));
    }

    #[test]
    fn constrained_mtp_lossy_replay_preserves_nax_sdpa_under_width_guard() {
        let vocab = byte_grammar_vocab();
        let gspec = crate::grammar::GrammarSpec::Json {
            schema: None,
            strict: true,
        };
        let grammar = Arc::new(
            crate::grammar::Grammar::compile_with_reasoning(
                &gspec,
                None,
                vocab,
                &[258],
                crate::grammar::JsonReasoning::None,
            )
            .unwrap(),
        );
        let zero_step = MtpStep {
            tokens: [0; crate::text::MTP_VERIFY_ROWS],
            count: 0,
            draft: u32::MAX,
        };

        // At width one the combined plan still requires exact masked replay.
        let raw_plan = Plan::C_VERIFY_NAX_QMV | Plan::C_VERIFY_NAX_SDPA;
        let plan_w1 = raw_plan.for_active_decode_width(1, true);
        assert!(!plan_w1.for_decode().is_exact());
        let mut constraint = Constraint::new(grammar.clone());
        let mut replayed = false;
        let settled = settle_constrained_mtp_step(plan_w1, zero_step, &mut constraint, |words| {
            replayed = true;
            let mask = TokenMask { words: words.to_vec() };
            assert!(mask.allows(b'{' as u32));
            Ok(b'{' as u32)
        })
        .unwrap();
        assert!(replayed);
        assert_eq!(settled.count, 1);
        assert_eq!(settled.tokens[0], b'{' as u32);
        assert_eq!(settled.draft, u32::MAX);
        // Constraint must have advanced past '{', so '}' or '"' is now allowed and '{' is not.
        assert!(!constraint.mask().allows(b'{' as u32));
        assert!(constraint.mask().allows(b'}' as u32));

        // Pure C_VERIFY_NAX_QMV with guards_nax_width == true normalizes to EXACT at width 1,
        // so lossy == false and zero_step returns without replay.
        let exact_w1 = Plan::C_VERIFY_NAX_QMV.for_active_decode_width(1, true);
        assert!(exact_w1.for_decode().is_exact());
        let mut constraint = Constraint::new(grammar);
        let mut replayed = false;
        let settled = settle_constrained_mtp_step(exact_w1, zero_step, &mut constraint, |_| {
            replayed = true;
            Ok(b'{' as u32)
        })
        .unwrap();
        assert!(!replayed);
        assert_eq!(settled.count, 0);
    }

    #[test]
    fn suspend_and_resume_lane_preserves_readout_constraint_ragged_and_prefilled_monotonicity() {
        use crate::context_store::ContextStore;
        use crate::session_cache::{BlockChain, CacheScope, Domain, SessionCache};
        use crate::text::{SNAPSHOT_BLOCK, SnapshotRecord};

        struct SuspendFakeDevice {
            scope: CacheScope,
            domain: Domain,
            lanes: BTreeMap<usize, (Vec<u32>, usize, bool, Option<u64>, bool)>,
            suspended_count: usize,
            resumed_count: usize,
        }

        impl Device for SuspendFakeDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                let has_media = !open.media.is_empty();
                self.lanes.insert(slot, (open.prompt, 0, has_media, None, false));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.lanes.remove(&slot);
            }
            fn set_context_limit(&mut self, _slot: usize, _context_len: usize) -> Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, slot: usize) -> Facts {
                let (prompt, cursor, has_media, cohort, _) = &self.lanes[&slot];
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: prompt.len().saturating_sub(*cursor),
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: *cohort,
                    has_media: *has_media,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _readout: &Readout) -> Result<Option<u32>, TextError> {
                let (prompt, cursor, _, _, _) = self.lanes.get_mut(&slot).unwrap();
                *cursor = (*cursor + SNAPSHOT_BLOCK).min(prompt.len());
                Ok((*cursor == prompt.len()).then_some(b'{' as u32))
            }
            fn prefill_cohort(&mut self, _slots: &[usize], _readouts: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
                Vec::new()
            }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(43)).collect()
            }
            fn decode_one(&mut self, _slot: usize, _token: u32, _readout: &Readout) -> Result<u32, TextError> {
                Ok(43)
            }
            fn mtp_draft(&mut self, _slot: usize, _token: u32) -> Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
                Vec::new()
            }
            fn mtp_verify_constrained(
                &mut self, _slot: usize, _token: u32, _draft: u32, _max_rows: usize, _constraint: &mut Constraint,
            ) -> Result<MtpStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn dflash2_verify_constrained(
                &mut self, _slot: usize, _token: u32, _max_rows: usize, _readout: &Readout, _constraint: &mut Constraint,
            ) -> Result<DFlash2Step, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn copy_step(&mut self, _slot: usize, _token: u32, _max_rows: usize) -> Result<CopyStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn capture(&mut self, _slot: usize, _ragged: bool) -> Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.lanes.get(&slot).is_some_and(|(prompt, cursor, has_media, cohort, _)| {
                    !*has_media
                        && cohort.is_none()
                        && *cursor > 0
                        && *cursor < prompt.len()
                        && cursor.is_multiple_of(SNAPSHOT_BLOCK)
                        && self.scope.can_persist_cold_blocks()
                })
            }
            fn suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                deadline: std::time::Instant,
            ) -> Result<Option<SuspendedDeviceState>, TextError> {
                if std::time::Instant::now() >= deadline || !self.can_suspend_slot(slot) {
                    return Ok(None);
                }
                let (prompt, cursor, _, _, _) = self.lanes[&slot].clone();
                let mut chain = BlockChain::default();
                let Some(plan) = self.scope.store_durable_with_chains(
                    &self.domain,
                    Some(&mut chain),
                    None,
                    &prompt,
                    cursor,
                    Duration::from_secs(5),
                    |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block { end: end as usize, bytes: b"kv-block", cells: 0 })
                        }) && sink(SnapshotRecord::Anchor { end: cursor, bytes: b"anchor" })
                    },
                ) else {
                    return Ok(None);
                };
                if !self.scope.verify_durable_plan(&plan) {
                    return Ok(None);
                }
                self.lanes.remove(&slot);
                self.suspended_count += 1;
                Ok(Some(SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: vec![99],
                    mtp: false,
                    dflash2: false,
                    scope: self.scope.clone(),
                    canonical: self.domain.clone(),
                    ragged_domain: self.domain.clone(),
                    anchor_at: None,
                    from_ragged: ragged,
                    live_qsa_paging_disabled: false,
                    qsa_paging: Default::default(),
                }))
            }
            fn resume_slot(
                &mut self,
                slot: usize,
                state: SuspendedDeviceState,
                _context: Option<usize>,
            ) -> Result<Opened, TextError> {
                let restored = state.scope.load(&state.plan).expect("disk snapshot present");
                self.resumed_count += 1;
                self.lanes.insert(slot, (state.prompt, restored.end, false, None, true));
                Ok(Opened {
                    cached_tokens: restored.end,
                    tip: Some(restored.tip.0),
                    ragged: state.from_ragged,
                })
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        let dir = std::env::temp_dir().join(format!(
            "vf-text-engine-suspend-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = Arc::new(SessionCache::new(ContextStore::open(&dir).unwrap()).unwrap());
        let scope = CacheScope::durable(cache);
        let domain = Domain::new([3; 32], b"engine-suspend".to_vec());

        let mut engine = TextEngine::new(Box::new(SuspendFakeDevice {
            scope,
            domain,
            lanes: BTreeMap::new(),
            suspended_count: 0,
            resumed_count: 0,
        }));

        let prompt: Vec<u32> = (0..(SNAPSHOT_BLOCK * 3) as u32).collect();
        let mut spec = SamplingSpec::default();
        spec.temperature = 0.25;
        spec.seed = 777;
        let (lane, _) = engine
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt,
                    context: Some(2048),
                    stop_ids: vec![99],
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false,
                    dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: Default::default(),
                },
                readout: Readout { spec: spec.clone(), mask: None },
                limit: 4,
            })
            .unwrap();

        let vocab = byte_grammar_vocab();
        let gspec = crate::grammar::GrammarSpec::Json {
            schema: None,
            strict: true,
        };
        let grammar = Arc::new(
            crate::grammar::Grammar::compile_with_reasoning(
                &gspec,
                None,
                vocab,
                &[258],
                crate::grammar::JsonReasoning::None,
            )
            .unwrap(),
        );
        engine.set_constraint(lane, Some(Constraint::new(grammar)));
        engine.lane_mut(lane).unwrap().ragged = true;

        // Advance one 256-token prefill chunk.
        let events = engine.tick();
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Prefilled { lane: id, completed, .. } if *id == lane && *completed == SNAPSHOT_BLOCK as u64
        )));

        // Candidate list reports the paused prefill lane.
        let cands = engine.suspend_candidates(None, SNAPSHOT_BLOCK as u64);
        assert_eq!(cands, vec![(lane, SNAPSHOT_BLOCK as u64)]);
        assert!(engine.suspend_candidates(Some(lane), SNAPSHOT_BLOCK as u64).is_empty());

        let suspended = engine
            .suspend_lane(lane, std::time::Instant::now() + SUSPEND_DURABLE_TIMEOUT)
            .unwrap()
            .expect("lane must spill");
        assert_eq!(engine.active_lane_count(), 0);
        assert_eq!(suspended.readout.spec.temperature, 0.25);
        assert_eq!(suspended.readout.spec.seed, 777);
        assert!(suspended.constraint.is_some());
        assert!(suspended.ragged);
        assert_eq!(suspended.prefilled, SNAPSHOT_BLOCK as u64);

        let (resumed_lane, opened) = engine.resume_lane(suspended, Some(2048)).unwrap();
        assert_eq!(opened.cached_tokens, SNAPSHOT_BLOCK);
        assert!(opened.ragged);
        let restored_lane = engine.lane(resumed_lane).unwrap();
        assert_eq!(restored_lane.readout.spec.temperature, 0.25);
        assert_eq!(restored_lane.readout.spec.seed, 777);
        assert!(restored_lane.constraint.is_some());
        assert!(restored_lane.ragged);
        assert_eq!(restored_lane.prefilled, SNAPSHOT_BLOCK as u64);

        // Next prefill chunk must report monotonic progress past SNAPSHOT_BLOCK (512).
        let events = engine.tick();
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Prefilled { lane: id, completed, .. }
                if *id == resumed_lane && *completed == (SNAPSHOT_BLOCK * 2) as u64
        )));

        // Finish prefill and enter Decode: Decode lanes must never be suspend candidates.
        let events = engine.tick();
        assert!(events.iter().any(|ev| matches!(ev, Event::Started { lane: id, .. } if *id == resumed_lane)));
        assert!(engine.suspend_candidates(None, 0).is_empty());
        assert!(
            engine
                .suspend_lane(resumed_lane, std::time::Instant::now() + SUSPEND_DURABLE_TIMEOUT)
                .unwrap()
                .is_none()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn suspend_resume_preserves_live_qsa_paging_disabled_and_snapshot_restarted_once() {
        use crate::context_store::ContextStore;
        use crate::session_cache::{BlockChain, CacheScope, Domain, SessionCache};
        use crate::text::{SNAPSHOT_BLOCK, SnapshotRecord};

        let dir = std::env::temp_dir().join(format!(
            "vf-text-engine-suspend-paging-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ContextStore::open(&dir).unwrap();
        let cache = Arc::new(SessionCache::new(store).unwrap());
        let scope = CacheScope::durable(cache);
        let domain = Domain::new([29; 32], b"paging-suspend-test".to_vec());

        struct PagingStateDevice {
            scope: CacheScope,
            domain: Domain,
            lanes: BTreeMap<usize, (Vec<u32>, usize, bool)>,
            corrupt_next_resume: bool,
            last_resumed_paging_disabled: Option<bool>,
        }

        impl Device for PagingStateDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                self.lanes.insert(slot, (open.prompt, 0, false));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.lanes.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, slot: usize) -> Facts {
                let (prompt, cursor, _) = &self.lanes[&slot];
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: prompt.len().saturating_sub(*cursor),
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> Result<Option<u32>, TextError> {
                let (prompt, cursor, _) = self.lanes.get_mut(&slot).unwrap();
                *cursor = (*cursor + SNAPSHOT_BLOCK).min(prompt.len());
                Ok((*cursor >= prompt.len()).then_some(77))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
                Vec::new()
            }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(78)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> Result<u32, TextError> {
                Ok(78)
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
                Vec::new()
            }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint) -> Result<MtpStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint) -> Result<DFlash2Step, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn dflash2_propose(&mut self, _: usize, _: u32, _: &Readout) -> Result<bool, TextError> { Ok(false) }
            fn dflash2_verify(&mut self, _: usize, _: u32, _: usize, _: &Readout) -> Result<DFlash2Step, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.lanes.get(&slot).is_some_and(|(p, c, _)| *c > 0 && *c < p.len())
            }
            fn suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                deadline: std::time::Instant,
            ) -> Result<Option<SuspendedDeviceState>, TextError> {
                let (prompt, cursor, paging_disabled) = self.lanes[&slot].clone();
                let mut chain = BlockChain::default();
                let Some(plan) = self.scope.store_durable_with_chains_before(
                    &self.domain,
                    Some(&mut chain),
                    None,
                    &prompt,
                    cursor,
                    deadline,
                    |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block {
                                end: end as usize,
                                bytes: &[end as u8; 16],
                                cells: 0,
                            })
                        }) && sink(SnapshotRecord::Anchor {
                            end: cursor,
                            bytes: b"anchor",
                        })
                    },
                ) else {
                    return Ok(None);
                };
                self.close(slot);
                Ok(Some(SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope: self.scope.clone(),
                    canonical: self.domain.clone(),
                    ragged_domain: self.domain.clone(),
                    anchor_at: None,
                    from_ragged: ragged,
                    live_qsa_paging_disabled: paging_disabled,
                    qsa_paging: Default::default(),
                }))
            }
            fn resume_slot(
                &mut self,
                slot: usize,
                state: SuspendedDeviceState,
                _: Option<usize>,
            ) -> Result<Opened, TextError> {
                self.last_resumed_paging_disabled = Some(state.live_qsa_paging_disabled);
                if self.corrupt_next_resume {
                    self.corrupt_next_resume = false;
                    if state.live_qsa_paging_disabled {
                        return Err(TextError::other(
                            "repeated snapshot fault after disabling live QSA paging".into(),
                        ));
                    }
                    self.lanes.insert(slot, (state.prompt, 0, true));
                    return Ok(Opened::default());
                }
                let restored = state.scope.load(&state.plan).unwrap();
                self.lanes.insert(slot, (state.prompt, restored.end, state.live_qsa_paging_disabled));
                Ok(Opened {
                    cached_tokens: restored.end,
                    tip: Some(restored.tip.0),
                    ragged: state.from_ragged,
                })
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        let dev = PagingStateDevice {
            scope,
            domain,
            lanes: BTreeMap::new(),
            corrupt_next_resume: true,
            last_resumed_paging_disabled: None,
        };
        let mut engine = TextEngine::new(Box::new(dev));
        let prompt: Vec<u32> = (0..(SNAPSHOT_BLOCK * 3) as u32).collect();
        let (lane, _) = engine
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt,
                    context: Some(2048),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false,
                    dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: Default::default(),
                },
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                limit: 2,
            })
            .unwrap();

        let _ = engine.tick();
        let suspended1 = engine
            .suspend_lane(lane, std::time::Instant::now() + SUSPEND_DURABLE_TIMEOUT)
            .unwrap()
            .expect("first suspend");
        assert!(!suspended1.snapshot_restarted);
        assert!(!suspended1.device.live_qsa_paging_disabled);

        // First bad-disk resume falls back cleanly from zero and latches both flags.
        let (lane2, opened2) = engine.resume_lane(suspended1, Some(2048)).unwrap();
        assert_eq!(opened2.cached_tokens, 0);
        assert!(engine.lane(lane2).unwrap().snapshot_restarted);

        // Advance one chunk and suspend again: both flags must round-trip.
        let _ = engine.tick();
        let suspended2 = engine
            .suspend_lane(lane2, std::time::Instant::now() + SUSPEND_DURABLE_TIMEOUT)
            .unwrap()
            .expect("second suspend");
        assert!(suspended2.snapshot_restarted);
        assert!(suspended2.device.live_qsa_paging_disabled);

        // Intact resume preserves both latched flags.
        let (lane3, opened3) = engine.resume_lane(suspended2, Some(2048)).unwrap();
        assert_eq!(opened3.cached_tokens, SNAPSHOT_BLOCK);
        assert!(engine.lane(lane3).unwrap().snapshot_restarted);

        // A second bad-disk fallback after already restarting once must fail.
        let mut suspended3 = engine
            .suspend_lane(lane3, std::time::Instant::now() + SUSPEND_DURABLE_TIMEOUT)
            .unwrap()
            .expect("third suspend");
        suspended3.device.live_qsa_paging_disabled = false;
        let _ = std::fs::remove_dir_all(&dir);
        struct AlwaysMissDevice;
        impl Device for AlwaysMissDevice {
            fn open(&mut self, _: usize, _: SessionOpen) -> Result<Opened, TextError> { Ok(Opened::default()) }
            fn close(&mut self, _: usize) {}
            fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> { Ok(()) }
            fn facts(&self, _: usize) -> Facts {
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: 0,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, _: usize, _: &Readout) -> Result<Option<u32>, TextError> { Ok(None) }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint) -> Result<MtpStep, TextError> { Err(TextError::other("unused".into())) }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint) -> Result<DFlash2Step, TextError> { Err(TextError::other("unused".into())) }
            fn dflash2_propose(&mut self, _: usize, _: u32, _: &Readout) -> Result<bool, TextError> { Ok(false) }
            fn dflash2_verify(&mut self, _: usize, _: u32, _: usize, _: &Readout) -> Result<DFlash2Step, TextError> { Err(TextError::other("unused".into())) }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> { Err(TextError::other("unused".into())) }
            fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn resume_slot(&mut self, _: usize, _: SuspendedDeviceState, _: Option<usize>) -> Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }
        let mut miss_engine = TextEngine::new(Box::new(AlwaysMissDevice));
        assert!(
            miss_engine.resume_lane(suspended3, Some(2048)).is_err(),
            "second restart from zero must be rejected when snapshot_restarted is already true"
        );
    }

    #[test]
    fn required_qsa_paging_defers_snapshot_fault_and_preserves_policy_across_suspend_resume() {
        use crate::context_store::ContextStore;
        use crate::session_cache::{CacheScope, Domain, SessionCache};
        use crate::text::{SNAPSHOT_BLOCK, SnapshotRecord};
        use std::collections::BTreeMap;

        let dir = std::env::temp_dir().join(format!(
            "vf-qsa-required-engine-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ContextStore::open(&dir).unwrap();
        let cache = Arc::new(SessionCache::new(store).unwrap());
        let scope = CacheScope::durable(cache);
        let domain = Domain::new([37; 32], b"qsa-required-policy-test".to_vec());

        struct RequiredPagingDevice {
            scope: CacheScope,
            domain: Domain,
            lanes: BTreeMap<usize, (Vec<u32>, usize, QsaPagingPolicy)>,
            seen_open_policy: Option<QsaPagingPolicy>,
            seen_resume_policy: Option<QsaPagingPolicy>,
            fault_next_prefill: bool,
            restart_calls: usize,
        }

        impl Device for RequiredPagingDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                self.seen_open_policy = Some(open.qsa_paging);
                self.lanes.insert(slot, (open.prompt, 0, open.qsa_paging));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.lanes.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, slot: usize) -> Facts {
                let (prompt, cursor, _) = &self.lanes[&slot];
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: prompt.len().saturating_sub(*cursor),
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> Result<Option<u32>, TextError> {
                if self.fault_next_prefill {
                    self.fault_next_prefill = false;
                    return Err(TextError::snapshot_fault("cold block missing".into()));
                }
                let (prompt, cursor, _) = self.lanes.get_mut(&slot).unwrap();
                *cursor = (*cursor + SNAPSHOT_BLOCK).min(prompt.len());
                Ok((*cursor >= prompt.len()).then_some(99))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
                Vec::new()
            }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(100)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> Result<u32, TextError> {
                Ok(100)
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
                Vec::new()
            }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint) -> Result<MtpStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint) -> Result<DFlash2Step, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn dflash2_propose(&mut self, _: usize, _: u32, _: &Readout) -> Result<bool, TextError> { Ok(false) }
            fn dflash2_verify(&mut self, _: usize, _: u32, _: usize, _: &Readout) -> Result<DFlash2Step, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> {
                self.restart_calls += 1;
                let (_, cursor, policy) = self.lanes.get_mut(&slot).unwrap();
                *cursor = 0;
                *policy = QsaPagingPolicy::Auto;
                Ok(())
            }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.lanes.get(&slot).is_some_and(|(p, c, _)| *c > 0 && *c < p.len())
            }
            fn suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                deadline: std::time::Instant,
            ) -> Result<Option<SuspendedDeviceState>, TextError> {
                let (prompt, cursor, policy) = self.lanes.remove(&slot).unwrap();
                let mut chain = crate::session_cache::BlockChain::default();
                let Some(plan) = self.scope.store_durable_with_chains_before(
                    &self.domain,
                    Some(&mut chain),
                    None,
                    &prompt,
                    cursor,
                    deadline,
                    |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block {
                                end: end as usize,
                                bytes: &[7; 16],
                                cells: 0,
                            })
                        }) && sink(SnapshotRecord::Anchor {
                            end: cursor,
                            bytes: &[8; 16],
                        })
                    },
                ) else {
                    return Ok(None);
                };
                Ok(Some(SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope: self.scope.clone(),
                    canonical: self.domain.clone(),
                    ragged_domain: self.domain.clone(),
                    anchor_at: None,
                    from_ragged: ragged,
                    live_qsa_paging_disabled: false,
                    qsa_paging: policy,
                }))
            }
            fn resume_slot(
                &mut self,
                slot: usize,
                state: SuspendedDeviceState,
                _: Option<usize>,
            ) -> Result<Opened, TextError> {
                self.seen_resume_policy = Some(state.qsa_paging);
                let restored = state.scope.load(&state.plan).unwrap();
                self.lanes.insert(slot, (state.prompt, restored.end, state.qsa_paging));
                Ok(Opened {
                    cached_tokens: restored.end,
                    tip: Some(restored.tip.0),
                    ragged: state.from_ragged,
                })
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        let policy = QsaPagingPolicy::Required { pages: 704 };
        let dev = RequiredPagingDevice {
            scope,
            domain,
            lanes: BTreeMap::new(),
            seen_open_policy: None,
            seen_resume_policy: None,
            fault_next_prefill: false,
            restart_calls: 0,
        };
        let mut engine = TextEngine::new(Box::new(dev));
        let prompt: Vec<u32> = (0..(SNAPSHOT_BLOCK * 3) as u32).collect();
        let (lane, _) = engine
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt,
                    context: Some(2048),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false,
                    dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: policy,
                },
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                limit: 2,
            })
            .unwrap();
        assert!(engine.lane(lane).unwrap().qsa_paging_required);

        // Prefill one boundary, suspend, and resume: policy and qsa_paging_required must survive.
        let _ = engine.tick();
        let suspended = engine
            .suspend_lane(lane, std::time::Instant::now() + SUSPEND_DURABLE_TIMEOUT)
            .unwrap()
            .expect("suspend at boundary");
        assert_eq!(suspended.device.qsa_paging, policy);
        let (resumed, opened) = engine.resume_lane(suspended, Some(2048)).unwrap();
        assert_eq!(opened.cached_tokens, SNAPSHOT_BLOCK);
        assert!(engine.lane(resumed).unwrap().qsa_paging_required);

        // Now inject a SnapshotFault: engine must emit RestartRequiresMonolithic and NOT restart yet.
        // We access the fault trigger via a fresh engine with the same device setup.
        let _ = std::fs::remove_dir_all(&dir);

        let dir2 = std::env::temp_dir().join(format!(
            "vf-qsa-required-fault-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store2 = ContextStore::open(&dir2).unwrap();
        let cache2 = Arc::new(SessionCache::new(store2).unwrap());
        let scope2 = CacheScope::durable(cache2);
        let domain2 = Domain::new([38; 32], b"qsa-required-fault-test".to_vec());
        let restart_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        struct FaultingRequiredDevice {
            lanes: BTreeMap<usize, (Vec<u32>, usize)>,
            fault_once: bool,
            restart_calls: Arc<std::sync::atomic::AtomicUsize>,
            _scope: CacheScope,
            _domain: Domain,
        }
        impl Device for FaultingRequiredDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                assert_eq!(open.qsa_paging, QsaPagingPolicy::Required { pages: 704 });
                self.lanes.insert(slot, (open.prompt, 0));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) { self.lanes.remove(&slot); }
            fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let (prompt, cursor) = &self.lanes[&slot];
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: prompt.len().saturating_sub(*cursor),
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> Result<Option<u32>, TextError> {
                if self.fault_once {
                    self.fault_once = false;
                    return Err(TextError::snapshot_fault("injected cold fault".into()));
                }
                let (prompt, cursor) = self.lanes.get_mut(&slot).unwrap();
                *cursor = prompt.len();
                Ok(Some(55))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(56)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> Result<u32, TextError> { Ok(56) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint) -> Result<MtpStep, TextError> { Err(TextError::other("unused".into())) }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint) -> Result<DFlash2Step, TextError> { Err(TextError::other("unused".into())) }
            fn dflash2_propose(&mut self, _: usize, _: u32, _: &Readout) -> Result<bool, TextError> { Ok(false) }
            fn dflash2_verify(&mut self, _: usize, _: u32, _: usize, _: &Readout) -> Result<DFlash2Step, TextError> { Err(TextError::other("unused".into())) }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> { Err(TextError::other("unused".into())) }
            fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> {
                self.restart_calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                self.lanes.get_mut(&slot).unwrap().1 = 0;
                Ok(())
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        let mut engine2 = TextEngine::new(Box::new(FaultingRequiredDevice {
            lanes: BTreeMap::new(),
            fault_once: true,
            restart_calls: Arc::clone(&restart_calls),
            _scope: scope2,
            _domain: domain2,
        }));
        let (l2, _) = engine2
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt: vec![1; SNAPSHOT_BLOCK],
                    context: Some(1024),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false,
                    dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: policy,
                },
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                limit: 1,
            })
            .unwrap();

        let ev = engine2.tick();
        assert!(matches!(ev.as_slice(), [Event::RestartRequiresMonolithic { lane }] if *lane == l2));
        assert_eq!(restart_calls.load(std::sync::atomic::Ordering::Acquire), 0);
        // Subsequent ticks must skip the pending lane without calling restart_snapshot_prefill.
        assert!(!engine2.has_work());
        assert!(engine2.tick().is_empty());
        assert_eq!(restart_calls.load(std::sync::atomic::Ordering::Acquire), 0);

        // Once the host tops up and calls complete_monolithic_restart, device restart runs once and prefill finishes.
        engine2.complete_monolithic_restart(l2).unwrap();
        assert_eq!(restart_calls.load(std::sync::atomic::Ordering::Acquire), 1);
        assert!(engine2.has_work());
        let ev2 = engine2.tick();
        assert!(ev2.iter().any(|e| matches!(e, Event::Started { lane, token: 55 } if *lane == l2)));
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn capture_promotion_fault_and_disabled_qsa_policy_behave_deterministically() {
        use crate::text::SNAPSHOT_BLOCK;
        use std::collections::BTreeMap;

        struct CaptureFaultAndPolicyDevice {
            lanes: BTreeMap<usize, (Vec<u32>, usize, bool)>,
            seen_policies: Vec<QsaPagingPolicy>,
            restart_calls: usize,
        }

        impl Device for CaptureFaultAndPolicyDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                self.seen_policies.push(open.qsa_paging);
                // Required lane starts with capture_due = true to simulate boundary cold promotion fault.
                let capture_due = matches!(open.qsa_paging, QsaPagingPolicy::Required { .. });
                self.lanes.insert(slot, (open.prompt, 0, capture_due));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) { self.lanes.remove(&slot); }
            fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let (prompt, cursor, capture_due) = &self.lanes[&slot];
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: prompt.len().saturating_sub(*cursor),
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: *capture_due,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> Result<Option<u32>, TextError> {
                let (prompt, cursor, _) = self.lanes.get_mut(&slot).unwrap();
                *cursor = prompt.len();
                Ok(Some(61))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(62)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> Result<u32, TextError> { Ok(62) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint) -> Result<MtpStep, TextError> { Err(TextError::other("unused".into())) }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint) -> Result<DFlash2Step, TextError> { Err(TextError::other("unused".into())) }
            fn dflash2_propose(&mut self, _: usize, _: u32, _: &Readout) -> Result<bool, TextError> { Ok(false) }
            fn dflash2_verify(&mut self, _: usize, _: u32, _: usize, _: &Readout) -> Result<DFlash2Step, TextError> { Err(TextError::other("unused".into())) }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> { Err(TextError::other("unused".into())) }
            fn capture(&mut self, slot: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> {
                self.lanes.get_mut(&slot).unwrap().2 = false;
                Err(TextError::snapshot_fault("live QSA cold promotion failed".into()))
            }
            fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> {
                self.restart_calls += 1;
                let entry = self.lanes.get_mut(&slot).unwrap();
                entry.1 = 0;
                entry.2 = false;
                Ok(())
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        let mut engine = TextEngine::new(Box::new(CaptureFaultAndPolicyDevice {
            lanes: BTreeMap::new(),
            seen_policies: Vec::new(),
            restart_calls: 0,
        }));

        // 1. Required lane failing cold promotion during capture must emit RestartRequiresMonolithic
        //    and freeze rather than continuing prefill silently.
        let (req_lane, _) = engine
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt: vec![1; SNAPSHOT_BLOCK],
                    context: Some(1024),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false,
                    dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: QsaPagingPolicy::Required { pages: 1153 },
                },
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                limit: 1,
            })
            .unwrap();
        let ev = engine.tick();
        assert!(matches!(ev.as_slice(), [Event::RestartRequiresMonolithic { lane }] if *lane == req_lane));
        assert!(!engine.has_work());
        assert!(engine.tick().is_empty());
        engine.complete_monolithic_restart(req_lane).unwrap();
        let ev2 = engine.tick();
        assert!(ev2.iter().any(|e| matches!(e, Event::Started { lane, token: 61 } if *lane == req_lane)));
        engine.release(req_lane);

        // 2. Disabled lane never sets qsa_paging_required and runs monolithic directly.
        let (dis_lane, _) = engine
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt: vec![2; SNAPSHOT_BLOCK],
                    context: Some(1024),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false,
                    dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: QsaPagingPolicy::Disabled,
                },
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                limit: 1,
            })
            .unwrap();
        assert!(!engine.lane(dis_lane).unwrap().qsa_paging_required);
        let ev3 = engine.tick();
        assert!(ev3.iter().any(|e| matches!(e, Event::Started { lane, token: 61 } if *lane == dis_lane)));
    }

    #[test]
    fn unaligned_cohort_to_single_lane_prefill_triggers_monolithic_restart_before_pool_overflow() {
        use crate::text::SNAPSHOT_BLOCK;
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Simulates cohort step advancing cursor to 64 (64 mod 256), then sibling cancels and
        // single-lane prefill advances +4096 per step so every intermediate cursor stays 64 mod 256
        // and capture_due is never true. The pre-append pool guard must trigger SnapshotFault /
        // RestartRequiresMonolithic before any chunk append can exceed pool_pages.
        struct UnalignedPrefillDevice {
            lanes: BTreeMap<usize, (Vec<u32>, usize, QsaPagingPolicy)>,
            capture_calls: Arc<AtomicUsize>,
            max_cursor_before_restart: Arc<AtomicUsize>,
            restart_calls: Arc<AtomicUsize>,
        }

        impl Device for UnalignedPrefillDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                self.lanes.insert(slot, (open.prompt, 0, open.qsa_paging));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) { self.lanes.remove(&slot); }
            fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let (prompt, cursor, _) = &self.lanes[&slot];
                let capture_due = *cursor > 0 && cursor.is_multiple_of(SNAPSHOT_BLOCK);
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 65_536,
                    prefill_remaining: prompt.len().saturating_sub(*cursor),
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> Result<Option<u32>, TextError> {
                let (prompt, cursor, policy) = self.lanes.get_mut(&slot).unwrap();
                let step_rows = if *cursor == 0 {
                    64
                } else {
                    4096.min(prompt.len().saturating_sub(*cursor))
                };
                if let QsaPagingPolicy::Required { pages } = *policy
                    && !crate::text::qsa_required_pool_fits(*cursor, 0, step_rows, pages)
                {
                    return Err(TextError::snapshot_fault(
                        "live QSA paging dirty backlog exceeds bound pool".into(),
                    ));
                }
                *cursor += step_rows;
                if self.restart_calls.load(Ordering::Acquire) == 0 {
                    self.max_cursor_before_restart.fetch_max(*cursor, Ordering::AcqRel);
                }
                Ok((*cursor >= prompt.len()).then_some(88))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(89)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> Result<u32, TextError> { Ok(89) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint) -> Result<MtpStep, TextError> { Err(TextError::other("unused".into())) }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint) -> Result<DFlash2Step, TextError> { Err(TextError::other("unused".into())) }
            fn dflash2_propose(&mut self, _: usize, _: u32, _: &Readout) -> Result<bool, TextError> { Ok(false) }
            fn dflash2_verify(&mut self, _: usize, _: u32, _: usize, _: &Readout) -> Result<DFlash2Step, TextError> { Err(TextError::other("unused".into())) }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> { Err(TextError::other("unused".into())) }
            fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> {
                self.capture_calls.fetch_add(1, Ordering::AcqRel);
                Ok(None)
            }
            fn restart_snapshot_prefill(&mut self, slot: usize) -> Result<(), TextError> {
                self.restart_calls.fetch_add(1, Ordering::AcqRel);
                let entry = self.lanes.get_mut(&slot).unwrap();
                entry.1 = 0;
                entry.2 = QsaPagingPolicy::Disabled;
                Ok(())
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        let capture_calls = Arc::new(AtomicUsize::new(0));
        let max_cursor_before_restart = Arc::new(AtomicUsize::new(0));
        let restart_calls = Arc::new(AtomicUsize::new(0));
        let pool_pages = 1025 + 128 + 256; // 1409 pages: fits 64 + 2*4096 = 8256 rows, rejects 3rd 4096 chunk
        let mut engine = TextEngine::new(Box::new(UnalignedPrefillDevice {
            lanes: BTreeMap::new(),
            capture_calls: Arc::clone(&capture_calls),
            max_cursor_before_restart: Arc::clone(&max_cursor_before_restart),
            restart_calls: Arc::clone(&restart_calls),
        }));
        let (lane, _) = engine
            .admit(LaneSpec {
                open: SessionOpen {
                    prompt: vec![7; 40_960],
                    context: Some(65_536),
                    stop_ids: Vec::new(),
                    mode: PrecisionMode::Exact,
                    plan: Plan::EXACT,
                    mtp: false,
                    dflash2: false,
                    snapshots: None,
                    media: Vec::new(),
                    qsa_paging: QsaPagingPolicy::Required { pages: pool_pages },
                },
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                limit: 1,
            })
            .unwrap();

        let mut saw_restart_required = false;
        for _ in 0..8 {
            let events = engine.tick();
            if events
                .iter()
                .any(|e| matches!(e, Event::RestartRequiresMonolithic { lane: id } if *id == lane))
            {
                saw_restart_required = true;
                break;
            }
        }
        assert!(saw_restart_required, "must emit RestartRequiresMonolithic before pool overflow");
        assert_eq!(
            capture_calls.load(Ordering::Acquire),
            0,
            "64 mod 256 cursor skips all capture boundaries"
        );
        assert_eq!(restart_calls.load(Ordering::Acquire), 0);
        // Must stop before appending the overflowing chunk (8256 = 64 + 2*4096; never reaches 12352 or 36928).
        assert_eq!(max_cursor_before_restart.load(Ordering::Acquire), 64 + 4096 * 2);
        assert!(!engine.has_work());
    }

    #[test]
    fn glm53_sampled_mtp_plan_stays_exact() {
        let auto_plan = try_lane_plan(ModelKind::Glm53, PrecisionMode::Auto, 4096, 4).unwrap();
        assert!(auto_plan.for_sampled_decode().for_decode().is_exact());
        assert!(auto_plan.for_sampled_decode().allows_mtp(ModelKind::Glm53));
        let exact_plan = try_lane_plan(ModelKind::Glm53, PrecisionMode::Exact, 4096, 4).unwrap();
        assert!(exact_plan.for_sampled_decode().for_decode().is_exact());
    }

    #[test]
    fn sampled_mtp_scheduling_and_fallback_guards() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;

        struct SampledMtpFake {
            modes: std::collections::BTreeMap<usize, PrecisionMode>,
            plain_plans: std::collections::BTreeMap<usize, Plan>,
            draft_calls: Arc<AtomicUsize>,
            verify_calls: Arc<AtomicUsize>,
            decode_sampled_calls: Arc<AtomicUsize>,
            fail_first_verify: Arc<AtomicBool>,
        }

        impl Device for SampledMtpFake {
            fn decode_width(&self) -> usize { 4 }
            fn defers_prefill(&self) -> bool { false }
            fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> { Ok(()) }
            fn allows_mtp(&self, plan: Plan) -> bool { plan.is_exact() }
            fn supports_sampled_mtp(&self) -> bool { true }
            fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                self.modes.insert(slot, open.mode);
                self.plain_plans.insert(slot, open.plan);
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.modes.remove(&slot);
                self.plain_plans.remove(&slot);
            }
            fn facts(&self, slot: usize) -> Facts {
                let mode = self.modes.get(&slot).copied().unwrap_or(PrecisionMode::Exact);
                let plain_plan = self.plain_plans.get(&slot).copied().unwrap_or(Plan::EXACT);
                Facts {
                    plan: plain_plan,
                    plain_plan,
                    guard_nax_width: false,
                    mode,
                    context_left: 64,
                    prefill_remaining: 0,
                    mtp_ready: true,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn prefill(&mut self, _: usize, _: &Readout) -> Result<Option<u32>, TextError> {
                Ok(Some(10))
            }
            fn prefill_cohort(&mut self, slots: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
                slots
                    .iter()
                    .map(|_| Ok(CohortPrefill { chunks: Vec::new(), seed: Some(10) }))
                    .collect()
            }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                lanes.iter().map(|&(_, tok)| Ok(tok + 1)).collect()
            }
            fn decode_one(&mut self, _: usize, tok: u32, _: &Readout) -> Result<u32, TextError> {
                self.decode_sampled_calls.fetch_add(1, Ordering::AcqRel);
                Ok(tok + 1)
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> Result<u32, TextError> {
                panic!("greedy mtp_draft must not run for sampled lanes")
            }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
                panic!("greedy mtp_verify must not run for sampled lanes")
            }
            fn mtp_verify_constrained(
                &mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint,
            ) -> Result<MtpStep, TextError> {
                panic!("greedy mtp_verify_constrained must not run for sampled lanes")
            }
            fn mtp_draft_sampled(&mut self, _: usize, tok: u32, _: &Readout) -> Result<u32, TextError> {
                self.draft_calls.fetch_add(1, Ordering::AcqRel);
                Ok(tok + 1)
            }
            fn mtp_verify_sampled(
                &mut self, _: usize, tok: u32, draft: u32, _: usize, _: &Readout, _: Option<&mut Constraint>,
            ) -> Result<MtpStep, TextError> {
                self.verify_calls.fetch_add(1, Ordering::AcqRel);
                if self.fail_first_verify.swap(false, Ordering::AcqRel) {
                    return Ok(MtpStep { tokens: [0; MTP_VERIFY_ROWS], count: 0, draft: u32::MAX });
                }
                let mut tokens = [0; MTP_VERIFY_ROWS];
                tokens[0] = draft;
                tokens[1] = draft + 1;
                let _ = tok;
                Ok(MtpStep { tokens, count: 2, draft: draft + 2 })
            }
            fn dflash2_verify_constrained(
                &mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint,
            ) -> Result<DFlash2Step, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        let sampled_spec = SamplingSpec {
            temperature: 0.7,
            top_p: 0.95,
            top_k: Some(40),
            seed: 7,
            presence_penalty: 0.0,
            ..SamplingSpec::default()
        };
        let open_with = |mode: PrecisionMode, plan: Plan| SessionOpen {
            prompt: vec![1, 2, 3],
            context: Some(64),
            stop_ids: Vec::new(),
            mode,
            plan,
            mtp: true,
            dflash2: false,
            snapshots: None,
            media: Vec::new(),
            qsa_paging: QsaPagingPolicy::Disabled,
        };

        // 1. PrecisionMode::Exact with T > 0 stays on decode_sampled.
        {
            let draft_calls = Arc::new(AtomicUsize::new(0));
            let verify_calls = Arc::new(AtomicUsize::new(0));
            let decode_sampled_calls = Arc::new(AtomicUsize::new(0));
            let mut engine = TextEngine::new(Box::new(SampledMtpFake {
                modes: Default::default(),
                plain_plans: Default::default(),
                draft_calls: Arc::clone(&draft_calls),
                verify_calls: Arc::clone(&verify_calls),
                decode_sampled_calls: Arc::clone(&decode_sampled_calls),
                fail_first_verify: Arc::new(AtomicBool::new(false)),
            }));
            engine.admit(LaneSpec {
                open: open_with(PrecisionMode::Exact, Plan::EXACT),
                readout: Readout { spec: sampled_spec.clone(), mask: None },
                limit: 4,
            }).unwrap();
            while engine.has_work() {
                engine.tick();
            }
            assert_eq!(draft_calls.load(Ordering::Acquire), 0);
            assert_eq!(verify_calls.load(Ordering::Acquire), 0);
            assert_eq!(decode_sampled_calls.load(Ordering::Acquire), 3);
        }

        // 2. PrecisionMode::Auto W=1 uses sampled MTP even if plain_plan has greedy NAX bits
        //    (for_sampled_decode strips them to Plan::EXACT), reuses proposals, and falls back
        //    cleanly to decode_sampled when verify returns count == 0.
        {
            let draft_calls = Arc::new(AtomicUsize::new(0));
            let verify_calls = Arc::new(AtomicUsize::new(0));
            let decode_sampled_calls = Arc::new(AtomicUsize::new(0));
            let mut engine = TextEngine::new(Box::new(SampledMtpFake {
                modes: Default::default(),
                plain_plans: Default::default(),
                draft_calls: Arc::clone(&draft_calls),
                verify_calls: Arc::clone(&verify_calls),
                decode_sampled_calls: Arc::clone(&decode_sampled_calls),
                fail_first_verify: Arc::new(AtomicBool::new(true)),
            }));
            engine.admit(LaneSpec {
                open: open_with(PrecisionMode::Auto, Plan::C_VERIFY_NAX_QMV),
                readout: Readout { spec: sampled_spec.clone(), mask: None },
                limit: 6,
            }).unwrap();
            let mut emitted = Vec::new();
            while engine.has_work() {
                for ev in engine.tick() {
                    match ev {
                        Event::Started { token, .. } => emitted.push(token),
                        Event::Tokens { tokens, .. } => emitted.extend(tokens),
                        Event::Failed { error, .. } => panic!("unexpected failure: {error}"),
                        _ => {}
                    }
                }
            }
            assert_eq!(emitted.len(), 6);
            assert_eq!(draft_calls.load(Ordering::Acquire), 2);
            assert_eq!(verify_calls.load(Ordering::Acquire), 3);
            assert_eq!(decode_sampled_calls.load(Ordering::Acquire), 1);
        }

        // 3. W=2..4 unconstrained Auto sampled lanes use batched sampled MTP, and a single
        //    count==0 lane falls back cleanly while neighbor lanes commit 2 tokens.
        for width in 2..=4 {
            let batch_widths = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
            let draft_calls = Arc::new(AtomicUsize::new(0));
            let decode_sampled_calls = Arc::new(AtomicUsize::new(0));
            let fail_once = Arc::new(AtomicBool::new(width == 3));

            struct BatchSampledFake {
                decode_w: usize,
                modes: std::collections::BTreeMap<usize, PrecisionMode>,
                plain_plans: std::collections::BTreeMap<usize, Plan>,
                batch_widths: Arc<std::sync::Mutex<Vec<usize>>>,
                draft_calls: Arc<AtomicUsize>,
                decode_sampled_calls: Arc<AtomicUsize>,
                greedy_verify_widths: Arc<std::sync::Mutex<Vec<usize>>>,
                fail_slot_once: Arc<AtomicBool>,
            }

            impl Device for BatchSampledFake {
                fn decode_width(&self) -> usize { self.decode_w }
                fn defers_prefill(&self) -> bool { false }
                fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> { Ok(()) }
                fn allows_mtp(&self, plan: Plan) -> bool { plan.is_exact() }
                fn supports_sampled_mtp(&self) -> bool { true }
                fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                    self.modes.insert(slot, open.mode);
                    self.plain_plans.insert(slot, open.plan);
                    Ok(Opened::default())
                }
                fn close(&mut self, slot: usize) {
                    self.modes.remove(&slot);
                    self.plain_plans.remove(&slot);
                }
                fn facts(&self, slot: usize) -> Facts {
                    let mode = self.modes.get(&slot).copied().unwrap_or(PrecisionMode::Exact);
                    let plain_plan = self.plain_plans.get(&slot).copied().unwrap_or(Plan::EXACT);
                    Facts {
                        plan: plain_plan,
                        plain_plan,
                        guard_nax_width: false,
                        mode,
                        context_left: 64,
                        prefill_remaining: 0,
                        mtp_ready: true,
                        dflash2_ready: false,
                        copy_ready: false,
                        capture_due: false,
                        prefill_cohort: None,
                        has_media: false,
                    }
                }
                fn prefill(&mut self, _: usize, _: &Readout) -> Result<Option<u32>, TextError> { Ok(Some(10)) }
                fn prefill_cohort(&mut self, slots: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
                    slots.iter().map(|_| Ok(CohortPrefill { chunks: Vec::new(), seed: Some(10) })).collect()
                }
                fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                    lanes.iter().map(|&(_, tok)| Ok(tok + 1)).collect()
                }
                fn decode_one(&mut self, _: usize, tok: u32, _: &Readout) -> Result<u32, TextError> {
                    self.decode_sampled_calls.fetch_add(1, Ordering::AcqRel);
                    Ok(tok + 1)
                }
                fn mtp_draft(&mut self, _: usize, tok: u32) -> Result<u32, TextError> { Ok(tok + 1) }
                fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
                    self.greedy_verify_widths.lock().unwrap().push(lanes.len());
                    lanes.iter().map(|&(_, _, draft, _)| {
                        let mut tokens = [0; MTP_VERIFY_ROWS];
                        tokens[0] = draft;
                        tokens[1] = draft + 1;
                        Ok(MtpStep { tokens, count: 2, draft: draft + 2 })
                    }).collect()
                }
                fn mtp_verify_constrained(
                    &mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint,
                ) -> Result<MtpStep, TextError> {
                    panic!("greedy mtp_verify_constrained must not run")
                }
                fn mtp_draft_sampled(&mut self, _: usize, tok: u32, _: &Readout) -> Result<u32, TextError> {
                    self.draft_calls.fetch_add(1, Ordering::AcqRel);
                    Ok(tok + 1)
                }
                fn mtp_verify_sampled(
                    &mut self, _: usize, _: u32, draft: u32, _: usize, _: &Readout, _: Option<&mut Constraint>,
                ) -> Result<MtpStep, TextError> {
                    let mut tokens = [0; MTP_VERIFY_ROWS];
                    tokens[0] = draft;
                    tokens[1] = draft + 1;
                    Ok(MtpStep { tokens, count: 2, draft: draft + 2 })
                }
                fn mtp_verify_sampled_batch(
                    &mut self,
                    lanes: &[(usize, u32, u32, usize, Readout)],
                ) -> Vec<Result<MtpStep, TextError>> {
                    assert!(lanes.len() <= MAX_BATCH, "sampled MTP batch exceeded MAX_BATCH");
                    self.batch_widths.lock().unwrap().push(lanes.len());
                    lanes.iter().enumerate().map(|(i, &(_, _, draft, _, _))| {
                        if i == 1 && self.fail_slot_once.swap(false, Ordering::AcqRel) {
                            return Ok(MtpStep { tokens: [0; MTP_VERIFY_ROWS], count: 0, draft: u32::MAX });
                        }
                        let mut tokens = [0; MTP_VERIFY_ROWS];
                        tokens[0] = draft;
                        tokens[1] = draft + 1;
                        Ok(MtpStep { tokens, count: 2, draft: draft + 2 })
                    }).collect()
                }
                fn dflash2_verify_constrained(
                    &mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint,
                ) -> Result<DFlash2Step, TextError> {
                    Err(TextError::other("unused".into()))
                }
                fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> {
                    Err(TextError::other("unused".into()))
                }
                fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> { Ok(None) }
                fn evict(&mut self) -> u64 { 0 }
                fn now(&self) -> Duration { Duration::ZERO }
            }

            let greedy_verify_widths = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
            let mut engine = TextEngine::new(Box::new(BatchSampledFake {
                decode_w: 8,
                modes: Default::default(),
                plain_plans: Default::default(),
                batch_widths: Arc::clone(&batch_widths),
                draft_calls: Arc::clone(&draft_calls),
                decode_sampled_calls: Arc::clone(&decode_sampled_calls),
                greedy_verify_widths: Arc::clone(&greedy_verify_widths),
                fail_slot_once: Arc::clone(&fail_once),
            }));
            for _ in 0..width {
                engine.admit(LaneSpec {
                    open: open_with(PrecisionMode::Auto, Plan::EXACT),
                    readout: Readout { spec: sampled_spec.clone(), mask: None },
                    limit: 5,
                }).unwrap();
            }
            while engine.has_work() {
                engine.tick();
            }
            let widths = batch_widths.lock().unwrap().clone();
            assert!(widths.contains(&width), "expected batch width {width}, got {widths:?}");
            assert!(greedy_verify_widths.lock().unwrap().is_empty());
            // For width==3 with limit=5: lane 1 takes 1 fallback on count==0 plus 1 final token
            // when remaining==1, while neighbor lanes finish in two 2-token MTP steps.
            assert_eq!(decode_sampled_calls.load(Ordering::Acquire), if width == 3 { 2 } else { 0 });
        }

        // 4. Five unconstrained sampled lanes chunk strictly as 4 + 1 (never > MAX_BATCH).
        {
            let batch_widths = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
            let greedy_verify_widths = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
            let decode_sampled_calls = Arc::new(AtomicUsize::new(0));
            let draft_calls = Arc::new(AtomicUsize::new(0));

            struct WideSampledFake {
                modes: std::collections::BTreeMap<usize, PrecisionMode>,
                plain_plans: std::collections::BTreeMap<usize, Plan>,
                batch_widths: Arc<std::sync::Mutex<Vec<usize>>>,
                greedy_verify_widths: Arc<std::sync::Mutex<Vec<usize>>>,
                decode_sampled_calls: Arc<AtomicUsize>,
                draft_calls: Arc<AtomicUsize>,
            }
            impl Device for WideSampledFake {
                fn decode_width(&self) -> usize { 8 }
                fn defers_prefill(&self) -> bool { false }
                fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> { Ok(()) }
                fn allows_mtp(&self, plan: Plan) -> bool { plan.is_exact() }
                fn supports_sampled_mtp(&self) -> bool { true }
                fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                    self.modes.insert(slot, open.mode);
                    self.plain_plans.insert(slot, open.plan);
                    Ok(Opened::default())
                }
                fn close(&mut self, slot: usize) {
                    self.modes.remove(&slot);
                    self.plain_plans.remove(&slot);
                }
                fn facts(&self, slot: usize) -> Facts {
                    let mode = self.modes.get(&slot).copied().unwrap_or(PrecisionMode::Exact);
                    let plain_plan = self.plain_plans.get(&slot).copied().unwrap_or(Plan::EXACT);
                    Facts {
                        plan: plain_plan,
                        plain_plan,
                        guard_nax_width: false,
                        mode,
                        context_left: 64,
                        prefill_remaining: 0,
                        mtp_ready: true,
                        dflash2_ready: false,
                        copy_ready: false,
                        capture_due: false,
                        prefill_cohort: None,
                        has_media: false,
                    }
                }
                fn prefill(&mut self, _: usize, _: &Readout) -> Result<Option<u32>, TextError> { Ok(Some(10)) }
                fn prefill_cohort(&mut self, slots: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
                    slots.iter().map(|_| Ok(CohortPrefill { chunks: Vec::new(), seed: Some(10) })).collect()
                }
                fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                    lanes.iter().map(|&(_, tok)| Ok(tok + 1)).collect()
                }
                fn decode_one(&mut self, _: usize, tok: u32, _: &Readout) -> Result<u32, TextError> {
                    self.decode_sampled_calls.fetch_add(1, Ordering::AcqRel);
                    Ok(tok + 1)
                }
                fn mtp_draft(&mut self, _: usize, tok: u32) -> Result<u32, TextError> { Ok(tok + 1) }
                fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> {
                    self.greedy_verify_widths.lock().unwrap().push(lanes.len());
                    lanes.iter().map(|&(_, _, draft, _)| {
                        let mut tokens = [0; MTP_VERIFY_ROWS];
                        tokens[0] = draft;
                        tokens[1] = draft + 1;
                        Ok(MtpStep { tokens, count: 2, draft: draft + 2 })
                    }).collect()
                }
                fn mtp_verify_constrained(
                    &mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint,
                ) -> Result<MtpStep, TextError> {
                    panic!("greedy mtp_verify_constrained must not run")
                }
                fn mtp_draft_sampled(&mut self, _: usize, tok: u32, _: &Readout) -> Result<u32, TextError> {
                    self.draft_calls.fetch_add(1, Ordering::AcqRel);
                    Ok(tok + 1)
                }
                fn mtp_verify_sampled(
                    &mut self, _: usize, _: u32, draft: u32, _: usize, _: &Readout, _: Option<&mut Constraint>,
                ) -> Result<MtpStep, TextError> {
                    let mut tokens = [0; MTP_VERIFY_ROWS];
                    tokens[0] = draft;
                    tokens[1] = draft + 1;
                    Ok(MtpStep { tokens, count: 2, draft: draft + 2 })
                }
                fn mtp_verify_sampled_batch(
                    &mut self,
                    lanes: &[(usize, u32, u32, usize, Readout)],
                ) -> Vec<Result<MtpStep, TextError>> {
                    assert!(lanes.len() <= MAX_BATCH, "sampled MTP batch exceeded MAX_BATCH");
                    self.batch_widths.lock().unwrap().push(lanes.len());
                    lanes.iter().map(|&(_, _, draft, _, _)| {
                        let mut tokens = [0; MTP_VERIFY_ROWS];
                        tokens[0] = draft;
                        tokens[1] = draft + 1;
                        Ok(MtpStep { tokens, count: 2, draft: draft + 2 })
                    }).collect()
                }
                fn dflash2_verify_constrained(
                    &mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint,
                ) -> Result<DFlash2Step, TextError> {
                    Err(TextError::other("unused".into()))
                }
                fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> {
                    Err(TextError::other("unused".into()))
                }
                fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> { Ok(None) }
                fn evict(&mut self) -> u64 { 0 }
                fn now(&self) -> Duration { Duration::ZERO }
            }

            let mut engine = TextEngine::new(Box::new(WideSampledFake {
                modes: Default::default(),
                plain_plans: Default::default(),
                batch_widths: Arc::clone(&batch_widths),
                greedy_verify_widths: Arc::clone(&greedy_verify_widths),
                decode_sampled_calls: Arc::clone(&decode_sampled_calls),
                draft_calls: Arc::clone(&draft_calls),
            }));
            for _ in 0..5 {
                let (id, _) = engine.admit(LaneSpec {
                    open: open_with(PrecisionMode::Auto, Plan::EXACT),
                    readout: Readout { spec: sampled_spec.clone(), mask: None },
                    limit: 5,
                }).unwrap();
                engine.lanes[id.slot as usize].as_mut().expect("lane").phase = Phase::Decode(10);
            }
            let mut events = Vec::new();
            engine.decode_step(&[0, 1, 2, 3, 4], &mut events);
            assert_eq!(*batch_widths.lock().unwrap(), vec![4, 1]);
            assert_eq!(decode_sampled_calls.load(Ordering::Acquire), 0);

            // 5. Isolation: 2 Auto unconstrained sampled + 1 Exact sampled + 1 masked sampled
            //    + 2 greedy Exact lanes never cross-contaminate batches in one decode_step.
            let mut engine = TextEngine::new(Box::new(WideSampledFake {
                modes: Default::default(),
                plain_plans: Default::default(),
                batch_widths: Arc::clone(&batch_widths),
                greedy_verify_widths: Arc::clone(&greedy_verify_widths),
                decode_sampled_calls: Arc::clone(&decode_sampled_calls),
                draft_calls: Arc::clone(&draft_calls),
            }));
            batch_widths.lock().unwrap().clear();
            greedy_verify_widths.lock().unwrap().clear();
            decode_sampled_calls.store(0, Ordering::Release);
            let mut slots = Vec::new();
            for _ in 0..2 {
                let (id, _) = engine.admit(LaneSpec {
                    open: open_with(PrecisionMode::Auto, Plan::EXACT),
                    readout: Readout { spec: sampled_spec.clone(), mask: None },
                    limit: 5,
                }).unwrap();
                let slot = id.slot as usize;
                engine.lanes[slot].as_mut().expect("lane").phase = Phase::Decode(10);
                slots.push(slot);
            }
            let (id, _) = engine.admit(LaneSpec {
                open: open_with(PrecisionMode::Exact, Plan::EXACT),
                readout: Readout { spec: sampled_spec.clone(), mask: None },
                limit: 5,
            }).unwrap();
            let slot = id.slot as usize;
            engine.lanes[slot].as_mut().expect("lane").phase = Phase::Decode(10);
            slots.push(slot);
            let (id, _) = engine.admit(LaneSpec {
                open: open_with(PrecisionMode::Auto, Plan::EXACT),
                readout: Readout {
                    spec: sampled_spec.clone(),
                    mask: Some(Arc::new(TokenMask { words: vec![0xffff_ffffu32] })),
                },
                limit: 5,
            }).unwrap();
            let slot = id.slot as usize;
            engine.lanes[slot].as_mut().expect("lane").phase = Phase::Decode(10);
            slots.push(slot);
            for _ in 0..2 {
                let (id, _) = engine.admit(LaneSpec {
                    open: open_with(PrecisionMode::Exact, Plan::EXACT),
                    readout: Readout { spec: SamplingSpec::default(), mask: None },
                    limit: 5,
                }).unwrap();
                let slot = id.slot as usize;
                engine.lanes[slot].as_mut().expect("lane").phase = Phase::Decode(10);
                slots.push(slot);
            }
            events.clear();
            engine.decode_step(&slots, &mut events);
            assert_eq!(*batch_widths.lock().unwrap(), vec![2]);
            assert_eq!(*greedy_verify_widths.lock().unwrap(), vec![2]);
            assert_eq!(decode_sampled_calls.load(Ordering::Acquire), 2);
        }
    }

    #[test]
    fn sampled_copy_routing_and_batch_chunking() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use crate::grammar::TokenMask;

        let open_with = |mode: PrecisionMode, plan: Plan| SessionOpen {
            prompt: vec![1, 2],
            plan,
            mode,
            context: Some(64),
            mtp: false,
            dflash2: false,
            snapshots: None,
            stop_ids: Vec::new(),
            media: Vec::new(),
            qsa_paging: QsaPagingPolicy::Disabled,
        };
        let sampled_spec = SamplingSpec {
            temperature: 0.7,
            top_p: 0.95,
            seed: 42,
            ..Default::default()
        };

        struct SampledCopyFake {
            modes: std::collections::BTreeMap<usize, PrecisionMode>,
            plans: std::collections::BTreeMap<usize, Plan>,
            solo_calls: Arc<AtomicUsize>,
            batch_widths: Arc<std::sync::Mutex<Vec<usize>>>,
            fallback_calls: Arc<AtomicUsize>,
            fail_batch_once: Arc<AtomicBool>,
        }

        impl Device for SampledCopyFake {
            fn decode_width(&self) -> usize { 8 }
            fn defers_prefill(&self) -> bool { false }
            fn batch_copy(&self) -> bool { true }
            fn supports_sampled_copy(&self) -> bool { true }
            fn copy_sampled_ready(&self, slot: usize) -> bool {
                self.modes.get(&slot).is_some_and(|m| m.allows_certified_defaults())
                    && self.plans.get(&slot).is_some_and(|p| p.for_decode().is_exact())
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> Result<(), TextError> { Ok(()) }
            fn open(&mut self, slot: usize, open: SessionOpen) -> Result<Opened, TextError> {
                self.modes.insert(slot, open.mode);
                self.plans.insert(slot, open.plan);
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.modes.remove(&slot);
                self.plans.remove(&slot);
            }
            fn facts(&self, slot: usize) -> Facts {
                let mode = self.modes.get(&slot).copied().unwrap_or(PrecisionMode::Exact);
                let plan = self.plans.get(&slot).copied().unwrap_or(Plan::EXACT);
                Facts {
                    plan,
                    plain_plan: plan,
                    guard_nax_width: false,
                    mode,
                    context_left: 32,
                    prefill_remaining: 0,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn prefill(&mut self, _: usize, _: &Readout) -> Result<Option<u32>, TextError> { Ok(Some(9)) }
            fn prefill_cohort(&mut self, slots: &[usize], _: &[Readout]) -> Vec<Result<CohortPrefill, TextError>> {
                slots.iter().map(|_| Ok(CohortPrefill { chunks: vec![2], seed: Some(9) })).collect()
            }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<Result<u32, TextError>> {
                lanes.iter().map(|&(_, tok)| Ok(tok + 1)).collect()
            }
            fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<Result<u32, TextError>> {
                self.fallback_calls.fetch_add(lanes.len(), Ordering::AcqRel);
                lanes.iter().map(|&(_, tok, _)| Ok(tok + 1)).collect()
            }
            fn decode_one(&mut self, _: usize, tok: u32, _: &Readout) -> Result<u32, TextError> { Ok(tok + 1) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> Result<u32, TextError> { Err(TextError::other("unused".into())) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut Constraint) -> Result<MtpStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut Constraint) -> Result<DFlash2Step, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> Result<CopyStep, TextError> {
                Err(TextError::other("unused".into()))
            }
            fn copy_step_sampled(
                &mut self,
                _: usize,
                tok: u32,
                _: usize,
                _: &Readout,
            ) -> Result<Option<DeepSeekCopyStep>, TextError> {
                self.solo_calls.fetch_add(1, Ordering::AcqRel);
                let mut tokens = [0u32; 16];
                tokens[0] = tok + 1;
                tokens[1] = tok + 2;
                Ok(Some(DeepSeekCopyStep { tokens, count: 2 }))
            }
            fn copy_batch_sampled(
                &mut self,
                lanes: &[(usize, u32, usize, Readout)],
            ) -> Result<Vec<DeepSeekCopyStep>, TextError> {
                assert!(lanes.len() <= MAX_BATCH, "sampled copy batch exceeded MAX_BATCH");
                self.batch_widths.lock().unwrap().push(lanes.len());
                if self.fail_batch_once.swap(false, Ordering::AcqRel) {
                    return Err(TextError::copy_nonfinite(lanes.len() * 2, "injected non-finite"));
                }
                Ok(lanes.iter().map(|&(_, tok, _, _)| {
                    let mut tokens = [0u32; 16];
                    tokens[0] = tok + 1;
                    tokens[1] = tok + 2;
                    DeepSeekCopyStep { tokens, count: 2 }
                }).collect())
            }
            fn capture(&mut self, _: usize, _: bool) -> Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        // 1. W=1, W=2..4, and W=5 (4 + 1 chunking) plus non-finite fallback to decode_sampled.
        for width in [1usize, 2, 3, 4, 5] {
            let solo_calls = Arc::new(AtomicUsize::new(0));
            let batch_widths = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
            let fallback_calls = Arc::new(AtomicUsize::new(0));
            let fail_batch_once = Arc::new(AtomicBool::new(width == 3));
            let mut engine = TextEngine::new(Box::new(SampledCopyFake {
                modes: Default::default(),
                plans: Default::default(),
                solo_calls: Arc::clone(&solo_calls),
                batch_widths: Arc::clone(&batch_widths),
                fallback_calls: Arc::clone(&fallback_calls),
                fail_batch_once: Arc::clone(&fail_batch_once),
            }));
            let mut slots = Vec::new();
            for _ in 0..width {
                let (id, _) = engine.admit(LaneSpec {
                    open: open_with(PrecisionMode::VeryFast, Plan::C_DS41_PREFILL.union(Plan::K_DS41_PREFILL_INT8)),
                    readout: Readout { spec: sampled_spec.clone(), mask: None },
                    limit: 6,
                }).unwrap();
                let slot = id.slot as usize;
                engine.lanes[slot].as_mut().expect("lane").phase = Phase::Decode(10);
                slots.push(slot);
            }
            let mut events = Vec::new();
            engine.decode_step(&slots, &mut events);
            let widths = batch_widths.lock().unwrap().clone();
            match width {
                1 => {
                    assert_eq!(solo_calls.load(Ordering::Acquire), 1);
                    assert!(widths.is_empty());
                    assert_eq!(fallback_calls.load(Ordering::Acquire), 0);
                }
                2 | 4 => {
                    assert_eq!(widths, vec![width]);
                    assert_eq!(solo_calls.load(Ordering::Acquire), 0);
                    assert_eq!(fallback_calls.load(Ordering::Acquire), 0);
                }
                3 => {
                    assert_eq!(widths, vec![3]);
                    assert_eq!(fallback_calls.load(Ordering::Acquire), 3);
                }
                5 => {
                    assert_eq!(widths, vec![4]);
                    assert_eq!(solo_calls.load(Ordering::Acquire), 1);
                    assert_eq!(fallback_calls.load(Ordering::Acquire), 0);
                }
                _ => unreachable!(),
            }
        }

        // 2. Exact mode, presence_penalty != 0, and grammar masks must fail closed to decode_sampled.
        {
            let solo_calls = Arc::new(AtomicUsize::new(0));
            let batch_widths = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
            let fallback_calls = Arc::new(AtomicUsize::new(0));
            let mut engine = TextEngine::new(Box::new(SampledCopyFake {
                modes: Default::default(),
                plans: Default::default(),
                solo_calls: Arc::clone(&solo_calls),
                batch_widths: Arc::clone(&batch_widths),
                fallback_calls: Arc::clone(&fallback_calls),
                fail_batch_once: Arc::new(AtomicBool::new(false)),
            }));
            let mut slots = Vec::new();
            let specs = [
                (PrecisionMode::Exact, sampled_spec.clone(), None),
                (
                    PrecisionMode::Auto,
                    SamplingSpec { presence_penalty: 0.5, ..sampled_spec.clone() },
                    None,
                ),
                (
                    PrecisionMode::Auto,
                    sampled_spec.clone(),
                    Some(Arc::new(TokenMask { words: vec![0xffff_ffffu32] })),
                ),
            ];
            for (mode, spec, mask) in specs {
                let (id, _) = engine.admit(LaneSpec {
                    open: open_with(mode, Plan::EXACT),
                    readout: Readout { spec, mask },
                    limit: 6,
                }).unwrap();
                let slot = id.slot as usize;
                engine.lanes[slot].as_mut().expect("lane").phase = Phase::Decode(10);
                slots.push(slot);
            }
            let mut events = Vec::new();
            engine.decode_step(&slots, &mut events);
            assert_eq!(solo_calls.load(Ordering::Acquire), 0);
            assert!(batch_widths.lock().unwrap().is_empty());
            assert_eq!(fallback_calls.load(Ordering::Acquire), 3);
        }
    }
}
