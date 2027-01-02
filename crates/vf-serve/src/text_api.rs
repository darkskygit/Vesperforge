use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::{Path, State, rejection::JsonRejection};
use axum::http::HeaderMap;
use axum::response::{
    IntoResponse, Response, Sse,
    sse::{Event, KeepAlive},
};
use futures_util::{Stream, StreamExt, pin_mut};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::{
    App,
    backend::{
        CacheProbe, ContextScope, Fault, LaneBudget, Memory, PreparedText, Result, TextRequest, TextRun,
        TextStep, Turn,
    },
    coordinator::{CancelOnDrop, Lease},
    governor::WorkClass,
    protocol::{OutputContract, SamplingSpec, SemanticEvent, StopReason},
    store::{HistoryAccess, StoredTurn, history_limit, now},
};
use vesperforge::{
    chat::GenerationDefaults,
    precision::{Plan, PrecisionMode},
    text::TextError,
    text_engine::{self, Device, Interrupts, LaneId, Opened, SuspendedLaneState, TextEngine},
};

#[derive(Deserialize)]
pub(crate) struct Create {
    model: Option<String>,
    #[serde(default = "empty_input")]
    input: Value,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    #[serde(default = "yes")]
    store: bool,
    #[serde(default)]
    pub stream: bool,
    #[serde(default = "yes")]
    generate: bool,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default = "auto")]
    tool_choice: Value,
    #[serde(default = "yes")]
    parallel_tool_calls: bool,
    #[serde(default)]
    text: Value,
    max_output_tokens: Option<u64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    n: Option<u64>,
    stop: Option<StopInput>,
    #[serde(default)]
    stop_token_ids: Vec<u32>,
    logprobs: Option<bool>,
    #[serde(default)]
    reasoning: Value,
    #[serde(default)]
    pub(crate) precision: Value,
    /// Stream `response.vf.progress` events. Set from the `X-Vesperforge-Progress` header.
    #[serde(skip)]
    progress: bool,
}

/// Name and `type` of the stream event that reports prefill progress.
const PROGRESS_EVENT: &str = "response.vf.progress";

/// Whether the request asks for progress events with `X-Vesperforge-Progress: 1` or `true`.
fn wants_progress(headers: &HeaderMap) -> bool {
    headers.get("x-vesperforge-progress")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopInput {
    One(String),
    Many(Vec<String>),
}

fn validate_choices(n: Option<u64>, logprobs: Option<bool>) -> Result<()> {
    if n.is_some_and(|n| n != 1) {
        return Err(invalid("Only n=1 is supported"));
    }
    if logprobs == Some(true) {
        return Err(invalid("logprobs are unsupported"));
    }
    Ok(())
}

fn text_model(app: &App, requested: Option<String>) -> Result<String> {
    if let Some(model) = requested {
        return Ok(model);
    }
    app.registry.as_ref().and_then(|registry| {
        registry.specs().find(|spec| {
            spec.kind == crate::registry::ModelKind::Text && spec.default_for.iter().any(|role| role == "text")
        })
    }).map(|spec| spec.id.clone()).ok_or_else(|| invalid("Specify model or configure an explicit text default"))
}

// A prefix table lets each pattern inspect only the newly committed bytes.
struct StopPattern {
    bytes: Vec<u8>,
    fallback: Vec<usize>,
    matched: usize,
}

impl StopPattern {
    fn new(text: String) -> Self {
        let bytes = text.into_bytes();
        let mut pattern = Self { fallback: vec![0; bytes.len()], bytes, matched: 0 };
        for index in 1..pattern.bytes.len() {
            pattern.advance(pattern.bytes[index]);
            pattern.fallback[index] = pattern.matched;
        }
        pattern.matched = 0;
        pattern
    }

    fn advance(&mut self, byte: u8) -> bool {
        while self.matched != 0 && self.bytes[self.matched] != byte {
            self.matched = self.fallback[self.matched - 1];
        }
        if self.bytes[self.matched] == byte {
            self.matched += 1;
        }
        self.matched == self.bytes.len()
    }
}

struct StopSequences {
    patterns: Vec<StopPattern>,
    held: Option<(u32, String)>,
}

impl StopSequences {
    fn new(input: Option<StopInput>) -> Result<Option<Self>> {
        let Some(input) = input else { return Ok(None) };
        let sequences = match input {
            StopInput::One(text) => vec![text],
            StopInput::Many(sequences) => sequences,
        };
        if !(1..=4).contains(&sequences.len()) || sequences.iter().any(|s| s.is_empty() || s.len() > 4096) {
            return Err(invalid("stop requires one to four nonempty strings of at most 4096 bytes each"));
        }
        Ok(Some(Self { patterns: sequences.into_iter().map(StopPattern::new).collect(), held: None }))
    }

    fn reset(&mut self) {
        for pattern in &mut self.patterns {
            pattern.matched = 0;
        }
    }

    fn flush(&mut self, events: &mut Vec<SemanticEvent>) {
        self.reset();
        if let Some((item_index, text)) = self.held.take() {
            events.push(SemanticEvent::OutputTextDelta { item_index, text });
        }
    }

    fn filter(&mut self, incoming: Vec<SemanticEvent>) -> (Vec<SemanticEvent>, bool) {
        let mut events = Vec::new();
        for event in incoming {
            let (item_index, text) = match event {
                SemanticEvent::SentinelRewind { .. } => {
                    self.held = None;
                    self.reset();
                    events.push(event);
                    continue;
                }
                SemanticEvent::OutputTextDelta { item_index, text } => (item_index, text),
                _ => {
                    self.flush(&mut events);
                    events.push(event);
                    continue;
                }
            };
            if self.held.as_ref().is_some_and(|(index, _)| *index != item_index) {
                self.flush(&mut events);
            }
            let (mut text, offset) = if let Some((_, mut held)) = self.held.take() {
                let offset = held.len();
                held.push_str(&text);
                (held, offset)
            } else {
                (text, 0)
            };
            for index in offset..text.len() {
                let byte = text.as_bytes()[index];
                let matched = self.patterns.iter_mut().filter_map(|pattern| {
                    pattern.advance(byte).then_some(pattern.bytes.len())
                }).max();
                if let Some(len) = matched {
                    text.truncate(index + 1 - len);
                    if !text.is_empty() {
                        events.push(SemanticEvent::OutputTextDelta { item_index, text });
                    }
                    self.reset();
                    return (events, true);
                }
            }
            let held = self.patterns.iter().map(|pattern| pattern.matched).max().unwrap_or(0);
            if held != 0 {
                self.held = Some((item_index, text.split_off(text.len() - held)));
            }
            if !text.is_empty() {
                events.push(SemanticEvent::OutputTextDelta { item_index, text });
            }
        }
        (events, false)
    }
}

fn empty_input() -> Value {
    json!([])
}
fn yes() -> bool {
    true
}
fn auto() -> Value {
    json!("auto")
}

struct CountingWriter(usize);

impl std::io::Write for CountingWriter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn json_byte_len<T: serde::Serialize + ?Sized>(
    value: &T,
) -> std::result::Result<usize, serde_json::Error> {
    let mut writer = CountingWriter(0);
    serde_json::to_writer(&mut writer, value)?;
    Ok(writer.0)
}

pub(crate) fn invalid(message: impl Into<String>) -> Fault {
    Fault::new("invalid_request", message)
}

pub(crate) fn parse_text_precision(value: &Value) -> Result<Option<PrecisionMode>> {
    match value {
        Value::Null => Ok(None),
        Value::String(raw) => match raw.as_str() {
            "auto" => Ok(Some(PrecisionMode::Auto)),
            "exact" => Ok(Some(PrecisionMode::Exact)),
            "fast" => Ok(Some(PrecisionMode::Fast)),
            "veryfast" => Ok(Some(PrecisionMode::VeryFast)),
            _ => Err(invalid("Text precision must be auto, exact, fast or veryfast").at("/precision")),
        },
        _ => Err(invalid("Text precision must be auto, exact, fast or veryfast").at("/precision")),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrecisionReport {
    requested: PrecisionMode,
    used: PrecisionMode,
    plan: Plan,
}

impl Default for PrecisionReport {
    fn default() -> Self {
        Self {
            requested: PrecisionMode::Auto,
            used: PrecisionMode::Auto,
            plan: Plan::EXACT,
        }
    }
}

impl PrecisionReport {
    fn to_json(self) -> Value {
        json!({
            "requested": self.requested.as_str(),
            "used": self.used.as_str(),
            "plan": {
                "mask": format!("{:#x}", self.plan.0),
                "names": self.plan.names(),
            }
        })
    }
}

fn contract(format: &Value) -> Result<OutputContract> {
    match format["type"].as_str() {
        None if format.is_null() => Ok(OutputContract::Unconstrained),
        Some("text") => Ok(OutputContract::Unconstrained),
        Some("json_object") => Ok(OutputContract::JsonObject),
        Some("json_schema") => {
            let name = format["name"]
                .as_str()
                .filter(|name| !name.is_empty())
                .ok_or_else(|| invalid("JSON Schema requires a name"))?;
            if !format["schema"].is_object() {
                return Err(invalid("JSON Schema requires a schema object"));
            }
            let strict = format.get("strict").map(|value| {
                value.as_bool().ok_or_else(|| invalid("JSON Schema strict must be a boolean"))
            }).transpose()?.unwrap_or(true);
            vesperforge::grammar::validate_schema(&format["schema"], strict)
                .map_err(|error| invalid(error.to_string()))?;
            Ok(OutputContract::JsonSchema {
                name: name.into(),
                canonical_schema_json: format["schema"].to_string(),
                strict,
            })
        }
        _ => Err(invalid("Unsupported text.format")),
    }
}

const DECODE_PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

enum StreamEvent {
    Semantic(SemanticEvent),
    PrefillProgress { completed: u64, total: u64, cached_tokens: u64, elapsed_ms: f64 },
    DecodeProgress { generated_tokens: u64, elapsed_ms: f64 },
}

type Credited = (StreamEvent, OwnedSemaphorePermit);

#[derive(Clone, Copy, Debug, Default)]
struct DecodeProgressThrottle {
    first_token_at: Option<Instant>,
    last_emitted_at: Option<Instant>,
    last_generated: u64,
}

impl DecodeProgressThrottle {
    fn note_started(&mut self, at: Instant) {
        self.first_token_at.get_or_insert(at);
    }

    fn poll(&mut self, generated: u64, now: Instant) -> Option<(u64, f64)> {
        let first = *self.first_token_at.get_or_insert(now);
        let anchor = self.last_emitted_at.unwrap_or(first);
        if generated <= self.last_generated || now.saturating_duration_since(anchor) < DECODE_PROGRESS_INTERVAL {
            return None;
        }
        self.last_emitted_at = Some(now);
        self.last_generated = generated;
        Some((generated, now.saturating_duration_since(first).as_secs_f64() * 1000.0))
    }
}

struct Terminal {
    event: SemanticEvent,
    fault: Option<Fault>,
    reasoning_tokens: u64,
    timings: Option<Timings>,
}

/// Wall-clock spans of one completed response on the device thread.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Timings {
    /// From the lane's entry into the device queue to its first prefill tick.
    queue: Duration,
    /// From the first prefill tick to the first token.
    prefill: Duration,
    /// From the first token to the end of the response.
    decode: Duration,
}

impl Timings {
    fn usage(self, prefill_tokens: u64, output_tokens: u64) -> Value {
        let rate = |tokens: u64, span: Duration| {
            let secs = span.as_secs_f64();
            if tokens == 0 || secs <= 0.0 { 0.0 } else { tokens as f64 / secs }
        };
        let ms = |span: Duration| span.as_secs_f64() * 1000.0;
        json!({
            "queue_ms":ms(self.queue),"prefill_ms":ms(self.prefill),"decode_ms":ms(self.decode),
            "prefill_tokens":prefill_tokens,"prefill_tok_s":rate(prefill_tokens, self.prefill),
            "decode_tok_s":rate(output_tokens.saturating_sub(1), self.decode),
        })
    }
}

/// The transport side of one text response: its event queue under byte credit, its
/// terminal slot and its cancellation.
struct Link {
    cancel: CancellationToken,
    events: mpsc::Sender<Credited>,
    terminal: Option<oneshot::Sender<Terminal>>,
    bytes: Arc<Semaphore>,
    max_bytes: usize,
    pending: VecDeque<(StreamEvent, u32)>,
    pending_terminal: Option<SemanticEvent>,
    output_bytes: usize,
    output_cap: usize,
    stop: Option<StopSequences>,
    /// Forward prefill progress to the client.
    progress: bool,
    /// When the request entered the admission queue for its lane grant.
    queued_at: Instant,
    _scope: Option<Arc<crate::EphemeralScope>>,
}

impl Link {
    fn cancelled(&self) -> bool {
        self.cancel.is_cancelled() || self.events.is_closed()
    }

    /// The first queued event fits the free credit.
    fn can_flush(&self) -> bool {
        self.pending.front().is_some_and(|(_, size)| {
            self.events.capacity() > 0 && self.bytes.available_permits() >= *size as usize
        })
    }

    fn flush(&mut self) {
        while let Some((_, size)) = self.pending.front() {
            let Ok(slot) = self.events.try_reserve() else {
                break;
            };
            let Ok(credit) = self.bytes.clone().try_acquire_many_owned(*size) else {
                break;
            };
            let (event, _) = self.pending.pop_front().unwrap();
            slot.send((event, credit));
        }
    }

    fn finish(
        &mut self,
        event: SemanticEvent,
        fault: Option<Fault>,
        reasoning_tokens: u64,
        timings: Option<Timings>,
    ) {
        if let Some(tx) = self.terminal.take() {
            let _ = tx.send(Terminal {
                event,
                fault,
                reasoning_tokens,
                timings,
            });
        }
    }

    /// Queue one batch of events. Fails when the batch exceeds the credit or the response
    /// exceeds its output cap.
    fn push(&mut self, events: Vec<SemanticEvent>) -> Result<()> {
        self.push_stream(events.into_iter().map(StreamEvent::Semantic).collect())
    }

    fn push_stream(&mut self, events: Vec<StreamEvent>) -> Result<()> {
        let sizes: Vec<_> = events.iter().map(stream_event_bytes).collect();
        if events.len() > self.events.max_capacity()
            || sizes
                .iter()
                .try_fold(0_usize, |sum, size| sum.checked_add(*size))
                .is_none_or(|sum| sum > self.max_bytes)
        {
            return Err(Fault::new(
                "event_credit_exceeded",
                "An engine event batch exceeded the configured credit",
            ));
        }
        let batch_bytes = events
            .iter()
            .map(|event| match event {
                StreamEvent::Semantic(
                    SemanticEvent::OutputTextDelta { text, .. }
                    | SemanticEvent::ReasoningDelta { text, .. },
                ) => text.len(),
                StreamEvent::Semantic(SemanticEvent::ToolCallArgsDelta { delta, .. }) => {
                    delta.len()
                }
                StreamEvent::Semantic(
                    event @ (SemanticEvent::ToolCallAdded { .. }
                    | SemanticEvent::ToolCallDone { .. }),
                ) => event_bytes(event),
                _ => 0,
            })
            .sum::<usize>();
        self.output_bytes = self.output_bytes.saturating_add(batch_bytes);
        if self.output_bytes > self.output_cap {
            return Err(history_limit());
        }
        self.pending
            .extend(events.into_iter().zip(sizes.into_iter().map(|n| n as u32)));
        self.flush();
        Ok(())
    }
}

/// One text request on its way to the device thread.
pub(crate) struct TextLane {
    prepared: PreparedText,
    reserved: u64,
    link: Link,
}

impl TextLane {
    pub(crate) fn cancelled(&self) -> bool {
        self.link.cancelled()
    }

    pub(crate) fn reject(mut self, fault: Fault) {
        let event = failed(&fault);
        self.link.finish(event, Some(fault), 0, None);
    }
}

/// A text lane on the device thread.
struct Host {
    run: Box<dyn TextRun>,
    link: Link,
    budget: LaneBudget,
    lease: Lease,
    /// Context tokens the lease covers.
    reserved: u64,
    opened: Opened,
    /// The lane left the engine: it finished and waits to deliver its events.
    closed: bool,
    /// True when `TextEngine` owns a synchronized `Constraint` for this lane.
    engine_constraint: bool,
    retained_cohort: Option<u64>,
    retired_state: bool,
    stalled_since: Option<Instant>,
    generated: u64,
    /// Start of the first tick that prefilled this lane.
    prefill_at: Option<Instant>,
    first_token_at: Option<Instant>,
    /// When the lane produced its terminal event.
    finished_at: Option<Instant>,
    decode_progress: DecodeProgressThrottle,
}

impl Host {
    fn timings(&self) -> Option<Timings> {
        let end = self.finished_at.unwrap_or_else(Instant::now);
        let first_token = self.first_token_at?;
        let prefill = self.prefill_at.unwrap_or(first_token);
        Some(Timings {
            queue: prefill.saturating_duration_since(self.link.queued_at),
            prefill: first_token.saturating_duration_since(prefill),
            decode: end.saturating_duration_since(first_token),
        })
    }
}

/// Default minimum prefilled tokens before a paused prefill lane qualifies for disk spill.
pub(crate) const DEFAULT_SUSPEND_MIN_TOKENS: u64 = 8192;

/// A paused prefill lane whose KV state was spilled to the disk context store.
struct SuspendedHost {
    suspended_id: u64,
    suspended_at: Instant,
    run: Box<dyn TextRun>,
    link: Link,
    budget: LaneBudget,
    reserved: u64,
    memory: Memory,
    opened: Opened,
    engine_constraint: bool,
    stalled_since: Option<Instant>,
    generated: u64,
    prefill_at: Option<Instant>,
    state: SuspendedLaneState,
}

type ResumePrepOutcome =
    std::result::Result<Option<vesperforge::session_cache::Restored>, TextError>;

struct ResumingHost {
    host: SuspendedHost,
    lease: Lease,
    rx: std::sync::mpsc::Receiver<ResumePrepOutcome>,
    ready: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
}

type SuspendVerifyOutcome = std::result::Result<bool, TextError>;

struct SuspendingHost {
    device: vesperforge::text_engine::SuspendedDeviceState,
    rx: std::sync::mpsc::Receiver<SuspendVerifyOutcome>,
    ready: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
}

/// Outcome of a pressure-triggered spill attempt on a text batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SuspendAttempt {
    None,
    Suspended,
    PendingAsync,
}

/// Every text lane of the device thread. One step is one engine tick with the boundary work
/// around it: cancellations, event delivery, stall expiry and memory growth before the tick,
/// and the protocol after it.
pub(crate) struct TextBatch {
    engine: TextEngine,
    hosts: BTreeMap<LaneId, Host>,
    /// Leases of cancelled or failed lanes kept until their shared prefill cohort flushes.
    retained_leases: BTreeMap<u64, Vec<Lease>>,
    /// Leases of lanes that ended while the engine keeps their device state.
    retired_leases: Vec<Lease>,
    /// Paused long prefill lanes spilled to disk while waiting for memory headroom.
    suspended: VecDeque<SuspendedHost>,
    /// Active paused prefill lanes verifying disk durability off the device thread.
    suspending: BTreeMap<LaneId, SuspendingHost>,
    /// Resuming lanes currently running off-thread snapshot preparation while holding a lease.
    resuming: BTreeMap<u64, ResumingHost>,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    next_suspended_id: u64,
    suspend_min_tokens: u64,
    resume_backoff_until: Option<Instant>,
    resume_timeout: Duration,
    stall_limit: Duration,
}

pub(crate) enum BatchEvent<'a> {
    ReleaseResident { wired: u64, vision: u64, added_host_cache: u64 },
    TryGrow { grant_id: u64, more: Memory },
    /// A paused long prefill lane was spilled to disk and its lease released (or detached for handoff).
    LaneSuspended {
        grant_id: Option<u64>,
        suspended_id: u64,
        single_handoff: Option<(Memory, bool)>,
    },
    /// An in-flight async suspend ended without suspending (failed, timed out, cancelled, or stalled).
    LaneSuspendAborted { lane_id: LaneId },
    /// A suspended lane was removed without resuming (cancelled, stalled, or shutdown).
    SuspendedDropped { suspended_id: u64 },
    /// Try to re-acquire an active lease before reading a suspended lane back from disk.
    TryAcquireResume {
        suspended_id: u64,
        memory: Memory,
        out: &'a mut Option<Lease>,
    },
    /// A finished or retired multi-model lane released its admission grant synchronously.
    GrantReleased { grant_id: u64 },
}

pub(crate) struct FailedJoin {
    pub(crate) grant_id: u64,
    link: Link,
    event: SemanticEvent,
    fault: Fault,
}

impl FailedJoin {
    pub(crate) fn finish(mut self) {
        self.link.finish(self.event, Some(self.fault), 0, None);
    }
}

impl TextBatch {
    pub(crate) fn new(device: Box<dyn Device>, stall_limit: Duration) -> Self {
        Self {
            engine: TextEngine::new(device),
            hosts: BTreeMap::new(),
            retained_leases: BTreeMap::new(),
            retired_leases: Vec::new(),
            suspended: VecDeque::new(),
            suspending: BTreeMap::new(),
            resuming: BTreeMap::new(),
            wake: None,
            next_suspended_id: 0,
            suspend_min_tokens: DEFAULT_SUSPEND_MIN_TOKENS,
            resume_backoff_until: None,
            resume_timeout: stall_limit,
            stall_limit,
        }
    }

    pub(crate) fn set_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.wake = Some(wake);
    }

    pub(crate) fn set_suspend_min_tokens(&mut self, min_tokens: u64) {
        self.suspend_min_tokens = min_tokens;
    }

    pub(crate) fn set_resume_timeout(&mut self, timeout: Duration) {
        self.resume_timeout = timeout;
    }

    pub(crate) fn has_active_hosts(&self) -> bool {
        !self.hosts.is_empty() || !self.resuming.is_empty() || !self.suspending.is_empty()
    }

    pub(crate) fn has_suspending(&self) -> bool {
        !self.suspending.is_empty()
    }

    pub(crate) fn has_spillable_paused_lane(&self) -> bool {
        self.has_spillable_paused_lane_skipping(None)
    }

    pub(crate) fn has_spillable_paused_lane_skipping(
        &self,
        skip: Option<&std::collections::BTreeSet<LaneId>>,
    ) -> bool {
        if self.hosts.is_empty() {
            return false;
        }
        self.engine
            .suspend_candidates(None, self.suspend_min_tokens)
            .into_iter()
            .any(|(id, _)| {
                !self.suspending.contains_key(&id)
                    && skip.is_none_or(|set| !set.contains(&id))
                    && self
                        .hosts
                        .get(&id)
                        .is_some_and(|host| !host.closed && !host.link.cancelled())
            })
    }

    pub(crate) fn host_cache_memory(&self) -> Option<(u64, u64)> {
        self.engine.host_cache_memory()
    }

    pub(crate) fn resident_weight_bytes(&self) -> Option<u64> {
        self.engine.resident_weight_bytes()
    }

    pub(crate) fn streamed_table_bytes(&self) -> u64 {
        self.engine.streamed_table_bytes()
    }

    pub(crate) fn idle(&self) -> bool {
        self.hosts.is_empty()
            && self.retained_leases.is_empty()
            && self.suspended.is_empty()
            && self.suspending.is_empty()
            && self.resuming.is_empty()
    }

    /// Clean up all suspended, suspending, and resuming lanes and retired state on shutdown.
    /// Returns the exact suspended ids dropped.
    pub(crate) fn shutdown(&mut self) -> Vec<u64> {
        let mut dropped = Vec::new();
        while let Some((lane_id, entry)) = self.suspending.pop_first() {
            entry.cancel.store(true, std::sync::atomic::Ordering::Release);
            drop(entry.rx);
            self.engine.abort_suspend_lane(lane_id, false);
            let _ = self.engine.release(lane_id);
            if let Some(mut host) = self.hosts.remove(&lane_id) {
                drop(host.lease);
                host.run.interrupt();
                let fault = Fault::new("device_unavailable", "The server is shutting down");
                let event = failed(&fault);
                host.link.finish(event, Some(fault), 0, None);
            }
        }
        while let Some((_, mut entry)) = self.resuming.pop_first() {
            entry.cancel.store(true, std::sync::atomic::Ordering::Release);
            drop(entry.rx);
            drop(entry.lease);
            entry.host.run.interrupt();
            let fault = Fault::new("device_unavailable", "The server is shutting down");
            let event = failed(&fault);
            entry.host.link.finish(event, Some(fault), 0, None);
        }
        while let Some(mut host) = self.suspended.pop_front() {
            dropped.push(host.suspended_id);
            host.run.interrupt();
            let fault = Fault::new("device_unavailable", "The server is shutting down");
            let event = failed(&fault);
            host.link.finish(event, Some(fault), 0, None);
        }
        self.release_retired("shutdown");
        dropped
    }

    /// Spill one eligible paused long prefill lane to disk, sorted by occupied wired KV
    /// descending. On devices that support 2-phase suspend, Phase 1 queues the snapshot into
    /// the write-behind ring and runs disk durability verification off the device thread.
    #[cfg(test)]
    pub(crate) fn suspend_paused_for_pressure(
        &mut self,
        exclude: Option<LaneId>,
        deadline: Instant,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) -> SuspendAttempt {
        self.suspend_paused_inner(exclude, None, false, true, deadline, on_event)
    }

    /// Spill one eligible paused long prefill lane to disk while skipping any lane already
    /// attempted and failed in the active pressure spill transaction.
    pub(crate) fn suspend_paused_for_pressure_skipping(
        &mut self,
        skip: &std::collections::BTreeSet<LaneId>,
        deadline: Instant,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) -> SuspendAttempt {
        self.suspend_paused_inner(None, Some(skip), false, true, deadline, on_event)
    }

    /// Spill one eligible paused long prefill lane to disk and detach its single-model lease
    /// so the caller can release and re-reserve atomically under one lock.
    pub(crate) fn suspend_paused_for_single_handoff(
        &mut self,
        deadline: Instant,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) -> usize {
        usize::from(
            self.suspend_paused_inner(None, None, true, false, deadline, on_event)
                == SuspendAttempt::Suspended,
        )
    }

    fn suspend_paused_inner(
        &mut self,
        exclude: Option<LaneId>,
        skip: Option<&std::collections::BTreeSet<LaneId>>,
        detach_single_lease: bool,
        allow_async: bool,
        deadline: Instant,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) -> SuspendAttempt {
        let mut candidates = self.engine.suspend_candidates(exclude, self.suspend_min_tokens);
        candidates.retain(|(id, _)| {
            !self.suspending.contains_key(id)
                && skip.is_none_or(|set| !set.contains(id))
                && self
                    .hosts
                    .get(id)
                    .is_some_and(|host| !host.closed && !host.link.cancelled())
        });
        candidates.sort_by(|(a_id, a_toks), (b_id, b_toks)| {
            let a_wired = self.hosts.get(a_id).map_or(0, |host| host.lease.memory().wired);
            let b_wired = self.hosts.get(b_id).map_or(0, |host| host.lease.memory().wired);
            b_wired
                .cmp(&a_wired)
                .then_with(|| b_toks.cmp(a_toks))
                .then_with(|| a_id.cmp(b_id))
        });
        let use_async = allow_async && !detach_single_lease && self.engine.supports_async_suspend();
        for (victim_id, _) in candidates {
            if Instant::now() >= deadline {
                break;
            }
            if use_async {
                match self.engine.begin_suspend_lane(victim_id, deadline) {
                    Ok(Some(prepared)) => {
                        let (tx, rx) = std::sync::mpsc::sync_channel::<SuspendVerifyOutcome>(1);
                        let ready = Arc::new(AtomicBool::new(false));
                        let cancel = Arc::new(AtomicBool::new(false));
                        let wake = self.wake.clone();
                        let bg_ready = Arc::clone(&ready);
                        let bg_cancel = Arc::clone(&cancel);
                        let verify = prepared.verify;
                        std::thread::spawn(move || {
                            struct SignalOnExit {
                                ready: Arc<AtomicBool>,
                                wake: Option<Arc<dyn Fn() + Send + Sync>>,
                            }
                            impl Drop for SignalOnExit {
                                fn drop(&mut self) {
                                    self.ready.store(true, std::sync::atomic::Ordering::Release);
                                    if let Some(wake) = &self.wake {
                                        wake();
                                    }
                                }
                            }
                            let _signal = SignalOnExit {
                                ready: bg_ready,
                                wake,
                            };
                            if bg_cancel.load(std::sync::atomic::Ordering::Acquire) {
                                return;
                            }
                            let outcome = verify(Arc::clone(&bg_cancel));
                            if bg_cancel.load(std::sync::atomic::Ordering::Acquire) {
                                return;
                            }
                            let _ = tx.send(outcome);
                        });
                        self.suspending.insert(
                            victim_id,
                            SuspendingHost {
                                device: prepared.state,
                                rx,
                                ready,
                                cancel,
                            },
                        );
                        return SuspendAttempt::PendingAsync;
                    }
                    Ok(None) | Err(_) => {
                        if Instant::now() >= deadline {
                            break;
                        }
                    }
                }
                continue;
            }
            match self.engine.suspend_lane(victim_id, deadline) {
                Ok(Some(state)) => {
                    let Some(mut host) = self.hosts.remove(&victim_id) else {
                        continue;
                    };
                    let memory = host.lease.memory();
                    let grant_id = host.lease.take_multi_grant();
                    let single_handoff = if detach_single_lease {
                        host.lease.detach_for_handoff()
                    } else {
                        None
                    };
                    drop(host.lease);
                    self.next_suspended_id += 1;
                    let suspended_id = self.next_suspended_id;
                    self.suspended.push_back(SuspendedHost {
                        suspended_id,
                        suspended_at: Instant::now(),
                        run: host.run,
                        link: host.link,
                        budget: host.budget,
                        reserved: host.reserved,
                        memory,
                        opened: host.opened,
                        engine_constraint: host.engine_constraint,
                        stalled_since: host.stalled_since,
                        generated: host.generated,
                        prefill_at: host.prefill_at,
                        state,
                    });
                    self.resume_backoff_until = None;
                    let _ = on_event(BatchEvent::LaneSuspended {
                        grant_id,
                        suspended_id,
                        single_handoff,
                    });
                    return SuspendAttempt::Suspended;
                }
                Ok(None) | Err(_) => {
                    if Instant::now() >= deadline {
                        break;
                    }
                }
            }
        }
        SuspendAttempt::None
    }

    fn poll_suspending(&mut self, on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>) {
        if self.suspending.is_empty() {
            return;
        }
        let now = Instant::now();
        let ids: Vec<LaneId> = self.suspending.keys().copied().collect();
        for lane_id in ids {
            let Some(host) = self.hosts.get_mut(&lane_id) else {
                if let Some(entry) = self.suspending.remove(&lane_id) {
                    entry.cancel.store(true, std::sync::atomic::Ordering::Release);
                    drop(entry.rx);
                    self.engine.abort_suspend_lane(lane_id, false);
                }
                let _ = on_event(BatchEvent::LaneSuspendAborted { lane_id });
                continue;
            };
            if host.link.cancelled() {
                if let Some(entry) = self.suspending.remove(&lane_id) {
                    entry.cancel.store(true, std::sync::atomic::Ordering::Release);
                    drop(entry.rx);
                }
                self.engine.abort_suspend_lane(lane_id, false);
                let terminal = self.hosts.get_mut(&lane_id).unwrap().run.interrupt();
                self.end(lane_id, terminal, on_event);
                let _ = on_event(BatchEvent::LaneSuspendAborted { lane_id });
                continue;
            }
            if host.link.can_flush() {
                host.link.flush();
                if host.link.pending.is_empty() {
                    host.stalled_since = None;
                }
            }
            if host
                .stalled_since
                .is_some_and(|since| now.duration_since(since) >= self.stall_limit)
            {
                if let Some(entry) = self.suspending.remove(&lane_id) {
                    entry.cancel.store(true, std::sync::atomic::Ordering::Release);
                    drop(entry.rx);
                }
                self.engine.abort_suspend_lane(lane_id, false);
                self.hosts.get_mut(&lane_id).unwrap().run.interrupt();
                self.end_fault(
                    lane_id,
                    Fault::new("client_stalled", "The client stopped reading events"),
                    on_event,
                );
                let _ = on_event(BatchEvent::LaneSuspendAborted { lane_id });
                continue;
            }
            let outcome = {
                let Some(entry) = self.suspending.get_mut(&lane_id) else {
                    continue;
                };
                match entry.rx.try_recv() {
                    Err(std::sync::mpsc::TryRecvError::Empty) => continue,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => Ok(false),
                    Ok(res) => res,
                }
            };
            let entry = self.suspending.remove(&lane_id).unwrap();
            match outcome {
                Ok(true) => {
                    let Some(state) = self.engine.finish_suspend_lane(lane_id, entry.device) else {
                        continue;
                    };
                    let Some(mut host) = self.hosts.remove(&lane_id) else {
                        continue;
                    };
                    let memory = host.lease.memory();
                    let grant_id = host.lease.take_multi_grant();
                    drop(host.lease);
                    self.next_suspended_id += 1;
                    let suspended_id = self.next_suspended_id;
                    self.suspended.push_back(SuspendedHost {
                        suspended_id,
                        suspended_at: Instant::now(),
                        run: host.run,
                        link: host.link,
                        budget: host.budget,
                        reserved: host.reserved,
                        memory,
                        opened: host.opened,
                        engine_constraint: host.engine_constraint,
                        stalled_since: host.stalled_since,
                        generated: host.generated,
                        prefill_at: host.prefill_at,
                        state,
                    });
                    self.resume_backoff_until = None;
                    let _ = on_event(BatchEvent::LaneSuspended {
                        grant_id,
                        suspended_id,
                        single_handoff: None,
                    });
                }
                Ok(false) | Err(_) => {
                    entry.cancel.store(true, std::sync::atomic::Ordering::Release);
                    self.engine.abort_suspend_lane(lane_id, true);
                    let _ = on_event(BatchEvent::LaneSuspendAborted { lane_id });
                }
            }
        }
    }

    pub(crate) fn poll_suspended_ids_now(
        &mut self,
        ids: &[u64],
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        self.cleanup_suspended(on_event);
        for &target_id in ids.iter().rev() {
            let Some(idx) = self
                .suspended
                .iter()
                .position(|host| host.suspended_id == target_id)
            else {
                continue;
            };
            let _ = self.resume_suspended_at(idx, false, on_event);
        }
    }

    fn cleanup_suspended(&mut self, on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>) {
        // Flush recovered readers first, then drop cancelled or stall-expired suspended
        // requests without touching disk.
        let now = Instant::now();
        let mut i = 0;
        while i < self.suspended.len() {
            if self.suspended[i].link.cancelled() {
                let mut host = self.suspended.remove(i).unwrap();
                let suspended_id = host.suspended_id;
                let terminal = host.run.interrupt();
                host.link.finish(terminal, None, 0, None);
                let _ = on_event(BatchEvent::SuspendedDropped { suspended_id });
                continue;
            }
            if self.suspended[i].link.can_flush() {
                self.suspended[i].link.flush();
                if self.suspended[i].link.pending.is_empty() {
                    self.suspended[i].stalled_since = None;
                }
            }
            if self.suspended[i]
                .stalled_since
                .is_some_and(|since| now.duration_since(since) >= self.stall_limit)
            {
                let mut host = self.suspended.remove(i).unwrap();
                let suspended_id = host.suspended_id;
                host.run.interrupt();
                let fault = Fault::new("client_stalled", "The client stopped reading events");
                let event = failed(&fault);
                host.link.finish(event, Some(fault), 0, None);
                let _ = on_event(BatchEvent::SuspendedDropped { suspended_id });
            } else if now.duration_since(self.suspended[i].suspended_at) >= self.resume_timeout {
                let mut host = self.suspended.remove(i).unwrap();
                let suspended_id = host.suspended_id;
                host.run.interrupt();
                let fault = Fault::new(
                    "memory_pressure",
                    "The suspended request timed out waiting for memory headroom to resume",
                );
                let event = failed(&fault);
                host.link.finish(event, Some(fault), 0, None);
                let _ = on_event(BatchEvent::SuspendedDropped { suspended_id });
            } else {
                i += 1;
            }
        }
    }

    fn poll_resuming(&mut self, on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>) {
        if self.resuming.is_empty() {
            return;
        }
        let now = Instant::now();
        let ids: Vec<u64> = self.resuming.keys().copied().collect();
        for suspended_id in ids {
            let Some(entry) = self.resuming.get_mut(&suspended_id) else {
                continue;
            };
            if entry.host.link.cancelled() {
                let mut entry = self.resuming.remove(&suspended_id).unwrap();
                entry.cancel.store(true, std::sync::atomic::Ordering::Release);
                drop(entry.rx);
                self.release_lease(entry.lease, on_event);
                let terminal = entry.host.run.interrupt();
                entry.host.link.finish(terminal, None, 0, None);
                continue;
            }
            if entry.host.link.can_flush() {
                entry.host.link.flush();
                if entry.host.link.pending.is_empty() {
                    entry.host.stalled_since = None;
                }
            }
            if entry
                .host
                .stalled_since
                .is_some_and(|since| now.duration_since(since) >= self.stall_limit)
            {
                let mut entry = self.resuming.remove(&suspended_id).unwrap();
                entry.cancel.store(true, std::sync::atomic::Ordering::Release);
                drop(entry.rx);
                self.release_lease(entry.lease, on_event);
                entry.host.run.interrupt();
                let fault = Fault::new("client_stalled", "The client stopped reading events");
                let event = failed(&fault);
                entry.host.link.finish(event, Some(fault), 0, None);
                continue;
            }
            if now.duration_since(entry.host.suspended_at) >= self.resume_timeout {
                let mut entry = self.resuming.remove(&suspended_id).unwrap();
                entry.cancel.store(true, std::sync::atomic::Ordering::Release);
                drop(entry.rx);
                self.release_lease(entry.lease, on_event);
                entry.host.run.interrupt();
                let fault = Fault::new(
                    "memory_pressure",
                    "The suspended request timed out waiting for memory headroom to resume",
                );
                let event = failed(&fault);
                entry.host.link.finish(event, Some(fault), 0, None);
                continue;
            }
            match entry.rx.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    let mut entry = self.resuming.remove(&suspended_id).unwrap();
                    entry.cancel.store(true, std::sync::atomic::Ordering::Release);
                    self.release_lease(entry.lease, on_event);
                    entry.host.run.interrupt();
                    let fault = Fault::internal();
                    let event = failed(&fault);
                    entry.host.link.finish(event, Some(fault), 0, None);
                }
                Ok(Err(error)) => {
                    let mut entry = self.resuming.remove(&suspended_id).unwrap();
                    self.release_lease(entry.lease, on_event);
                    entry.host.run.interrupt();
                    let fault = text_fault(error);
                    let event = failed(&fault);
                    entry.host.link.finish(event, Some(fault), 0, None);
                }
                Ok(Ok(restored)) => {
                    let entry = self.resuming.remove(&suspended_id).unwrap();
                    self.finish_resumed_host(entry.host, entry.lease, Some(restored), on_event);
                }
            }
        }
    }

    fn finish_resumed_host(
        &mut self,
        mut host: SuspendedHost,
        lease: Lease,
        prepared: Option<Option<vesperforge::session_cache::Restored>>,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        let before_cache = self.engine.host_cache_memory().map_or(0, |(limit, _)| limit);
        let outcome = match prepared {
            Some(restored) => {
                self.engine
                    .resume_lane_prepared(host.state, restored, Some(host.reserved as usize))
            }
            None => self.engine.resume_lane(host.state, Some(host.reserved as usize)),
        };
        self.drop_retired_leases();
        let evicted = self.engine.take_evicted_table_bytes();
        let after_cache = self.engine.host_cache_memory().map_or(0, |(limit, _)| limit);
        let added_host_cache = after_cache.saturating_sub(before_cache);
        if evicted > 0 || added_host_cache > 0 {
            let _ = on_event(BatchEvent::ReleaseResident {
                vision: 0,
                wired: evicted,
                added_host_cache,
            });
        }
        match outcome {
            Ok((id, resumed_opened)) => {
                // Keep the request's original external cache usage (`host.opened`) so internal
                // checkpoint resume never inflates external `cached_tokens` / `prefill_tokens`.
                let opened = if resumed_opened.cached_tokens == 0 && host.opened.cached_tokens > 0 {
                    host.run.snapshot_miss();
                    Opened::default()
                } else {
                    host.opened
                };
                self.hosts.insert(
                    id,
                    Host {
                        run: host.run,
                        link: host.link,
                        budget: host.budget,
                        lease,
                        reserved: host.reserved,
                        opened,
                        closed: false,
                        engine_constraint: host.engine_constraint,
                        retained_cohort: None,
                        retired_state: false,
                        stalled_since: host.stalled_since,
                        generated: host.generated,
                        prefill_at: host.prefill_at,
                        first_token_at: None,
                        finished_at: None,
                        decode_progress: DecodeProgressThrottle::default(),
                    },
                );
            }
            Err(error) => {
                self.release_lease(lease, on_event);
                host.run.interrupt();
                let fault = text_fault(error);
                let event = failed(&fault);
                host.link.finish(event, Some(fault), 0, None);
            }
        }
    }

    fn resume_suspended_at(
        &mut self,
        idx: usize,
        allow_async: bool,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) -> bool {
        let suspended_id = self.suspended[idx].suspended_id;
        let memory = self.suspended[idx].memory;
        let mut acquired = None;
        let _ = on_event(BatchEvent::TryAcquireResume {
            suspended_id,
            memory,
            out: &mut acquired,
        });
        let Some(lease) = acquired else {
            return false;
        };
        self.resume_backoff_until = None;
        let host = self.suspended.remove(idx).unwrap();
        if allow_async && let Some(prep) = self.engine.prepare_resume(&host.state.device) {
            let (tx, rx) = std::sync::mpsc::sync_channel::<ResumePrepOutcome>(1);
            let ready = Arc::new(AtomicBool::new(false));
            let cancel = Arc::new(AtomicBool::new(false));
            let wake = self.wake.clone();
            let bg_ready = Arc::clone(&ready);
            let bg_cancel = Arc::clone(&cancel);
            std::thread::spawn(move || {
                struct SignalOnExit {
                    ready: Arc<AtomicBool>,
                    wake: Option<Arc<dyn Fn() + Send + Sync>>,
                }
                impl Drop for SignalOnExit {
                    fn drop(&mut self) {
                        self.ready.store(true, std::sync::atomic::Ordering::Release);
                        if let Some(wake) = &self.wake {
                            wake();
                        }
                    }
                }
                let _signal = SignalOnExit {
                    ready: bg_ready,
                    wake,
                };
                if bg_cancel.load(std::sync::atomic::Ordering::Acquire) {
                    return;
                }
                let outcome = prep();
                if bg_cancel.load(std::sync::atomic::Ordering::Acquire) {
                    drop(outcome);
                    return;
                }
                if let Err(err) = tx.send(outcome) {
                    drop(err.0);
                }
            });
            self.resuming.insert(
                suspended_id,
                ResumingHost {
                    host,
                    lease,
                    rx,
                    ready,
                    cancel,
                },
            );
            return true;
        }
        self.finish_resumed_host(host, lease, None, on_event);
        true
    }

    fn poll_suspended(&mut self, on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>) {
        self.cleanup_suspended(on_event);
        // Resume suspended lanes in fair `queued_at` order only after acquiring a fresh lease.
        while !self.suspended.is_empty() {
            let Some((idx, _)) = self
                .suspended
                .iter()
                .enumerate()
                .min_by_key(|(_, host)| host.link.queued_at)
            else {
                break;
            };
            if !self.resume_suspended_at(idx, true, on_event) {
                self.resume_backoff_until = Some(Instant::now() + Duration::from_millis(2));
                break;
            }
        }
    }

    pub(crate) fn set_stall_limit(&mut self, limit: Duration) {
        self.stall_limit = limit;
    }

    pub(crate) fn unload(&mut self) -> std::result::Result<(), String> {
        if !self.idle() {
            return Err("text model still has active, suspending, resuming, or suspended lanes".into());
        }
        self.engine.unload()
    }

    pub(crate) fn vision_resident_bytes(&self) -> u64 {
        self.engine.vision_resident_bytes()
    }

    pub(crate) fn unloaded_vision_bytes(&self, lane: &TextLane) -> u64 {
        self.engine.unloaded_vision_bytes(&lane.prepared.lane.open)
    }

    pub(crate) fn evict_idle_vision(&mut self, idle_for: Duration) -> u64 {
        self.engine.evict_idle_vision(idle_for)
    }

    pub(crate) fn evict_tables_only(&mut self) -> u64 {
        self.engine.evict_tables_only()
    }

    pub(crate) fn evict_streamable(&mut self) -> u64 {
        self.engine.evict()
    }

    pub(crate) fn join(&mut self, lane: TextLane, mut lease: Lease, vision_reserve: u64) -> (u64, u64, Option<FailedJoin>) {
        let TextLane { prepared: PreparedText { lane, budget, run, .. }, reserved, mut link } = lane;
        let initial_constraint = run.constraint();
        lease.activate();
        let before_cache = self.engine.host_cache_memory().map_or(0, |(limit, _)| limit);
        let before_vision = self.engine.vision_resident_bytes();
        let outcome = self.engine.admit(lane);
        let added_vision = self.engine.vision_resident_bytes().saturating_sub(before_vision);
        lease.settle_vision(vision_reserve, added_vision);
        self.drop_retired_leases();
        let evicted = self.engine.take_evicted_table_bytes();
        let after_cache = self.engine.host_cache_memory().map_or(0, |(limit, _)| limit);
        let added_host_cache = after_cache.saturating_sub(before_cache);
        let failed_join = match outcome {
            Ok((id, opened)) => {
                let engine_constraint = initial_constraint.is_some();
                if let Some(constraint) = initial_constraint {
                    self.engine.set_constraint(id, Some(constraint));
                }
                let host = Host {
                    run,
                    link,
                    budget,
                    lease,
                    reserved,
                    opened,
                    closed: false,
                    engine_constraint,
                    retained_cohort: None,
                    retired_state: false,
                    stalled_since: None,
                    generated: 0,
                    prefill_at: None,
                    first_token_at: None,
                    finished_at: None,
                    decode_progress: DecodeProgressThrottle::default(),
                };
                self.hosts.insert(id, host);
                None
            }
            Err(error) => {
                let fault = text_fault(error);
                let event = failed(&fault);
                let grant_id = lease.take_multi_grant();
                drop(lease);
                if let Some(grant_id) = grant_id {
                    Some(FailedJoin {
                        grant_id,
                        link,
                        event,
                        fault,
                    })
                } else {
                    link.finish(event, Some(fault), 0, None);
                    None
                }
            }
        };
        (evicted, added_host_cache, failed_join)
    }

    pub(crate) fn class(&self) -> WorkClass {
        if self.engine.decoding() { WorkClass::TextDecodeTick } else { WorkClass::TextPrefillSlice }
    }

    pub(crate) fn cancelled(&self) -> bool {
        self.hosts.values().any(|host| host.link.cancelled())
            || self.suspended.iter().any(|host| host.link.cancelled())
            || self.resuming.values().any(|entry| entry.host.link.cancelled())
    }

    pub(crate) fn runnable(&self) -> bool {
        let now = Instant::now();
        self.engine.has_work()
            || self
                .suspending
                .values()
                .any(|entry| entry.ready.load(std::sync::atomic::Ordering::Acquire))
            || self.resuming.values().any(|entry| {
                entry.ready.load(std::sync::atomic::Ordering::Acquire)
                    || entry.host.link.cancelled()
                    || entry.host.link.can_flush()
                    || entry
                        .host
                        .stalled_since
                        .is_some_and(|since| now.duration_since(since) >= self.stall_limit)
                    || now.duration_since(entry.host.suspended_at) >= self.resume_timeout
            })
            || self.suspended.iter().any(|host| {
                host.link.cancelled()
                    || host.link.can_flush()
                    || host
                        .stalled_since
                        .is_some_and(|since| now.duration_since(since) >= self.stall_limit)
                    || now.duration_since(host.suspended_at) >= self.resume_timeout
            })
            || (!self.suspended.is_empty()
                && !self.engine.has_work()
                && self.resume_backoff_until.is_none_or(|until| now >= until))
            || self.hosts.values().any(|host| {
                host.link.cancelled()
                    || host.link.can_flush()
                    || host.stalled_since.is_some_and(|since| now.duration_since(since) >= self.stall_limit)
            })
    }

    /// Run one tick. `waiting` reports submissions that the device thread has not taken yet. A
    /// long prefill step can stop early for them. Any prefill step stops for a request that is
    /// cancelled meanwhile.
    pub(crate) fn tick(
        &mut self, waiting: impl Fn() -> bool, mut on_event: impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        self.poll_resuming(&mut on_event);
        self.poll_suspended(&mut on_event);
        self.poll_suspending(&mut on_event);
        let ids: Vec<LaneId> = self.hosts.keys().copied().collect();
        for id in ids {
            if !self.hosts.contains_key(&id) || self.suspending.contains_key(&id) {
                continue;
            }
            self.boundary(id, &mut on_event);
        }
        let tick_at = Instant::now();
        let before_cache = self.engine.host_cache_memory().map_or(0, |(limit, _)| limit);
        let hosts = &self.hosts;
        let events = self.engine.tick_until(Interrupts {
            arrived: &waiting,
            cancelled: &|| hosts.values().any(|host| host.link.cancelled()),
        });
        for lane in self.engine.paused() {
            if let Some(host) = self.hosts.get_mut(&lane) {
                host.prefill_at.get_or_insert(tick_at);
            }
        }
        let after_cache = self.engine.host_cache_memory().map_or(0, |(limit, _)| limit);
        let _ = on_event(BatchEvent::ReleaseResident {
            vision: 0,
            wired: self.engine.take_evicted_table_bytes(),
            added_host_cache: after_cache.saturating_sub(before_cache),
        });
        for event in events {
            match event {
                text_engine::Event::Prefilled { lane, completed, total } => {
                    let Some(host) = self.hosts.get_mut(&lane).filter(|host| !host.closed) else { continue };
                    let prefill_at = *host.prefill_at.get_or_insert(tick_at);
                    if host.link.progress {
                        let elapsed_ms = Instant::now().saturating_duration_since(prefill_at).as_secs_f64() * 1000.0;
                        let pushed = host.link.push_stream(vec![StreamEvent::PrefillProgress {
                            completed,
                            total,
                            cached_tokens: host.opened.cached_tokens as u64,
                            elapsed_ms,
                        }]);
                        if let Err(fault) = pushed {
                            host.run.interrupt();
                            self.end_fault(lane, fault, &mut on_event);
                        }
                    }
                }
                text_engine::Event::Started { lane, token } => {
                    let Some(host) = self.hosts.get_mut(&lane) else { continue };
                    host.prefill_at.get_or_insert(tick_at);
                    let now = Instant::now();
                    host.first_token_at = Some(now);
                    host.decode_progress.note_started(now);
                    host.generated += 1;
                    let step = host.run.start(host.opened, token);
                    self.apply(lane, step, &mut on_event);
                }
                text_engine::Event::Tokens { lane, tokens } => {
                    for token in tokens {
                        let Some(host) = self.hosts.get_mut(&lane).filter(|host| !host.closed) else { break };
                        host.generated += 1;
                        let step = host.run.accept(token);
                        self.apply(lane, step, &mut on_event);
                    }
                    if let Some(host) = self.hosts.get_mut(&lane).filter(|host| !host.closed && host.link.progress)
                        && let Some((generated_tokens, elapsed_ms)) =
                            host.decode_progress.poll(host.generated, Instant::now())
                    {
                        let pushed = host.link.push_stream(vec![StreamEvent::DecodeProgress {
                            generated_tokens,
                            elapsed_ms,
                        }]);
                        if let Err(fault) = pushed {
                            host.run.interrupt();
                            self.end_fault(lane, fault, &mut on_event);
                        }
                    }
                }
                text_engine::Event::SnapshotMiss { lane } => {
                    if let Some(host) = self.hosts.get_mut(&lane) {
                        host.opened = Opened::default();
                        host.run.snapshot_miss();
                    }
                }
                text_engine::Event::RestartRequiresMonolithic { lane } => {
                    self.upgrade_to_monolithic_restart(lane, &mut on_event);
                }
                text_engine::Event::Captured { lane, tip } => {
                    if let Some(host) = self.hosts.get_mut(&lane) {
                        host.run.captured(tip);
                    }
                }
                text_engine::Event::Failed { lane, error } => {
                    eprintln!("vesperforge serve: text lane failed: {error}");
                    if let Some(mut host) = self.hosts.remove(&lane) {
                        host.run.interrupt();
                        let fault = text_fault(error);
                        let event = failed(&fault);
                        if let Some(cohort) = self
                            .engine
                            .take_retained_cohort(lane)
                            .or(host.retained_cohort)
                            .filter(|&cohort| self.engine.cohort_active(cohort))
                        {
                            self.retained_leases.entry(cohort).or_default().push(host.lease);
                        } else if self.engine.take_retired(lane) || host.retired_state {
                            self.retire_lease(host.lease, &mut on_event);
                        } else {
                            self.release_lease(host.lease, &mut on_event);
                        }
                        self.release_drained_cohorts(&mut on_event);
                        host.link.finish(event, Some(fault), 0, None);
                    }
                }
            }
        }
        self.release_drained_cohorts(&mut on_event);
        self.engine.settle();
        self.drop_retired_leases();
    }

    /// Whether the underlying device still retains retired lane state.
    pub(crate) fn holds_retired(&self) -> bool {
        self.engine.holds_retired()
    }

    /// Free the device state of lanes that ended. Call before other work uses the device.
    pub(crate) fn release_retired(&mut self, reason: &'static str) {
        self.engine.release_retired(reason);
        self.drop_retired_leases();
    }

    fn release_lease(
        &mut self,
        mut lease: Lease,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        let grant_id = lease.take_multi_grant();
        drop(lease);
        if let Some(grant_id) = grant_id {
            let _ = on_event(BatchEvent::GrantReleased { grant_id });
        }
    }

    fn retire_lease(
        &mut self,
        mut lease: Lease,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        if self.engine.holds_retired() {
            let grant_id = lease.take_multi_grant();
            lease.retire();
            self.retired_leases.push(lease);
            if let Some(grant_id) = grant_id {
                let _ = on_event(BatchEvent::GrantReleased { grant_id });
            }
        } else {
            self.release_lease(lease, on_event);
        }
    }

    fn drop_retired_leases(&mut self) {
        if !self.engine.holds_retired() {
            self.retired_leases.clear();
        }
    }

    /// Work on one lane between ticks.
    fn boundary(&mut self, id: LaneId, on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>) {
        let Some(host) = self.hosts.get_mut(&id) else {
            return;
        };
        if host.link.cancelled() {
            let terminal = host.run.interrupt();
            return self.end(id, terminal, on_event);
        }
        host.link.flush();
        if host.link.pending.is_empty()
            && let Some(terminal) = host.link.pending_terminal.take()
        {
            return self.end(id, terminal, on_event);
        }
        let stalled = !host.link.pending.is_empty();
        let now = Instant::now();
        if !stalled {
            host.stalled_since = None;
        } else if now.duration_since(*host.stalled_since.get_or_insert(now)) >= self.stall_limit {
            host.run.interrupt();
            return self.end_fault(
                id,
                Fault::new("client_stalled", "The client stopped reading events"),
                on_event,
            );
        }
        self.engine.set_stalled(id, stalled);
        if let Err(fault) = self.grow(id, on_event) {
            let host = self.hosts.get_mut(&id).expect("lane host");
            let step = if fault.code == "memory_pressure" {
                host.run.finish_on_memory_pressure(fault)
            } else {
                Err(fault)
            };
            self.apply(id, step, on_event);
        }
    }

    /// Reserve the next step of memory before the lane outgrows its lease. A full budget
    /// first frees the state of lanes that ended, then streamable resident tables, then
    /// spills eligible paused long prefills to disk, and finally ends the lane.
    fn grow(&mut self, id: LaneId, on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>) -> Result<()> {
        let Some(tokens) = self.engine.tokens(id) else { return Ok(()) };
        let host = self.hosts.get_mut(&id).expect("lane host");
        // A verified MTP pair commits two tokens in one tick. Copy rows past the pair take only
        // the context the lease already covers (the lane's context limit follows it).
        let next = tokens.saturating_add(2).min(host.budget.max_tokens);
        if next <= host.reserved {
            return Ok(());
        }
        let reserve = host.budget.reserve(next);
        let project = |tokens| host.budget.memory(tokens)
            .ok_or_else(|| Fault::new("memory_pressure", "The memory projection is too large"));
        let current = project(host.reserved)?;
        let projected = project(reserve)?;
        let more = Memory {
            wired: projected.wired - current.wired,
            peak: projected.peak - current.peak,
        };
        self.grow_lease(id, more, on_event)?;
        self.engine.set_context_limit(id, reserve as usize).map_err(text_fault)?;
        self.hosts.get_mut(&id).expect("lane host").reserved = reserve;
        Ok(())
    }

    /// Top up `id`'s memory lease by `more`, using the full reclaim ladder (retired lanes,
    /// streamable resident tables, and spilling eligible paused long prefills to disk).
    fn grow_lease(
        &mut self,
        id: LaneId,
        more: Memory,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        if more.wired == 0 && more.peak == 0 {
            return Ok(());
        }
        let try_grow = |host: &mut Host, on_event: &mut dyn FnMut(BatchEvent<'_>) -> Result<()>| {
            if let Some(grant_id) = host.lease.multi_grant_id() {
                host.lease
                    .grow_via(more, |m| on_event(BatchEvent::TryGrow { grant_id, more: m }))
            } else {
                host.lease.grow(more)
            }
        };
        let host = self.hosts.get_mut(&id).expect("lane host");
        let mut grown = try_grow(host, on_event);
        if grown.is_err() && self.engine.holds_retired() {
            self.engine.release_retired("memory");
            self.retired_leases.clear();
            let host = self.hosts.get_mut(&id).expect("lane host");
            grown = try_grow(host, on_event);
        }
        if grown.is_err() {
            let before_cache = self.engine.host_cache_memory().map_or(0, |(limit, _)| limit);
            let before_vision = self.engine.vision_resident_bytes();
            let freed = self.engine.evict();
            let vision = before_vision.saturating_sub(self.engine.vision_resident_bytes());
            let after_cache = self.engine.host_cache_memory().map_or(0, |(limit, _)| limit);
            let added_host_cache = after_cache.saturating_sub(before_cache);
            let released_host = self
                .hosts
                .get(&id)
                .expect("lane host")
                .lease
                .update_host_cache_memory(self.engine.host_cache_memory());
            if freed > 0 || added_host_cache > 0 {
                let _ = on_event(BatchEvent::ReleaseResident {
                    wired: freed.saturating_sub(vision),
                    vision,
                    added_host_cache,
                });
            }
            if freed > 0 || released_host {
                let host = self.hosts.get_mut(&id).expect("lane host");
                grown = try_grow(host, on_event);
            }
        }
        let spill_deadline = Instant::now() + vesperforge::text_engine::SUSPEND_DURABLE_TIMEOUT;
        while grown.is_err() {
            let mut single_handoff = None;
            let spilled = self.suspend_paused_inner(Some(id), None, true, false, spill_deadline, &mut |ev| {
                if let BatchEvent::LaneSuspended {
                    single_handoff: pair,
                    ..
                } = &ev
                {
                    single_handoff = *pair;
                }
                on_event(ev)
            });
            if spilled != SuspendAttempt::Suspended {
                break;
            }
            let host = self.hosts.get_mut(&id).expect("lane host");
            grown = if let Some(pair) = single_handoff {
                host.lease.grow_with_single_handoff(more, &[pair])
            } else {
                try_grow(host, on_event)
            };
        }
        grown
    }

    /// Top up a live-paged lane to its monolithic budget before completing a snapshot restart.
    /// Never restarts on the device when memory top-up fails.
    fn upgrade_to_monolithic_restart(
        &mut self,
        lane: LaneId,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        let Some((current_budget, reserved)) = self
            .hosts
            .get(&lane)
            .filter(|host| !host.closed)
            .map(|host| (host.budget, host.reserved))
        else {
            return;
        };
        let mono_budget = current_budget.monolithic();
        let top_up = (|| -> Result<()> {
            let current = current_budget
                .memory(reserved)
                .ok_or_else(|| Fault::new("memory_pressure", "The memory projection is too large"))?;
            let target = mono_budget
                .memory(reserved)
                .ok_or_else(|| Fault::new("memory_pressure", "The memory projection is too large"))?;
            let more = Memory {
                wired: target.wired.saturating_sub(current.wired),
                peak: target.peak.saturating_sub(current.peak),
            };
            self.grow_lease(lane, more, on_event)
        })();
        match top_up {
            Ok(()) => {
                if let Some(host) = self.hosts.get_mut(&lane) {
                    host.budget = mono_budget;
                }
                match self.engine.complete_monolithic_restart(lane) {
                    Ok(()) => {
                        if let Some(host) = self.hosts.get_mut(&lane) {
                            host.opened = Opened::default();
                            host.run.snapshot_miss();
                        }
                    }
                    Err(error) => self.apply(lane, Err(text_fault(error)), on_event),
                }
            }
            Err(fault) => {
                let host = self.hosts.get_mut(&lane).expect("lane host");
                let step = if fault.code == "memory_pressure" {
                    host.run.finish_on_memory_pressure(fault)
                } else {
                    Err(fault)
                };
                self.apply(lane, step, on_event);
            }
        }
    }

    fn apply(
        &mut self,
        id: LaneId,
        step: Result<TextStep>,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        let host = self.hosts.get_mut(&id).expect("lane host");
        let (mut events, mut terminal) = match step {
            Ok(TextStep::Decode(events)) => (events, None),
            Ok(TextStep::Finished { events, terminal }) => (events, Some(terminal)),
            Err(fault) => {
                host.run.interrupt();
                return self.end_fault(id, fault, on_event);
            }
        };
        if let Some(stop) = &mut host.link.stop {
            let matched;
            (events, matched) = stop.filter(events);
            if matched {
                let output_tokens = match &terminal {
                    Some(SemanticEvent::Completed { output_tokens, .. }) => *output_tokens,
                    _ => host.generated,
                };
                // A stop can cut through a token. Rebuild this turn from its visible content.
                terminal = Some(SemanticEvent::Completed {
                    output_tokens,
                    stop_reason: StopReason::StopSequence,
                    replay_segments: Vec::new(),
                    tip_block_key: None,
                });
            } else if matches!(terminal, Some(SemanticEvent::Completed { .. })) {
                stop.flush(&mut events);
            }
        }
        if let Err(fault) = host.link.push(events) {
            host.run.interrupt();
            return self.end_fault(id, fault, on_event);
        }
        if !host.link.pending.is_empty() {
            host.stalled_since.get_or_insert_with(Instant::now);
        }
        if terminal.is_some() {
            host.finished_at.get_or_insert_with(Instant::now);
        }
        match terminal {
            Some(terminal) if host.link.pending.is_empty() => self.end(id, terminal, on_event),
            Some(terminal) => {
                // The lane is done: release or retire its device state while its events wait for credit.
                host.link.pending_terminal = Some(terminal);
                host.closed = true;
                host.retained_cohort = self.engine.release(id);
                host.retired_state = self.engine.take_retired(id);
                self.release_drained_cohorts(on_event);
            }
            None => {
                if !host.engine_constraint {
                    let mask = host.run.mask();
                    if mask.is_some() {
                        self.engine.set_mask(id, mask);
                    }
                }
            }
        }
    }

    fn end_fault(
        &mut self,
        id: LaneId,
        fault: Fault,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        let terminal = failed(&fault);
        self.end_with_fault(id, terminal, Some(fault), on_event);
    }

    fn end(
        &mut self,
        id: LaneId,
        terminal: SemanticEvent,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        self.end_with_fault(id, terminal, None, on_event);
    }

    fn end_with_fault(
        &mut self,
        id: LaneId,
        terminal: SemanticEvent,
        fault: Option<Fault>,
        on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>,
    ) {
        let retained = self.engine.release(id);
        let retired = self.engine.take_retired(id);
        if let Some(mut host) = self.hosts.remove(&id) {
            let (reasoning_tokens, timings) = match &terminal {
                SemanticEvent::Completed { replay_segments, .. } => {
                    (host.run.reasoning_tokens(replay_segments), host.timings())
                }
                _ => (0, None),
            };
            if let Some(cohort) = retained
                .or(host.retained_cohort)
                .filter(|&cohort| self.engine.cohort_active(cohort))
            {
                self.retained_leases.entry(cohort).or_default().push(host.lease);
            } else if retired || host.retired_state {
                self.retire_lease(host.lease, on_event);
            } else {
                self.release_lease(host.lease, on_event);
            }
            self.release_drained_cohorts(on_event);
            host.link.finish(terminal, fault, reasoning_tokens, timings);
        } else {
            self.release_drained_cohorts(on_event);
        }
    }

    fn release_drained_cohorts(&mut self, on_event: &mut impl FnMut(BatchEvent<'_>) -> Result<()>) {
        let drained: Vec<u64> = self
            .retained_leases
            .keys()
            .copied()
            .filter(|&cohort| !self.engine.cohort_active(cohort))
            .collect();
        for cohort in drained {
            if let Some(leases) = self.retained_leases.remove(&cohort) {
                for lease in leases {
                    self.release_lease(lease, on_event);
                }
            }
        }
    }
}

fn text_fault(error: vesperforge::text::TextError) -> Fault {
    match error.kind() {
        vesperforge::text::TextErrorKind::ContextLimit => Fault::new("context_length_exceeded", error.to_string()),
        vesperforge::text::TextErrorKind::SnapshotFault | vesperforge::text::TextErrorKind::Other => unavailable(),
    }
}

fn unavailable() -> Fault {
    Fault::new(
        "device_unavailable",
        "The checkpoint could not be initialized or evaluated",
    )
}

fn stream_event_bytes(event: &StreamEvent) -> usize {
    match event {
        StreamEvent::Semantic(ev) => event_bytes(ev),
        StreamEvent::PrefillProgress { .. } | StreamEvent::DecodeProgress { .. } => {
            std::mem::size_of::<StreamEvent>()
        }
    }
}

fn event_bytes(event: &SemanticEvent) -> usize {
    let bytes = match event {
        SemanticEvent::ResponseStarted { response_id, .. } => response_id.capacity(),
        SemanticEvent::ReasoningDelta { text, .. }
        | SemanticEvent::OutputTextDelta { text, .. } => text.capacity(),
        SemanticEvent::ToolCallAdded { call_id, name, .. } => {
            call_id.capacity().saturating_add(name.capacity())
        }
        SemanticEvent::ToolCallArgsDelta { call_id, delta, .. } => {
            call_id.capacity().saturating_add(delta.capacity())
        }
        SemanticEvent::ToolCallDone {
            call_id,
            name,
            arguments_json,
            ..
        } => call_id
            .capacity()
            .saturating_add(name.capacity())
            .saturating_add(arguments_json.capacity()),
        SemanticEvent::SentinelRewind { reason, .. } => reason.capacity(),
        SemanticEvent::PrefillProgress { .. } => 0,
        // Terminal events use the dedicated slot, never the delta queue.
        _ => usize::MAX,
    };
    bytes.saturating_add(std::mem::size_of::<SemanticEvent>())
}

fn append_text(value: &mut Value, delta: &str) {
    let Value::String(mut text) = value.take() else {
        return;
    };
    text.push_str(delta);
    *value = Value::String(text);
}

fn failed(fault: &Fault) -> SemanticEvent {
    SemanticEvent::Failed {
        code: fault.code.into(),
        message: fault.message.clone(),
    }
}

pub(crate) struct Ephemeral {
    pub id: String,
    model: String,
    weights_digest: Option<String>,
    stored_parent: Option<String>,
    turns: Vec<Turn>,
    bytes: usize,
}

pub(crate) struct Execution {
    app: Arc<App>,
    request: Create,
    sampling: SamplingSpec,
    precision: PrecisionReport,
    pub id: String,
    weights_digest: Option<String>,
    input: Value,
    events: mpsc::Receiver<Credited>,
    terminal: oneshot::Receiver<Terminal>,
    cancel: CancelOnDrop,
    previous_ephemeral: Option<Arc<Ephemeral>>,
    history_bytes: usize,
    scope: Option<Arc<crate::EphemeralScope>>,
}

fn validate_reasoning_effort(app: &App, model: &str, effort: &Value) -> Result<()> {
    if effort.is_null()
        || effort.as_str().is_some_and(|effort| {
            matches!(effort, "none" | "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max")
                || effort.parse::<u8>().is_ok_and(|budget| (1..=100).contains(&budget))
                    && app.text.supports_numeric_reasoning_effort(model)
        })
    {
        return Ok(());
    }
    Err(invalid("Unsupported reasoning_effort"))
}

/// Check the request fields that need no model and resolve its text model.
fn select_model(app: &App, request: &mut Create) -> Result<(String, Option<StopSequences>)> {
    validate_choices(request.n, request.logprobs)?;
    let stops = StopSequences::new(request.stop.take())?;
    let model_id = text_model(app, request.model.take())?;
    validate_reasoning_effort(app, &model_id, &request.reasoning["effort"])?;
    request.model = Some(model_id.clone());
    Ok((model_id, stops))
}

/// A request checked and joined with its visible history, ready for preparation in the
/// durable context scope.
struct Resolved {
    text: TextRequest,
    weights_digest: Option<String>,
    previous_ephemeral: Option<Arc<Ephemeral>>,
    history_bytes: usize,
    input_bytes: usize,
}

fn resolve_sampling(
    raw_temp: Option<f32>,
    raw_top_p: Option<f32>,
    raw_top_k: Option<u32>,
    raw_presence_penalty: Option<f32>,
    raw_seed: Option<u64>,
    defaults: GenerationDefaults,
) -> Result<SamplingSpec> {
    if raw_temp.is_some_and(|t| !(0.0..=2.0).contains(&t))
        || raw_top_p.is_some_and(|p| !(0.0..=1.0).contains(&p))
    {
        return Err(invalid("temperature or top_p is outside its valid range"));
    }
    if raw_presence_penalty.is_some_and(|p| !p.is_finite() || !(-2.0..=2.0).contains(&p)) {
        return Err(invalid("presence_penalty must be a finite number in [-2, 2]"));
    }
    let (mut temperature, mut top_p, mut top_k) =
        if raw_temp == Some(0.0) || raw_top_p == Some(0.0) {
            (0.0, 1.0, None)
        } else {
            let temperature = raw_temp.or(defaults.temperature).unwrap_or(0.0);
            if !(0.0..=2.0).contains(&temperature) {
                return Err(invalid("temperature or top_p is outside its valid range"));
            }
            if temperature > 0.0 {
                let top_p = raw_top_p.or(defaults.top_p).unwrap_or(1.0);
                if !(0.0..=1.0).contains(&top_p) {
                    return Err(invalid("temperature or top_p is outside its valid range"));
                }
                let top_k = match raw_top_k {
                    Some(0) => None,
                    Some(k) => Some(k),
                    None => defaults.top_k,
                };
                (temperature, top_p, top_k)
            } else {
                (0.0, 1.0, None)
            }
        };
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
        top_k = None;
    }
    let presence_penalty = raw_presence_penalty
        .or(defaults.presence_penalty)
        .unwrap_or(0.0);
    if !presence_penalty.is_finite() || !(-2.0..=2.0).contains(&presence_penalty) {
        return Err(invalid("presence_penalty must be a finite number in [-2, 2]"));
    }
    let presence_penalty = if presence_penalty == 0.0 { 0.0 } else { presence_penalty };
    let seed = raw_seed.unwrap_or_else(|| {
        if temperature > 0.0 {
            crate::random_seed()
        } else {
            SamplingSpec::default().seed
        }
    });
    Ok(SamplingSpec {
        temperature,
        top_p,
        top_k,
        presence_penalty,
        seed,
        ..SamplingSpec::default()
    })
}

/// Check a request against its model and read the history its parent makes visible. A
/// request that only asks leaves the stored history as it was.
async fn resolve(
    app: &App,
    request: &mut Create,
    model_id: &str,
    last: Option<Arc<Ephemeral>>,
    access: HistoryAccess,
) -> Result<Resolved> {
    let precision = parse_text_precision(&request.precision)?;
    let model = match app
        .text
        .models()
        .into_iter()
        .find(|m| m.id == model_id)
    {
        Some(model) => model,
        None => {
            if let Some(snap) = app
                .device
                .model_snapshots()
                .into_iter()
                .find(|s| s.id == model_id)
            {
                return Err(Fault::new(
                    "model_kind_mismatch",
                    format!(
                        "Model `{}` has kind `{}` and cannot serve text requests",
                        snap.id,
                        snap.kind.as_str()
                    ),
                ));
            }
            return Err(Fault::new(
                "model_not_found",
                "The text model is unavailable",
            ));
        }
    };
    let weights_digest = app
        .device
        .weights_digest(&model.id)
        .or_else(|| app.text.weights_digest(&model.id));
    if !request.input.is_string() && !request.input.is_array() {
        return Err(invalid("input must be text or a list of items"));
    }
    if request.max_output_tokens == Some(0) {
        return Err(invalid("max_output_tokens must be positive"));
    }
    if request.max_output_tokens.is_some_and(|n| n > model.max_position_embeddings) {
        return Err(crate::backend::context_length_exceeded());
    }
    let mut sampling = resolve_sampling(
        request.temperature,
        request.top_p,
        request.top_k,
        request.presence_penalty,
        request.seed,
        app.text.generation_defaults(&model.id),
    )?;
    sampling.max_output_tokens = request.max_output_tokens;
    sampling.stop_token_ids = std::mem::take(&mut request.stop_token_ids);
    let previous_ephemeral =
        last.filter(|e| request.previous_response_id.as_deref() == Some(&e.id));
    let durable_parent = match &previous_ephemeral {
        Some(e) => {
            if e.model != model.id {
                return Err(invalid("The parent uses a different model"));
            }
            if let (Some(expected), Some(actual)) =
                (weights_digest.as_deref(), e.weights_digest.as_deref())
                && expected != actual
            {
                return Err(invalid(
                    "The parent response belongs to a different checkpoint digest",
                ));
            }
            if request.store {
                return Err(invalid("A temporary parent requires store:false"));
            }
            e.stored_parent.clone()
        }
        None => request.previous_response_id.clone(),
    };
    let capacity = app.config.max_history_bytes;
    let already = previous_ephemeral.as_ref().map_or(0, |e| e.bytes);
    let input = std::mem::take(&mut request.input);
    let input_bytes = json_byte_len(&input).map_err(|_| Fault::internal())?;
    let available = capacity
        .checked_sub(already)
        .and_then(|n| n.checked_sub(input_bytes))
        .ok_or_else(history_limit)?;
    let mut history = if let Some(parent) = durable_parent {
        app.store
            .chain(parent, model.id.clone(), weights_digest.clone(), available, access)
            .await?
    } else {
        Vec::new()
    };
    if let Some(last) = &previous_ephemeral {
        history.extend(last.turns.iter().cloned());
    }
    let history_bytes = json_byte_len(&history).map_err(|_| Fault::internal())?;
    if history_bytes.saturating_add(input_bytes) > capacity {
        return Err(history_limit());
    }
    let text = TextRequest {
        scope: ContextScope::Durable,
        context_store: app.context_store.clone(),
        id: crate::id("resp"),
        model,
        input,
        history,
        sampling,
        precision,
        instructions: request.instructions.clone(),
        reasoning: request.reasoning.clone(),
        tools: request.tools.clone(),
        tool_choice: request.tool_choice.clone(),
        parallel_tool_calls: request.parallel_tool_calls,
        generate: request.generate,
    };
    Ok(Resolved { text, weights_digest, previous_ephemeral, history_bytes, input_bytes })
}

pub(crate) async fn start(
    app: Arc<App>,
    mut request: Create,
    last: Option<Arc<Ephemeral>>,
    token: CancellationToken,
    socket_scope: Option<Arc<crate::EphemeralScope>>,
) -> Result<Execution> {
    let (model_id, stops) = select_model(&app, &mut request)?;
    let requested_override = parse_text_precision(&request.precision)?;
    let guard = CancelOnDrop(token.clone());
    let revision = app.text.checkpoint_revision(&model_id);
    if revision.is_some() {
        app.device
            .validate_model_request(model_id.clone(), Memory::default(), &token)
            .await?;
    }
    let admission = app.acquire_preparation(&token).await?;
    let sampled_revision = app.text.checkpoint_revision(&model_id);
    let Resolved { text: mut core_request, weights_digest, previous_ephemeral, history_bytes, input_bytes } =
        resolve(&app, &mut request, &model_id, last, HistoryAccess::Use).await?;
    let mut effective_sampling = core_request.sampling.clone();
    let id = core_request.id.clone();
    let input = core_request.input.clone();
    let scope = (!request.store)
        .then(|| socket_scope.unwrap_or_else(|| Arc::new(crate::EphemeralScope::new(&app))));
    if let Some(scope) = &scope {
        core_request.scope = scope.1.clone();
    }
    let ctx_scope = core_request.scope.clone();
    let model_id = core_request.model.id.clone();
    let max_context = core_request.model.max_position_embeddings;
    let backend = app.text.clone();
    let tracked = app.tasks.token();
    let format = request.text["format"].clone();
    let (mut prepared, reprepare) = tokio::task::spawn_blocking(move || {
        let mut core_request = core_request;
        let _tracked = tracked;
        let _admission = admission;
        core_request.sampling.contract = contract(&format)?;
        if revision.is_some() {
            let prepared = backend.prepare_retained(&core_request)?;
            Ok((prepared, Some(core_request)))
        } else {
            backend
                .prepare(core_request)
                .map(|prepared| (prepared, None))
        }
    })
    .await
    .map_err(|_| Fault::internal())??;
    if prepared.lane.open.prompt.len() as u64 > max_context {
        return Err(crate::backend::context_length_exceeded());
    }
    // Phase A preparation permit is now released before Phase B queueing or model loading.
    if token.is_cancelled() {
        return Err(Fault::new("request_cancelled", "The request was cancelled"));
    }
    let budget = app.config.event_credit();
    let (event_tx, events) = mpsc::channel(budget.max_events);
    let (term_tx, terminal) = oneshot::channel();
    let lane_budget = prepared.budget;
    let mut reserved = lane_budget.reserve(prepared.lane.open.prompt.len() as u64);
    let mut memory = prepared.budget.memory(reserved)
        .ok_or_else(|| Fault::new("memory_pressure", "The memory projection is too large"))?;
    prepared.lane.open.context = Some(reserved as usize);
    let payload_bytes = history_bytes.saturating_add(input_bytes);
    // Phase B: atomic residency + lane memory grant before reading any snapshot payload.
    // The queue time starts here, so it counts the wait for the grant.
    let queued_at = Instant::now();
    let mut lease = app
        .device
        .admit_text(model_id.clone(), memory, prepared.vision_bytes, payload_bytes, token.clone())
        .await?;
    let active_digest = app
        .device
        .weights_digest(&model_id)
        .or_else(|| weights_digest.clone());
    // Re-check weights_digest after Phase B load to close the Cold -> Loaded TOCTOU window
    // when on-disk weights were swapped before this request loaded the model.
    if request.previous_response_id.is_some()
        && let Some(active) = active_digest.as_deref()
        && weights_digest.as_deref() != Some(active)
    {
        drop(lease);
        return Err(invalid(
            "The parent response belongs to a different checkpoint digest",
        ));
    }
    let active_revision = app.text.checkpoint_revision(&model_id);
    if let Some(mut core_request) = reprepare
        && (sampled_revision != active_revision
            || prepared.run.checkpoint_revision() != active_revision)
    {
        let refreshed = resolve_sampling(
            request.temperature,
            request.top_p,
            request.top_k,
            request.presence_penalty,
            request.seed,
            app.text.generation_defaults(&model_id),
        )?;
        core_request.sampling.temperature = refreshed.temperature;
        core_request.sampling.top_p = refreshed.top_p;
        core_request.sampling.top_k = refreshed.top_k;
        core_request.sampling.presence_penalty = refreshed.presence_penalty;
        core_request.sampling.seed = refreshed.seed;
        effective_sampling = core_request.sampling.clone();
        let backend = app.text.clone();
        let tracked = app.tasks.token();
        prepared = tokio::task::spawn_blocking(move || {
            let _tracked = tracked;
            backend.prepare(core_request)
        })
            .await
            .map_err(|_| Fault::internal())??;
        if prepared.lane.open.prompt.len() as u64 > max_context {
            return Err(crate::backend::context_length_exceeded());
        }
        reserved = prepared
            .budget
            .reserve(prepared.lane.open.prompt.len() as u64);
        prepared.lane.open.context = Some(reserved as usize);
        let updated = prepared
            .budget.memory(reserved)
            .ok_or_else(|| Fault::new("memory_pressure", "The memory projection is too large"))?;
        app.device
            .grow_text_grant(
                &mut lease,
                Memory {
                    wired: updated.wired.saturating_sub(memory.wired),
                    peak: updated.peak.saturating_sub(memory.peak),
                },
            )
            .await?;
        memory = Memory {
            wired: memory.wired.max(updated.wired),
            peak: memory.peak.max(updated.peak),
        };
    }
    // Phase C: bind resident-generation layout, plan, MTP, and snapshot probe before reading .seg.
    let finalize_result = {
        let backend = app.text.clone();
        let finalize_model_id = model_id.clone();
        let finalize_scope = ctx_scope.clone();
        let finalize_store = app.context_store.clone();
        let tracked = app.tasks.token();
        let mut handle = tokio::task::spawn_blocking(move || {
            let _tracked = tracked;
            backend.finalize_loaded(
                &finalize_model_id,
                &finalize_scope,
                finalize_store.as_ref(),
                &mut prepared,
            )?;
            Ok::<_, Fault>(prepared)
        });
        tokio::select! {
            biased;
            _ = token.cancelled() => {
                drop(lease);
                return Err(Fault::new("request_cancelled", "The request was cancelled"));
            }
            joined = &mut handle => {
                match joined {
                    Ok(result) => result,
                    Err(_) => Err(Fault::internal()),
                }
            }
        }
    };
    prepared = match finalize_result {
        Ok(prepared) => prepared,
        Err(fault) => {
            drop(lease);
            return Err(fault);
        }
    };
    let finalized_memory = prepared
        .budget.memory(reserved)
        .ok_or_else(|| Fault::new("memory_pressure", "The memory projection is too large"))?;
    if finalized_memory.wired > memory.wired || finalized_memory.peak > memory.peak {
        let more = Memory {
            wired: finalized_memory.wired.saturating_sub(memory.wired),
            peak: finalized_memory.peak.saturating_sub(memory.peak),
        };
        if let Err(fault) = app.device.grow_text_grant(&mut lease, more).await {
            drop(lease);
            return Err(fault);
        }
        memory = Memory {
            wired: memory.wired.max(finalized_memory.wired),
            peak: memory.peak.max(finalized_memory.peak),
        };
    }
    let _ = memory;
    // Phase C: deferred snapshot read after holding both residency and lane grants.
    if prepared
        .lane
        .open
        .snapshots
        .as_ref()
        .is_some_and(|snapshots| snapshots.plan.is_some())
    {
        tokio::select! {
            _ = token.cancelled() => {
                drop(lease);
                return Err(Fault::new("request_cancelled", "The request was cancelled"));
            }
            drained = app.device.drain_retired() => drained?,
        }
        let tracked = app.tasks.token();
        prepared = tokio::task::spawn_blocking(move || {
            let _tracked = tracked;
            let qsa_paging = prepared.lane.open.qsa_paging;
            if let Some(snapshots) = prepared.lane.open.snapshots.as_mut() {
                snapshots
                    .load_restored_for_policy(qsa_paging)
                    .map_err(|error| crate::native::weights_changed(&error))?;
            }
            Ok::<_, Fault>(prepared)
        })
        .await
        .map_err(|_| Fault::internal())??;
    }
    if token.is_cancelled() {
        drop(lease);
        return Err(Fault::new("request_cancelled", "The request was cancelled"));
    }
    let precision = PrecisionReport {
        requested: requested_override.unwrap_or_else(|| app.text.default_precision(&model_id)),
        used: prepared.lane.open.mode,
        plan: prepared.lane.open.plan,
    };
    app.device.enqueue_text(
        model_id,
        lease,
        TextLane {
            prepared,
            reserved,
            link: Link {
                cancel: token,
                events: event_tx,
                terminal: Some(term_tx),
                bytes: Arc::new(Semaphore::new(budget.max_bytes)),
                max_bytes: budget.max_bytes,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                stop: stops,
                output_cap: app.config.max_history_bytes,
                progress: request.progress,
                queued_at,
                _scope: scope.clone(),
            },
        },
    )?;
    Ok(Execution {
        app,
        id,
        weights_digest: active_digest,
        request,
        sampling: effective_sampling,
        precision,
        input,
        events,
        terminal,
        cancel: guard,
        previous_ephemeral,
        history_bytes,
        scope,
    })
}

pub(crate) struct Frame {
    pub wire: Value,
    pub ephemeral: Option<Arc<Ephemeral>>,
    pub stop_reason: Option<StopReason>,
}

impl Execution {
    pub(crate) fn frames(self, keep_ephemeral: bool) -> impl Stream<Item = Frame> + Send {
        async_stream::stream! {
            let Self {app, request, sampling, precision, input, mut events, terminal, id, weights_digest, cancel, previous_ephemeral, history_bytes, scope: _scope} = self;
            let mut output = Projection::new(id.clone(), &request, &sampling, precision);
            for kind in ["response.created", "response.in_progress"] {
                let response = output.response.clone();
                yield Frame { wire: output.event(kind, json!({"response":response})), ephemeral: None, stop_reason: None };
            }
            while let Some((event, credit)) = events.recv().await {
                if !cancel.0.is_cancelled() {
                    for wire in output.apply_stream(event) {
                        yield Frame { wire, ephemeral: None, stop_reason: None };
                    }
                }
                drop(credit);
            }
            let Terminal {
                event: mut terminal,
                mut fault,
                reasoning_tokens,
                timings,
            } = terminal.await.unwrap_or_else(|_| {
                let internal = Fault::internal();
                let event = failed(&internal);
                Terminal {
                    event,
                    fault: Some(internal),
                    reasoning_tokens: 0,
                    timings: None,
                }
            });
            let mut ephemeral = None;
            let mut saved_frames = None;
            if let SemanticEvent::Completed { replay_segments, tip_block_key, .. } = &mut terminal {
                let turn = Turn {
                    input, output: output.completed_items(), replay: std::mem::take(replay_segments),
                    tip: *tip_block_key,
                };
                let turn_bytes = json_byte_len(&turn).unwrap_or(usize::MAX);
                let result = if cancel.0.is_cancelled() {
                    Err(Fault::new("request_cancelled", "The request was cancelled"))
                } else if turn_bytes.saturating_add(history_bytes) > app.config.max_history_bytes {
                    Err(history_limit())
                } else if request.store {
                    let mut completed = output.clone();
                    let frames = completed.finish(terminal.clone(), None, reasoning_tokens, timings);
                    let response = frames.last().expect("terminal frame")["response"].clone();
                    let result = app.store.put_turn(id.clone(), StoredTurn {
                        model: request.model.clone().expect("resolved text model"),
                        parent: request.previous_response_id.clone(),
                        weights_digest: weights_digest.clone(),
                        turn,
                    }, response, app.config.response_ttl(), app.config.max_stored_response_bytes).await;
                    if result.is_ok() {
                        saved_frames = Some(frames);
                    }
                    result
                } else {
                    if keep_ephemeral {
                        let (stored_parent, mut turns, bytes) = previous_ephemeral.as_ref().map_or_else(
                            || (request.previous_response_id.clone(), Vec::new(), 0),
                            |previous| (previous.stored_parent.clone(), previous.turns.clone(), previous.bytes),
                        );
                        turns.push(turn);
                        ephemeral = Some(Arc::new(Ephemeral {
                            id: id.clone(),
                            model: request.model.clone().expect("resolved text model"),
                            weights_digest: weights_digest.clone(),
                            stored_parent,
                            turns,
                            bytes: bytes + turn_bytes,
                        }));
                    }
                    Ok(())
                };
                if let Err(error) = result {
                    terminal = failed(&error);
                    fault = Some(error);
                }
            }
            let stop_reason = match &terminal {
                SemanticEvent::Completed { stop_reason, .. } => Some(*stop_reason),
                _ => None,
            };
            for wire in saved_frames.unwrap_or_else(|| output.finish(terminal, fault, reasoning_tokens, timings)) {
                let is_terminal = wire.get("response").is_some();
                yield Frame {
                    wire,
                    ephemeral: if is_terminal { ephemeral.take() } else { None },
                    stop_reason: if is_terminal { stop_reason } else { None },
                };
            }
        }
    }
}

#[derive(Clone)]
struct Item {
    value: Value,
    closed: bool,
    content_started: bool,
}

#[derive(Clone)]
struct Projection {
    id: String,
    response: Value,
    sequence: u64,
    items: std::collections::BTreeMap<u32, Item>,
    summary: bool,
    input_tokens: u64,
    cached_tokens: u64,
}

#[cfg(test)]
pub(crate) async fn stream_test_response(events: Vec<SemanticEvent>, terminal: SemanticEvent) -> Vec<Value> {
    use crate::{config::Config, coordinator::Coordinator, governor::DualGateBudget, native::{NoImages, NoText}};

    let dir = tempfile::tempdir().unwrap();
    let config = Config { database: dir.path().join("response.sqlite"), ..Config::default() };
    let device = Coordinator::new(
        DualGateBudget::for_host_memory(64 << 30), Duration::from_secs(1), || 64 << 30,
    ).unwrap().with_memory_pressure_sampler(|| 0);
    let app = App::new(config, None, Arc::new(NoText), Arc::new(NoImages), device).await.unwrap();
    let request = serde_json::from_value(json!({"model":"test", "stream":true})).unwrap();
    let (send, events_rx) = mpsc::channel(events.len().max(1));
    for event in events {
        let credit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        send.try_send((StreamEvent::Semantic(event), credit)).unwrap();
    }
    drop(send);
    let stored = matches!(terminal, SemanticEvent::Completed { .. });
    let (send_terminal, terminal_rx) = oneshot::channel();
    assert!(send_terminal.send(Terminal { event: terminal, fault: None, reasoning_tokens: 0, timings: None }).is_ok());
    let response = responses_sse(Execution {
        app: app.clone(),
        request,
        sampling: SamplingSpec::default(),
        precision: PrecisionReport::default(),
        id: "test".into(),
        weights_digest: None,
        input: json!("prompt"),
        events: events_rx,
        terminal: terminal_rx,
        cancel: CancelOnDrop(CancellationToken::new()),
        previous_ephemeral: None,
        history_bytes: 0,
        scope: None,
    });
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let frames = std::str::from_utf8(&body).unwrap().lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    let chain = app.store.chain("test".into(), "test".into(), None, 4096, HistoryAccess::Use).await;
    if stored {
        assert_eq!(chain.unwrap().len(), 1);
    } else {
        assert_eq!(chain.unwrap_err().code, "previous_response_not_found");
    }
    frames
}

impl Projection {
    fn new(id: String, request: &Create, sampling: &SamplingSpec, precision: PrecisionReport) -> Self {
        let response = json!({
            "id":id,"object":"response","created_at":now(),"status":"in_progress",
            "model":request.model,"output":[],"error":null,"incomplete_details":null,
            "usage":null,"parallel_tool_calls":request.parallel_tool_calls,
            "tools":request.tools,"previous_response_id":request.previous_response_id,
            "store":request.store,"instructions":request.instructions,"tool_choice":request.tool_choice,
            "max_output_tokens":request.max_output_tokens,"temperature":sampling.temperature,
            "top_p":sampling.top_p,"reasoning":request.reasoning,
            "text":if request.text.is_null() { json!({"format":{"type":"text"}}) } else { request.text.clone() },
            "vf_precision":precision.to_json()
        });
        Self {
            id,
            response,
            sequence: 0,
            items: Default::default(),
            input_tokens: 0,
            cached_tokens: 0,
            summary: request.reasoning["summary"].is_string(),
        }
    }

    fn event(&mut self, kind: &str, mut payload: Value) -> Value {
        payload["type"] = json!(kind);
        payload["sequence_number"] = json!(self.sequence);
        payload["vf_precision"] = self.response["vf_precision"].clone();
        self.sequence += 1;
        payload
    }

    fn add(&mut self, index: u32, value: Value, frames: &mut Vec<Value>) {
        if self.items.contains_key(&index) {
            return;
        }
        self.items.insert(
            index,
            Item {
                value: value.clone(),
                closed: false,
                content_started: false,
            },
        );
        frames.push(self.event(
            "response.output_item.added",
            json!({"output_index":index,"item":value}),
        ));
    }

    fn item_id(&self, index: u32) -> String {
        format!("{}_{}", self.id, index)
    }

    fn apply_stream(&mut self, event: StreamEvent) -> Vec<Value> {
        match event {
            StreamEvent::Semantic(ev) => self.apply(ev),
            StreamEvent::PrefillProgress { completed, total, cached_tokens, elapsed_ms } => vec![json!({
                "type": PROGRESS_EVENT, "stage": "prefilling", "completed": completed, "total": total,
                "cached_tokens": cached_tokens.max(self.cached_tokens), "elapsed_ms": elapsed_ms,
                "vf_precision": self.response["vf_precision"].clone(),
            })],
            StreamEvent::DecodeProgress { generated_tokens, elapsed_ms } => vec![json!({
                "type": PROGRESS_EVENT, "stage": "decoding", "generated_tokens": generated_tokens,
                "elapsed_ms": elapsed_ms, "vf_precision": self.response["vf_precision"].clone(),
            })],
        }
    }

    fn apply(&mut self, event: SemanticEvent) -> Vec<Value> {
        let mut frames = Vec::new();
        match event {
            SemanticEvent::ResponseStarted {
                input_tokens,
                cached_tokens,
                ..
            } => {
                self.input_tokens = input_tokens;
                self.cached_tokens = cached_tokens;
            }
            SemanticEvent::PrefillProgress { completed, total } => {
                frames.push(json!({
                    "type": PROGRESS_EVENT,
                    "stage": "prefilling",
                    "completed": completed,
                    "total": total,
                    "vf_precision": self.response["vf_precision"].clone(),
                }));
            }
            SemanticEvent::ReasoningDelta { item_index, text } => {
                self.delta(item_index, text, true, &mut frames);
            }
            SemanticEvent::OutputTextDelta { item_index, text } => {
                self.delta(item_index, text, false, &mut frames);
            }
            SemanticEvent::ToolCallAdded {
                item_index,
                call_id,
                name,
            } => {
                self.add(
                    item_index,
                    json!({
                        "id":self.item_id(item_index),"type":"function_call","status":"in_progress",
                        "call_id":call_id,"name":name,"arguments":""
                    }),
                    &mut frames,
                );
            }
            SemanticEvent::ToolCallArgsDelta {
                item_index, delta, ..
            } => {
                if let Some(item) = self.items.get_mut(&item_index).filter(|item| !item.closed) {
                    append_text(&mut item.value["arguments"], &delta);
                    let id = item.value["id"].clone();
                    frames.push(self.event(
                        "response.function_call_arguments.delta",
                        json!({"item_id":id,"output_index":item_index,"delta":delta}),
                    ));
                }
            }
            SemanticEvent::ToolCallDone {
                item_index,
                call_id,
                name,
                arguments_json,
            } => {
                if !self.items.contains_key(&item_index) {
                    frames.extend(self.apply(SemanticEvent::ToolCallAdded {
                        item_index,
                        call_id,
                        name,
                    }));
                }
                self.items.get_mut(&item_index).unwrap().value["arguments"] = json!(arguments_json);
                self.close(item_index, "completed", &mut frames);
            }
            _ => {}
        }
        frames
    }

    fn delta(&mut self, index: u32, text: String, reasoning: bool, frames: &mut Vec<Value>) {
        let (key, part, added, delta, index_key) = if reasoning && self.summary {
            (
                "summary",
                "summary_text",
                Some("response.reasoning_summary_part.added"),
                "response.reasoning_summary_text.delta",
                "summary_index",
            )
        } else if reasoning {
            (
                "content",
                "reasoning_text",
                None,
                "response.reasoning_text.delta",
                "content_index",
            )
        } else {
            (
                "content",
                "output_text",
                Some("response.content_part.added"),
                "response.output_text.delta",
                "content_index",
            )
        };
        if !self.items.contains_key(&index) {
            let id = self.item_id(index);
            let value = if reasoning {
                json!({"id":id,"type":"reasoning","status":"in_progress","summary":[],"content":[]})
            } else {
                json!({"id":id,"type":"message","status":"in_progress","role":"assistant","content":[]})
            };
            self.add(index, value, frames);
        }
        let item = self.items.get_mut(&index).unwrap();
        if item.closed {
            return;
        }
        let first = !item.content_started;
        if first {
            let mut part = json!({"type":part,"text":""});
            if !reasoning {
                part["annotations"] = json!([]);
            }
            item.value[key] = json!([part]);
            item.content_started = true;
        }
        let part = if first {
            item.value[key][0].clone()
        } else {
            Value::Null
        };
        append_text(&mut item.value[key][0]["text"], &text);
        let id = item.value["id"].clone();
        if first && let Some(added) = added {
            frames.push(self.event(
                added,
                json!({"item_id":id,"output_index":index,index_key:0,"part":part}),
            ));
        }
        frames.push(self.event(
            delta,
            json!({"item_id":id,"output_index":index,index_key:0,"delta":text}),
        ));
    }

    fn close(&mut self, index: u32, status: &str, frames: &mut Vec<Value>) {
        let item = self.items.get_mut(&index).unwrap();
        if item.closed {
            return;
        }
        item.closed = true;
        item.value["status"] = json!(status);
        let value = item.value.clone();
        let id = &value["id"];
        match value["type"].as_str() {
            Some("function_call") => frames.push(self.event("response.function_call_arguments.done",
                json!({"item_id":id,"output_index":index,"arguments":value["arguments"],"name":value["name"]}))),
            Some(kind @ ("message" | "reasoning")) if item.content_started => {
                let (part, text_done, part_done, key) = if kind == "message" {
                    (&value["content"][0],"response.output_text.done",Some("response.content_part.done"),"content_index")
                } else if self.summary {
                    (&value["summary"][0],"response.reasoning_summary_text.done",Some("response.reasoning_summary_part.done"),"summary_index")
                } else {
                    (&value["content"][0],"response.reasoning_text.done",None,"content_index")
                };
                frames.push(self.event(text_done, json!({"item_id":id,"output_index":index,key:0,"text":part["text"]})));
                if let Some(part_done) = part_done {
                    frames.push(self.event(part_done, json!({"item_id":id,"output_index":index,key:0,"part":part})));
                }
            }
            _ => {}
        }
        frames.push(self.event(
            "response.output_item.done",
            json!({"output_index":index,"item":value}),
        ));
    }

    fn completed_items(&self) -> Vec<Value> {
        self.items
            .values()
            .filter(|item| item.closed || item.value["type"] != "function_call")
            .map(|item| {
                let mut value = item.value.clone();
                value["status"] = json!("completed");
                value
            })
            .collect()
    }

    fn finish(
        &mut self,
        terminal: SemanticEvent,
        fault: Option<Fault>,
        reasoning_tokens: u64,
        timings: Option<Timings>,
    ) -> Vec<Value> {
        let mut frames = Vec::new();
        let (status, item_status, output, discard) = match terminal {
            SemanticEvent::Completed {
                output_tokens,
                stop_reason: reason @ (StopReason::MaxOutputTokens | StopReason::MemoryPressure),
                ..
            } => {
                let reason = if reason == StopReason::MemoryPressure { "memory_pressure" } else { "max_output_tokens" };
                self.response["incomplete_details"] = json!({"reason":reason});
                ("incomplete", "incomplete", output_tokens, false)
            }
            SemanticEvent::Completed { output_tokens, .. } => {
                ("completed", "completed", output_tokens, false)
            }
            SemanticEvent::Interrupted {
                output_tokens,
                rolled_back_to_turn_start: true,
            } => {
                self.response["incomplete_details"] = json!({"reason":"cancelled"});
                ("incomplete", "incomplete", output_tokens, true)
            }
            SemanticEvent::Failed { code, message } => {
                let mut err = json!({"code": code, "message": message});
                if let Some(fault) = fault {
                    if let Some(retryable) = fault.retryable {
                        err["retryable"] = json!(retryable);
                        err["retry_after_seconds"] =
                            json!(if retryable { fault.retry_after_seconds } else { None });
                    }
                    if let Some(stage) = fault.stage {
                        err["stage"] = json!(stage);
                    }
                }
                self.response["error"] = err;
                ("failed", "incomplete", 0, true)
            }
            _ => {
                self.response["error"] = json!({"code":"engine_contract","message":"The engine did not confirm rollback or completion"});
                ("failed", "incomplete", 0, true)
            }
        };
        if discard {
            self.items.clear();
        } else {
            self.items.retain(|_, item| item.closed || item.value["type"] != "function_call");
        }
        for index in self.items.keys().copied().collect::<Vec<_>>() {
            self.close(index, item_status, &mut frames);
        }
        self.response["output"] = json!(
            self.items
                .values()
                .map(|item| &item.value)
                .collect::<Vec<_>>()
        );
        self.response["status"] = json!(status);
        self.response["usage"] = json!({
            "input_tokens":self.input_tokens,"input_tokens_details":{"cached_tokens":self.cached_tokens},
            "output_tokens":output,"output_tokens_details":{"reasoning_tokens":if discard { 0 } else { reasoning_tokens }},
            "total_tokens":self.input_tokens.saturating_add(output)
        });
        if let Some(timings) = timings.filter(|_| !discard) {
            let prefill_tokens = self.input_tokens.saturating_sub(self.cached_tokens);
            self.response["usage"]["vf_timings"] = timings.usage(prefill_tokens, output);
        }
        let response = self.response.clone();
        frames.push(self.event(&format!("response.{status}"), json!({"response":response})));
        frames
    }
}

pub(crate) async fn retrieve(State(app): State<Arc<App>>, Path(id): Path<String>) -> Result<Json<Value>> {
    Ok(Json(app.store.response(id).await?))
}

pub(crate) async fn delete(State(app): State<Arc<App>>, Path(id): Path<String>) -> Result<Json<Value>> {
    app.store.delete_response(id.clone()).await?;
    Ok(Json(json!({"id":id,"object":"response.deleted","deleted":true})))
}

pub(crate) async fn responses(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    request: std::result::Result<Json<Create>, JsonRejection>,
) -> Result<Response> {
    let Json(mut request) = request.map_err(crate::json_rejection)?;
    request.progress = wants_progress(&headers);
    if !request.generate {
        return Err(invalid("generate:false requires WebSocket transport"));
    }
    let streaming = request.stream;
    let execution = start(app.clone(), request, None, app.abort_inflight.child_token(), None).await?;
    if streaming {
        return Ok(responses_sse(execution));
    }
    let stream = execution.frames(false);
    pin_mut!(stream);
    stream
        .fold(None, |_, frame| std::future::ready(Some(frame)))
        .await
        .map(|f| {
            let response = &f.wire["response"];
            if response["error"]["code"] == "context_length_exceeded" {
                return crate::terminal_fault_response(&response["error"]);
            }
            Json(response.clone()).into_response()
        })
        .ok_or_else(Fault::internal)
}

/// A request to probe: the body that would be sent to one of the text routes.
#[derive(Deserialize)]
#[serde(tag = "api", content = "request", rename_all = "snake_case")]
pub(crate) enum CacheProbeRequest {
    Responses(Create),
    ChatCompletions(Chat),
}

pub(crate) async fn cache_probe(
    State(app): State<Arc<App>>,
    request: std::result::Result<Json<CacheProbeRequest>, JsonRejection>,
) -> Result<Json<CacheProbe>> {
    let Json(request) = request.map_err(crate::json_rejection)?;
    let request = match request {
        CacheProbeRequest::Responses(request) if !request.generate => {
            return Err(invalid("generate:false requires WebSocket transport"));
        }
        CacheProbeRequest::Responses(request) => request,
        CacheProbeRequest::ChatCompletions(chat) => chat_request(&app, chat)?,
    };
    probe(app, request).await.map(Json)
}

/// Estimate the snapshot reuse of an HTTP request with the checks and history of a real one.
/// It holds a probe permit, not a preparation permit, so it never waits for a real
/// preparation. It never loads a model, takes a lane or enters admission, and it writes
/// neither history nor the context store. A full probe limit rejects the probe instead of
/// queueing it.
async fn probe(app: Arc<App>, mut request: Create) -> Result<CacheProbe> {
    let (model_id, _) = select_model(&app, &mut request)?;
    let _ = parse_text_precision(&request.precision)?;
    let permit = app.probes.clone().try_acquire_owned()
        .map_err(|_| Fault::new("queue_full", "Too many cache probes are running"))?;
    // A client that leaves cancels the probe before its blocking part starts.
    let guard = CancelOnDrop(app.abort_inflight.child_token());
    // An HTTP request reads only durable snapshots: a store:false request gets a new,
    // empty scope of its own. The resolved request keeps the durable scope.
    let Resolved { text: mut core_request, .. } =
        resolve(&app, &mut request, &model_id, None, HistoryAccess::Peek).await?;
    let backend = app.text.clone();
    let tracked = app.tasks.token();
    let format = request.text["format"].clone();
    let cancel = guard.0.clone();
    tokio::task::spawn_blocking(move || {
        let _tracked = tracked;
        let _permit = permit;
        if cancel.is_cancelled() {
            return Err(Fault::new("request_cancelled", "The request was cancelled"));
        }
        core_request.sampling.contract = contract(&format)?;
        backend.probe_cache(&core_request)
    })
    .await
    .map_err(|_| Fault::internal())?
}

fn responses_sse(execution: Execution) -> Response {
    let stream = execution.frames(false).map(|frame| {
        Ok::<_, std::convert::Infallible>(
            Event::default()
                .event(frame.wire["type"].as_str().unwrap())
                .data(frame.wire.to_string()),
        )
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
        .into_response()
}

#[derive(Deserialize)]
pub(crate) struct Chat {
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Value,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default = "auto")]
    tool_choice: Value,
    #[serde(default = "yes")]
    parallel_tool_calls: bool,
    response_format: Option<Value>,
    max_completion_tokens: Option<u64>,
    max_tokens: Option<u64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    n: Option<u64>,
    stop: Option<StopInput>,
    #[serde(default)]
    stop_token_ids: Vec<u32>,
    logprobs: Option<bool>,
    reasoning_effort: Option<String>,
    reasoning: Option<Value>,
    thinking: Option<Value>,
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Value,
    #[serde(default)]
    pub(crate) precision: Value,
}

impl Chat {
    fn reasoning(&self) -> Value {
        let enabled = self.enable_thinking
            .or(self.chat_template_kwargs["enable_thinking"].as_bool())
            .or(self.thinking.as_ref().and_then(|value| match value["type"].as_str() {
                Some("enabled") => Some(true),
                Some("disabled") => Some(false),
                _ => value.as_bool(),
            }));
        if enabled == Some(false) {
            return json!({"effort":"none"});
        }
        if let Some(effort) = &self.reasoning_effort {
            return json!({"effort":effort});
        }
        self.reasoning.clone().unwrap_or_else(|| enabled.map_or(Value::Null, Value::Bool))
    }
}

fn normalize_image_url_part(part: &Value) -> Result<Value> {
    let url = part["image_url"]["url"]
        .as_str()
        .or_else(|| part["image_url"].as_str())
        .ok_or_else(|| invalid("An image_url part requires url"))?;
    let mut obj = json!({"type": "input_image", "image_url": url});
    let detail = &part["image_url"]["detail"];
    if !detail.is_null() {
        let detail = detail
            .as_str()
            .ok_or_else(|| invalid("Image detail level must be a string"))?;
        obj["detail"] = json!(detail);
    }
    Ok(obj)
}

fn normalize_video_part(part: &Value) -> Result<Value> {
    let frames = part["frames"]
        .as_array()
        .or_else(|| part["video_url"]["frames"].as_array())
        .or_else(|| part["input_video"]["frames"].as_array())
        .ok_or_else(|| invalid("An input_video part requires a frames array"))?;
    if frames.is_empty() {
        return Err(invalid("Video frames array must not be empty"));
    }
    let mut obj = json!({"type": "input_video", "frames": frames});
    let detail = if !part["detail"].is_null() {
        &part["detail"]
    } else if !part["video_url"]["detail"].is_null() {
        &part["video_url"]["detail"]
    } else {
        &part["input_video"]["detail"]
    };
    if !detail.is_null() {
        let detail = detail
            .as_str()
            .ok_or_else(|| invalid("Video detail level must be a string"))?;
        obj["detail"] = json!(detail);
    }
    let fps = if !part["fps"].is_null() {
        &part["fps"]
    } else if !part["video_url"]["fps"].is_null() {
        &part["video_url"]["fps"]
    } else {
        &part["input_video"]["fps"]
    };
    if !fps.is_null() {
        let value = fps
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| invalid("Video fps must be a positive finite number"))?;
        obj["fps"] = json!(value);
    }
    Ok(obj)
}

/// Structured `content_blocks` stand in for `content` as in the DeepSeek-V4.1 template:
/// always for a user, and for other roles only when `content` is not a string.
fn adopt_content_blocks(msg: &mut Value, role: &str) {
    if let Some(blocks) = msg["content_blocks"].as_array()
        && (role == "user" || (!msg["content"].is_string() && !blocks.is_empty()))
    {
        msg["content"] = msg["content_blocks"].take();
    }
}

/// Map a Chat Completions request to the text request it runs.
fn chat_request(app: &App, chat: Chat) -> Result<Create> {
    if chat.messages.is_empty() {
        return Err(invalid("messages must not be empty"));
    }
    let model = text_model(app, chat.model.clone())?;
    if let Some(reasoning) = &chat.reasoning {
        validate_reasoning_effort(app, &model, &reasoning["effort"])?;
    }
    if let Some(effort) = &chat.reasoning_effort {
        validate_reasoning_effort(app, &model, &json!(effort))?;
    }
    let reasoning = chat.reasoning();
    let mut tools = Vec::with_capacity(chat.tools.len());
    for tool in chat.tools {
        if tool["type"] != "function" || !tool["function"].is_object() {
            return Err(invalid("Only function tools are supported"));
        }
        let mut function = tool["function"].clone();
        function["type"] = json!("function");
        tools.push(function);
    }
    let mut tool_choice = chat.tool_choice;
    if tool_choice.is_object() && tool_choice["function"]["name"].is_string() {
        tool_choice = json!({"type":"function","name":tool_choice["function"]["name"]});
    }
    let format = chat.response_format.map(|format| {
        if format["type"] == "json_schema" && format["json_schema"].is_object() {
            let mut schema = format["json_schema"].clone();
            schema["type"] = json!("json_schema");
            schema
        } else {
            format
        }
    });
    let mut messages = Vec::new();
    for mut msg in chat.messages {
        let role = msg["role"]
            .as_str()
            .ok_or_else(|| invalid("A message is missing its role"))?
            .to_owned();
        let role = role.as_str();
        adopt_content_blocks(&mut msg, role);
        match role {
            "system" | "developer" | "user" | "tool" if msg["content"].is_null() => {
                return Err(invalid(format!("A {role} message requires non-null content")));
            }
            "tool" => {
                let content = &msg["content"];
                let output = if let Some(text) = content.as_str() {
                    json!(text)
                } else if let Some(parts) = content.as_array() {
                    let mut normalized = Vec::with_capacity(parts.len());
                    let mut all_text = true;
                    let mut combined = String::new();
                    for part in parts {
                        match part["type"].as_str() {
                            Some("text" | "input_text") => {
                                let t = part["text"]
                                    .as_str()
                                    .ok_or_else(|| invalid("Tool text part requires text"))?;
                                combined.push_str(t);
                                normalized.push(json!({"type": "input_text", "text": t}));
                            }
                            Some("image_url") => {
                                all_text = false;
                                normalized.push(normalize_image_url_part(part)?);
                            }
                            Some("input_image") => {
                                all_text = false;
                                normalized.push(part.clone());
                            }
                            Some("input_audio") => {
                                return Err(invalid("Audio input is not supported by this checkpoint"));
                            }
                            Some("input_video" | "video_url") => {
                                all_text = false;
                                normalized.push(normalize_video_part(part)?);
                            }
                            _ => return Err(invalid("Unsupported tool message content part")),
                        }
                    }
                    if all_text {
                        json!(combined)
                    } else {
                        json!(normalized)
                    }
                } else {
                    return Err(invalid("Tool content requires a string or content parts"));
                };
                messages.push(json!({"type":"function_call_output","call_id":msg["tool_call_id"],"output":output}));
            }
            "system" | "developer" | "user" | "assistant" => {
                if role == "assistant" {
                    let reasoning = ["reasoning_content", "reasoning", "thinking"]
                        .into_iter()
                        .find_map(|field| msg[field].as_str().filter(|text| !text.is_empty()));
                    if let Some(text) = reasoning {
                        messages.push(json!({"type":"reasoning","content":[{"type":"reasoning_text","text":text}]}));
                    }
                }
                let allow_video = role == "user";
                if let Some(parts) = msg["content"].as_array_mut() {
                    for part in parts {
                        match part["type"].as_str() {
                            Some("text") => part["type"] = json!("input_text"),
                            Some("image_url") => {
                                *part = normalize_image_url_part(part)?;
                            }
                            Some("input_text" | "input_image") => {}
                            Some("input_audio") => {
                                return Err(invalid("Audio input is not supported by this checkpoint"));
                            }
                            Some("input_video" | "video_url") => {
                                if !allow_video {
                                    return Err(invalid(
                                        "Video inputs are only allowed in user and tool messages",
                                    ));
                                }
                                *part = normalize_video_part(part)?;
                            }
                            _ => return Err(invalid("Unsupported message content part")),
                        }
                    }
                }
                let calls = msg.get_mut("tool_calls").map(Value::take);
                if !msg["content"].is_null() {
                    messages.push(msg);
                }
                if let Some(Value::Array(calls)) = calls {
                    for call in calls {
                        messages.push(json!({"type":"function_call","call_id":call["id"],
                            "name":call["function"]["name"],"arguments":call["function"]["arguments"]}));
                    }
                }
            }
            _ => return Err(invalid("Unsupported message role")),
        }
    }
    Ok(Create {
        model: Some(model.clone()),
        input: json!(messages),
        instructions: None,
        previous_response_id: None,
        store: false,
        stream: chat.stream,
        generate: true,
        tools,
        tool_choice,
        parallel_tool_calls: chat.parallel_tool_calls,
        text: json!({"format":format}),
        max_output_tokens: chat.max_completion_tokens.or(chat.max_tokens),
        temperature: chat.temperature,
        top_p: chat.top_p,
        top_k: chat.top_k,
        presence_penalty: chat.presence_penalty,
        seed: chat.seed,
        n: chat.n,
        stop: chat.stop,
        stop_token_ids: chat.stop_token_ids,
        logprobs: chat.logprobs,
        reasoning,
        precision: chat.precision,
        progress: false,
    })
}

pub(crate) async fn chat(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    request: std::result::Result<Json<Chat>, JsonRejection>,
) -> Result<Response> {
    let Json(chat) = request.map_err(crate::json_rejection)?;
    let include_usage = chat.stream_options["include_usage"] == true;
    let mut request = chat_request(&app, chat)?;
    request.progress = wants_progress(&headers);
    let stream = request.stream;
    let model = request.model.clone().expect("resolved text model");
    let execution = start(app.clone(), request, None, app.abort_inflight.child_token(), None).await?;
    let id = execution.id.replacen("resp_", "chatcmpl-", 1);
    let vf_precision = execution.precision.to_json();
    let created = now();
    let frames = execution.frames(false);
    if stream {
        let stream = async_stream::stream! {
            pin_mut!(frames);
            let mut tools = std::collections::BTreeMap::new();
            let mut has_tools = false;
            while let Some(Frame { wire, stop_reason, .. }) = frames.next().await {
                let kind = wire["type"].as_str().unwrap_or_default();
                let oi = wire["output_index"].as_u64().unwrap_or_default();
                let delta = match kind {
                    "response.created" => json!({"role":"assistant","content":""}),
                    "response.output_text.delta" => json!({"content":wire["delta"]}),
                    "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" =>
                        json!({"reasoning_content":wire["delta"]}),
                    "response.output_item.added" if wire["item"]["type"] == "function_call" => {
                        has_tools = true;
                        let index = tools.len();
                        tools.insert(oi, (index, false));
                        json!({"tool_calls":[{"index":index,"id":wire["item"]["call_id"],"type":"function",
                            "function":{"name":wire["item"]["name"],"arguments":""}}]})
                    }
                    "response.function_call_arguments.delta" | "response.function_call_arguments.done" => {
                        let Some((index, seen)) = tools.get_mut(&oi) else { continue; };
                        if kind.ends_with(".done") && *seen { continue; }
                        *seen = true;
                        let args = if kind.ends_with(".done") { &wire["arguments"] } else { &wire["delta"] };
                        json!({"tool_calls":[{"index":index,"function":{"arguments":args}}]})
                    }
                    PROGRESS_EVENT => {
                        yield Ok(Event::default().event(PROGRESS_EVENT).data(wire.to_string()));
                        continue;
                    }
                    "response.failed" => {
                        yield Ok(Event::default().data(json!({"error":wire["response"]["error"]}).to_string()));
                        break;
                    }
                    "response.completed" | "response.incomplete" => {
                        let reason = chat_reason(&wire["response"], has_tools, stop_reason);
                        let frame = chat_chunk(&id, &model, created, json!({}), Some(reason), &vf_precision);
                        yield Ok(Event::default().data(frame.to_string()));
                        if include_usage {
                            let usage = chat_usage(&wire["response"]["usage"]);
                            yield Ok(Event::default().data(json!({"id":id,"model":model,"created":created,
                                "object":"chat.completion.chunk","choices":[],"usage":usage,
                                "vf_precision":vf_precision}).to_string()));
                        }
                        break;
                    }
                    _ => continue,
                };
                yield Ok::<_,std::convert::Infallible>(Event::default()
                    .data(chat_chunk(&id, &model, created, delta, None, &vf_precision).to_string()));
            }
            yield Ok(Event::default().data("[DONE]"));
        };
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }
    pin_mut!(frames);
    let final_frame = frames
        .fold(None, |_, frame| std::future::ready(Some(frame)))
        .await
        .ok_or_else(Fault::internal)?;
    let response = &final_frame.wire["response"];
    if response["status"] == "failed" {
        return Ok(crate::terminal_fault_response(&response["error"]));
    }
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tools = Vec::new();
    for item in response["output"].as_array().into_iter().flatten() {
        match item["type"].as_str() {
            Some("message") => {
                text.push_str(item["content"][0]["text"].as_str().unwrap_or_default())
            }
            Some("reasoning") => {
                reasoning.push_str(item["content"][0]["text"].as_str()
                    .or_else(|| item["summary"][0]["text"].as_str()).unwrap_or_default())
            }
            Some("function_call") => tools.push(json!({"id":item["call_id"],"type":"function",
                "function":{"name":item["name"],"arguments":item["arguments"]}})),
            _ => {}
        }
    }
    let reason = chat_reason(response, !tools.is_empty(), final_frame.stop_reason);
    let mut message = json!({"role":"assistant","content":if text.is_empty() && !tools.is_empty() {
        Value::Null
    } else { json!(text) }});
    if !tools.is_empty() {
        message["tool_calls"] = json!(tools);
    }
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    Ok(Json(
        json!({"id":id,"object":"chat.completion","created":created,"model":model,
        "choices":[{"index":0,"message":message,"finish_reason":reason}],
        "usage":chat_usage(&response["usage"]),
        "vf_precision":response["vf_precision"].clone()}),
    )
    .into_response())
}

fn chat_reason(response: &Value, tools: bool, stop_reason: Option<StopReason>) -> &'static str {
    if matches!(response["incomplete_details"]["reason"].as_str(), Some("max_output_tokens" | "memory_pressure")) {
        "length"
    } else if tools && stop_reason != Some(StopReason::StopSequence) {
        "tool_calls"
    } else {
        "stop"
    }
}

fn chat_usage(usage: &Value) -> Value {
    let mut chat = json!({"prompt_tokens":usage["input_tokens"],"completion_tokens":usage["output_tokens"],
        "total_tokens":usage["total_tokens"],"prompt_tokens_details":usage["input_tokens_details"],
        "completion_tokens_details":usage["output_tokens_details"]});
    if let Some(timings) = usage.get("vf_timings") {
        chat["vf_timings"] = timings.clone();
    }
    chat
}

fn chat_chunk(
    id: &str,
    model: &str,
    created: i64,
    delta: Value,
    reason: Option<&str>,
    vf_precision: &Value,
) -> Value {
    json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,
        "choices":[{"index":0,"delta":delta,"finish_reason":reason}],
        "vf_precision":vf_precision})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::Coordinator;
    use crate::governor::DualGateBudget;
    use vesperforge::precision::{Plan, PrecisionMode};
    use vesperforge::protocol::SamplingSpec;
    use vesperforge::text::{CohortPrefill, CopyStep, MtpStep, TextError};
    use vesperforge::text_engine::{Facts, LaneSpec, Readout, SessionOpen};

    #[test]
    fn timings_usage_derives_rates_from_wall_clock_spans() {
        let timings = Timings {
            queue: Duration::from_millis(2),
            prefill: Duration::from_millis(500),
            decode: Duration::from_secs(1),
        };
        assert_eq!(timings.usage(400, 41), json!({
            "queue_ms":2.0,"prefill_ms":500.0,"decode_ms":1000.0,
            "prefill_tokens":400,"prefill_tok_s":800.0,"decode_tok_s":40.0,
        }));
        let empty = Timings::default().usage(0, 1);
        assert_eq!(empty["prefill_tok_s"], 0.0);
        assert_eq!(empty["decode_tok_s"], 0.0);
        assert_eq!(Timings::default().usage(64, 9)["prefill_tok_s"], 0.0);
        assert_eq!(timings.usage(0, 1)["prefill_tok_s"], 0.0);
        assert_eq!(timings.usage(0, 1)["decode_tok_s"], 0.0);

        let request: Create = serde_json::from_value(json!({"model":"test"})).unwrap();
        let mut projection = Projection::new("resp".into(), &request, &SamplingSpec::default(), PrecisionReport::default());
        projection.apply(SemanticEvent::ResponseStarted { response_id: "resp".into(), input_tokens: 500, cached_tokens: 100 });
        let completed = SemanticEvent::Completed {
            output_tokens: 41,
            stop_reason: StopReason::EndTurn,
            replay_segments: Vec::new(),
            tip_block_key: None,
        };
        let usage = projection.clone().finish(completed.clone(), None, 0, Some(timings)).pop().unwrap()["response"]["usage"].clone();
        assert_eq!(usage["input_tokens"], 500);
        assert_eq!(usage["vf_timings"], timings.usage(400, 41));
        assert_eq!(chat_usage(&usage)["vf_timings"], usage["vf_timings"]);
        assert_eq!(chat_usage(&usage)["prompt_tokens"], 500);
        let plain = projection.finish(completed, None, 0, None).pop().unwrap()["response"]["usage"].clone();
        assert!(plain.get("vf_timings").is_none());
        assert!(chat_usage(&plain).get("vf_timings").is_none());
    }

    #[test]
    fn content_blocks_replace_user_content_and_non_string_content_of_other_roles() {
        let blocks = json!([{"type": "text", "text": "from blocks"}]);
        for (role, content, extra, adopted) in [
            ("user", json!("text"), blocks.clone(), true),
            ("user", Value::Null, json!([]), true),
            ("assistant", Value::Null, blocks.clone(), true),
            ("system", json!([]), blocks.clone(), true),
            ("assistant", json!("text"), blocks.clone(), false),
            ("tool", Value::Null, json!([]), false),
            ("assistant", Value::Null, Value::Null, false),
        ] {
            let mut msg = json!({"role": role, "content": content.clone(), "content_blocks": extra.clone()});
            adopt_content_blocks(&mut msg, role);
            assert_eq!(msg["content"], if adopted { extra } else { content }, "{role}");
        }
    }

    #[test]
    fn progress_header_accepts_one_or_true() {
        for (value, wanted) in [(Some("1"), true), (Some("true"), true), (Some("True"), true), (Some("0"), false),
            (Some("false"), false), (Some("yes"), false), (None, false)]
        {
            let mut headers = HeaderMap::new();
            if let Some(value) = value {
                headers.insert("X-Vesperforge-Progress", value.parse().unwrap());
            }
            assert_eq!(wants_progress(&headers), wanted, "{value:?}");
        }
    }

    #[test]
    fn projection_turns_prefill_progress_into_an_unsequenced_frame() {
        let request: Create = serde_json::from_value(json!({"model":"test"})).unwrap();
        let mut projection = Projection::new("resp".into(), &request, &SamplingSpec::default(), PrecisionReport::default());
        let frames = projection.apply(SemanticEvent::PrefillProgress { completed: 100, total: 350 });
        assert_eq!(
            frames,
            [json!({
                "type": "response.vf.progress",
                "stage": "prefilling",
                "completed": 100,
                "total": 350,
                "vf_precision": PrecisionReport::default().to_json(),
            })]
        );
        assert_eq!(projection.sequence, 0);
    }

    #[derive(Default)]
    struct SingleShotDevice {
        fixture: Option<VisionFixture>,
        vision: u64,
        tables: u64,
    }

    struct VisionFixture {
        loads: Arc<std::sync::atomic::AtomicUsize>,
        idle_ready: Arc<std::sync::atomic::AtomicBool>,
        idle: Option<oneshot::Sender<Duration>>,
        opening: Option<(oneshot::Sender<()>, std::sync::mpsc::Receiver<()>)>,
    }

    const TEST_VISION_BYTES: u64 = 64;


    impl Device for SingleShotDevice {
        fn defers_prefill(&self) -> bool {
            false
        }
        fn open(&mut self, _: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
            if open.prompt == [98] {
                return Err(TextError::from("synthetic failure before vision residency"));
            }
            if self.unloaded_vision_bytes(&open) > 0 {
                self.vision = TEST_VISION_BYTES;
                let fixture = self.fixture.as_mut().unwrap();
                fixture.loads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if let Some((started, release)) = fixture.opening.take() {
                    let _ = started.send(());
                    release.recv().unwrap();
                }
            }
            if open.prompt == [99] {
                return Err(TextError::from("synthetic open failure"));
            }
            Ok(Opened::default())
        }
        fn vision_resident_bytes(&self) -> u64 {
            self.vision
        }
        fn unloaded_vision_bytes(&self, open: &SessionOpen) -> u64 {
            if self.fixture.is_some() && !open.media.is_empty() && self.vision == 0 && open.prompt != [97] {
                TEST_VISION_BYTES
            } else {
                0
            }
        }
        fn evict_idle_vision(&mut self, idle_for: Duration) -> u64 {
            if self.vision > 0 && let Some(fixture) = &mut self.fixture
                && fixture.idle_ready.load(std::sync::atomic::Ordering::Acquire)
            {
                if let Some(tx) = fixture.idle.take() {
                    let _ = tx.send(idle_for);
                }
                return std::mem::take(&mut self.vision);
            }
            0
        }
        fn close(&mut self, _: usize) {}
        fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
            Ok(())
        }
        fn facts(&self, _: usize) -> Facts {
            Facts {
                plan: Plan::EXACT,
                plain_plan: Plan::EXACT,
                guard_nax_width: false,
                mode: PrecisionMode::Exact,
                context_left: 8,
                prefill_remaining: 1,
                mtp_ready: false, dflash2_ready: false,
                copy_ready: false,
                capture_due: false,
                prefill_cohort: None,
                has_media: false,
            }
        }
        fn prefill(
            &mut self,
            _: usize,
            _: &Readout,
        ) -> std::result::Result<Option<u32>, TextError> {
            Ok(Some(7))
        }
        fn prefill_cohort(
            &mut self,
            _: &[usize],
            _: &[Readout],
        ) -> Vec<std::result::Result<CohortPrefill, TextError>> {
            unreachable!()
        }
        fn decode(&mut self, batch: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
            batch.iter().map(|_| Ok(8)).collect()
        }
        fn decode_one(
            &mut self,
            _: usize,
            _: u32,
            _: &Readout,
        ) -> std::result::Result<u32, TextError> {
            Ok(8)
        }
        fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> {
            unreachable!()
        }
        fn mtp_verify(
            &mut self,
            _: &[(usize, u32, u32, usize)],
        ) -> Vec<std::result::Result<MtpStep, TextError>> {
            unreachable!()
        }
        fn mtp_verify_constrained(
            &mut self,
            _: usize,
            _: u32,
            _: u32,
            _: usize,
            _: &mut vesperforge::grammar::Constraint,
        ) -> std::result::Result<MtpStep, TextError> {
            unreachable!()
        }
        fn dflash2_verify_constrained(
            &mut self,
            _: usize,
            _: u32,
            _: usize,
            _: &Readout,
            _: &mut vesperforge::grammar::Constraint,
        ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
            unreachable!()
        }
        fn copy_step(
            &mut self,
            _: usize,
            _: u32,
            _: usize,
        ) -> std::result::Result<CopyStep, TextError> {
            unreachable!()
        }
        fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
            Ok(None)
        }
        fn evict_tables_only(&mut self) -> u64 {
            std::mem::take(&mut self.tables)
        }
        fn evict(&mut self) -> u64 {
            std::mem::take(&mut self.tables) + std::mem::take(&mut self.vision)
        }
        fn now(&self) -> Duration {
            Duration::ZERO
        }
    }

    struct FinalBatchBackpressureRun;

    impl TextRun for FinalBatchBackpressureRun {
        fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
            Ok(TextStep::Finished {
                events: vec![
                    SemanticEvent::OutputTextDelta {
                        item_index: 0,
                        text: "a".into(),
                    },
                    SemanticEvent::OutputTextDelta {
                        item_index: 0,
                        text: "b".into(),
                    },
                ],
                terminal: SemanticEvent::Completed {
                    output_tokens: 1,
                    stop_reason: StopReason::EndTurn,
                    replay_segments: Vec::new(),
                    tip_block_key: None,
                },
            })
        }
        fn accept(&mut self, _: u32) -> Result<TextStep> {
            unreachable!()
        }
        fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
            Err(fault)
        }
        fn interrupt(&mut self) -> SemanticEvent {
            failed(&Fault::new("cancelled", "interrupted"))
        }
    }

    struct VisionTestLoader(std::sync::Mutex<Option<SingleShotDevice>>);

    impl crate::coordinator::ModelLoader for VisionTestLoader {
        fn start_load(&self, _: &crate::registry::ModelSpec) -> Result<Box<dyn crate::coordinator::ShardLoader>> {
            Ok(Box::new(VisionTestLoader(std::sync::Mutex::new(self.0.lock().unwrap().take()))))
        }
    }

    impl crate::coordinator::ShardLoader for VisionTestLoader {
        fn advance(&mut self) -> Result<crate::coordinator::LoadStep> {
            let device = self.0.get_mut().unwrap().take().unwrap();
            let resident = 100 + device.tables;
            Ok(crate::coordinator::LoadStep::Ready {
                device: Box::new(device), resident_wired: resident, resident_peak: resident,
            })
        }
    }

    fn vision_test_coordinator(multi: bool, cap: u64, device: SingleShotDevice) -> Coordinator {
        let budget = DualGateBudget {
            metal_cap_bytes: cap, policy_cap_bytes: cap, os_reserve_bytes: 0, max_active_lanes: 4,
        };
        let options = crate::coordinator::TextOptions { stall_limit: Duration::from_secs(5) };
        let available = || 1 << 30;
        let timeout = Duration::from_secs(5);
        let tables = device.tables;
        let resident = Memory { wired: 100 + tables, peak: 100 + tables };
        if !multi {
            return Coordinator::with_text(
                budget, timeout, available, resident, resident, options, move || Ok(Box::new(device)),
            ).unwrap().with_memory_pressure_sampler(|| 0);
        }
        let config = crate::config::Config::parse_toml(
            "[models.alpha]\npath = \"/example/alpha\"\nkind = \"text\"\n",
        ).unwrap();
        let registry = crate::registry::ModelRegistry::from_config(&config).unwrap();
        let mut spec = (**registry.specs().next().unwrap()).clone();
        spec.estimate_available = true;
        spec.full_wired_bytes = resident.wired;
        spec.full_peak_bytes = resident.peak;
        spec.min_wired_bytes = 100;
        spec.min_peak_bytes = 100;
        spec.load_peak_wired_bytes = resident.wired;
        spec.load_peak_bytes = resident.peak;
        spec.l1_reclaimable_bytes = tables;
        spec.pinned = true;
        Coordinator::with_multi_model(
            crate::admission::AdmissionConfig {
                budget, max_queued: 8, max_queue_bytes: 4096, max_stall_ms: 5000,
                native_working_set_bytes: None,
            },
            timeout, available, options, crate::registry::ModelRegistry::new(vec![spec]).unwrap(),
            Arc::new(VisionTestLoader(std::sync::Mutex::new(Some(device)))),
        ).unwrap().with_memory_pressure_sampler(|| 0)
    }

    fn vision_test_lane(
        token: u32, media: bool, base: u64, per_token: u64, reserved: u64, max_tokens: u64,
    ) -> (TextLane, mpsc::Receiver<Credited>, oneshot::Receiver<Terminal>) {
        let (events, events_rx) = mpsc::channel(8);
        let (terminal, terminal_rx) = oneshot::channel();
        let vision_bytes = if media { TEST_VISION_BYTES } else { 0 };
        let media = media.then(|| vesperforge::text_engine::MediaAttachment {
            offset: 0, first_row: 0, rows: 1,
            input: Arc::new(vesperforge::vision::DecodedImageInput {
                width: 1, height: 1, rgb: Arc::from([0; 3]), sha256: [token as u8; 32],
                grid_thw: [1, 1, 1], rows: 1, is_video: false,
            }),
        });
        let lane = TextLane {
            prepared: PreparedText {
                vision_bytes,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![token], context: Some(reserved as usize), stop_ids: Vec::new(),
                        mode: PrecisionMode::Exact, plan: Plan::EXACT, mtp: false, dflash2: false,
                        snapshots: None, media: media.into_iter().collect(), qsa_paging: text_engine::QsaPagingPolicy::Disabled,
                    },
                    readout: Readout { spec: SamplingSpec::default(), mask: None },
                    limit: 1,
                },
                budget: LaneBudget {
                    base, per_token, step_tokens: 0, max_tokens,
                    growth_peak_per_token: 0, deepseek41: None, qsa_paged: None,
                },
                run: Box::new(FinalBatchBackpressureRun),
            },
            reserved,
            link: Link {
                cancel: CancellationToken::new(), events, terminal: Some(terminal),
                bytes: Arc::new(Semaphore::new(4096)), max_bytes: 4096,
                pending: VecDeque::new(), pending_terminal: None, output_bytes: 0,
                output_cap: 4096, stop: None, progress: false, queued_at: Instant::now(), _scope: None,
            },
        };
        (lane, events_rx, terminal_rx)
    }

    async fn vision_test_lease(coord: &Coordinator, lane: &TextLane) -> Lease {
        coord.admit_text(
            "alpha".into(), lane.prepared.budget.memory(lane.reserved).unwrap(),
            lane.prepared.vision_bytes, 1, lane.link.cancel.clone(),
        ).await.unwrap()
    }

    #[tokio::test]
    async fn concurrent_media_joins_share_one_vision_reservation_and_release_on_idle() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        for multi in [false, true] {
            let loads = Arc::new(AtomicUsize::new(0));
            let idle_ready = Arc::new(AtomicBool::new(false));
            let (idle, swept) = oneshot::channel();
            let (opening, opened) = oneshot::channel();
            let (release, wait) = std::sync::mpsc::channel();
            let device = SingleShotDevice {
                fixture: Some(VisionFixture {
                    loads: loads.clone(), idle_ready: idle_ready.clone(), idle: Some(idle),
                    opening: Some((opening, wait)),
                }),
                ..SingleShotDevice::default()
            };
            let coord = vision_test_coordinator(multi, 100 + TEST_VISION_BYTES + 4 * 16, device);
            let mut requests = Vec::new();
            for token in [10, 99, 11, 12] {
                let (lane, events, done) = vision_test_lane(token, true, 16, 0, 4, 4);
                let lease = vision_test_lease(&coord, &lane).await;
                if token == 12 {
                    lane.link.cancel.cancel();
                }
                requests.push((token, lane, lease, events, done));
            }
            assert_eq!(coord.reserved_lane_wired(), 64 + if multi { TEST_VISION_BYTES } else { 0 });
            let mut replies = Vec::new();
            if multi {
                // Open an admitted follower while the first grant still holds the encoder allowance.
                requests.swap(0, 2);
            }
            for (token, lane, lease, events, done) in requests {
                coord.enqueue_text("alpha".into(), lease, lane).unwrap();
                replies.push((token, events, done));
            }
            opened.await.unwrap();
            let peak = coord.reserved_lane_wired() + coord.resident_memory().wired;
            release.send(()).unwrap();
            assert_eq!(peak, 100 + TEST_VISION_BYTES + 4 * 16);
            for (token, _events, done) in replies {
                let reply = done.await.unwrap();
                assert_eq!(reply.fault.is_some(), matches!(token, 99 | 12));
            }
            coord.device_barrier().await;
            coord.device_barrier().await;
            assert_eq!(coord.active_lanes(), 0);
            assert_eq!(coord.reserved_lane_wired(), 0);
            assert_eq!(coord.resident_memory().wired, 100 + TEST_VISION_BYTES);
            assert_eq!(loads.load(Ordering::Acquire), 1);

            idle_ready.store(true, Ordering::Release);
            tokio::time::timeout(Duration::from_secs(5), swept).await.unwrap().unwrap();
            coord.device_barrier().await;
            assert_eq!(coord.resident_memory(), Memory { wired: 100, peak: 100 });
        }
    }

    #[tokio::test]
    async fn cold_media_queue_progresses_with_one_encoder_and_one_lane() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for cancel_at in [None, Some("before_submit"), Some("before_open")] {
            let loads = Arc::new(AtomicUsize::new(0));
            let (opening, started) = oneshot::channel();
            let (release, wait) = std::sync::mpsc::channel();
            let device = SingleShotDevice {
                fixture: Some(VisionFixture {
                    loads: loads.clone(), idle_ready: Arc::default(), idle: None,
                    opening: Some((opening, wait)),
                }),
                ..SingleShotDevice::default()
            };
            let coord = vision_test_coordinator(true, 180, device);
            let (first, _first_events, first_done) = vision_test_lane(10, true, 16, 0, 4, 4);
            let (second, _second_events, second_done) = vision_test_lane(11, true, 16, 0, 4, 4);
            let first_lease = vision_test_lease(&coord, &first).await;
            let pending_second = coord.enqueue_model_with_vision(
                "alpha".into(), Memory { wired: 16, peak: 16 }, TEST_VISION_BYTES, 1, None, second.link.cancel.clone(),
            ).await.unwrap();
            assert_eq!(coord.active_lanes(), 1);
            assert_eq!(coord.resident_memory().wired + coord.reserved_lane_wired(), 180);

            if cancel_at == Some("before_submit") {
                first.link.cancel.cancel();
                drop(first_lease);
                drop(first);
            } else {
                if cancel_at == Some("before_open") {
                    first.link.cancel.cancel();
                }
                coord.enqueue_text("alpha".into(), first_lease, first).unwrap();
            }
            let mut second = Some(second);
            let mut pending_second = Some(pending_second);
            if cancel_at.is_some() {
                let lease = tokio::time::timeout(Duration::from_secs(5), pending_second.take().unwrap().wait()).await.unwrap().unwrap();
                coord.enqueue_text("alpha".into(), lease, second.take().unwrap()).unwrap();
            }
            tokio::time::timeout(Duration::from_secs(5), started).await.unwrap().unwrap();
            let peak = coord.resident_memory().wired + coord.reserved_lane_wired();
            release.send(()).unwrap();
            assert_eq!(peak, 180);
            if let Some(pending) = pending_second {
                assert!(first_done.await.unwrap().fault.is_none());
                let lease = tokio::time::timeout(Duration::from_secs(5), pending.wait()).await.unwrap().unwrap();
                coord.enqueue_text("alpha".into(), lease, second.take().unwrap()).unwrap();
            }
            assert!(second_done.await.unwrap().fault.is_none());
            assert_eq!(loads.load(Ordering::Acquire), 1);
            coord.device_barrier().await;
            coord.device_barrier().await;
            assert_eq!(coord.active_lanes(), 0);
            assert_eq!(coord.reserved_lane_wired(), 0);
            assert_eq!(coord.resident_memory(), Memory { wired: 164, peak: 164 });
        }
    }

    #[tokio::test]
    async fn cold_vision_budget_survives_a_failed_open_or_cache_hit() {
        use std::sync::atomic::Ordering;
        for token in [97, 98] {
            let loads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let device = SingleShotDevice {
                fixture: Some(VisionFixture {
                    loads: loads.clone(), idle_ready: Arc::default(), idle: None, opening: None,
                }),
                ..SingleShotDevice::default()
            };
            let coord = vision_test_coordinator(true, 196, device);
            let (first, _first_events, first_done) = vision_test_lane(token, true, 16, 0, 4, 4);
            let (second, _second_events, second_done) = vision_test_lane(10, true, 16, 0, 4, 4);
            let (text, _text_events, text_done) = vision_test_lane(11, false, 32, 0, 4, 4);
            let first_lease = vision_test_lease(&coord, &first).await;
            let second_lease = vision_test_lease(&coord, &second).await;
            let pending_text = coord.enqueue_model(
                "alpha".into(), Memory { wired: 32, peak: 32 }, 1, None, text.link.cancel.clone(),
            ).await.unwrap();
            assert_eq!(coord.reserved_lane_wired(), 96);

            coord.enqueue_text("alpha".into(), first_lease, first).unwrap();
            assert_eq!(first_done.await.unwrap().fault.is_some(), token == 98);
            coord.device_barrier().await;
            coord.device_barrier().await;
            assert_eq!(coord.resident_memory().wired, 100);
            assert_eq!(coord.active_lanes(), 1);
            assert_eq!(coord.reserved_lane_wired(), 80);

            coord.enqueue_text("alpha".into(), second_lease, second).unwrap();
            assert!(second_done.await.unwrap().fault.is_none());
            let lease = tokio::time::timeout(Duration::from_secs(5), pending_text.wait()).await.unwrap().unwrap();
            coord.enqueue_text("alpha".into(), lease, text).unwrap();
            assert!(text_done.await.unwrap().fault.is_none());
            assert_eq!(loads.load(Ordering::Acquire), 1);
        }
    }

    #[tokio::test]
    async fn waiting_media_lane_preserves_its_resident_encoder() {
        use std::sync::atomic::Ordering;
        struct HoldOutputRun;
        impl TextRun for HoldOutputRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                Ok(TextStep::Decode(vec![SemanticEvent::OutputTextDelta { item_index: 0, text: "a".into() }]))
            }
            fn accept(&mut self, token: u32) -> Result<TextStep> {
                FinalBatchBackpressureRun.start(Opened::default(), token)
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
                Err(fault)
            }
            fn interrupt(&mut self) -> SemanticEvent {
                FinalBatchBackpressureRun.interrupt()
            }
        }

        let loads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let device = SingleShotDevice {
            fixture: Some(VisionFixture {
                loads: loads.clone(), idle_ready: Arc::default(), idle: None, opening: None,
            }),
            ..SingleShotDevice::default()
        };
        let coord = vision_test_coordinator(true, 180, device);
        let (mut first, _first_events, first_done) = vision_test_lane(10, true, 16, 0, 4, 4);
        first.prepared.lane.limit = 2;
        first.prepared.run = Box::new(HoldOutputRun);
        let held_credit = first.link.bytes.clone().try_acquire_many_owned(4096).unwrap();
        let lease = vision_test_lease(&coord, &first).await;
        coord.enqueue_text("alpha".into(), lease, first).unwrap();
        coord.device_barrier().await;
        assert_eq!(coord.resident_memory().wired, 164);
        assert_eq!(coord.reserved_lane_wired(), 16);

        let (second, _second_events, second_done) = vision_test_lane(11, true, 16, 0, 4, 4);
        let pending = coord.enqueue_model_with_vision(
            "alpha".into(), Memory { wired: 16, peak: 16 }, second.prepared.vision_bytes, 1, None,
            second.link.cancel.clone(),
        ).await.unwrap();
        coord.device_barrier().await;
        assert_eq!(coord.resident_memory().wired, 164);
        assert_eq!(coord.active_lanes(), 1);
        assert_eq!(coord.reserved_lane_wired(), 16);
        drop(held_credit);
        coord.device_barrier().await;

        assert!(tokio::time::timeout(Duration::from_secs(5), first_done).await.unwrap().unwrap().fault.is_none());
        let lease = tokio::time::timeout(Duration::from_secs(5), pending.wait()).await.unwrap().unwrap();
        coord.enqueue_text("alpha".into(), lease, second).unwrap();
        assert!(second_done.await.unwrap().fault.is_none());
        assert_eq!(loads.load(Ordering::Acquire), 1);
    }

    async fn warm_vision_with_tables(
        cap: u64, tables: u64,
    ) -> (Coordinator, Arc<std::sync::atomic::AtomicUsize>) {
        let loads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let device = SingleShotDevice {
            fixture: Some(VisionFixture {
                loads: loads.clone(), idle_ready: Arc::default(), idle: None, opening: None,
            }),
            tables,
            ..SingleShotDevice::default()
        };
        let coord = vision_test_coordinator(true, cap, device);
        let (warmup, _events, done) = vision_test_lane(10, true, 16, 0, 4, 4);
        let lease = vision_test_lease(&coord, &warmup).await;
        coord.enqueue_text("alpha".into(), lease, warmup).unwrap();
        assert!(done.await.unwrap().fault.is_none());
        coord.device_barrier().await;
        coord.device_barrier().await;
        assert_eq!(coord.reserved_lane_wired(), 0);
        assert_eq!(coord.resident_memory().wired, 100 + tables + TEST_VISION_BYTES);
        (coord, loads)
    }

    #[tokio::test]
    async fn warm_media_request_reclaims_tables_and_reuses_vision() {
        let (coord, loads) = warm_vision_with_tables(212, 32).await;
        let (lane, _events, done) = vision_test_lane(11, true, 32, 0, 4, 4);
        let lease = tokio::time::timeout(Duration::from_secs(5), vision_test_lease(&coord, &lane))
            .await.unwrap();
        assert_eq!(coord.resident_memory().wired, 164);
        assert_eq!(coord.reserved_lane_wired(), 32);
        coord.enqueue_text("alpha".into(), lease, lane).unwrap();
        assert!(done.await.unwrap().fault.is_none());
        assert_eq!(loads.load(std::sync::atomic::Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn warm_media_request_above_the_static_floor_is_rejected_at_enqueue() {
        let (coord, loads) = warm_vision_with_tables(180, 0).await;
        let error = match coord.enqueue_model_with_vision(
            "alpha".into(), Memory { wired: 32, peak: 32 }, TEST_VISION_BYTES, 1, None,
            CancellationToken::new(),
        ).await {
            Ok(_) => panic!("oversized media request entered the queue"),
            Err(error) => error,
        };
        assert_eq!(error.code, "request_too_large_for_model");
        assert_eq!(coord.resident_memory().wired, 164);
        assert_eq!(coord.reserved_lane_wired(), 0);
        assert_eq!(loads.load(std::sync::atomic::Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn inline_growth_reclaims_vision_once_while_its_batch_is_ticking() {
        for per_token in [16, 96] {
            let device = SingleShotDevice {
                fixture: Some(VisionFixture {
                    loads: Arc::default(), idle_ready: Arc::default(), idle: None, opening: None,
                }),
                tables: 8,
                ..SingleShotDevice::default()
            };
            let cap = 100 + TEST_VISION_BYTES + per_token;
            let coord = vision_test_coordinator(true, cap, device);

            // First force a table eviction, leaving the model in its degraded tier.
            let (text, _events, done) = vision_test_lane(10, false, cap - 108 - 4, 4, 1, 3);
            let lease = vision_test_lease(&coord, &text).await;
            coord.enqueue_text("alpha".into(), lease, text).unwrap();
            assert!(done.await.unwrap().fault.is_none());
            coord.device_barrier().await;
            coord.device_barrier().await;
            assert_eq!(coord.resident_memory().wired, 100);

            // The smaller growth can target its own in-tick batch. The larger growth
            // cannot fit even after reclaiming two copies of the encoder.
            let (image, _events, done) = vision_test_lane(11, true, 0, per_token, 1, 3);
            let lease = vision_test_lease(&coord, &image).await;
            coord.enqueue_text("alpha".into(), lease, image).unwrap();
            assert_eq!(done.await.unwrap().fault.is_some(), per_token == 96);
            coord.device_barrier().await;
            coord.device_barrier().await;
            assert_eq!(coord.resident_memory(), Memory { wired: 100, peak: 100 });
            assert_eq!(coord.reserved_lane_wired(), 0);
        }
    }

    #[test]
    fn final_batch_backpressure_stamps_stall_and_unlocks_on_tighten() {
        let coord = Coordinator::new(
            DualGateBudget {
                metal_cap_bytes: 1 << 20,
                policy_cap_bytes: 1 << 20,
                os_reserve_bytes: 0,
                max_active_lanes: 1,
            },
            Duration::from_secs(1),
            || 1 << 20,
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let mem = Memory { wired: 100, peak: 100 };
        let lease = coord.reserve_text(mem).unwrap();
        assert_eq!(coord.reserve_text(mem).err().unwrap().code, "lane_limit");

        let (events_tx, _events_rx) = mpsc::channel(2);
        let bytes = Arc::new(Semaphore::new(4096));
        let prefill_credit = bytes.clone().try_acquire_many_owned(1).unwrap();
        events_tx
            .try_send((
                StreamEvent::Semantic(SemanticEvent::OutputTextDelta {
                    item_index: 0,
                    text: "0".into(),
                }),
                prefill_credit,
            ))
            .unwrap();
        let (terminal_tx, mut terminal_rx) = oneshot::channel();
        let lane = TextLane {
            prepared: PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![1],
                        context: Some(8),
                        stop_ids: Vec::new(),
                        mode: PrecisionMode::Exact,
                        plan: Plan::EXACT,
                        mtp: false, dflash2: false,
                        qsa_paging: Default::default(),
                        snapshots: None, media: Vec::new() },
                    limit: 4,
                    readout: Readout {
                        spec: SamplingSpec::default(),
                        mask: None,
                    },
                },
                budget: LaneBudget {
                    base: 100,
                    per_token: 0,
                    step_tokens: 8,
                    max_tokens: 8,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                run: Box::new(FinalBatchBackpressureRun),
            },
            reserved: 8,
            link: Link {
                cancel: CancellationToken::new(),
                events: events_tx,
                terminal: Some(terminal_tx),
                bytes,
                max_bytes: 4096,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                output_cap: 4096,
                stop: None,
                progress: false,
                queued_at: Instant::now(),
                _scope: None,
            },
        };

        let mut batch = TextBatch::new(Box::new(SingleShotDevice::default()), Duration::from_secs(60));
        batch.join(lane, lease, 0);
        assert!(batch.runnable());

        batch.tick(|| false, |_| Ok(()));
        assert!(!batch.idle(), "closed lane with pending events must keep its lease");
        assert!(!batch.runnable(), "stalled lane waits while stall_limit has not elapsed");
        assert_eq!(coord.reserve_text(mem).err().unwrap().code, "lane_limit");

        batch.set_stall_limit(Duration::ZERO);
        assert!(
            batch.runnable(),
            "tightening stall limit to zero must wake a final-batch stalled lane"
        );

        batch.tick(|| false, |_| Ok(()));
        assert!(batch.idle(), "stalled lane must terminate and release its lease");
        let terminal = terminal_rx.try_recv().expect("terminal event");
        match terminal.event {
            SemanticEvent::Failed { code, .. } => assert_eq!(code, "client_stalled"),
            other => panic!("expected client_stalled failure, got {other:?}"),
        }
        let _reclaimed = coord
            .reserve_text(mem)
            .ok()
            .expect("lease must be freed once final-batch stalled lane ends");
    }

    #[test]
    fn json_byte_len_matches_serde_json_to_vec_len() {
        let samples = [
            json!(null),
            json!("plain text with quotes \" and unicode 中文 and newline\n"),
            json!([{"type":"message","role":"user","content":"hello"},{"type":"message","role":"assistant","content":"world"}]),
            json!({"nested":{"numbers":[0, -1, 3.14159, true, false, null],"empty":{}}}),
        ];
        for sample in &samples {
            assert_eq!(
                json_byte_len(sample).unwrap(),
                serde_json::to_vec(sample).unwrap().len(),
            );
        }
    }

    #[test]
    fn projection_delta_first_and_subsequent_frames_match_wire_contract() {
        let request: Create = serde_json::from_value(json!({"model":"test","stream":true})).unwrap();
        let mut proj = Projection::new("resp_1".into(), &request, &SamplingSpec::default(), PrecisionReport::default());
        let first = proj.apply(SemanticEvent::OutputTextDelta {
            item_index: 0,
            text: "Hel".into(),
        });
        assert_eq!(first.len(), 3);
        assert_eq!(first[0]["type"], "response.output_item.added");
        assert_eq!(first[0]["item"]["id"], "resp_1_0");
        assert_eq!(first[1]["type"], "response.content_part.added");
        assert_eq!(first[1]["item_id"], "resp_1_0");
        assert_eq!(first[2]["type"], "response.output_text.delta");
        assert_eq!(first[2]["item_id"], "resp_1_0");
        assert_eq!(first[2]["delta"], "Hel");

        let second = proj.apply(SemanticEvent::OutputTextDelta {
            item_index: 0,
            text: "lo".into(),
        });
        assert_eq!(second.len(), 1);
        assert_eq!(second[0]["type"], "response.output_text.delta");
        assert_eq!(second[0]["item_id"], "resp_1_0");
        assert_eq!(second[0]["delta"], "lo");
        assert_eq!(second[0]["sequence_number"], 3);
        assert_eq!(proj.items[&0].value["content"][0]["text"], "Hello");
    }

    #[test]
    fn grow_spill_during_tick_skips_removed_lane_in_both_orders() {
        use vesperforge::context_store::memory::MemoryStore;
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{SnapshotRecord, SNAPSHOT_BLOCK};
        use vesperforge::text_engine::SuspendedDeviceState;

        struct TwoLaneGrowDevice {
            slots: BTreeMap<usize, (u32, usize, Vec<u32>)>,
        }

        impl Device for TwoLaneGrowDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                let tag = open.prompt[0];
                self.slots.insert(slot, (tag, if tag == 1 { 1 } else { 0 }, open.prompt));
                Ok(Opened {
                    cached_tokens: if tag == 1 { 64 } else { 0 },
                    ..Opened::default()
                })
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, slot: usize) -> Facts {
                let (tag, phase, prompt) = &self.slots[&slot];
                let prefill_remaining = if *tag == 1 {
                    prompt.len().saturating_sub(phase * SNAPSHOT_BLOCK)
                } else {
                    1
                };
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: if *tag == 2 { 1 } else { 1024 },
                    prefill_remaining,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool {
                false
            }
            fn prefill(
                &mut self,
                slot: usize,
                _: &Readout,
            ) -> std::result::Result<Option<u32>, TextError> {
                let (tag, phase, _) = self.slots.get_mut(&slot).unwrap();
                if *tag == 1 {
                    match *phase {
                        0 => {
                            *phase = 1;
                            Ok(None)
                        }
                        1 => {
                            *phase = 2;
                            Ok(None)
                        }
                        _ => Ok(Some(101)),
                    }
                } else {
                    Ok(Some(202))
                }
            }
            fn prefill_cohort(
                &mut self,
                _: &[usize],
                _: &[Readout],
            ) -> Vec<std::result::Result<CohortPrefill, TextError>> {
                unreachable!()
            }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                lanes
                    .iter()
                    .map(|&(slot, _)| {
                        let tag = self.slots[&slot].0;
                        Ok(if tag == 1 { 102 } else { 203 })
                    })
                    .collect()
            }
            fn decode_one(
                &mut self,
                slot: usize,
                _: u32,
                _: &Readout,
            ) -> std::result::Result<u32, TextError> {
                let tag = self.slots[&slot].0;
                Ok(if tag == 1 { 102 } else { 203 })
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> {
                unreachable!()
            }
            fn mtp_verify(
                &mut self,
                _: &[(usize, u32, u32, usize)],
            ) -> Vec<std::result::Result<MtpStep, TextError>> {
                unreachable!()
            }
            fn mtp_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: u32,
                _: usize,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<MtpStep, TextError> {
                unreachable!()
            }
            fn dflash2_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: usize,
                _: &Readout,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
                unreachable!()
            }
            fn copy_step(
                &mut self,
                _: usize,
                _: u32,
                _: usize,
            ) -> std::result::Result<CopyStep, TextError> {
                unreachable!()
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn evict(&mut self) -> u64 {
                0
            }
            fn now(&self) -> Duration {
                Duration::ZERO
            }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.slots.get(&slot).is_some_and(|(tag, phase, _)| *tag == 1 && *phase >= 1)
            }
            fn suspend_slot(
                &mut self,
                slot: usize,
                _: bool,
                _deadline: Instant,
            ) -> std::result::Result<Option<SuspendedDeviceState>, TextError> {
                let Some((tag, phase, prompt)) = self.slots.get(&slot).cloned() else {
                    return Ok(None);
                };
                if tag != 1 || phase == 0 {
                    return Ok(None);
                }
                self.slots.remove(&slot);
                let scope = CacheScope::memory(MemoryStore::new(1 << 20));
                let domain = Domain::new([8; 32], b"grow-spill-test".to_vec());
                scope
                    .store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block {
                                end: end as usize,
                                bytes: b"b",
                                cells: 0,
                            })
                        }) && sink(SnapshotRecord::Anchor {
                            end: SNAPSHOT_BLOCK,
                            bytes: b"a",
                        })
                    })
                    .unwrap();
                let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
                Ok(Some(SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: false,
                    live_qsa_paging_disabled: false,
                    qsa_paging: Default::default(),
                }))
            }
            fn resume_slot(
                &mut self,
                slot: usize,
                state: SuspendedDeviceState,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                let tag = state.prompt[0];
                self.slots.insert(slot, (tag, 2, state.prompt));
                // Report a larger internal restore count. TextBatch must keep the original
                // external cached_tokens (64) rather than overwriting it with SNAPSHOT_BLOCK.
                Ok(Opened {
                    cached_tokens: SNAPSHOT_BLOCK,
                    ..Opened::default()
                })
            }
        }

        struct RecordingRun {
            limit: u64,
            produced: u64,
            seen_cached: Arc<std::sync::atomic::AtomicUsize>,
        }

        impl TextRun for RecordingRun {
            fn start(&mut self, opened: Opened, _: u32) -> Result<TextStep> {
                self.seen_cached
                    .store(opened.cached_tokens, std::sync::atomic::Ordering::Release);
                self.produced += 1;
                if self.produced >= self.limit {
                    Ok(TextStep::Finished {
                        events: Vec::new(),
                        terminal: SemanticEvent::Completed {
                            output_tokens: self.produced,
                            stop_reason: StopReason::EndTurn,
                            replay_segments: Vec::new(),
                            tip_block_key: None,
                        },
                    })
                } else {
                    Ok(TextStep::Decode(Vec::new()))
                }
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> {
                self.produced += 1;
                if self.produced >= self.limit {
                    Ok(TextStep::Finished {
                        events: Vec::new(),
                        terminal: SemanticEvent::Completed {
                            output_tokens: self.produced,
                            stop_reason: StopReason::EndTurn,
                            replay_segments: Vec::new(),
                            tip_block_key: None,
                        },
                    })
                } else {
                    Ok(TextStep::Decode(Vec::new()))
                }
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
                Err(fault)
            }
            fn interrupt(&mut self) -> SemanticEvent {
                failed(&Fault::new("cancelled", "interrupted"))
            }
        }

        // Run both join orders: (grower=0, victim=1) and (victim=0, grower=1).
        for grower_first in [true, false] {
            let mem = Memory {
                wired: 1024,
                peak: 1024,
            };
            // Budget fits 2 lanes initially (2048), but growing the grower by +1024 exceeds
            // 2048 until the paused victim (1024) is spilled to disk.
            let budget = DualGateBudget {
                metal_cap_bytes: 2048,
                policy_cap_bytes: 2048,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            };
            let coord = Coordinator::new(budget, Duration::from_secs(1), || 8192).unwrap().with_memory_pressure_sampler(|| 0);
            let lease_a = coord.reserve_text(mem).unwrap();
            let lease_b = coord.reserve_text(mem).unwrap();

            let make_lane = |tag: u32, grow: bool| {
                let (events_tx, events_rx) = mpsc::channel(32);
                let (terminal_tx, terminal_rx) = oneshot::channel();
                let seen_cached = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
                let mut prompt = vec![tag];
                if tag == 1 {
                    prompt.resize(SNAPSHOT_BLOCK * 3, 7);
                } else {
                    prompt.resize(4, 9);
                }
                let reserved = if grow { prompt.len() } else { 1024 };
                let limit = 2;
                let lane = TextLane {
                    prepared: PreparedText {
                        vision_bytes: 0,
                        lane: LaneSpec {
                            open: SessionOpen {
                                prompt,
                                context: Some(reserved),
                                stop_ids: Vec::new(),
                                mode: PrecisionMode::Exact,
                                plan: Plan::EXACT,
                                mtp: false,
                                dflash2: false,
                                snapshots: None,
                                media: Vec::new(),
                                qsa_paging: Default::default(),
                            },
                            limit,
                            readout: Readout {
                                spec: SamplingSpec::default(),
                                mask: None,
                            },
                        },
                        budget: LaneBudget {
                            base: 1024,
                            per_token: if grow { 256 } else { 0 },
                            step_tokens: 2,
                            max_tokens: 2048,
                            growth_peak_per_token: 0,
                            deepseek41: None,
                            qsa_paged: None,
                        },
                        run: Box::new(RecordingRun {
                            limit,
                            produced: 0,
                            seen_cached: seen_cached.clone(),
                        }),
                    },
                    reserved: reserved as u64,
                    link: Link {
                        cancel: CancellationToken::new(),
                        events: events_tx,
                        terminal: Some(terminal_tx),
                        bytes: Arc::new(Semaphore::new(4096)),
                        max_bytes: 4096,
                        pending: VecDeque::new(),
                        pending_terminal: None,
                        output_bytes: 0,
                        output_cap: 4096,
                        stop: None,
                        progress: false,
                        queued_at: Instant::now(),
                        _scope: None,
                    },
                };
                (lane, events_rx, terminal_rx, seen_cached)
            };

            let (victim_lane, _victim_events, mut victim_rx, victim_cached) = make_lane(1, false);
            let (grower_lane, _grower_events, mut grower_rx, _) = make_lane(2, true);

            let mut batch = TextBatch::new(
                Box::new(TwoLaneGrowDevice {
                    slots: BTreeMap::new(),
                }),
                Duration::from_secs(60),
            );
            batch.set_suspend_min_tokens(0);

            if grower_first {
                batch.join(grower_lane, lease_a, 0);
                batch.join(victim_lane, lease_b, 0);
            } else {
                batch.join(victim_lane, lease_a, 0);
                batch.join(grower_lane, lease_b, 0);
            }

            let mut suspended_events = 0usize;
            let mut blocked_ordinary_while_suspended = false;
            for _ in 0..32 {
                if batch.idle() {
                    break;
                }
                batch.tick(|| false, |event| match event {
                    BatchEvent::LaneSuspended { .. } => {
                        suspended_events += 1;
                        Ok(())
                    }
                    BatchEvent::TryAcquireResume { memory, out, .. } => {
                        if !blocked_ordinary_while_suspended {
                            let Err(err) = coord.reserve_text(Memory { wired: 1024, peak: 1024 })
                            else {
                                panic!("ordinary reserve must be blocked while grow-spilled lane is suspended");
                            };
                            assert_eq!(err.code, "memory_pressure");
                            blocked_ordinary_while_suspended = true;
                        }
                        *out = Some(coord.reserve_text_for_resume(memory)?);
                        Ok(())
                    }
                    BatchEvent::ReleaseResident { .. }
                    | BatchEvent::LaneSuspendAborted { .. }
                    | BatchEvent::SuspendedDropped { .. }
                    | BatchEvent::GrantReleased { .. } => Ok(()),
                    BatchEvent::TryGrow { .. } => Err(Fault::new("memory_pressure", "grow")),
                });
            }
            assert!(batch.idle(), "grower_first={grower_first}: batch must finish cleanly");
            assert!(blocked_ordinary_while_suspended);
            drop(
                coord
                    .reserve_text(Memory { wired: 1024, peak: 1024 })
                    .expect("suspended_lanes must return to zero after resume"),
            );
            assert_eq!(
                suspended_events, 1,
                "grower_first={grower_first}: victim must spill during grower grow"
            );
            assert_eq!(
                victim_cached.load(std::sync::atomic::Ordering::Acquire),
                64,
                "grower_first={grower_first}: internal resume must not overwrite external cached_tokens"
            );
            assert!(matches!(
                victim_rx.try_recv().expect("victim terminal").event,
                SemanticEvent::Completed { .. }
            ));
            assert!(matches!(
                grower_rx.try_recv().expect("grower terminal").event,
                SemanticEvent::Completed { .. }
            ));
        }
    }

    #[test]
    fn runnable_wakes_on_suspended_resume_timeout_even_when_active_host_stalled() {
        use vesperforge::context_store::ContextStore;
        use vesperforge::precision::{Plan, PrecisionMode};
        use vesperforge::protocol::SamplingSpec;
        use vesperforge::session_cache::{BlockChain, CacheScope, Domain, SessionCache};
        use vesperforge::text::{
            CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord,
        };
        use vesperforge::text_engine::{
            Device, Facts, Opened, Readout, SessionOpen, SuspendedDeviceState,
        };

        struct StalledBAndSpillADevice {
            slots: BTreeMap<usize, (Vec<u32>, usize)>,
        }

        impl Device for StalledBAndSpillADevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, (open.prompt, 0));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let (prompt, cursor) = &self.slots[&slot];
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
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                let (prompt, cursor) = self.slots.get_mut(&slot).unwrap();
                *cursor = (*cursor + SNAPSHOT_BLOCK).min(prompt.len());
                Ok((*cursor >= prompt.len()).then_some(7))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(8)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(8) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_propose(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<bool, TextError> { Ok(false) }
            fn dflash2_verify(&mut self, _: usize, _: u32, _: usize, _: &Readout) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.slots.get(&slot).is_some_and(|(p, c)| *c > 0 && *c < p.len())
            }
            fn suspend_slot(
                &mut self,
                slot: usize,
                _: bool,
                deadline: Instant,
            ) -> std::result::Result<Option<SuspendedDeviceState>, TextError> {
                let (prompt, cursor) = self.slots.remove(&slot).unwrap();
                let dir = std::env::temp_dir().join(format!(
                    "vf-text-api-runnable-timeout-{}",
                    std::process::id()
                ));
                let _ = std::fs::remove_dir_all(&dir);
                let store = ContextStore::open(&dir).unwrap();
                let cache = Arc::new(SessionCache::new(store).unwrap());
                let scope = CacheScope::durable(cache);
                let domain = Domain::new([19; 32], b"timeout-test".to_vec());
                let mut chain = BlockChain::default();
                let plan = scope
                    .store_durable_with_chains_before(
                        &domain,
                        Some(&mut chain),
                        None,
                        &prompt,
                        cursor,
                        deadline,
                        |ends, sink| {
                            ends.iter().all(|&end| {
                                sink(SnapshotRecord::Block {
                                    end: end as usize,
                                    bytes: &[1u8; 16],
                                    cells: 0,
                                })
                            }) && sink(SnapshotRecord::Anchor {
                                end: cursor,
                                bytes: b"a",
                            })
                        },
                    )
                    .unwrap();
                let _ = std::fs::remove_dir_all(&dir);
                Ok(Some(SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: false,
                    live_qsa_paging_disabled: false,
                    qsa_paging: Default::default(),
                }))
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct SimpleRun {
            produced: u64,
        }
        impl TextRun for SimpleRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                self.produced += 1;
                Ok(TextStep::Decode(vec![SemanticEvent::OutputTextDelta {
                    item_index: 0,
                    text: "x".repeat(64),
                }]))
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> {
                self.produced += 1;
                Ok(TextStep::Decode(vec![SemanticEvent::OutputTextDelta {
                    item_index: 0,
                    text: "x".repeat(64),
                }]))
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent {
                SemanticEvent::Interrupted {
                    output_tokens: self.produced,
                    rolled_back_to_turn_start: false,
                }
            }
        }

        let budget = vesperforge::governor::DualGateBudget {
            metal_cap_bytes: 8192,
            policy_cap_bytes: 8192,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let coord = crate::coordinator::Coordinator::new(budget, Duration::from_secs(60), || 64 << 30).unwrap().with_memory_pressure_sampler(|| 0);
        let lease_a = coord.reserve_text(Memory { wired: 1024, peak: 1024 }).unwrap();
        let lease_b = coord.reserve_text(Memory { wired: 1024, peak: 1024 }).unwrap();

        let make_lane = |prompt_len: usize, cap: usize| {
            let (events_tx, events_rx) = mpsc::channel(1);
            let (terminal_tx, terminal_rx) = oneshot::channel();
            let lane = TextLane {
                prepared: PreparedText {
                    vision_bytes: 0,
                    lane: LaneSpec {
                        open: SessionOpen {
                            prompt: vec![1u32; prompt_len],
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
                        readout: Readout {
                            spec: SamplingSpec::default(),
                            mask: None,
                        },
                        limit: 4,
                    },
                    budget: LaneBudget {
                        base: 1024,
                        per_token: 0,
                        step_tokens: 16,
                        max_tokens: 2048,
                        growth_peak_per_token: 0,
                        deepseek41: None,
                        qsa_paged: None,
                    },
                    run: Box::new(SimpleRun { produced: 0 }),
                },
                reserved: 2048,
                link: Link {
                    cancel: CancellationToken::new(),
                    events: events_tx,
                    terminal: Some(terminal_tx),
                    bytes: Arc::new(Semaphore::new(cap)),
                    max_bytes: cap,
                    pending: VecDeque::new(),
                    pending_terminal: None,
                    output_bytes: 0,
                    output_cap: cap,
                    stop: None,
                    progress: false,
                    queued_at: Instant::now(),
                    _scope: None,
                },
            };
            (lane, events_rx, terminal_rx)
        };

        // Lane A has 2*SNAPSHOT_BLOCK prompt (pauses at SNAPSHOT_BLOCK). Lane B has
        // 1*SNAPSHOT_BLOCK with enough credit (4096 B >= 64 B event) to enqueue its delta
        // without failing, while its 1-slot event channel is pre-filled so B genuinely stalls.
        let (lane_a, _ev_a, mut term_a) = make_lane(SNAPSHOT_BLOCK * 4, 4096);
        let (lane_b, _ev_b, _term_b) = make_lane(SNAPSHOT_BLOCK, 4096);
        lane_b
            .link
            .events
            .try_send((
                StreamEvent::Semantic(SemanticEvent::OutputTextDelta {
                    item_index: 0,
                    text: String::new(),
                }),
                lane_b
                    .link
                    .bytes
                    .clone()
                    .try_acquire_many_owned(0)
                    .unwrap(),
            ))
            .expect("pre-fill B event channel");
        let mut batch = TextBatch::new(
            Box::new(StalledBAndSpillADevice {
                slots: BTreeMap::new(),
            }),
            Duration::from_secs(60),
        );
        batch.set_suspend_min_tokens(0);
        batch.set_resume_timeout(Duration::from_millis(50));
        batch.join(lane_a, lease_a, 0);
        batch.join(lane_b, lease_b, 0);

        // Tick 1: A prefills to SNAPSHOT_BLOCK and pauses.
        // Tick 2: B finishes prefill and pushes one 64 B delta into pending (channel full).
        batch.tick(|| false, |_| Ok(()));
        batch.tick(|| false, |_| Ok(()));
        let spilled = batch.suspend_paused_for_pressure(
            None,
            Instant::now() + Duration::from_secs(5),
            &mut |_| Ok(()),
        );
        assert_eq!(spilled, SuspendAttempt::Suspended);

        // Tick 3: boundary(B) observes pending events on the full channel and marks B stalled.
        batch.resume_backoff_until = Some(Instant::now() + Duration::from_secs(60));
        batch.tick(|| false, |ev| match ev {
            BatchEvent::TryAcquireResume { .. } => Err(Fault::new("memory_pressure", "busy")),
            _ => Ok(()),
        });
        assert_eq!(batch.hosts.len(), 1, "B must remain alive while stalled");
        let b_host = batch.hosts.values().next().unwrap();
        assert!(b_host.stalled_since.is_some(), "B must be genuinely stalled");
        assert!(!batch.engine.has_work(), "stalled B must leave engine.has_work() false");

        // Before resume_timeout elapses (with resume backoff active), runnable() is false.
        batch.resume_backoff_until = Some(Instant::now() + Duration::from_secs(60));
        batch.suspended[0].suspended_at = Instant::now();
        assert!(
            !batch.runnable(),
            "runnable() must be false before suspended resume_timeout elapses"
        );

        // Once suspended_at exceeds resume_timeout, runnable() wakes even while B is stalled.
        batch.suspended[0].suspended_at = Instant::now() - Duration::from_secs(1);
        assert!(
            batch.runnable(),
            "runnable() must return true when a suspended lane exceeds resume_timeout while active hosts are stalled"
        );
        let mut dropped = 0usize;
        batch.tick(|| false, |ev| match ev {
            BatchEvent::SuspendedDropped { .. } => {
                dropped += 1;
                Ok(())
            }
            BatchEvent::TryAcquireResume { .. } => Err(Fault::new("memory_pressure", "busy")),
            _ => Ok(()),
        });
        assert_eq!(dropped, 1);
        assert!(batch.suspended.is_empty());
        assert_eq!(batch.hosts.len(), 1, "B must still be alive after A times out");
        let term = term_a.try_recv().expect("A must finish on resume timeout");
        assert_eq!(term.fault.as_ref().map(|f| f.code), Some("memory_pressure"));
    }

    #[test]
    fn poll_suspended_ids_now_rolls_back_exact_spilled_lane_past_older_larger_suspended_and_suppresses_repeat_spill() {
        use crate::admission::{Action, AdmissionConfig, AdmissionEngine, QueueRequest};
        use crate::registry::ModelRegistry;
        use vesperforge::context_store::ContextStore;
        use vesperforge::precision::{Plan, PrecisionMode};
        use vesperforge::protocol::SamplingSpec;
        use vesperforge::session_cache::{BlockChain, CacheScope, Domain, SessionCache};
        use vesperforge::text::{
            CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord,
        };
        use vesperforge::text_engine::{
            Device, Facts, Opened, Readout, SessionOpen, SuspendedDeviceState,
        };

        struct RollbackDevice {
            slots: BTreeMap<usize, (Vec<u32>, usize)>,
        }
        impl Device for RollbackDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, (open.prompt, 0));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let (prompt, cursor) = &self.slots[&slot];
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
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                let (prompt, cursor) = self.slots.get_mut(&slot).unwrap();
                *cursor = (*cursor + SNAPSHOT_BLOCK).min(prompt.len());
                Ok((*cursor >= prompt.len()).then_some(7))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(8)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(8) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_propose(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<bool, TextError> { Ok(false) }
            fn dflash2_verify(&mut self, _: usize, _: u32, _: usize, _: &Readout) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.slots.get(&slot).is_some_and(|(p, c)| *c > 0 && *c < p.len())
            }
            fn suspend_slot(
                &mut self,
                slot: usize,
                _: bool,
                deadline: Instant,
            ) -> std::result::Result<Option<SuspendedDeviceState>, TextError> {
                let (prompt, cursor) = self.slots.remove(&slot).unwrap();
                let dir = std::env::temp_dir().join(format!(
                    "vf-text-api-rollback-{}-{}",
                    std::process::id(),
                    slot
                ));
                let _ = std::fs::remove_dir_all(&dir);
                let store = ContextStore::open(&dir).unwrap();
                let cache = Arc::new(SessionCache::new(store).unwrap());
                let scope = CacheScope::durable(cache);
                let domain = Domain::new([23; 32], b"rollback-test".to_vec());
                let mut chain = BlockChain::default();
                let plan = scope
                    .store_durable_with_chains_before(
                        &domain,
                        Some(&mut chain),
                        None,
                        &prompt,
                        cursor,
                        deadline,
                        |ends, sink| {
                            ends.iter().all(|&end| {
                                sink(SnapshotRecord::Block {
                                    end: end as usize,
                                    bytes: &[1u8; 16],
                                    cells: 0,
                                })
                            }) && sink(SnapshotRecord::Anchor {
                                end: cursor,
                                bytes: b"a",
                            })
                        },
                    )
                    .unwrap();
                let _ = std::fs::remove_dir_all(&dir);
                Ok(Some(SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(cursor),
                    from_ragged: false,
                    live_qsa_paging_disabled: false,
                    qsa_paging: Default::default(),
                }))
            }
            fn resume_slot(
                &mut self,
                slot: usize,
                state: SuspendedDeviceState,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                let at = state.plan.end;
                self.slots.insert(slot, (state.prompt, at));
                Ok(Opened {
                    cached_tokens: at,
                    ..Opened::default()
                })
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct DummyRun;
        impl TextRun for DummyRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                Ok(TextStep::Decode(Vec::new()))
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> {
                Ok(TextStep::Decode(Vec::new()))
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent {
                SemanticEvent::Interrupted {
                    output_tokens: 0,
                    rolled_back_to_turn_start: false,
                }
            }
        }

        let gib = 1u64 << 30;
        let config = crate::config::Config::parse_toml(
            r#"
            [models.alpha]
            path = "/example/alpha"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0

            [models.zeta]
            path = "/example/zeta"
            kind = "text"
            lane_wired_bytes = 1073741824
            idle_ttl_seconds = 0
            min_residency_ms = 0
            "#,
        )
        .unwrap();
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: vesperforge::governor::DualGateBudget {
                    metal_cap_bytes: 3 * gib,
                    policy_cap_bytes: 3 * gib,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::from_config(&config).unwrap(),
        )
        .unwrap();
        let avail = 8 * gib;
        let lane_1g = Memory { wired: gib, peak: gib };
        let lane_2g = Memory { wired: 2 * gib, peak: 2 * gib };

        // Load zeta (1 GiB), admit and suspend older 2 GiB lane A, then load alpha (1 GiB),
        // leaving 1 GiB for active lanes on the 3 GiB cap.
        let load_z = engine.request_manual_load("zeta", 1, avail).unwrap();
        let Some(Action::StartLoad { generation: gz, op_id: oz, .. }) =
            load_z.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected zeta load");
        };
        let _ = engine.on_load_complete("zeta", gz, oz, gib, gib, 2, 2, avail);

        let (_, a_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_2g,
                    payload_bytes: 1,
                    enqueued_at_ms: 5,
                },
                5,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_a)) = a_acts.into_iter().next() else {
            panic!("expected A admit");
        };
        engine.activate_grant(grant_a.grant_id, 5, 5);
        engine
            .release_grant_for_suspend_deferred(grant_a.grant_id, 1, 6, 6)
            .unwrap();

        let load_a = engine.request_manual_load("alpha", 7, avail).unwrap();
        let Some(Action::StartLoad { generation: ga, op_id: oa, .. }) =
            load_a.into_iter().find(|a| matches!(a, Action::StartLoad { .. }))
        else {
            panic!("expected alpha load");
        };
        let _ = engine.on_load_complete("alpha", ga, oa, gib, gib, 8, 8, avail);

        // Admit active lane B (1 GiB) on zeta (enqueued_at_ms=4 <= A's 5 so it admits while A is suspended).
        let (_, b_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 4,
                },
                10,
                avail,
            )
            .unwrap();
        let Some(Action::Admit(grant_b)) = b_acts.into_iter().next() else {
            panic!("expected B admit");
        };
        engine.activate_grant(grant_b.grant_id, 10, 10);

        // Enqueue alpha (1 GiB, t=20) and zeta head waiter (2 GiB, t=25).
        let (_ticket_alpha, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "alpha".to_owned(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 20,
                },
                20,
                avail,
            )
            .unwrap();
        let (ticket_zeta_2g, _) = engine
            .enqueue(
                QueueRequest {
                    model_id: "zeta".to_owned(),
                    lane_memory: lane_2g,
                    payload_bytes: 1,
                    enqueued_at_ms: 5,
                },
                25,
                avail,
            )
            .unwrap();
        assert!(engine.has_same_model_pressured_waiter("zeta", 80, 50));

        // Build a TextBatch with older 2 GiB suspended lane A and active 1 GiB lane B.
        let dummy_coord = crate::coordinator::Coordinator::new(
            vesperforge::governor::DualGateBudget {
                metal_cap_bytes: 8 * gib,
                policy_cap_bytes: 8 * gib,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_secs(60),
            || 64 << 30,
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let make_lane = |queued_at: Instant| {
            let (events_tx, events_rx) = mpsc::channel(4);
            let (terminal_tx, terminal_rx) = oneshot::channel();
            let lane = TextLane {
                prepared: PreparedText {
                    vision_bytes: 0,
                    lane: LaneSpec {
                        open: SessionOpen {
                            prompt: vec![1u32; SNAPSHOT_BLOCK * 4],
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
                        readout: Readout {
                            spec: SamplingSpec::default(),
                            mask: None,
                        },
                        limit: 4,
                    },
                    budget: LaneBudget {
                        base: gib,
                        per_token: 0,
                        step_tokens: 16,
                        max_tokens: 2048,
                        growth_peak_per_token: 0,
                        deepseek41: None,
                        qsa_paged: None,
                    },
                    run: Box::new(DummyRun),
                },
                reserved: 2048,
                link: Link {
                    cancel: CancellationToken::new(),
                    events: events_tx,
                    terminal: Some(terminal_tx),
                    bytes: Arc::new(Semaphore::new(4096)),
                    max_bytes: 4096,
                    pending: VecDeque::new(),
                    pending_terminal: None,
                    output_bytes: 0,
                    output_cap: 4096,
                    stop: None,
                    progress: false,
                    queued_at,
                    _scope: None,
                },
            };
            (lane, events_rx, terminal_rx)
        };

        let mut batch = TextBatch::new(
            Box::new(RollbackDevice {
                slots: BTreeMap::new(),
            }),
            Duration::from_secs(60),
        );
        batch.set_suspend_min_tokens(0);
        let older = Instant::now() - Duration::from_secs(10);
        let newer = Instant::now();
        let lease_a = dummy_coord.reserve_text(lane_2g).unwrap();
        let (lane_a, _ev_a, _term_a) = make_lane(older);
        batch.join(lane_a, lease_a, 0);
        batch.tick(|| false, |_| Ok(()));
        let mut id_a = 0u64;
        assert_eq!(
            batch.suspend_paused_for_pressure(
                None,
                Instant::now() + Duration::from_secs(5),
                &mut |ev| {
                    if let BatchEvent::LaneSuspended { suspended_id, .. } = ev {
                        id_a = suspended_id;
                    }
                    Ok(())
                },
            ),
            SuspendAttempt::Suspended
        );
        batch.suspended[0].memory = lane_2g;
        assert_eq!(id_a, 1);

        // Now join active lane B (1 GiB), advance to boundary, and spill B in this round.
        let lease_b = dummy_coord.reserve_text(lane_1g).unwrap();
        let (lane_b, _ev_b, _term_b) = make_lane(newer);
        batch.join(lane_b, lease_b, 0);
        batch.tick(|| false, |_| Ok(()));
        let mut spilled_ids = Vec::new();
        assert_eq!(
            batch.suspend_paused_for_pressure(
                None,
                Instant::now() + Duration::from_secs(5),
                &mut |ev| {
                    if let BatchEvent::LaneSuspended { suspended_id, .. } = ev {
                        spilled_ids.push(suspended_id);
                    }
                    Ok(())
                },
            ),
            SuspendAttempt::Suspended
        );
        assert_eq!(spilled_ids.len(), 1);
        let id_b = spilled_ids[0];
        engine
            .release_grant_for_suspend_deferred(grant_b.grant_id, id_b, 80, 80)
            .unwrap();

        // 1 GiB freed by B is not enough for 2 GiB zeta head waiter, and alpha (1 GiB) must not steal it.
        let (admitted, actions) = engine.schedule_after_same_model_suspend("zeta", 80, avail);
        assert!(!admitted);
        assert!(actions.iter().all(|a| !matches!(a, Action::Admit(_))));

        // Roll back ONLY `spilled_ids` ([id_b]): must resume B directly without being blocked by
        // older 2 GiB suspended lane A.
        let mut resumed_ids = Vec::new();
        let mut resumed_grant_id = None;
        batch.poll_suspended_ids_now(&spilled_ids, &mut |ev| match ev {
            BatchEvent::TryAcquireResume {
                suspended_id,
                memory,
                out,
            } => {
                if let Some(grant) = engine
                    .try_admit_resume_bypassing_pressure("zeta", suspended_id, memory, 80, 80, avail)
                {
                    resumed_ids.push(suspended_id);
                    resumed_grant_id = Some(grant.grant_id);
                    *out = Some(dummy_coord.reserve_text(memory).unwrap());
                    Ok(())
                } else {
                    Err(Fault::new("memory_pressure", "no headroom"))
                }
            }
            _ => Ok(()),
        });
        assert_eq!(resumed_ids, vec![id_b], "exact spilled lane B must roll back past older 2 GiB A");
        assert_eq!(batch.hosts.len(), 1, "B must be back in active hosts");
        assert_eq!(batch.suspended.len(), 1, "older 2 GiB A must remain suspended");
        assert_eq!(batch.suspended[0].suspended_id, id_a);

        // Suppress repeat spill on next tick for the same unsatisfied head ticket.
        engine.mark_unsatisfied_same_model_spill("zeta");
        assert!(
            !engine.has_same_model_pressured_waiter("zeta", 81, 0),
            "same unsatisfied head ticket must not re-trigger spill on the next tick"
        );
        // Once real net budget is released (e.g. releasing B's grant), pressure check resumes.
        let _ = engine.release_grant(resumed_grant_id.unwrap(), 82, 82, avail);
        assert!(
            engine.has_same_model_pressured_waiter("zeta", 82, 0),
            "releasing a grant must clear unsatisfied spill suppression for ticket {ticket_zeta_2g}"
        );
    }

    #[test]
    fn restart_requires_monolithic_tops_up_or_fails_without_device_restart() {
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use vesperforge::load_policy::QsaPagedLaneMemory;
        use vesperforge::precision::{Plan, PrecisionMode};
        use vesperforge::protocol::SamplingSpec;
        use vesperforge::text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK};
        use vesperforge::text_engine::{
            Device, Facts, LaneSpec, Opened, QsaPagingPolicy, Readout, SessionOpen,
        };

        struct FaultRestartDevice {
            lanes: BTreeMap<usize, (Vec<u32>, usize)>,
            fault_once: bool,
            restart_calls: Arc<AtomicUsize>,
        }

        impl Device for FaultRestartDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.lanes.insert(slot, (open.prompt, 0));
                Ok(Opened { cached_tokens: 64, tip: None, ragged: false })
            }
            fn close(&mut self, slot: usize) { self.lanes.remove(&slot); }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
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
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                if self.fault_once {
                    self.fault_once = false;
                    return Err(TextError::snapshot_fault("cold page missing".into()));
                }
                let (prompt, cursor) = self.lanes.get_mut(&slot).unwrap();
                *cursor = prompt.len();
                Ok(Some(7))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(8)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(8) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn restart_snapshot_prefill(&mut self, slot: usize) -> std::result::Result<(), TextError> {
                self.restart_calls.fetch_add(1, Ordering::AcqRel);
                self.lanes.get_mut(&slot).unwrap().1 = 0;
                Ok(())
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct TrackingRun {
            snapshot_misses: Arc<AtomicUsize>,
            pressure_finishes: Arc<AtomicUsize>,
        }

        impl TextRun for TrackingRun {
            fn start(&mut self, opened: Opened, _: u32) -> Result<TextStep> {
                assert_eq!(opened.cached_tokens, 0);
                Ok(TextStep::Finished {
                    events: Vec::new(),
                    terminal: SemanticEvent::Completed {
                        output_tokens: 1,
                        stop_reason: StopReason::EndTurn,
                        replay_segments: Vec::new(),
                        tip_block_key: None,
                    },
                })
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> {
                Ok(TextStep::Decode(Vec::new()))
            }
            fn snapshot_miss(&mut self) {
                self.snapshot_misses.fetch_add(1, Ordering::AcqRel);
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
                self.pressure_finishes.fetch_add(1, Ordering::AcqRel);
                Err(fault)
            }
            fn interrupt(&mut self) -> SemanticEvent {
                failed(&Fault::new("cancelled", "interrupted"))
            }
        }

        let geometry = QsaPagedLaneMemory {
            base: 64 << 20,
            full_layers: 10,
            kv_per_layer_per_token: 2048,
            index_per_layer_per_token: 192,
            with_mtp: true,
        };
        let per_layer = geometry.kv_per_layer_per_token + geometry.index_per_layer_per_token;
        let prompt_tokens = 131_072u64;
        let paged_budget = LaneBudget {
            base: geometry.base,
            per_token: (geometry.full_layers + 1) * per_layer,
            step_tokens: 2048,
            max_tokens: prompt_tokens + 2048,
            growth_peak_per_token: per_layer,
            deepseek41: None,
            qsa_paged: Some(crate::backend::QsaPagedBudget {
                geometry,
                pool_pages: 640,
                prompt_tokens,
            }),
        };
        let reserved = paged_budget.reserve(prompt_tokens);
        let paged_mem = paged_budget.memory(reserved).unwrap();
        let mono_mem = paged_budget.monolithic().memory(reserved).unwrap();
        assert!(mono_mem.wired > paged_mem.wired && mono_mem.peak > paged_mem.peak);

        for allow_top_up in [true, false] {
            let cap = if allow_top_up {
                mono_mem.peak + (64 << 20)
            } else {
                paged_mem.peak + (1 << 20)
            };
            let dual = DualGateBudget {
                metal_cap_bytes: cap,
                policy_cap_bytes: cap,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            };
            let coord = Coordinator::new(
                dual,
                Duration::from_secs(1),
                move || cap,
            )
            .unwrap()
            .with_memory_pressure_sampler(|| 0);
            let lease = coord.reserve_text(paged_mem).unwrap();
            let restart_calls = Arc::new(AtomicUsize::new(0));
            let snapshot_misses = Arc::new(AtomicUsize::new(0));
            let pressure_finishes = Arc::new(AtomicUsize::new(0));
            let mut batch = TextBatch::new(
                Box::new(FaultRestartDevice {
                    lanes: BTreeMap::new(),
                    fault_once: true,
                    restart_calls: Arc::clone(&restart_calls),
                }),
                Duration::from_secs(5),
            );
            let (ev_tx, _ev_rx) = mpsc::channel(8);
            let (term_tx, mut term_rx) = oneshot::channel();
            batch.join(
                TextLane {
                    prepared: PreparedText {
                        vision_bytes: 0,
                        lane: LaneSpec {
                            open: SessionOpen {
                                prompt: vec![1; SNAPSHOT_BLOCK],
                                context: Some(reserved as usize),
                                stop_ids: Vec::new(),
                                mode: PrecisionMode::Exact,
                                plan: Plan::EXACT,
                                mtp: false,
                                dflash2: false,
                                snapshots: None,
                                media: Vec::new(),
                                qsa_paging: QsaPagingPolicy::Required { pages: 640 },
                            },
                            readout: Readout { spec: SamplingSpec::default(), mask: None },
                            limit: 1,
                        },
                        budget: paged_budget,
                        run: Box::new(TrackingRun {
                            snapshot_misses: Arc::clone(&snapshot_misses),
                            pressure_finishes: Arc::clone(&pressure_finishes),
                        }),
                    },
                    reserved,
                    link: Link {
                        cancel: CancellationToken::new(),
                        events: ev_tx,
                        terminal: Some(term_tx),
                        bytes: Arc::new(Semaphore::new(1 << 20)),
                        max_bytes: 1 << 20,
                        pending: VecDeque::new(),
                        pending_terminal: None,
                        output_bytes: 0,
                        output_cap: 1 << 20,
                        stop: None,
                        progress: false,
                        queued_at: Instant::now(),
                        _scope: None,
                    },
                },
                lease,
                0,
            );

            // Tick 1: hits SnapshotFault -> emits RestartRequiresMonolithic -> top-up runs.
            batch.tick(|| false, |_| Ok(()));
            if allow_top_up {
                assert_eq!(restart_calls.load(Ordering::Acquire), 1);
                assert_eq!(snapshot_misses.load(Ordering::Acquire), 1);
                assert_eq!(pressure_finishes.load(Ordering::Acquire), 0);
                assert_eq!(batch.hosts.len(), 1);
                assert!(batch.hosts.values().next().unwrap().budget.qsa_paged.is_none());
                // Tick 2: restarted monolithic prefill completes cleanly.
                batch.tick(|| false, |_| Ok(()));
                let terminal = term_rx.try_recv().expect("completed terminal");
                assert!(matches!(terminal.event, SemanticEvent::Completed { .. }));
            } else {
                assert_eq!(
                    restart_calls.load(Ordering::Acquire),
                    0,
                    "restart_snapshot_prefill must NEVER be called when monolithic top-up fails"
                );
                assert_eq!(snapshot_misses.load(Ordering::Acquire), 0);
                assert_eq!(pressure_finishes.load(Ordering::Acquire), 1);
                assert!(batch.hosts.is_empty(), "failed lane must be closed and released");
                let terminal = term_rx.try_recv().expect("failed terminal");
                assert_eq!(terminal.fault.as_ref().map(|f| f.code), Some("memory_pressure"));
            }
        }
    }

    #[test]
    fn required_suspended_resume_missing_snapshot_fails_closed_and_releases_lease() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use vesperforge::context_store::memory::MemoryStore;
        use vesperforge::load_policy::QsaPagedLaneMemory;
        use vesperforge::precision::{Plan, PrecisionMode};
        use vesperforge::protocol::SamplingSpec;
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord};
        use vesperforge::text_engine::{
            Device, Facts, Opened, QsaPagingPolicy, Readout, SessionOpen, SuspendedDeviceState,
            SuspendedLaneState,
        };

        struct FailClosedResumeDevice {
            resume_calls: Arc<AtomicUsize>,
        }

        impl Device for FailClosedResumeDevice {
            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn close(&mut self, _: usize) {}
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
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
            fn prefill(&mut self, _: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> { Ok(None) }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn resume_slot(
                &mut self,
                _: usize,
                state: SuspendedDeviceState,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                self.resume_calls.fetch_add(1, Ordering::AcqRel);
                assert!(matches!(state.qsa_paging, QsaPagingPolicy::Required { .. }));
                Err(TextError::from(
                    "suspended snapshot missing for required live QSA paging lane",
                ))
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct NoopRun;
        impl TextRun for NoopRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn accept(&mut self, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        let geometry = QsaPagedLaneMemory {
            base: 64 << 20,
            full_layers: 10,
            kv_per_layer_per_token: 2048,
            index_per_layer_per_token: 192,
            with_mtp: true,
        };
        let per_layer = geometry.kv_per_layer_per_token + geometry.index_per_layer_per_token;
        let prompt_tokens = 131_072u64;
        let paged_budget = LaneBudget {
            base: geometry.base,
            per_token: (geometry.full_layers + 1) * per_layer,
            step_tokens: 2048,
            max_tokens: prompt_tokens + 2048,
            growth_peak_per_token: per_layer,
            deepseek41: None,
            qsa_paged: Some(crate::backend::QsaPagedBudget {
                geometry,
                pool_pages: 1153,
                prompt_tokens,
            }),
        };
        let reserved = paged_budget.reserve(prompt_tokens);
        let paged_mem = paged_budget.memory(reserved).unwrap();

        let store = MemoryStore::new(1 << 20);
        let scope = CacheScope::memory(store);
        let domain = Domain::new([49; 32], b"resume-fail-closed-test".to_vec());
        let prompt: Vec<u32> = (0..SNAPSHOT_BLOCK as u32).collect();
        let _ = scope.store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
            ends.iter().all(|&end| {
                sink(SnapshotRecord::Block { end: end as usize, bytes: &[1; 16], cells: 0 })
            }) && sink(SnapshotRecord::Anchor { end: SNAPSHOT_BLOCK, bytes: b"a" })
        });
        let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();

        // Cap fits exactly one paged lane, so leaking the lease would block a follow-up reserve.
        let cap = paged_mem.peak + (1 << 20);
        let dual = DualGateBudget {
            metal_cap_bytes: cap,
            policy_cap_bytes: cap,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let coord = Coordinator::new(dual, Duration::from_secs(1), move || cap).unwrap().with_memory_pressure_sampler(|| 0);
        let resume_calls = Arc::new(AtomicUsize::new(0));
        let mut batch = TextBatch::new(
            Box::new(FailClosedResumeDevice {
                resume_calls: Arc::clone(&resume_calls),
            }),
            Duration::from_secs(5),
        );
        let (ev_tx, _ev_rx) = mpsc::channel(8);
        let (term_tx, mut term_rx) = oneshot::channel();
        batch.suspended.push_back(SuspendedHost {
            suspended_id: 1,
            suspended_at: Instant::now(),
            run: Box::new(NoopRun),
            link: Link {
                cancel: CancellationToken::new(),
                events: ev_tx,
                terminal: Some(term_tx),
                bytes: Arc::new(Semaphore::new(1 << 20)),
                max_bytes: 1 << 20,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                output_cap: 1 << 20,
                stop: None,
                progress: false,
                queued_at: Instant::now(),
                _scope: None,
            },
            budget: paged_budget,
            reserved,
            memory: paged_mem,
            opened: Opened { cached_tokens: 64, tip: None, ragged: false },
            engine_constraint: false,
            stalled_since: None,
            generated: 0,
            prefill_at: None,
            state: SuspendedLaneState {
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                constraint: None,
                prompt: prompt.len() as u64,
                limit: 1,
                produced: 0,
                prefilled: 0,
                draft: None,
                dflash2_armed: false,
                ragged: false,
                long: true,
                snapshot_restarted: false,
                device: SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: None,
                    from_ragged: false,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Required { pages: 1153 },
                },
            },
        });

        batch.poll_suspended_ids_now(&[1], &mut |ev| {
            if let BatchEvent::TryAcquireResume { memory, out, .. } = ev {
                *out = Some(coord.reserve_text(memory).unwrap());
            }
            Ok(())
        });

        assert_eq!(resume_calls.load(Ordering::Acquire), 1);
        assert!(batch.hosts.is_empty());
        let terminal = term_rx.try_recv().expect("fail-closed terminal");
        assert!(terminal.fault.is_some());
        // Lease must have been released cleanly on fail-closed error.
        let _reacquired = coord
            .reserve_text(paged_mem)
            .expect("released lease must allow follow-up reserve");
    }

    #[test]
    fn parse_text_precision_accepts_valid_and_rejects_invalid_values() {
        assert_eq!(parse_text_precision(&Value::Null).unwrap(), None);
        assert_eq!(parse_text_precision(&json!("exact")).unwrap(), Some(PrecisionMode::Exact));
        assert_eq!(parse_text_precision(&json!("auto")).unwrap(), Some(PrecisionMode::Auto));
        assert_eq!(parse_text_precision(&json!("fast")).unwrap(), Some(PrecisionMode::Fast));
        assert_eq!(parse_text_precision(&json!("veryfast")).unwrap(), Some(PrecisionMode::VeryFast));

        for invalid_value in [
            json!("turbo"),
            json!("--precision"),
            json!("AUTO"),
            json!("exact "),
            json!(""),
            json!("unknown"),
            json!(1),
            json!(true),
            json!({}),
            json!([]),
        ] {
            let fault = parse_text_precision(&invalid_value)
                .expect_err(&format!("expected invalid_request for {invalid_value}"));
            assert_eq!(fault.code, "invalid_request", "{invalid_value}");
            assert_eq!(fault.pointer, "/precision", "{invalid_value}");
            assert!(
                fault.message.contains("auto, exact, fast or veryfast"),
                "unexpected message for {invalid_value}: {}",
                fault.message
            );
            assert!(
                !fault.message.contains("--precision"),
                "CLI flag leaked into HTTP error for {invalid_value}: {}",
                fault.message
            );
        }
    }

    #[test]
    fn precision_report_formats_exact_and_non_empty_plans() {
        let exact = PrecisionReport {
            requested: PrecisionMode::Fast,
            used: PrecisionMode::Exact,
            plan: Plan::EXACT,
        };
        assert_eq!(
            exact.to_json(),
            json!({
                "requested": "fast",
                "used": "exact",
                "plan": {
                    "mask": "0x0",
                    "names": []
                }
            })
        );

        let lossy = Plan::C_DS41_PREFILL.union(Plan::C_VERIFY_NAX_SDPA);
        let report = PrecisionReport {
            requested: PrecisionMode::Auto,
            used: PrecisionMode::Auto,
            plan: lossy,
        };
        assert_eq!(
            report.to_json(),
            json!({
                "requested": "auto",
                "used": "auto",
                "plan": {
                    "mask": format!("{:#x}", lossy.0),
                    "names": lossy.names()
                }
            })
        );
    }

    #[tokio::test]
    async fn reprepare_on_checkpoint_revision_change_preserves_request_precision() {
        use crate::{
            backend::{Model, TextEngineBackend},
            config::Config,
            native::NoImages,
        };
        use std::sync::atomic::{AtomicU64, Ordering};

        struct RevisionBackend {
            revision: Arc<AtomicU64>,
            seen: Arc<std::sync::Mutex<Vec<Option<PrecisionMode>>>>,
        }

        struct RevisionRun(u64);

        impl TextRun for RevisionRun {
            fn checkpoint_revision(&self) -> Option<u64> {
                Some(self.0)
            }
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                Ok(TextStep::Finished {
                    events: vec![
                        SemanticEvent::ResponseStarted {
                            response_id: "rev".into(),
                            input_tokens: 1,
                            cached_tokens: 0,
                        },
                        SemanticEvent::OutputTextDelta {
                            item_index: 0,
                            text: "ok".into(),
                        },
                    ],
                    terminal: SemanticEvent::Completed {
                        output_tokens: 1,
                        stop_reason: StopReason::EndTurn,
                        replay_segments: Vec::new(),
                        tip_block_key: None,
                    },
                })
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> {
                unreachable!()
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
                Err(fault)
            }
            fn interrupt(&mut self) -> SemanticEvent {
                SemanticEvent::Interrupted {
                    output_tokens: 0,
                    rolled_back_to_turn_start: true,
                }
            }
        }

        impl TextEngineBackend for RevisionBackend {
            fn models(&self) -> Vec<Model> {
                vec![Model {
                    id: "rev-model".into(),
                    max_position_embeddings: 4096,
                }]
            }
            fn default_precision(&self, _: &str) -> PrecisionMode {
                PrecisionMode::Auto
            }
            fn checkpoint_revision(&self, _: &str) -> Option<u64> {
                Some(self.revision.load(Ordering::Acquire))
            }
            fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
                self.seen.lock().unwrap().push(request.precision);
                let rev = self.revision.load(Ordering::Acquire);
                let mode = request.precision.unwrap_or(PrecisionMode::Auto);
                let plan = if mode == PrecisionMode::Exact {
                    Plan::EXACT
                } else {
                    Plan::C_DS41_PREFILL
                };
                // Bump revision after Phase A prepare_retained so start() triggers reprepare.
                if rev == 1 {
                    self.revision.store(2, Ordering::Release);
                }
                Ok(PreparedText {
                    vision_bytes: 0,
                    lane: LaneSpec {
                        open: SessionOpen {
                            prompt: vec![1],
                            context: None,
                            stop_ids: Vec::new(),
                            mode,
                            plan,
                            mtp: false,
                            dflash2: false,
                            snapshots: None,
                            media: Vec::new(),
                            qsa_paging: Default::default(),
                        },
                        readout: Readout {
                            spec: request.sampling,
                            mask: None,
                        },
                        limit: 4,
                    },
                    budget: LaneBudget {
                        base: 1,
                        per_token: 0,
                        step_tokens: 8,
                        max_tokens: 16,
                        growth_peak_per_token: 0,
                        deepseek41: None,
                        qsa_paged: None,
                    },
                    run: Box::new(RevisionRun(rev)),
                })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let revision = Arc::new(AtomicU64::new(1));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let backend = Arc::new(RevisionBackend {
            revision: revision.clone(),
            seen: seen.clone(),
        });
        let config = Config {
            database: dir.path().join("rev.sqlite"),
            ..Config::default()
        };
        let device = Coordinator::with_text(
            DualGateBudget::for_host_memory(64 << 30),
            Duration::from_secs(1),
            || 64 << 30,
            Memory::default(),
            Memory::default(),
            config.text_options(),
            || Ok(Box::new(SingleShotDevice::default())),
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let app = App::new(config, None, backend, Arc::new(NoImages), device)
            .await
            .unwrap();
        let request: Create = serde_json::from_value(json!({
            "model": "rev-model",
            "input": "hello",
            "precision": "exact"
        }))
        .unwrap();
        let execution = start(app, request, None, CancellationToken::new(), None)
            .await
            .unwrap();
        let stream = execution.frames(false);
        pin_mut!(stream);
        let terminal = stream
            .fold(None, |_, frame| std::future::ready(Some(frame)))
            .await
            .unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            vec![Some(PrecisionMode::Exact), Some(PrecisionMode::Exact)]
        );
        assert_eq!(
            terminal.wire["response"]["vf_precision"],
            json!({
                "requested": "exact",
                "used": "exact",
                "plan": {"mask": "0x0", "names": []}
            })
        );
    }

    #[test]
    fn resume_background_load_does_not_block_active_text_decode() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use vesperforge::context_store::memory::MemoryStore;
        use vesperforge::session_cache::{CacheScope, Domain, Restored};
        use vesperforge::text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord};
        use vesperforge::text_engine::{
            Facts, QsaPagingPolicy, Readout, ResumePrepTask, SessionOpen, SuspendedDeviceState,
        };

        struct GatedResumeDevice {
            slots: BTreeMap<usize, (u32, u64)>,
            decode_ticks: Arc<AtomicUsize>,
            prepared_calls: Arc<AtomicUsize>,
            sync_calls: Arc<AtomicUsize>,
            entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        }

        impl Device for GatedResumeDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, (open.prompt[0], 0));
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, slot: usize) -> Facts {
                let (_, emitted) = self.slots.get(&slot).copied().unwrap_or((0, 0));
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: if emitted == 0 { 1 } else { 0 },
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                let (tag, emitted) = self.slots.get_mut(&slot).expect("slot");
                *emitted += 1;
                Ok(Some(*tag))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
                Vec::new()
            }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                self.decode_ticks.fetch_add(1, Ordering::AcqRel);
                lanes
                    .iter()
                    .map(|&(slot, _)| {
                        let (tag, emitted) = self.slots.get_mut(&slot).expect("slot");
                        *emitted += 1;
                        Ok(*tag)
                    })
                    .collect()
            }
            fn decode_one(&mut self, slot: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> {
                self.decode_ticks.fetch_add(1, Ordering::AcqRel);
                let (tag, emitted) = self.slots.get_mut(&slot).expect("slot");
                *emitted += 1;
                Ok(*tag)
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
                Vec::new()
            }
            fn mtp_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: u32,
                _: usize,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: usize,
                _: &Readout,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn prepare_resume(&self, state: &SuspendedDeviceState) -> Option<ResumePrepTask> {
                let scope = state.scope.clone();
                let plan = state.plan.clone();
                let entered_tx = self.entered_tx.lock().unwrap().take();
                let release_rx = self.release_rx.lock().unwrap().take();
                Some(Box::new(move || {
                    if let Some(tx) = entered_tx {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release_rx {
                        let _ = rx.recv();
                    }
                    Ok(scope.load_resident(&plan))
                }))
            }
            fn resume_slot(
                &mut self,
                _: usize,
                _: SuspendedDeviceState,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                self.sync_calls.fetch_add(1, Ordering::AcqRel);
                Err(TextError::from("expected async prepared resume"))
            }
            fn resume_slot_prepared(
                &mut self,
                slot: usize,
                state: SuspendedDeviceState,
                restored: Option<Restored>,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                self.prepared_calls.fetch_add(1, Ordering::AcqRel);
                let restored = restored.expect("prepared snapshot");
                self.slots.insert(slot, (state.prompt[0], 0));
                Ok(Opened {
                    cached_tokens: restored.end,
                    tip: Some(restored.tip.0),
                    ragged: false,
                })
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct FixedRun {
            limit: u64,
            produced: u64,
        }
        impl TextRun for FixedRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                self.produced += 1;
                if self.produced >= self.limit {
                    Ok(TextStep::Finished {
                        events: Vec::new(),
                        terminal: SemanticEvent::Completed {
                            output_tokens: self.produced,
                            stop_reason: StopReason::EndTurn,
                            replay_segments: Vec::new(),
                            tip_block_key: None,
                        },
                    })
                } else {
                    Ok(TextStep::Decode(Vec::new()))
                }
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> {
                self.produced += 1;
                if self.produced >= self.limit {
                    Ok(TextStep::Finished {
                        events: Vec::new(),
                        terminal: SemanticEvent::Completed {
                            output_tokens: self.produced,
                            stop_reason: StopReason::EndTurn,
                            replay_segments: Vec::new(),
                            tip_block_key: None,
                        },
                    })
                } else {
                    Ok(TextStep::Decode(Vec::new()))
                }
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let (wake_tx, wake_rx) = std::sync::mpsc::sync_channel(4);
        let decode_ticks = Arc::new(AtomicUsize::new(0));
        let prepared_calls = Arc::new(AtomicUsize::new(0));
        let sync_calls = Arc::new(AtomicUsize::new(0));

        let mem = Memory { wired: 1024, peak: 1024 };
        let budget = DualGateBudget {
            metal_cap_bytes: 4096,
            policy_cap_bytes: 4096,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let coord = Coordinator::new(budget, Duration::from_secs(1), || 8192)
            .unwrap()
            .with_memory_pressure_sampler(|| 0);

        let mut batch = TextBatch::new(
            Box::new(GatedResumeDevice {
                slots: BTreeMap::new(),
                decode_ticks: Arc::clone(&decode_ticks),
                prepared_calls: Arc::clone(&prepared_calls),
                sync_calls: Arc::clone(&sync_calls),
                entered_tx: Mutex::new(Some(entered_tx)),
                release_rx: Mutex::new(Some(release_rx)),
            }),
            Duration::from_secs(30),
        );
        batch.set_wake(Arc::new(move || {
            let _ = wake_tx.try_send(());
        }));

        // Join an active decode lane that needs 6 tokens.
        let (ev_tx, _ev_rx) = mpsc::channel(16);
        let (active_term_tx, mut active_term_rx) = oneshot::channel();
        let active_lane = TextLane {
            prepared: PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![7, 8],
                        context: Some(64),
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
                    limit: 6,
                },
                budget: LaneBudget {
                    base: 1024,
                    per_token: 0,
                    step_tokens: 8,
                    max_tokens: 128,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                run: Box::new(FixedRun { limit: 6, produced: 0 }),
            },
            reserved: 64,
            link: Link {
                cancel: CancellationToken::new(),
                events: ev_tx,
                terminal: Some(active_term_tx),
                bytes: Arc::new(Semaphore::new(4096)),
                max_bytes: 4096,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                output_cap: 4096,
                stop: None,
                progress: false,
                queued_at: Instant::now(),
                _scope: None,
            },
        };
        let active_lease = coord.reserve_text(mem).unwrap();
        batch.join(active_lane, active_lease, 0);

        // Push a suspended lane backed by a valid in-memory snapshot.
        let store = MemoryStore::new(1 << 20);
        let scope = CacheScope::memory(store);
        let domain = Domain::new([61; 32], b"bg-resume-nonblocking".to_vec());
        let prompt: Vec<u32> = (0..SNAPSHOT_BLOCK as u32).collect();
        let _ = scope.store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
            ends.iter().all(|&end| {
                sink(SnapshotRecord::Block { end: end as usize, bytes: &[3; 16], cells: 0 })
            }) && sink(SnapshotRecord::Anchor { end: SNAPSHOT_BLOCK, bytes: b"a" })
        });
        let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
        let (s_ev_tx, _s_ev_rx) = mpsc::channel(16);
        let (resumed_term_tx, mut resumed_term_rx) = oneshot::channel();
        batch.suspended.push_back(SuspendedHost {
            suspended_id: 1,
            suspended_at: Instant::now(),
            run: Box::new(FixedRun { limit: 2, produced: 0 }),
            link: Link {
                cancel: CancellationToken::new(),
                events: s_ev_tx,
                terminal: Some(resumed_term_tx),
                bytes: Arc::new(Semaphore::new(4096)),
                max_bytes: 4096,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                output_cap: 4096,
                stop: None,
                progress: false,
                queued_at: Instant::now(),
                _scope: None,
            },
            budget: LaneBudget {
                base: 1024,
                per_token: 0,
                step_tokens: 8,
                max_tokens: 512,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            reserved: 512,
            memory: mem,
            opened: Opened::default(),
            engine_constraint: false,
            stalled_since: None,
            generated: 0,
            prefill_at: None,
            state: SuspendedLaneState {
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                constraint: None,
                prompt: prompt.len() as u64,
                limit: 2,
                produced: 0,
                prefilled: 0,
                draft: None,
                dflash2_armed: false,
                ragged: false,
                long: true,
                snapshot_restarted: false,
                device: SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: false,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Disabled,
                },
            },
        });

        let mut on_event = |event: BatchEvent<'_>| match event {
            BatchEvent::TryAcquireResume { memory, out, .. } => {
                *out = Some(coord.reserve_text(memory)?);
                Ok(())
            }
            BatchEvent::ReleaseResident { .. }
            | BatchEvent::LaneSuspended { .. }
            | BatchEvent::LaneSuspendAborted { .. }
            | BatchEvent::SuspendedDropped { .. }
            | BatchEvent::GrantReleased { .. } => Ok(()),
            BatchEvent::TryGrow { .. } => Err(Fault::new("memory_pressure", "grow")),
        };

        // First tick starts background resume preparation and prefills the active lane.
        batch.tick(|| false, &mut on_event);
        entered_rx.recv().expect("background prepare_resume entered gate");
        assert!(batch.has_active_hosts());
        assert!(!batch.idle());
        assert!(batch.unload().is_err(), "resuming lane must block model unload");

        // While prepare_resume is gated, active decode lane advances >= 3 ticks without blocking.
        for _ in 0..3 {
            batch.tick(|| false, &mut on_event);
        }
        assert!(
            decode_ticks.load(Ordering::Acquire) >= 3,
            "active decode lane must advance at least 3 ticks while background resume prepares"
        );
        assert_eq!(prepared_calls.load(Ordering::Acquire), 0);

        // Release gate, wait for wake notification, then finish both lanes cleanly.
        release_tx.send(()).unwrap();
        wake_rx.recv().expect("wake signal after prepare_resume completes");
        assert!(batch.runnable());

        for _ in 0..16 {
            if batch.idle() {
                break;
            }
            batch.tick(|| false, &mut on_event);
        }
        assert!(batch.idle());
        assert_eq!(prepared_calls.load(Ordering::Acquire), 1);
        assert_eq!(sync_calls.load(Ordering::Acquire), 0);
        assert!(active_term_rx.try_recv().expect("active finished").fault.is_none());
        assert!(resumed_term_rx.try_recv().expect("resumed finished").fault.is_none());
    }

    #[test]
    fn resume_cancelled_while_preparing_releases_grant_before_terminal_and_no_double_drop() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::admission::{Action, AdmissionConfig, AdmissionEngine, QueueRequest};
        use crate::registry::{ModelKind, ModelRegistry, ModelSpec, ResidencyMode};
        use vesperforge::context_store::{CELL_BYTES, ContextStore};
        use vesperforge::session_cache::{
            BlockChain, CacheScope, Domain, SessionCache, inflight_resident_restore_bytes,
        };
        use vesperforge::text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord};
        use vesperforge::text_engine::{
            Facts, QsaPagingPolicy, Readout, ResumePrepTask, SessionOpen, SuspendedDeviceState,
        };

        struct CancelWhilePreparingDevice {
            entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        }

        impl Device for CancelWhilePreparingDevice {
            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn close(&mut self, _: usize) {}
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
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
            fn prefill(&mut self, _: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> { Ok(None) }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn prepare_resume(&self, state: &SuspendedDeviceState) -> Option<ResumePrepTask> {
                let scope = state.scope.clone();
                let plan = state.plan.clone();
                let entered_tx = self.entered_tx.lock().unwrap().take();
                let release_rx = self.release_rx.lock().unwrap().take();
                Some(Box::new(move || {
                    let restored = scope.load(&plan);
                    if let Some(tx) = entered_tx {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release_rx {
                        let _ = rx.recv();
                    }
                    Ok(restored)
                }))
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct NoopRun;
        impl TextRun for NoopRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn accept(&mut self, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        // Create a disk-backed pageable snapshot so scope.load(&plan) reserves ResidentRestoreGuard.
        let dir = tempfile::tempdir().unwrap();
        let store = ContextStore::open(dir.path()).unwrap();
        let cache = Arc::new(SessionCache::new(store).unwrap());
        let scope = CacheScope::durable(cache.clone());
        let domain = Domain::new([62; 32], b"cancel-preparing-test".to_vec());
        let prompt: Vec<u32> = (0..SNAPSHOT_BLOCK as u32).collect();
        let mut chain = BlockChain::default();
        const QSA_CELLS_PER_LAYER: usize = 8;
        let hot = vec![0xAAu8; vesperforge::context_store::segment::PAGE_BYTES];
        let mut block_payload = hot;
        block_payload.extend(std::iter::repeat_n(0xBBu8, QSA_CELLS_PER_LAYER * CELL_BYTES));
        let plan = scope
            .store_durable_with_chains(
                &domain,
                Some(&mut chain),
                None,
                &prompt,
                SNAPSHOT_BLOCK,
                Duration::from_secs(5),
                |ends, sink| {
                    ends.iter().all(|&end| {
                        sink(SnapshotRecord::Block {
                            end: end as usize,
                            bytes: &block_payload,
                            cells: QSA_CELLS_PER_LAYER,
                        })
                    }) && sink(SnapshotRecord::Anchor {
                        end: SNAPSHOT_BLOCK,
                        bytes: b"cancel-anchor",
                    })
                },
            )
            .expect("durable pageable snapshot");

        // Set up real AdmissionEngine with exact capacity for one resident model + one lane.
        let resident_bytes = 2048u64;
        let lane_mem = Memory { wired: 1024, peak: 1024 };
        let cap = resident_bytes + lane_mem.peak;
        let dual = DualGateBudget {
            metal_cap_bytes: cap,
            policy_cap_bytes: cap,
            os_reserve_bytes: 0,
            max_active_lanes: 2,
        };
        let spec = ModelSpec {
            id: "m".into(),
            kind: ModelKind::Text,
            family: "test".into(),
            path: dir.path().to_path_buf(),
            max_position_embeddings: 4096,
            weights_digest: "digest".into(),
            disk_fingerprint: None,
            precision: PrecisionMode::Exact,
            convert_target: String::new(),
            quant_cache_dir: None,
            residency_mode: ResidencyMode::Auto,
            preload: true,
            pinned: false,
            idle_ttl_ms: 60_000,
            switch_aging_ms: 1000,
            queue_wait_timeout_ms: 60_000,
            load_timeout_ms: 60_000,
            min_residency_override_ms: None,
            estimate_available: true,
            full_wired_bytes: resident_bytes,
            full_peak_bytes: resident_bytes,
            min_wired_bytes: resident_bytes,
            min_peak_bytes: resident_bytes,
            load_peak_wired_bytes: resident_bytes,
            load_peak_bytes: resident_bytes,
            l1_reclaimable_bytes: 0,
            lane_base_bytes: lane_mem.wired,
            lane_bytes_per_token: 0,
            lane_reserve_tokens: 0,
            default_for: Vec::new(),
            image_profile: None,
        };
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: dual,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 10_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![spec]).unwrap(),
        )
        .unwrap();
        engine
            .mark_preloaded("m", resident_bytes, resident_bytes, 0, 0, 0)
            .unwrap();
        let (_, admit_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "m".into(),
                    lane_memory: lane_mem,
                    payload_bytes: 1,
                    enqueued_at_ms: 1,
                },
                1,
                cap,
            )
            .unwrap();
        let initial_grant = admit_acts
            .into_iter()
            .find_map(|a| match a {
                Action::Admit(grant) => Some(grant),
                _ => None,
            })
            .unwrap();
        // Move the lane into suspended state inside AdmissionEngine.
        engine
            .release_grant_for_suspend_deferred(initial_grant.grant_id, 1, 3, 3)
            .unwrap();

        let coord = Coordinator::new(dual, Duration::from_secs(1), move || cap)
            .unwrap()
            .with_memory_pressure_sampler(|| 0);

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let (wake_tx, wake_rx) = std::sync::mpsc::sync_channel(4);

        let mut batch = TextBatch::new(
            Box::new(CancelWhilePreparingDevice {
                entered_tx: Mutex::new(Some(entered_tx)),
                release_rx: Mutex::new(Some(release_rx)),
            }),
            Duration::from_secs(30),
        );
        batch.set_wake(Arc::new(move || {
            let _ = wake_tx.try_send(());
        }));

        let cancel = CancellationToken::new();
        let (ev_tx, _ev_rx) = mpsc::channel(8);
        let (term_tx, mut term_rx) = oneshot::channel();
        batch.suspended.push_back(SuspendedHost {
            suspended_id: 1,
            suspended_at: Instant::now(),
            run: Box::new(NoopRun),
            link: Link {
                cancel: cancel.clone(),
                events: ev_tx,
                terminal: Some(term_tx),
                bytes: Arc::new(Semaphore::new(4096)),
                max_bytes: 4096,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                output_cap: 4096,
                stop: None,
                progress: false,
                queued_at: Instant::now(),
                _scope: None,
            },
            budget: LaneBudget {
                base: 1024,
                per_token: 0,
                step_tokens: 8,
                max_tokens: 512,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            reserved: 512,
            memory: lane_mem,
            opened: Opened::default(),
            engine_constraint: false,
            stalled_since: None,
            generated: 0,
            prefill_at: None,
            state: SuspendedLaneState {
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                constraint: None,
                prompt: prompt.len() as u64,
                limit: 1,
                produced: 0,
                prefilled: 0,
                draft: None,
                dflash2_armed: false,
                ragged: false,
                long: true,
                snapshot_restarted: false,
                device: SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: false,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Auto,
                },
            },
        });

        // Tick 1: acquire resume grant and enter background prepare_resume.
        batch.tick(|| false, |event| match event {
            BatchEvent::TryAcquireResume { suspended_id, memory, out } => {
                let grant = engine
                    .try_admit_resume("m", suspended_id, memory, 10, 10, cap)
                    .expect("resume grant");
                *out = Some(coord.test_multi_resume_lease(&grant));
                Ok(())
            }
            _ => Ok(()),
        });
        entered_rx.recv().expect("entered prepare_resume gate");

        // Cancel while preparing.
        cancel.cancel();
        assert!(batch.cancelled());
        assert!(batch.runnable());

        let grant_released_count = AtomicUsize::new(0);
        let suspended_dropped_count = AtomicUsize::new(0);
        batch.tick(|| false, |event| match event {
            BatchEvent::GrantReleased { grant_id } => {
                grant_released_count.fetch_add(1, Ordering::AcqRel);
                // Terminal response must NOT be delivered before grant release completes.
                assert!(
                    term_rx.try_recv().is_err(),
                    "terminal response must be sent strictly after GrantReleased"
                );
                let (el, ew, ep) = coord.test_external_usage();
                assert_eq!((el, ew, ep), (0, 0, 0));
                engine.set_external_usage(el, ew, ep);
                let _ = engine.release_grant(grant_id, 11, 11, cap);
                Ok(())
            }
            BatchEvent::SuspendedDropped { .. } => {
                suspended_dropped_count.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            _ => Ok(()),
        });

        assert_eq!(grant_released_count.load(Ordering::Acquire), 1);
        assert_eq!(
            suspended_dropped_count.load(Ordering::Acquire),
            0,
            "cancelling a resuming lane must never emit SuspendedDropped"
        );
        assert!(
            term_rx.try_recv().is_ok(),
            "terminal response must be sent after GrantReleased"
        );
        assert!(batch.idle());

        // New full-capacity request must be admitted immediately with zero wait.
        let (_, follow_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "m".into(),
                    lane_memory: lane_mem,
                    payload_bytes: 1,
                    enqueued_at_ms: 12,
                },
                12,
                cap,
            )
            .unwrap();
        assert!(
            follow_acts.iter().any(|a| matches!(a, Action::Admit(_))),
            "released grant must allow immediate admission of a new request"
        );

        // Release background gate and wait for thread exit, then assert zero inflight restore bytes.
        release_tx.send(()).unwrap();
        wake_rx.recv().expect("background prepare thread exited");
        assert_eq!(
            inflight_resident_restore_bytes(),
            0,
            "abandoned Restored handle must drop immediately on background thread"
        );
    }

    #[test]
    fn resume_timeout_and_missing_snapshot_while_preparing_release_grant_cleanly() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use vesperforge::context_store::memory::MemoryStore;
        use vesperforge::session_cache::{CacheScope, Domain, Restored};
        use vesperforge::text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord};
        use vesperforge::text_engine::{
            Facts, QsaPagingPolicy, Readout, ResumePrepTask, SessionOpen, SuspendedDeviceState,
        };

        enum PrepMode {
            Gated(
                Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
                Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            ),
            MissingSnapshot,
        }

        struct OutcomeDevice {
            mode: PrepMode,
            slots: BTreeMap<usize, bool>,
        }

        impl Device for OutcomeDevice {
            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let done = self.slots.get(&slot).copied().unwrap_or(true);
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: if done { 0 } else { 1 },
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                self.slots.insert(slot, true);
                Ok(Some(42))
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn prepare_resume(&self, _: &SuspendedDeviceState) -> Option<ResumePrepTask> {
                match &self.mode {
                    PrepMode::Gated(entered, release) => {
                        let entered_tx = entered.lock().unwrap().take();
                        let release_rx = release.lock().unwrap().take();
                        Some(Box::new(move || {
                            if let Some(tx) = entered_tx {
                                let _ = tx.send(());
                            }
                            if let Some(rx) = release_rx {
                                let _ = rx.recv();
                            }
                            Ok(None)
                        }))
                    }
                    PrepMode::MissingSnapshot => Some(Box::new(|| Ok(None))),
                }
            }
            fn resume_slot_prepared(
                &mut self,
                slot: usize,
                state: SuspendedDeviceState,
                restored: Option<Restored>,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                assert!(restored.is_none());
                if matches!(state.qsa_paging, QsaPagingPolicy::Required { .. }) {
                    return Err(TextError::from(
                        "suspended snapshot missing for required live QSA paging lane",
                    ));
                }
                self.slots.insert(slot, false);
                Ok(Opened::default())
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct MissTrackingRun {
            saw_miss: Arc<AtomicBool>,
        }
        impl TextRun for MissTrackingRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                Ok(TextStep::Finished {
                    events: Vec::new(),
                    terminal: SemanticEvent::Completed {
                        output_tokens: 1,
                        stop_reason: StopReason::EndTurn,
                        replay_segments: Vec::new(),
                        tip_block_key: None,
                    },
                })
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn snapshot_miss(&mut self) {
                self.saw_miss.store(true, Ordering::Release);
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        let make_suspended = |qsa_paging: QsaPagingPolicy, saw_miss: Arc<AtomicBool>| {
            let store = MemoryStore::new(1 << 20);
            let scope = CacheScope::memory(store);
            let domain = Domain::new([63; 32], b"timeout-missing-test".to_vec());
            let prompt: Vec<u32> = (0..SNAPSHOT_BLOCK as u32).collect();
            let _ = scope.store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
                ends.iter().all(|&end| {
                    sink(SnapshotRecord::Block { end: end as usize, bytes: &[1; 16], cells: 0 })
                }) && sink(SnapshotRecord::Anchor { end: SNAPSHOT_BLOCK, bytes: b"a" })
            });
            let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
            let (ev_tx, ev_rx) = mpsc::channel(8);
            let (term_tx, term_rx) = oneshot::channel();
            let mem = Memory { wired: 1024, peak: 1024 };
            let host = SuspendedHost {
                suspended_id: 1,
                suspended_at: Instant::now(),
                run: Box::new(MissTrackingRun { saw_miss }),
                link: Link {
                    cancel: CancellationToken::new(),
                    events: ev_tx,
                    terminal: Some(term_tx),
                    bytes: Arc::new(Semaphore::new(4096)),
                    max_bytes: 4096,
                    pending: VecDeque::new(),
                    pending_terminal: None,
                    output_bytes: 0,
                    output_cap: 4096,
                    stop: None,
                    progress: false,
                    queued_at: Instant::now(),
                    _scope: None,
                },
                budget: LaneBudget {
                    base: 1024,
                    per_token: 0,
                    step_tokens: 8,
                    max_tokens: 512,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                reserved: 512,
                memory: mem,
                opened: Opened { cached_tokens: 64, tip: None, ragged: false },
                engine_constraint: false,
                stalled_since: None,
                generated: 0,
                prefill_at: None,
                state: SuspendedLaneState {
                    readout: Readout { spec: SamplingSpec::default(), mask: None },
                    constraint: None,
                    prompt: prompt.len() as u64,
                    limit: 1,
                    produced: 0,
                    prefilled: 0,
                    draft: None,
                    dflash2_armed: false,
                    ragged: false,
                    long: true,
                    snapshot_restarted: false,
                    device: SuspendedDeviceState {
                        plan,
                        prompt,
                        mode: PrecisionMode::Exact,
                        scheduled_plan: Plan::EXACT,
                        stop_ids: Vec::new(),
                        mtp: false,
                        dflash2: false,
                        scope,
                        canonical: domain.clone(),
                        ragged_domain: domain,
                        anchor_at: Some(SNAPSHOT_BLOCK),
                        from_ragged: false,
                        live_qsa_paging_disabled: false,
                        qsa_paging,
                    },
                },
            };
            (host, ev_rx, term_rx, mem)
        };

        // Case 1: timeout while Preparing returns memory_pressure and releases lease without SuspendedDropped.
        {
            let mem = Memory { wired: 1024, peak: 1024 };
            let budget = DualGateBudget {
                metal_cap_bytes: 1024,
                policy_cap_bytes: 1024,
                os_reserve_bytes: 0,
                max_active_lanes: 1,
            };
            let coord = Coordinator::new(budget, Duration::from_secs(1), || 4096)
                .unwrap()
                .with_memory_pressure_sampler(|| 0);
            let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
            let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
            let (wake_tx, wake_rx) = std::sync::mpsc::sync_channel(4);
            let mut batch = TextBatch::new(
                Box::new(OutcomeDevice {
                    mode: PrepMode::Gated(
                        Mutex::new(Some(entered_tx)),
                        Mutex::new(Some(release_rx)),
                    ),
                    slots: BTreeMap::new(),
                }),
                Duration::from_secs(30),
            );
            batch.set_wake(Arc::new(move || {
                let _ = wake_tx.try_send(());
            }));
            let (host, _ev_rx, mut term_rx, _) =
                make_suspended(QsaPagingPolicy::Auto, Arc::new(AtomicBool::new(false)));
            batch.suspended.push_back(host);

            batch.tick(|| false, |ev| {
                if let BatchEvent::TryAcquireResume { memory, out, .. } = ev {
                    *out = Some(coord.reserve_text(memory).expect("case 1 reserve_text"));
                }
                Ok(())
            });
            entered_rx.recv().unwrap();

            // Expire resume_timeout deterministically without sleeping.
            batch.set_resume_timeout(Duration::ZERO);
            assert!(batch.runnable());
            let dropped = AtomicUsize::new(0);
            batch.tick(|| false, |ev| {
                if matches!(ev, BatchEvent::SuspendedDropped { .. }) {
                    dropped.fetch_add(1, Ordering::AcqRel);
                }
                Ok(())
            });
            assert_eq!(dropped.load(Ordering::Acquire), 0);
            let terminal = term_rx.try_recv().expect("timeout terminal");
            assert_eq!(terminal.fault.expect("timeout fault").code, "memory_pressure");
            drop(coord.reserve_text(mem).expect("lease must be released after timeout"));
            release_tx.send(()).unwrap();
            wake_rx.recv().unwrap();
        }

        // Case 2: missing snapshot for non-Required falls back to recompute.
        {
            let mem = Memory { wired: 1024, peak: 1024 };
            let budget = DualGateBudget {
                metal_cap_bytes: 1024,
                policy_cap_bytes: 1024,
                os_reserve_bytes: 0,
                max_active_lanes: 1,
            };
            let coord = Coordinator::new(budget, Duration::from_secs(1), || 4096)
                .unwrap()
                .with_memory_pressure_sampler(|| 0);
            let (wake_tx, wake_rx) = std::sync::mpsc::sync_channel(4);
            let mut batch = TextBatch::new(
                Box::new(OutcomeDevice {
                    mode: PrepMode::MissingSnapshot,
                    slots: BTreeMap::new(),
                }),
                Duration::from_secs(30),
            );
            batch.set_wake(Arc::new(move || {
                let _ = wake_tx.try_send(());
            }));
            let saw_miss = Arc::new(AtomicBool::new(false));
            let (host, _ev_rx, mut term_rx, _) =
                make_suspended(QsaPagingPolicy::Auto, Arc::clone(&saw_miss));
            batch.suspended.push_back(host);

            batch.tick(|| false, |ev| {
                if let BatchEvent::TryAcquireResume { memory, out, .. } = ev {
                    *out = Some(coord.reserve_text(memory).expect("case 2 reserve_text"));
                }
                Ok(())
            });
            wake_rx.recv().unwrap();
            for _ in 0..8 {
                if batch.idle() {
                    break;
                }
                batch.tick(|| false, |_| Ok(()));
            }
            assert!(batch.idle());
            assert!(saw_miss.load(Ordering::Acquire));
            assert!(term_rx.try_recv().expect("fallback terminal").fault.is_none());
            drop(coord.reserve_text(mem).expect("lease released after fallback completion"));
        }

        // Case 3: missing snapshot for Required fails closed and releases lease cleanly.
        {
            let mem = Memory { wired: 1024, peak: 1024 };
            let budget = DualGateBudget {
                metal_cap_bytes: 1024,
                policy_cap_bytes: 1024,
                os_reserve_bytes: 0,
                max_active_lanes: 1,
            };
            let coord = Coordinator::new(budget, Duration::from_secs(1), || 4096)
                .unwrap()
                .with_memory_pressure_sampler(|| 0);
            let (wake_tx, wake_rx) = std::sync::mpsc::sync_channel(4);
            let mut batch = TextBatch::new(
                Box::new(OutcomeDevice {
                    mode: PrepMode::MissingSnapshot,
                    slots: BTreeMap::new(),
                }),
                Duration::from_secs(30),
            );
            batch.set_wake(Arc::new(move || {
                let _ = wake_tx.try_send(());
            }));
            let (host, _ev_rx, mut term_rx, _) = make_suspended(
                QsaPagingPolicy::Required { pages: 64 },
                Arc::new(AtomicBool::new(false)),
            );
            batch.suspended.push_back(host);

            batch.tick(|| false, |ev| {
                if let BatchEvent::TryAcquireResume { memory, out, .. } = ev {
                    *out = Some(coord.reserve_text(memory).expect("case 3 reserve_text"));
                }
                Ok(())
            });
            wake_rx.recv().unwrap();
            let dropped = AtomicUsize::new(0);
            batch.tick(|| false, |ev| {
                if matches!(ev, BatchEvent::SuspendedDropped { .. }) {
                    dropped.fetch_add(1, Ordering::AcqRel);
                }
                Ok(())
            });
            assert_eq!(dropped.load(Ordering::Acquire), 0);
            assert!(batch.idle());
            assert!(term_rx.try_recv().expect("required fail terminal").fault.is_some());
            drop(coord.reserve_text(mem).expect("lease released after Required fail-closed"));
        }
    }

    #[test]
    fn rollback_spilled_ids_keeps_synchronous_readmission_semantics() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use vesperforge::context_store::memory::MemoryStore;
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord};
        use vesperforge::text_engine::{
            Facts, QsaPagingPolicy, Readout, ResumePrepTask, SessionOpen, SuspendedDeviceState,
        };

        struct SyncRollbackDevice {
            prepare_calls: Arc<AtomicUsize>,
            sync_resume_calls: Arc<AtomicUsize>,
        }

        impl Device for SyncRollbackDevice {
            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn close(&mut self, _: usize) {}
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, _: usize) -> Facts {
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: 1,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, _: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> { Ok(None) }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn prepare_resume(&self, _: &SuspendedDeviceState) -> Option<ResumePrepTask> {
                self.prepare_calls.fetch_add(1, Ordering::AcqRel);
                Some(Box::new(|| Ok(None)))
            }
            fn resume_slot(
                &mut self,
                _: usize,
                _: SuspendedDeviceState,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                self.sync_resume_calls.fetch_add(1, Ordering::AcqRel);
                Ok(Opened {
                    cached_tokens: SNAPSHOT_BLOCK,
                    ..Opened::default()
                })
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct NoopRun;
        impl TextRun for NoopRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn accept(&mut self, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        let store = MemoryStore::new(1 << 20);
        let scope = CacheScope::memory(store);
        let domain = Domain::new([64; 32], b"sync-rollback-test".to_vec());
        let prompt: Vec<u32> = (0..SNAPSHOT_BLOCK as u32).collect();
        let _ = scope.store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
            ends.iter().all(|&end| {
                sink(SnapshotRecord::Block { end: end as usize, bytes: &[1; 16], cells: 0 })
            }) && sink(SnapshotRecord::Anchor { end: SNAPSHOT_BLOCK, bytes: b"a" })
        });
        let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();

        let mem = Memory { wired: 1024, peak: 1024 };
        let budget = DualGateBudget {
            metal_cap_bytes: 2048,
            policy_cap_bytes: 2048,
            os_reserve_bytes: 0,
            max_active_lanes: 2,
        };
        let coord = Coordinator::new(budget, Duration::from_secs(1), || 4096)
            .unwrap()
            .with_memory_pressure_sampler(|| 0);

        let prepare_calls = Arc::new(AtomicUsize::new(0));
        let sync_resume_calls = Arc::new(AtomicUsize::new(0));
        let mut batch = TextBatch::new(
            Box::new(SyncRollbackDevice {
                prepare_calls: Arc::clone(&prepare_calls),
                sync_resume_calls: Arc::clone(&sync_resume_calls),
            }),
            Duration::from_secs(30),
        );

        let (ev_tx, _ev_rx) = mpsc::channel(8);
        let (term_tx, _term_rx) = oneshot::channel();
        batch.suspended.push_back(SuspendedHost {
            suspended_id: 7,
            suspended_at: Instant::now(),
            run: Box::new(NoopRun),
            link: Link {
                cancel: CancellationToken::new(),
                events: ev_tx,
                terminal: Some(term_tx),
                bytes: Arc::new(Semaphore::new(4096)),
                max_bytes: 4096,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                output_cap: 4096,
                stop: None,
                progress: false,
                queued_at: Instant::now(),
                _scope: None,
            },
            budget: LaneBudget {
                base: 1024,
                per_token: 0,
                step_tokens: 8,
                max_tokens: 512,
                growth_peak_per_token: 0,
                deepseek41: None,
                qsa_paged: None,
            },
            reserved: 512,
            memory: mem,
            opened: Opened::default(),
            engine_constraint: false,
            stalled_since: None,
            generated: 0,
            prefill_at: None,
            state: SuspendedLaneState {
                readout: Readout { spec: SamplingSpec::default(), mask: None },
                constraint: None,
                prompt: prompt.len() as u64,
                limit: 1,
                produced: 0,
                prefilled: 0,
                draft: None,
                dflash2_armed: false,
                ragged: false,
                long: true,
                snapshot_restarted: false,
                device: SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: false,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Auto,
                },
            },
        });

        batch.poll_suspended_ids_now(&[7], &mut |ev| {
            if let BatchEvent::TryAcquireResume { memory, out, .. } = ev {
                *out = Some(coord.reserve_text(memory)?);
            }
            Ok(())
        });

        assert_eq!(prepare_calls.load(Ordering::Acquire), 0);
        assert_eq!(sync_resume_calls.load(Ordering::Acquire), 1);
        assert!(batch.resuming.is_empty());
        assert_eq!(batch.hosts.len(), 1);
    }

    #[tokio::test]
    async fn finalize_loaded_cancelled_in_spawn_blocking_releases_lease_immediately() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::Config;
        use crate::backend::{ContextStoreBackend, Model, TextEngineBackend};
        use crate::native::NoImages;
        use vesperforge::text::{CohortPrefill, CopyStep, DFlash2Step, MtpStep};
        use vesperforge::text_engine::{Facts, Readout, SessionOpen};

        #[derive(Default)]
        struct SingleShotDevice;
        impl Device for SingleShotDevice {
            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn close(&mut self, _: usize) {}
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, _: usize) -> Facts {
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: 1,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, _: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> { Ok(Some(7)) }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(7) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(7) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct DoneRun;
        impl TextRun for DoneRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                Ok(TextStep::Finished {
                    events: Vec::new(),
                    terminal: SemanticEvent::Completed {
                        output_tokens: 1,
                        stop_reason: StopReason::EndTurn,
                        replay_segments: Vec::new(),
                        tip_block_key: None,
                    },
                })
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        struct GatedFinalizeBackend {
            calls: AtomicUsize,
            entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            exited_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
        }

        impl TextEngineBackend for GatedFinalizeBackend {
            fn models(&self) -> Vec<Model> {
                vec![Model {
                    id: "finalize-model".into(),
                    max_position_embeddings: 4096,
                }]
            }
            fn default_precision(&self, _: &str) -> PrecisionMode {
                PrecisionMode::Exact
            }
            fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
                Ok(PreparedText {
                    vision_bytes: 0,
                    lane: LaneSpec {
                        open: SessionOpen {
                            prompt: vec![1],
                            context: None,
                            stop_ids: Vec::new(),
                            mode: PrecisionMode::Exact,
                            plan: Plan::EXACT,
                            mtp: false,
                            dflash2: false,
                            snapshots: None,
                            media: Vec::new(),
                            qsa_paging: Default::default(),
                        },
                        readout: Readout { spec: request.sampling, mask: None },
                        limit: 4,
                    },
                    budget: LaneBudget {
                        base: 1024,
                        per_token: 0,
                        step_tokens: 8,
                        max_tokens: 16,
                        growth_peak_per_token: 0,
                        deepseek41: None,
                        qsa_paged: None,
                    },
                    run: Box::new(DoneRun),
                })
            }
            fn finalize_loaded(
                &self,
                _: &str,
                _: &ContextScope,
                _: &dyn ContextStoreBackend,
                _: &mut PreparedText,
            ) -> Result<()> {
                if self.calls.fetch_add(1, Ordering::AcqRel) == 0 {
                    if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = self.release_rx.lock().unwrap().take() {
                        let _ = rx.recv();
                    }
                    if let Some(tx) = self.exited_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                }
                Ok(())
            }
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let (exited_tx, exited_rx) = std::sync::mpsc::sync_channel(1);
        let backend = Arc::new(GatedFinalizeBackend {
            calls: AtomicUsize::new(0),
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            exited_tx: Mutex::new(Some(exited_tx)),
        });

        let dir = tempfile::tempdir().unwrap();
        let config = Config {
            database: dir.path().join("finalize.sqlite"),
            ..Config::default()
        };
        // Capacity fits exactly 1 lane so leaking lease blocks request 2.
        let budget = DualGateBudget {
            metal_cap_bytes: 1024,
            policy_cap_bytes: 1024,
            os_reserve_bytes: 0,
            max_active_lanes: 1,
        };
        let device = Coordinator::with_text(
            budget,
            Duration::from_secs(1),
            || 4096,
            Memory::default(),
            Memory::default(),
            config.text_options(),
            || Ok(Box::new(SingleShotDevice)),
        )
        .unwrap()
        .with_memory_pressure_sampler(|| 0);
        let app = App::new(config, None, backend, Arc::new(NoImages), device)
            .await
            .unwrap();

        let make_req = || -> Create {
            serde_json::from_value(json!({
                "model": "finalize-model",
                "input": "hello",
                "precision": "exact"
            }))
            .unwrap()
        };

        let token1 = CancellationToken::new();
        let app1 = Arc::clone(&app);
        let t1 = token1.clone();
        let req1 = make_req();
        let first = tokio::spawn(async move { start(app1, req1, None, t1, None).await });

        // Wait until request 1 enters spawn_blocking(finalize_loaded) while holding the sole lease.
        tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
            .await
            .unwrap();

        // Cancel request 1 and verify start() returns immediately and releases the lease.
        token1.cancel();
        let err = match first.await.unwrap() {
            Ok(_) => panic!("cancelled request must fail"),
            Err(err) => err,
        };
        assert_eq!(err.code, "request_cancelled");

        // Request 2 must be admitted and complete immediately while request 1's blocking task is still gated.
        let exec2 = start(Arc::clone(&app), make_req(), None, CancellationToken::new(), None)
            .await
            .expect("released lease must allow immediate admission of request 2");
        let stream = exec2.frames(false);
        pin_mut!(stream);
        let terminal = stream
            .fold(None, |_, frame| std::future::ready(Some(frame)))
            .await
            .unwrap();
        assert_eq!(terminal.wire["response"]["status"], json!("completed"));

        // Release request 1's blocking task and confirm clean exit.
        release_tx.send(()).unwrap();
        tokio::task::spawn_blocking(move || exited_rx.recv().unwrap())
            .await
            .unwrap();
    }

    #[test]
    fn suspend_background_verify_does_not_block_active_text_decode() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{
            CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord,
        };
        use vesperforge::text_engine::{
            Facts, PreparedSuspendDevice, QsaPagingPolicy, Readout, SessionOpen,
            SuspendedDeviceState,
        };

        struct GatedSuspendDevice {
            slots: BTreeMap<usize, usize>,
            decode_ticks: Arc<AtomicUsize>,
            finish_calls: Arc<AtomicUsize>,
            abort_calls: Arc<AtomicUsize>,
            entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        }

        impl Device for GatedSuspendDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, open.prompt.len());
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, slot: usize) -> Facts {
                let remaining = self.slots.get(&slot).copied().unwrap_or(0);
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: remaining,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                let rem = self.slots.get_mut(&slot).expect("open slot");
                if *rem > SNAPSHOT_BLOCK {
                    *rem -= SNAPSHOT_BLOCK;
                    Ok(None)
                } else {
                    *rem = 0;
                    Ok(Some(1))
                }
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
                Vec::new()
            }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                self.decode_ticks.fetch_add(1, Ordering::AcqRel);
                lanes.iter().map(|_| Ok(2)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> {
                self.decode_ticks.fetch_add(1, Ordering::AcqRel);
                Ok(2)
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
                Vec::new()
            }
            fn mtp_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: u32,
                _: usize,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: usize,
                _: &Readout,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.slots
                    .get(&slot)
                    .is_some_and(|&rem| rem >= SNAPSHOT_BLOCK && rem % SNAPSHOT_BLOCK == 0)
            }
            fn supports_async_suspend(&self) -> bool {
                true
            }
            fn begin_suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                _: Instant,
            ) -> std::result::Result<Option<PreparedSuspendDevice>, TextError> {
                if !self.can_suspend_slot(slot) {
                    return Ok(None);
                }
                let entered_tx = self.entered_tx.lock().unwrap().take();
                let release_rx = self.release_rx.lock().unwrap().take();
                let domain = Domain::new([11; 32], b"async-suspend-decode".to_vec());
                let prompt = vec![1; SNAPSHOT_BLOCK * 2];
                let scope = CacheScope::memory(vesperforge::context_store::MemoryStore::new(
                    1024 * 1024,
                ));
                scope
                    .store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block {
                                end: end as usize,
                                bytes: &[1u8; 64],
                                cells: 0,
                            })
                        }) && sink(SnapshotRecord::Anchor {
                            end: SNAPSHOT_BLOCK,
                            bytes: b"anchor",
                        })
                    })
                    .unwrap();
                let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
                let state = SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: ragged,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Disabled,
                };
                Ok(Some(PreparedSuspendDevice {
                    state,
                    verify: Box::new(move |_cancel| {
                        if let Some(tx) = entered_tx {
                            let _ = tx.send(());
                        }
                        if let Some(rx) = release_rx {
                            let _ = rx.recv();
                        }
                        Ok(true)
                    }),
                }))
            }
            fn finish_suspend_slot(&mut self, slot: usize) {
                self.finish_calls.fetch_add(1, Ordering::AcqRel);
                self.close(slot);
            }
            fn abort_suspend_slot(&mut self, _: usize) {
                self.abort_calls.fetch_add(1, Ordering::AcqRel);
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct FixedRun {
            limit: u64,
            produced: u64,
        }
        impl TextRun for FixedRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                self.produced += 1;
                Ok(TextStep::Decode(Vec::new()))
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> {
                self.produced += 1;
                if self.produced >= self.limit {
                    Ok(TextStep::Finished {
                        events: Vec::new(),
                        terminal: SemanticEvent::Completed {
                            output_tokens: self.produced,
                            stop_reason: StopReason::EndTurn,
                            replay_segments: Vec::new(),
                            tip_block_key: None,
                        },
                    })
                } else {
                    Ok(TextStep::Decode(Vec::new()))
                }
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let (wake_tx, wake_rx) = std::sync::mpsc::sync_channel(4);
        let decode_ticks = Arc::new(AtomicUsize::new(0));
        let finish_calls = Arc::new(AtomicUsize::new(0));
        let abort_calls = Arc::new(AtomicUsize::new(0));

        let mem = Memory { wired: 1024, peak: 1024 };
        let budget = DualGateBudget {
            metal_cap_bytes: 4096,
            policy_cap_bytes: 4096,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let coord = Coordinator::new(budget, Duration::from_secs(1), || 8192)
            .unwrap()
            .with_memory_pressure_sampler(|| 0);

        let mut batch = TextBatch::new(
            Box::new(GatedSuspendDevice {
                slots: BTreeMap::new(),
                decode_ticks: Arc::clone(&decode_ticks),
                finish_calls: Arc::clone(&finish_calls),
                abort_calls: Arc::clone(&abort_calls),
                entered_tx: Mutex::new(Some(entered_tx)),
                release_rx: Mutex::new(Some(release_rx)),
            }),
            Duration::from_secs(30),
        );
        batch.set_suspend_min_tokens(SNAPSHOT_BLOCK as u64);
        batch.set_wake(Arc::new(move || {
            let _ = wake_tx.try_send(());
        }));

        let make_lane = |prompt_len: usize, limit: u64| {
            let (ev_tx, ev_rx) = mpsc::channel(16);
            let (term_tx, term_rx) = oneshot::channel();
            let lane = TextLane {
                prepared: PreparedText {
                    vision_bytes: 0,
                    lane: LaneSpec {
                        open: SessionOpen {
                            prompt: vec![1; prompt_len],
                            context: Some(SNAPSHOT_BLOCK * 4),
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
                        limit,
                    },
                    budget: LaneBudget {
                        base: 1024,
                        per_token: 0,
                        step_tokens: 8,
                        max_tokens: (SNAPSHOT_BLOCK * 4) as u64,
                        growth_peak_per_token: 0,
                        deepseek41: None,
                        qsa_paged: None,
                    },
                    run: Box::new(FixedRun { limit, produced: 0 }),
                },
                reserved: (SNAPSHOT_BLOCK * 4) as u64,
                link: Link {
                    cancel: CancellationToken::new(),
                    events: ev_tx,
                    terminal: Some(term_tx),
                    bytes: Arc::new(Semaphore::new(4096)),
                    max_bytes: 4096,
                    pending: VecDeque::new(),
                    pending_terminal: None,
                    output_bytes: 0,
                    output_cap: 4096,
                    stop: None,
                    progress: false,
                    queued_at: Instant::now(),
                    _scope: None,
                },
            };
            (lane, ev_rx, term_rx)
        };

        // Join a long prefill victim lane and advance it to the first snapshot boundary.
        let (victim_lane, _victim_ev, _victim_term) = make_lane(SNAPSHOT_BLOCK * 2, 4);
        batch.join(victim_lane, coord.reserve_text(mem).unwrap(), 0);
        batch.tick(|| false, |_| Ok(()));
        assert!(batch.has_spillable_paused_lane(), "victim lane must be at snapshot boundary");

        // Start Phase 1 async suspend on the paused prefill lane.
        let attempt = batch.suspend_paused_for_pressure(
            None,
            Instant::now() + Duration::from_secs(5),
            &mut |_| Ok(()),
        );
        assert_eq!(attempt, SuspendAttempt::PendingAsync);
        entered_rx.recv().expect("background suspend verify entered gate");
        assert!(batch.has_suspending());
        assert!(batch.has_active_hosts());
        assert!(!batch.idle());
        assert!(batch.unload().is_err(), "suspending lane must block model unload");

        // Re-running pressure spill must not trigger a duplicate suspend on the same lane.
        assert_eq!(
            batch.suspend_paused_for_pressure(
                None,
                Instant::now() + Duration::from_secs(5),
                &mut |_| Ok(()),
            ),
            SuspendAttempt::None
        );

        // Join a short active lane while Phase 2 verify is gated and advance it into decode.
        let (decode_lane, _decode_ev, _decode_term) = make_lane(4, 16);
        batch.join(decode_lane, coord.reserve_text(mem).unwrap(), 0);
        batch.tick(|| false, |_| Ok(()));

        // While Phase 2 verify is gated, the active decode lane advances >= 3 ticks without blocking.
        let before_ticks = decode_ticks.load(Ordering::Acquire);
        for _ in 0..3 {
            batch.tick(|| false, |_| Ok(()));
        }
        assert!(
            decode_ticks.load(Ordering::Acquire) - before_ticks >= 3,
            "active decode lane must advance at least 3 ticks during background suspend verify"
        );
        assert_eq!(finish_calls.load(Ordering::Acquire), 0);
        assert!(batch.suspended.is_empty());

        // Release Phase 2 gate and wait for wake signal.
        release_tx.send(()).unwrap();
        wake_rx.recv().expect("wake signal after suspend verify completes");
        assert!(batch.runnable());

        let mut lane_suspended_events = 0usize;
        batch.tick(|| false, |ev| {
            if matches!(ev, BatchEvent::LaneSuspended { .. }) {
                lane_suspended_events += 1;
            }
            Ok(())
        });
        assert_eq!(lane_suspended_events, 1);
        assert_eq!(finish_calls.load(Ordering::Acquire), 1);
        assert_eq!(abort_calls.load(Ordering::Acquire), 0);
        assert!(!batch.has_suspending());
        assert_eq!(batch.suspended.len(), 1);
        assert_eq!(batch.hosts.len(), 1);
        // Only the active decode lane remains leased in external_usage.
        assert_eq!(coord.test_external_usage(), (1, mem.wired, mem.peak));
    }

    #[test]
    fn suspend_failure_or_timeout_keeps_slot_intact_and_preserves_lease() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{
            CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord,
        };
        use vesperforge::text_engine::{
            Facts, PreparedSuspendDevice, QsaPagingPolicy, Readout, SessionOpen,
            SuspendedDeviceState,
        };

        struct FailingVerifyDevice {
            slots: BTreeMap<usize, usize>,
            finish_calls: Arc<AtomicUsize>,
            abort_calls: Arc<AtomicUsize>,
            entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        }

        impl Device for FailingVerifyDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, open.prompt.len());
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let remaining = self.slots.get(&slot).copied().unwrap_or(0);
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: remaining,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                let rem = self.slots.get_mut(&slot).expect("open slot");
                if *rem > SNAPSHOT_BLOCK {
                    *rem -= SNAPSHOT_BLOCK;
                    Ok(None)
                } else {
                    *rem = 0;
                    Ok(Some(1))
                }
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                lanes.iter().map(|_| Ok(2)).collect()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(2) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.slots
                    .get(&slot)
                    .is_some_and(|&rem| rem >= SNAPSHOT_BLOCK && rem % SNAPSHOT_BLOCK == 0)
            }
            fn supports_async_suspend(&self) -> bool { true }
            fn begin_suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                _: Instant,
            ) -> std::result::Result<Option<PreparedSuspendDevice>, TextError> {
                if !self.can_suspend_slot(slot) {
                    return Ok(None);
                }
                let entered_tx = self.entered_tx.lock().unwrap().take();
                let release_rx = self.release_rx.lock().unwrap().take();
                let domain = Domain::new([12; 32], b"async-suspend-fail".to_vec());
                let prompt = vec![1; SNAPSHOT_BLOCK * 2];
                let scope = CacheScope::memory(vesperforge::context_store::MemoryStore::new(
                    1024 * 1024,
                ));
                scope
                    .store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block {
                                end: end as usize,
                                bytes: &[2u8; 64],
                                cells: 0,
                            })
                        }) && sink(SnapshotRecord::Anchor {
                            end: SNAPSHOT_BLOCK,
                            bytes: b"anchor",
                        })
                    })
                    .unwrap();
                let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
                let state = SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: ragged,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Disabled,
                };
                Ok(Some(PreparedSuspendDevice {
                    state,
                    verify: Box::new(move |_cancel| {
                        if let Some(tx) = entered_tx {
                            let _ = tx.send(());
                        }
                        if let Some(rx) = release_rx {
                            let _ = rx.recv();
                        }
                        // Simulate verification failure or timeout.
                        Ok(false)
                    }),
                }))
            }
            fn finish_suspend_slot(&mut self, slot: usize) {
                self.finish_calls.fetch_add(1, Ordering::AcqRel);
                self.close(slot);
            }
            fn abort_suspend_slot(&mut self, _: usize) {
                self.abort_calls.fetch_add(1, Ordering::AcqRel);
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct TwoTokenRun {
            produced: u64,
        }
        impl TextRun for TwoTokenRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> {
                self.produced += 1;
                Ok(TextStep::Decode(Vec::new()))
            }
            fn accept(&mut self, _: u32) -> Result<TextStep> {
                self.produced += 1;
                if self.produced >= 2 {
                    Ok(TextStep::Finished {
                        events: Vec::new(),
                        terminal: SemanticEvent::Completed {
                            output_tokens: self.produced,
                            stop_reason: StopReason::EndTurn,
                            replay_segments: Vec::new(),
                            tip_block_key: None,
                        },
                    })
                } else {
                    Ok(TextStep::Decode(Vec::new()))
                }
            }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let (wake_tx, wake_rx) = std::sync::mpsc::sync_channel(4);
        let finish_calls = Arc::new(AtomicUsize::new(0));
        let abort_calls = Arc::new(AtomicUsize::new(0));

        let mem = Memory { wired: 1024, peak: 1024 };
        let budget = DualGateBudget {
            metal_cap_bytes: 4096,
            policy_cap_bytes: 4096,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let coord = Coordinator::new(budget, Duration::from_secs(1), || 8192)
            .unwrap()
            .with_memory_pressure_sampler(|| 0);

        let mut batch = TextBatch::new(
            Box::new(FailingVerifyDevice {
                slots: BTreeMap::new(),
                finish_calls: Arc::clone(&finish_calls),
                abort_calls: Arc::clone(&abort_calls),
                entered_tx: Mutex::new(Some(entered_tx)),
                release_rx: Mutex::new(Some(release_rx)),
            }),
            Duration::from_secs(30),
        );
        batch.set_suspend_min_tokens(SNAPSHOT_BLOCK as u64);
        batch.set_wake(Arc::new(move || {
            let _ = wake_tx.try_send(());
        }));

        let (ev_tx, _ev_rx) = mpsc::channel(16);
        let (term_tx, mut term_rx) = oneshot::channel();
        let lane = TextLane {
            prepared: PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![1; SNAPSHOT_BLOCK * 2],
                        context: Some(4096),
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
                    limit: 2,
                },
                budget: LaneBudget {
                    base: 1024,
                    per_token: 0,
                    step_tokens: 8,
                    max_tokens: 4096,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                run: Box::new(TwoTokenRun { produced: 0 }),
            },
            reserved: 4096,
            link: Link {
                cancel: CancellationToken::new(),
                events: ev_tx,
                terminal: Some(term_tx),
                bytes: Arc::new(Semaphore::new(4096)),
                max_bytes: 4096,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                output_cap: 4096,
                stop: None,
                progress: false,
                queued_at: Instant::now(),
                _scope: None,
            },
        };

        batch.join(lane, coord.reserve_text(mem).unwrap(), 0);
        batch.tick(|| false, |_| Ok(()));

        let attempt = batch.suspend_paused_for_pressure(
            None,
            Instant::now() + Duration::from_secs(5),
            &mut |_| Ok(()),
        );
        assert_eq!(attempt, SuspendAttempt::PendingAsync);
        entered_rx.recv().expect("verify entered gate");
        assert_eq!(coord.test_external_usage(), (1, mem.wired, mem.peak));

        // Release failing verify and wait for wake.
        release_tx.send(()).unwrap();
        wake_rx.recv().expect("wake after failed verify");
        assert!(batch.runnable());

        let mut lane_suspended_events = 0usize;
        batch.tick(|| false, |ev| {
            if matches!(ev, BatchEvent::LaneSuspended { .. }) {
                lane_suspended_events += 1;
            }
            Ok(())
        });
        assert_eq!(lane_suspended_events, 0);
        assert_eq!(finish_calls.load(Ordering::Acquire), 0);
        assert_eq!(abort_calls.load(Ordering::Acquire), 1);
        assert!(!batch.has_suspending());
        assert!(batch.suspended.is_empty());
        assert_eq!(batch.hosts.len(), 1, "failed verify must keep the slot intact");
        assert_eq!(
            coord.test_external_usage(),
            (1, mem.wired, mem.peak),
            "failed verify must preserve the original lease"
        );

        // The intact lane continues and finishes cleanly with zero lease leak.
        for _ in 0..8 {
            if batch.idle() {
                break;
            }
            batch.tick(|| false, |_| Ok(()));
        }
        assert!(batch.idle());
        assert!(term_rx.try_recv().expect("lane finished").fault.is_none());
        assert_eq!(coord.test_external_usage(), (0, 0, 0));
    }

    #[test]
    fn suspend_cancelled_while_verifying_releases_grant_before_terminal() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use crate::admission::{Action, AdmissionConfig, AdmissionEngine, QueueRequest};
        use crate::registry::{ModelKind, ModelRegistry, ModelSpec, ResidencyMode};
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{
            CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord,
        };
        use vesperforge::text_engine::{
            Facts, PreparedSuspendDevice, QsaPagingPolicy, Readout, SessionOpen,
            SuspendedDeviceState,
        };

        struct CancelWhileVerifyingDevice {
            slots: BTreeMap<usize, usize>,
            finish_calls: Arc<AtomicUsize>,
            abort_calls: Arc<AtomicUsize>,
            saw_cancel: Arc<AtomicBool>,
            entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            exited_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
        }

        impl Device for CancelWhileVerifyingDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, open.prompt.len());
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let remaining = self.slots.get(&slot).copied().unwrap_or(0);
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 4096,
                    prefill_remaining: remaining,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                let rem = self.slots.get_mut(&slot).expect("open slot");
                if *rem > SNAPSHOT_BLOCK {
                    *rem -= SNAPSHOT_BLOCK;
                    Ok(None)
                } else {
                    *rem = 0;
                    Ok(Some(1))
                }
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.slots
                    .get(&slot)
                    .is_some_and(|&rem| rem >= SNAPSHOT_BLOCK && rem % SNAPSHOT_BLOCK == 0)
            }
            fn supports_async_suspend(&self) -> bool { true }
            fn begin_suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                _: Instant,
            ) -> std::result::Result<Option<PreparedSuspendDevice>, TextError> {
                if !self.can_suspend_slot(slot) {
                    return Ok(None);
                }
                let entered_tx = self.entered_tx.lock().unwrap().take();
                let release_rx = self.release_rx.lock().unwrap().take();
                let exited_tx = self.exited_tx.lock().unwrap().take();
                let saw_cancel = Arc::clone(&self.saw_cancel);
                let domain = Domain::new([13; 32], b"async-suspend-cancel".to_vec());
                let prompt = vec![1; SNAPSHOT_BLOCK * 2];
                let scope = CacheScope::memory(vesperforge::context_store::MemoryStore::new(
                    1024 * 1024,
                ));
                scope
                    .store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block {
                                end: end as usize,
                                bytes: &[3u8; 64],
                                cells: 0,
                            })
                        }) && sink(SnapshotRecord::Anchor {
                            end: SNAPSHOT_BLOCK,
                            bytes: b"anchor",
                        })
                    })
                    .unwrap();
                let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
                let state = SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: ragged,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Disabled,
                };
                Ok(Some(PreparedSuspendDevice {
                    state,
                    verify: Box::new(move |cancel| {
                        if let Some(tx) = entered_tx {
                            let _ = tx.send(());
                        }
                        if let Some(rx) = release_rx {
                            let _ = rx.recv();
                        }
                        saw_cancel.store(cancel.load(Ordering::Acquire), Ordering::Release);
                        if let Some(tx) = exited_tx {
                            let _ = tx.send(());
                        }
                        Ok(true)
                    }),
                }))
            }
            fn finish_suspend_slot(&mut self, slot: usize) {
                self.finish_calls.fetch_add(1, Ordering::AcqRel);
                self.close(slot);
            }
            fn abort_suspend_slot(&mut self, _: usize) {
                self.abort_calls.fetch_add(1, Ordering::AcqRel);
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct NoopRun;
        impl TextRun for NoopRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn accept(&mut self, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        let dir = tempfile::tempdir().unwrap();
        let resident_bytes = 2048u64;
        let lane_mem = Memory { wired: 1024, peak: 1024 };
        let cap = resident_bytes + lane_mem.peak;
        let dual = DualGateBudget {
            metal_cap_bytes: cap,
            policy_cap_bytes: cap,
            os_reserve_bytes: 0,
            max_active_lanes: 2,
        };
        let spec = ModelSpec {
            id: "m".into(),
            kind: ModelKind::Text,
            family: "test".into(),
            path: dir.path().to_path_buf(),
            max_position_embeddings: 4096,
            weights_digest: "digest".into(),
            disk_fingerprint: None,
            precision: PrecisionMode::Exact,
            convert_target: String::new(),
            quant_cache_dir: None,
            residency_mode: ResidencyMode::Auto,
            preload: true,
            pinned: false,
            idle_ttl_ms: 60_000,
            switch_aging_ms: 1000,
            queue_wait_timeout_ms: 60_000,
            load_timeout_ms: 60_000,
            min_residency_override_ms: None,
            estimate_available: true,
            full_wired_bytes: resident_bytes,
            full_peak_bytes: resident_bytes,
            min_wired_bytes: resident_bytes,
            min_peak_bytes: resident_bytes,
            load_peak_wired_bytes: resident_bytes,
            load_peak_bytes: resident_bytes,
            l1_reclaimable_bytes: 0,
            lane_base_bytes: lane_mem.wired,
            lane_bytes_per_token: 0,
            lane_reserve_tokens: 0,
            default_for: Vec::new(),
            image_profile: None,
        };
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: dual,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 10_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![spec]).unwrap(),
        )
        .unwrap();
        engine
            .mark_preloaded("m", resident_bytes, resident_bytes, 0, 0, 0)
            .unwrap();
        let (_, admit_acts) = engine
            .enqueue(
                QueueRequest {
                    model_id: "m".into(),
                    lane_memory: lane_mem,
                    payload_bytes: 1,
                    enqueued_at_ms: 1,
                },
                1,
                cap,
            )
            .unwrap();
        let grant = admit_acts
            .into_iter()
            .find_map(|a| match a {
                Action::Admit(g) => Some(g),
                _ => None,
            })
            .expect("initial multi grant");
        assert_eq!(engine.stats().active_lanes, 1);

        let coord = Coordinator::new(dual, Duration::from_secs(1), move || cap)
            .unwrap()
            .with_memory_pressure_sampler(|| 0);

        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let (exited_tx, exited_rx) = std::sync::mpsc::sync_channel(1);
        let finish_calls = Arc::new(AtomicUsize::new(0));
        let abort_calls = Arc::new(AtomicUsize::new(0));
        let saw_cancel = Arc::new(AtomicBool::new(false));

        let mut batch = TextBatch::new(
            Box::new(CancelWhileVerifyingDevice {
                slots: BTreeMap::new(),
                finish_calls: Arc::clone(&finish_calls),
                abort_calls: Arc::clone(&abort_calls),
                saw_cancel: Arc::clone(&saw_cancel),
                entered_tx: Mutex::new(Some(entered_tx)),
                release_rx: Mutex::new(Some(release_rx)),
                exited_tx: Mutex::new(Some(exited_tx)),
            }),
            Duration::from_secs(30),
        );
        batch.set_suspend_min_tokens(SNAPSHOT_BLOCK as u64);

        let cancel = CancellationToken::new();
        let (ev_tx, _ev_rx) = mpsc::channel(16);
        let (term_tx, mut term_rx) = oneshot::channel();
        let lane = TextLane {
            prepared: PreparedText {
                vision_bytes: 0,
                lane: LaneSpec {
                    open: SessionOpen {
                        prompt: vec![1; SNAPSHOT_BLOCK * 2],
                        context: Some(4096),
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
                    limit: 4,
                },
                budget: LaneBudget {
                    base: 1024,
                    per_token: 0,
                    step_tokens: 8,
                    max_tokens: 4096,
                    growth_peak_per_token: 0,
                    deepseek41: None,
                    qsa_paged: None,
                },
                run: Box::new(NoopRun),
            },
            reserved: 4096,
            link: Link {
                cancel: cancel.clone(),
                events: ev_tx,
                terminal: Some(term_tx),
                bytes: Arc::new(Semaphore::new(4096)),
                max_bytes: 4096,
                pending: VecDeque::new(),
                pending_terminal: None,
                output_bytes: 0,
                output_cap: 4096,
                stop: None,
                progress: false,
                queued_at: Instant::now(),
                _scope: None,
            },
        };

        let lease = coord.test_multi_lease(&grant);
        batch.join(lane, lease, 0);
        batch.tick(|| false, |_| Ok(()));

        let attempt = batch.suspend_paused_for_pressure(
            None,
            Instant::now() + Duration::from_secs(5),
            &mut |_| Ok(()),
        );
        assert_eq!(attempt, SuspendAttempt::PendingAsync);
        entered_rx.recv().expect("verify entered gate");
        assert_eq!(coord.test_external_usage(), (0, 0, 0));
        assert_eq!(engine.stats().active_lanes, 1);

        // Cancel the request while Phase 2 verify is still blocked in the background.
        cancel.cancel();
        assert!(batch.cancelled());
        assert!(batch.runnable());

        let mut grant_released = 0usize;
        let mut lane_suspended = 0usize;
        let mut suspended_dropped = 0usize;
        let mut terminal_arrived_before_release = false;
        batch.tick(|| false, |ev| match ev {
            BatchEvent::GrantReleased { grant_id } => {
                grant_released += 1;
                if term_rx.try_recv().is_ok() {
                    terminal_arrived_before_release = true;
                }
                assert_eq!(
                    coord.test_external_usage(),
                    (0, 0, 0),
                    "external_usage must be zeroed before GrantReleased"
                );
                let (el, ew, ep) = coord.test_external_usage();
                engine.set_external_usage(el, ew, ep);
                let _ = engine.release_grant(grant_id, 10, 10, cap);
                Ok(())
            }
            BatchEvent::LaneSuspended { .. } => {
                lane_suspended += 1;
                Ok(())
            }
            BatchEvent::SuspendedDropped { .. } => {
                suspended_dropped += 1;
                Ok(())
            }
            _ => Ok(()),
        });

        assert_eq!(grant_released, 1, "cancelled suspending lane must release its grant synchronously");
        assert!(!terminal_arrived_before_release, "grant must be released before terminal delivery");
        assert_eq!(lane_suspended, 0);
        assert_eq!(suspended_dropped, 0);
        assert_eq!(finish_calls.load(Ordering::Acquire), 0);
        assert_eq!(abort_calls.load(Ordering::Acquire), 1);
        assert_eq!(engine.stats().active_lanes, 0);
        assert_eq!(coord.test_external_usage(), (0, 0, 0));
        assert!(batch.idle());
        assert!(term_rx.try_recv().is_ok(), "terminal must arrive after grant release");

        // Unblock background thread and confirm it observes cancellation cleanly.
        release_tx.send(()).unwrap();
        exited_rx.recv().expect("background verify exited");
        assert!(saw_cancel.load(Ordering::Acquire));
    }

    #[test]
    fn cross_model_async_two_victim_spill_blocks_pingpong_bystander_and_rolls_back_all() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::admission::{Action, AdmissionConfig, AdmissionEngine, QueueRequest};
        use crate::coordinator::{
            ActivePressureSpill, ActiveSpillKind, advance_active_pressure_spill,
        };
        use crate::registry::{ModelKind, ModelRegistry, ModelSpec, ResidencyMode};
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{
            CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord,
        };
        use vesperforge::text_engine::{
            Facts, PreparedSuspendDevice, QsaPagingPolicy, Readout, SessionOpen,
            SuspendedDeviceState,
        };

        struct VictimAsyncDevice {
            slots: BTreeMap<usize, usize>,
            entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            verify_ok: bool,
            tag: u8,
            begin_calls: Arc<AtomicUsize>,
        }

        impl Device for VictimAsyncDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, open.prompt.len());
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let remaining = self.slots.get(&slot).copied().unwrap_or(0);
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: SNAPSHOT_BLOCK * 4,
                    prefill_remaining: remaining,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                let rem = self.slots.get_mut(&slot).expect("open slot");
                if *rem > SNAPSHOT_BLOCK {
                    *rem -= SNAPSHOT_BLOCK;
                    Ok(None)
                } else {
                    *rem = 0;
                    Ok(Some(1))
                }
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.slots.get(&slot).copied() == Some(SNAPSHOT_BLOCK)
            }
            fn supports_async_suspend(&self) -> bool { true }
            fn begin_suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                _: Instant,
            ) -> std::result::Result<Option<PreparedSuspendDevice>, TextError> {
                if !self.can_suspend_slot(slot) {
                    return Ok(None);
                }
                self.begin_calls.fetch_add(1, Ordering::AcqRel);
                let entered_tx = self.entered_tx.lock().unwrap().take();
                let release_rx = self.release_rx.lock().unwrap().take();
                let verify_ok = self.verify_ok;
                let domain = Domain::new([self.tag; 32], format!("victim-{}", self.tag).into_bytes());
                let prompt = vec![1; SNAPSHOT_BLOCK * 2];
                let scope = CacheScope::memory(vesperforge::context_store::MemoryStore::new(
                    1024 * 1024,
                ));
                scope
                    .store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block {
                                end: end as usize,
                                bytes: &[self.tag; 64],
                                cells: 0,
                            })
                        }) && sink(SnapshotRecord::Anchor {
                            end: SNAPSHOT_BLOCK,
                            bytes: b"anchor",
                        })
                    })
                    .unwrap();
                let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
                let state = SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: ragged,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Disabled,
                };
                Ok(Some(PreparedSuspendDevice {
                    state,
                    verify: Box::new(move |_cancel| {
                        if let Some(tx) = entered_tx {
                            let _ = tx.send(());
                        }
                        if let Some(rx) = release_rx {
                            let _ = rx.recv();
                        }
                        Ok(verify_ok)
                    }),
                }))
            }
            fn resume_slot(
                &mut self,
                slot: usize,
                _state: SuspendedDeviceState,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, SNAPSHOT_BLOCK);
                Ok(Opened {
                    cached_tokens: SNAPSHOT_BLOCK,
                    tip: None,
                    ragged: false,
                })
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct NoopRun;
        impl TextRun for NoopRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn accept(&mut self, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        const GIB: u64 = 1 << 30;
        let lane_1g = Memory { wired: GIB, peak: GIB };
        let res_1g = GIB;

        let make_spec = |id: &str, path: &std::path::Path, resident: u64, preload: bool| ModelSpec {
            id: id.into(),
            kind: ModelKind::Text,
            family: "test".into(),
            path: path.to_path_buf(),
            max_position_embeddings: 8192,
            weights_digest: format!("digest-{id}"),
            disk_fingerprint: None,
            precision: PrecisionMode::Exact,
            convert_target: String::new(),
            quant_cache_dir: None,
            residency_mode: ResidencyMode::Auto,
            preload,
            pinned: false,
            idle_ttl_ms: 60_000,
            switch_aging_ms: 1000,
            queue_wait_timeout_ms: 60_000,
            load_timeout_ms: 60_000,
            min_residency_override_ms: None,
            estimate_available: true,
            full_wired_bytes: resident,
            full_peak_bytes: resident,
            min_wired_bytes: resident,
            min_peak_bytes: resident,
            load_peak_wired_bytes: resident,
            load_peak_bytes: resident,
            l1_reclaimable_bytes: 0,
            lane_base_bytes: GIB,
            lane_bytes_per_token: 0,
            lane_reserve_tokens: 0,
            default_for: Vec::new(),
            image_profile: None,
        };

        let make_lane = || {
            let (ev_tx, ev_rx) = mpsc::channel(16);
            let (term_tx, term_rx) = oneshot::channel();
            let lane = TextLane {
                prepared: PreparedText {
                    vision_bytes: 0,
                    lane: LaneSpec {
                        open: SessionOpen {
                            prompt: vec![1; SNAPSHOT_BLOCK * 2],
                            context: Some(SNAPSHOT_BLOCK * 4),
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
                        limit: 4,
                    },
                    budget: LaneBudget {
                        base: GIB,
                        per_token: 0,
                        step_tokens: 8,
                        max_tokens: (SNAPSHOT_BLOCK * 4) as u64,
                        growth_peak_per_token: 0,
                        deepseek41: None,
                        qsa_paged: None,
                    },
                    run: Box::new(NoopRun),
                },
                reserved: (SNAPSHOT_BLOCK * 4) as u64,
                link: Link {
                    cancel: CancellationToken::new(),
                    events: ev_tx,
                    terminal: Some(term_tx),
                    bytes: Arc::new(Semaphore::new(4096)),
                    max_bytes: 4096,
                    pending: VecDeque::new(),
                    pending_terminal: None,
                    output_bytes: 0,
                    output_cap: 4096,
                    stop: None,
                    progress: false,
                    queued_at: Instant::now(),
                    _scope: None,
                },
            };
            (lane, ev_rx, term_rx)
        };

        // Case 1: Satisfied 2-victim cross-model async spill blocks self-resume ping-pong and bystander hijacking.
        {
            let dir = tempfile::tempdir().unwrap();
            let cap = 4 * GIB;
            let avail = 16 * GIB;
            let dual = DualGateBudget {
                metal_cap_bytes: cap,
                policy_cap_bytes: cap,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            };
            let specs = vec![
                make_spec("victim_a", dir.path(), res_1g, true),
                make_spec("victim_b", dir.path(), res_1g, true),
                make_spec("target_c", dir.path(), 2 * GIB, false),
            ];
            let mut engine = AdmissionEngine::new(
                AdmissionConfig {
                    budget: dual,
                    max_queued: 8,
                    max_queue_bytes: 4096,
                    max_stall_ms: 10_000,
                    native_working_set_bytes: None,
                },
                ModelRegistry::new(specs).unwrap(),
            )
            .unwrap();
            engine.mark_preloaded("victim_a", res_1g, res_1g, 0, 0, 0).unwrap();
            engine.mark_preloaded("victim_b", res_1g, res_1g, 0, 0, 0).unwrap();
            let (_, acts_a) = engine
                .enqueue(
                    QueueRequest {
                        model_id: "victim_a".into(),
                        lane_memory: lane_1g,
                        payload_bytes: 1,
                        enqueued_at_ms: 1,
                    },
                    1,
                    avail,
                )
                .unwrap();
            let grant_a = acts_a.into_iter().find_map(|a| match a { Action::Admit(g) => Some(g), _ => None }).unwrap();
            engine.activate_grant(grant_a.grant_id, 1, 1);
            let (_, acts_b) = engine
                .enqueue(
                    QueueRequest {
                        model_id: "victim_b".into(),
                        lane_memory: lane_1g,
                        payload_bytes: 1,
                        enqueued_at_ms: 2,
                    },
                    2,
                    avail,
                )
                .unwrap();
            let grant_b = acts_b.into_iter().find_map(|a| match a { Action::Admit(g) => Some(g), _ => None }).unwrap();
            engine.activate_grant(grant_b.grant_id, 2, 2);
            let (ticket_c, acts_c) = engine
                .enqueue(
                    QueueRequest {
                        model_id: "target_c".into(),
                        lane_memory: lane_1g,
                        payload_bytes: 1,
                        enqueued_at_ms: 10,
                    },
                    10,
                    avail,
                )
                .unwrap();
            assert!(acts_c.is_empty(), "target_c must queue under memory pressure");
            assert_eq!(
                engine.cross_model_pressured_target(80, 50),
                Some(("target_c".to_owned(), ticket_c))
            );

            let coord = Coordinator::new(dual, Duration::from_secs(1), move || avail)
                .unwrap()
                .with_memory_pressure_sampler(|| 0);

            let (a_ent_tx, a_ent_rx) = std::sync::mpsc::sync_channel(1);
            let (a_rel_tx, a_rel_rx) = std::sync::mpsc::sync_channel(1);
            let (a_wake_tx, a_wake_rx) = std::sync::mpsc::sync_channel(4);
            let (b_ent_tx, b_ent_rx) = std::sync::mpsc::sync_channel(1);
            let (b_rel_tx, b_rel_rx) = std::sync::mpsc::sync_channel(1);
            let (b_wake_tx, b_wake_rx) = std::sync::mpsc::sync_channel(4);

            let mut batches: BTreeMap<String, TextBatch> = BTreeMap::new();
            let mut batch_a = TextBatch::new(
                Box::new(VictimAsyncDevice {
                    slots: BTreeMap::new(),
                    entered_tx: Mutex::new(Some(a_ent_tx)),
                    release_rx: Mutex::new(Some(a_rel_rx)),
                    verify_ok: true,
                    tag: 21,
                    begin_calls: Arc::new(AtomicUsize::new(0)),
                }),
                Duration::from_secs(30),
            );
            batch_a.set_suspend_min_tokens(SNAPSHOT_BLOCK as u64);
            batch_a.set_wake(Arc::new(move || { let _ = a_wake_tx.try_send(()); }));
            let (lane_a, _ev_a, _term_a) = make_lane();
            batch_a.join(lane_a, coord.test_multi_lease(&grant_a), 0);
            batch_a.tick(|| false, |_| Ok(()));
            assert!(batch_a.has_spillable_paused_lane(), "victim_a must be spillable");
            batches.insert("victim_a".into(), batch_a);

            let mut batch_b = TextBatch::new(
                Box::new(VictimAsyncDevice {
                    slots: BTreeMap::new(),
                    entered_tx: Mutex::new(Some(b_ent_tx)),
                    release_rx: Mutex::new(Some(b_rel_rx)),
                    verify_ok: true,
                    tag: 22,
                    begin_calls: Arc::new(AtomicUsize::new(0)),
                }),
                Duration::from_secs(30),
            );
            batch_b.set_suspend_min_tokens(SNAPSHOT_BLOCK as u64);
            batch_b.set_wake(Arc::new(move || { let _ = b_wake_tx.try_send(()); }));
            let (lane_b, _ev_b, _term_b) = make_lane();
            batch_b.join(lane_b, coord.test_multi_lease(&grant_b), 0);
            batch_b.tick(|| false, |_| Ok(()));
            assert!(batch_b.has_spillable_paused_lane(), "victim_b must be spillable");
            batches.insert("victim_b".into(), batch_b);

            let mut active_spill = Some(ActivePressureSpill::new(
                ActiveSpillKind::CrossModel {
                    target_id: "target_c".into(),
                    head_ticket_id: ticket_c,
                },
                Instant::now() + Duration::from_secs(5),
            ));

            let mut observed_actions: Vec<Action> = Vec::new();
            let mut step = |active_spill: &mut Option<ActivePressureSpill>,
                            batches: &mut BTreeMap<String, TextBatch>,
                            engine: &mut AdmissionEngine,
                            now_ms: u64| {
                advance_active_pressure_spill(
                    active_spill,
                    engine,
                    batches,
                    now_ms,
                    cap,
                    |batches, vid, skip, deadline, engine| {
                        let Some(batch) = batches.get_mut(vid) else {
                            return (SuspendAttempt::None, None);
                        };
                        let mut sid = None;
                        let attempt = batch.suspend_paused_for_pressure_skipping(
                            skip,
                            deadline,
                            &mut |ev| {
                                if let BatchEvent::LaneSuspended {
                                    grant_id: Some(gid),
                                    suspended_id,
                                    ..
                                } = ev
                                    && engine
                                        .release_grant_for_suspend_deferred(gid, suspended_id, now_ms, now_ms)
                                        .is_some()
                                {
                                    sid = Some(suspended_id);
                                }
                                Ok(())
                            },
                        );
                        (attempt, sid)
                    },
                    |_, acts, _| observed_actions.extend(acts),
                    |_, _, _, _| panic!("satisfied path must not roll back"),
                );
            };

            // Step 1: starts Phase 2 on first victim (victim_a or victim_b).
            step(&mut active_spill, &mut batches, &mut engine, 80);
            let first_victim = active_spill.as_ref().unwrap().inflight_model.clone().unwrap();
            let (first_ent, first_rel, first_wake, second_victim, second_ent, second_rel, second_wake) =
                if first_victim == "victim_a" {
                    (&a_ent_rx, &a_rel_tx, &a_wake_rx, "victim_b", &b_ent_rx, &b_rel_tx, &b_wake_rx)
                } else {
                    (&b_ent_rx, &b_rel_tx, &b_wake_rx, "victim_a", &a_ent_rx, &a_rel_tx, &a_wake_rx)
                };
            first_ent.recv().expect("first victim entered Phase 2");
            first_rel.send(()).unwrap();
            first_wake.recv().expect("first victim woke");

            // Enqueue a bystander request on first_victim BEFORE first_victim completes Phase 3.
            let (bystander_ticket, bystander_acts) = engine
                .enqueue(
                    QueueRequest {
                        model_id: first_victim.clone(),
                        lane_memory: lane_1g,
                        payload_bytes: 1,
                        enqueued_at_ms: 81,
                    },
                    81,
                    cap,
                )
                .unwrap();
            assert!(bystander_acts.is_empty(), "bystander must queue while memory is full");

            // Tick first_victim to finish Phase 3.
            let mut sids = Vec::new();
            batches.get_mut(&first_victim).unwrap().tick(|| false, |ev| {
                if let BatchEvent::LaneSuspended {
                    grant_id: Some(gid),
                    suspended_id,
                    ..
                } = ev
                {
                    engine.release_grant_for_suspend_deferred(gid, suspended_id, 82, 82).unwrap();
                    sids.push(suspended_id);
                }
                Ok(())
            });
            assert_eq!(sids.len(), 1);
            let (sat1, acts1) = active_spill
                .as_mut()
                .unwrap()
                .on_suspended(&first_victim, &sids, &mut engine, 82, cap);
            assert!(!sat1, "one victim is not enough for 3 GiB target_c");
            assert!(
                acts1.iter().all(|a| !matches!(a, Action::Admit(g) if g.ticket_id == bystander_ticket)),
                "bystander on first victim must not hijack headroom during cross-model spill"
            );

            // Advance immediately launches Phase 2 on second_victim.
            step(&mut active_spill, &mut batches, &mut engine, 82);
            assert_eq!(
                active_spill.as_ref().unwrap().inflight_model.as_deref(),
                Some(second_victim)
            );
            second_ent.recv().expect("second victim entered Phase 2");

            // While second_victim is verifying, ticking first_victim must NOT self-resume its suspended lane.
            let mut resume_blocked = false;
            batches.get_mut(&first_victim).unwrap().tick(|| false, |ev| match ev {
                BatchEvent::TryAcquireResume { suspended_id, .. } => {
                    if active_spill
                        .as_ref()
                        .is_some_and(|s| s.blocks_resume(&first_victim, suspended_id))
                    {
                        resume_blocked = true;
                        return Err(Fault::new("memory_pressure", "blocked by active spill"));
                    }
                    panic!("first victim must be blocked from self-resuming during active spill");
                }
                _ => Ok(()),
            });
            assert!(resume_blocked, "first victim self-resume must be blocked during active spill");
            assert_eq!(batches.get(&first_victim).unwrap().suspended.len(), 1);

            // Release second_victim Phase 2 -> target_c is satisfied without bystander hijacking.
            second_rel.send(()).unwrap();
            second_wake.recv().expect("second victim woke");
            let mut sids2 = Vec::new();
            batches.get_mut(second_victim).unwrap().tick(|| false, |ev| {
                if let BatchEvent::LaneSuspended {
                    grant_id: Some(gid),
                    suspended_id,
                    ..
                } = ev
                {
                    engine.release_grant_for_suspend_deferred(gid, suspended_id, 83, 83).unwrap();
                    sids2.push(suspended_id);
                }
                Ok(())
            });
            assert_eq!(sids2.len(), 1);
            let (sat2, acts2) = active_spill
                .as_mut()
                .unwrap()
                .on_suspended(second_victim, &sids2, &mut engine, 83, cap);
            assert!(sat2, "two spilled victims must satisfy target_c");
            assert!(
                acts2.iter().all(|a| !matches!(a, Action::Admit(g) if g.ticket_id == bystander_ticket)),
                "bystander must not hijack target_c"
            );
            active_spill = None;
            assert!(active_spill.is_none());
        }

        // Case 2: Unsatisfied 2-victim cross-model async spill rolls back BOTH victims in reverse order.
        {
            let dir = tempfile::tempdir().unwrap();
            let cap = 4 * GIB;
            let avail = 16 * GIB;
            let dual = DualGateBudget {
                metal_cap_bytes: cap,
                policy_cap_bytes: cap,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            };
            // target_c needs 3 GiB resident load while spilling both victims only frees 2 GiB.
            let specs = vec![
                make_spec("victim_a", dir.path(), res_1g, true),
                make_spec("victim_b", dir.path(), res_1g, true),
                make_spec("target_c", dir.path(), 3 * GIB, false),
            ];
            let mut engine = AdmissionEngine::new(
                AdmissionConfig {
                    budget: dual,
                    max_queued: 8,
                    max_queue_bytes: 4096,
                    max_stall_ms: 10_000,
                    native_working_set_bytes: None,
                },
                ModelRegistry::new(specs).unwrap(),
            )
            .unwrap();
            engine.mark_preloaded("victim_a", res_1g, res_1g, 0, 0, 0).unwrap();
            engine.mark_preloaded("victim_b", res_1g, res_1g, 0, 0, 0).unwrap();
            let (_, acts_a) = engine
                .enqueue(
                    QueueRequest {
                        model_id: "victim_a".into(),
                        lane_memory: lane_1g,
                        payload_bytes: 1,
                        enqueued_at_ms: 1,
                    },
                    1,
                    avail,
                )
                .unwrap();
            let grant_a = acts_a.into_iter().find_map(|a| match a { Action::Admit(g) => Some(g), _ => None }).unwrap();
            engine.activate_grant(grant_a.grant_id, 1, 1);
            let (_, acts_b) = engine
                .enqueue(
                    QueueRequest {
                        model_id: "victim_b".into(),
                        lane_memory: lane_1g,
                        payload_bytes: 1,
                        enqueued_at_ms: 2,
                    },
                    2,
                    avail,
                )
                .unwrap();
            let grant_b = acts_b.into_iter().find_map(|a| match a { Action::Admit(g) => Some(g), _ => None }).unwrap();
            engine.activate_grant(grant_b.grant_id, 2, 2);
            let (ticket_c, acts_c) = engine
                .enqueue(
                    QueueRequest {
                        model_id: "target_c".into(),
                        lane_memory: lane_1g,
                        payload_bytes: 1,
                        enqueued_at_ms: 10,
                    },
                    10,
                    avail,
                )
                .unwrap();
            assert!(acts_c.is_empty());
            assert_eq!(
                engine.cross_model_pressured_target(80, 50),
                Some(("target_c".to_owned(), ticket_c))
            );

            let coord = Coordinator::new(dual, Duration::from_secs(1), move || avail)
                .unwrap()
                .with_memory_pressure_sampler(|| 0);

            let (a_ent_tx, a_ent_rx) = std::sync::mpsc::sync_channel(1);
            let (a_rel_tx, a_rel_rx) = std::sync::mpsc::sync_channel(1);
            let (a_wake_tx, a_wake_rx) = std::sync::mpsc::sync_channel(4);
            let (b_ent_tx, b_ent_rx) = std::sync::mpsc::sync_channel(1);
            let (b_rel_tx, b_rel_rx) = std::sync::mpsc::sync_channel(1);
            let (b_wake_tx, b_wake_rx) = std::sync::mpsc::sync_channel(4);

            let mut batches: BTreeMap<String, TextBatch> = BTreeMap::new();
            let mut _keep_alive = Vec::new();
            for (name, grant, ent_tx, rel_rx, wake_tx, tag) in [
                ("victim_a", grant_a, a_ent_tx, a_rel_rx, a_wake_tx, 31u8),
                ("victim_b", grant_b, b_ent_tx, b_rel_rx, b_wake_tx, 32u8),
            ] {
                let mut batch = TextBatch::new(
                    Box::new(VictimAsyncDevice {
                        slots: BTreeMap::new(),
                        entered_tx: Mutex::new(Some(ent_tx)),
                        release_rx: Mutex::new(Some(rel_rx)),
                        verify_ok: true,
                        tag,
                        begin_calls: Arc::new(AtomicUsize::new(0)),
                    }),
                    Duration::from_secs(30),
                );
                batch.set_suspend_min_tokens(SNAPSHOT_BLOCK as u64);
                batch.set_wake(Arc::new(move || { let _ = wake_tx.try_send(()); }));
                let (lane, ev_rx, term_rx) = make_lane();
                _keep_alive.push((ev_rx, term_rx));
                batch.join(lane, coord.test_multi_lease(&grant), 0);
                batch.tick(|| false, |_| Ok(()));
                assert!(batch.has_spillable_paused_lane());
                batches.insert(name.into(), batch);
            }

            let mut active_spill = Some(ActivePressureSpill::new(
                ActiveSpillKind::CrossModel {
                    target_id: "target_c".into(),
                    head_ticket_id: ticket_c,
                },
                Instant::now() + Duration::from_secs(5),
            ));
            let mut rolled_back: Vec<(String, u64)> = Vec::new();
            let mut spill_order: Vec<(String, u64)> = Vec::new();

            let mut step = |active_spill: &mut Option<ActivePressureSpill>,
                            batches: &mut BTreeMap<String, TextBatch>,
                            engine: &mut AdmissionEngine,
                            now_ms: u64| {
                advance_active_pressure_spill(
                    active_spill,
                    engine,
                    batches,
                    now_ms,
                    cap,
                    |batches, vid, skip, deadline, engine| {
                        let Some(batch) = batches.get_mut(vid) else {
                            return (SuspendAttempt::None, None);
                        };
                        let mut sid = None;
                        let attempt = batch.suspend_paused_for_pressure_skipping(
                            skip,
                            deadline,
                            &mut |ev| {
                                if let BatchEvent::LaneSuspended {
                                    grant_id: Some(gid),
                                    suspended_id,
                                    ..
                                } = ev
                                    && engine
                                        .release_grant_for_suspend_deferred(gid, suspended_id, now_ms, now_ms)
                                        .is_some()
                                {
                                    sid = Some(suspended_id);
                                }
                                Ok(())
                            },
                        );
                        (attempt, sid)
                    },
                    |_, _, _| {},
                    |batches, vid, sid, engine| {
                        rolled_back.push((vid.to_owned(), sid));
                        let batch = batches.get_mut(vid).unwrap();
                        batch.poll_suspended_ids_now(&[sid], &mut |ev| match ev {
                            BatchEvent::TryAcquireResume {
                                suspended_id,
                                memory,
                                out,
                            } => {
                                let grant = engine
                                    .try_admit_resume_bypassing_pressure(
                                        vid,
                                        suspended_id,
                                        memory,
                                        now_ms,
                                        now_ms,
                                        cap,
                                    )
                                    .expect("rollback resume must succeed");
                                *out = Some(coord.test_multi_resume_lease(&grant));
                                Ok(())
                            }
                            _ => Ok(()),
                        });
                    },
                );
            };

            // Spill first victim, then second victim.
            for (round, now_ms) in [(0usize, 80u64), (1, 82)] {
                step(&mut active_spill, &mut batches, &mut engine, now_ms);
                let vid = active_spill.as_ref().unwrap().inflight_model.clone().unwrap();
                let (ent, rel, wake) = if vid == "victim_a" {
                    (&a_ent_rx, &a_rel_tx, &a_wake_rx)
                } else {
                    (&b_ent_rx, &b_rel_tx, &b_wake_rx)
                };
                ent.recv().expect("victim entered Phase 2");
                rel.send(()).unwrap();
                wake.recv().expect("victim woke");
                let mut sids = Vec::new();
                batches.get_mut(&vid).unwrap().tick(|| false, |ev| {
                    if let BatchEvent::LaneSuspended {
                        grant_id: Some(gid),
                        suspended_id,
                        ..
                    } = ev
                    {
                        engine
                            .release_grant_for_suspend_deferred(gid, suspended_id, now_ms + 1, now_ms + 1)
                            .unwrap();
                        sids.push(suspended_id);
                    }
                    Ok(())
                });
                assert_eq!(sids.len(), 1);
                spill_order.push((vid.clone(), sids[0]));
                let (sat, _) = active_spill
                    .as_mut()
                    .unwrap()
                    .on_suspended(&vid, &sids, &mut engine, now_ms + 1, cap);
                assert!(!sat, "round {round}: target_c cannot be satisfied");
            }

            // Next advance sees no remaining victims and rolls back BOTH in exact reverse order.
            step(&mut active_spill, &mut batches, &mut engine, 85);
            assert!(active_spill.is_none());
            let expected_rev: Vec<(String, u64)> = spill_order.into_iter().rev().collect();
            assert_eq!(
                rolled_back, expected_rev,
                "unsatisfied multi-victim spill must roll back every spilled victim in reverse order"
            );
            assert!(batches.get("victim_a").unwrap().suspended.is_empty());
            assert!(batches.get("victim_b").unwrap().suspended.is_empty());
            assert_eq!(batches.get("victim_a").unwrap().hosts.len(), 1);
            assert_eq!(batches.get("victim_b").unwrap().hosts.len(), 1);
            assert!(
                engine.cross_model_pressured_target(86, 0).is_none(),
                "unsatisfied cross-model spill must suppress immediate repeat spill"
            );
        }
    }

    #[test]
    fn async_suspend_verify_failure_skips_boundary_without_busy_loop_and_rolls_back_prior_victim() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use crate::admission::{Action, AdmissionConfig, AdmissionEngine, QueueRequest};
        use crate::coordinator::{
            ActivePressureSpill, ActiveSpillKind, advance_active_pressure_spill,
        };
        use crate::registry::{ModelKind, ModelRegistry, ModelSpec, ResidencyMode};
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{
            CohortPrefill, CopyStep, DFlash2Step, MtpStep, SNAPSHOT_BLOCK, SnapshotRecord,
        };
        use vesperforge::text_engine::{
            Facts, PreparedSuspendDevice, QsaPagingPolicy, Readout, SessionOpen,
            SuspendedDeviceState,
        };

        struct BoundaryDevice {
            slots: BTreeMap<usize, usize>,
            entered_tx: Mutex<Option<std::sync::mpsc::SyncSender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            verify_ok: bool,
            tag: u8,
            begin_calls: Arc<AtomicUsize>,
            allow_advance: Arc<std::sync::atomic::AtomicBool>,
        }

        impl Device for BoundaryDevice {
            fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, open.prompt.len());
                Ok(Opened::default())
            }
            fn close(&mut self, slot: usize) {
                self.slots.remove(&slot);
            }
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> { Ok(()) }
            fn facts(&self, slot: usize) -> Facts {
                let remaining = self.slots.get(&slot).copied().unwrap_or(0);
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: SNAPSHOT_BLOCK * 4,
                    prefill_remaining: remaining,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, slot: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                if !self.allow_advance.load(Ordering::Acquire) {
                    return Ok(None);
                }
                let rem = self.slots.get_mut(&slot).expect("open slot");
                if *rem > SNAPSHOT_BLOCK {
                    *rem -= SNAPSHOT_BLOCK;
                    Ok(None)
                } else {
                    *rem = 0;
                    Ok(Some(1))
                }
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(&mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<MtpStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn dflash2_verify_constrained(&mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint) -> std::result::Result<DFlash2Step, TextError> {
                Err(TextError::from("unused"))
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                Err(TextError::from("unused"))
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                self.slots
                    .get(&slot)
                    .is_some_and(|&rem| rem >= SNAPSHOT_BLOCK && rem % SNAPSHOT_BLOCK == 0)
            }
            fn supports_async_suspend(&self) -> bool { true }
            fn begin_suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                _: Instant,
            ) -> std::result::Result<Option<PreparedSuspendDevice>, TextError> {
                if !self.can_suspend_slot(slot) {
                    return Ok(None);
                }
                self.begin_calls.fetch_add(1, Ordering::AcqRel);
                let entered_tx = self.entered_tx.lock().unwrap().take();
                let release_rx = self.release_rx.lock().unwrap().take();
                let verify_ok = self.verify_ok;
                let domain = Domain::new([self.tag; 32], format!("boundary-{}", self.tag).into_bytes());
                let prompt = vec![1; SNAPSHOT_BLOCK * 3];
                let scope = CacheScope::memory(vesperforge::context_store::MemoryStore::new(
                    1024 * 1024,
                ));
                scope
                    .store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
                        ends.iter().all(|&end| {
                            sink(SnapshotRecord::Block {
                                end: end as usize,
                                bytes: &[self.tag; 64],
                                cells: 0,
                            })
                        }) && sink(SnapshotRecord::Anchor {
                            end: SNAPSHOT_BLOCK,
                            bytes: b"anchor",
                        })
                    })
                    .unwrap();
                let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
                let state = SuspendedDeviceState {
                    plan,
                    prompt,
                    mode: PrecisionMode::Exact,
                    scheduled_plan: Plan::EXACT,
                    stop_ids: Vec::new(),
                    mtp: false,
                    dflash2: false,
                    scope,
                    canonical: domain.clone(),
                    ragged_domain: domain,
                    anchor_at: Some(SNAPSHOT_BLOCK),
                    from_ragged: ragged,
                    live_qsa_paging_disabled: false,
                    qsa_paging: QsaPagingPolicy::Disabled,
                };
                Ok(Some(PreparedSuspendDevice {
                    state,
                    verify: Box::new(move |_cancel| {
                        if let Some(tx) = entered_tx {
                            let _ = tx.send(());
                        }
                        if let Some(rx) = release_rx {
                            let _ = rx.recv();
                        }
                        Ok(verify_ok)
                    }),
                }))
            }
            fn resume_slot(
                &mut self,
                slot: usize,
                _state: SuspendedDeviceState,
                _: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                self.slots.insert(slot, SNAPSHOT_BLOCK * 2);
                Ok(Opened {
                    cached_tokens: SNAPSHOT_BLOCK,
                    tip: None,
                    ragged: false,
                })
            }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        struct NoopRun;
        impl TextRun for NoopRun {
            fn start(&mut self, _: Opened, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn accept(&mut self, _: u32) -> Result<TextStep> { Ok(TextStep::Decode(Vec::new())) }
            fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> { Err(fault) }
            fn interrupt(&mut self) -> SemanticEvent { failed(&Fault::new("cancelled", "interrupted")) }
        }

        const GIB: u64 = 1 << 30;
        let lane_1g = Memory { wired: GIB, peak: GIB };
        let res_1g = GIB;
        let cap = 4 * GIB;
        let dual = DualGateBudget {
            metal_cap_bytes: cap,
            policy_cap_bytes: cap,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let dir = tempfile::tempdir().unwrap();
        let make_spec = |id: &str, resident: u64, preload: bool| ModelSpec {
            id: id.into(),
            kind: ModelKind::Text,
            family: "test".into(),
            path: dir.path().to_path_buf(),
            max_position_embeddings: 16384,
            weights_digest: format!("digest-{id}"),
            disk_fingerprint: None,
            precision: PrecisionMode::Exact,
            convert_target: String::new(),
            quant_cache_dir: None,
            residency_mode: ResidencyMode::Auto,
            preload,
            pinned: false,
            idle_ttl_ms: 60_000,
            switch_aging_ms: 1000,
            queue_wait_timeout_ms: 60_000,
            load_timeout_ms: 60_000,
            min_residency_override_ms: None,
            estimate_available: true,
            full_wired_bytes: resident,
            full_peak_bytes: resident,
            min_wired_bytes: resident,
            min_peak_bytes: resident,
            load_peak_wired_bytes: resident,
            load_peak_bytes: resident,
            l1_reclaimable_bytes: 0,
            lane_base_bytes: GIB,
            lane_bytes_per_token: 0,
            lane_reserve_tokens: 0,
            default_for: Vec::new(),
            image_profile: None,
        };

        let specs = vec![
            make_spec("victim_ok", res_1g, true),
            make_spec("victim_fail", res_1g, true),
            make_spec("target_c", 2 * GIB, false),
        ];
        let avail = 16 * GIB;
        let mut engine = AdmissionEngine::new(
            AdmissionConfig {
                budget: dual,
                max_queued: 8,
                max_queue_bytes: 4096,
                max_stall_ms: 10_000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(specs).unwrap(),
        )
        .unwrap();
        engine.mark_preloaded("victim_ok", res_1g, res_1g, 0, 0, 0).unwrap();
        engine.mark_preloaded("victim_fail", res_1g, res_1g, 0, 0, 0).unwrap();
        let (_, acts_ok) = engine
            .enqueue(
                QueueRequest {
                    model_id: "victim_ok".into(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 1,
                },
                1,
                avail,
            )
            .unwrap();
        let grant_ok = acts_ok.into_iter().find_map(|a| match a { Action::Admit(g) => Some(g), _ => None }).unwrap();
        engine.activate_grant(grant_ok.grant_id, 1, 1);
        let (_, acts_fail) = engine
            .enqueue(
                QueueRequest {
                    model_id: "victim_fail".into(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 2,
                },
                2,
                avail,
            )
            .unwrap();
        let grant_fail = acts_fail.into_iter().find_map(|a| match a { Action::Admit(g) => Some(g), _ => None }).unwrap();
        engine.activate_grant(grant_fail.grant_id, 2, 2);
        let (ticket_c, acts_c) = engine
            .enqueue(
                QueueRequest {
                    model_id: "target_c".into(),
                    lane_memory: lane_1g,
                    payload_bytes: 1,
                    enqueued_at_ms: 10,
                },
                10,
                avail,
            )
            .unwrap();
        assert!(acts_c.is_empty());
        assert_eq!(
            engine.cross_model_pressured_target(80, 50),
            Some(("target_c".to_owned(), ticket_c))
        );

        let coord = Coordinator::new(dual, Duration::from_secs(1), move || cap)
            .unwrap()
            .with_memory_pressure_sampler(|| 0);

        let (ok_ent_tx, ok_ent_rx) = std::sync::mpsc::sync_channel(1);
        let (ok_rel_tx, ok_rel_rx) = std::sync::mpsc::sync_channel(1);
        let (ok_wake_tx, ok_wake_rx) = std::sync::mpsc::sync_channel(4);
        let (fail_ent_tx, fail_ent_rx) = std::sync::mpsc::sync_channel(1);
        let (fail_rel_tx, fail_rel_rx) = std::sync::mpsc::sync_channel(1);
        let (fail_wake_tx, fail_wake_rx) = std::sync::mpsc::sync_channel(4);
        let fail_begin_calls = Arc::new(AtomicUsize::new(0));

        let make_lane = || {
            let (ev_tx, ev_rx) = mpsc::channel(16);
            let (term_tx, term_rx) = oneshot::channel();
            let lane = TextLane {
                prepared: PreparedText {
                    vision_bytes: 0,
                    lane: LaneSpec {
                        open: SessionOpen {
                            prompt: vec![1; SNAPSHOT_BLOCK * 3],
                            context: Some(SNAPSHOT_BLOCK * 4),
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
                        limit: 4,
                    },
                    budget: LaneBudget {
                        base: GIB,
                        per_token: 0,
                        step_tokens: 8,
                        max_tokens: (SNAPSHOT_BLOCK * 4) as u64,
                        growth_peak_per_token: 0,
                        deepseek41: None,
                        qsa_paged: None,
                    },
                    run: Box::new(NoopRun),
                },
                reserved: (SNAPSHOT_BLOCK * 4) as u64,
                link: Link {
                    cancel: CancellationToken::new(),
                    events: ev_tx,
                    terminal: Some(term_tx),
                    bytes: Arc::new(Semaphore::new(4096)),
                    max_bytes: 4096,
                    pending: VecDeque::new(),
                    pending_terminal: None,
                    output_bytes: 0,
                    output_cap: 4096,
                    stop: None,
                    progress: false,
                    queued_at: Instant::now(),
                    _scope: None,
                },
            };
            (lane, ev_rx, term_rx)
        };

        let mut batches: BTreeMap<String, TextBatch> = BTreeMap::new();
        let ok_advance = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let mut batch_ok = TextBatch::new(
            Box::new(BoundaryDevice {
                slots: BTreeMap::new(),
                entered_tx: Mutex::new(Some(ok_ent_tx)),
                release_rx: Mutex::new(Some(ok_rel_rx)),
                verify_ok: true,
                tag: 41,
                begin_calls: Arc::new(AtomicUsize::new(0)),
                allow_advance: Arc::clone(&ok_advance),
            }),
            Duration::from_secs(30),
        );
        batch_ok.set_suspend_min_tokens(SNAPSHOT_BLOCK as u64);
        batch_ok.set_wake(Arc::new(move || { let _ = ok_wake_tx.try_send(()); }));
        let (lane_ok, _ev_ok, _term_ok) = make_lane();
        batch_ok.join(lane_ok, coord.test_multi_lease(&grant_ok), 0);
        batch_ok.tick(|| false, |_| Ok(()));
        ok_advance.store(false, Ordering::Release);
        batches.insert("victim_ok".into(), batch_ok);

        let fail_advance = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let mut batch_fail = TextBatch::new(
            Box::new(BoundaryDevice {
                slots: BTreeMap::new(),
                entered_tx: Mutex::new(Some(fail_ent_tx)),
                release_rx: Mutex::new(Some(fail_rel_rx)),
                verify_ok: false,
                tag: 42,
                begin_calls: Arc::clone(&fail_begin_calls),
                allow_advance: Arc::clone(&fail_advance),
            }),
            Duration::from_secs(30),
        );
        batch_fail.set_suspend_min_tokens(SNAPSHOT_BLOCK as u64);
        batch_fail.set_wake(Arc::new(move || { let _ = fail_wake_tx.try_send(()); }));
        let (lane_fail, _ev_fail, _term_fail) = make_lane();
        batch_fail.join(lane_fail, coord.test_multi_lease(&grant_fail), 0);
        batch_fail.tick(|| false, |_| Ok(()));
        fail_advance.store(false, Ordering::Release);
        batches.insert("victim_fail".into(), batch_fail);

        let mut active_spill = Some(ActivePressureSpill::new(
            ActiveSpillKind::CrossModel {
                target_id: "target_c".into(),
                head_ticket_id: ticket_c,
            },
            Instant::now() + Duration::from_secs(5),
        ));
        let mut rolled_back: Vec<(String, u64)> = Vec::new();

        let mut step = |active_spill: &mut Option<ActivePressureSpill>,
                        batches: &mut BTreeMap<String, TextBatch>,
                        engine: &mut AdmissionEngine,
                        now_ms: u64| {
            advance_active_pressure_spill(
                active_spill,
                engine,
                batches,
                now_ms,
                cap,
                |batches, vid, skip, deadline, engine| {
                    let Some(batch) = batches.get_mut(vid) else {
                        return (SuspendAttempt::None, None);
                    };
                    let mut sid = None;
                    let attempt = batch.suspend_paused_for_pressure_skipping(
                        skip,
                        deadline,
                        &mut |ev| {
                            if let BatchEvent::LaneSuspended {
                                grant_id: Some(gid),
                                suspended_id,
                                ..
                            } = ev
                                && engine
                                    .release_grant_for_suspend_deferred(gid, suspended_id, now_ms, now_ms)
                                    .is_some()
                            {
                                sid = Some(suspended_id);
                            }
                            Ok(())
                        },
                    );
                    (attempt, sid)
                },
                |_, _, _| {},
                |batches, vid, sid, engine| {
                    rolled_back.push((vid.to_owned(), sid));
                    let batch = batches.get_mut(vid).unwrap();
                    batch.poll_suspended_ids_now(&[sid], &mut |ev| match ev {
                        BatchEvent::TryAcquireResume {
                            suspended_id,
                            memory,
                            out,
                        } => {
                            let grant = engine
                                .try_admit_resume_bypassing_pressure(
                                    vid,
                                    suspended_id,
                                    memory,
                                    now_ms,
                                    now_ms,
                                    cap,
                                )
                                .expect("rollback resume must succeed");
                            *out = Some(coord.test_multi_resume_lease(&grant));
                            Ok(())
                        }
                        _ => Ok(()),
                    });
                },
            );
        };

        // Run both victims regardless of victim ordering: victim_ok succeeds, victim_fail returns Ok(false).
        let mut ok_sid = None;
        let mut fail_aborted_count = 0usize;
        for now_ms in [80u64, 82] {
            step(&mut active_spill, &mut batches, &mut engine, now_ms);
            let Some(vid) = active_spill.as_ref().and_then(|s| s.inflight_model.clone()) else {
                break;
            };
            if vid == "victim_ok" {
                ok_ent_rx.recv().expect("victim_ok entered Phase 2");
                ok_rel_tx.send(()).unwrap();
                ok_wake_rx.recv().expect("victim_ok woke");
                let mut sids = Vec::new();
                batches.get_mut("victim_ok").unwrap().tick(|| false, |ev| {
                    if let BatchEvent::LaneSuspended {
                        grant_id: Some(gid),
                        suspended_id,
                        ..
                    } = ev
                    {
                        engine
                            .release_grant_for_suspend_deferred(gid, suspended_id, now_ms + 1, now_ms + 1)
                            .unwrap();
                        sids.push(suspended_id);
                    }
                    Ok(())
                });
                assert_eq!(sids.len(), 1);
                ok_sid = Some(sids[0]);
                let (sat, _) = active_spill
                    .as_mut()
                    .unwrap()
                    .on_suspended("victim_ok", &sids, &mut engine, now_ms + 1, cap);
                assert!(!sat);
            } else {
                fail_ent_rx.recv().expect("victim_fail entered Phase 2");
                fail_rel_tx.send(()).unwrap();
                fail_wake_rx.recv().expect("victim_fail woke");
                let mut aborted = Vec::new();
                batches.get_mut("victim_fail").unwrap().tick(|| false, |ev| {
                    if let BatchEvent::LaneSuspendAborted { lane_id } = ev {
                        aborted.push(lane_id);
                    }
                    Ok(())
                });
                assert_eq!(aborted.len(), 1);
                fail_aborted_count += 1;
                active_spill
                    .as_mut()
                    .unwrap()
                    .record_aborted("victim_fail", &aborted);
            }
        }
        assert_eq!(fail_aborted_count, 1);

        // Final advance exhausts candidates and rolls back the prior spilled victim_ok.
        step(&mut active_spill, &mut batches, &mut engine, 85);
        assert!(active_spill.is_none());
        if let Some(sid) = ok_sid {
            assert_eq!(
                rolled_back,
                vec![("victim_ok".to_owned(), sid)],
                "prior spilled victim must be rolled back after second victim fails verification"
            );
        }
        assert!(batches.get("victim_ok").unwrap().suspended.is_empty());
        assert_eq!(batches.get("victim_ok").unwrap().hosts.len(), 1);
        assert_eq!(batches.get("victim_fail").unwrap().hosts.len(), 1);

        // At the same prefilled boundary, victim_fail must NOT be re-exported (zero busy-loop storm).
        assert_eq!(fail_begin_calls.load(Ordering::Acquire), 1);
        assert!(!batches.get("victim_fail").unwrap().has_spillable_paused_lane());
        assert_eq!(
            batches.get_mut("victim_fail").unwrap().suspend_paused_for_pressure(
                None,
                Instant::now() + Duration::from_secs(5),
                &mut |_| Ok(()),
            ),
            SuspendAttempt::None
        );
        assert_eq!(fail_begin_calls.load(Ordering::Acquire), 1);

        // Once victim_fail advances prefill to the next boundary, it becomes spillable again.
        fail_advance.store(true, Ordering::Release);
        batches.get_mut("victim_fail").unwrap().tick(|| false, |_| Ok(()));
        assert!(
            batches.get("victim_fail").unwrap().has_spillable_paused_lane(),
            "advancing to a new snapshot boundary must re-enable spill eligibility"
        );
    }
}

#[cfg(test)]
#[path = "text_api_progress_tests.rs"]
mod progress_tests;
