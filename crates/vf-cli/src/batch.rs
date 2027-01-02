use std::{
    cell::OnceCell,
    collections::{HashSet, VecDeque},
    ffi::OsStr,
    fs::File,
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use serde::Deserialize;
use serde_json::{Value, json};
use vesperforge::{
    bench_memory::Memory,
    chat::{Chat, CliResult},
    dialect::{self, Codec, ControlIds, Dialect, DialectKind, HistoryItem, RenderOptions},
    gguf, glm_wired,
    grammar::{self, Constraint, Grammar, GrammarSpec, Vocabulary},
    load_policy::{self, Checkpoint, EnvKnobs, Entry, LoadPolicyInput},
    precision::{self, Plan, PrecisionMode, VfHealth},
    protocol::{EventCreditBudget, OutputContract, SamplingSpec, SemanticEvent, StopReason},
    reclaim_telemetry::{self, Stage},
    scheduler::{self, Rotation},
    session_cache::CacheScope,
    sentinel::{self, Action, ContractSpec, LaneFacts, Sentinel, SentinelMode, Trigger, VisibleStream},
    sampling::StopRules,
    stream_parser::{EventEmitter, ParseOutcome, ParserConfig, Step, StreamParser, ThinkParser},
    text::{
        DFlash2Stats, DFlash2Step, HistoryCopyStats, MTP_VERIFY_ROWS, MtpStep, SavepointId, TextError, TextModel,
        TextSession,
    },
    text_engine::{self, Capture, Retired},
};

use crate::private_pipe;

pub struct Options {
    pub model: Option<PathBuf>,
    pub requests: PathBuf,
    pub streams: usize,
    pub max_tokens: usize,
    pub context_length: Option<usize>,
    pub quiet: bool,
    pub wired_gib: Option<u64>,
    pub mtp: bool,
    pub no_mtp: bool,
    pub mtp_file: Option<PathBuf>,
    pub draft_model: Option<PathBuf>,
    pub draft_quant: Option<vesperforge::dflash2::DraftQuant>,
    pub stream: bool,
    pub precision: PrecisionMode,
    pub sentinel: SentinelMode,
    pub convert: crate::quant_convert::Options,
    pub quant_cache_from_cli: bool,
    pub context_cache: Option<PathBuf>,
    pub context_cache_max_gib: Option<u64>,
}

/// An optional observer for the fixed model probe. Normal batches use the unit observer.
pub(crate) trait Observer {
    const PROVIDES_INPUT: bool = false;
    fn input(
        &mut self,
        _max_context: Option<usize>,
        _render: impl FnMut(&str) -> CliResult<Vec<u32>>,
    ) -> CliResult<Option<(Vec<String>, usize)>> { Ok(None) }
    fn wired_candidate(&mut self, _source: &'static str, _candidates_gib: &[u64]) {}
    fn wired_admission(&mut self, _admission: glm_wired::Admission) {}
    fn wired_rejected(&mut self, _reason: &'static str) {}
    fn wired_applied(&mut self, _receipt: Option<glm_wired::Receipt>) {}
    fn load_start(&mut self) {}
    fn loaded(&mut self, _model: &TextModel, _load: load_policy::ModelLoad, _flash_mtp: bool) {}
    fn admit(&mut self, _id: &str, _plan: Plan) {}
    fn finish(&mut self, _plan: Plan, _session: &TextSession<'_>) {}
    fn row(&mut self, _row: &Value) {}
}
impl Observer for () {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(skip)]
    line_no: usize,
    id: String,
    prompt: Option<String>,
    prompt_ids: Option<Vec<u32>>,
    system: Option<String>,
    #[serde(default)]
    thinking: bool,
    max_tokens: Option<usize>,
    #[serde(default)]
    ignore_eos: bool,
    /// Include the generated token IDs in the completed request row.
    #[serde(default)]
    return_token_ids: bool,
    /// Optional per-request precision. The CLI `--precision` applies when absent.
    #[serde(default)]
    precision: Option<PrecisionMode>,
    /// Optional output contract (`"json"` or `{"json_schema": {...}}`) checked at EOS.
    #[serde(default)]
    contract: Option<ContractSpec>,
    /// Stream semantic events (`{"type":"event",...}` rows) as tokens commit. The
    /// `VESPERFORGE_BATCH_STREAM=1` environment turns it on for every request.
    #[serde(default)]
    stream: bool,
    /// Stateless position-keyed sampling. Greedy when absent or at temperature 0.
    #[serde(default)]
    sampling: Option<SamplingInput>,
    /// Constrained decoding: `{"type":"json_object"}` or
    /// `{"type":"json_schema","name":...,"canonical_schema_json":...}`.
    #[serde(default)]
    output: Option<OutputContract>,
    /// Function tools (Responses or Chat form), rendered through the checkpoint's dialect.
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    /// Constrain generation to the tools' wire format and argument schemas.
    #[serde(default)]
    strict_tools: bool,
    /// Keep this request out of the `timed_*` summary fields.
    #[serde(default)]
    warmup: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SamplingInput {
    #[serde(default)]
    temperature: f32,
    #[serde(default = "full_top_p")]
    top_p: f32,
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    presence_penalty: f32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop_token_ids: Vec<u32>,
}

fn full_top_p() -> f32 {
    1.0
}

impl Request {
    fn validation_error(&self, seen: Option<&HashSet<String>>) -> Option<String> {
        if self.id.trim().is_empty() {
            return Some("request id must not be empty".into());
        }
        if let Some(seen) = seen
            && seen.contains(&self.id)
        {
            return Some(format!("duplicate request id '{}'", self.id));
        }
        match (&self.prompt, &self.prompt_ids) {
            (Some(text), None) => {
                if text.trim().is_empty() {
                    return Some("prompt must not be empty".into());
                }
            }
            (None, Some(ids)) => {
                if ids.is_empty() {
                    return Some("prompt_ids must not be empty".into());
                }
                if self.system.is_some() || self.thinking || !self.tools.is_empty() {
                    return Some("prompt_ids cannot be combined with system, thinking, or tools".into());
                }
            }
            _ => return Some("specify exactly one of prompt or prompt_ids".into()),
        }
        if let Some(s) = &self.sampling
            && !(s.temperature.is_finite()
                && s.temperature >= 0.0
                && s.top_p.is_finite()
                && (0.0..=1.0).contains(&s.top_p)
                && s.presence_penalty.is_finite()
                && (-2.0..=2.0).contains(&s.presence_penalty))
        {
            return Some(
                "sampling requires finite temperature >= 0, top_p in [0, 1], and presence_penalty in [-2, 2]".into(),
            );
        }
        if self.max_tokens == Some(0) {
            return Some("max_tokens must be positive".into());
        }
        if self.strict_tools && self.tools.is_empty() {
            return Some("strict_tools requires non-empty tools".into());
        }
        None
    }

    fn valid(&self) -> bool {
        self.validation_error(None).is_none()
    }
}

enum Arrival {
    Line(usize, io::Result<String>),
    Pending,
    End,
}

enum InputSource {
    File(io::Lines<BufReader<File>>),
    Pipe(Receiver<io::Result<String>>),
    Memory(std::vec::IntoIter<String>),
}

struct Input {
    prefetched: VecDeque<(usize, String)>,
    line_no: usize,
    source: InputSource,
}

impl Input {
    fn memory(lines: Vec<String>) -> Self {
        Self {
            prefetched: VecDeque::new(),
            line_no: 0,
            source: InputSource::Memory(lines.into_iter()),
        }
    }

    fn open(path: &Path, depth: usize) -> io::Result<Self> {
        if path == Path::new("-") {
            return Ok(Self::pipe(depth, || io::stdin().lock()));
        }
        let file = File::open(path)?;
        if file.metadata()?.is_file() {
            Ok(Self {
                prefetched: VecDeque::new(),
                line_no: 0,
                source: InputSource::File(BufReader::new(file).lines()),
            })
        } else {
            Ok(Self::pipe(depth, move || BufReader::new(file)))
        }
    }

    fn pipe<R: BufRead>(depth: usize, reader: impl FnOnce() -> R + Send + 'static) -> Self {
        let (send, receive) = mpsc::sync_channel(depth);
        thread::spawn(move || {
            for line in reader().lines() {
                let failed = line.is_err();
                if send.send(line).is_err() || failed {
                    break;
                }
            }
        });
        Self {
            prefetched: VecDeque::new(),
            line_no: 0,
            source: InputSource::Pipe(receive),
        }
    }

    fn next(&mut self, can_wait: bool) -> Arrival {
        if let Some((line_no, line)) = self.prefetched.pop_front() {
            return Arrival::Line(line_no, Ok(line));
        }
        let item = match &mut self.source {
            InputSource::File(lines) => lines.next(),
            InputSource::Memory(lines) => lines.next().map(Ok),
            InputSource::Pipe(lines) if can_wait => lines.recv().ok(),
            InputSource::Pipe(lines) => match lines.try_recv() {
                Ok(line) => Some(line),
                Err(TryRecvError::Empty) => return Arrival::Pending,
                Err(TryRecvError::Disconnected) => None,
            },
        };
        match item {
            Some(res) => {
                self.line_no += 1;
                Arrival::Line(self.line_no, res)
            }
            None => Arrival::End,
        }
    }

    /// Prefetch from a streaming pipe until the first valid request is seen (keeping all
    /// non-empty lines queued in order) so YaRN/context sizing matches seekable request files.
    fn prefetch_first_context(
        &mut self,
        default_limit: usize,
        render_tokens: impl Fn(&Request) -> Option<usize>,
    ) -> io::Result<usize> {
        let mut buffered = Vec::new();
        let mut horizon = 0;
        loop {
            match self.next(true) {
                Arrival::Line(line_no, line) => {
                    let line = line?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    buffered.push((line_no, line));
                    let raw = &buffered.last().expect("just pushed").1;
                    if let Ok(request) = serde_json::from_str::<Request>(raw)
                        && request.valid()
                    {
                        let tokens = match &request.prompt_ids {
                            Some(ids) => Some(ids.len()),
                            None => render_tokens(&request),
                        };
                        if let Some(tokens) = tokens {
                            let limit = request.max_tokens.unwrap_or(default_limit);
                            horizon = batch_context(tokens, limit)
                                .ok_or_else(|| io::Error::other("Batch request context length is out of range"))?;
                            break;
                        }
                    }
                }
                Arrival::Pending | Arrival::End => break,
            }
        }
        for item in buffered.into_iter().rev() {
            self.prefetched.push_front(item);
        }
        Ok(horizon)
    }
}

fn batch_context(input: usize, limit: usize) -> Option<usize> {
    input.checked_add(limit.checked_sub(1)?)
}

fn request_file_context(
    reader: impl BufRead,
    default_limit: usize,
    render_tokens: impl Fn(&Request) -> Option<usize>,
) -> io::Result<usize> {
    let mut horizon = 0;
    for line in reader.lines() {
        let Ok(request) = serde_json::from_str::<Request>(&line?) else { continue };
        if !request.valid() {
            continue;
        }
        let tokens = match &request.prompt_ids {
            Some(ids) => ids.len(),
            None => match render_tokens(&request) {
                Some(tokens) => tokens,
                None => continue,
            },
        };
        let limit = request.max_tokens.unwrap_or(default_limit);
        let requested = batch_context(tokens, limit)
            .ok_or_else(|| io::Error::other("Batch request context length is out of range"))?;
        horizon = horizon.max(requested);
    }
    Ok(horizon)
}

struct Generation {
    ids: Vec<u32>,
    first_eos: Option<usize>,
    limit: usize,
    ignore_eos: bool,
    margins: Vec<f32>,
    /// Request `stop_token_ids` (not part of the output).
    stops: Vec<u32>,
}

impl Generation {
    fn accept(&mut self, token: u32, eos: &[u32], margin: Option<f32>) -> Option<&'static str> {
        if self.stops.contains(&token) {
            return Some("stop");
        }
        if eos.contains(&token) {
            self.first_eos.get_or_insert(self.ids.len());
            if !self.ignore_eos {
                return Some("eos");
            }
        }
        self.ids.push(token);
        self.margins.extend(margin);
        (self.ids.len() == self.limit).then_some("length")
    }
}

/// Exact frontier of a lossy lane: the session savepoint right after the prefill seed and the
/// lane state that goes with it.
struct Frontier {
    savepoint: SavepointId,
    ids: usize,
    margins: usize,
    first_eos: Option<usize>,
}

/// Sentinel state of one request.
struct Guard {
    contract: Option<ContractSpec>,
    visible_stream: VisibleStream,
    frontier: Option<Frontier>,
    /// A decode step used a lossy plan since the saved frontier.
    decoded_lossy: bool,
    /// The trigger that rewound this lane to an exact rerun (one attempt per request).
    rewound_for: Option<Trigger>,
    /// The rerun hit the detector that rewound it.
    rerun_triggered: bool,
    repetition_seen: bool,
    triggers: Vec<Trigger>,
    fallback_recommended: bool,
    fallback_suppressed: bool,
}

impl Guard {
    fn record(&mut self, trigger: Trigger) {
        if !self.triggers.contains(&trigger) {
            self.triggers.push(trigger);
        }
        if self.rewound_for == Some(trigger) {
            self.rerun_triggered = true;
        }
    }
}

/// Incremental detokenizer over a short ID window (the same contract as a tokenizer decode
/// stream, without borrowing the tokenizer): text is released once it no longer ends in an
/// incomplete code point.
#[derive(Clone, Debug, Default)]
struct Detok {
    ids: Vec<u32>,
    prefix: usize,
}

impl Detok {
    const MAX_HELD: usize = 16;

    fn step(&mut self, chat: &Chat, id: u32) -> CliResult<String> {
        self.ids.push(id);
        let before = chat.tokenizer.decode(&self.ids[..self.prefix], false)?;
        let text = chat.tokenizer.decode(&self.ids, false)?;
        let held = self.ids.len() - self.prefix;
        if (text.ends_with('\u{FFFD}') && held < Self::MAX_HELD) || !text.starts_with(&before) {
            return Ok(String::new());
        }
        let fresh = text[before.len()..].to_string();
        self.ids.drain(..self.prefix);
        self.prefix = self.ids.len();
        Ok(fresh)
    }
}

/// Tokenizer bridge for [`Dialect::assemble`].
struct ChatCodec<'a>(&'a Chat);

impl Codec for ChatCodec<'_> {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.0.encode_dialect_text(text).unwrap_or_default()
    }

    fn try_encode_text(&self, text: &str) -> std::result::Result<Vec<u32>, String> {
        self.0.encode_dialect_text(text).map_err(|err| err.to_string())
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.tokenizer.decode(ids, false).unwrap_or_default()
    }
}

/// Run-wide text core: the checkpoint's dialect and the grammar vocabulary (built on the
/// first constrained request).
struct TextCore {
    dialect: Option<Dialect>,
    vocab: OnceCell<Arc<Vocabulary>>,
    vocab_size: usize,
    stream_all: bool,
    quiet: bool,
}

impl TextCore {
    fn load(
        path: &Path,
        gguf: Option<&Value>,
        chat: &Chat,
        vocab_size: usize,
        stream_flag: bool,
        quiet: bool,
    ) -> Self {
        let directory = gguf.is_none().then(|| {
            std::fs::read_to_string(path.join("config.json"))
                .or_else(|_| std::fs::read_to_string(path.join("params.json")))
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        }).flatten();
        let dialect = gguf.or(directory.as_ref()).and_then(|config| {
            [config["text_config"]["model_type"].as_str(), config["model_type"].as_str()]
                .into_iter().flatten().find_map(DialectKind::from_model_type)
        }).or_else(|| chat.dialect_kind()).and_then(|kind| {
            let ids = ControlIds::resolve(kind, |token| chat.tokenizer.token_to_id(token), &chat.eos_token_ids).ok()?;
            Dialect::new(kind, ids).ok()
        });
        Self {
            dialect,
            vocab: OnceCell::new(),
            vocab_size,
            stream_all: stream_flag || std::env::var_os("VESPERFORGE_BATCH_STREAM").is_some_and(|v| v == "1"),
            quiet,
        }
    }

    /// Byte spelling of every ID below the model's vocabulary size. Byte-level BPE and Tiktoken
    /// pieces preserve exact raw bytes (including split UTF-8); special tokens are excluded.
    fn vocabulary(&self, chat: &Chat) -> Arc<Vocabulary> {
        self.vocab.get_or_init(|| {
            let bytes = (0..self.vocab_size as u32)
                .map(|id| chat.tokenizer.raw_token_bytes(id))
                .collect();
            Arc::new(Vocabulary::new(bytes))
        }).clone()
    }
}

/// Sampling, constrained decoding, tool-call parsing and event streaming of one request.
struct LaneCore {
    spec: SamplingSpec,
    /// Sampled or constrained lanes use the sampling readout and skip greedy MTP.
    special: bool,
    grammar: Option<Arc<Grammar>>,
    constraint: Option<Constraint>,
    parser_cfg: Option<ParserConfig>,
    parser: Option<StreamParser>,
    track_think: bool,
    think_starts_in_reasoning: bool,
    think_parser: Option<ThinkParser>,
    think_events: Vec<SemanticEvent>,
    emit_output: bool,
    finished: Option<(ParseOutcome, bool, Vec<SemanticEvent>)>,
    ended_in_reasoning: Option<bool>,
    detok: Detok,
    stream: bool,
    emitter: EventEmitter,
    /// The first observable event left: the sentinel frontier is sealed from here on.
    sealed: bool,
    /// Events of committed tokens waiting for the sentinel check of the same token.
    outbox: Vec<SemanticEvent>,
    stop_token: Option<u32>,
}

impl LaneCore {
    fn is_greedy_constrained(&self) -> bool {
        self.grammar.is_some()
            && self.spec.temperature.is_finite()
            && self.spec.temperature == 0.0
            && self.spec.presence_penalty == 0.0
    }

    fn supports_constrained_mtp(&self, kind: precision::ModelKind) -> bool {
        self.is_greedy_constrained()
            && matches!(
                kind,
                precision::ModelKind::Qwen27
                    | precision::ModelKind::Qwen4Moe35B
                    | precision::ModelKind::FlashNext
            )
    }

    fn supports_sampled_mtp(&self, model_supports_sampled_mtp: bool, mode: PrecisionMode) -> bool {
        model_supports_sampled_mtp
            && mode.allows_certified_defaults()
            && self.spec.temperature.is_finite()
            && self.spec.temperature > 0.0
            && self.spec.presence_penalty.is_finite()
    }

    fn supports_dflash2(&self) -> bool {
        (self.grammar.is_none() && self.spec.supports_dflash2()) || self.is_greedy_constrained()
    }

    /// Restart the per-token state and replay `ids` through it without emitting.
    fn restart(&mut self, chat: &Chat, ids: &[u32]) -> Result<(), (&'static str, String)> {
        self.constraint = self.grammar.clone().map(Constraint::new);
        self.parser = self.parser_cfg.clone().map(StreamParser::new);
        self.think_parser =
            (self.parser_cfg.is_none() && self.track_think).then(|| ThinkParser::new(self.think_starts_in_reasoning));
        self.think_events.clear();
        self.finished = None;
        self.ended_in_reasoning = None;
        self.stop_token = None;
        self.detok = Detok::default();
        for &id in ids {
            self.observe(chat, id)?;
        }
        if let Some(parser) = &mut self.parser {
            parser.take_events();
        }
        self.think_events.clear();
        self.outbox.clear();
        Ok(())
    }

    /// Advance the grammar and the parser by one output token.
    fn observe(&mut self, chat: &Chat, id: u32) -> Result<Step, (&'static str, String)> {
        if let Some(constraint) = &mut self.constraint {
            constraint.advance(id).map_err(|err| ("grammar", err.to_string()))?;
        }
        if let Some(parser) = &mut self.parser {
            if self.parser_cfg.as_ref().is_some_and(|cfg| matches!(cfg.dialect.kind, DialectKind::Bailing | DialectKind::Inkling2 | DialectKind::Ernie55 | DialectKind::Mistral5)) {
                return Ok(parser.push(id, &chat.tokenizer.raw_token_bytes(id).unwrap_or_default()));
            }
            let text = self.detok.step(chat, id).map_err(|err| ("detokenize", err.to_string()))?;
            return Ok(parser.push(id, text.as_bytes()));
        }
        if let Some(think) = &mut self.think_parser {
            let text = self.detok.step(chat, id).map_err(|err| ("detokenize", err.to_string()))?;
            self.think_events.extend(think.push(text.as_bytes()));
        }
        Ok(Step::Continue)
    }

    fn in_reasoning(&self) -> bool {
        if let Some(ended) = self.ended_in_reasoning {
            return ended;
        }
        if let Some(parser) = &self.parser {
            parser.in_reasoning()
        } else if let Some(think) = &self.think_parser {
            think.in_reasoning()
        } else {
            false
        }
    }

    /// Reasoning state at request completion. Non-streaming `shadow` lanes without a contract
    /// skip per-token parsing on the decode hot path and compute `in_reasoning()` once here
    /// after timing has closed.
    fn finish_in_reasoning(&self, chat: &Chat, text_core: &TextCore, ids: &[u32]) -> bool {
        if self.ended_in_reasoning.is_some() || self.parser.is_some() || self.think_parser.is_some() {
            return self.in_reasoning();
        }
        if let Some(dialect) = &text_core.dialect {
            let mut parser = StreamParser::new(ParserConfig {
                dialect: dialect.clone(),
                tools: Vec::new(),
                starts_in_reasoning: self.think_starts_in_reasoning,
                reasoning_prefix: Vec::new(),
                parallel_tool_calls: true,
                tools_enabled: false,
                call_id_prefix: String::new(),
            });
            for &id in ids {
                parser.push(id, &chat.tokenizer.raw_token_bytes(id).unwrap_or_default());
            }
            parser.in_reasoning()
        } else {
            let mut think = ThinkParser::new(self.think_starts_in_reasoning);
            if let Ok(text) = chat.tokenizer.decode(ids, false) {
                think.push(text.as_bytes());
            }
            think.in_reasoning()
        }
    }

    fn flush_for_contract(&mut self, stop_token: Option<u32>, reason: StopReason, visible: &mut VisibleStream) {
        self.ended_in_reasoning = Some(self.in_reasoning());
        if let Some(mut parser) = self.parser.take() {
            let literal_stop = parser.hit_literal_stop();
            let outcome = parser.finish(stop_token, reason);
            let events = parser.take_events();
            visible.observe_events(&events);
            self.finished = Some((outcome, literal_stop, events));
        } else if let Some(mut think) = self.think_parser.take() {
            if let Some(event) = think.finish() {
                visible.observe_event(&event);
            }
        }
    }

    fn mask(&self) -> Option<Arc<grammar::TokenMask>> {
        self.constraint.as_ref().map(Constraint::mask)
    }
}

/// A lane's share of the batched decode calls it joined, indexed by call width. Each call
/// splits its time evenly over its lanes, so the shares of all lanes add up to the run total.
#[derive(Clone, Debug, PartialEq)]
struct DecodeShare {
    ticks_by_width: Vec<usize>,
    seconds_by_width: Vec<f64>,
}

impl DecodeShare {
    fn new(streams: usize) -> Self {
        let bins = streams.max(scheduler::MAX_PREFILL_LANES) + 1;
        Self { ticks_by_width: vec![0; bins], seconds_by_width: vec![0.0; bins] }
    }

    fn record(&mut self, width: usize, elapsed: f64) {
        self.ticks_by_width[width] += 1;
        self.seconds_by_width[width] += elapsed / width as f64;
    }
}

#[derive(Default)]
struct PrefillTrace(Vec<(usize, f64)>);

impl PrefillTrace {
    fn record(&mut self, chunks: impl IntoIterator<Item = usize>, elapsed: f64) {
        self.0.extend(chunks.into_iter().map(|chunk| (chunk, elapsed)));
    }

    fn clear(&mut self) {
        self.0.clear();
    }

    fn report(&self, row: &mut Value) {
        row["prefill_chunks"] = Value::Array(self.0.iter().map(|&(chunk, _)| json!(chunk)).collect());
        row["prefill_chunk_seconds"] = Value::Array(self.0.iter().map(|&(_, seconds)| json!(seconds)).collect());
    }
}

struct Lane<'model> {
    id: String,
    line_no: usize,
    admit_seq: u64,
    warmup: bool,
    return_token_ids: bool,
    /// Mode the request asked for (or the CLI default).
    requested: PrecisionMode,
    /// Mode it runs with after the admission merge.
    mode: PrecisionMode,
    plan: Plan,
    external_draft_enabled: bool,
    dflash2_verify_plan: Plan,
    guard: Guard,
    session: TextSession<'model>,
    snapshot: Option<BatchSnapshot>,
    input_tokens: usize,
    admitted_at: Duration,
    generation: Generation,
    prefill_seconds: f64,
    prefill_trace: PrefillTrace,
    decode_seconds: f64,
    decode_share: DecodeShare,
    mtp_draft: Option<u32>,
    token_window: Option<(Duration, Duration)>,
    core: LaneCore,
}

struct BatchSnapshot {
    capture: Capture,
    prompt: Vec<u32>,
    cached_tokens: usize,
    ragged: bool,
    snapshot_restarted: bool,
}

impl BatchSnapshot {
    fn begin_restart(&mut self) -> Result<(), &'static str> {
        if self.snapshot_restarted {
            return Err("repeated snapshot fault after disabling live QSA paging");
        }
        self.snapshot_restarted = true;
        Ok(())
    }
}

impl Lane<'_> {
    fn has_lossy_state(&self) -> bool {
        self.guard.decoded_lossy || !self.plan.for_prefill().is_exact()
    }

    fn can_decode_dflash2(&self, observe_margins: bool) -> bool {
        let min_rows = if self.plan.contains(Plan::C_VERIFY_NAX_QMV) { 1 } else { 2 };
        !observe_margins
            && self.generation.limit - self.generation.ids.len() >= min_rows
            && self.session.context_left() >= min_rows
            && self.plan.allows_single_dflash2(self.session.model().kind())
            && self.session.dflash2_active()
    }

    fn capture_snapshot(&mut self) -> Result<(), TextError> {
        if let Some(snapshot) = &mut self.snapshot {
            snapshot.capture.write_boundary(&mut self.session, &snapshot.prompt, snapshot.ragged, None)?;
        }
        Ok(())
    }

    fn restart_prefill(&mut self) -> Result<(), String> {
        let snapshot = self.snapshot.as_mut().expect("a paged lane has a snapshot scope");
        snapshot.begin_restart().map_err(str::to_owned)?;
        self.session.model().verify_streaming_weights().map_err(|err| err.to_string())?;
        self.session.start_text_prefill(snapshot.prompt.clone()).map_err(|err| err.to_string())?;
        self.session.hold_snapshot_point();
        snapshot.capture.restart();
        snapshot.cached_tokens = 0;
        snapshot.ragged = false;
        self.prefill_trace.clear();
        Ok(())
    }

    fn record_decode(&mut self, width: usize, elapsed: f64) {
        self.decode_seconds += elapsed;
        self.decode_share.record(width, elapsed);
    }
}

fn render_request_prompt(
    chat: &Chat, core: &TextCore, request: &Request, tools: &[dialect::ToolDef],
) -> Result<(Vec<u32>, Vec<u32>), (&'static str, String)> {
    let prompt = request
        .prompt
        .as_deref()
        .ok_or(("invalid_request", "missing prompt text".to_owned()))?;
    let typed_prompt = core.dialect.as_ref().is_some_and(|dialect| matches!(dialect.kind, DialectKind::Inkling2 | DialectKind::Ernie55));
    if tools.is_empty() && !typed_prompt {
        let (_, ids) = chat.prompt(prompt, request.system.as_deref(), 0, request.thinking)
            .map_err(|err| ("prompt_render", err.to_string()))?;
        return Ok((ids, Vec::new()));
    }
    let dialect = core.dialect.as_ref().ok_or((
        "tools_unsupported",
        "checkpoint has no tool or typed dialect".to_owned(),
    ))?;
    let mut history = Vec::new();
    if let Some(system) = &request.system {
        history.push(HistoryItem::System(system.clone()));
    }
    history.push(HistoryItem::User(prompt.to_owned()));
    let options = RenderOptions { tools: tools.to_vec(), thinking: request.thinking, ..Default::default() };
    let plan = dialect
        .assemble_with_tool_mode(&history, &options, None, request.parallel_tool_calls, &ChatCodec(chat))
        .map_err(|err| ("prompt_render", err.to_string()))?;
    Ok((plan.ids, plan.reasoning_prefix))
}

fn check_context_limit(
    input_tokens: usize,
    limit: usize,
    context_length: Option<usize>,
) -> Result<usize, (&'static str, String)> {
    let context = batch_context(input_tokens, limit).ok_or((
        "context_limit",
        format!("input_tokens ({input_tokens}) plus max_tokens ({limit}) overflows context size"),
    ))?;
    if let Some(max_ctx) = context_length
        && context > max_ctx
    {
        return Err((
            "context_limit",
            format!(
                "input_tokens ({input_tokens}) plus max_tokens ({limit}) exceeds --context-length ({max_ctx})"
            ),
        ));
    }
    Ok(context)
}

fn resolve_batch_sampling(
    sampling: Option<&SamplingInput>,
    limit: usize,
    ignore_eos: bool,
    contract: Option<OutputContract>,
    id: &str,
    line_no: usize,
    quiet: bool,
) -> SamplingSpec {
    let raw_temp = sampling.map_or(0.0, |s| s.temperature);
    let raw_top_p = sampling.map_or(1.0, |s| s.top_p);
    let (temperature, top_p) = if raw_top_p == 0.0 {
        (0.0, 1.0)
    } else {
        (raw_temp, raw_top_p)
    };
    let seed = match sampling.and_then(|s| s.seed) {
        Some(seed) => seed,
        None if temperature > 0.0 => {
            let generated = crate::random_u64();
            if !quiet {
                eprintln!(
                    "vesperforge: request {id} (line {line_no}) using random seed {generated}"
                );
            }
            generated
        }
        None => SamplingSpec::default().seed,
    };
    SamplingSpec {
        temperature,
        top_p,
        top_k: sampling.and_then(|s| s.top_k).filter(|&k| k > 0),
        presence_penalty: sampling.map_or(0.0, |s| s.presence_penalty),
        seed,
        max_output_tokens: Some(limit as u64),
        ignore_eos,
        stop_token_ids: sampling.map(|s| s.stop_token_ids.clone()).unwrap_or_default(),
        contract: contract.unwrap_or_default(),
    }
}

fn plan_for_batch_lane(plan: Plan, use_external_draft: bool) -> Plan {
    if use_external_draft {
        plan
    } else {
        plan.without(Plan::C_QWEN_DFLASH_QMM)
    }
}

/// Choose between a certified plan and `--draft-model` for one lane.
///
/// Certified multi-lane plans (`width >= 2`) displace `--draft-model` only when the native MTP
/// head is loaded and the GPU supports NAX. Greedy Qwen27 and Inkling2 lanes that keep their
/// draft model can use NAX SDPA without a native MTP head.
#[allow(clippy::too_many_arguments)]
fn external_draft_plan(
    mode: PrecisionMode,
    kind: precision::ModelKind,
    context: usize,
    width: usize,
    prefer_wide: bool,
    mtp_loaded: bool,
    has_nax_verify: impl FnOnce() -> bool,
    has_nax_sdpa: impl FnOnce() -> bool,
    plan: Plan,
) -> Result<(Plan, bool), (&'static str, String)> {
    let draft_sdpa = matches!(kind, precision::ModelKind::Qwen27 | precision::ModelKind::Inkling2)
        && plan == Plan::C_VERIFY_NAX_SDPA;
    let mut wide = if mode.allows_certified_defaults()
        && (plan.is_exact() || draft_sdpa)
        && prefer_wide
        && width >= 2
        && mtp_loaded
    {
        precision::try_resolve(mode, kind, context, width).map_err(|err| ("precision_plan", err))?
    } else {
        Plan::EXACT
    };
    if wide.contains(Plan::C_VERIFY_NAX_QMV) && !has_nax_verify() {
        wide = wide.without(Plan::C_VERIFY_NAX_QMV);
    }
    let nax_sdpa = (draft_sdpa || wide.contains(Plan::C_VERIFY_NAX_SDPA)) && has_nax_sdpa();
    if !nax_sdpa {
        wide = wide.without(Plan::C_VERIFY_NAX_SDPA);
    }
    if !wide.for_decode().is_exact() {
        return Ok((wide, false));
    }
    if !plan.allows_dflash2(kind) {
        return Err(("precision_plan", format!("--draft-model does not support precision plan {plan:?} for {kind:?}")));
    }
    Ok((if draft_sdpa && !nax_sdpa { Plan::EXACT } else { plan }, true))
}

/// Resolve the precision plan of one admitted lane.
///
/// The certification key is the prompt plus the full generation budget, the same key the
/// HTTP admission uses. KV capacity stays at `batch_context`, one token less, because the
/// last generated token never enters the cache.
#[allow(clippy::too_many_arguments)]
fn lane_plan(
    kind: precision::ModelKind,
    mode: PrecisionMode,
    (input_tokens, limit): (usize, usize),
    max_width: usize,
    special: bool,
    external_draft: bool,
    mtp_loaded: bool,
    observe_margins: bool,
    has_nax_verify: impl FnOnce() -> bool,
    has_dflash_qmv: impl FnOnce() -> bool,
    has_nax_sdpa: impl FnOnce() -> bool,
) -> Result<(Plan, bool), (&'static str, String)> {
    let budget = input_tokens.checked_add(limit).ok_or((
        "context_limit",
        format!("input_tokens ({input_tokens}) plus max_tokens ({limit}) overflows context size"),
    ))?;
    // Only greedy lanes can use a certified multi-lane decode plan.
    let decode_width = if special { 1 } else { max_width };
    let (plan, use_external_draft) = if external_draft {
        let plan = precision::try_resolve_for_draft(mode, kind, budget, decode_width, true)
            .map_err(|err| ("precision_plan", err))?;
        let explicit_bits = if mode == PrecisionMode::Exact {
            Plan::EXACT
        } else {
            precision::candidate_plan_override()
                .map_err(|err| ("precision_plan", err))?
                .unwrap_or(Plan::EXACT)
        };
        if plan.contains(Plan::K_INKLING2_ROT4_KV) {
            return Err((
                "precision_plan",
                format!("--draft-model does not support precision plan {plan:?} for {kind:?}"),
            ));
        }
        if plan.contains(Plan::C_VERIFY_NAX_QMV) {
            if !plan.allows_single_dflash2(kind) {
                return Err(("precision_plan", format!("--draft-model does not support precision plan {plan:?} for {kind:?}")));
            }
            let plan = precision::admit_dflash2_nax_with_explicit(plan, explicit_bits, (max_width, special, observe_margins),
                has_dflash_qmv, has_nax_sdpa).map_err(|err| ("precision_plan", err))?;
            return Ok((plan, true));
        }
        let plan = if special && plan == Plan::C_VERIFY_NAX_SDPA { Plan::EXACT } else { plan };
        external_draft_plan(
            mode,
            kind,
            budget,
            decode_width,
            !special && explicit_bits.is_exact(),
            mtp_loaded,
            has_nax_verify,
            has_nax_sdpa,
            plan,
        )?
    } else {
        let plan = text_engine::try_lane_plan(kind, mode, budget, decode_width)
            .map_err(|err| ("precision_plan", err))?;
        (plan, false)
    };
    let plan = if special && !use_external_draft {
        plan.for_sampled_decode()
    } else if special {
        plan.for_decode_width(1)
    } else {
        plan
    };
    Ok((plan_for_batch_lane(plan, use_external_draft), use_external_draft))
}

pub(crate) fn check_batch_mtp_file(
    kind: precision::ModelKind,
    plan: Plan,
    max_width: usize,
    can_prefill_mtp: bool,
) -> Result<(), (&'static str, String)> {
    if can_prefill_mtp && plan.for_decode_width(max_width).allows_mtp(kind) {
        Ok(())
    } else {
        Err((
            "mtp",
            format!(
                "--mtp-file requires greedy unconstrained decoding and a precision plan that supports MTP at width {max_width}"
            ),
        ))
    }
}

fn needs_sentinel_stream(mode: SentinelMode, has_contract: bool) -> bool {
    mode == SentinelMode::Active || (mode != SentinelMode::Off && has_contract)
}

#[allow(clippy::too_many_arguments)]
fn admit<'model>(
    model: &'model TextModel,
    chat: &Chat,
    core: &TextCore,
    mut request: Request,
    default_limit: usize,
    admitted_at: Duration,
    admit_seq: u64,
    (requested, mode): (PrecisionMode, PrecisionMode),
    max_width: usize,
    think: (Option<u32>, Option<u32>),
    context_length: Option<usize>,
    cache: Option<(&CacheScope, [u8; 32])>,
    require_mtp: bool,
    observe_margins: bool,
    sentinel_mode: SentinelMode,
) -> Result<Lane<'model>, (&'static str, String)> {
    let line_no = request.line_no;
    let tools = dialect::canonical_tools(&request.tools)
        .map_err(|err| ("tools", err.to_string()))?;
    let (tokens, rendered_reasoning) = match request.prompt_ids.take() {
        Some(ids) => (ids, Vec::new()),
        None => render_request_prompt(chat, core, &request, &tools)?,
    };
    let input_tokens = tokens.len();
    let last = |token: Option<u32>| token.and_then(|token| tokens.iter().rposition(|&id| id == token));
    let reasoning_prefix = if !rendered_reasoning.is_empty() {
        rendered_reasoning
    } else if last(think.0) > last(think.1) {
        tokens[last(think.0).expect("open think marker")..].to_vec()
    } else {
        core.dialect.as_ref().map_or_else(Vec::new, |dialect|
            dialect.literal_reasoning_prefix(&tokens, &ChatCodec(chat)))
    };
    let prompt_opens_think = !reasoning_prefix.is_empty();
    let limit = request.max_tokens.unwrap_or(default_limit);

    let spec = resolve_batch_sampling(
        request.sampling.as_ref(),
        limit,
        request.ignore_eos,
        request.output.clone(),
        &request.id,
        line_no,
        core.quiet,
    );
    let terminal = StopRules::from_spec(&spec, &chat.eos_token_ids).terminal_ids();
    let parallel = request.parallel_tool_calls.unwrap_or(true);
    let grammar_spec = match &spec.contract {
        OutputContract::Unconstrained if request.strict_tools => Some(GrammarSpec::ToolCalls {
            tools: tools.clone(),
            parallel,
            starts_in_reasoning: prompt_opens_think,
        }),
        OutputContract::Unconstrained => None,
        // A JSON contract constrains the answer, so the prompt must not leave a think block open.
        _ if prompt_opens_think => {
            return Err((
                "output_contract_in_reasoning",
                "output contract cannot start inside an open think block".to_owned(),
            ));
        }
        OutputContract::JsonObject => Some(GrammarSpec::Json { schema: None, strict: true }),
        OutputContract::JsonSchema { canonical_schema_json, .. } => Some(GrammarSpec::Json {
            schema: Some(
                serde_json::from_str(canonical_schema_json)
                    .map_err(|err| ("output_schema", err.to_string()))?,
            ),
            strict: true,
        }),
    };
    let grammar = grammar_spec
        .map(|spec| Grammar::compile(&spec, core.dialect.as_ref(), core.vocabulary(chat), &terminal).map(Arc::new))
        .transpose()
        .map_err(|err| ("output_grammar", err.to_string()))?;
    let special = !spec.is_greedy_unconstrained() || grammar.is_some();
    let stream = request.stream || core.stream_all;
    let emit_output = stream
        || !tools.is_empty()
        || matches!(model.kind(), precision::ModelKind::Bailing | precision::ModelKind::Inkling2 | precision::ModelKind::Ernie55 | precision::ModelKind::NemoChonk);
    let need_sentinel_stream = needs_sentinel_stream(sentinel_mode, request.contract.is_some());
    let parser_cfg = if emit_output {
        Some(ParserConfig {
            dialect: core.dialect.clone().ok_or((
                "stream_unsupported",
                "checkpoint has no streaming dialect".to_owned(),
            ))?,
            tools: tools.clone(),
            starts_in_reasoning: prompt_opens_think,
            reasoning_prefix,
            parallel_tool_calls: parallel,
            tools_enabled: !tools.is_empty(),
            call_id_prefix: format!("call_{}", request.id),
        })
    } else if need_sentinel_stream {
        core.dialect.clone().map(|dialect| ParserConfig {
            dialect,
            tools: tools.clone(),
            starts_in_reasoning: prompt_opens_think,
            reasoning_prefix,
            parallel_tool_calls: parallel,
            tools_enabled: false,
            call_id_prefix: format!("call_{}", request.id),
        })
    } else {
        None
    };
    let track_think = need_sentinel_stream && parser_cfg.is_none();
    let mut lane_core = LaneCore {
        spec,
        special,
        grammar,
        constraint: None,
        parser_cfg,
        parser: None,
        track_think,
        think_starts_in_reasoning: prompt_opens_think,
        think_parser: None,
        think_events: Vec::new(),
        emit_output,
        finished: None,
        ended_in_reasoning: None,
        detok: Detok::default(),
        stream,
        emitter: EventEmitter::new(EventCreditBudget::default()),
        sealed: false,
        outbox: Vec::new(),
        stop_token: None,
    };
    lane_core.restart(chat, &[])?;

    let supports_dflash2 = lane_core.supports_dflash2()
        && !(model.kind() == precision::ModelKind::Inkling2 && special);
    if model.dflash2_loaded() && mode != PrecisionMode::Exact {
        if let Some(candidate) =
            precision::candidate_plan_override().map_err(|err| ("precision_plan", err))?
        {
            if candidate.contains(Plan::K_INKLING2_ROT4_KV) {
                return Err((
                    "precision_plan",
                    format!(
                        "--draft-model does not support precision plan {candidate:?} for {:?}",
                        model.kind()
                    ),
                ));
            }
            if !supports_dflash2 && candidate.contains(Plan::C_VERIFY_NAX_QMV) {
                return Err((
                    "precision_plan",
                    "DFlash2 NAX projection requires greedy unconstrained decoding".into(),
                ));
            }
        }
    }
    let context = check_context_limit(input_tokens, limit, context_length)?;
    let (plan, use_external_draft) = lane_plan(
        model.kind(),
        mode,
        (input_tokens, limit),
        max_width,
        special,
        model.dflash2_loaded() && supports_dflash2,
        model.mtp_loaded(),
        observe_margins,
        || model.has_nax_verify(),
        || model.has_qwen27_dflash2_nax_qmv(),
        || model.has_nax_sdpa(),
    )?;
    let mut session = model
        .session(context)
        .map_err(|err| ("context_limit", err.to_string()))?;
    session.set_precision_mode(mode);
    session
        .set_scheduled_plan(plan)
        .map_err(|err| ("precision_plan", err.to_string()))?;
    let plan = session.plan();
    // An MTP verification whose row 0 is terminal commits only row 0 (the S1 frontier).
    session.set_stop_ids(&terminal);
    if use_external_draft {
        session
            .enable_dflash2()
            .map_err(|err| ("dflash2", err.to_string()))?;
    }
    let mtp_greedy = !special || lane_core.supports_constrained_mtp(model.kind());
    let mtp_sampled = lane_core.supports_sampled_mtp(model.supports_sampled_mtp(), mode);
    let mtp = !use_external_draft
        && !matches!(model.kind(), precision::ModelKind::Inkling2 | precision::ModelKind::Ernie55)
        && text_engine::session_mtp(model.kind(), model.mtp_loaded(), plan, mtp_greedy || mtp_sampled);
    if require_mtp {
        check_batch_mtp_file(model.kind(), plan, max_width, mtp)?;
    }
    if mtp {
        session.enable_mtp().map_err(|err| ("mtp", err.to_string()))?;
    }
    let snapshot = if let Some((scope, weights)) = cache {
        model.verify_streaming_weights().map_err(|err| ("prompt_tokens", err.to_string()))?;
        let layout = model.layout();
        let canonical = layout.session_cache_domain_for_mode(weights, plan, mode, mtp, false);
        let ragged = layout.session_cache_domain_for_mode(weights, plan, mode, mtp, true);
        let boundaries = layout.prefill_boundaries(tokens.len());
        let picked = text_engine::pick_snapshot(
            mode,
            scope.probe(&canonical, &tokens, &boundaries),
            || scope.probe_ragged(&canonical, &ragged, &tokens, &boundaries),
            |plan| plan.end,
        );
        let mut restored = (0, 0, false);
        if let Some((plan, from_ragged)) = picked
            && let Some(snapshot) = scope.load(&plan)
        {
            let started = if scope.can_persist_cold_blocks() {
                snapshot.start_live_paged(&mut session, tokens.clone())
            } else {
                snapshot.start(&mut session, tokens.clone())
            };
            if started.is_ok() {
                restored = (snapshot.end, snapshot.canonical_prefix, from_ragged);
            } else {
                model.verify_streaming_weights().map_err(|err| ("prompt_tokens", err.to_string()))?;
            }
        }
        if restored.0 == 0 {
            session.start_text_prefill(tokens.clone()).map_err(|err| ("prompt_tokens", err.to_string()))?;
            session
                .maybe_enable_live_qsa_paging(scope, tokens.len())
                .map_err(|err| ("prompt_tokens", err.to_string()))?;
        }
        session.hold_snapshot_point();
        Some(BatchSnapshot {
            capture: Capture::from_opened(
                scope.clone(), canonical, ragged, layout.snapshot_point(tokens.len()), restored.0, restored.1,
            ),
            prompt: tokens,
            cached_tokens: restored.0,
            ragged: restored.2,
            snapshot_restarted: false,
        })
    } else {
        session.start_text_prefill(tokens).map_err(|err| ("prompt_tokens", err.to_string()))?;
        None
    };
    Ok(Lane {
        id: request.id,
        line_no,
        admit_seq,
        warmup: request.warmup,
        return_token_ids: request.return_token_ids,
        requested,
        mode,
        plan,
        external_draft_enabled: use_external_draft,
        dflash2_verify_plan: Plan::EXACT,
        guard: Guard {
            visible_stream: VisibleStream::new(request.contract.is_some()),
            contract: request.contract,
            frontier: None,
            decoded_lossy: false,
            rewound_for: None,
            rerun_triggered: false,
            repetition_seen: false,
            triggers: Vec::new(),
            fallback_recommended: false,
            fallback_suppressed: false,
        },
        session,
        snapshot,
        input_tokens,
        admitted_at,
        generation: Generation {
            ids: Vec::new(),
            first_eos: None,
            margins: Vec::new(),
            limit,
            ignore_eos: request.ignore_eos,
            stops: lane_core.spec.stop_token_ids.clone(),
        },
        prefill_seconds: 0.0,
        prefill_trace: PrefillTrace::default(),
        decode_seconds: 0.0,
        decode_share: DecodeShare::new(max_width),
        mtp_draft: None,
        token_window: None,
        core: lane_core,
    })
}

#[derive(Default)]
struct Stats {
    completed: usize,
    failed: usize,
    admissions: Vec<usize>,
    ticks: Vec<usize>,
    decode_seconds_by_width: Vec<f64>,
    max_active_sessions: usize,
    decoded: usize,
    /// Calls that carried at least one lane outside warm-up, each at its full wall time.
    timed_ticks: Vec<usize>,
    timed_decode_seconds_by_width: Vec<f64>,
    /// Tokens that lanes outside warm-up committed in those calls.
    timed_decoded: usize,
    decode_seconds: f64,
    cohort_prefill_seconds: f64,
    cohort_prefill_steps: usize,
    glm_hc_mix_prefill_calls: u64,
    mtp_drafts: u64,
    mtp_verify_steps: u64,
    mtp_accepted: u64,
    mtp_committed: u64,
    mtp_folded_rows: u64,
    mtp_draft_rows: u64,
    deepseek_copy_steps: u64,
    deepseek_copy_draft_steps: u64,
    deepseek_copy_draft_tokens: u64,
    deepseek_copy_accepted: u64,
    deepseek_copy_committed: u64,
    history_copy: HistoryCopyStats,
    dflash2_copy: HistoryCopyStats,
    deepseek_dspark_loaded: bool,
    deepseek_dspark_steps: u64,
    deepseek_dspark_draft_tokens: u64,
    deepseek_dspark_accepted: u64,
    deepseek_dspark_committed: u64,
    deepseek_dspark_copy_short_circuits: u64,
    dflash2_verify_steps: u64,
    dflash2_draft_tokens: u64,
    dflash2_accepted: u64,
    dflash2_committed: u64,
    dflash2_sentinel_disabled_steps: u64,
    dflash2_verify_plan: Plan,
    dflash2_sampling_active: bool,
    dflash2_output_streams: Vec<(u64, Vec<u32>)>,
}

impl Stats {
    fn with_streams(streams: usize) -> Self {
        let slots = streams.max(scheduler::MAX_PREFILL_LANES);
        Self {
            admissions: vec![0; slots],
            ticks: vec![0; slots + 1],
            decode_seconds_by_width: vec![0.0; slots + 1],
            timed_ticks: vec![0; slots + 1],
            timed_decode_seconds_by_width: vec![0.0; slots + 1],
            ..Self::default()
        }
    }

    /// Record one batched decode call. `timed` is set when a lane outside warm-up took part.
    fn record_decode(&mut self, width: usize, elapsed: f64, timed: bool) {
        self.ticks[width] += 1;
        self.decode_seconds += elapsed;
        self.decode_seconds_by_width[width] += elapsed;
        if timed {
            self.timed_ticks[width] += 1;
            self.timed_decode_seconds_by_width[width] += elapsed;
        }
    }

    /// Record speculative MTP counters from one finished lane outside warm-up.
    fn record_mtp(&mut self, mtp: vesperforge::text::MtpStats) {
        self.mtp_drafts += mtp.drafts;
        self.mtp_verify_steps += mtp.verify_steps;
        self.mtp_accepted += mtp.accepted;
        self.mtp_committed += mtp.committed;
        self.mtp_folded_rows += mtp.folded_rows;
        self.mtp_draft_rows += mtp.draft_rows;
    }

    fn mtp_summary(&self) -> Value {
        json!({
            "enabled": true,
            "drafts": self.mtp_drafts,
            "verify_steps": self.mtp_verify_steps,
            "accepted": self.mtp_accepted,
            "committed": self.mtp_committed,
            "folded_rows": self.mtp_folded_rows,
            "draft_rows": self.mtp_draft_rows,
            "acceptance": (self.mtp_verify_steps > 0)
                .then(|| self.mtp_accepted as f64 / self.mtp_verify_steps as f64),
            "tokens_per_step": (self.mtp_verify_steps > 0)
                .then(|| self.mtp_committed as f64 / self.mtp_verify_steps as f64),
            "per_draft_acceptance": (self.mtp_draft_rows > 0)
                .then(|| self.mtp_accepted as f64 / self.mtp_draft_rows as f64),
        })
    }

    /// Count one committed token of a lane.
    fn record_token(&mut self, warmup: bool) {
        self.decoded += 1;
        self.timed_decoded += usize::from(!warmup);
    }

    fn record_dflash2(&mut self, df: Option<DFlash2Stats>, seq: u64, ids: &[u32], sampled: bool) {
        let Some(df) = df else { return; };
        self.dflash2_verify_steps += df.verify_steps;
        self.dflash2_draft_tokens += df.draft_tokens;
        self.dflash2_accepted += df.accepted;
        self.dflash2_committed += df.committed;
        self.dflash2_sentinel_disabled_steps += df.sentinel_disabled_steps;
        self.dflash2_sampling_active |= df.verify_steps > 0 && sampled;
        self.dflash2_output_streams.push((seq, ids.to_vec()));
    }

    fn dflash2_output_streams(&self) -> Option<Vec<(u64, &[u32])>> {
        if self.dflash2_output_streams.is_empty() {
            return None;
        }
        let mut streams: Vec<_> = self.dflash2_output_streams.iter()
            .map(|(seq, ids)| (*seq, ids.as_slice()))
            .collect();
        streams.sort_unstable_by_key(|(seq, _)| *seq);
        Some(streams)
    }

    fn timed_rate(&self) -> Option<f64> {
        token_rate(self.timed_decoded, self.timed_decode_seconds_by_width.iter().sum())
    }
}

fn token_rate(tokens: usize, seconds: f64) -> Option<f64> {
    (seconds > 0.0).then(|| tokens as f64 / seconds)
}

unsafe extern "C" {
    fn vf_flash_singleton_counts(out: *mut u64);
    fn vf_flash_mtp_counts(out: *mut u64);
    fn vf_flash_qk_prep_count() -> u64;
    fn vf_flash_ple_packed_count() -> u64;
    fn vf_flash_kv_reuse_count() -> u64;
    fn vf_flash_prefill_layer_eval_count() -> u64;
    fn vf_flash_prefill_pipeline_counts(out: *mut u64);
    fn vf_flash_gdn_tb12_count() -> u64;
    fn vf_flash_gdn_prefill_prework_count() -> u64;
    fn vf_flash_qsa_indexed_decode_count() -> u64;
    fn vf_flash_prefill_gate_up_usage(out: *mut u64);
    fn vf_flash_moe_route_counts(out: *mut u64);
    fn vf_flash_qsa_counts(out: *mut u64);
    fn vf_glm_hc_mix_dispatches(out: *mut u64);
    fn vf_flash_batch_counts(out: *mut u64);
    fn vf_flash_batch_hc_v2_counts(out: *mut u64);
    fn vf_flash_batch_shared_projection_counts(out: *mut u64);
    fn vf_flash_router_counts(out: *mut u64);
    fn vf_flash_batch_qsa_counts(out: *mut u64);
    fn vf_flash_batch_row_exact_qmv_counts(out: *mut u64);
    fn vf_qwen27_shared_attention_counts(out: *mut u64);
    fn vf_qwen27_row_exact_counts(out: *mut u64);
    fn vf_qwen27_batch_modes(out: *mut u64);
    fn vf_qwen27_prefill_timing(out: *mut u64);
    fn vf_glm_batch_counts(out: *mut u64);
    fn vf_glm_decode_route_policy(out: *mut u64);
    fn vf_glm_hc_mix_count() -> u64;
    fn vf_glm_router_counts(out: *mut u64);
    fn vf_glm_batched_routed_counts(out: *mut u64);
    fn vf_glm_batched_shared_moe_counts(out: *mut u64);
    fn vf_glm_batch_shared_moe_width_mask() -> u64;
    fn vf_glm_sparse_prefill_counts(out: *mut u64);
    fn vf_glm_kda_prefill_counts(out: *mut u64);
    fn vf_glm_moe_counts(out: *mut u64);
    fn vf_flash_hc_bulk_counts(out: *mut u64);
    fn vf_glm_conv_tail_counts(out: *mut u64);
    fn vf_batch_kernel_counts(out: *mut u64);
    fn vf_fused_kernel_counts(out: *mut u64);
}

fn emit_row(output: &mut dyn Write, row: &Value) -> CliResult<()> {
    writeln!(output, "{row}")?;
    output.flush()?;
    Ok(())
}

struct Run<'a, 'model, O> {
    observer: &'a mut O,
    chat: &'a Chat,
    core: TextCore,
    output: &'a mut dyn Write,
    comparison: Option<File>,
    token_sink: Option<File>,
    observe_margins: bool,
    observe_seeds: bool,
    glm_terminal_requires_eos: bool,
    started: Instant,
    next_admit_seq: u64,
    stats: Stats,
    sentinel: Sentinel,
    rotation: Rotation,
    /// Sessions of finished lanes that wait for their release while others decode.
    retired: Retired<TextSession<'model>>,
    noted_lane_draft_disabled: bool,
    noted_wide_draft: bool,
}

impl<'a, 'model, O: Observer> Run<'a, 'model, O> {
    /// End the run, with any session it still holds.
    fn into_output(self) -> (&'a mut dyn Write, &'a mut O) {
        (self.output, self.observer)
    }

    fn emit(&mut self, row: Value) -> CliResult<()> {
        self.observer.row(&row);
        emit_row(self.output, &row)
    }

    fn token_event(&mut self, row: impl FnOnce() -> Value) -> CliResult<()> {
        if let Some(pipe) = &mut self.token_sink {
            let mut frame = serde_json::to_vec(&row())?;
            frame.push(b'\n');
            pipe.write_all(&frame)?;
        }
        Ok(())
    }

    fn fail(&mut self, id: Option<&str>, reason: &'static str, detail: impl Into<String>) -> CliResult<()> {
        self.fail_with_prefill(id, reason, detail, &PrefillTrace::default())
    }

    fn fail_with_prefill(
        &mut self, id: Option<&str>, reason: &'static str, detail: impl Into<String>, prefill: &PrefillTrace,
    ) -> CliResult<()> {
        self.stats.failed += 1;
        let mut row = json!({
            "type":"request",
            "id":id,
            "status":"error",
            "stop_reason":reason,
            "error_detail":detail.into(),
        });
        prefill.report(&mut row);
        self.emit(row)
    }

    /// Report a failed lane and take its session out of the run.
    fn fail_lane(
        &mut self,
        lane: Lane<'model>,
        reason: &'static str,
        detail: impl Into<String>,
    ) -> CliResult<()> {
        self.fail_with_prefill(Some(&lane.id), reason, detail, &lane.prefill_trace)?;
        if !lane.generation.ids.is_empty() {
            self.retire(lane.session);
        }
        Ok(())
    }

    fn fail_sampled_decode(
        &mut self, slots: &mut [Option<Lane<'model>>], slot: usize,
        err: TextError, lossy_step: bool, ready_at: Duration,
    ) -> CliResult<()> {
        let lane = slots[slot].as_mut().expect("ready slot");
        lane.guard.decoded_lossy |= lossy_step;
        let message = err.to_string();
        let nonfinite = message == "non-finite text logits";
        if nonfinite && lane.has_lossy_state() && self.trigger(slots, slot, Trigger::NonFinite, ready_at)? {
            return Ok(());
        }
        let lane = slots[slot].take().expect("ready slot");
        let line_no = lane.line_no;
        let reason = if nonfinite { "non_finite" } else { "decode" };
        self.fail_lane(lane, reason, format!("line {line_no}: {message}"))
    }

    /// Restart a failed snapshot from zero or close just the failed lane.
    fn recover_prefill(&mut self, slot: &mut Option<Lane<'model>>, error: TextError) -> CliResult<()> {
        let lane = slot.as_mut().expect("prefilling slot");
        let message = if error.is_snapshot_fault() && lane.snapshot.is_some() {
            match lane.restart_prefill() {
                Ok(()) => return Ok(()),
                Err(message) => message,
            }
        } else {
            error.to_string()
        };
        let line_no = lane.line_no;
        let lane = slot.take().expect("prefilling slot");
        self.fail_lane(lane, "prefill", format!("line {line_no}: {message}"))
    }

    /// Keep the session of a lane that finished its prefill until [`Self::release_due`] or the
    /// next admission, prefill step or idle run frees it. A session that shares deferred
    /// prefill state is freed at once.
    fn retire(&mut self, session: TextSession<'model>) {
        if session.prefill_cohort_id().is_none() {
            self.retired.retire(session);
        }
    }

    /// Free retired sessions before a decode step that can grow memory or runs under pressure.
    fn release_due(&mut self, model: &TextModel, slots: &[Option<Lane<'model>>]) {
        if self.retired.is_empty() {
            return;
        }
        let live = || slots.iter().flatten().filter(|lane| !lane.generation.ids.is_empty());
        let decoded = live().map(|lane| lane.generation.ids.len() > 1);
        let device = || model.retired_due(live().map(|lane| &lane.session));
        if let Some(reason) = text_engine::retired_due(decoded, device) {
            self.retired.release(reason);
        }
    }

    fn finish(
        &mut self,
        slot: usize,
        lane: Lane<'model>,
        reason: &'static str,
        ready_at: Duration,
    ) -> CliResult<()> {
        let Lane {
            id,
            line_no: _,
            admit_seq,
            warmup,
            return_token_ids,
            requested,
            mode,
            plan,
            external_draft_enabled,
            dflash2_verify_plan,
            guard,
            session,
            snapshot,
            input_tokens,
            admitted_at,
            generation,
            prefill_seconds,
            prefill_trace,
            decode_seconds,
            decode_share,
            mtp_draft: _,
            token_window,
            mut core,
        } = lane;
        if !warmup {
            if session.model().mtp_loaded() {
                self.stats.record_mtp(session.mtp_stats());
            }
            let dsv_copy = session.deepseek_copy_stats();
            self.stats.deepseek_copy_steps += dsv_copy.steps;
            self.stats.deepseek_copy_draft_steps += dsv_copy.draft_steps;
            self.stats.deepseek_copy_draft_tokens += dsv_copy.draft_tokens;
            self.stats.deepseek_copy_accepted += dsv_copy.accepted;
            self.stats.deepseek_copy_committed += dsv_copy.committed;
            let copy_stats = session.history_copy_stats();
            if let Some(copy) = copy_stats {
                self.stats.history_copy.steps += copy.steps;
                self.stats.history_copy.draft_tokens += copy.draft_tokens;
                self.stats.history_copy.accepted += copy.accepted;
                self.stats.history_copy.committed += copy.committed;
                if external_draft_enabled {
                    self.stats.dflash2_copy.steps += copy.steps;
                    self.stats.dflash2_copy.draft_tokens += copy.draft_tokens;
                    self.stats.dflash2_copy.accepted += copy.accepted;
                    self.stats.dflash2_copy.committed += copy.committed;
                }
            }
            let dsv_dspark = session.dspark_stats();
            self.stats.deepseek_dspark_loaded |= dsv_dspark.dspark_loaded;
            self.stats.deepseek_dspark_steps += dsv_dspark.steps;
            self.stats.deepseek_dspark_draft_tokens += dsv_dspark.draft_tokens;
            self.stats.deepseek_dspark_accepted += dsv_dspark.accepted;
            self.stats.deepseek_dspark_committed += dsv_dspark.committed;
            self.stats.deepseek_dspark_copy_short_circuits += dsv_dspark.copy_short_circuits;
            let copy_steps = copy_stats.map_or(0, |copy| copy.steps);
            self.stats.record_dflash2(external_draft_enabled.then(|| session.dflash2_stats()),
                                      admit_seq, &generation.ids, core.spec.temperature > 0.0);
            self.stats.dflash2_sampling_active |=
                external_draft_enabled && copy_steps > 0 && core.spec.temperature > 0.0;
            self.stats.dflash2_verify_plan = self.stats.dflash2_verify_plan | dflash2_verify_plan;
        }
        self.observer.finish(plan, &session);
        self.retire(session);
        let (first_token_s, last_token_s) = if let Some((first, last)) = token_window {
            (Some(first.as_secs_f64()), Some(last.as_secs_f64()))
        } else {
            (None, None)
        };
        let mut row = json!({
            "type":"request", "id":id, "slot":slot, "status":"completed", "stop_reason":reason,
            "input_tokens":input_tokens, "output_tokens":generation.ids.len(),
            "first_eos_index":generation.first_eos,
            "prefill_seconds":prefill_seconds, "decode_seconds":decode_seconds,
            "decode_ticks_by_width":decode_share.ticks_by_width,
            "decode_seconds_by_width":decode_share.seconds_by_width,
            "first_token_s":first_token_s, "last_token_s":last_token_s,
            "admitted_s":admitted_at.as_secs_f64(),
        });
        prefill_trace.report(&mut row);
        if return_token_ids {
            row["token_ids"] = json!(&generation.ids);
        }
        if warmup {
            row["warmup"] = json!(true);
        }
        if core.spec.temperature > 0.0 {
            row["seed"] = json!(core.spec.seed);
        }
        // Default auto/exact rows keep their qualified receipt shape.
        if requested != PrecisionMode::Auto {
            row["precision"] = json!(requested);
        }
        if let Some(snapshot) = snapshot {
            row["cached_tokens"] = json!(snapshot.cached_tokens);
        }
        if mode != requested {
            row["admitted_precision"] = json!(mode);
        }
        if external_draft_enabled {
            row["verify_plan_bits"] = json!(dflash2_verify_plan.bits());
            row["final_plan_bits"] = json!(plan.bits());
        }
        let committed_plan = if external_draft_enabled {
            dflash2_verify_plan
        } else {
            plan
        };
        if !committed_plan.is_exact() {
            row["plan"] = json!(committed_plan);
            row["plan_knobs"] = json!(committed_plan.names());
        }
        // Sentinel fields appear only when something happened, so clean receipts keep their shape.
        if !guard.triggers.is_empty() {
            row["sentinel_triggers"] = json!(guard.triggers);
        }
        if let Some(trigger) = guard.rewound_for {
            row["fallback"] = json!({"trigger": trigger, "rerun_plan": Plan::EXACT});
            self.sentinel.rerun_outcome(trigger, guard.rerun_triggered);
        }
        if guard.fallback_recommended {
            row["fallback_recommended"] = json!(true);
        }
        if guard.fallback_suppressed {
            row["fallback_suppressed"] = json!(true);
        }
        if self.sentinel.enabled() {
            self.sentinel
                .observe_finish(core.finish_in_reasoning(self.chat, &self.core, &generation.ids));
        }
        let terminal_ready_s =
            (!self.glm_terminal_requires_eos || reason == "eos").then(|| ready_at.as_secs_f64());
        if let Some(seconds) = terminal_ready_s {
            row["terminal_ready_s"] = json!(seconds);
        }
        if core.emit_output {
            let parsed = core.finished.take().or_else(|| {
                core.parser.take().map(|mut parser| {
                    let literal_stop = parser.hit_literal_stop();
                    let stop = match reason {
                        "eos" => StopReason::EndTurn,
                        "stop" => StopReason::StopSequence,
                        "tool_calls" => StopReason::ToolCalls,
                        _ => StopReason::MaxOutputTokens,
                    };
                    let outcome = parser.finish(core.stop_token, stop);
                    let events = parser.take_events();
                    (outcome, literal_stop, events)
                })
            });
            if let Some((outcome, literal_stop, mut events)) = parsed {
                row["output"] = json!({
                    "reasoning": outcome.reasoning, "content": outcome.content,
                    "tool_calls": outcome.tool_calls, "stop_reason": outcome.stop_reason,
                    "replay_segments": outcome.replay, "parse_errors": outcome.errors,
                });
                if literal_stop {
                    row["text"] = row["output"]["content"].clone();
                }
                if core.stream {
                    events.push(SemanticEvent::Completed {
                        output_tokens: generation.ids.len() as u64,
                        stop_reason: outcome.stop_reason,
                        replay_segments: outcome.replay,
                        tip_block_key: None,
                    });
                    self.send_events(&id, &mut core, events)?;
                }
            }
        }
        if let Some(constraint) = &core.constraint {
            row["output_complete"] = json!(constraint.accepting());
        }
        if let Some(pipe) = &mut self.comparison {
            let mut trace = json!({"id":id,"ids":generation.ids});
            if self.observe_margins {
                trace["margins"] = json!(generation.margins);
            }
            serde_json::to_writer(&mut *pipe, &trace)?;
            pipe.write_all(b"\n")?;
        } else if row.get("text").is_none() {
            row["text"] = json!(self.chat.tokenizer.decode(&generation.ids, true)?);
        }
        self.stats.completed += 1;
        self.emit(row)?;
        self.token_event(|| {
            let mut complete = json!({"event":"complete", "id":id});
            if let Some(seconds) = terminal_ready_s {
                complete["terminal_ready_s"] = json!(seconds);
            }
            complete
        })
    }

    fn accept_committed(
        &mut self, slots: &mut [Option<Lane<'model>>], slot: usize, tokens: &[u32],
        warmup: bool, ready_at: Duration, probabilities: Option<&[f32]>,
    ) -> CliResult<()> {
        for (row, &token) in tokens.iter().enumerate() {
            if let Some(probabilities) = probabilities {
                self.sentinel.observe_step(probabilities[row]);
            }
            self.stats.record_token(warmup);
            if !self.accept(slots, slot, token, None, ready_at)? {
                break;
            }
        }
        Ok(())
    }

    fn accept_mtp(
        &mut self, slots: &mut [Option<Lane<'model>>], slot: usize, step: MtpStep,
        lossy_step: bool, ready_at: Duration, probabilities: Option<&[f32]>,
    ) -> CliResult<()> {
        let lane = slots[slot].as_mut().expect("MTP lane");
        lane.guard.decoded_lossy |= lossy_step;
        if step.count == 0 {
            if lane.has_lossy_state() && self.trigger(slots, slot, Trigger::NonFinite, ready_at)? {
                return Ok(());
            }
            let lane = slots[slot].take().expect("MTP lane");
            let line_no = lane.line_no;
            return self.fail_lane(lane, "non_finite", format!("line {line_no}: non-finite MTP verification logits"));
        }
        lane.mtp_draft = step.proposal();
        let warmup = lane.warmup;
        self.accept_committed(slots, slot, step.committed(), warmup, ready_at, probabilities)
    }

    fn accept(
        &mut self,
        slots: &mut [Option<Lane<'model>>],
        slot: usize,
        token: u32,
        margin: Option<f32>,
        ready_at: Duration,
    ) -> CliResult<bool> {
        let lane = slots[slot].as_mut().expect("active slot");
        if lane.generation.ids.is_empty()
            && self.observe_seeds
            && let Some(pipe) = &mut self.comparison
        {
            serde_json::to_writer(&mut *pipe, &json!({"event":"seed", "id":lane.id}))?;
            pipe.write_all(b"\n")?;
        }
        let previous = lane.generation.ids.len();
        let mut stop = lane.generation.accept(token, &self.chat.eos_token_ids, margin);
        let pushed = lane.generation.ids.len() != previous;
        if pushed {
            // Grammar and parser follow every output token.
            match lane.core.observe(self.chat, token) {
                Ok(Step::StopAfterFirstCall) => {
                    if let Some(reason) = tool_call_stop_reason(lane.generation.ignore_eos) {
                        stop.get_or_insert(reason);
                    }
                }
                Ok(Step::Continue) => {}
                Err((reason, detail)) => {
                    let lane = slots[slot].take().expect("active slot");
                    let line_no = lane.line_no;
                    self.fail_lane(lane, reason, format!("line {line_no}: {detail}"))?;
                    return Ok(false);
                }
            }
            let events = if let Some(parser) = &mut lane.core.parser {
                // Non-streamed lanes only keep the final outcome.
                if let Some(reason) = literal_stop_reason(lane.generation.ignore_eos, parser.hit_literal_stop()) {
                    stop = Some(reason);
                }
                parser.take_events()
            } else {
                std::mem::take(&mut lane.core.think_events)
            };
            lane.guard.visible_stream.observe_events(&events);
            if lane.core.stream {
                lane.core.outbox.extend(events);
            }
        } else if stop.is_some() {
            lane.core.stop_token = Some(token);
        }
        let observable = lane.core.sealed || !lane.core.outbox.is_empty();
        if pushed {
            let window = lane.token_window.get_or_insert((ready_at, ready_at));
            window.1 = ready_at;
            self.token_event(|| json!({
                "event":"token", "id":lane.id, "index":previous, "token":token,
                "ready_s":ready_at.as_secs_f64()
            }))?;
        }
        if self.sentinel.enabled() {
            // Once visible tokens have been emitted, streaming contract forbids rewinding, so
            // release any held prefill frontier immediately instead of pinning recurrent handles.
            // A streamed lane seals before its first semantic event (reasoning included) leaves.
            if lane.guard.visible_stream.visible() || observable {
                if let Some(frontier) = lane.guard.frontier.take() {
                    let _ = lane.session.commit(frontier.savepoint);
                }
            } else if previous == 0 && stop.is_none() && self.sentinel.mode == SentinelMode::Active
                && lane.guard.frontier.is_none()
                && lane.guard.rewound_for.is_none()
            {
                // Without a frontier a trigger only marks `fallback_recommended`.
                if !lane.plan.for_decode().is_exact()
                    && let Ok(savepoint) = lane.session.savepoint()
                {
                    lane.guard.frontier = Some(Frontier {
                        savepoint,
                        ids: lane.generation.ids.len(),
                        margins: lane.generation.margins.len(),
                        first_eos: lane.generation.first_eos,
                    });
                }
            }
            if pushed && !lane.guard.repetition_seen
                && sentinel::repetition(&lane.generation.ids).is_some()
            {
                lane.guard.repetition_seen = true;
                if self.trigger(slots, slot, Trigger::Repetition, ready_at)? {
                    return Ok(false);
                }
            }
            let lane = slots[slot].as_mut().expect("active slot");
            if stop == Some("eos")
                && let Some(contract) = lane.guard.contract.clone()
            {
                lane.core.flush_for_contract(
                    lane.core.stop_token,
                    StopReason::EndTurn,
                    &mut lane.guard.visible_stream,
                );
                if !sentinel::contract_holds(&contract, lane.guard.visible_stream.text())
                    && self.trigger(slots, slot, Trigger::Contract, ready_at)?
                {
                    return Ok(false);
                }
            }
        }
        let lane = slots[slot].as_mut().expect("active slot");
        if !lane.core.outbox.is_empty() {
            lane.core.sealed = true;
            let events = std::mem::take(&mut lane.core.outbox);
            self.send_events(&lane.id, &mut lane.core, events)?;
        }
        if let Some(reason) = stop {
            self.finish(slot, slots[slot].take().expect("terminal slot"), reason, ready_at)?;
            return Ok(false);
        }
        Ok(true)
    }

    /// Queue `events` through the lane's credit-bounded emitter and drain it to the output
    /// (`{"type":"event","id":...,"event":{...}}` rows).
    fn send_events(&mut self, id: &str, core: &mut LaneCore, events: Vec<SemanticEvent>) -> CliResult<()> {
        for event in events {
            if let Err(event) = core.emitter.try_push(event) {
                // Out of credits: the consumer (this writer) catches up, then the event fits
                // (an empty queue admits any single event).
                self.drain_events(id, core)?;
                core.emitter.try_push(event).map_err(|_| io::Error::other("event queue refused an event"))?;
            }
        }
        self.drain_events(id, core)
    }

    fn drain_events(&mut self, id: &str, core: &mut LaneCore) -> CliResult<()> {
        while let Some(event) = core.emitter.pop() {
            self.emit(json!({"type":"event", "id":id, "event":event}))?;
        }
        Ok(())
    }

    fn fail_copy_decode(
        &mut self,
        slots: &mut [Option<Lane<'model>>],
        slot: usize,
        error: &TextError,
        plan: Plan,
        ready_at: Duration,
    ) -> CliResult<()> {
        let lane = slots[slot].as_mut().expect("ready slot");
        let rows = error.copy_nonfinite_rows();
        if rows.is_some() {
            lane.guard.decoded_lossy |= !plan.is_exact();
        }
        if rows.is_some() && lane.has_lossy_state()
            && self.trigger(slots, slot, Trigger::NonFinite, ready_at)?
        {
            return Ok(());
        }
        let lane = slots[slot].take().expect("ready slot");
        let nonfinite = rows.is_some() || error.is_dflash2_nonfinite()
            || error.to_string() == "non-finite Inkling 2 DSpark batch logits";
        let reason = if nonfinite { "non_finite" } else { "decode" };
        let line_no = lane.line_no;
        self.fail_lane(lane, reason, format!("line {line_no}: {error}"))
    }

    /// Apply the sentinel's decision. Returns true when the lane was rewound and the caller
    /// must stop handling the current token.
    fn trigger(
        &mut self,
        slots: &mut [Option<Lane<'model>>],
        slot: usize,
        trigger: Trigger,
        ready_at: Duration,
    ) -> CliResult<bool> {
        let lane = slots[slot].as_mut().expect("active slot");
        lane.guard.record(trigger);
        let facts = LaneFacts {
            lossy: lane.has_lossy_state(),
            rerun: lane.guard.rewound_for.is_some(),
            can_rewind: lane.guard.frontier.is_some() && !lane.guard.visible_stream.visible(),
            rerun_cost: lane.decode_seconds,
        };
        match self.sentinel.decide(trigger, facts, ready_at.as_secs_f64()) {
            Action::Record => Ok(false),
            Action::Recommend => {
                lane.guard.fallback_recommended = true;
                Ok(false)
            }
            Action::Suppress => {
                lane.guard.fallback_suppressed = true;
                Ok(false)
            }
            Action::Rewind => {
                self.rewind(slots, slot, trigger)?;
                Ok(true)
            }
        }
    }

    /// Roll a lossy lane back to its exact frontier and rerun it with `Plan::EXACT`. Only
    /// think tokens can have been streamed since the frontier.
    fn rewind(&mut self, slots: &mut [Option<Lane<'model>>], slot: usize, trigger: Trigger) -> CliResult<()> {
        let lane = slots[slot].as_mut().expect("active slot");
        let frontier = lane.guard.frontier.take().expect("rewind needs a frontier");
        let restored = lane.session.rollback(frontier.savepoint)
            .and_then(|()| lane.session.commit(frontier.savepoint))
            .and_then(|()| lane.session.set_plan(Plan::EXACT));
        if let Err(err) = restored {
            let lane = slots[slot].take().expect("active slot");
            let line_no = lane.line_no;
            return self.fail_lane(lane, "rewind", format!("line {line_no}: {err}"));
        }
        lane.plan = Plan::EXACT;
        lane.dflash2_verify_plan = Plan::EXACT;
        lane.mtp_draft = None;
        lane.generation.ids.truncate(frontier.ids);
        lane.generation.margins.truncate(frontier.margins);
        lane.generation.first_eos = frontier.first_eos;
        lane.guard.visible_stream = VisibleStream::new(lane.guard.contract.is_some());
        lane.guard.rewound_for = Some(trigger);
        lane.guard.decoded_lossy = false;
        lane.guard.repetition_seen = false;
        // Nothing was streamed since the frontier (a sent event seals it): replay the kept
        // tokens through fresh grammar and parser state.
        if let Err((reason, detail)) = lane.core.restart(self.chat, &lane.generation.ids) {
            let lane = slots[slot].take().expect("active slot");
            let line_no = lane.line_no;
            return self.fail_lane(lane, reason, format!("line {line_no}: {detail}"));
        }
        let (id, index) = (lane.id.clone(), frontier.ids);
        self.token_event(|| json!({"event":"rewind", "id":id, "index":index, "trigger":trigger}))
    }
}

enum Read {
    Request(Request),
    Pending,
    End,
}

/// Read the next valid request. Malformed, invalid and duplicate lines fail on the spot.
fn read_request(
    input: &mut Input,
    can_wait: bool,
    run: &mut Run<'_, '_, impl Observer>,
    seen: &mut HashSet<String>,
) -> CliResult<Read> {
    loop {
        let (line_no, line) = match input.next(can_wait) {
            Arrival::Line(line_no, line) => (line_no, line?),
            Arrival::Pending => return Ok(Read::Pending),
            Arrival::End => return Ok(Read::End),
        };
        if line.trim().is_empty() {
            continue;
        }
        let mut request = match serde_json::from_str::<Request>(&line) {
            Ok(request) => request,
            Err(err) => {
                run.fail(None, "request_json", format!("line {line_no}: {err}"))?;
                continue;
            }
        };
        request.line_no = line_no;
        if let Some(detail) = request.validation_error(Some(seen)) {
            run.fail(Some(&request.id), "invalid_or_duplicate_request", format!("line {line_no}: {detail}"))?;
            continue;
        }
        seen.insert(request.id.clone());
        return Ok(Read::Request(request));
    }
}

fn select_decode_tick_slots(
    active: &[(usize, Plan, bool)],
    rotation: &mut Rotation,
    (slot_count, observe_margins): (usize, bool),
    guard_nax: impl Fn(usize) -> bool,
    dflash2_ready: impl Fn(usize) -> (bool, bool),
) -> Option<(Plan, Vec<usize>, Vec<usize>)> {
    let raw_plans: Vec<Plan> = active.iter().map(|&(_, plan, special)| {
        if special { plan.for_sampled_decode() } else { plan }
    }).collect();
    let effective = precision::effective_decode_plans_with_nax_guard(&raw_plans, |i| {
        let slot = active[i].0;
        guard_nax(slot) && !(slot_count == 1 && !observe_margins
            && raw_plans[i] == Plan::DFLASH2_NAX_VERIFY && dflash2_ready(slot) == (true, true))
    });
    let plan = rotation.choose(&effective)?;
    let mut ready = Vec::with_capacity(active.len());
    let mut sampled = Vec::new();
    for (&(slot, _, special), &eff_plan) in active.iter().zip(&effective) {
        if eff_plan == plan {
            if special {
                sampled.push(slot);
            } else {
                ready.push(slot);
            }
        }
    }
    Some((plan, sampled, ready))
}

fn can_batch_sampled(kind: precision::ModelKind, plan: Plan, external_draft: bool) -> bool {
    // The sampled batch API uses serial decode for non-exact plans on these models.
    !external_draft
        && (plan.for_decode().is_exact()
            || !matches!(
                kind,
                precision::ModelKind::Inkling2
                    | precision::ModelKind::Ernie55
                    | precision::ModelKind::Bailing
                    | precision::ModelKind::NemoChonk
            ))
}

fn constrained_mtp_eligible(
    kind: precision::ModelKind,
    mtp_loaded: bool,
    plan: Plan,
    observe_margins: bool,
    supports_constrained_mtp: bool,
    remaining: usize,
    can_verify_mtp_pair: bool,
    mtp_ready: bool,
) -> bool {
    supports_constrained_mtp
        && text_engine::lane_mtp(kind, mtp_loaded, plan, !observe_margins)
        && remaining >= 2
        && can_verify_mtp_pair
        && mtp_ready
}

#[allow(clippy::too_many_arguments)]
fn sampled_mtp_eligible(
    kind: precision::ModelKind,
    mtp_loaded: bool,
    model_supports_sampled_mtp: bool,
    plan: Plan,
    observe_margins: bool,
    mode: PrecisionMode,
    spec: &SamplingSpec,
    external_draft: bool,
    remaining: usize,
    can_verify_mtp_pair: bool,
    mtp_ready: bool,
) -> bool {
    model_supports_sampled_mtp
        && !external_draft
        && text_engine::lane_mtp(kind, mtp_loaded, plan, !observe_margins)
        && plan.for_sampled_decode().for_decode().is_exact()
        && mode.allows_certified_defaults()
        && spec.temperature.is_finite()
        && spec.temperature > 0.0
        && spec.presence_penalty.is_finite()
        && remaining >= 2
        && can_verify_mtp_pair
        && mtp_ready
}

#[derive(Debug, Default, PartialEq, Eq)]
struct SampledMtpPlan {
    solo: Option<usize>,
    batched: Vec<usize>,
    fallback: Vec<usize>,
}

fn partition_sampled_mtp_slots(
    sampled: Vec<usize>,
    mut is_eligible: impl FnMut(usize) -> bool,
    mut is_constrained: impl FnMut(usize) -> bool,
) -> SampledMtpPlan {
    let mut eligible = Vec::new();
    let mut fallback = Vec::new();
    for slot in sampled {
        if is_eligible(slot) {
            eligible.push(slot);
        } else {
            fallback.push(slot);
        }
    }
    if eligible.len() == 1 && fallback.is_empty() {
        return SampledMtpPlan {
            solo: eligible.pop(),
            batched: Vec::new(),
            fallback,
        };
    }
    if eligible.len() >= 2 {
        let mut unconstrained = Vec::with_capacity(eligible.len());
        for slot in eligible {
            if is_constrained(slot) {
                fallback.push(slot);
            } else {
                unconstrained.push(slot);
            }
        }
        if unconstrained.len() >= 2 {
            fallback.sort_unstable();
            return SampledMtpPlan {
                solo: None,
                batched: unconstrained,
                fallback,
            };
        }
        if unconstrained.len() == 1 && fallback.is_empty() {
            return SampledMtpPlan {
                solo: unconstrained.pop(),
                batched: Vec::new(),
                fallback,
            };
        }
        fallback.extend(unconstrained);
    } else {
        fallback.extend(eligible);
    }
    fallback.sort_unstable();
    SampledMtpPlan {
        solo: None,
        batched: Vec::new(),
        fallback,
    }
}

#[derive(Debug, PartialEq, Eq)]
enum SampledMtpOutcome {
    Commit(MtpStep),
    Fallback,
    Fail,
}

fn classify_sampled_mtp_outcome(
    outcome: Result<MtpStep, bool>,
    decode_ready: bool,
    interrupted: bool,
) -> SampledMtpOutcome {
    match outcome {
        Ok(step) if step.count > 0 => SampledMtpOutcome::Commit(step),
        Ok(_) => SampledMtpOutcome::Fallback,
        Err(err_interrupted) if !err_interrupted && decode_ready && !interrupted => {
            SampledMtpOutcome::Fallback
        }
        Err(_) => SampledMtpOutcome::Fail,
    }
}

fn split_constrained_ready_slots(
    ready: Vec<usize>,
    mut is_constrained: impl FnMut(usize) -> bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut constrained = Vec::new();
    let mut unconstrained = Vec::new();
    for slot in ready {
        if is_constrained(slot) {
            constrained.push(slot);
        } else {
            unconstrained.push(slot);
        }
    }
    (constrained, unconstrained)
}

fn decode_tick<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<bool> {
    // Lanes with different plans decode in plan groups that alternate 1:1 per tick.
    let active: Vec<(usize, Plan, bool)> = slots
        .iter()
        .enumerate()
        .filter_map(|(slot, lane)| {
            let lane = lane.as_ref()?;
            let can_constrained_mtp = constrained_mtp_eligible(
                model.kind(),
                model.mtp_loaded(),
                lane.plan,
                run.observe_margins,
                lane.core.supports_constrained_mtp(model.kind()),
                lane.generation.limit.saturating_sub(lane.generation.ids.len()),
                lane.session.can_verify_mtp_pair(),
                lane.session.mtp_ready(),
            );
            let sampled_single = lane.core.special
                && !lane.can_decode_dflash2(run.observe_margins)
                && !can_constrained_mtp;
            (!lane.generation.ids.is_empty()).then_some((slot, lane.plan, sampled_single))
        })
        .collect();
    let observe_margins = run.observe_margins;
    let selected = select_decode_tick_slots(
        &active, &mut run.rotation, (slots.len(), observe_margins),
        |slot| slots[slot].as_ref().expect("ready slot").session.guards_nax_width(),
        |slot| {
            let lane = slots[slot].as_ref().expect("ready slot");
            (lane.external_draft_enabled, lane.can_decode_dflash2(false))
        },
    );
    let Some((plan, sampled, mut ready)) = selected else {
        return Ok(false);
    };
    let sampled_mtp = partition_sampled_mtp_slots(
        sampled,
        |slot| {
            let lane = slots[slot].as_ref().expect("ready slot");
            sampled_mtp_eligible(
                model.kind(),
                model.mtp_loaded(),
                model.supports_sampled_mtp(),
                plan,
                run.observe_margins,
                lane.mode,
                &lane.core.spec,
                lane.external_draft_enabled || lane.session.dflash2_active(),
                lane.generation.limit.saturating_sub(lane.generation.ids.len()),
                lane.session.can_verify_mtp_pair(),
                lane.session.mtp_ready(),
            )
        },
        |slot| slots[slot].as_ref().expect("ready slot").core.constraint.is_some(),
    );
    if let Some(slot) = sampled_mtp.solo {
        decode_mtp_sampled(slots, slot, run)?;
    }
    for chunk in sampled_mtp.batched.chunks(scheduler::MAX_PREFILL_LANES) {
        if chunk.len() >= 2 {
            decode_mtp_sampled_batch(model, slots, chunk, run)?;
        } else {
            decode_mtp_sampled(slots, chunk[0], run)?;
        }
    }
    let sampled = sampled_mtp.fallback;
    for &slot in &sampled {
        if let Some(lane) = slots[slot].as_mut() {
            lane.mtp_draft = None;
        }
    }
    let (sampled_copy, sampled): (Vec<_>, Vec<_>) = if model.supports_sampled_copy() {
        sampled.into_iter().partition(|&slot| {
            let lane = slots[slot].as_ref().expect("ready slot");
            let remaining = lane.generation.limit.saturating_sub(lane.generation.ids.len());
            can_use_sampled_copy(
                model.kind(),
                run.observe_margins,
                lane.mode,
                lane.session.decode_plan_for_width(1).for_sampled_decode().for_decode(),
                lane.core.constraint.is_some(),
                lane.core.mask().is_some(),
                &lane.core.spec,
                remaining,
                lane.session.copy_sampled_ready(),
            )
        })
    } else {
        (Vec::new(), sampled)
    };
    for chunk in sampled_copy.chunks(scheduler::MAX_PREFILL_LANES) {
        if chunk.len() >= 2 {
            decode_copy_sampled_batch(model, slots, chunk, run)?;
        } else {
            decode_sampled(slots, chunk[0], run)?;
        }
    }
    let (batched, serial): (Vec<_>, Vec<_>) = sampled.into_iter().partition(|&slot| {
        let lane = slots[slot].as_ref().expect("ready slot");
        can_batch_sampled(
            model.kind(),
            lane.session.plan(),
            lane.external_draft_enabled || lane.session.dflash2_active(),
        )
    });
    let decode_width = scheduler::decode_width(model.kind());
    for group in batched.chunks(decode_width) {
        if let [slot] = group {
            decode_sampled(slots, *slot, run)?;
        } else {
            decode_sampled_group(model, slots, group, run)?;
        }
    }
    for slot in serial {
        decode_sampled(slots, slot, run)?;
    }
    if model.dflash2_loaded() && plan.allows_single_dflash2(model.kind()) && !run.observe_margins {
        let mut plain = Vec::new();
        let mut dflash = Vec::new();
        for slot in ready {
            let lane = slots[slot].as_ref().expect("ready slot");
            if lane.can_decode_dflash2(run.observe_margins) {
                dflash.push(slot);
            } else {
                plain.push(slot);
            }
        }
        if model.kind() == precision::ModelKind::Qwen27 {
            let mut batch_ready = Vec::new();
            let mut fallback = Vec::new();
            for slot in dflash {
                let lane = slots[slot].as_ref().expect("ready slot");
                if lane.core.constraint.is_none()
                    && lane.session.dflash2_has_draft()
                    && lane.generation.limit - lane.generation.ids.len() >= 2
                    && lane.session.context_left() >= 2
                {
                    batch_ready.push(slot);
                } else {
                    fallback.push(slot);
                }
            }
            for chunk in batch_ready.chunks(4) {
                decode_dflash2_qwen27_batch(model, slots, chunk, plan, run)?;
            }
            for slot in fallback {
                decode_dflash2_step(slots, slot, run)?;
            }
        } else if matches!(
            model.kind(),
            precision::ModelKind::FlashNext | precision::ModelKind::Qwen4Moe35B
        ) {
            let (batch_ready, fallback) = partition_flash_dflash2_batch_slots(dflash, |slot| {
                let lane = slots[slot].as_ref().expect("ready slot");
                lane.core.constraint.is_none()
                    && lane.session.dflash2_has_draft()
                    && lane.generation.limit - lane.generation.ids.len() >= 2
                    && lane.session.context_left() >= 2
            });
            for chunk in batch_ready.chunks(4) {
                if chunk.len() >= 2 {
                    decode_dflash2_batch(slots, chunk, plan, run, |inputs| {
                        model.dflash2_verify_flash_batch(inputs)
                    })?;
                } else {
                    decode_dflash2_step(slots, chunk[0], run)?;
                }
            }
            for slot in fallback {
                decode_dflash2_step(slots, slot, run)?;
            }
        } else if model.kind() == precision::ModelKind::Inkling2 {
            let (batch_ready, fallback) = partition_flash_dflash2_batch_slots(dflash, |slot| {
                let lane = slots[slot].as_ref().expect("ready slot");
                lane.core.constraint.is_none()
                    && lane.generation.limit - lane.generation.ids.len() >= 2
                    && lane.session.context_left() >= 2
            });
            for chunk in batch_ready.chunks(4) {
                if chunk.len() >= 2 {
                    decode_dflash2_batch(slots, chunk, plan, run, |inputs| {
                        model.dflash2_verify_inkling2_batch(inputs)
                    })?;
                } else {
                    decode_dflash2_step(slots, chunk[0], run)?;
                }
            }
            for slot in fallback {
                decode_dflash2_step(slots, slot, run)?;
            }
        } else {
            for slot in dflash {
                decode_dflash2_step(slots, slot, run)?;
            }
        }
        ready = plain;
    }
    if text_engine::lane_mtp(model.kind(), model.mtp_loaded(), plan, !run.observe_margins) {
        // Each MTP lane verifies its own two rows. Lanes off their head timeline
        // after a rollback or on their final token decode plainly.
        let mut plain = Vec::new();
        let mut verify = Vec::new();
        let mut verify_constrained = Vec::new();
        for slot in ready {
            let lane = slots[slot].as_mut().expect("ready slot");
            let generation = &lane.generation;
            if generation.limit - generation.ids.len() >= 2
                && lane.session.can_verify_mtp_pair()
                && lane.session.mtp_ready()
            {
                if lane.core.constraint.is_some() {
                    verify_constrained.push(slot);
                } else {
                    verify.push(slot);
                }
            } else {
                lane.mtp_draft = None;
                plain.push(slot);
            }
        }
        for chunk in verify.chunks(scheduler::MAX_PREFILL_LANES) {
            if chunk.len() >= 2 {
                // Lanes verify their pairs together: 2W trunk rows in one pass.
                decode_mtp_batch(model, slots, chunk, plan, run)?;
            } else {
                decode_mtp_greedy(slots, chunk[0], run)?;
            }
        }
        for slot in verify_constrained {
            decode_mtp_greedy(slots, slot, run)?;
        }
        ready = plain;
    }
    // Never let a grammar-constrained lane fall through into unconstrained copy/plain decode.
    let (constrained_fallback, unconstrained_ready) = split_constrained_ready_slots(ready, |slot| {
        slots[slot]
            .as_ref()
            .is_some_and(|lane| lane.core.constraint.is_some())
    });
    for slot in constrained_fallback {
        decode_sampled(slots, slot, run)?;
    }
    ready = unconstrained_ready;
    if ready.len() == 1 && !run.observe_margins {
        let slot = ready[0];
        let can_copy = slots[slot].as_ref().is_some_and(|lane| {
            lane.generation.limit - lane.generation.ids.len() >= 2
                && lane.session.copy_ready()
        });
        if can_copy {
            decode_copy(slots, slot, run)?;
            return Ok(true);
        }
    }
    // VESPERFORGE_DSV41_COPY_BATCH=0 runs the ordinary decode path for comparison on DeepSeek.
    let copy_batch = ready.len() >= 2
        && !run.observe_margins
        && match model.kind() {
            precision::ModelKind::DeepSeek41 => {
                std::env::var_os("VESPERFORGE_DSV41_COPY_BATCH").as_deref()
                    != Some(std::ffi::OsStr::new("0"))
            }
            precision::ModelKind::Inkling2 | precision::ModelKind::Ernie55 => true,
            _ => false,
        };
    for group in ready.chunks(decode_width) {
        if copy_batch
            && group.len() >= 2
            && group.iter().any(|&slot| {
                slots[slot].as_ref().is_some_and(|lane| {
                    lane.generation.limit - lane.generation.ids.len() >= 2
                        && lane.session.copy_ready()
                })
            })
        {
            decode_copy_batch(model, slots, group, run)?;
        } else {
            decode_group(model, slots, group, plan, run)?;
        }
    }
    Ok(true)
}

fn committed_dflash2_plan(plan: Plan, qmv_before: Option<u64>, qmv_after: impl FnOnce() -> u64) -> Plan {
    plan.exercised_dflash2(qmv_before.is_some_and(|before| qmv_after() > before))
}

fn select_dflash2_qmv_verify_calls(width: usize, narrow_8: u64, wide: u64) -> u64 {
    if width <= 1 { narrow_8 } else { wide }
}

fn dflash2_qmv_verify_calls(width: usize) -> u64 {
    select_dflash2_qmv_verify_calls(
        width,
        vesperforge::text::nax_verify_qmv_calls_by_width()[8],
        vesperforge::text::nax_verify_qmv_wide_calls(),
    )
}

fn decode_dflash2_qwen27_batch<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    ready: &[usize],
    plan: Plan,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let mut batch_slots = Vec::with_capacity(ready.len());
    let mut inputs = Vec::with_capacity(ready.len());
    for (slot, lane) in slots.iter_mut().enumerate() {
        if !ready.contains(&slot) {
            continue;
        }
        let lane = lane.as_mut().expect("ready slot");
        let token = *lane.generation.ids.last().expect("decode input token");
        let remaining = lane.generation.limit - lane.generation.ids.len();
        batch_slots.push(slot);
        inputs.push((&mut lane.session, token, remaining, &lane.core.spec));
    }
    let width = inputs.len();
    if width == 0 {
        return Ok(());
    }
    let start = Instant::now();
    let mut plan = plan;
    let qmv_before = plan.contains(Plan::C_VERIFY_NAX_QMV)
        .then(|| dflash2_qmv_verify_calls(width));
    let mut result = model.dflash2_verify_qwen27_batch(&mut inputs);
    let retry_exact = plan.intersects(Plan::DFLASH2_NAX_VERIFY)
        && result.as_ref().is_err_and(|err| err.is_nonfinite_mtp_logits());
    if retry_exact {
        for (session, _, _, _) in &mut inputs {
            session.set_plan(Plan::EXACT)?;
        }
        plan = Plan::EXACT;
        result = model.dflash2_verify_qwen27_batch(&mut inputs);
    }
    drop(inputs);
    if retry_exact {
        for &slot in &batch_slots {
            let lane = slots[slot].as_mut().expect("ready slot");
            lane.plan = Plan::EXACT;
            lane.guard.record(Trigger::NonFinite);
        }
    }
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    let ready_at = finished - run.started;
    match result {
        Ok(steps) => {
            let committed_plan = committed_dflash2_plan(plan, qmv_before,
                || dflash2_qmv_verify_calls(width));
            let timed = batch_slots
                .iter()
                .any(|&slot| !slots[slot].as_ref().expect("ready slot").warmup);
            run.stats.record_decode(width, elapsed, timed);
            for (&slot, step) in batch_slots.iter().zip(steps) {
                let lane = slots[slot].as_mut().expect("ready slot");
                lane.guard.decoded_lossy |= !committed_plan.for_decode().is_exact();
                if step.nonfinite {
                    if !lane.plan.is_exact() && run.trigger(slots, slot, Trigger::NonFinite, ready_at)? {
                        continue;
                    }
                    let lane = slots[slot].take().expect("ready slot");
                    let line_no = lane.line_no;
                    run.fail_lane(lane, "decode", format!("line {line_no}: non-finite dflash2 decode step"))?;
                    continue;
                }
                lane.record_decode(width, elapsed);
                let warmup = lane.warmup;
                lane.dflash2_verify_plan = lane.dflash2_verify_plan | committed_plan;
                run.accept_committed(slots, slot, step.committed(), warmup, ready_at, None)?;
            }
        }
        Err(err) => {
            let msg = err.to_string();
            for &slot in &batch_slots {
                let lane = slots[slot].take().expect("ready slot");
                let line_no = lane.line_no;
                run.fail_lane(lane, "decode", format!("line {line_no}: {msg}"))?;
            }
        }
    }
    Ok(())
}

fn partition_flash_dflash2_batch_slots(
    dflash: Vec<usize>,
    mut eligible: impl FnMut(usize) -> bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut batch_ready = Vec::new();
    let mut fallback = Vec::new();
    for slot in dflash {
        if eligible(slot) {
            batch_ready.push(slot);
        } else {
            fallback.push(slot);
        }
    }
    if batch_ready.len() < 2 {
        fallback.extend(batch_ready);
        return (Vec::new(), fallback);
    }
    (batch_ready, fallback)
}

fn decode_dflash2_batch<'model>(
    slots: &mut [Option<Lane<'model>>],
    ready: &[usize],
    plan: Plan,
    run: &mut Run<'_, 'model, impl Observer>,
    verify: impl FnOnce(
        &mut [(&mut TextSession<'model>, u32, usize, &SamplingSpec)],
    ) -> Result<Vec<DFlash2Step>, TextError>,
) -> CliResult<()> {
    let mut batch_slots = Vec::with_capacity(ready.len());
    let mut inputs = Vec::with_capacity(ready.len());
    for (slot, lane) in slots.iter_mut().enumerate() {
        if !ready.contains(&slot) {
            continue;
        }
        let lane = lane.as_mut().expect("ready slot");
        let token = *lane.generation.ids.last().expect("decode input token");
        let remaining = lane.generation.limit - lane.generation.ids.len();
        batch_slots.push(slot);
        inputs.push((&mut lane.session, token, remaining, &lane.core.spec));
    }
    let width = inputs.len();
    if width == 0 {
        return Ok(());
    }
    let start = Instant::now();
    let result = verify(&mut inputs);
    drop(inputs);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    let ready_at = finished - run.started;
    match result {
        Ok(steps) => {
            let timed = batch_slots
                .iter()
                .any(|&slot| !slots[slot].as_ref().expect("ready slot").warmup);
            run.stats.record_decode(width, elapsed, timed);
            for (&slot, step) in batch_slots.iter().zip(steps) {
                let lane = slots[slot].as_mut().expect("ready slot");
                lane.guard.decoded_lossy |= !plan.for_decode().is_exact();
                if step.nonfinite {
                    if !lane.plan.is_exact() && run.trigger(slots, slot, Trigger::NonFinite, ready_at)? {
                        continue;
                    }
                    let lane = slots[slot].take().expect("ready slot");
                    let line_no = lane.line_no;
                    run.fail_lane(
                        lane,
                        "decode",
                        format!("line {line_no}: non-finite dflash2 decode step"),
                    )?;
                    continue;
                }
                lane.record_decode(width, elapsed);
                let warmup = lane.warmup;
                lane.dflash2_verify_plan = lane.dflash2_verify_plan | plan;
                run.accept_committed(slots, slot, step.committed(), warmup, ready_at, None)?;
            }
        }
        Err(err) => {
            let msg = err.to_string();
            for &slot in &batch_slots {
                let lane = slots[slot].take().expect("ready slot");
                let line_no = lane.line_no;
                run.fail_lane(lane, "decode", format!("line {line_no}: {msg}"))?;
            }
        }
    }
    Ok(())
}

fn decode_dflash2_step<'model>(
    slots: &mut [Option<Lane<'model>>],
    slot: usize,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let lane = slots[slot].as_mut().expect("ready slot");
    let token = *lane.generation.ids.last().expect("decode input token");
    let remaining = lane.generation.limit - lane.generation.ids.len();
    let lossy_plan = !lane.plan.for_decode().is_exact();
    let previous_verify_steps = lossy_plan.then(|| {
        lane.session.dflash2_stats().verify_steps
            .saturating_add(lane.session.history_copy_stats().map_or(0, |copy| copy.steps))
    });
    let qmv_before = lane.plan.contains(Plan::C_VERIFY_NAX_QMV)
        .then(|| vesperforge::text::nax_verify_qmv_calls_by_width()[8]);
    let start = Instant::now();
    let result = if let Some(constraint) = lane.core.constraint.as_ref() {
        let mut working = constraint.clone();
        lane.session
            .dflash2_verify_step_constrained(token, remaining, &lane.core.spec, &mut working)
    } else {
        lane.session.dflash2_verify_step(token, remaining, &lane.core.spec)
    };
    let result = if lane.plan.intersects(Plan::DFLASH2_NAX_VERIFY)
        && result.as_ref().is_err_and(|err| err.is_dflash2_nonfinite())
    {
        lane.session.set_plan(Plan::EXACT)?;
        lane.plan = Plan::EXACT;
        lane.guard.record(Trigger::NonFinite);
        if let Some(constraint) = lane.core.constraint.as_ref() {
            let mut working = constraint.clone();
            lane.session
                .dflash2_verify_step_constrained(token, remaining, &lane.core.spec, &mut working)
        } else {
            lane.session.dflash2_verify_step(token, remaining, &lane.core.spec)
        }
    } else {
        result
    };
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    let ready_at = finished - run.started;
    match result {
        Ok(step) => {
            lane.record_decode(1, elapsed);
            let warmup = lane.warmup;
            lane.guard.decoded_lossy |= lane.plan.contains(Plan::C_VERIFY_NAX_SDPA)
                && !lane.plan.contains(Plan::C_VERIFY_NAX_QMV);
            if !lane.plan.for_decode().is_exact()
                && previous_verify_steps.is_some_and(|steps| {
                    lane.session.dflash2_stats().verify_steps
                        .saturating_add(lane.session.history_copy_stats().map_or(0, |copy| copy.steps))
                        > steps
                })
            {
                let committed_plan = committed_dflash2_plan(lane.plan, qmv_before,
                    || vesperforge::text::nax_verify_qmv_calls_by_width()[8]);
                lane.guard.decoded_lossy |= !committed_plan.is_exact();
                lane.dflash2_verify_plan = lane.dflash2_verify_plan | committed_plan;
            }
            run.stats.record_decode(1, elapsed, !warmup);
            run.accept_committed(slots, slot, step.committed(), warmup, ready_at, None)?;
        }
        Err(err) => {
            if !lane.plan.for_decode().is_exact() && err.is_dflash2_nonfinite() {
                lane.guard.decoded_lossy = true;
                if run.trigger(slots, slot, Trigger::NonFinite, ready_at)? {
                    return Ok(());
                }
            }
            let lane = slots[slot].take().expect("ready slot");
            let line_no = lane.line_no;
            run.fail_lane(lane, "decode", format!("line {line_no}: {err}"))?;
        }
    }
    Ok(())
}

fn decode_mtp_batch<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    verify: &[usize],
    effective_plan: Plan,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let start = Instant::now();
    // A lane drafts on its own only on its first step; later drafts come from verification.
    // Bailing NextN drafts across active lanes in one batched pass.
    let mut ready = Vec::with_capacity(verify.len());
    if model.kind() == precision::ModelKind::Bailing {
        let mut need_draft = Vec::with_capacity(verify.len());
        for &slot in verify {
            let lane = slots[slot].as_mut().expect("ready slot");
            let token = *lane.generation.ids.last().expect("decode input token");
            if let Some(draft) = lane.mtp_draft.take() {
                ready.push((slot, token, draft));
            } else {
                need_draft.push((slot, token));
            }
        }
        if !need_draft.is_empty() {
            let mut draft_inputs: Vec<_> = slots.iter_mut().enumerate()
                .filter_map(|(slot, lane)| {
                    let &(_, token) = need_draft.iter().find(|(s, _)| *s == slot)?;
                    Some((&mut lane.as_mut().expect("ready slot").session, token))
                })
                .collect();
            let drafted = model.mtp_draft_batch(&mut draft_inputs);
            drop(draft_inputs);
            match drafted {
                Ok(drafts) => {
                    for ((slot, token), draft) in need_draft.into_iter().zip(drafts) {
                        ready.push((slot, token, draft));
                    }
                    ready.sort_by_key(|&(slot, _, _)| slot);
                }
                Err(err) => {
                    let msg = err.to_string();
                    for (slot, _) in need_draft {
                        let lane = slots[slot].take().expect("ready slot");
                        let line_no = lane.line_no;
                        run.fail_lane(lane, "decode", format!("line {line_no}: {msg}"))?;
                    }
                }
            }
        }
    } else {
        for &slot in verify {
            let lane = slots[slot].as_mut().expect("ready slot");
            let token = *lane.generation.ids.last().expect("decode input token");
            match lane.mtp_draft.take().map_or_else(|| lane.session.mtp_draft(token), Ok) {
                Ok(draft) => ready.push((slot, token, draft)),
                Err(err) => {
                    let lane = slots[slot].take().expect("ready slot");
                    let line_no = lane.line_no;
                    run.fail_lane(lane, "decode", format!("line {line_no}: {err}"))?;
                }
            }
        }
    }
    let observe_history = ready.iter().any(|&(slot, _, _)| {
        let lane = slots[slot].as_ref().expect("ready slot");
        lane.has_lossy_state() && lane.guard.rewound_for.is_none()
    });
    let mut inputs: Vec<_> = slots.iter_mut().enumerate()
        .filter_map(|(slot, lane)| {
            let &(_, token, draft) = ready.iter().find(|(s, _, _)| *s == slot)?;
            let lane = lane.as_mut().expect("ready slot");
            let remaining = lane.generation.limit - lane.generation.ids.len();
            Some((&mut lane.session, token, draft, remaining))
        })
        .collect();
    let width = inputs.len();
    if width == 0 {
        return Ok(());
    }
    let lossy_step = !effective_plan
        .for_active_decode_width(width, inputs[0].0.guards_nax_width()).for_decode().is_exact();
    let observe = run.sentinel.enabled() && model.supports_observed_mtp() && (lossy_step || observe_history);
    let mut probabilities = observe.then(|| vec![[0.0; MTP_VERIFY_ROWS]; width]);
    let result = model.mtp_verify_batch_observed(&mut inputs, probabilities.as_deref_mut());
    drop(inputs);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    // `inputs` followed slot order; `ready` is in slot order too.
    match result {
        Ok(steps) => {
            let timed = ready.iter().any(|&(slot, _, _)| !slots[slot].as_ref().expect("ready slot").warmup);
            run.stats.record_decode(width, elapsed, timed);
            for (i, ((slot, _, _), step)) in ready.iter().copied().zip(steps).enumerate() {
                slots[slot].as_mut().expect("ready slot").record_decode(width, elapsed);
                run.accept_mtp(slots, slot, step, lossy_step, finished - run.started,
                               probabilities.as_ref().map(|rows| rows[i].as_slice()))?;
            }
        }
        Err(err) => {
            let msg = err.to_string();
            for (slot, _, _) in ready {
                let lane = slots[slot].take().expect("ready slot");
                let line_no = lane.line_no;
                run.fail_lane(lane, "decode", format!("line {line_no}: {msg}"))?;
            }
        }
    }
    Ok(())
}

fn decode_mtp_greedy<'model>(
    slots: &mut [Option<Lane<'model>>],
    slot: usize,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let lane = slots[slot].as_mut().expect("ready slot");
    let token = *lane.generation.ids.last().expect("decode input token");
    let start = Instant::now();
    let remaining = lane.generation.limit - lane.generation.ids.len();
    let lossy_step = !lane.session.decode_plan_for_width(1).for_decode().is_exact();
    let has_constraint = lane.core.constraint.is_some();
    let observe = !has_constraint
        && run.sentinel.enabled()
        && lane.session.model().supports_observed_mtp()
        && (lossy_step || (lane.has_lossy_state() && lane.guard.rewound_for.is_none()));
    let mut probabilities = [0.0; MTP_VERIFY_ROWS];
    let draft = lane.mtp_draft.take().map_or_else(|| lane.session.mtp_draft(token), Ok);
    let result = draft.and_then(|draft| {
        if let Some(constraint) = lane.core.constraint.as_ref() {
            let mut working = constraint.clone();
            lane.session
                .mtp_verify_constrained(token, draft, remaining, &mut working)
        } else {
            lane.session
                .mtp_verify_observed(token, draft, remaining, observe.then_some(&mut probabilities))
        }
    });
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    match result {
        Ok(step) => {
            lane.record_decode(1, elapsed);
            run.stats.record_decode(1, elapsed, !lane.warmup);
            run.accept_mtp(slots, slot, step, lossy_step, finished - run.started,
                           observe.then_some(probabilities.as_slice()))?;
        }
        Err(err) => {
            let lane = slots[slot].take().expect("ready slot");
            let line_no = lane.line_no;
            run.fail_lane(lane, "decode", format!("line {line_no}: {err}"))?;
        }
    }
    Ok(())
}

fn decode_mtp_sampled<'model>(
    slots: &mut [Option<Lane<'model>>],
    slot: usize,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let lane = slots[slot].as_mut().expect("ready slot");
    let token = *lane.generation.ids.last().expect("decode input token");
    let remaining = lane.generation.limit - lane.generation.ids.len();
    let lossy_step = !lane.session.decode_plan_for_width(1).for_sampled_decode().for_decode().is_exact();
    let mask = lane.core.mask();
    let start = Instant::now();
    let draft = match lane.mtp_draft.take() {
        Some(draft) => Ok(draft),
        None => lane
            .session
            .mtp_draft_sampled(token, &lane.core.spec, mask.as_ref().map(|m| m.words.as_slice())),
    };
    let result = draft.and_then(|draft| {
        let mut working = lane.core.constraint.clone();
        lane.session
            .mtp_verify_sampled(token, draft, remaining, &lane.core.spec, working.as_mut())
    });
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    match result {
        Ok(step) if step.count > 0 => {
            lane.record_decode(1, elapsed);
            run.stats.record_decode(1, elapsed, !lane.warmup);
            run.accept_mtp(slots, slot, step, lossy_step, finished - run.started, None)?;
        }
        Ok(_) => {
            lane.mtp_draft = None;
            decode_sampled(slots, slot, run)?;
        }
        Err(err) => {
            lane.mtp_draft = None;
            if !err.is_interrupted() && lane.session.is_decode_ready() {
                decode_sampled(slots, slot, run)?;
            } else {
                run.fail_sampled_decode(slots, slot, err, lossy_step, finished - run.started)?;
            }
        }
    }
    Ok(())
}

fn decode_mtp_sampled_batch<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    verify: &[usize],
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let start = Instant::now();
    let mut ready = Vec::with_capacity(verify.len());
    let mut fallback = Vec::new();
    for &slot in verify {
        let lane = slots[slot].as_mut().expect("ready slot");
        let token = *lane.generation.ids.last().expect("decode input token");
        let draft = match lane.mtp_draft.take() {
            Some(draft) => Ok(draft),
            None => lane.session.mtp_draft_sampled(token, &lane.core.spec, None),
        };
        match draft {
            Ok(draft) => ready.push((slot, token, draft)),
            Err(err) => {
                lane.mtp_draft = None;
                let lossy_step = !lane
                    .session
                    .decode_plan_for_width(1)
                    .for_sampled_decode()
                    .for_decode()
                    .is_exact();
                if !err.is_interrupted()
                    && lane.session.is_decode_ready()
                    && !vesperforge::signal::interrupted()
                {
                    fallback.push(slot);
                } else {
                    let ready_at = Instant::now() - run.started;
                    run.fail_sampled_decode(slots, slot, err, lossy_step, ready_at)?;
                }
            }
        }
    }
    if ready.len() == 1 {
        let (slot, _, draft) = ready[0];
        if let Some(lane) = slots[slot].as_mut() {
            lane.mtp_draft = Some(draft);
        }
        decode_mtp_sampled(slots, slot, run)?;
        for slot in fallback {
            decode_sampled(slots, slot, run)?;
        }
        return Ok(());
    }
    if ready.is_empty() {
        for slot in fallback {
            decode_sampled(slots, slot, run)?;
        }
        return Ok(());
    }
    ready.sort_unstable_by_key(|&(slot, _, _)| slot);
    let mut inputs = Vec::with_capacity(ready.len());
    for (slot, lane) in slots.iter_mut().enumerate() {
        let Some(&(_, token, draft)) = ready.iter().find(|(s, _, _)| *s == slot) else {
            continue;
        };
        let lane = lane.as_mut().expect("ready slot");
        let remaining = lane.generation.limit - lane.generation.ids.len();
        inputs.push((&mut lane.session, token, draft, remaining, &lane.core.spec));
    }
    let width = inputs.len();
    let lossy_step = !inputs[0]
        .0
        .decode_plan_for_width(width)
        .for_sampled_decode()
        .for_decode()
        .is_exact();
    let result = model.mtp_verify_sampled_batch(&mut inputs);
    drop(inputs);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    let ready_at = finished - run.started;
    // Inputs follow slot order, matching the sorted ready list.
    match result {
        Ok(steps) => {
            let timed = ready
                .iter()
                .any(|&(slot, _, _)| !slots[slot].as_ref().expect("ready slot").warmup);
            let mut recorded_batch = false;
            for ((slot, _, _), step) in ready.into_iter().zip(steps) {
                match classify_sampled_mtp_outcome(Ok(step), true, false) {
                    SampledMtpOutcome::Commit(step) => {
                        if !recorded_batch {
                            run.stats.record_decode(width, elapsed, timed);
                            recorded_batch = true;
                        }
                        slots[slot]
                            .as_mut()
                            .expect("ready slot")
                            .record_decode(width, elapsed);
                        run.accept_mtp(slots, slot, step, lossy_step, ready_at, None)?;
                    }
                    SampledMtpOutcome::Fallback | SampledMtpOutcome::Fail => {
                        if let Some(lane) = slots[slot].as_mut() {
                            lane.mtp_draft = None;
                        }
                        fallback.push(slot);
                    }
                }
            }
        }
        Err(err) => {
            let interrupted = vesperforge::signal::interrupted();
            for (slot, _, _) in ready {
                let decode_ready = {
                    let lane = slots[slot].as_mut().expect("ready slot");
                    lane.mtp_draft = None;
                    lane.session.is_decode_ready()
                };
                match classify_sampled_mtp_outcome(
                    Err(err.is_interrupted()),
                    decode_ready,
                    interrupted,
                ) {
                    SampledMtpOutcome::Fallback => fallback.push(slot),
                    SampledMtpOutcome::Commit(_) | SampledMtpOutcome::Fail => {
                        run.fail_sampled_decode(slots, slot, err.clone(), lossy_step, ready_at)?;
                    }
                }
            }
        }
    }
    for slot in fallback {
        decode_sampled(slots, slot, run)?;
    }
    Ok(())
}

fn decode_copy<'model>(
    slots: &mut [Option<Lane<'model>>],
    slot: usize,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let lane = slots[slot].as_mut().expect("ready slot");
    let token = *lane.generation.ids.last().expect("decode input token");
    let remaining = lane.generation.limit - lane.generation.ids.len();
    let start = Instant::now();
    let plan = lane.session.decode_plan_for_width(1).for_decode();
    let result = lane.session.copy_step_wide_with_rows(token, remaining);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    match result {
        Ok((step, _)) => {
            lane.guard.decoded_lossy |= !plan.is_exact();
            lane.record_decode(1, elapsed);
            let warmup = lane.warmup;
            run.stats.record_decode(1, elapsed, !warmup);
            run.accept_committed(slots, slot, step.committed(), warmup, finished - run.started, None)?;
        }
        Err(err) => run.fail_copy_decode(slots, slot, &err, plan, finished - run.started)?,
    }
    Ok(())
}

fn decode_copy_batch<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    ready: &[usize],
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let mut batch_slots = Vec::with_capacity(ready.len());
    let mut inputs = Vec::with_capacity(ready.len());
    for (slot, lane) in slots.iter_mut().enumerate() {
        if !ready.contains(&slot) {
            continue;
        }
        let lane = lane.as_mut().expect("ready slot");
        let token = *lane.generation.ids.last().expect("decode input token");
        let remaining = lane.generation.limit - lane.generation.ids.len();
        batch_slots.push(slot);
        inputs.push((&mut lane.session, token, remaining));
    }
    let width = batch_slots.len();
    let start = Instant::now();
    let result = model.decode_copy_batch(&mut inputs);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    let ready_at = finished - run.started;
    drop(inputs);
    match result {
        Ok(steps) => {
            let timed = batch_slots
                .iter()
                .any(|&slot| !slots[slot].as_ref().expect("active slot").warmup);
            run.stats.record_decode(width, elapsed, timed);
            for (&slot, step) in batch_slots.iter().zip(steps) {
                let lane = slots[slot].as_mut().expect("active slot");
                lane.guard.decoded_lossy |= !lane.session.decode_plan_for_width(width).for_decode().is_exact();
                lane.record_decode(width, elapsed);
                let warmup = lane.warmup;
                run.accept_committed(slots, slot, step.committed(), warmup, ready_at, None)?;
            }
        }
        Err(err) => {
            for &slot in &batch_slots {
                let lane = slots[slot].as_ref().expect("active slot");
                let plan = lane.session.decode_plan_for_width(width).for_decode();
                run.fail_copy_decode(slots, slot, &err, plan, ready_at)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn can_use_sampled_copy(
    kind: precision::ModelKind,
    observe_margins: bool,
    mode: PrecisionMode,
    decode_plan: precision::Plan,
    has_constraint: bool,
    has_mask: bool,
    spec: &SamplingSpec,
    remaining: usize,
    copy_sampled_ready: bool,
) -> bool {
    matches!(
        kind,
        precision::ModelKind::DeepSeek41 | precision::ModelKind::Inkling2
    )
        && !observe_margins
        && mode.allows_certified_defaults()
        && decode_plan.is_exact()
        && !has_constraint
        && !has_mask
        && spec.supports_dflash2()
        && spec.temperature.is_finite()
        && spec.temperature > 0.0
        && remaining >= 2
        && copy_sampled_ready
}

fn decode_copy_sampled_batch<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    group: &[usize],
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let mut batch_slots = Vec::with_capacity(group.len());
    let mut inputs = Vec::with_capacity(group.len());
    for (slot, lane) in slots.iter_mut().enumerate() {
        if !group.contains(&slot) {
            continue;
        }
        let lane = lane.as_mut().expect("ready slot");
        let token = *lane.generation.ids.last().expect("decode input token");
        let remaining = lane.generation.limit - lane.generation.ids.len();
        batch_slots.push(slot);
        inputs.push((&mut lane.session, token, remaining, &lane.core.spec));
    }
    let width = inputs.len();
    let start = Instant::now();
    let result = model.decode_copy_sampled_batch(&mut inputs);
    drop(inputs);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    let ready_at = finished - run.started;
    match result {
        Ok(steps) => {
            let timed = batch_slots
                .iter()
                .any(|&slot| !slots[slot].as_ref().expect("ready slot").warmup);
            run.stats.record_decode(width, elapsed, timed);
            for (slot, step) in batch_slots.into_iter().zip(steps) {
                if step.count == 0 {
                    decode_sampled_plain(slots, slot, run)?;
                    continue;
                }
                let lane = slots[slot].as_mut().expect("ready slot");
                lane.record_decode(width, elapsed);
                let warmup = lane.warmup;
                run.accept_committed(slots, slot, step.committed(), warmup, ready_at, None)?;
            }
        }
        Err(err) if err.copy_nonfinite_rows().is_some() => {
            for slot in batch_slots {
                decode_sampled_plain(slots, slot, run)?;
            }
        }
        Err(err) => {
            for slot in batch_slots {
                run.fail_sampled_decode(slots, slot, err.clone(), false, ready_at)?;
            }
        }
    }
    Ok(())
}

fn decode_sampled_plain<'model>(
    slots: &mut [Option<Lane<'model>>],
    slot: usize,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let lane = slots[slot].as_mut().expect("ready slot");
    let token = *lane.generation.ids.last().expect("decode input token");
    let lossy_step = !lane.session.decode_plan_for_width(1).for_sampled_decode().for_decode().is_exact();
    let mask = lane.core.mask();
    let start = Instant::now();
    let result = lane.session.decode_sampled(token, &lane.core.spec, mask.as_ref().map(|m| m.words.as_slice()), None);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    match result {
        Ok(next) => {
            lane.guard.decoded_lossy |= lossy_step;
            lane.record_decode(1, elapsed);
            run.stats.record_decode(1, elapsed, !lane.warmup);
            run.stats.record_token(lane.warmup);
            run.accept(slots, slot, next, None, finished - run.started).map(|_| ())
        }
        Err(err) => run.fail_sampled_decode(slots, slot, err, lossy_step, finished - run.started),
    }
}

fn decode_sampled<'model>(slots: &mut [Option<Lane<'model>>], slot: usize, run: &mut Run<'_, 'model, impl Observer>) -> CliResult<()> {
    let lane = slots[slot].as_mut().expect("ready slot");
    let token = *lane.generation.ids.last().expect("decode input token");
    let lossy_step = !lane.session.decode_plan_for_width(1).for_sampled_decode().for_decode().is_exact();
    let mask = lane.core.mask();
    if !run.observe_margins && mask.is_none() {
        let remaining = lane.generation.limit - lane.generation.ids.len();
        let start = Instant::now();
        match lane.session.copy_step_sampled(token, remaining, &lane.core.spec) {
            Ok(Some(step)) if step.count > 0 => {
                let finished = Instant::now();
                let elapsed = (finished - start).as_secs_f64();
                lane.record_decode(1, elapsed);
                let warmup = lane.warmup;
                run.stats.record_decode(1, elapsed, !warmup);
                return run.accept_committed(slots, slot, step.committed(), warmup, finished - run.started, None);
            }
            Ok(_) => {}
            Err(err) if err.copy_nonfinite_rows().is_some() => {}
            Err(err) => {
                return run.fail_sampled_decode(slots, slot, err, lossy_step, Instant::now() - run.started);
            }
        }
    }
    decode_sampled_plain(slots, slot, run)
}

fn decode_sampled_group<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    group: &[usize],
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let mut batch_slots = Vec::with_capacity(group.len());
    let mut inputs = Vec::with_capacity(group.len());
    let mut readouts = Vec::with_capacity(group.len());
    for (slot, lane) in slots.iter_mut().enumerate() {
        if !group.contains(&slot) {
            continue;
        }
        let lane = lane.as_mut().expect("ready slot");
        let token = *lane.generation.ids.last().expect("decode input token");
        batch_slots.push(slot);
        inputs.push((&mut lane.session, token));
        readouts.push((&lane.core.spec, lane.core.mask()));
    }
    let sampling: Vec<_> = readouts
        .iter()
        .map(|(spec, mask)| (*spec, mask.as_ref().map(|mask| mask.words.as_slice())))
        .collect();
    let width = inputs.len();
    let plan = inputs[0]
        .0
        .decode_plan_for_width(width)
        .for_sampled_decode();
    let lossy_step = !plan.for_decode().is_exact();
    let start = Instant::now();
    let result = model.decode_sampled_batch(&mut inputs, &sampling);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    let ready_at = finished - run.started;
    drop(inputs);
    drop(sampling);
    drop(readouts);

    match result {
        Ok(outcomes) => {
            let timed = batch_slots
                .iter()
                .any(|&slot| !slots[slot].as_ref().expect("ready slot").warmup);
            run.stats.record_decode(width, elapsed, timed);
            for (slot, outcome) in batch_slots.into_iter().zip(outcomes) {
                match outcome {
                    Ok(next) => {
                        let lane = slots[slot].as_mut().expect("ready slot");
                        lane.guard.decoded_lossy |= lossy_step;
                        lane.record_decode(width, elapsed);
                        run.stats.record_token(lane.warmup);
                        run.accept(slots, slot, next, None, ready_at)?;
                    }
                    Err(err) => run.fail_sampled_decode(slots, slot, err, lossy_step, ready_at)?,
                }
            }
        }
        Err(err) => {
            // The batch API clears readiness before entering native decode.
            let can_retry = !err.is_interrupted()
                && batch_slots.iter().all(|&slot| {
                    slots[slot]
                        .as_ref()
                        .expect("ready slot")
                        .session
                        .is_decode_ready()
                });
            for slot in batch_slots {
                if can_retry && !vesperforge::signal::interrupted() {
                    decode_sampled(slots, slot, run)?;
                } else {
                    run.fail_sampled_decode(slots, slot, err.clone(), lossy_step, ready_at)?;
                }
            }
        }
    }
    Ok(())
}

fn decode_group<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    ready: &[usize],
    effective_plan: Plan,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let observe_history = ready.iter().any(|&slot| {
        let lane = slots[slot].as_ref().expect("ready slot");
        lane.has_lossy_state() && lane.guard.rewound_for.is_none()
    });
    let mut inputs: Vec<_> = slots.iter_mut().enumerate()
        .filter(|(slot, _)| ready.contains(slot))
        .map(|(_, lane)| {
            let lane = lane.as_mut().expect("ready slot");
            lane.mtp_draft = None;
            (&mut lane.session, *lane.generation.ids.last().expect("decode input token"))
        })
        .collect();
    let plan = effective_plan
        .for_active_decode_width(inputs.len(), inputs[0].0.guards_nax_width())
        .for_decode();
    let observe = run.sentinel.enabled() && (!plan.is_exact() || observe_history);
    let mut health = vec![VfHealth::default(); inputs.len()];
    let start = Instant::now();
    let result = if observe {
        let mut margins = run.observe_margins.then(|| vec![0.0; inputs.len()]);
        model
            .decode_batch_observed(&mut inputs, margins.as_deref_mut(), &mut health)
            .map(|ids| (ids, margins))
    } else if run.observe_margins {
        model
            .decode_batch_greedy_with_margins(&mut inputs)
            .map(|(ids, margins)| (ids, Some(margins)))
    } else {
        model
            .decode_batch_greedy(&mut inputs)
            .map(|ids| (ids, None))
    };
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    let ready_at = finished - run.started;
    let width = inputs.len();
    drop(inputs);
    match result {
        Ok((tokens, margins)) => {
            let timed = ready.iter().any(|&slot| !slots[slot].as_ref().expect("active slot").warmup);
            run.stats.record_decode(width, elapsed, timed);
            for (i, (slot, token)) in ready.iter().copied().zip(tokens).enumerate() {
                let lane = slots[slot].as_mut().expect("active slot");
                lane.guard.decoded_lossy |= !plan.is_exact();
                lane.record_decode(width, elapsed);
                run.stats.record_token(lane.warmup);
                if observe {
                    // One bad lane no longer fails the whole tick.
                    if !health[i].is_finite() {
                        if !run.trigger(slots, slot, Trigger::NonFinite, ready_at)? {
                            let lane = slots[slot].take().expect("active slot");
                            let line_no = lane.line_no;
                            run.fail_lane(lane, "non_finite", format!("line {line_no}: non-finite logits"))?;
                        }
                        continue;
                    }
                    run.sentinel.observe_step(health[i].top1_probability());
                }
                run.accept(slots, slot, token, margins.as_ref().map(|values| values[i]), ready_at)?;
            }
        }
        Err(err) => {
            let msg = err.to_string();
            for &slot in ready {
                let lane = slots[slot].take().expect("active slot");
                let line_no = lane.line_no;
                run.fail_lane(lane, "decode", format!("line {line_no}: {msg}"))?;
            }
        }
    }
    Ok(())
}

fn prefill_tick<'model>(
    slots: &mut [Option<Lane<'model>>],
    cursor: &mut usize,
    run: &mut Run<'_, 'model, impl Observer>,
    observe_glm_hc: bool,
) -> CliResult<bool> {
    let width = slots.len();
    let selected = (0..width)
        .map(|offset| (*cursor + offset) % width)
        .find(|&slot| {
            slots[slot]
                .as_ref()
                .is_some_and(|lane| lane.generation.ids.is_empty())
        });
    let Some(slot) = selected else {
        return Ok(false);
    };
    *cursor = (slot + 1) % width;
    let lane = slots[slot].as_mut().expect("prefilling slot");
    let chunk = lane.session.next_prefill_chunk_tokens().expect("pending prefill");
    let hc_before = observe_glm_hc.then(|| unsafe { vf_glm_hc_mix_count() });
    let start = Instant::now();
    let result = lane.capture_snapshot().and_then(|()| if lane.core.special {
        let mask = lane.core.mask();
        lane.session
            .prefill_step_sampled(&lane.core.spec, mask.as_ref().map(|m| m.words.as_slice()))
            .map(|item| item.map(|id| (id, None)))
    } else if run.observe_margins {
        lane.session
            .prefill_step_greedy_with_margin()
            .map(|item| item.map(|(id, m)| (id, Some(m))))
    } else {
        lane.session
            .prefill_step_greedy()
            .map(|item| item.map(|id| (id, None)))
    });
    let finished = Instant::now();
    if let Some(before) = hc_before {
        run.stats.glm_hc_mix_prefill_calls += unsafe { vf_glm_hc_mix_count() } - before;
    }
    let elapsed = (finished - start).as_secs_f64();
    lane.prefill_seconds += elapsed;
    match result {
        Ok(seed) => {
            lane.prefill_trace.record([chunk], elapsed);
            if let Some((token, margin)) = seed {
                run.accept(slots, slot, token, margin, finished - run.started)?;
                arm_dflash2_after_prefill(slots, slot, token, run)?;
            }
        }
        Err(error) => run.recover_prefill(&mut slots[slot], error)?,
    }
    Ok(true)
}

fn report_reclaim_summary(summary: &mut Value, gpu_cores: usize, report: reclaim_telemetry::Report) {
    summary["gpu_cores"] = json!(gpu_cores);
    summary["ple_evict_stage"] = json!(report.ple_evict_stage.to_string());
    summary["reclaim_clear_cache_calls"] = json!(report.total.calls);
    summary["reclaim_clear_cache_ms"] = json!(report.total.elapsed.as_secs_f64() * 1000.0);
    summary["prefill_reclaim_clear_cache_calls"] = json!(report.prefill.calls);
    summary["prefill_reclaim_clear_cache_ms"] = json!(report.prefill.elapsed.as_secs_f64() * 1000.0);
    summary["decode_reclaim_clear_cache_calls"] = json!(report.decode.calls);
    summary["decode_reclaim_clear_cache_ms"] = json!(report.decode.elapsed.as_secs_f64() * 1000.0);
}

#[cfg(test)]
#[test]
fn prefill_telemetry_serializes_default_summary_and_request_fields() {
    let mut summary = json!({"type": "summary", "cohort_prefill_steps": 0});
    report_reclaim_summary(&mut summary, 0, reclaim_telemetry::Report::default());
    assert_eq!(summary, json!({
        "type": "summary", "cohort_prefill_steps": 0, "gpu_cores": 0, "ple_evict_stage": "none",
        "reclaim_clear_cache_calls": 0, "reclaim_clear_cache_ms": 0.0,
        "prefill_reclaim_clear_cache_calls": 0, "prefill_reclaim_clear_cache_ms": 0.0,
        "decode_reclaim_clear_cache_calls": 0, "decode_reclaim_clear_cache_ms": 0.0,
    }));
    let mut row = json!({"type": "request", "prefill_seconds": 0.0});
    PrefillTrace::default().report(&mut row);
    assert_eq!(row, json!({
        "type": "request", "prefill_seconds": 0.0, "prefill_chunks": [], "prefill_chunk_seconds": [],
    }));
}

#[cfg(test)]
#[test]
fn prefill_telemetry_reports_shared_dispatch_time_for_each_chunk() {
    let mut trace = PrefillTrace::default();
    trace.record([1024, 512], 0.125);
    trace.record([64], 0.25);
    let mut row = json!({"type": "request", "prefill_seconds": 0.375});
    trace.report(&mut row);
    assert_eq!(row["prefill_seconds"], 0.375);
    assert_eq!(row["prefill_chunks"], json!([1024, 512, 64]));
    assert_eq!(row["prefill_chunk_seconds"], json!([0.125, 0.125, 0.25]));
    trace.clear();
    trace.report(&mut row);
    assert_eq!(row["prefill_chunks"], json!([]));
    assert_eq!(row["prefill_chunk_seconds"], json!([]));

    let mut summary = json!({"type": "summary"});
    report_reclaim_summary(&mut summary, 48, reclaim_telemetry::Report {
        ple_evict_stage: Stage::PrefillStep(8),
        total: reclaim_telemetry::Reclaim { calls: 3, elapsed: Duration::from_millis(500) },
        prefill: reclaim_telemetry::Reclaim { calls: 1, elapsed: Duration::from_millis(125) },
        decode: reclaim_telemetry::Reclaim { calls: 1, elapsed: Duration::from_millis(250) },
    });
    assert_eq!(summary, json!({
        "type": "summary", "gpu_cores": 48, "ple_evict_stage": "prefill_step_8",
        "reclaim_clear_cache_calls": 3, "reclaim_clear_cache_ms": 500.0,
        "prefill_reclaim_clear_cache_calls": 1, "prefill_reclaim_clear_cache_ms": 125.0,
        "decode_reclaim_clear_cache_calls": 1, "decode_reclaim_clear_cache_ms": 250.0,
    }));
}

fn admitted_mode_for_model(
    kind: precision::ModelKind,
    requested: PrecisionMode,
    active: impl IntoIterator<Item = PrecisionMode>,
) -> PrecisionMode {
    if kind == precision::ModelKind::DeepSeek41 {
        requested
    } else {
        scheduler::admitted_mode(requested, active)
    }
}

fn prefill_cohort<'model>(
    model: &TextModel,
    slots: &mut [Option<Lane<'model>>],
    cursor: &mut usize,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<bool> {
    let width = slots.len();
    let wide_deepseek = width > scheduler::MAX_PREFILL_LANES
        && model.kind() == precision::ModelKind::DeepSeek41;
    let (continuing_cohort, exact_cones_full) = if wide_deepseek {
        let active = (0..width).filter_map(|offset| {
            let lane = slots[(*cursor + offset) % width].as_ref()?;
            if !lane.generation.ids.is_empty() || lane.core.special {
                return None;
            }
            lane.session.prefill_cohort_id().map(|id| (lane.session.precision_mode(), id))
        });
        let mut exact_cones = 0;
        let mut cohort = None;
        for (mode, id) in active {
            if mode == PrecisionMode::Exact {
                exact_cones += 1;
            } else if cohort.is_none() {
                cohort = Some(id);
            }
        }
        (cohort, exact_cones >= scheduler::MAX_PREFILL_LANES)
    } else {
        (None, false)
    };
    let mut selected = Vec::with_capacity(width.min(scheduler::MAX_PREFILL_LANES));
    let mut plan = None;
    for offset in 0..width {
        let slot = (*cursor + offset) % width;
        // Sampled seeds come from the one-lane sampling readout (prefill_tick).
        if let Some(lane) = &mut slots[slot]
            && lane.generation.ids.is_empty()
            && !lane.core.special
            && continuing_cohort.is_none_or(|id| lane.session.prefill_cohort_id() == Some(id))
            && (!exact_cones_full || lane.session.prefill_cohort_id().is_some())
        {
            let lane_plan = lane.plan.for_prefill();
            if plan.is_some_and(|plan| plan != lane_plan) {
                // Keep the earlier slot ahead of later slots that may refill first.
                if wide_deepseek {
                    break;
                }
                continue;
            }
            let exact = lane.session.precision_mode() == PrecisionMode::Exact;
            if let Err(error) = lane.capture_snapshot() {
                run.recover_prefill(&mut slots[slot], error)?;
                if slots[slot].is_none() {
                    continue;
                }
            }
            plan = Some(lane_plan);
            selected.push(slot);
            // Finish the group at an exact slot so faster peers after it cannot
            // finish and refill their slots before the exact lane gets its turn.
            if selected.len() == scheduler::MAX_PREFILL_LANES || (wide_deepseek && exact) {
                break;
            }
        }
    }
    if selected.is_empty() {
        return Ok(false);
    }
    let (before, after) = slots.split_at_mut(*cursor);
    let mut inputs: Vec<_> = after.iter_mut().chain(before)
        .enumerate()
        .filter(|(offset, _)| selected.contains(&((*cursor + offset) % width)))
        .map(|(_, lane)| &mut lane.as_mut().expect("prefilling slot").session)
        .collect();
    let has_exact = inputs.iter().any(|s| s.precision_mode() == PrecisionMode::Exact);
    let shared = inputs.iter().filter(|session| session.precision_mode() != PrecisionMode::Exact).count() > 1;
    let hc_before = model.is_glm().then(|| unsafe { vf_glm_hc_mix_count() });
    let start = Instant::now();
    let result = model.prefill_cohort(&mut inputs);
    let finished = Instant::now();
    let elapsed = (finished - start).as_secs_f64();
    drop(inputs);
    if let Some(before) = hc_before {
        run.stats.glm_hc_mix_prefill_calls += unsafe { vf_glm_hc_mix_count() } - before;
    }
    // A group that contains an exact lane can advance only part of its inputs.
    // Keep skipped slots in rotation before their peers are reused.
    let advance = if wide_deepseek && !has_exact && continuing_cohort.is_none() && !exact_cones_full {
        selected[selected.len() - 1]
    } else {
        selected[0]
    };
    *cursor = (advance + 1) % width;
    let ready_at = finished - run.started;
    match result {
        Ok(outcomes) => {
            for (slot, outcome) in selected.into_iter().zip(outcomes) {
                if !outcome.chunks.is_empty() {
                    let lane = slots[slot].as_mut().expect("prefilling slot");
                    if shared && lane.session.precision_mode() != PrecisionMode::Exact && let Some(snapshot) = &mut lane.snapshot {
                        snapshot.ragged = true;
                    }
                    // Every segment in this dispatch shares the observed wall time.
                    lane.prefill_trace.record(outcome.chunks, elapsed);
                    lane.prefill_seconds += elapsed;
                }
                if let Some(token) = outcome.seed {
                    run.accept(slots, slot, token, None, ready_at)?;
                    arm_dflash2_after_prefill(slots, slot, token, run)?;
                }
            }
        }
        Err(error) => {
            for slot in selected {
                let lane = slots[slot].as_ref().expect("prefilling slot");
                // A mixed cohort can leave the other precision mode waiting.
                if !error.is_snapshot_fault() || lane.session.next_prefill_chunk().is_none() {
                    run.recover_prefill(&mut slots[slot], error.clone())?;
                }
            }
        }
    }
    run.stats.cohort_prefill_seconds += elapsed;
    run.stats.cohort_prefill_steps += 1;
    Ok(true)
}

fn arm_dflash2_after_prefill<'model>(
    slots: &mut [Option<Lane<'model>>],
    slot: usize,
    seed: u32,
    run: &mut Run<'_, 'model, impl Observer>,
) -> CliResult<()> {
    let needs_propose = slots[slot].as_ref().is_some_and(|lane| {
        lane.session.dflash2_active() && lane.generation.limit - lane.generation.ids.len() >= 2
    });
    if needs_propose && let Some(lane) = slots[slot].as_mut()
        && let Err(err) = lane.session.dflash2_propose(seed, &lane.core.spec)
    {
        let lane = slots[slot].take().expect("prefilling slot");
        let line_no = lane.line_no;
        run.fail_lane(lane, "prefill", format!("line {line_no}: {err}"))?;
    }
    Ok(())
}

const DEFAULT_DECODE_SLICE_MAX: usize = 256;
const SHORT_TAIL_REMAINING_MAX: usize = 128;
const SHORT_TAIL_PREFILL_MIN_S: f64 = 0.5;
const QWEN4_SHORT_TAIL_PREFILL_MIN_S: f64 = 0.15;
const FLASH_MTP_CONVERGE_PREFILL_TOKENS: usize = 8192;
const GLM53_CONVERGE_PREFILL_TOKENS: usize = 4096;
const DEEPSEEK41_CONVERGE_PREFILL_TOKENS: usize = 4096;
const QWEN27_CONVERGE_PREFILL_TOKENS: usize = 4096;

/// How ready lanes wait for a sibling that is about to finish its prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SiblingConverge {
    /// Ready lanes pause while the closest prefilling sibling has at most this many tokens left.
    prefill_tokens: usize,
    /// Farther siblings: drain short tails (<= 128 tokens) at once instead of time slicing.
    drain_far_short_tails: bool,
}

/// Flash/Qwen4 MoE with batched MTP wait up to 8192 prefill tokens, and GLM-5.3 with NextN MTP,
/// DeepSeek-V4.1, Ling-3.2, or Qwen3.8-27B waits up to 4096 prefill tokens so nearby natural-length
/// lanes converge into shared-weight batched decode instead of draining serially at width one.
/// Slower models keep disjoint ready-lane decode windows.
fn sibling_converge(kind: precision::ModelKind, flash_mtp: bool, glm_mtp: bool) -> Option<SiblingConverge> {
    use precision::ModelKind::*;
    match kind {
        FlashNext | Qwen4Moe35B if flash_mtp => Some(SiblingConverge {
            prefill_tokens: FLASH_MTP_CONVERGE_PREFILL_TOKENS,
            drain_far_short_tails: true,
        }),
        Glm53 if glm_mtp => Some(SiblingConverge {
            prefill_tokens: GLM53_CONVERGE_PREFILL_TOKENS,
            drain_far_short_tails: true,
        }),
        DeepSeek41 | Bailing | Inkling2 | Ernie55 | NemoChonk => Some(SiblingConverge {
            prefill_tokens: DEEPSEEK41_CONVERGE_PREFILL_TOKENS,
            drain_far_short_tails: true,
        }),
        Qwen27 => Some(SiblingConverge {
            prefill_tokens: QWEN27_CONVERGE_PREFILL_TOKENS,
            drain_far_short_tails: true,
        }),
        _ => None,
    }
}

/// Decode budget while siblings prefill. `Some(0)` holds ready lanes so the closest sibling
/// joins them in a wide decode (or 2W-row MTP verify) instead of ready lanes draining their
/// short tails at width one; `None` defers to [`decode_budget_with_min_prefill`].
fn sibling_converge_decode_budget(
    min_pending_prefill_tokens: Option<usize>,
    remaining_decode_tokens: impl IntoIterator<Item = usize>,
    slice_max: usize,
    converge: SiblingConverge,
) -> Option<usize> {
    let pending = min_pending_prefill_tokens?;
    if pending <= converge.prefill_tokens {
        return Some(0);
    }
    if !converge.drain_far_short_tails {
        return None;
    }
    let tail = remaining_decode_tokens
        .into_iter()
        .filter(|&remaining| (1..=SHORT_TAIL_REMAINING_MAX).contains(&remaining))
        .max()
        .unwrap_or(0);
    (tail > 0).then(|| tail.min(slice_max.max(1)))
}

fn decode_slice_max(setting: Option<&OsStr>) -> usize {
    setting
        .and_then(OsStr::to_str)
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&limit| (1..=4096).contains(&limit))
        .unwrap_or(DEFAULT_DECODE_SLICE_MAX)
}

fn decode_slice_with_max(prefill_seconds: f64, decode_seconds: f64, slice_max: usize) -> usize {
    if decode_seconds <= 0.0 {
        return 1;
    }
    ((prefill_seconds * 0.5 / decode_seconds).ceil() as usize).clamp(1, slice_max.max(1))
}

#[cfg(test)]
fn decode_slice(prefill_seconds: f64, decode_seconds: f64) -> usize {
    decode_slice_with_max(
        prefill_seconds,
        decode_seconds,
        decode_slice_max(std::env::var_os("VESPERFORGE_DECODE_SLICE_MAX").as_deref()),
    )
}

fn decode_budget_with_min_prefill(
    last_prefill_step_s: f64,
    last_decode_tick_s: f64,
    remaining_tokens: impl IntoIterator<Item = usize>,
    slice_max: usize,
    min_prefill_s: f64,
) -> usize {
    let base = decode_slice_with_max(last_prefill_step_s, last_decode_tick_s, slice_max);
    if last_prefill_step_s < min_prefill_s {
        return base;
    }
    let short_tail = remaining_tokens
        .into_iter()
        .filter(|&remaining| (1..=SHORT_TAIL_REMAINING_MAX).contains(&remaining))
        .max()
        .unwrap_or(0);
    base.max(short_tail).min(slice_max.max(1))
}

#[cfg(test)]
fn decode_budget(
    last_prefill_step_s: f64,
    last_decode_tick_s: f64,
    remaining_tokens: impl IntoIterator<Item = usize>,
    slice_max: usize,
) -> usize {
    decode_budget_with_min_prefill(
        last_prefill_step_s,
        last_decode_tick_s,
        remaining_tokens,
        slice_max,
        SHORT_TAIL_PREFILL_MIN_S,
    )
}

#[cfg(test)]
#[test]
fn decode_time_slices_cover_mixed_load() {
    assert_eq!(decode_slice_with_max(100.0, 0.0, 128), 1);
    assert_eq!(decode_slice_with_max(0.1, 1.0, 128), 1);
    assert_eq!(decode_slice_with_max(5.0, 1.0, 128), 3);
    assert_eq!(decode_slice_with_max(100.0, 1.0, 32), 32);
    assert_eq!(decode_slice_with_max(100.0, 1.0, 128), 50);
    assert_eq!(decode_slice_with_max(300.0, 1.0, 128), 128);
    assert_eq!(decode_slice(5.0, 1.0), 3);
}

#[cfg(test)]
#[test]
fn decode_budget_drains_short_tails_and_respects_slice_max() {
    assert_eq!(decode_slice_max(None), 256);
    assert_eq!(decode_slice_max(Some(OsStr::new("32"))), 32);
    assert_eq!(decode_slice_max(Some(OsStr::new("0"))), 256);
    assert_eq!(decode_slice_max(Some(OsStr::new("bad"))), 256);

    // GLM 200K W=4: 2.66s prefill step, 0.0244s decode tick, 127 tokens remaining after seed.
    assert_eq!(decode_budget(2.66, 0.0, [127], 128), 127);
    assert_eq!(decode_budget(2.66, 0.0244, [127], 128), 127);
    assert_eq!(decode_budget(2.66, 0.0244, [42, 127], 128), 127);
    // Long generation (>128 remaining) uses base decode_slice_with_max without draining.
    assert_eq!(decode_budget(2.66, 0.0244, [511], 128), 55);
    assert_eq!(decode_budget(2.66, 0.0244, [129], 128), 55);
    // Mixed short tail + long lane still drains the short tail up to 128.
    assert_eq!(decode_budget(2.66, 0.0244, [100, 511], 128), 100);
    // Sub-0.5s GLM tails wait so sibling lanes join W=2 decode, while A3B 200K tail
    // chunks (~0.18-0.42s) drain <=128-token ready lanes under QWEN4_SHORT_TAIL_PREFILL_MIN_S.
    assert_eq!(decode_budget(0.45, 0.0244, [127], 128), 10);
    assert_eq!(decode_budget_with_min_prefill(0.14, 0.0244, [127], 128, QWEN4_SHORT_TAIL_PREFILL_MIN_S), 3);
    assert_eq!(decode_budget_with_min_prefill(0.20, 0.0045, [127], 256, QWEN4_SHORT_TAIL_PREFILL_MIN_S), 127);
    // Setting VESPERFORGE_DECODE_SLICE_MAX=32 restores legacy <=32 cap.
    assert_eq!(decode_budget(2.66, 0.0244, [127], 32), 32);
    // Batched Flash MTP holds ready lanes briefly when a sibling has <=8192 prefill tokens left,
    // and drains converged ready pairs together when remaining prefill lanes are still far away.
    let flash = sibling_converge(precision::ModelKind::FlashNext, true, false).unwrap();
    assert_eq!(sibling_converge(precision::ModelKind::Qwen4Moe35B, true, false), Some(flash));
    assert_eq!(sibling_converge_decode_budget(Some(3_712), [127], 256, flash), Some(0));
    assert_eq!(sibling_converge_decode_budget(Some(8_192), [127], 256, flash), Some(0));
    assert_eq!(sibling_converge_decode_budget(Some(20_000), [127, 127], 256, flash), Some(127));
    assert_eq!(sibling_converge_decode_budget(Some(20_000), [127], 32, flash), Some(32));
    assert_eq!(sibling_converge_decode_budget(Some(20_000), [512], 256, flash), None);
    assert_eq!(sibling_converge_decode_budget(None, [127], 256, flash), None);
    // Flash without batched MTP keeps the time-sliced budget.
    assert_eq!(sibling_converge(precision::ModelKind::FlashNext, false, false), None);
    assert_eq!(sibling_converge(precision::ModelKind::Qwen4Moe35B, false, false), None);
    // DeepSeek-V4.1 and Ling-3.2 converge nearby siblings within 4096 prefill tokens and
    // still drain short tails when remaining prefill lanes are farther away.
    let dsv41 = sibling_converge(precision::ModelKind::DeepSeek41, false, false).unwrap();
    assert_eq!(sibling_converge(precision::ModelKind::DeepSeek41, true, false), Some(dsv41));
    assert_eq!(sibling_converge(precision::ModelKind::Bailing, false, false), Some(dsv41));
    assert_eq!(sibling_converge(precision::ModelKind::Bailing, true, true), Some(dsv41));
    assert_eq!(sibling_converge(precision::ModelKind::Ernie55, false, false), Some(dsv41));
    assert_eq!(sibling_converge(precision::ModelKind::NemoChonk, false, false), Some(dsv41));
    assert_eq!(sibling_converge(precision::ModelKind::NemoChonk, true, true), Some(dsv41));
    assert_eq!(sibling_converge_decode_budget(Some(2_158), [127], 256, dsv41), Some(0));
    assert_eq!(sibling_converge_decode_budget(Some(4_096), [127], 256, dsv41), Some(0));
    assert_eq!(sibling_converge_decode_budget(Some(12_000), [127], 256, dsv41), Some(127));
}

#[cfg(test)]
#[test]
fn glm53_mtp_converges_heterogeneous_w4_siblings_within_4096_tokens() {
    let glm = sibling_converge(precision::ModelKind::Glm53, false, true).unwrap();
    assert_eq!(glm.prefill_tokens, 4096);
    assert!(glm.drain_far_short_tails);
    // W=4 heterogeneous prompt lengths: ready lanes wait when the closest sibling has <= 4096
    // prefill tokens left so they join a shared W=4 batched MTP decode.
    assert_eq!(sibling_converge_decode_budget(Some(1_024), [127, 127, 127], 256, glm), Some(0));
    assert_eq!(sibling_converge_decode_budget(Some(4_096), [64, 127], 256, glm), Some(0));
    // Farther prefill sibling (> 4096 tokens): short tails (<= 128) drain together, while
    // longer generations fall back to time-sliced decode budgets.
    assert_eq!(sibling_converge_decode_budget(Some(4_097), [48, 127], 256, glm), Some(127));
    assert_eq!(sibling_converge_decode_budget(Some(16_384), [48, 127], 64, glm), Some(64));
    assert_eq!(sibling_converge_decode_budget(Some(16_384), [256, 512], 256, glm), None);
    assert_eq!(sibling_converge_decode_budget(None, [127, 127, 127], 256, glm), None);
}

#[cfg(test)]
#[test]
fn slow_prefill_models_do_not_hold_ready_lanes_across_prefill_chunks() {
    assert_eq!(sibling_converge(precision::ModelKind::Moss, false, false), None);
    assert_eq!(sibling_converge(precision::ModelKind::Moss, true, true), None);
    assert_eq!(sibling_converge(precision::ModelKind::Glm53, false, false), None);
    assert_eq!(sibling_converge(precision::ModelKind::Glm53, true, false), None);

    let qwen27 = sibling_converge(precision::ModelKind::Qwen27, false, false).unwrap();
    assert_eq!(qwen27.prefill_tokens, 4096);
    assert!(qwen27.drain_far_short_tails);
    assert_eq!(sibling_converge(precision::ModelKind::Qwen27, true, true), Some(qwen27));
}

#[cfg(test)]
#[test]
fn batch_decode_tick_guards_scheduled_nax_without_counting_sampled_peers() {
    let plan = Plan::C_VERIFY_NAX_QMV;
    let select = |active: &[(usize, Plan, bool)], guard| {
        select_decode_tick_slots(active, &mut Rotation::default(), (active.len(), false),
            |_| guard, |_| (false, false)).unwrap()
    };
    assert_eq!(select(&[(0, plan, false)], true), (Plan::EXACT, vec![], vec![0]));
    assert_eq!(select(&[(0, plan, false)], false), (plan, vec![], vec![0]));
    assert_eq!(select(&[(0, plan, false), (1, plan, false)], true), (plan, vec![], vec![0, 1]));
    assert_eq!(select(&[(0, plan, false), (1, plan, true)], true), (Plan::EXACT, vec![1], vec![0]));

    let sdpa = Plan::C_VERIFY_NAX_SDPA;
    assert_eq!(select(&[(0, sdpa, false)], true), (sdpa, vec![], vec![0]));
    assert_eq!(select(&[(0, sdpa, true)], true), (Plan::EXACT, vec![0], vec![]));
    assert_eq!(select(&[(0, plan | sdpa, false)], true), (sdpa, vec![], vec![0]));
    assert_eq!(select(&[(0, plan | sdpa, true)], false), (Plan::EXACT, vec![0], vec![]));
}

#[cfg(test)]
#[test]
fn batch_decode_tick_keeps_certified_dflash2_nax_verify_and_receipt() {
    let combined = Plan::DFLASH2_NAX_VERIFY;
    let sdpa = Plan::C_VERIFY_NAX_SDPA;
    let select = |slot_count, observe_margins, external_draft, can_decode| {
        select_decode_tick_slots(&[(0, combined, false)], &mut Rotation::default(),
            (slot_count, observe_margins), |_| true, |_| (external_draft, can_decode)).unwrap().0
    };
    let scheduled = select(1, false, true, true);
    assert_eq!(scheduled, combined);
    assert_eq!(select(4, false, true, true), sdpa);
    assert_eq!(select(1, false, false, true), sdpa);
    assert_eq!(select(1, true, true, true), sdpa);
    assert_eq!(select(1, false, true, false), sdpa);

    let before = scheduled.contains(Plan::C_VERIFY_NAX_QMV).then_some(10);
    let committed = committed_dflash2_plan(scheduled, before, || 11);
    assert_eq!(committed, combined);
    assert_eq!(committed_dflash2_plan(scheduled, before, || 10), sdpa);
    let replay = committed_dflash2_plan(Plan::EXACT, before, || 11);
    assert_eq!(replay, Plan::EXACT);
    assert_eq!(committed | replay, combined);

    assert_eq!(select_dflash2_qmv_verify_calls(1, 10, 20), 10);
    for width in 2..=4 {
        assert_eq!(select_dflash2_qmv_verify_calls(width, 10, 20), 20);
        let wide_before = Some(select_dflash2_qmv_verify_calls(width, 10, 20));
        assert_eq!(
            committed_dflash2_plan(combined, wide_before, || select_dflash2_qmv_verify_calls(width, 10, 21)),
            combined
        );
        assert_eq!(
            committed_dflash2_plan(combined, wide_before, || select_dflash2_qmv_verify_calls(width, 11, 20)),
            sdpa
        );
        assert_eq!(
            committed_dflash2_plan(Plan::C_VERIFY_NAX_QMV, wide_before, || select_dflash2_qmv_verify_calls(width, 10, 21)),
            Plan::C_VERIFY_NAX_QMV
        );
        assert_eq!(
            committed_dflash2_plan(Plan::C_VERIFY_NAX_QMV, wide_before, || select_dflash2_qmv_verify_calls(width, 11, 20)),
            Plan::EXACT
        );
        assert_eq!(
            committed_dflash2_plan(Plan::EXACT, wide_before, || select_dflash2_qmv_verify_calls(width, 10, 21)),
            Plan::EXACT
        );
    }
    let explicit_quad = [
        (0, combined, false),
        (1, combined, false),
        (2, combined, false),
        (3, combined, false),
    ];
    let (explicit_plan, explicit_sampled, explicit_ready) = select_decode_tick_slots(
        &explicit_quad,
        &mut Rotation::default(),
        (4, false),
        |_| false,
        |_| (true, true),
    ).unwrap();
    assert_eq!(explicit_plan, combined);
    assert!(explicit_sampled.is_empty());
    assert_eq!(explicit_ready, [0, 1, 2, 3]);
    assert_eq!(
        select_decode_tick_slots(
            &[(0, combined, false)],
            &mut Rotation::default(),
            (4, false),
            |_| false,
            |_| (true, true),
        ),
        Some((combined, vec![], vec![0]))
    );
}

#[cfg(test)]
#[test]
fn batch_decode_tick_separates_distinct_plans_and_keeps_uniform_groups() {
    let mut rotation = Rotation::default();
    let full = [
        (0, Plan::C_VERIFY_NAX_QMV, false),
        (1, Plan::C_VERIFY_NAX_QMV, false),
        (2, Plan::C_VERIFY_NAX_QMV, false),
        (3, Plan::C_VERIFY_NAX_QMV, false),
    ];
    let (plan, sampled, ready) = select_decode_tick_slots(&full, &mut rotation, (full.len(), false), |_| false, |_| (false, false)).unwrap();
    assert_eq!(plan, Plan::C_VERIFY_NAX_QMV);
    assert!(sampled.is_empty());
    assert_eq!(ready, [0, 1, 2, 3]);

    let mut rot = Rotation::default();
    let incompatible = [
        (0, Plan::C_QWEN_DFLASH_QMM, false),
        (1, Plan::EXACT, false),
    ];
    let (first_plan, _, first_ready) = select_decode_tick_slots(&incompatible, &mut rot, (incompatible.len(), false), |_| false, |_| (false, false)).unwrap();
    let (second_plan, _, second_ready) = select_decode_tick_slots(&incompatible, &mut rot, (incompatible.len(), false), |_| false, |_| (false, false)).unwrap();
    assert_eq!((first_plan, first_ready), (Plan::EXACT, vec![1]));
    assert_eq!((second_plan, second_ready), (Plan::C_QWEN_DFLASH_QMM, vec![0]));
}

#[cfg(test)]
#[test]
fn sampled_lane_strips_greedy_only_nax_plan() {
    let nax = Plan::C_VERIFY_NAX_QMV;
    let active = [(0, nax, false), (1, nax, false), (2, nax, false), (3, nax, true)];
    let mut rotation = Rotation::default();
    let (first_plan, first_sampled, first_ready) = select_decode_tick_slots(&active, &mut rotation, (active.len(), false), |_| false, |_| (false, false)).unwrap();
    assert_eq!((first_plan, first_sampled, first_ready), (Plan::EXACT, vec![3], vec![]));
    let (plan, sampled, ready) = select_decode_tick_slots(&active, &mut rotation, (active.len(), false), |_| false, |_| (false, false)).unwrap();
    assert_eq!((plan, sampled, ready), (nax, vec![], vec![0, 1, 2]));

    assert!(text_engine::session_mtp(precision::ModelKind::Qwen27, true, nax, true));
    assert!(!text_engine::session_mtp(precision::ModelKind::Qwen27, true, Plan::C_QWEN_DFLASH_QMM, true));
    assert!(text_engine::lane_mtp(precision::ModelKind::Qwen27, true, plan, true));
    assert!(!text_engine::lane_mtp(precision::ModelKind::Qwen27, true, Plan::C_QWEN_DFLASH_QMM, true));
}

#[cfg(test)]
#[test]
fn batch_decode_tick_strips_qmm_from_lanes_without_dflash2() {
    let qmm = Plan::C_QWEN_DFLASH_QMM;
    assert_eq!(plan_for_batch_lane(qmm, true), qmm);
    assert_eq!(plan_for_batch_lane(qmm, false), Plan::EXACT);
    assert_eq!(
        plan_for_batch_lane(qmm | Plan::C_VERIFY_NAX_SDPA, false),
        Plan::C_VERIFY_NAX_SDPA
    );
}

#[cfg(test)]
#[test]
fn batch_decode_tick_keeps_dflash2_qmm_separate_from_exact() {
    let qmm = Plan::C_QWEN_DFLASH_QMM;
    let active = [(0, qmm, false), (1, Plan::EXACT, false), (2, qmm, false)];
    let mut rotation = Rotation::default();
    assert_eq!(
        select_decode_tick_slots(&active, &mut rotation, (active.len(), false), |_| false, |_| (false, false)),
        Some((Plan::EXACT, vec![], vec![1]))
    );
    assert_eq!(
        select_decode_tick_slots(&active, &mut rotation, (active.len(), false), |_| false, |_| (false, false)),
        Some((qmm, vec![], vec![0, 2]))
    );
}

#[cfg(test)]
#[test]
fn fast_decode_keeps_its_half_prefill_time_budget() {
    let default = decode_slice_max(None);
    for (prefill, decode, steps) in [(0.5, 0.0035, 72), (0.8, 0.0025, 160)] {
        assert_eq!(decode_budget(prefill, decode, [511], default), steps);
        let decode_time = steps as f64 * decode;
        assert!(decode_time >= 0.5 * prefill);
        assert!(decode_time < 0.5 * prefill + decode);
    }
    assert_eq!(decode_budget(0.8, 0.0025, [511], 128), 128);
}

const GIB: u64 = 1 << 30;

/// Flash prefill cache defaults to 4 GiB below 192 GiB of RAM and 8 GiB otherwise.
/// `VESPERFORGE_FLASH_PREFILL_CACHE_GIB` overrides the limit (1 to 64 GiB).
fn flash_prefill_cache_bytes() -> u64 {
    let small = vesperforge::text::host_memory_bytes().is_some_and(|host| host < 192 * GIB);
    let default_gib = if small { 4 } else { 8 };
    std::env::var("VESPERFORGE_FLASH_PREFILL_CACHE_GIB")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|gib| (1..=64).contains(gib))
        .unwrap_or(default_gib)
        * GIB
}

struct BatchPhaseCache {
    prefill_limit: u64,
    decode_limit: u64,
    lease: Option<vesperforge::governor::WiredLease<'static>>,
    decoding: bool,
    decode_transitions: u64,
    prefill_restores: u64,
}

impl BatchPhaseCache {
    fn new(prefill_limit: u64, decode_limit: u64) -> Self {
        Self {
            prefill_limit,
            decode_limit,
            lease: None,
            decoding: false,
            decode_transitions: 0,
            prefill_restores: 0,
        }
    }

    fn flash() -> Self {
        Self::new(flash_prefill_cache_bytes(), GIB / 2)
    }

    fn deepseek41(host_total_bytes: u64) -> Self {
        let prefill = load_policy::deepseek41_prefill_cache_limit_for_host(host_total_bytes);
        Self::new(prefill, load_policy::DEEPSEEK41_DECODE_CACHE_BYTES.min(prefill))
    }

    fn enter(&mut self) -> io::Result<()> {
        self.lease = Some(vesperforge::governor::WiredLimitArbiter::global()
            .cache_lease(self.prefill_limit).map_err(io::Error::other)?);
        Ok(())
    }

    fn prefill(&mut self) -> io::Result<()> {
        if self.decoding {
            self.lease.as_mut().expect("active batch cache lease")
                .set_cache_limit(self.prefill_limit).map_err(io::Error::other)?;
            self.decoding = false;
            self.prefill_restores += 1;
        }
        Ok(())
    }

    /// Free retired sessions before the prefill limit lets the cache keep more buffers.
    fn prefill_after<T>(&mut self, retired: &mut Retired<T>, reason: &'static str) -> io::Result<()> {
        retired.release(reason);
        self.prefill()
    }

    fn decode(&mut self) -> io::Result<()> {
        if let Some(lease) = self.lease.as_mut().filter(|_| !self.decoding) {
            reclaim_telemetry::measure(|| lease.set_cache_limit(self.decode_limit)).map_err(io::Error::other)?;
            self.decoding = true;
            self.decode_transitions += 1;
        }
        Ok(())
    }

    fn restore(&mut self) -> io::Result<Option<u64>> {
        let Some(lease) = self.lease.as_mut() else {
            return Ok(None);
        };
        let previous = lease.previous_limits().1;
        lease.finish().map_err(io::Error::other)?;
        self.lease = None;
        Ok(Some(previous))
    }
}

pub fn run(options: Options, output: &mut dyn Write) -> CliResult<()> {
    run_observed(options, output, &mut ())
}

pub(crate) fn comparison_margins(
    attached: bool,
    requested: Option<&OsStr>,
    has_mtp_file: bool,
) -> CliResult<bool> {
    let observe = attached && requested == Some(OsStr::new("1"));
    // Per-token margins require ordinary readouts instead of MTP verification.
    if observe && has_mtp_file {
        return Err("--mtp-file cannot be used with batch comparison margins".into());
    }
    Ok(observe)
}

pub(crate) fn run_observed(options: Options, output: &mut dyn Write, observer: &mut impl Observer) -> CliResult<()> {
    reclaim_telemetry::capture(|| run_batch(options, output, observer))
}

fn run_batch<O: Observer>(mut options: Options, output: &mut dyn Write, observer: &mut O) -> CliResult<()> {
    precision::candidate_plan_override()?;
    crate::quant_convert::set_quiet(options.quiet);
    let path = crate::model_path(options.model)?;
    crate::validate_model_path(&path)?;
    let gguf = crate::open_cli_gguf(&path, options.mtp_file.as_deref())?;
    let checkpoint = gguf.as_ref().map_or_else(|| Checkpoint::probe(&path), Checkpoint::from_gguf);
    let valid_streams = if checkpoint.deepseek41 {
        (1..=scheduler::MAX_DEEPSEEK_DECODE_LANES).contains(&options.streams)
    } else {
        matches!(options.streams, 1 | 2 | 4)
    };
    if !valid_streams {
        return Err("--streams must be 1, 2 or 4 for this checkpoint".into());
    }
    let comparison = private_pipe::open("VESPERFORGE_BATCH_COMPARE_FD")?;
    let observe_margins = comparison_margins(
        comparison.is_some(),
        std::env::var_os("VESPERFORGE_BATCH_COMPARE_MARGINS").as_deref(),
        options.mtp_file.is_some(),
    )?;
    let token_sink = private_pipe::open("VESPERFORGE_BATCH_TOKEN_FD")?;
    let mut input = if O::PROVIDES_INPUT {
        None
    } else {
        Some(Input::open(&options.requests, options.streams)?)
    };
    let gguf_config = gguf.as_ref().map(gguf::Checkpoint::config).transpose()?;
    let chat = match &gguf {
        Some(checkpoint) => Chat::from_gguf(&path, checkpoint)?,
        None => Chat::load(&path)?,
    };
    if O::PROVIDES_INPUT {
        let core = TextCore::load(&path, gguf_config.as_ref(), &chat, 0, options.stream, options.quiet);
        let max_context = checkpoint_max_context(&path, gguf_config.as_ref());
        let (lines, horizon) = observer.input(max_context, |prompt| {
            let request: Request = serde_json::from_value(json!({"id":"probe", "prompt":prompt}))?;
            render_request_prompt(&chat, &core, &request, &[]).map(|(ids, _)| ids)
                .map_err(|(_, detail)| detail.into())
        })?.ok_or("The batch observer provided no requests")?;
        options.context_length = Some(horizon);
        input = Some(Input::memory(lines));
    }
    let mut input = input.expect("batch request source");
    let swap_before = Memory::sample().system_swap_used_bytes;
    let m1_requested =
        std::env::var_os("VESPERFORGE_FLASH_BATCH_M1_CACHE").is_none_or(|v| v == "1");
    crate::warn_unused_convert_options(
        &options.convert,
        options.quant_cache_from_cli,
        gguf.is_some(),
        &checkpoint,
        options.quiet,
    );
    let host_memory = vesperforge::text::host_memory_bytes().unwrap_or(0);
    let mut cache = if checkpoint.deepseek41 {
        BatchPhaseCache::deepseek41(host_memory)
    } else {
        BatchPhaseCache::flash()
    };
    let policy = load_policy::resolve_for_host(
        &LoadPolicyInput {
            entry: Entry::Batch { streams: options.streams },
            precision: options.precision,
            mtp: options.mtp && options.draft_model.is_none(),
            no_mtp: options.no_mtp || options.draft_model.is_some(),
            comparison: comparison.is_some(),
        },
        &checkpoint,
        &EnvKnobs::from_env(),
        host_memory,
    );
    let draft_setup = if let Some(draft_dir) = &options.draft_model {
        let (_, target_spec) = TextModel::probe_dflash2_target(&path)?;
        let manifest = vesperforge::dflash2::load_and_validate_manifest(draft_dir, true)?;
        vesperforge::dflash2::check_target_compatibility(&manifest.config, &target_spec)?;
        let quant = options
            .draft_quant
            .unwrap_or(vesperforge::dflash2::DraftQuant::Q4);
        Some((manifest, quant, target_spec))
    } else {
        None
    };
    // Flash lossless MTP is on by default for one to four streams: W lanes verify their pairs
    // in one 2W-row trunk pass (M5 Ultra, Qwen4-35B-A3B 200K W=4: 210.2 tok/s with MTP vs
    // 178.9 batched one-row decode). VESPERFORGE_FLASH_MTP=0|1 decides explicitly.
    let flash_mtp = policy.flash_mtp || options.mtp_file.is_some();
    let mut cache_lease = None;
    let mut configure_cache = |is_flash| {
        if (is_flash && m1_requested) || checkpoint.deepseek41 {
            cache.enter()?;
        } else if let Some(bytes) = policy.cache_limit_bytes {
            cache_lease = Some(vesperforge::governor::WiredLimitArbiter::global()
                .cache_lease(bytes).map_err(io::Error::other)?);
        }
        Ok(())
    };
    let manual_wired = options.wired_gib.filter(|_| !checkpoint.manages_wired_budget());
    if let Some(gib) = manual_wired {
        observer.wired_candidate("explicit", &[gib]);
    } else if let Some(rungs) = policy.wired_candidates_gib {
        observer.wired_candidate("automatic", rungs);
    }
    let wired_budget = match manual_wired {
        Some(gib) => glm_wired::Budget::for_checkpoint(
            gib,
            &path,
            policy.load,
            options.convert.target,
            options.streams,
            gguf.as_ref(),
        ).map(Some),
        None => {
            glm_wired::Budget::default_for_checkpoint(
                &path,
                policy.wired_candidates_gib,
                policy.load,
                options.convert.target,
                options.streams,
                gguf.as_ref(),
                draft_setup.as_ref().map(|(manifest, quant, _)| (&manifest.config, *quant)),
            )
        }
    }.inspect_err(|error| {
        if error
            .downcast_ref::<vesperforge::text::TextError>()
            .is_some_and(|error| error.is_wired_admission())
        {
            observer.wired_rejected("pool_planning");
        }
    })?;
    if wired_budget.is_none() && policy.wired_candidates_gib.is_some() {
        observer.wired_rejected("limits_unavailable");
    }
    let wired = wired_budget
        .map(|budget| {
            budget.enter_observed(|admission| {
                observer.wired_admission(admission);
                if !options.quiet {
                    eprintln!("glm_wired_limits {}", json!(admission));
                }
            })
        })
        .transpose()
        .inspect_err(|_| observer.wired_rejected("pool_admission"))?;
    if let Some(scope) = &wired {
        observer.wired_applied(Some(scope.receipt()));
    }
    let want_mtp = if options.no_mtp {
        Some(false)
    } else if options.mtp {
        Some(true)
    } else {
        None
    };
    if checkpoint.manages_wired_budget() || (checkpoint.deepseek41 && options.wired_gib.is_none()) {
        observer.wired_candidate("model", &[]);
    }
    let _deepseek_wired = if checkpoint.deepseek41 && options.wired_gib.is_none() {
        let lease = load_policy::configure_deepseek41_wired_with_mtp(&path, options.streams, want_mtp)
            .inspect_err(|error| {
                if error.is_wired_admission() {
                    observer.wired_rejected("pool_admission");
                }
            })?;
        observer.wired_applied(None);
        Some(lease)
    } else {
        None
    };
    let load = policy.load;
    observer.load_start();
    let mut model = load_policy::with_cli_mtp_override(want_mtp, || -> CliResult<_> {
        let model_limit = wired.as_ref().map(glm_wired::Scope::effective_model_limit_bytes);
        let model = if checkpoint.bailing || checkpoint.inkling2 || checkpoint.ernie55 || checkpoint.nemochonk {
            // A seekable request file has a known horizon, whereas a pipe prefetches the first valid
            // request unless `--context-length` was passed explicitly.
            let max_requested = if let Some(ctx) = options.context_length {
                ctx
            } else if matches!(input.source, InputSource::File(_)) {
                let core = TextCore::load(&path, gguf_config.as_ref(), &chat, 0, options.stream, options.quiet);
                request_file_context(BufReader::new(File::open(&options.requests)?), options.max_tokens, |request| {
                    let tools = dialect::canonical_tools(&request.tools).ok()?;
                    let (ids, _) = render_request_prompt(&chat, &core, request, &tools).ok()?;
                    Some(ids.len())
                })?
            } else {
                let core = TextCore::load(&path, gguf_config.as_ref(), &chat, 0, options.stream, options.quiet);
                input.prefetch_first_context(options.max_tokens, |request| {
                    let tools = dialect::canonical_tools(&request.tools).ok()?;
                    let (ids, _) = render_request_prompt(&chat, &core, request, &tools).ok()?;
                    Some(ids.len())
                })?
            };
            configure_cache(false)?;
            let mtp = matches!(load, load_policy::ModelLoad::Mtp);
            if checkpoint.nemochonk {
                TextModel::load_nemochonk_for_context(
                    &path,
                    options.streams,
                    max_requested,
                    options.wired_gib.map(|gib| gib << 30),
                )?
            } else if checkpoint.ernie55 {
                TextModel::load_ernie55_for_context(&path, options.streams, mtp, max_requested,
                    options.wired_gib.map(|gib| gib << 30))?
            } else if checkpoint.inkling2 {
                let external_draft_bytes = draft_setup
                    .as_ref()
                    .map(|(manifest, quant, _)| {
                        load_policy::dflash2_wired_reserve(&manifest.config, *quant, options.streams)
                    })
                    .transpose()?
                    .unwrap_or(0);
                TextModel::load_inkling2_for_context_with_draft(
                    &path, options.streams, mtp, max_requested,
                    options.wired_gib.map(|gib| gib << 30), external_draft_bytes,
                )?
            } else {
                TextModel::load_bailing_for_context(&path, options.streams, mtp, max_requested,
                    options.wired_gib.map(|gib| gib << 30))?
            }
        } else if options.mtp_file.is_some() || model_limit.is_some() {
            TextModel::load_cli_target_with_options(
                &path,
                gguf.as_ref(),
                options.streams,
                load,
                &options.convert,
                vesperforge::text::TextLoadOptions { wired_model_limit_bytes: model_limit, ..Default::default() },
                configure_cache,
            )?
        } else {
            load.load_batch_with_options(&path, options.streams, &options.convert, configure_cache)?
        };
        Ok(model)
    }).inspect_err(|error| {
        if error.downcast_ref::<vesperforge::text::TextError>()
            .is_some_and(|error| error.is_wired_admission())
        {
            observer.wired_rejected("pool_admission");
        }
    })?;
    if checkpoint.bailing || checkpoint.inkling2 || checkpoint.ernie55 || checkpoint.nemochonk {
        observer.wired_applied(None);
    }
    observer.loaded(&model, load, flash_mtp);
    if model.is_flash_next() {
        model.enable_flash_batch_defaults()?;
    }
    let loaded_dflash2 = draft_setup
        .map(|(manifest, quant, target_spec)| model.load_dflash2(manifest, quant, &target_spec))
        .transpose()?;
    let context_cache = options.context_cache.as_deref()
        .map(|dir| crate::open_context_cache(dir, options.quiet)).transpose()?.flatten();
    let snapshot_scope = context_cache.as_ref().map(|cache| -> CliResult<_> {
        let weights = model.fingerprint_source_weights(options.convert.cache.as_deref())?;
        Ok((CacheScope::durable(cache.clone()).waiting_for_ring(), weights))
    }).transpose()?;
    let moe_routes = model.flash_moe_routes()?;
    if !options.quiet && let Some(routes) = &moe_routes {
        eprintln!("Flash MoE {routes}");
    }
    let mut moe_route_start = [0u64; 3];
    unsafe { vf_flash_moe_route_counts(moe_route_start.as_mut_ptr()) };
    let glm_post_load_memory = model.is_glm().then(Memory::sample);
    let started = Instant::now();
    let observe_seeds = comparison.is_some()
        && std::env::var_os("VESPERFORGE_BATCH_COMPARE_SEEDS").is_some_and(|v| v == "1");
    let mut run = Run {
        observer,
        observe_margins,
        observe_seeds,
        glm_terminal_requires_eos: model.is_glm(),
        core: TextCore::load(&path, gguf_config.as_ref(), &chat, model.vocab_size(), options.stream, options.quiet),
        chat: &chat,
        output,
        comparison,
        token_sink,
        started,
        next_admit_seq: 0,
        stats: Stats::with_streams(options.streams),
        sentinel: Sentinel::new(options.sentinel),
        rotation: Rotation::default(),
        retired: Retired::default(),
        noted_lane_draft_disabled: false,
        noted_wide_draft: false,
    };
    let think = if checkpoint.ernie55 {
        let (open, close) = (vesperforge::ernie55_chat::Control::ThinkOpen, vesperforge::ernie55_chat::Control::ThinkClose);
        (Some(open as u32), Some(close as u32))
    } else if checkpoint.nemochonk {
        (chat.tokenizer.token_to_id("[THINK]"), chat.tokenizer.token_to_id("[/THINK]"))
    } else {
        (chat.tokenizer.token_to_id("<think>"), chat.tokenizer.token_to_id("</think>"))
    };
    let mut pending = VecDeque::new();
    let batch_prefill = model.prefill_batch_enabled() && !observe_margins;
    let mut seen = HashSet::new();
    let mut slots: Vec<Option<Lane<'_>>> = (0..options.streams).map(|_| None).collect();
    let mut cursor = 0;
    let mut exhausted = false;
    reclaim_telemetry::set_stage(Stage::Decode);
    let mut prefill_step = 0;
    let mut last_prefill_step_s = 0.0;
    let mut last_decode_tick_s = 0.0;
    let glm_hc_mix_origin = model.is_glm().then(|| {
        let mut dispatches = [0; 5];
        unsafe {
            vf_glm_hc_mix_dispatches(dispatches.as_mut_ptr());
            (vf_glm_hc_mix_count(), dispatches)
        }
    });
    loop {
        vesperforge::signal::check()?;
        let mut live = slots.iter().flatten().count();
        if live == 0 {
            cache.prefill_after(&mut run.retired, "idle")?;
        }
        let mode_of = |request: &Request| request.precision.unwrap_or(options.precision);
        'fill: for slot in 0..slots.len() {
            while slots[slot].is_none() {
                // Requests are read only when a slot is free, as before. A queue forms only
                // to look past a fast request for a waiting exact one.
                if pending.is_empty() {
                    if exhausted {
                        break 'fill;
                    }
                    match read_request(&mut input, live == 0, &mut run, &mut seen)? {
                        Read::Request(request) => pending.push_back(request),
                        Read::Pending => break 'fill,
                        Read::End => {
                            exhausted = true;
                            break 'fill;
                        }
                    }
                }
                if !exhausted && scheduler::should_look_ahead(pending.front().map(mode_of)) {
                    while pending.len() <= options.streams
                        && !pending.iter().any(|request| mode_of(request) == PrecisionMode::Exact)
                    {
                        match read_request(&mut input, false, &mut run, &mut seen)? {
                            Read::Request(request) => pending.push_back(request),
                            Read::Pending => break,
                            Read::End => {
                                exhausted = true;
                                break;
                            }
                        }
                    }
                }
                let modes: Vec<_> = pending.iter().map(mode_of).collect();
                let index = scheduler::next_admission(&modes).expect("a waiting request");
                let request = pending.remove(index).expect("a waiting request");
                cache.prefill_after(&mut run.retired, "admission")?;
                let id = request.id.clone();
                let line_no = request.line_no;
                let admitted_at = run.started.elapsed();
                // DeepSeek-V4.1 keeps each lane's requested mode because auto decode already
                // normalizes to exact while preserving the per-lane BOS sink guard. Other
                // models join the exact plan of an active exact lane.
                let requested = mode_of(&request);
                let mode = admitted_mode_for_model(
                    model.kind(),
                    requested,
                    slots.iter().flatten().map(|lane| lane.mode),
                );
                reclaim_telemetry::set_stage(Stage::SessionOpen);
                let admission = admit(&model, &chat, &run.core, request, options.max_tokens, admitted_at,
                            run.next_admit_seq, (requested, mode), options.streams, think,
                            options.context_length, snapshot_scope.as_ref().map(|(scope, weights)| (scope, *weights)),
                            options.mtp_file.is_some(), observe_margins, run.sentinel.mode);
                reclaim_telemetry::set_stage(Stage::Decode);
                match admission {
                    Ok(lane) => {
                        let draft_yielded = model.dflash2_loaded()
                            && !lane.session.dflash2_active()
                            && lane.core.supports_dflash2()
                            && !(model.kind() == precision::ModelKind::Inkling2 && lane.core.special);
                        if !options.quiet && draft_yielded && !run.noted_wide_draft {
                            eprintln!("vesperforge: note: using certified decode plan instead of --draft-model");
                            run.noted_wide_draft = true;
                        }
                        if !options.quiet && !run.noted_lane_draft_disabled {
                            if model.dflash2_loaded()
                                && (!lane.core.supports_dflash2()
                                    || (model.kind() == precision::ModelKind::Inkling2 && lane.core.special))
                            {
                                eprintln!(
                                    "vesperforge: note: disabled DFlash2 drafting for sampled or constrained batch lane"
                                );
                                run.noted_lane_draft_disabled = true;
                            } else if model.mtp_loaded()
                                && ((matches!(
                                    model.kind(),
                                    precision::ModelKind::Inkling2 | precision::ModelKind::Ernie55
                                ) && lane.core.special)
                                    || (!matches!(
                                        model.kind(),
                                        precision::ModelKind::Inkling2 | precision::ModelKind::Ernie55
                                    ) && !text_engine::session_mtp(model.kind(), true, lane.plan, !lane.core.special)))
                            {
                                eprintln!(
                                    "vesperforge: note: disabled greedy MTP drafting for sampled, constrained, or non-exact batch lane"
                                );
                                run.noted_lane_draft_disabled = true;
                            }
                        }
                        run.next_admit_seq += 1;
                        run.sentinel.count_request();
                        run.observer.admit(&lane.id, lane.plan);
                        slots[slot] = Some(lane);
                        live += 1;
                        run.stats.admissions[slot] += 1;
                        let admitted_s = run.started.elapsed().as_secs_f64();
                        run.token_event(|| json!({"event":"admit", "id":id, "admitted_s":admitted_s}))?;
                    }
                    Err((reason, detail)) => {
                        run.fail(Some(&id), reason, format!("line {line_no}: {detail}"))?;
                    }
                }
            }
        }

        if live == 0 {
            break;
        }
        run.stats.max_active_sessions = run.stats.max_active_sessions.max(live);
        let has_prefill = slots.iter().flatten().any(|lane| lane.generation.ids.is_empty());
        if !has_prefill {
            run.release_due(&model, &slots);
            cache.decode()?;
        }
        // Return to admission after each decode-only tick so freed slots can be reused.
        let budget = if has_prefill {
            let slice_max =
                decode_slice_max(std::env::var_os("VESPERFORGE_DECODE_SLICE_MAX").as_deref());
            let ready_remaining = || {
                slots.iter().flatten().filter_map(|lane| {
                    (!lane.generation.ids.is_empty())
                        .then(|| lane.generation.limit.saturating_sub(lane.generation.ids.len()))
                })
            };
            let min_pending_prefill = slots
                .iter()
                .flatten()
                .filter(|lane| lane.generation.ids.is_empty())
                .map(|lane| lane.session.remaining_prefill_tokens())
                .min();
            let converge = std::env::var_os("VESPERFORGE_DECODE_SLICE_MAX")
                .is_none()
                .then(|| sibling_converge(model.kind(), flash_mtp, model.mtp_loaded()))
                .flatten()
                .and_then(|converge| {
                    sibling_converge_decode_budget(min_pending_prefill, ready_remaining(), slice_max, converge)
                });
            if let Some(converge_budget) = converge {
                converge_budget
            } else {
                let min_prefill_s =
                    if model.kind() == precision::ModelKind::Qwen4Moe35B && !flash_mtp {
                        QWEN4_SHORT_TAIL_PREFILL_MIN_S
                    } else {
                        SHORT_TAIL_PREFILL_MIN_S
                    };
                decode_budget_with_min_prefill(
                    last_prefill_step_s,
                    last_decode_tick_s,
                    ready_remaining(),
                    slice_max,
                    min_prefill_s,
                )
            }
        } else {
            1
        };
        for _ in 0..budget {
            vesperforge::signal::check()?;
            run.release_due(&model, &slots);
            let start = Instant::now();
            if !decode_tick(&model, &mut slots, &mut run)? {
                break;
            }
            last_decode_tick_s = start.elapsed().as_secs_f64();
        }
        if has_prefill {
            prefill_step += 1;
            reclaim_telemetry::set_stage(Stage::PrefillStep(prefill_step));
            run.retired.release("prefill");
            let start = Instant::now();
            if !batch_prefill
                || !prefill_cohort(&model, &mut slots, &mut cursor, &mut run)?
            {
                prefill_tick(&mut slots, &mut cursor, &mut run, glm_hc_mix_origin.is_some())?;
            }
            last_prefill_step_s = start.elapsed().as_secs_f64();
            reclaim_telemetry::set_stage(Stage::Decode);
        }
    }
    let wall = started.elapsed().as_secs_f64();
    if context_cache.is_some() {
        run.retired.release("idle");
        drop(snapshot_scope);
        crate::finish_context_cache(context_cache, options.context_cache_max_gib, options.quiet)?;
    }
    let memory = Memory::sample();
    let m1_cache_restored = cache.restore()?;
    let mut native = [0u64; 15];
    unsafe { vf_flash_batch_counts(native.as_mut_ptr()) };
    let mut hc = [0u64; 10];
    unsafe { vf_flash_batch_hc_v2_counts(hc.as_mut_ptr()) };
    let mut projections = [0u64; 20];
    unsafe { vf_flash_batch_shared_projection_counts(projections.as_mut_ptr()) };
    let mut router = [0u64; 15];
    unsafe { vf_flash_router_counts(router.as_mut_ptr()) };
    let mut batch_qsa = [0u64; 10];
    unsafe { vf_flash_batch_qsa_counts(batch_qsa.as_mut_ptr()) };
    let mut row_qmv = [0u64; 5];
    unsafe { vf_flash_batch_row_exact_qmv_counts(row_qmv.as_mut_ptr()) };
    let mut singleton = [0u64; 5];
    unsafe { vf_flash_singleton_counts(singleton.as_mut_ptr()) };
    let mut gate_up = [0u64; 3];
    unsafe { vf_flash_prefill_gate_up_usage(gate_up.as_mut_ptr()) };
    let mut qsa = [0u64; 4];
    unsafe { vf_flash_qsa_counts(qsa.as_mut_ptr()) };
    let mut pipeline = [0u64; 3];
    unsafe { vf_flash_prefill_pipeline_counts(pipeline.as_mut_ptr()) };
    let mut qwen_attention = [0u64; 2];
    unsafe { vf_qwen27_shared_attention_counts(qwen_attention.as_mut_ptr()) };
    let mut row_exact = [0u64; 5];
    unsafe { vf_qwen27_row_exact_counts(row_exact.as_mut_ptr()) };
    let mut qwen_modes = [0u64; 3];
    unsafe { vf_qwen27_batch_modes(qwen_modes.as_mut_ptr()) };
    let mut prefill = [0u64; 8];
    unsafe { vf_qwen27_prefill_timing(prefill.as_mut_ptr()) };
    let stats = &run.stats;
    let failed = stats.failed;
    let completed = stats.completed;
    let mut summary = json!({
        "type":"summary", "completed":completed, "failed":failed,
        "max_active_sessions":stats.max_active_sessions, "slot_admissions":stats.admissions,
        "decode_ticks_by_width":stats.ticks,
        "native_batch_ticks_by_width":&native[..5],
        "shared_layers_by_width":&native[5..10],
        "fused_moe_layers_by_width":&native[10..],
        "router_gemv_calls_by_width":&router[..5],
        "router_select_calls_by_width":&router[5..10],
        "router_softmax_calls_by_width":&router[10..],
        "hc_v2_groups_by_width":&hc[..5],
        "hc_v2_write_groups_by_width":&hc[5..],
        "shared_gdn_projection_layers_by_width": &projections[..5],
        "shared_full_projection_layers_by_width": &projections[5..10],
        "shared_ple_projection_layers_by_width": &projections[10..15],
        "wide_attention_projection_layers_by_width": &projections[15..],
        "row_exact_qmv_groups_by_width": row_qmv,
        "m1_cache_enabled":m1_cache_restored.is_some(),
        "m1_decode_transitions":cache.decode_transitions,
        "m1_prefill_restores":cache.prefill_restores,
        "qsa_selector_calls":singleton[0], "qsa_bank_updates":singleton[1], "qsa_bank_grows":singleton[2],
        "hc_cross_writes":singleton[3], "hc_cross_flushes":singleton[4],
        "prep_qk_calls":unsafe { vf_flash_qk_prep_count() },
        "ple_packed_decode_calls":unsafe { vf_flash_ple_packed_count() },
        "kv_reuse_calls":unsafe { vf_flash_kv_reuse_count() },
        "prefill_layer_evals":unsafe { vf_flash_prefill_layer_eval_count() },
        "prefill_gate_up_probe":gate_up, "qsa_rows":qsa,
        "decode_steps":stats.decoded, "decode_seconds":stats.decode_seconds,
        "tg_active_seconds":stats.decode_seconds,
        "native_tg_active":token_rate(stats.decoded, stats.decode_seconds),
        "wall_seconds":wall,
        "physical_peak_bytes":memory.footprint_peak_bytes,
        "mlx_peak_bytes":memory.mlx_peak_bytes,
        "swap_increase_bytes":memory.system_swap_used_bytes.saturating_sub(swap_before),
    });
    if let Some(routes) = moe_routes {
        let mut counts = [0u64; 3];
        unsafe { vf_flash_moe_route_counts(counts.as_mut_ptr()) };
        let [prefill, decode, shared] =
            std::array::from_fn(|i| counts[i].saturating_sub(moe_route_start[i]));
        summary["flash_moe_routes"] = json!({
            "capabilities": routes,
            "flash_prefill_seg_calls": prefill,
            "flash_decode_moe_calls": decode,
            "shared_expert_calls": shared,
        });
    }
    summary["decode_seconds_by_width"] = json!(stats.decode_seconds_by_width);
    // The same figures without the calls that only ran warm-up lanes.
    summary["timed_decode_ticks_by_width"] = json!(stats.timed_ticks);
    summary["timed_decode_seconds_by_width"] = json!(stats.timed_decode_seconds_by_width);
    summary["timed_decode_steps"] = json!(stats.timed_decoded);
    summary["timed_native_tg_active"] = json!(stats.timed_rate());
    let mut bulk_hc = [0_u64; 2];
    unsafe { vf_flash_hc_bulk_counts(bulk_hc.as_mut_ptr()) };
    summary["flash_bulk_hc_calls"] = json!(bulk_hc);
    if let Some(limit) = m1_cache_restored {
        summary["m1_cache_restored_bytes"] = json!(limit);
    }
    summary["prefill_pipeline"] = json!(pipeline);
    summary["gdn_tb12_calls"] = json!(unsafe { vf_flash_gdn_tb12_count() });
    summary["gdn_prefill_prework_calls"] = json!(unsafe { vf_flash_gdn_prefill_prework_count() });
    summary["qsa_indexed_decode_calls"] = json!(unsafe { vf_flash_qsa_indexed_decode_count() });
    let mut flash_mtp = [0u64; 10];
    unsafe { vf_flash_mtp_counts(flash_mtp.as_mut_ptr()) };
    summary["flash_mtp"] = json!({
        "enabled": model.is_flash_next() && model.mtp_loaded(),
        "drafts": flash_mtp[0], "verify_steps": flash_mtp[1], "accepted": flash_mtp[2],
        "committed": flash_mtp[3], "folded_rows": flash_mtp[4], "draft_rows": flash_mtp[5],
        "checked_steps": flash_mtp[6],
        "acceptance": (flash_mtp[1] > 0).then(|| flash_mtp[2] as f64 / flash_mtp[1] as f64),
    });
    summary["qsa_decode_topk_rows"] = json!(flash_mtp[7]);
    summary["qsa_index_f32_mirror"] = json!({"builds": flash_mtp[8], "rows_converted": flash_mtp[9]});
    if model.mtp_loaded() {
        summary["mtp"] = stats.mtp_summary();
    }
    if model.kind() == precision::ModelKind::DeepSeek41 {
        let calls = vesperforge::text::dsv41_nax_sparse_prefill_calls();
        if calls > 0 {
            summary["dsv41_nax_sparse_prefill_calls"] = json!(calls);
        }
        let [unmasked_calls, unmasked_rows, masked_calls, masked_rows] =
            vesperforge::text::dsv41_indexer_shard_stats();
        summary["dsv41_indexer_shards"] = json!({
            "unmasked": {"calls": unmasked_calls, "rows": unmasked_rows},
            "masked": {"calls": masked_calls, "rows": masked_rows},
        });
    }
    if stats.deepseek_copy_steps > 0 {
        summary["deepseek_copy"] = json!({
            "steps": stats.deepseek_copy_steps,
            "draft_steps": stats.deepseek_copy_draft_steps,
            "draft_tokens": stats.deepseek_copy_draft_tokens,
            "accepted": stats.deepseek_copy_accepted,
            "committed": stats.deepseek_copy_committed,
            "tokens_per_step": stats.deepseek_copy_committed as f64 / stats.deepseek_copy_steps as f64,
        });
    }
    if stats.history_copy.steps > 0 {
        summary["history_copy"] = json!(stats.history_copy);
    }
    if stats.deepseek_dspark_loaded || stats.deepseek_dspark_steps > 0 {
        summary["dspark"] = json!({
            "dspark_loaded": stats.deepseek_dspark_loaded,
            "steps": stats.deepseek_dspark_steps,
            "draft_tokens": stats.deepseek_dspark_draft_tokens,
            "accepted": stats.deepseek_dspark_accepted,
            "committed": stats.deepseek_dspark_committed,
            "copy_short_circuits": stats.deepseek_dspark_copy_short_circuits,
            "acceptance": (stats.deepseek_dspark_draft_tokens > 0)
                .then(|| stats.deepseek_dspark_accepted as f64 / stats.deepseek_dspark_draft_tokens as f64),
            "tokens_per_step": (stats.deepseek_dspark_steps > 0)
                .then(|| stats.deepseek_dspark_committed as f64 / stats.deepseek_dspark_steps as f64),
            "batch_k_cap": load_policy::deepseek41_dspark_batch_k(options.streams, checkpoint.deepseek41_trellis),
        });
    }
    if !run.retired.stats().is_empty() {
        let mut releases = serde_json::Map::new();
        for (&reason, &(sessions, total_ms)) in run.retired.stats() {
            releases.insert(
                reason.to_string(),
                json!({"sessions": sessions, "total_ms": (total_ms * 1e3).round() / 1e3}),
            );
        }
        summary["retired_releases"] = Value::Object(releases);
    }
    let mut batch_kernels = [0u64; 17];
    unsafe { vf_batch_kernel_counts(batch_kernels.as_mut_ptr()) };
    summary["batch_kernels"] = json!({
        "glm_hc_prefill": {
            "calls": batch_kernels[0], "rows": batch_kernels[1], "normalize": batch_kernels[2],
            "collapse": batch_kernels[3], "expand": batch_kernels[4],
        },
        "glm_kda_prefill": {
            "launches": batch_kernels[5], "lanes": batch_kernels[6], "rows": batch_kernels[7],
            "merged_segments": batch_kernels[8], "fallback_lanes": batch_kernels[9],
        },
        "glm_fast_select": {
            "probes": batch_kernels[10], "disabled": batch_kernels[11], "calls": batch_kernels[12],
        },
        "flash_moe_epilogue": {
            "probe_passed": batch_kernels[13], "route_map_calls": batch_kernels[14],
            "combine_calls": batch_kernels[15], "routed_rows": batch_kernels[16],
        },
    });
    let mut fused_kernels = [0u64; 11];
    unsafe { vf_fused_kernel_counts(fused_kernels.as_mut_ptr()) };
    summary["fused_kernels"] = json!({
        "glm_hc_prefill_stock_tree_calls": fused_kernels[10],
        "glm_hc_decode": {
            "sites": fused_kernels[0], "deferred": fused_kernels[1], "flushes": fused_kernels[2],
        },
        "glm_kda_decode_layers": fused_kernels[3],
        "glm_moe_decode_v2": {
            "layers": fused_kernels[4], "in_kernel_selected": fused_kernels[5],
        },
        "glm_mla_hoisted_layers": fused_kernels[6],
        "flash_qsa_pair_rows": fused_kernels[7],
        "flash_ple_pair_gathers": fused_kernels[8],
        "verify_device_readouts": fused_kernels[9],
    });
    summary["qsa_indexed_batch_lane_calls_by_width"] = json!(&batch_qsa[..5]);
    summary["qk_prep_batch_dispatches_by_width"] = json!(&batch_qsa[5..]);
    summary["qwen27_shared_delta_layers"] = json!(qwen_attention[0]);
    summary["qwen27_shared_full_layers"] = json!(qwen_attention[1]);
    summary["row_exact_projection_calls_by_width"] = json!(row_exact);
    let nax_verify = vesperforge::text::nax_verify_qmv_calls_by_width();
    let nax_verify_wide = vesperforge::text::nax_verify_qmv_wide_calls();
    summary["nax_verify_qmv_calls_by_width"] = json!(nax_verify);
    summary["nax_verify_qmv_wide_calls"] = json!(nax_verify_wide);
    if nax_verify[8] > 0 {
        summary["nax_verify_qmv_calls_8"] = json!(nax_verify[8]);
    }
    summary["nax_verify_sdpa_calls_by_width"] = json!(vesperforge::text::nax_verify_sdpa_calls_by_width().as_slice());
    summary["qwen27_paired_four_projections"] = json!(qwen_modes[0]);
    summary["qwen27_stock_m4_layers"] = json!(qwen_modes[1]);
    summary["qwen27_stock_m4_projections"] = json!(qwen_modes[2]);
    summary["qwen27_prefill_single_seed_calls"] = json!(prefill[0]);
    summary["qwen27_prefill_single_seed_trunk_ns"] = json!(prefill[1]);
    summary["qwen27_prefill_single_seed_readout_ns"] = json!(prefill[2]);
    summary["qwen27_prefill_native_cohort_calls"] = json!(prefill[3]);
    summary["qwen27_prefill_cohort_seed_calls"] = json!(prefill[4]);
    summary["qwen27_prefill_cohort_trunk_ns"] = json!(prefill[5]);
    summary["qwen27_prefill_cohort_readout_ns"] = json!(prefill[6]);
    summary["qwen27_prefill_async_submissions"] = json!(prefill[7]);
    summary["precision"] = json!({
        "default": options.precision,
        "certification_version": precision::CERTIFICATION_VERSION,
    });
    if run.sentinel.enabled() {
        summary["sentinel"] = run.sentinel.summary(wall, None);
    }
    summary["cohort_prefill_steps"] = json!(stats.cohort_prefill_steps);
    summary["cohort_prefill_seconds"] = json!(stats.cohort_prefill_seconds);
    report_reclaim_summary(&mut summary, vesperforge::text::device_gpu_cores(), reclaim_telemetry::report());
    if let Some((hc_origin, dispatch_origin)) = glm_hc_mix_origin {
        summary["glm_hc_mix_calls"] = json!(unsafe { vf_glm_hc_mix_count() } - hc_origin);
        summary["glm_hc_mix_prefill_calls"] = json!(stats.glm_hc_mix_prefill_calls);
        let mut dispatches = [0; 5];
        unsafe { vf_glm_hc_mix_dispatches(dispatches.as_mut_ptr()) };
        for (count, origin) in dispatches.iter_mut().zip(dispatch_origin) {
            *count -= origin;
        }
        summary["glm_hc_mix_dispatches_by_width"] = json!(dispatches);
        let mut routes = [0u64; 65];
        unsafe { vf_glm_batch_counts(routes.as_mut_ptr()) };
        let fields = ["kda", "mla", "dense", "head", "shared_expert"];
        let counts = |start: usize| -> serde_json::Map<String, Value> {
            fields.iter().enumerate().map(|(index, name)| {
                let offset = start + index * 5;
                (name.to_string(), json!(&routes[offset..offset + 5]))
            }).collect()
        };
        let (mut sparse, mut kda, mut moe, mut convolution) =
            ([0; 3], [0; 2], [0; 4], [0; 4]);
        unsafe {
            vf_glm_sparse_prefill_counts(sparse.as_mut_ptr());
            vf_glm_kda_prefill_counts(kda.as_mut_ptr());
            vf_glm_moe_counts(moe.as_mut_ptr());
            vf_glm_conv_tail_counts(convolution.as_mut_ptr());
        }
        summary["glm_prefill"] = json!({
            "sparse":sparse, "kda_prework":kda,
            "sorted_moe_layers":moe[0], "sorted_moe_routes":moe[1],
            "owned_convolution_tails":convolution[0],
        });
        let mut route_policy = [0_u64; 4];
        unsafe { vf_glm_decode_route_policy(route_policy.as_mut_ptr()) };
        summary["glm_decode_route_policy"] = json!({
            "router_width_mask": route_policy[0], "routed_moe_width_mask": route_policy[1],
            "hc_mix_width_mask": route_policy[2],
            "hc_mix_batch_width_mask": route_policy[3],
        });
        let mut router = [[0_u64; 8]; 5];
        unsafe { vf_glm_router_counts(router.as_mut_ptr().cast()) };
        if router.iter().flatten().any(|count| *count != 0) {
            summary["glm_router_by_width"] = json!(router);
        }
        let mut shared_moe = [0_u64; 10];
        unsafe { vf_glm_batched_shared_moe_counts(shared_moe.as_mut_ptr()) };
        summary["glm_batched_shared_moe"] = json!({
            "width_mask": unsafe { vf_glm_batch_shared_moe_width_mask() },
            "layers_by_width": &shared_moe[..5],
            "verified_by_width": &shared_moe[5..],
        });
        let mut routed_batch = [0_u64; 10];
        unsafe { vf_glm_batched_routed_counts(routed_batch.as_mut_ptr()) };
        if routed_batch.iter().any(|count| *count != 0) {
            summary["glm_batched_routed"] = json!({
                "layers_by_width":routed_batch[..5],
                "verified_by_width":routed_batch[5..],
            });
        }
        summary["glm_batch"] = json!({
            "shared_projections_by_width":counts(0),
            "fallback_projections_by_width":counts(25),
            "kda_lanes_by_width":&routes[50..55],
            "mla_lanes_by_width":&routes[55..60],
            "routed_singleton_layers_by_width":&routes[60..65],
        });
    }
    if let Some(memory) = glm_post_load_memory {
        summary["glm_post_load_memory"] = json!(memory);
    }
    if let (Some(loaded), Some(output_streams)) = (&loaded_dflash2, stats.dflash2_output_streams()) {
        let merge_copy = model.kind() == precision::ModelKind::Qwen27;
        let verify_steps = if merge_copy {
            stats.dflash2_verify_steps.saturating_add(stats.dflash2_copy.steps)
        } else {
            stats.dflash2_verify_steps
        };
        let draft_tokens = if merge_copy {
            stats.dflash2_draft_tokens.saturating_add(stats.dflash2_copy.draft_tokens)
        } else {
            stats.dflash2_draft_tokens
        };
        let accepted = if merge_copy {
            stats.dflash2_accepted.saturating_add(stats.dflash2_copy.accepted)
        } else {
            stats.dflash2_accepted
        };
        let committed = if merge_copy {
            stats.dflash2_committed.saturating_add(stats.dflash2_copy.committed)
        } else {
            stats.dflash2_committed
        };
        summary["external_draft"] = json!(vesperforge::dflash2::ExternalDraftReceipt::from_run(
            &loaded.manifest,
            loaded.quant,
            loaded.resident_bytes,
            verify_steps,
            draft_tokens,
            accepted,
            committed,
            stats.dflash2_sentinel_disabled_steps,
            &output_streams,
            stats.dflash2_sampling_active,
            stats.dflash2_verify_plan,
        ));
        if model.is_flash_next() {
            summary["external_draft"]["tap_adapter"] = json!(loaded.tap_adapter);
        }
    }
    if let Some(ple_stream) = model.ple_stream_summary() {
        summary["ple_stream"] = json!(ple_stream);
    }
    // No session may outlive the model.
    let (output, observer) = run.into_output();
    if let Some(scope) = wired {
        drop(slots);
        drop(model);
        let restored = scope.finish();
        match &restored {
            Ok(receipt) => summary["glm_wired"] = json!(receipt),
            Err(_) => summary["glm_wired_restore_failed"] = json!(true),
        }
        observer.row(&summary);
        emit_row(output, &summary)?;
        restored?;
    } else {
        observer.row(&summary);
        emit_row(output, &summary)?;
    }
    if failed != 0 || completed == 0 {
        return Err("Batch ended with no requests or with request errors".into());
    }
    Ok(())
}

#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../tests/support/bailing.rs"]
mod bailing_fixture;

#[cfg(test)]
static WIRED_ARBITER_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
fn load_bailing_session_fixture(
    tag: &str,
) -> (
    std::sync::MutexGuard<'static, ()>,
    bailing_fixture::BailingFixture,
    TextModel,
    Chat,
) {
    let guard = WIRED_ARBITER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let fixture = bailing_fixture::session_fixture(tag, false, false);
    let model = TextModel::load(fixture.root()).unwrap();
    let chat = Chat::load(fixture.root()).unwrap();
    (guard, fixture, model, chat)
}

fn literal_stop_reason(ignore_eos: bool, hit_literal_stop: bool) -> Option<&'static str> {
    (!ignore_eos && hit_literal_stop).then_some("stop")
}

/// The parser ends a lane at a dialect stop or after its first tool call. `--ignore-eos`
/// keeps generating to the token limit through both, like through EOS and literal stops.
fn tool_call_stop_reason(ignore_eos: bool) -> Option<&'static str> {
    (!ignore_eos).then_some("tool_calls")
}

fn checkpoint_max_context(path: &Path, gguf_config: Option<&Value>) -> Option<usize> {
    let from_json = |value: &Value| {
        value
            .get("max_position_embeddings")
            .or_else(|| value.get("text_config").and_then(|text| text.get("max_position_embeddings")))
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
    };
    if let Some(config) = gguf_config {
        return from_json(config);
    }
    let bytes = std::fs::read(path.join("config.json")).ok()?;
    let config: Value = serde_json::from_slice(&bytes).ok()?;
    from_json(&config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_batch_eligibility_excludes_serial_plans_and_external_draft_tails() {
        use precision::ModelKind::{Bailing, Ernie55, Glm53, Inkling2, Qwen27};

        for (kind, plan, external_draft, expected) in [
            (Bailing, Plan::C_BAILING_PREFILL, false, true),
            (Ernie55, Plan::C_ERNIE55_PREFILL, false, true),
            (Glm53, Plan::EXACT, false, true),
            (Inkling2, Plan::EXACT, false, true),
            (Bailing, Plan::C_VERIFY_NAX_QMV, false, false),
            (Ernie55, Plan::C_VERIFY_NAX_QMV, false, false),
            (Inkling2, Plan::C_VERIFY_NAX_QMV, false, false),
            (Qwen27, Plan::EXACT, false, true),
            (Qwen27, Plan::EXACT, true, false),
            (Qwen27, Plan::C_QWEN_DFLASH_QMM, true, false),
        ] {
            assert_eq!(can_batch_sampled(kind, plan, external_draft), expected);
        }
    }

    #[test]
    fn batch_glm53_auto_and_fast_resolve_to_exact_without_candidate_override() {
        if precision::candidate_plan_override() != Ok(None) {
            return;
        }
        for mode in [PrecisionMode::Auto, PrecisionMode::Fast, PrecisionMode::Exact] {
            for context in [(8_192, 128), (65_536, 128), (262_144, 128)] {
                for width in 1..=4 {
                    for special in [false, true] {
                        let (base, external_draft) = lane_plan(
                            precision::ModelKind::Glm53,
                            mode,
                            context,
                            width,
                            special,
                            false,
                            true,
                            false,
                            || true,
                            || false,
                            || true,
                        )
                        .unwrap();
                        assert_eq!(
                            (base, external_draft),
                            (Plan::EXACT, false),
                            "mode {mode:?} context {context:?} width {width} special {special}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sampled_decode_tick_matches_serial_and_isolates_errors() {
        let (_guard, fixture, model, chat) = load_bailing_session_fixture("batch-sampled-decode");
        let grammar = |allowed| {
            let mut bytes = vec![None; model.vocab_size()];
            if allowed {
                bytes[4] = Some(b"{}".to_vec());
            }
            Arc::new(
                Grammar::compile(
                    &GrammarSpec::Json {
                        schema: None,
                        strict: true,
                    },
                    None,
                    Arc::new(Vocabulary::new(bytes)),
                    &chat.eos_token_ids,
                )
                .unwrap(),
            )
        };
        let masked = grammar(true);
        let empty = grammar(false);

        #[derive(PartialEq)]
        enum Scenario {
            Tick,
            EmptyMask,
            BadInput,
            Reversed,
            FailedSession,
        }
        for (width, greedy_peer, scenario) in [
            (2, true, Scenario::Tick),
            (3, true, Scenario::EmptyMask),
            (4, false, Scenario::Tick),
            (2, false, Scenario::BadInput),
            (2, false, Scenario::Reversed),
            (2, false, Scenario::FailedSession),
        ] {
            let bad_input = scenario == Scenario::BadInput;
            let empty_mask = scenario == Scenario::EmptyMask;
            let mut output = Vec::new();
            let mut run = Run {
                observer: &mut (),
                chat: &chat,
                core: TextCore::load(fixture.root(), None, &chat, model.vocab_size(), false, true),
                output: &mut output,
                comparison: None,
                token_sink: None,
                observe_margins: false,
                observe_seeds: false,
                glm_terminal_requires_eos: false,
                started: Instant::now(),
                next_admit_seq: 0,
                stats: Stats::with_streams(4),
                sentinel: Sentinel::new(SentinelMode::Off),
                rotation: Rotation::default(),
                retired: Retired::default(),
                noted_lane_draft_disabled: false,
                noted_wide_draft: false,
            };
            let prepare = |slot: usize| {
                let sampling = if slot < width {
                    json!({"temperature": 0.7, "seed": 73 + slot})
                } else {
                    Value::Null
                };
                let request = serde_json::from_value(json!({
                    "id": format!("lane-{slot}"),
                    "prompt_ids": vec![1; 3 + slot],
                    "ignore_eos": true,
                    "sampling": sampling,
                    "warmup": slot == 0,
                }))
                .unwrap();
                let mut lane = admit(
                    &model,
                    &chat,
                    &run.core,
                    request,
                    64,
                    Duration::ZERO,
                    slot as u64,
                    (PrecisionMode::Exact, PrecisionMode::Exact),
                    4,
                    (None, None),
                    None,
                    None,
                    false,
                    false,
                    SentinelMode::Off,
                )
                .unwrap();
                assert!(!lane.session.is_decode_ready());
                let seed = lane.session.prefill_step_greedy().unwrap().unwrap();
                assert!(lane.session.is_decode_ready());
                let input = if bad_input && slot == 1 {
                    u32::MAX
                } else {
                    seed
                };
                lane.generation.ids.push(input);
                if slot == 1 || (empty_mask && slot == width - 1) {
                    let grammar = if slot == 1 { &masked } else { &empty };
                    lane.core.spec.temperature = 0.0;
                    lane.core.grammar = Some(grammar.clone());
                    lane.core.constraint = Some(Constraint::new(grammar.clone()));
                    assert_eq!(lane.core.mask().unwrap().count(), usize::from(slot == 1));
                }
                lane
            };
            let count = width + usize::from(greedy_peer);
            let mut slots: Vec<_> = (0..count).map(|slot| Some(prepare(slot))).collect();
            let expected: Vec<_> = (0..count)
                .map(|slot| {
                    let mut lane = prepare(slot);
                    let input = lane.generation.ids[0];
                    let mask = lane.core.mask();
                    lane.session.decode_sampled(
                        input,
                        &lane.core.spec,
                        mask.as_ref().map(|mask| mask.words.as_slice()),
                        None,
                    )
                })
                .collect();

            if scenario == Scenario::FailedSession {
                let lane = slots[1].as_mut().unwrap();
                let input = lane.generation.ids[0];
                let mask = grammar::TokenMask::empty(model.vocab_size());
                let err = lane
                    .session
                    .decode_sampled(input, &lane.core.spec, Some(&mask.words), None)
                    .unwrap_err();
                assert_eq!(err.to_string(), "sampling found no finite allowed token");
                assert!(!lane.session.is_decode_ready());

                decode_sampled_group(&model, &mut slots, &[1, 0], &mut run).unwrap();
                assert!(slots.iter().all(Option::is_none));
                assert_eq!(run.stats.ticks, [0; 5]);
                assert_eq!(run.stats.decoded, 0);
                assert_eq!(run.stats.failed, 2);
                let output = std::str::from_utf8(&output).unwrap();
                assert_eq!(
                    output
                        .matches("decode lanes must be ready sessions of one model")
                        .count(),
                    2
                );
                continue;
            }
            if scenario == Scenario::Reversed {
                decode_sampled_group(&model, &mut slots, &[1, 0], &mut run).unwrap();
            } else {
                assert!(decode_tick(&model, &mut slots, &mut run).unwrap());
            }
            let mut ticks = [0; 5];
            let mut timed_ticks = [0; 5];
            if bad_input {
                ticks[1] = 1;
            } else {
                ticks[width] = 1;
                timed_ticks[width] = 1;
                ticks[1] = usize::from(greedy_peer);
                timed_ticks[1] = usize::from(greedy_peer);
            }
            assert_eq!(run.stats.ticks, ticks);
            assert_eq!(run.stats.timed_ticks, timed_ticks);
            let decoded = count - usize::from(bad_input || empty_mask);
            assert_eq!(run.stats.decoded, decoded);
            assert_eq!(run.stats.timed_decoded, decoded - 1);
            assert_eq!(run.stats.failed, count - decoded);
            for (slot, (lane, expected)) in slots.iter().zip(expected).enumerate() {
                match expected {
                    Ok(token) => {
                        let lane = lane.as_ref().unwrap();
                        assert_eq!(&lane.generation.ids[1..], &[token]);
                        assert_eq!(lane.session.consumed(), 4 + slot);
                        assert!(lane.session.is_decode_ready());
                        assert_eq!(lane.session.savepoint_depth(), 0);
                        if slot == 1 {
                            assert_eq!(token, 4);
                        }
                    }
                    Err(_) => assert!(lane.is_none()),
                }
            }
        }
    }

    #[test]
    fn committed_block_stops_immediately_at_sentinel_rewind() {
        let (_guard, fixture, model, chat) = load_bailing_session_fixture("batch-rewind");
        let mut output = Vec::new();
        let mut run = Run {
            observer: &mut (),
            chat: &chat,
            core: TextCore::load(fixture.root(), None, &chat, model.vocab_size(), false, true),
            output: &mut output, comparison: None, token_sink: None,
            observe_margins: false, observe_seeds: false, glm_terminal_requires_eos: false,
            started: Instant::now(), next_admit_seq: 0, stats: Stats::with_streams(4),
            sentinel: Sentinel::new(SentinelMode::Active), rotation: Rotation::default(),
            retired: Retired::default(), noted_lane_draft_disabled: false, noted_wide_draft: false,
        };
        let request = serde_json::from_value(json!({"id": "rewind", "prompt_ids": [1, 3, 7]})).unwrap();
        let mut lane = admit(&model, &chat, &run.core, request, 64, Duration::ZERO, 0,
                             (PrecisionMode::Exact, PrecisionMode::Exact), 1, (None, None), None, None, false, false, SentinelMode::Active).unwrap();
        assert!(lane.session.prefill_step_greedy().unwrap().is_some());
        lane.plan = Plan::C_QWEN_DFLASH_QMM;
        lane.session.set_plan(lane.plan).unwrap();
        if let Some(cfg) = lane.core.parser_cfg.as_mut() {
            cfg.starts_in_reasoning = true;
        }
        lane.core.think_starts_in_reasoning = true;
        lane.core.restart(&chat, &[]).unwrap();
        let mut slots = [Some(lane)];
        assert!(run.accept(&mut slots, 0, 3, None, Duration::ZERO).unwrap());
        let guard = &slots[0].as_ref().unwrap().guard;
        assert!(guard.frontier.is_some());
        assert!(!guard.decoded_lossy);
        assert!(!run.trigger(&mut slots, 0, Trigger::Contract, Duration::ZERO).unwrap());
        let lane = slots[0].as_mut().unwrap();
        assert!(lane.guard.frontier.is_some());
        // The block below stands in for output from a lossy verification.
        lane.guard.decoded_lossy = true;
        lane.mtp_draft = Some(9);
        run.accept_committed(&mut slots, 0, &[3; 30], false, Duration::ZERO, None).unwrap();
        run.accept_committed(&mut slots, 0, &[3, 21, 22], false, Duration::ZERO, None).unwrap();
        let lane = slots[0].as_ref().unwrap();
        assert_eq!(lane.guard.rewound_for, Some(Trigger::Repetition));
        assert!(!lane.guard.decoded_lossy);
        assert_eq!(lane.session.consumed(), 3);
        assert_eq!(lane.plan, Plan::EXACT);
        assert_eq!(lane.generation.ids, [3]);
        assert_eq!(lane.mtp_draft, None);
        assert_eq!(run.stats.decoded, 31);
    }

    #[test]
    fn sampled_decode_rewinds_only_for_nonfinite_text_logits() {
        let (_guard, fixture, model, chat) = load_bailing_session_fixture("batch-sampled-nonfinite");
        for (message, rewind) in [
            ("non-finite text logits", true),
            ("sampling found no finite allowed token", false),
        ] {
            let mut output = Vec::new();
            let mut run = Run {
                observer: &mut (),
                chat: &chat,
                core: TextCore::load(fixture.root(), None, &chat, model.vocab_size(), false, true),
                output: &mut output, comparison: None, token_sink: None,
                observe_margins: false, observe_seeds: false, glm_terminal_requires_eos: false,
                started: Instant::now(), next_admit_seq: 0, stats: Stats::with_streams(4),
                sentinel: Sentinel::new(SentinelMode::Active), rotation: Rotation::default(),
                retired: Retired::default(), noted_lane_draft_disabled: false, noted_wide_draft: false,
            };
            let request = serde_json::from_value(json!({
                "id": "sample", "prompt_ids": [1, 3, 7], "sampling": {"temperature": 0.7},
            })).unwrap();
            let mut lane = admit(&model, &chat, &run.core, request, 64, Duration::ZERO, 0,
                                 (PrecisionMode::Exact, PrecisionMode::Exact), 1, (None, None), None, None, false, false, SentinelMode::Active).unwrap();
            assert!(lane.core.special);
            assert!(lane.session.prefill_step_greedy().unwrap().is_some());
            lane.plan = Plan::C_VERIFY_NAX_QMV;
            lane.session.set_plan(lane.plan).unwrap();
            if let Some(cfg) = lane.core.parser_cfg.as_mut() {
                cfg.starts_in_reasoning = true;
            }
            lane.core.think_starts_in_reasoning = true;
            lane.core.restart(&chat, &[]).unwrap();
            let mut slots = [Some(lane)];
            assert!(run.accept(&mut slots, 0, 3, None, Duration::ZERO).unwrap());
            let lane = slots[0].as_ref().unwrap();
            assert!(lane.guard.frontier.is_some());
            assert!(!lane.guard.decoded_lossy);
            let lossy_step = !lane.session.decode_plan_for_width(1).for_decode().is_exact();
            assert!(lossy_step);

            run.fail_sampled_decode(&mut slots, 0, TextError::from(message), lossy_step, Duration::ZERO).unwrap();
            assert_eq!(run.sentinel.stats(Trigger::NonFinite).triggered, u64::from(rewind));
            if rewind {
                let lane = slots[0].as_ref().unwrap();
                assert_eq!(lane.guard.rewound_for, Some(Trigger::NonFinite));
                assert_eq!(lane.plan, Plan::EXACT);
                assert_eq!(lane.session.plan(), Plan::EXACT);
                assert_eq!(lane.session.consumed(), 3);
                assert_eq!(lane.generation.ids, [3]);
            } else {
                assert!(slots[0].is_none());
                assert_eq!(run.stats.failed, 1);
                let output = std::str::from_utf8(&output).unwrap();
                assert!(output.contains(r#""stop_reason":"decode""#));
                assert!(output.contains(message));
            }
        }
    }

    struct MtpNonfiniteRun {
        visible: bool,
        keep_frontier: bool,
        exact_replay: bool,
    }

    fn check_nax_mtp_nonfinite(case: MtpNonfiniteRun) {
        let (_guard, fixture, model, chat) = load_bailing_session_fixture("batch-mtp-nonfinite");
        let mut output = Vec::new();
        let mut run = Run {
            observer: &mut (),
            chat: &chat,
            core: TextCore::load(fixture.root(), None, &chat, model.vocab_size(), false, true),
            output: &mut output, comparison: None, token_sink: None,
            observe_margins: false, observe_seeds: false, glm_terminal_requires_eos: false,
            started: Instant::now(), next_admit_seq: 0, stats: Stats::with_streams(4),
            sentinel: Sentinel::new(SentinelMode::Active), rotation: Rotation::default(),
            retired: Retired::default(), noted_lane_draft_disabled: false, noted_wide_draft: false,
        };
        let request = serde_json::from_value(json!({"id": "rewind", "prompt_ids": [1, 3, 7]})).unwrap();
        let mut lane = admit(&model, &chat, &run.core, request, 64, Duration::ZERO, 0,
                             (PrecisionMode::Exact, PrecisionMode::Exact), 1, (None, None), None, None, false, false, SentinelMode::Active).unwrap();
        assert!(lane.session.prefill_step_greedy().unwrap().is_some());
        lane.plan = Plan::C_VERIFY_NAX_QMV;
        lane.session.set_plan(lane.plan).unwrap();
        if let Some(cfg) = lane.core.parser_cfg.as_mut() {
            cfg.starts_in_reasoning = true;
        }
        lane.core.think_starts_in_reasoning = true;
        lane.core.restart(&chat, &[]).unwrap();
        let mut slots = [Some(lane)];
        assert!(run.accept(&mut slots, 0, 3, None, Duration::ZERO).unwrap());
        let step = MtpStep { tokens: [3; MTP_VERIFY_ROWS], count: 1, draft: 9 };
        let plan = slots[0].as_ref().unwrap().session.plan();
        let wide_lossy = !plan.for_active_decode_width(2, true).for_decode().is_exact();
        let single_lossy = !plan.for_active_decode_width(1, true).for_decode().is_exact();
        assert!(wide_lossy);
        assert!(!single_lossy);
        run.accept_mtp(&mut slots, 0, step, wide_lossy, Duration::ZERO, Some(&[0.5])).unwrap();
        let lane = slots[0].as_ref().unwrap();
        assert!(lane.guard.decoded_lossy);
        assert!(lane.guard.frontier.is_some());
        assert_eq!(lane.mtp_draft, Some(9));
        assert_eq!(run.sentinel.summary(0.0, None)["telemetry"]["observed_steps"], 1);

        let active = slots[0].as_mut().unwrap();
        if case.visible {
            active.guard.visible_stream.observe_event(&SemanticEvent::OutputTextDelta {
                item_index: 0,
                text: "x".into(),
            });
        }
        if !case.keep_frontier {
            let frontier = active.guard.frontier.take().unwrap();
            active.session.commit(frontier.savepoint).unwrap();
        }
        let empty = || MtpStep { tokens: [0; MTP_VERIFY_ROWS], count: 0, draft: u32::MAX };
        run.accept_mtp(&mut slots, 0, empty(), single_lossy, Duration::ZERO, None).unwrap();
        if case.visible || !case.keep_frontier {
            assert!(slots[0].is_none());
            assert!(std::str::from_utf8(&output).unwrap().contains(r#""stop_reason":"non_finite""#));
            return;
        }
        let lane = slots[0].as_ref().unwrap();
        assert_eq!(lane.guard.rewound_for, Some(Trigger::NonFinite));
        assert!(!lane.guard.decoded_lossy);
        assert_eq!(lane.session.plan(), Plan::EXACT);
        assert_eq!(lane.plan, Plan::EXACT);
        assert_eq!(lane.generation.ids, [3]);
        assert_eq!(lane.session.consumed(), 3);
        assert_eq!(lane.mtp_draft, None);
        assert_eq!(run.stats.decoded, 1);

        if case.exact_replay {
            run.accept_mtp(&mut slots, 0, empty(), false, Duration::ZERO, None).unwrap();
            assert!(slots[0].is_none());
            assert_eq!(run.stats.decoded, 1);
            assert!(std::str::from_utf8(&output).unwrap().contains(r#""stop_reason":"non_finite""#));
        }
    }

    #[test]
    fn nax_mtp_nonfinite_after_shrinking_rewinds_from_the_frontier() {
        check_nax_mtp_nonfinite(MtpNonfiniteRun { visible: false, keep_frontier: true, exact_replay: false });
    }

    #[test]
    fn nax_mtp_nonfinite_after_shrinking_ends_a_lane_without_a_replayable_frontier() {
        for visible in [false, true] {
            check_nax_mtp_nonfinite(MtpNonfiniteRun { visible, keep_frontier: visible, exact_replay: false });
        }
    }

    #[test]
    fn sentinel_active_recommends_without_spending_budget_for_prefill_only_loss() {
        let (_guard, fixture, model, chat) = load_bailing_session_fixture("batch-sentinel-prefill");
        let mut output = Vec::new();
        let mut run = Run {
            observer: &mut (),
            chat: &chat,
            core: TextCore::load(fixture.root(), None, &chat, model.vocab_size(), false, true),
            output: &mut output, comparison: None, token_sink: None,
            observe_margins: false, observe_seeds: false, glm_terminal_requires_eos: false,
            started: Instant::now(), next_admit_seq: 0, stats: Stats::with_streams(1),
            sentinel: Sentinel::with_bucket(SentinelMode::Active, sentinel::TokenBucket::new(0.0, 1.0)),
            rotation: Rotation::default(), retired: Retired::default(),
            noted_lane_draft_disabled: false, noted_wide_draft: false,
        };
        let request = serde_json::from_value(json!({
            "id": "prefill-only",
            "prompt_ids": [1, 3, 7],
            "contract": "json",
        })).unwrap();
        let mut lane = admit(
            &model, &chat, &run.core, request, 64, Duration::ZERO, 0,
            (PrecisionMode::Auto, PrecisionMode::Auto), 1, (None, None), None, None, false, false, SentinelMode::Active,
        ).unwrap();
        assert_eq!(lane.plan, Plan::C_BAILING_PREFILL);
        assert_eq!(lane.plan.for_decode(), Plan::EXACT);
        assert!(lane.session.prefill_step_greedy().unwrap().is_some());
        if let Some(cfg) = lane.core.parser_cfg.as_mut() {
            cfg.starts_in_reasoning = true;
        }
        lane.core.restart(&chat, &[]).unwrap();
        let mut slots = [Some(lane)];
        assert!(run.accept(&mut slots, 0, 3, None, Duration::ZERO).unwrap());
        let lane = slots[0].as_mut().unwrap();
        assert!(lane.guard.frontier.is_none());
        assert!(!lane.guard.visible_stream.visible());
        lane.decode_seconds = 0.75;
        let budget = run.sentinel.summary(0.0, None)["bucket_available_seconds"].clone();
        assert!(!run.accept(&mut slots, 0, chat.eos_token_ids[0], None, Duration::ZERO).unwrap());
        assert!(slots[0].is_none());

        let summary = run.sentinel.summary(0.0, None);
        assert_eq!(summary["triggers"]["contract"]["triggered"], 1);
        assert_eq!(summary["triggers"]["contract"]["recommended"], 1);
        assert_eq!(summary["triggers"]["contract"]["rewound"], 0);
        assert_eq!(summary["rerun_gpu_seconds"], 0.0);
        assert_eq!(summary["bucket_available_seconds"], budget);
        let row: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(row["id"], "prefill-only");
        assert_eq!(row["stop_reason"], "eos");
        assert_eq!(row["output"]["content"], "");
        assert_eq!(row["fallback_recommended"], true);
        assert!(row.get("fallback").is_none());
    }

    #[test]
    fn sentinel_contract_rewind_and_think_parser_lifecycle() {
        let (_guard, fixture, model, chat) = load_bailing_session_fixture("batch-sentinel-contract");
        let eos = chat.eos_token_ids[0];

        // 1. Non-Bailing (Qwen38) dialect non-streaming EOS contract holds and `finish`
        // reuses the cached `ParseOutcome` without calling `parser.finish` twice.
        let controls = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>"];
        let lookup = |token: &str| controls.iter().position(|&c| c == token).map(|i| 256 + i as u32);
        let qwen_ids = ControlIds::resolve(DialectKind::Qwen38, lookup, &[lookup("<|im_end|>").unwrap()]).unwrap();
        let qwen_dialect = Dialect::new(DialectKind::Qwen38, qwen_ids).unwrap();
        let mut qwen_parser = StreamParser::new(ParserConfig {
            dialect: qwen_dialect,
            tools: Vec::new(),
            starts_in_reasoning: false,
            reasoning_prefix: Vec::new(),
            parallel_tool_calls: true,
            tools_enabled: false,
            call_id_prefix: "q".into(),
        });
        qwen_parser.push(50, br#"{"ok":true}"#);
        let mut qwen_visible = VisibleStream::new(true);
        qwen_visible.observe_events(&qwen_parser.take_events());
        let mut qwen_core = LaneCore {
            spec: SamplingSpec::default(),
            special: false,
            grammar: None,
            constraint: None,
            parser_cfg: None,
            parser: Some(qwen_parser),
            track_think: false,
            think_starts_in_reasoning: false,
            think_parser: None,
            think_events: Vec::new(),
            emit_output: true,
            finished: None,
            ended_in_reasoning: None,
            detok: Detok::default(),
            stream: false,
            emitter: EventEmitter::new(EventCreditBudget::default()),
            sealed: false,
            outbox: Vec::new(),
            stop_token: Some(eos),
        };
        qwen_core.flush_for_contract(Some(eos), StopReason::EndTurn, &mut qwen_visible);
        assert!(qwen_core.parser.is_none(), "parser is consumed once by flush_for_contract");
        assert!(qwen_core.finished.is_some(), "ParseOutcome is cached for Run::finish");
        assert!(!qwen_core.in_reasoning());
        let json_contract: ContractSpec = serde_json::from_value(json!("json")).unwrap();
        assert!(sentinel::contract_holds(&json_contract, qwen_visible.text()));

        // 2. Contract failure on EOS with an open frontier rewinds cleanly: rebuilds parser,
        // clears `finished` and `stop_token`, and completes cleanly on the exact rerun.
        let mut output = Vec::new();
        let mut run = Run {
            observer: &mut (),
            chat: &chat,
            core: TextCore::load(fixture.root(), None, &chat, model.vocab_size(), false, true),
            output: &mut output, comparison: None, token_sink: None,
            observe_margins: false, observe_seeds: false, glm_terminal_requires_eos: false,
            started: Instant::now(), next_admit_seq: 0, stats: Stats::with_streams(4),
            sentinel: Sentinel::new(SentinelMode::Active), rotation: Rotation::default(),
            retired: Retired::default(), noted_lane_draft_disabled: false, noted_wide_draft: false,
        };
        let request = serde_json::from_value(json!({
            "id": "contract-rewind",
            "prompt_ids": [1, 3, 7],
            "contract": "json"
        }))
        .unwrap();
        let mut lane = admit(
            &model, &chat, &run.core, request, 64, Duration::ZERO, 0,
            (PrecisionMode::Exact, PrecisionMode::Exact), 1, (None, None), None, None, false, false, SentinelMode::Active,
        )
        .unwrap();
        assert!(lane.session.prefill_step_greedy().unwrap().is_some());
        lane.plan = Plan::C_QWEN_DFLASH_QMM;
        lane.session.set_plan(lane.plan).unwrap();
        if let Some(cfg) = lane.core.parser_cfg.as_mut() {
            cfg.starts_in_reasoning = true;
        }
        lane.core.restart(&chat, &[]).unwrap();
        let mut slots = [Some(lane)];
        // First token stays inside reasoning, keeping the frontier open.
        assert!(run.accept(&mut slots, 0, 3, None, Duration::ZERO).unwrap());
        let lane = slots[0].as_mut().unwrap();
        assert!(lane.guard.frontier.is_some());
        lane.guard.decoded_lossy = true;
        // EOS inside unclosed reasoning violates the JSON contract and triggers a rewind.
        assert!(!run.accept(&mut slots, 0, eos, None, Duration::ZERO).unwrap());
        let lane = slots[0].as_ref().unwrap();
        assert_eq!(lane.guard.rewound_for, Some(Trigger::Contract));
        assert_eq!(lane.plan, Plan::EXACT);
        assert!(lane.core.parser.is_some(), "rewind must rebuild parser");
        assert!(lane.core.finished.is_none(), "rewind must clear cached ParseOutcome");
        assert_eq!(lane.core.stop_token, None, "rewind must clear stale EOS stop_token");
        // On exact rerun, EOS now finishes the lane normally without rewinding again.
        assert!(!run.accept(&mut slots, 0, eos, None, Duration::ZERO).unwrap());
        assert!(slots[0].is_none());
        let line = std::str::from_utf8(&output).unwrap();
        assert!(line.contains(r#""id":"contract-rewind""#), "{line}");
        assert!(line.contains(r#""output":"#), "{line}");

        // 3. Dialect-less ThinkParser preserves `in_reasoning()` across `flush_for_contract`.
        for (chunks, expected_in_reasoning) in [
            (&["<think>", "still thinking"][..], true),
            (&["<think>", "done", "</think>", "{\"ok\":1}"][..], false),
        ] {
            let mut tp = ThinkParser::new(false);
            let mut visible = VisibleStream::new(true);
            for chunk in chunks {
                visible.observe_events(&tp.push(chunk.as_bytes()));
            }
            let mut core = LaneCore {
                spec: SamplingSpec::default(),
                special: false,
                grammar: None,
                constraint: None,
                parser_cfg: None,
                parser: None,
                track_think: true,
                think_starts_in_reasoning: false,
                think_parser: Some(tp),
                think_events: Vec::new(),
                emit_output: false,
                finished: None,
                ended_in_reasoning: None,
                detok: Detok::default(),
                stream: false,
                emitter: EventEmitter::new(EventCreditBudget::default()),
                sealed: false,
                outbox: Vec::new(),
                stop_token: Some(eos),
            };
            core.flush_for_contract(Some(eos), StopReason::EndTurn, &mut visible);
            assert!(core.think_parser.is_none());
            assert_eq!(core.in_reasoning(), expected_in_reasoning, "chunks={chunks:?}");
        }

        // 4. Non-streaming sentinel parser gating: default `shadow` without a contract
        // skips per-token parsing; `active` and `shadow`+contract enable it.
        for (mode, has_contract, expected) in [
            (SentinelMode::Off, false, false),
            (SentinelMode::Off, true, false),
            (SentinelMode::Shadow, false, false),
            (SentinelMode::Shadow, true, true),
            (SentinelMode::Active, false, true),
            (SentinelMode::Active, true, true),
        ] {
            assert_eq!(needs_sentinel_stream(mode, has_contract), expected, "{mode:?} contract={has_contract}");
        }

        // 5. Shadow mode without a contract skips per-token parsing on the decode hot path
        // yet still reports `unclosed_think_requests` accurately via `finish_in_reasoning`.
        let shadow_core = LaneCore {
            spec: SamplingSpec::default(),
            special: false,
            grammar: None,
            constraint: None,
            parser_cfg: None,
            parser: None,
            track_think: false,
            think_starts_in_reasoning: true,
            think_parser: None,
            think_events: Vec::new(),
            emit_output: false,
            finished: None,
            ended_in_reasoning: None,
            detok: Detok::default(),
            stream: false,
            emitter: EventEmitter::new(EventCreditBudget::default()),
            sealed: false,
            outbox: Vec::new(),
            stop_token: None,
        };
        let shadow_text_core = TextCore::load(fixture.root(), None, &chat, model.vocab_size(), false, true);
        let mut shadow_sentinel = Sentinel::new(SentinelMode::Shadow);
        assert!(shadow_core.finish_in_reasoning(&chat, &shadow_text_core, &[3, 7]));
        shadow_sentinel.observe_finish(shadow_core.finish_in_reasoning(&chat, &shadow_text_core, &[3, 7]));
        assert_eq!(shadow_sentinel.summary(0.0, None)["telemetry"]["unclosed_think_requests"], 1);
    }

    #[test]
    fn nax_mtp_nonfinite_in_the_exact_replay_ends_the_lane() {
        check_nax_mtp_nonfinite(MtpNonfiniteRun { visible: false, keep_frontier: true, exact_replay: true });
    }

    #[test]
    fn dflash2_receipt_keeps_enabled_lanes_in_admission_order() {
        let mut stats = Stats::with_streams(4);
        stats.record_dflash2(None, 1, &[7], false);
        assert!(stats.dflash2_output_streams.is_empty());
        assert_eq!(stats.dflash2_output_streams(), None);
        stats.record_dflash2(Some(DFlash2Stats::default()), 4, &[12], false);
        stats.record_dflash2(None, 3, &[11], false);
        stats.record_dflash2(Some(DFlash2Stats::default()), 2, &[9, 10], false);
        assert_eq!(stats.dflash2_output_streams(), Some(vec![(2, &[9, 10][..]), (4, &[12][..])]));
    }

    #[test]
    fn sampled_batch_dflash2_requires_an_unconstrained_lane_and_a_verify_step() {
        let spec = SamplingSpec {
            temperature: 0.9,
            ..SamplingSpec::default()
        };
        let mut core = LaneCore {
            spec,
            special: true,
            grammar: None,
            constraint: None,
            parser_cfg: None,
            parser: None,
            track_think: false,
            think_starts_in_reasoning: false,
            think_parser: None,
            think_events: Vec::new(),
            emit_output: false,
            finished: None,
            ended_in_reasoning: None,
            detok: Detok::default(),
            stream: false,
            emitter: EventEmitter::new(EventCreditBudget::default()),
            sealed: false,
            outbox: Vec::new(),
            stop_token: None,
        };
        assert!(core.supports_dflash2());
        let vocab = Arc::new(Vocabulary::new(vec![Some(b"{}".to_vec()), None]));
        let grammar = Grammar::compile(
            &GrammarSpec::Json {
                schema: None,
                strict: true,
            },
            None,
            vocab,
            &[1],
        )
        .unwrap();
        core.grammar = Some(Arc::new(grammar));
        assert!(!core.supports_dflash2());

        // Regression: a constrained lane under a non-MTP plan (for example C_QWEN_DFLASH_QMM) must
        // not be treated as MTP-eligible and must be stripped out of `ready` to `decode_sampled`
        // before unconstrained copy/plain decode.
        let non_mtp = Plan::C_QWEN_DFLASH_QMM;
        assert!(!constrained_mtp_eligible(
            precision::ModelKind::Qwen27,
            true,
            non_mtp,
            false,
            true,
            16,
            true,
            true,
        ));
        assert!(constrained_mtp_eligible(
            precision::ModelKind::Qwen27,
            true,
            Plan::EXACT,
            false,
            true,
            16,
            true,
            true,
        ));
        let (constrained, unconstrained) =
            split_constrained_ready_slots(vec![0, 1, 2], |slot| slot == 1);
        assert_eq!(constrained, vec![1]);
        assert_eq!(unconstrained, vec![0, 2]);

        let kind = precision::ModelKind::Qwen27;
        assert_eq!(
            external_draft_plan(PrecisionMode::Auto, kind, 8192, 4, false, true, || true, || true, Plan::EXACT).unwrap(),
            (Plan::EXACT, true)
        );
        let mut stats = Stats::with_streams(4);
        stats.record_dflash2(Some(DFlash2Stats::default()), 0, &[5], true);
        assert!(!stats.dflash2_sampling_active);
        let verified = DFlash2Stats {
            verify_steps: 1,
            ..DFlash2Stats::default()
        };
        stats.record_dflash2(Some(verified), 1, &[6], false);
        assert!(!stats.dflash2_sampling_active);
        stats.record_dflash2(Some(verified), 2, &[7], true);
        assert!(stats.dflash2_sampling_active);
    }

    #[test]
    fn dflash_sdpa_candidate_requires_nax_and_keeps_external_draft() {
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        for kind in [precision::ModelKind::Qwen27, precision::ModelKind::Inkling2] {
            for has_nax in [false, true] {
                for width in 1..=4 {
                    assert_eq!(
                        external_draft_plan(PrecisionMode::Auto, kind, 8192,
                            width, false, false, || panic!("QMV probe"), || has_nax, sdpa).unwrap(),
                        (if has_nax { sdpa } else { Plan::EXACT }, true),
                        "kind={kind:?} has_nax={has_nax} width={width}",
                    );
                }
            }
        }
    }

    #[test]
    fn lane_plan_keys_certification_on_full_budget_across_every_context_bucket() {
        if precision::candidate_plan_override() != Ok(None) {
            return;
        }
        let kind = precision::ModelKind::Qwen27;
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        let combined = Plan::C_VERIFY_NAX_QMV | sdpa;
        let no_probe = || -> bool { panic!("must not probe NAX") };
        let resolve = |input: usize, width: usize, external_draft: bool, mtp: bool, has_nax: Option<bool>| {
            let verify_probe = move || has_nax.expect("must not probe NAX");
            let sdpa_probe = move || has_nax.expect("must not probe NAX");
            let dflash_probe = move || has_nax.expect("must not probe DFlash2 NAX");
            lane_plan(kind, PrecisionMode::Auto, (input, 128), width, false, external_draft, mtp, false,
                verify_probe, dflash_probe, sdpa_probe).unwrap()
        };
        // Full budgets from the 32K edge up to 1M tokens.
        for input in [1_024, 32_639, 32_640, 32_641, 65_409, 204_672, 1_048_448] {
            for width in 1..=4 {
                let multi = width >= 2;
                // Without a draft model the lane never probes NAX. The scheduled plan strips the bits there.
                let expected = if multi { combined } else { sdpa };
                assert_eq!(resolve(input, width, false, true, None), (expected, false), "input {input} width {width}");
                let external_plan = if multi { sdpa } else { Plan::DFLASH2_NAX_VERIFY };
                assert_eq!(resolve(input, width, true, false, Some(true)), (external_plan, true), "draft input {input} width {width}");
                assert_eq!(resolve(input, width, true, false, Some(false)), (Plan::EXACT, true), "draft input {input} width {width}");
                let drafted = (combined, !multi);
                assert_eq!(resolve(input, width, true, true, Some(true)), drafted, "mtp draft input {input} width {width}");
                assert_eq!(resolve(input, width, true, true, Some(false)), (Plan::EXACT, true), "mtp draft input {input} width {width}");
            }
        }
        // KV capacity keeps the one token shorter context.
        assert_eq!(check_context_limit(32_641, 128, None).unwrap(), 32_768);
        // Sampled or constrained lanes never take the certified NAX decode plans.
        assert_eq!(
            lane_plan(kind, PrecisionMode::Auto, (1_024, 128), 4, true, false, true, false,
                no_probe, no_probe, no_probe).unwrap(),
            (Plan::EXACT, false)
        );
        assert_eq!(
            lane_plan(kind, PrecisionMode::Auto, (1_024, 128), 4, true, true, true, false,
                no_probe, no_probe, no_probe).unwrap(),
            (Plan::EXACT, true)
        );
        assert_eq!(
            lane_plan(kind, PrecisionMode::Auto, (usize::MAX, 1), 4, false, false, true, false,
                no_probe, no_probe, no_probe).unwrap_err().0,
            "context_limit"
        );
    }

    #[test]
    fn qwen27_draft_yields_to_certified_width_without_an_override() {
        if precision::candidate_plan_override() != Ok(None) {
            return;
        }
        let kind = precision::ModelKind::Qwen27;
        let qmm = Plan::C_QWEN_DFLASH_QMM;
        let qmv = Plan::C_VERIFY_NAX_QMV;
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        for width in 1..=4 {
            for mtp in [false, true] {
                for (has_qmv, has_sdpa) in [(false, false), (false, true), (true, false), (true, true)] {
                    for (mode, raw) in [
                        (PrecisionMode::Auto, None),
                        (PrecisionMode::Fast, Some("   ")),
                        (PrecisionMode::Auto, Some("0")),
                        (PrecisionMode::Auto, Some("0x80")),
                        (PrecisionMode::Auto, Some("C_VERIFY_NAX_SDPA")),
                        (PrecisionMode::Exact, None),
                        (PrecisionMode::Exact, Some("0x80")),
                    ] {
                        let candidate = precision::parse_candidate_plan_override(raw).unwrap();
                        let explicit_bits = if mode == PrecisionMode::Exact {
                            Plan::EXACT
                        } else {
                            candidate.unwrap_or(Plan::EXACT)
                        };
                        let plan = precision::resolve_with_candidate(mode, kind, 8192, width, true, candidate);
                        if width == 1 && plan.contains(qmv) {
                            assert_eq!(
                                precision::admit_dflash2_nax_with_explicit(
                                    plan,
                                    explicit_bits,
                                    (width, false, false),
                                    || has_qmv,
                                    || has_sdpa,
                                )
                                .unwrap(),
                                if !has_sdpa {
                                    Plan::EXACT
                                } else if has_qmv {
                                    qmv | sdpa
                                } else {
                                    sdpa
                                }
                            );
                            continue;
                        }
                        let wide_eligible = width >= 2 && mtp && mode != PrecisionMode::Exact && explicit_bits.is_exact();
                        let wide = if wide_eligible {
                            (if has_qmv { qmv } else { Plan::EXACT }) | (if has_sdpa { sdpa } else { Plan::EXACT })
                        } else {
                            Plan::EXACT
                        };
                        let expected = if !wide.is_exact() {
                            (wide, false)
                        } else if plan == sdpa && !has_sdpa {
                            (Plan::EXACT, true)
                        } else {
                            (plan, true)
                        };
                        let verify_probes = std::cell::Cell::new(0);
                        let sdpa_probes = std::cell::Cell::new(0);
                        let verify_probe = || {
                            verify_probes.set(verify_probes.get() + 1);
                            has_qmv
                        };
                        let sdpa_probe = || {
                            sdpa_probes.set(sdpa_probes.get() + 1);
                            has_sdpa
                        };
                        assert_eq!(
                            external_draft_plan(mode, kind, 8192, width, explicit_bits.is_exact(), mtp, verify_probe, sdpa_probe, plan)
                                .unwrap(),
                            expected,
                            "width {width} mtp {mtp} qmv {has_qmv} sdpa {has_sdpa} mode {mode:?} raw {raw:?}"
                        );
                        assert_eq!(verify_probes.get(), usize::from(wide_eligible));
                        assert_eq!(sdpa_probes.get(), usize::from(plan == sdpa));
                    }
                }
            }
        }
        assert_eq!(plan_for_batch_lane(qmm, false), Plan::EXACT);
        assert!(text_engine::session_mtp(kind, true, Plan::EXACT, true));
        assert!(text_engine::lane_mtp(kind, true, Plan::EXACT, true));
    }

    #[test]
    fn dflash2_qmv_admission_uses_request_override_of_exact_default() {
        let request: Request = serde_json::from_value(json!({"id":"qmv","prompt_ids":[1],"precision":"auto"})).unwrap();
        let mode = request.precision.unwrap_or(PrecisionMode::Exact);
        assert_eq!(mode, PrecisionMode::Auto);
        let plan = precision::parse_candidate_plan_override(Some("0x300000")).unwrap().unwrap();
        for (q4, sdpa, width, special, margins, expected) in [
            (true, true, 1, false, false, true),
            (true, true, 2, false, false, true),
            (true, true, 4, false, false, true),
            (true, true, 0, false, false, false),
            (true, true, 5, false, false, false),
            (false, true, 1, false, false, false),
            (true, false, 1, false, false, false),
            (true, true, 1, true, false, false),
            (true, true, 1, false, true, false),
        ] {
            assert_eq!(precision::admit_dflash2_nax_with_explicit(plan, plan, (width, special, margins),
                || q4, || sdpa).is_ok(), expected);
        }
        if precision::candidate_plan_override() == Ok(None) {
            for mode in [mode, PrecisionMode::Fast] {
                for (qmv, sdpa, margins, expected) in [
                    (true, true, false, Plan::DFLASH2_NAX_VERIFY),
                    (false, true, false, Plan::C_VERIFY_NAX_SDPA),
                    (true, false, false, Plan::EXACT),
                    (true, true, true, Plan::C_VERIFY_NAX_SDPA),
                ] {
                    assert_eq!(lane_plan(precision::ModelKind::Qwen27, mode, (1, 64), 1, false, true, false,
                        margins, || panic!("must use the DFlash2 probe"), || qmv, || sdpa), Ok((expected, true)));
                }
            }
        }
        assert_eq!(plan.exercised_dflash2(false), Plan::C_VERIFY_NAX_SDPA);
        assert_eq!(plan.exercised_dflash2(true), plan);
    }

    #[test]
    fn flash_qwen4_and_inkling2_allow_multi_stream_external_draft() {
        if precision::candidate_plan_override() != Ok(None) {
            return;
        }
        let cases = [
            (
                precision::ModelKind::FlashNext,
                load_policy::Checkpoint { flash_next: true, ..load_policy::Checkpoint::default() },
                Plan::EXACT,
            ),
            (
                precision::ModelKind::Qwen4Moe35B,
                load_policy::Checkpoint { qwen4_moe: true, ..load_policy::Checkpoint::default() },
                Plan::C_VERIFY_NAX_QMV,
            ),
            (
                precision::ModelKind::Inkling2,
                load_policy::Checkpoint { inkling2: true, ..load_policy::Checkpoint::default() },
                Plan::C_VERIFY_NAX_SDPA,
            ),
        ];
        let env_force_flash_mtp = EnvKnobs {
            flash_mtp: Some(std::ffi::OsString::from("1")),
            ..EnvKnobs::default()
        };
        for (kind, checkpoint, certified_wide) in cases {
            assert!(Plan::EXACT.allows_dflash2(kind));
            assert!(Plan::EXACT.allows_single_dflash2(kind));
            for streams in 1..=4 {
                for mode in [PrecisionMode::Auto, PrecisionMode::Exact] {
                    // `--draft-model` always sets `no_mtp: true`, so native MTP never loads.
                    let policy = load_policy::resolve_for_host(
                        &LoadPolicyInput {
                            entry: Entry::Batch { streams },
                            precision: mode,
                            mtp: false,
                            no_mtp: true,
                            comparison: false,
                        },
                        &checkpoint,
                        &env_force_flash_mtp,
                        256 << 30,
                    );
                    assert!(!policy.flash_mtp, "{kind:?} streams={streams} mode={mode:?}");
                    assert_eq!(
                        policy.load,
                        load_policy::ModelLoad::Plain,
                        "{kind:?} streams={streams} mode={mode:?}",
                    );

                    // With native MTP unloaded, external DFlash2 stays active across 1..=4 streams.
                    assert_eq!(
                        lane_plan(
                            kind,
                            mode,
                            (8_192, 128),
                            streams,
                            false,
                            true,
                            false,
                            false,
                            || true,
                            || true,
                            || true,
                        )
                        .unwrap(),
                        (Plan::EXACT, true),
                        "{kind:?} streams={streams} mode={mode:?}",
                    );

                    // Certified multi-lane decode displaces external draft only when native MTP is loaded.
                    let expected_if_mtp = if !certified_wide.is_exact() && streams >= 2 && mode == PrecisionMode::Auto {
                        (certified_wide, false)
                    } else {
                        (Plan::EXACT, true)
                    };
                    assert_eq!(
                        external_draft_plan(
                            mode,
                            kind,
                            8_192,
                            streams,
                            true,
                            true,
                            || true,
                            || true,
                            Plan::EXACT,
                        )
                        .unwrap(),
                        expected_if_mtp,
                        "mtp-loaded {kind:?} streams={streams} mode={mode:?}",
                    );
                }
            }
        }
    }

    #[test]
    fn idle_runs_and_admissions_free_retired_sessions_before_the_prefill_cache_grows() {
        let _guard = WIRED_ARBITER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct Session;
        static LIMIT_AT_DROP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        fn limit() -> u64 {
            vesperforge::governor::WiredLimitArbiter::global().current_limits().1.unwrap()
        }
        impl Drop for Session {
            fn drop(&mut self) {
                LIMIT_AT_DROP.store(limit(), std::sync::atomic::Ordering::Relaxed);
            }
        }
        for reason in ["idle", "admission"] {
            let mut cache = BatchPhaseCache::flash();
            cache.enter().unwrap();
            cache.decode().unwrap();
            let mut retired = Retired::default();
            retired.push(Session);
            cache.prefill_after(&mut retired, reason).unwrap();
            assert!(retired.is_empty());
            assert_eq!(retired.stats().get(reason).map(|&(count, _)| count), Some(1));
            assert_eq!(LIMIT_AT_DROP.load(std::sync::atomic::Ordering::Relaxed), GIB / 2);
            assert_eq!(limit(), flash_prefill_cache_bytes());
            cache.restore().unwrap();
        }
        let mut dsv = BatchPhaseCache::deepseek41(256 * GIB);
        dsv.enter().unwrap();
        assert_eq!(limit(), load_policy::DEEPSEEK41_PREFILL_CACHE_BYTES);
        dsv.decode().unwrap();
        assert_eq!(limit(), load_policy::DEEPSEEK41_DECODE_CACHE_BYTES);
        dsv.prefill().unwrap();
        assert_eq!(limit(), load_policy::DEEPSEEK41_PREFILL_CACHE_BYTES);
        assert_eq!(dsv.decode_transitions, 1);
        assert_eq!(dsv.prefill_restores, 1);
        dsv.restore().unwrap();

        let mut dsv_64g = BatchPhaseCache::deepseek41(64 * GIB);
        dsv_64g.enter().unwrap();
        assert_eq!(limit(), 768 << 20);
        dsv_64g.decode().unwrap();
        assert_eq!(limit(), 768 << 20);
        dsv_64g.restore().unwrap();
    }

    #[test]
    fn open_pipe_delivers_one_request_then_a_second_without_eof() {
        use std::{os::unix::net::UnixStream, time::Duration};
        let (read, mut write) = UnixStream::pair().unwrap();
        let (replies, response) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut input = Input::pipe(4, || BufReader::new(read));
            for expected in ["first", "second"] {
                let Arrival::Line(_, Ok(line)) = input.next(true) else {
                    panic!("expected a complete line");
                };
                assert_eq!(line, expected);
                assert!(matches!(input.next(false), Arrival::Pending));
                replies.send(line).unwrap();
            }
            assert!(matches!(input.next(true), Arrival::End));
        });
        write.write_all(b"first\nsec").unwrap();
        assert_eq!(
            response.recv_timeout(Duration::from_secs(2)).unwrap(),
            "first"
        );
        write.write_all(b"ond\n").unwrap();
        assert_eq!(
            response.recv_timeout(Duration::from_secs(2)).unwrap(),
            "second"
        );
        drop(write);
        worker.join().unwrap();
    }

    #[test]
    fn requests_accept_precision_and_contract_but_no_unknown_fields() {
        let request: Request = serde_json::from_str(
            r#"{"id":"a","prompt":"hi","precision":"exact","return_token_ids":true,"contract":{"json_schema":{"type":"object"}}}"#,
        ).unwrap();
        assert_eq!(request.precision, Some(PrecisionMode::Exact));
        assert!(request.return_token_ids);
        assert!(matches!(request.contract, Some(ContractSpec::Schema { .. })));
        let plain: Request = serde_json::from_str(r#"{"id":"b","prompt":"hi"}"#).unwrap();
        assert!(plain.precision.is_none() && plain.contract.is_none() && !plain.return_token_ids);
        assert!(serde_json::from_str::<Request>(r#"{"id":"c","prompt":"hi","precision":"lossy"}"#).is_err());
        assert!(serde_json::from_str::<Request>(r#"{"id":"d","prompt":"hi","plan":3}"#).is_err());
    }

    #[test]
    fn requests_default_to_timed_and_accept_warmup() {
        let parse = |line: &str| serde_json::from_str::<Request>(line).unwrap();
        assert!(!parse(r#"{"id":"a","prompt_ids":[1]}"#).warmup);
        let warm = parse(r#"{"id":"b","prompt_ids":[1],"warmup":true}"#);
        assert!(warm.warmup && warm.valid());
    }

    #[test]
    fn timed_decode_counts_whole_calls_and_committed_tokens() {
        // Each call lists its wall time and, for each lane, (warmup, committed tokens).
        type Call<'a> = (f64, &'a [(bool, usize)]);
        let run = |calls: &[Call<'_>]| {
            let mut stats = Stats::with_streams(4);
            let mut shares: [DecodeShare; 4] = std::array::from_fn(|_| DecodeShare::new(4));
            for &(elapsed, lanes) in calls {
                stats.record_decode(lanes.len(), elapsed, lanes.iter().any(|&(warmup, _)| !warmup));
                for (share, &(warmup, committed)) in shares.iter_mut().zip(lanes) {
                    share.record(lanes.len(), elapsed);
                    (0..committed).for_each(|_| stats.record_token(warmup));
                }
            }
            (stats, shares)
        };
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} != {b}");

        // Without warm-up the timed figures equal the run figures.
        let (stats, _) = run(&[(0.010, &[(false, 1); 4]), (0.004, &[(false, 1)])]);
        assert_eq!(stats.timed_ticks, stats.ticks);
        assert_eq!(stats.timed_decode_seconds_by_width, stats.decode_seconds_by_width);
        assert_eq!(stats.timed_decoded, stats.decoded);
        close(stats.timed_rate().unwrap(), token_rate(stats.decoded, stats.decode_seconds).unwrap());

        // Warm-up lanes that drain first leave no trace in the timed figures.
        let (stats, _) = run(&[(0.500, &[(true, 1); 4]), (0.300, &[(true, 1); 2]), (0.010, &[(false, 1); 4])]);
        assert_eq!(stats.ticks, [0, 0, 1, 0, 2]);
        assert_eq!(stats.timed_ticks, [0, 0, 0, 0, 1]);
        assert_eq!((stats.decoded, stats.timed_decoded), (10, 4));
        close(stats.timed_rate().unwrap(), 400.0);

        // A mixed call counts once at its full 10 ms. Only the lane share is 2.5 ms.
        let (stats, shares) = run(&[(0.010, &[(false, 1), (true, 1), (true, 1), (true, 1)])]);
        assert_eq!(stats.timed_ticks, [0, 0, 0, 0, 1]);
        close(stats.timed_decode_seconds_by_width[4], 0.010);
        assert_eq!(stats.timed_decoded, 1);
        close(stats.timed_rate().unwrap(), 100.0);
        assert_eq!(shares[0].ticks_by_width, [0, 0, 0, 0, 1]);
        close(shares[0].seconds_by_width[4], 0.0025);
        close(shares.iter().map(|share| share.seconds_by_width[4]).sum(), stats.decode_seconds);

        // MTP commits one or two tokens for each call, so tokens never follow from ticks.
        let (stats, _) = run(&[(0.010, &[(false, 2), (true, 2)]), (0.010, &[(false, 1), (true, 2)])]);
        assert_eq!((stats.timed_ticks[2], stats.timed_decoded, stats.decoded), (2, 3, 7));
        close(stats.timed_rate().unwrap(), 150.0);

        let (stats, _) = run(&[(0.010, &[(true, 1)])]);
        assert_eq!(stats.timed_rate(), None);
    }

    #[test]
    fn caps_count_the_prefill_seed_and_reject_overflow() {
        assert_eq!(batch_context(8192, 1), Some(8192));
        assert_eq!(batch_context(8192, 256), Some(8447));
        assert_eq!(batch_context(8192, 0), None);
        assert_eq!(batch_context(usize::MAX, 2), None);
    }

    #[test]
    fn request_file_counts_the_prefill_seed_at_the_context_boundary() {
        let max_context = 8;
        for (request_limit, default_limit, fits) in [(Some(1), 2, true), (None, 1, true), (Some(2), 1, false)] {
            let line = json!({"id": "edge", "prompt_ids": vec![1; max_context], "max_tokens": request_limit})
                .to_string();
            let context = request_file_context(line.as_bytes(), default_limit, |_| unreachable!()).unwrap();
            assert_eq!(context, max_context + request_limit.unwrap_or(default_limit) - 1);
            assert_eq!(context <= max_context, fits);
        }
    }

    #[test]
    fn lanes_track_eos_and_limits_independently() {
        let mut normal = Generation {
            ids: vec![],
            margins: vec![],
            first_eos: None,
            limit: 4,
            ignore_eos: false,
            stops: vec![],
        };
        let mut fixed = Generation {
            ids: vec![],
            margins: vec![],
            first_eos: None,
            limit: 2,
            ignore_eos: true,
            stops: vec![],
        };
        for token in [248046, 248044] {
            assert_eq!(normal.accept(token, &[248046, 248044], None), Some("eos"));
        }
        assert!(normal.ids.is_empty());
        assert_eq!(fixed.accept(248044, &[248046, 248044], None), None);
        assert_eq!(fixed.accept(3, &[248046, 248044], None), Some("length"));
        assert_eq!(fixed.first_eos, Some(0));
        assert_eq!(fixed.ids, [248044, 3]);
    }

    #[test]
    fn stop_token_ids_end_a_lane_before_eos_rules() {
        let mut lane = Generation {
            ids: vec![],
            margins: vec![],
            first_eos: None,
            limit: 8,
            ignore_eos: true,
            stops: vec![77],
        };
        assert_eq!(lane.accept(5, &[2], None), None);
        assert_eq!(lane.accept(2, &[2], None), None);
        assert_eq!(lane.accept(77, &[2], None), Some("stop"));
        assert_eq!(lane.ids, [5, 2]);
    }

    #[test]
    fn parser_stops_respect_ignore_eos() {
        let lookup = |token: &str| -> Option<u32> {
            match token {
                "<|begin_of_text|>" => Some(200000),
                "<|message_system|>" => Some(200001),
                "<|message_user|>" => Some(200002),
                "<|message_model|>" => Some(200003),
                "<|message_tool|>" => Some(200004),
                "<|end_message|>" => Some(200005),
                "<|content_model_end_sampling|>" => Some(vesperforge::inkling2_loader::EOS_TOKEN_ID),
                "<|content_text|>" => Some(200010),
                "<|content_thinking|>" => Some(200011),
                "<|content_invoke_tool_json|>" => Some(200012),
                "<|content_invoke_tool_text|>" => Some(200013),
                "<|content_tool_error|>" => Some(200014),
                "<|content_xml|>" => Some(200015),
                "<|content_image|>" => Some(200016),
                "<|unused_200054|>" => Some(200054),
                _ => None,
            }
        };
        let ids = ControlIds::resolve(DialectKind::Inkling2, lookup, &[vesperforge::inkling2_loader::EOS_TOKEN_ID]).unwrap();
        let stops = ids.stop.clone();
        assert!(!stops.is_empty());
        for stop in stops {
            // A dialect stop ends the parser: every later token reports `StopAfterFirstCall`.
            let mut parser = StreamParser::new(ParserConfig {
                dialect: Dialect::new(DialectKind::Inkling2, ids.clone()).unwrap(),
                tools: vec![],
                starts_in_reasoning: false,
                reasoning_prefix: vec![],
                parallel_tool_calls: false,
                tools_enabled: false,
                call_id_prefix: "call".into(),
            });
            parser.push(97, b"a");
            parser.push(stop, b"");
            assert_eq!(parser.push(98, b"b"), Step::StopAfterFirstCall);
            // Only a lane that honors stops ends there. `--ignore-eos` runs to the token limit.
            for (ignore_eos, expected) in [(false, Some("tool_calls")), (true, None)] {
                assert_eq!(tool_call_stop_reason(ignore_eos), expected, "stop {stop} ignore_eos {ignore_eos}");
            }
        }

        // The lane loop as `Run::accept` drives it: a natural turn end, then more tokens. The
        // generation ignores the end token, and the parser stop it raises must not end the lane.
        let eos = [vesperforge::inkling2_loader::EOS_TOKEN_ID];
        let generate = |ignore_eos: bool, stop: u32| {
            let mut parser = StreamParser::new(ParserConfig {
                dialect: Dialect::new(DialectKind::Inkling2, ids.clone()).unwrap(),
                tools: vec![],
                starts_in_reasoning: false,
                reasoning_prefix: vec![],
                parallel_tool_calls: false,
                tools_enabled: false,
                call_id_prefix: "call".into(),
            });
            let mut lane = Generation { ids: vec![], margins: vec![], first_eos: None, limit: 16, ignore_eos, stops: vec![] };
            let tokens = [97, stop].into_iter().chain(98..);
            for token in tokens {
                let mut stop = lane.accept(token, &eos, None);
                if parser.push(token, b"") == Step::StopAfterFirstCall
                    && let Some(reason) = tool_call_stop_reason(ignore_eos)
                {
                    stop.get_or_insert(reason);
                }
                if let Some(reason) = stop {
                    return (lane.ids.len(), reason);
                }
            }
            unreachable!()
        };
        assert_eq!(generate(false, eos[0]), (1, "eos"));
        assert_eq!(generate(true, eos[0]), (16, "length"));
    }

    #[test]
    fn bailing_literal_stop_respects_ignore_eos() {
        let ids = ControlIds::resolve(DialectKind::Bailing, |_| None, &[2]).unwrap();
        let mut parser = StreamParser::new(ParserConfig {
            dialect: Dialect::new(DialectKind::Bailing, ids).unwrap(),
            tools: vec![],
            starts_in_reasoning: false,
            reasoning_prefix: vec![],
            parallel_tool_calls: false,
            tools_enabled: false,
            call_id_prefix: "call".into(),
        });
        parser.push(1, b"hello<|role_end|>");
        assert!(parser.hit_literal_stop());
        assert_eq!(literal_stop_reason(false, parser.hit_literal_stop()), Some("stop"));
        assert_eq!(literal_stop_reason(true, parser.hit_literal_stop()), None);
    }

    #[test]
    fn requests_take_sampling_tools_and_contracts() {
        let request: Request = serde_json::from_str(
            r#"{"id":"a","prompt":"hi","stream":true,
                "sampling":{"temperature":0.7,"top_p":0.9,"top_k":40,"presence_penalty":1.25,"seed":7,"stop_token_ids":[9]},
                "output":{"type":"json_object"},
                "tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{}}}],
                "parallel_tool_calls":false,"strict_tools":true}"#,
        ).unwrap();
        assert!(request.valid() && request.stream && request.strict_tools);
        assert_eq!(request.sampling.as_ref().unwrap().presence_penalty, 1.25);
        assert_eq!(request.output, Some(OutputContract::JsonObject));
        let bad: Request = serde_json::from_str(r#"{"id":"b","prompt":"hi","sampling":{"temperature":-1}}"#).unwrap();
        assert!(!bad.valid());
        let bad_penalty: Request = serde_json::from_str(r#"{"id":"bp","prompt":"hi","sampling":{"presence_penalty":2.1}}"#).unwrap();
        assert!(!bad_penalty.valid());
        let bad_neg_penalty: Request = serde_json::from_str(r#"{"id":"bnp","prompt":"hi","sampling":{"presence_penalty":-2.1}}"#).unwrap();
        assert!(!bad_neg_penalty.valid());
        let ids_with_tools: Request = serde_json::from_str(
            r#"{"id":"c","prompt_ids":[1],"tools":[{"type":"function","name":"f"}]}"#,
        ).unwrap();
        assert!(!ids_with_tools.valid());
        assert!(serde_json::from_str::<Request>(r#"{"id":"d","prompt":"x","sampling":{"temp":1}}"#).is_err());
    }

    #[test]
    fn pipe_prefetch_matches_seekable_context_and_preserves_all_lines() {
        let lines = "\n   \n{\"id\":\"bad\",\"prompt\":\"\"}\n{\"id\":\"ok\",\"prompt_ids\":[1,2,3,4,5],\"max_tokens\":16}\n{\"id\":\"next\",\"prompt_ids\":[1],\"max_tokens\":8}\n";
        let file_ctx = request_file_context(
            std::io::Cursor::new(lines.as_bytes()),
            128,
            |_| None,
        )
        .unwrap();
        let owned = lines.as_bytes().to_vec();
        let mut pipe = Input::pipe(4, move || std::io::Cursor::new(owned));
        let pipe_ctx = pipe.prefetch_first_context(128, |_| None).unwrap();
        assert_eq!(pipe_ctx, file_ctx);
        assert_eq!(pipe_ctx, 5 + 15);

        let mut seen = Vec::new();
        while let Arrival::Line(line_no, res) = pipe.next(true) {
            let line = res.unwrap();
            seen.push((line_no, line));
        }
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0].0, 3);
        assert!(seen[0].1.contains("\"bad\""));
        assert_eq!(seen[1].0, 4);
        assert!(seen[1].1.contains("\"ok\""));
        assert_eq!(seen[2].0, 5);
        assert!(seen[2].1.contains("\"next\""));
    }

    #[test]
    fn request_validation_error_and_fail_emit_error_detail() {
        let dup: Request = serde_json::from_str(r#"{"id":"dup","prompt":"hi"}"#).unwrap();
        let mut seen = HashSet::new();
        seen.insert("dup".to_string());
        let err = dup.validation_error(Some(&seen)).unwrap();
        assert!(err.contains("duplicate request id"));

        let empty_prompt: Request = serde_json::from_str(r#"{"id":"a","prompt":"   "}"#).unwrap();
        assert!(empty_prompt.validation_error(None).unwrap().contains("prompt"));

        assert_ne!(crate::random_u64(), crate::random_u64());
    }

    #[test]
    fn context_length_enforces_admitted_context_ceiling() {
        assert_eq!(check_context_limit(10, 5, Some(14)).unwrap(), 14);
        let (code, detail) = check_context_limit(10, 6, Some(14)).unwrap_err();
        assert_eq!(code, "context_limit");
        assert!(detail.contains("--context-length (14)"), "{detail}");
        assert_eq!(check_context_limit(10, 6, None).unwrap(), 15);
    }

    #[test]
    fn top_p_zero_validates_and_normalizes_to_greedy() {
        let req: Request = serde_json::from_str(
            r#"{"id":"z","prompt":"hi","sampling":{"temperature":0.7,"top_p":0.0}}"#,
        )
        .unwrap();
        assert_eq!(req.validation_error(None), None);
        let spec = resolve_batch_sampling(
            req.sampling.as_ref(),
            32,
            false,
            None,
            &req.id,
            1,
            true,
        );
        assert_eq!(spec.temperature, 0.0);
        assert_eq!(spec.top_p, 1.0);
        assert_eq!(spec.seed, SamplingSpec::default().seed);
        assert!(spec.is_greedy_unconstrained());
    }
}

#[cfg(test)]
#[path = "../../../tests/support/ernie55.rs"]
mod ernie55_fixture;

#[cfg(test)]
#[test]
fn ernie55_batch_prompt_keeps_tool_mode_and_reasoning_tokens() {
    use vesperforge::ernie55_chat::Control;
    let directory = ernie55_fixture::Fixture::new();
    ernie55_fixture::write_chat(directory.path());
    let chat = Chat::load(directory.path()).unwrap();
    let core = TextCore::load(directory.path(), None, &chat, 201_216, false, true);
    assert_eq!(core.dialect.as_ref().unwrap().kind, DialectKind::Ernie55);
    for (thinking, parallel) in [(false, true), (true, false)] {
        let request: Request = serde_json::from_value(json!({
            "id": "request", "prompt":"<ernie:think>", "thinking":thinking,
            "parallel_tool_calls":parallel, "tools":[{"type":"function","name":"read"}],
        })).unwrap();
        let tools = dialect::canonical_tools(&request.tools).unwrap();
        let (ids, prefix) = render_request_prompt(&chat, &core, &request, &tools).unwrap();
        let open = Control::ThinkOpen as u32;
        let close = Control::ThinkClose as u32;
        assert_eq!(ids.iter().filter(|&&id| id == open).count(), 1);
        assert_eq!(ids.last(), Some(&(if thinking { open } else { close })));
        assert_eq!(prefix, if thinking { vec![open] } else { vec![] });
        let rendered = chat.tokenizer.decode(&ids, false).unwrap();
        assert_eq!(rendered.contains("parallel_tool_calls=True"), parallel);
    }
}

#[test]
fn admitted_mode_for_deepseek41_preserves_requested_mode_beside_exact_lane() {
    assert_eq!(
        admitted_mode_for_model(
            precision::ModelKind::DeepSeek41,
            PrecisionMode::Auto,
            [PrecisionMode::Exact],
        ),
        PrecisionMode::Auto,
    );
    assert_eq!(
        admitted_mode_for_model(
            precision::ModelKind::DeepSeek41,
            PrecisionMode::Exact,
            [PrecisionMode::Auto],
        ),
        PrecisionMode::Exact,
    );
    assert_eq!(
        admitted_mode_for_model(
            precision::ModelKind::Qwen27,
            PrecisionMode::Auto,
            [PrecisionMode::Exact],
        ),
        PrecisionMode::Exact,
    );
}

#[test]
fn flash_dflash2_batch_partition_keeps_single_lane_and_fallback_serial() {
    // W=1 stays on the single-lane decode_dflash2_step path (0% change).
    let (batch, fallback) = partition_flash_dflash2_batch_slots(vec![0], |_| true);
    assert!(batch.is_empty());
    assert_eq!(fallback, vec![0]);

    // Mixed W=4: 2 eligible lanes batch together, 2 ineligible (constrained / cooling / budget<2) fall back.
    let (batch, fallback) =
        partition_flash_dflash2_batch_slots(vec![0, 1, 2, 3], |slot| slot == 0 || slot == 2);
    assert_eq!(batch, vec![0, 2]);
    assert_eq!(fallback, vec![1, 3]);

    // Only 1 eligible out of 3: all 3 stay serial so single-lane never enters batch dispatch.
    let (batch, fallback) =
        partition_flash_dflash2_batch_slots(vec![0, 1, 2], |slot| slot == 1);
    assert!(batch.is_empty());
    assert_eq!(fallback, vec![0, 2, 1]);

    // W=4 all eligible batch together.
    let (batch, fallback) = partition_flash_dflash2_batch_slots(vec![0, 1, 2, 3], |_| true);
    assert_eq!(batch, vec![0, 1, 2, 3]);
    assert!(fallback.is_empty());
}

#[test]
fn inkling2_dflash2_batch_partition_keeps_w1_serial_and_batches_w2_to_w4() {
    // W=1 stays on the single-lane decode_dflash2_step path.
    let (batch, fallback) = partition_flash_dflash2_batch_slots(vec![0], |_| true);
    assert!(batch.is_empty());
    assert_eq!(fallback, vec![0]);

    // W=3 with one constrained lane batches the two unconstrained lanes together.
    let (batch, fallback) =
        partition_flash_dflash2_batch_slots(vec![0, 1, 2], |slot| slot != 1);
    assert_eq!(batch, vec![0, 2]);
    assert_eq!(fallback, vec![1]);
}

#[test]
fn batch_snapshot_restart_is_bounded_to_one_attempt() {
    let store = vesperforge::context_store::memory::MemoryStore::new(1 << 20);
    let scope = CacheScope::memory(store);
    let domain = vesperforge::session_cache::Domain::new([0u8; 32], Vec::new());
    let mut snapshot = BatchSnapshot {
        capture: Capture::from_opened(scope, domain.clone(), domain, None, 0, 0),
        prompt: vec![1, 2, 3],
        cached_tokens: 0,
        ragged: false,
        snapshot_restarted: false,
    };
    assert!(snapshot.begin_restart().is_ok());
    assert!(snapshot.snapshot_restarted);
    let second = snapshot.begin_restart().unwrap_err();
    assert!(second.contains("repeated snapshot fault"));
}

#[test]
fn mtp_summary_computes_ratios_and_counts() {
    let mut stats = Stats::with_streams(2);
    let lane_a = vesperforge::text::MtpStats {
        drafts: 10,
        verify_steps: 10,
        accepted: 7,
        committed: 17,
        folded_rows: 7,
        draft_rows: 10,
        valid: true,
        norm_repairs: 0,
    };
    let lane_b = vesperforge::text::MtpStats {
        drafts: 10,
        verify_steps: 10,
        accepted: 13,
        committed: 23,
        folded_rows: 13,
        draft_rows: 20,
        valid: true,
        norm_repairs: 0,
    };
    let lane_zero = vesperforge::text::MtpStats {
        drafts: 0,
        verify_steps: 0,
        accepted: 0,
        committed: 0,
        folded_rows: 0,
        draft_rows: 0,
        valid: true,
        norm_repairs: 0,
    };
    stats.record_mtp(lane_a);
    stats.record_mtp(lane_b);
    stats.record_mtp(lane_zero);

    let mtp = stats.mtp_summary();
    assert_eq!(mtp["verify_steps"], json!(20));
    assert_eq!(mtp["accepted"], json!(20));
    assert_eq!(mtp["committed"], json!(40));
    assert_eq!(mtp["draft_rows"], json!(30));
    assert!((mtp["tokens_per_step"].as_f64().unwrap() - 2.0).abs() < 1e-9);
    assert!((mtp["per_draft_acceptance"].as_f64().unwrap() - (20.0 / 30.0)).abs() < 1e-9);
}

#[test]
fn sampled_mtp_eligibility_and_width_gating() {
    let sampled = SamplingSpec {
        temperature: 0.7,
        ..Default::default()
    };
    let greedy = SamplingSpec::default();
    let bad_temp = SamplingSpec {
        temperature: f32::NAN,
        ..Default::default()
    };
    let bad_penalty = SamplingSpec {
        temperature: 0.7,
        presence_penalty: f32::INFINITY,
        ..Default::default()
    };

    for kind in [
        precision::ModelKind::Qwen27,
        precision::ModelKind::Qwen4Moe35B,
        precision::ModelKind::FlashNext,
        precision::ModelKind::Glm53,
    ] {
        assert!(sampled_mtp_eligible(
            kind,
            true,
            true,
            Plan::EXACT,
            false,
            PrecisionMode::Auto,
            &sampled,
            false,
            8,
            true,
            true,
        ));
        assert!(!sampled_mtp_eligible(
            kind,
            true,
            true,
            Plan::EXACT,
            false,
            PrecisionMode::Exact,
            &sampled,
            false,
            8,
            true,
            true,
        ));
        assert!(!sampled_mtp_eligible(
            kind,
            true,
            true,
            Plan::EXACT,
            false,
            PrecisionMode::Auto,
            &greedy,
            false,
            8,
            true,
            true,
        ));
    }

    let cases = [
        (false, false, false, &sampled, 8, true, true),
        (true, true, false, &sampled, 8, true, true),
        (true, false, true, &sampled, 8, true, true),
        (true, false, false, &bad_temp, 8, true, true),
        (true, false, false, &bad_penalty, 8, true, true),
        (true, false, false, &sampled, 1, true, true),
        (true, false, false, &sampled, 8, false, true),
        (true, false, false, &sampled, 8, true, false),
    ];
    for (model_supports, observe_margins, external_draft, spec, remaining, can_pair, mtp_ready) in cases {
        assert!(!sampled_mtp_eligible(
            precision::ModelKind::Qwen27,
            true,
            model_supports,
            Plan::EXACT,
            observe_margins,
            PrecisionMode::Auto,
            spec,
            external_draft,
            remaining,
            can_pair,
            mtp_ready,
        ));
    }

    assert_eq!(
        partition_sampled_mtp_slots(vec![0], |_| true, |_| false),
        SampledMtpPlan {
            solo: Some(0),
            batched: Vec::new(),
            fallback: Vec::new(),
        }
    );
    assert_eq!(
        partition_sampled_mtp_slots(vec![0], |_| true, |_| true),
        SampledMtpPlan {
            solo: Some(0),
            batched: Vec::new(),
            fallback: Vec::new(),
        }
    );
    assert_eq!(
        partition_sampled_mtp_slots(vec![0], |_| false, |_| false),
        SampledMtpPlan {
            solo: None,
            batched: Vec::new(),
            fallback: vec![0],
        }
    );
    for width in 2..=4 {
        let slots: Vec<usize> = (0..width).collect();
        assert_eq!(
            partition_sampled_mtp_slots(slots.clone(), |_| true, |_| false),
            SampledMtpPlan {
                solo: None,
                batched: slots,
                fallback: Vec::new(),
            }
        );
    }

    let five_slots = partition_sampled_mtp_slots(vec![0, 1, 2, 3, 4], |_| true, |_| false);
    assert_eq!(five_slots.solo, None);
    assert!(five_slots.fallback.is_empty());
    let chunk_widths: Vec<usize> = five_slots
        .batched
        .chunks(scheduler::MAX_PREFILL_LANES)
        .map(<[usize]>::len)
        .collect();
    assert_eq!(chunk_widths, vec![4, 1]);

    // Isolate constrained, lossy, exact, and greedy lanes from unconstrained sampled MTP batching.
    let mixed = partition_sampled_mtp_slots(
        vec![0, 1, 2, 3, 4, 5],
        |slot| match slot {
            0 | 1 | 2 => sampled_mtp_eligible(
                precision::ModelKind::Qwen27,
                true,
                true,
                Plan::EXACT,
                false,
                PrecisionMode::Auto,
                &sampled,
                false,
                8,
                true,
                true,
            ),
            3 => sampled_mtp_eligible(
                precision::ModelKind::Qwen27,
                true,
                true,
                Plan::EXACT,
                false,
                PrecisionMode::Exact,
                &sampled,
                false,
                8,
                true,
                true,
            ),
            4 => sampled_mtp_eligible(
                precision::ModelKind::Qwen27,
                true,
                true,
                Plan::EXACT,
                false,
                PrecisionMode::Auto,
                &greedy,
                false,
                8,
                true,
                true,
            ),
            _ => sampled_mtp_eligible(
                precision::ModelKind::Qwen27,
                true,
                true,
                Plan::C_QWEN_DFLASH_QMM,
                false,
                PrecisionMode::Auto,
                &sampled,
                false,
                8,
                true,
                true,
            ),
        },
        |slot| slot == 2,
    );
    assert_eq!(
        mixed,
        SampledMtpPlan {
            solo: None,
            batched: vec![0, 1],
            fallback: vec![2, 3, 4, 5],
        }
    );

    // A lossy decode plan that remains non-exact after sampled stripping is ineligible.
    assert!(!sampled_mtp_eligible(
        precision::ModelKind::Qwen27,
        true,
        true,
        Plan::C_DS41_PREFILL.union(Plan::C_QWEN_DFLASH_QMM),
        false,
        PrecisionMode::Auto,
        &sampled,
        false,
        8,
        true,
        true,
    ));

    // A single lane with count 0 or a recoverable error degrades alone without disturbing neighbors.
    let mut ok_tokens = [0u32; MTP_VERIFY_ROWS];
    ok_tokens[0] = 21;
    ok_tokens[1] = 22;
    let ok_step = MtpStep {
        tokens: ok_tokens,
        count: 2,
        draft: 23,
    };
    let zero_step = MtpStep {
        tokens: [0u32; MTP_VERIFY_ROWS],
        count: 0,
        draft: u32::MAX,
    };
    let batch_outcomes = [
        classify_sampled_mtp_outcome(Ok(ok_step), true, false),
        classify_sampled_mtp_outcome(Ok(zero_step), true, false),
        classify_sampled_mtp_outcome(Ok(ok_step), true, false),
    ];
    assert_eq!(
        batch_outcomes,
        [
            SampledMtpOutcome::Commit(ok_step),
            SampledMtpOutcome::Fallback,
            SampledMtpOutcome::Commit(ok_step),
        ]
    );
    assert_eq!(
        classify_sampled_mtp_outcome(Err(false), true, false),
        SampledMtpOutcome::Fallback
    );
    assert_eq!(
        classify_sampled_mtp_outcome(Err(true), true, false),
        SampledMtpOutcome::Fail
    );
    assert_eq!(
        classify_sampled_mtp_outcome(Err(false), false, false),
        SampledMtpOutcome::Fail
    );
    assert_eq!(
        classify_sampled_mtp_outcome(Err(false), true, true),
        SampledMtpOutcome::Fail
    );
}

#[test]
fn sampled_mtp_step_truncates_at_stop_and_limit_and_records_stats() {
    let mut tokens = [0u32; MTP_VERIFY_ROWS];
    tokens[0] = 9;
    tokens[1] = 10;
    let stop_step = MtpStep {
        tokens,
        count: 2,
        draft: 11,
    };
    let mut generation = Generation {
        ids: vec![1],
        first_eos: None,
        margins: Vec::new(),
        limit: 4,
        ignore_eos: false,
        stops: vec![9],
    };
    let mut stop_reason = None;
    for &tok in stop_step.committed() {
        stop_reason = generation.accept(tok, &[2], None);
        if stop_reason.is_some() {
            break;
        }
    }
    assert_eq!(stop_reason, Some("stop"));
    assert_eq!(generation.ids, vec![1]);

    tokens[0] = 5;
    tokens[1] = 6;
    let limit_step = MtpStep {
        tokens,
        count: 2,
        draft: 7,
    };
    let mut bounded = Generation {
        ids: vec![1],
        first_eos: None,
        margins: Vec::new(),
        limit: 3,
        ignore_eos: false,
        stops: Vec::new(),
    };
    let mut limit_reason = None;
    for &tok in limit_step.committed() {
        limit_reason = bounded.accept(tok, &[2], None);
        if limit_reason.is_some() {
            break;
        }
    }
    assert_eq!(limit_reason, Some("length"));
    assert_eq!(bounded.ids, vec![1, 5, 6]);

    let mut stats = Stats::with_streams(1);
    stats.record_mtp(vesperforge::text::MtpStats {
        drafts: 4,
        verify_steps: 4,
        accepted: 3,
        committed: 7,
        folded_rows: 3,
        draft_rows: 4,
        valid: true,
        norm_repairs: 0,
    });
    let mtp = stats.mtp_summary();
    assert_eq!(mtp["drafts"], json!(4));
    assert_eq!(mtp["verify_steps"], json!(4));
    assert_eq!(mtp["accepted"], json!(3));
    assert_eq!(mtp["committed"], json!(7));
    assert_eq!(mtp["draft_rows"], json!(4));
}

#[test]
fn sampled_copy_eligibility_and_chunking() {
    let sampled = SamplingSpec {
        temperature: 0.7,
        top_p: 0.95,
        seed: 11,
        ..Default::default()
    };
    let greedy = SamplingSpec::default();
    let penalized = SamplingSpec {
        presence_penalty: 0.25,
        ..sampled.clone()
    };
    let exact_decode = precision::Plan::C_DS41_PREFILL
        .union(precision::Plan::K_DS41_PREFILL_INT8)
        .for_decode();
    assert!(exact_decode.is_exact());

    assert!(can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        false,
        PrecisionMode::Auto,
        exact_decode,
        false,
        false,
        &sampled,
        8,
        true,
    ));
    assert!(can_use_sampled_copy(
        precision::ModelKind::Inkling2,
        false,
        PrecisionMode::Auto,
        exact_decode,
        false,
        false,
        &sampled,
        8,
        true,
    ));
    assert!(can_use_sampled_copy(
        precision::ModelKind::Inkling2,
        false,
        PrecisionMode::VeryFast,
        exact_decode,
        false,
        false,
        &sampled,
        2,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::Inkling2,
        false,
        PrecisionMode::Exact,
        exact_decode,
        false,
        false,
        &sampled,
        8,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::Inkling2,
        false,
        PrecisionMode::Auto,
        precision::Plan::C_VERIFY_NAX_SDPA,
        false,
        false,
        &sampled,
        8,
        true,
    ));
    assert!(can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        false,
        PrecisionMode::VeryFast,
        exact_decode,
        false,
        false,
        &sampled,
        2,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        false,
        PrecisionMode::Exact,
        exact_decode,
        false,
        false,
        &sampled,
        8,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        false,
        PrecisionMode::Auto,
        exact_decode,
        false,
        false,
        &greedy,
        8,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        false,
        PrecisionMode::Auto,
        exact_decode,
        false,
        false,
        &penalized,
        8,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        false,
        PrecisionMode::Auto,
        exact_decode,
        true,
        false,
        &sampled,
        8,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        false,
        PrecisionMode::Auto,
        exact_decode,
        false,
        true,
        &sampled,
        8,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        true,
        PrecisionMode::Auto,
        exact_decode,
        false,
        false,
        &sampled,
        8,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::DeepSeek41,
        false,
        PrecisionMode::Auto,
        precision::Plan::C_VERIFY_NAX_QMV,
        false,
        false,
        &sampled,
        8,
        true,
    ));
    assert!(!can_use_sampled_copy(
        precision::ModelKind::Qwen27,
        false,
        PrecisionMode::Auto,
        exact_decode,
        false,
        false,
        &sampled,
        8,
        true,
    ));

    for (count, expected) in [(1usize, vec![1usize]), (4, vec![4]), (5, vec![4, 1])] {
        let slots: Vec<usize> = (0..count).collect();
        let chunks: Vec<usize> = slots
            .chunks(scheduler::MAX_PREFILL_LANES)
            .map(<[usize]>::len)
            .collect();
        assert_eq!(chunks, expected);
    }
}

#[cfg(test)]
#[test]
fn select_decode_tick_slots_preserves_inkling2_rot4_kv() {
    let rot4 = Plan::K_INKLING2_ROT4_KV;
    let combined = Plan::C_VERIFY_NAX_SDPA | rot4;
    let mut rotation = Rotation::default();
    let active = vec![(0, combined, false), (1, combined, false), (2, combined, true)];
    // Rotation visits distinct plans in ascending order: sampled lane strips
    // C_VERIFY_NAX_SDPA while keeping K_INKLING2_ROT4_KV (0x100) before 0x200100.
    let (plan, sampled, ready) = select_decode_tick_slots(
        &active,
        &mut rotation,
        (3, false),
        |_| false,
        |_| (false, false),
    )
    .expect("sampled tick");
    assert_eq!(plan, rot4);
    assert_eq!(sampled, vec![2]);
    assert!(ready.is_empty());

    let (plan, sampled, ready) = select_decode_tick_slots(
        &active,
        &mut rotation,
        (3, false),
        |_| false,
        |_| (false, false),
    )
    .expect("ready tick");
    assert_eq!(plan, combined);
    assert!(sampled.is_empty());
    assert_eq!(ready, vec![0, 1]);
}
