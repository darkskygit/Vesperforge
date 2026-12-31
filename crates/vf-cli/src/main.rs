mod batch;
mod image_cli;
mod private_pipe;
mod probe;

use std::collections::VecDeque;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use vesperforge::chat::{Chat, CliResult};
use vesperforge::cli_args::split_long_flag;
use vesperforge::dialect::{Codec, ControlIds, Dialect, DialectKind};
use vesperforge::glm_wired;
use vesperforge::load_policy::{self, Checkpoint, EnvKnobs, Entry, LoadPolicyInput};
use vesperforge::precision::{self, Plan, PrecisionMode, VfHealth};
use vesperforge::protocol::{SamplingSpec, SemanticEvent, StopReason};
use vesperforge::quant_convert;
use vesperforge::sentinel::SentinelMode;
use vesperforge::sampling::{SampleParams, reference_sample};
use vesperforge::session_cache::{CacheScope, SessionCache};
use vesperforge::stream_parser::{ParserConfig, StreamParser, ThinkParser};
use vesperforge::text::{DFlash2Step, DeepSeekCopyStep, MtpStep, SavepointId, TextError, TextOutput, TextSession};
use vesperforge::vision::{self, Vision};

const DEFAULT_MODEL: &str = "Qwen3.8-Flash-Next-oQ4e-mtp";
const DEFAULT_MAX_TOKENS: usize = 128;
const MAX_STOP_SEQUENCES: usize = 4;
const MAX_STOP_BYTES: usize = 4096;
const USAGE: &str = "Usage: vesperforge (--prompt TEXT | --prompt-file PATH) [OPTIONS]
       vesperforge --requests PATH [--streams N] [OPTIONS]
";
const SERVE_HELP: &str = if cfg!(feature = "serve") {
    "       vesperforge serve [--help]    Start the HTTP and WebSocket server\n"
} else {
    ""
};
const HELP: &str = "       vesperforge image [--help]    Generate an image from a prompt
       vesperforge upscale [--help]  Enlarge an image
       vesperforge probe [--help]    Measure this Mac's kernels or a local model
       vesperforge quantize [--help]
                                    Convert a checkpoint, local or from Hugging Face

Options:
  -p, --prompt TEXT      User message (reads stdin automatically when piped)
      --prompt-file PATH Read a UTF-8 user message from a file, or use - for stdin
      --system TEXT      System message
  -m, --model PATH       Checkpoint directory or GGUF file (default: ~/.vesperforge/models/Qwen3.8-Flash-Next-oQ4e-mtp)
      --image PATH       Attach an image (repeat to attach multiple images)
  -n, --max-tokens N     Maximum generated tokens (default: until EOS in --prompt, 128 in --requests)
      --context-length N Explicit runtime context length budget in tokens
      --temperature N    Sampling temperature >= 0 (default: 0, greedy)
      --top-p N          Nucleus sampling probability in [0, 1] (0 selects greedy, default: 1)
      --top-k N          Top-k candidate cut (0 disables, default: 0)
      --presence-penalty N
                         Additive presence penalty in [-2, 2] on output tokens (default: 0)
      --seed N|random    Sampling seed (default: random OS seed when temperature > 0)
      --stop STR         Stop sequence (non-empty UTF-8, repeatable up to 4 times)
      --raw              Encode the prompt without applying a chat template
      --hide-thinking    Hide reasoning tokens on stdout in --prompt runs
  -q, --quiet            Suppress non-error status and note lines on stderr
      --glm-sparse-nax   Enable GLM long indexed NAX prefill on non-exact runs (overrides
                         VESPERFORGE_GLM_SPARSE_NAX=0, requires 1024 or 2048 chunk, cannot be
                         combined with --precision exact)
      --wired-gib N      Process-local Metal wired limit in GiB
      --precision MODE   auto, exact or fast (default: auto; auto uses certified plans only)
      --sentinel MODE    Batch fallback sentinel: off, shadow or active (default: shadow)
      --thinking         Enable the checkpoint's reasoning mode
      --mtp              Enable MTP, NextN or DSpark (overrides VESPERFORGE_MTP=0; default on
                         for DeepSeek-V4.1, Inkling 2 and ERNIE 5.5, and in batch runs)
      --no-mtp           Disable MTP, NextN or DSpark across all model families
      --mtp-file PATH    Enable MTP from a standalone Flash-Next or Qwen4 MoE GGUF head
                         Requires a GGUF --model without embedded MTP
                         Conflicts with --no-mtp and --draft-model
      --mtp-probe        Qwen3.8-27B, Flash-Next or GLM-5.3-Flash: plain greedy decode that
                         reports the MTP head's top-1 hit rate (or VESPERFORGE_MTP=probe)
      --draft-model PATH Load an external Apache-2.0/MIT DFlash2 draft model directory
                         (opt-in; unsupported with --image, --mtp, or --mtp-probe)
      --draft-quant T    DFlash2 weight layout: q4, q8 or bf16 (default: q4)
      --convert-target T Layout for Hugging Face FP8 and activation-order GPTQ weights that
                         convert while the model loads: auto, bf16, q8 or oq4 (default: auto,
                         the widest layout whose weights fit in half of the host memory)
      --quant-cache DIR  Keep converted Hugging Face or GGUF checkpoints in DIR and
                         load them from there next time (or VESPERFORGE_QUANT_CACHE_DIR)
      --context-cache DIR Restore the longest cached prompt prefix from DIR and store this
                         prompt's prefix there (text prompts only)
      --context-cache-max-gib N
                         Collect old context-cache segments above N GiB after the run
      --json             Write one JSON result to stdout
      --dry-run          Render and tokenize the prompt without loading weights or images
      --requests PATH    Run text JSONL requests, or use - for stdin
      --stream           Emit JSONL semantic events for every batch request (or VESPERFORGE_BATCH_STREAM=1)
      --streams N        Active batch slots (1, 2 or 4, up to 32 on DeepSeek-V4.1, default: 2)
  -h, --help             Show help
  -V, --version          Show version
";

enum PromptInput {
    Text(String),
    File(PathBuf),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeedArg {
    Fixed(u64),
    Random,
}

struct Options {
    model: Option<PathBuf>,
    prompt: PromptInput,
    system: Option<String>,
    images: Vec<PathBuf>,
    max_tokens: Option<usize>,
    context_length: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    presence_penalty: Option<f32>,
    seed: Option<SeedArg>,
    stops: Vec<String>,
    raw: bool,
    hide_thinking: bool,
    quiet: bool,
    wired_gib: Option<u64>,
    glm_sparse_nax: bool,
    thinking: bool,
    json: bool,
    dry_run: bool,
    precision: PrecisionMode,
    mtp: MtpMode,
    mtp_override: Option<bool>,
    no_mtp: bool,
    mtp_file: Option<PathBuf>,
    draft_model: Option<PathBuf>,
    draft_quant: Option<vesperforge::dflash2::DraftQuant>,
    convert: quant_convert::Options,
    quant_cache_from_cli: bool,
    context_cache: Option<PathBuf>,
    context_cache_max_gib: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtpMode {
    Off,
    /// Draft one token with the head and verify `[token, draft]` per trunk step.
    Draft,
    /// Plain decode. Score the head's proposal against every next token.
    Probe,
}

impl MtpMode {
    fn from_env(value: Option<OsString>) -> CliResult<Self> {
        match value.as_deref().and_then(|v| v.to_str()) {
            None | Some("" | "0") => Ok(Self::Off),
            Some("1") => Ok(Self::Draft),
            Some("probe") => Ok(Self::Probe),
            Some(_) => Err("VESPERFORGE_MTP must be 0, 1 or probe".into()),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Draft => "draft",
            Self::Probe => "probe",
        }
    }
}

/// Session operations for single-prompt decoding. Tests drive the step logic with a fake.
trait PromptSession {
    type Savepoint: Copy;

    fn plan(&self) -> Plan;
    fn decode_plan_for_width(&self, width: usize) -> Plan;
    fn set_plan(&mut self, plan: Plan) -> Result<(), TextError>;
    fn savepoint(&mut self) -> Result<Self::Savepoint, TextError>;
    fn rollback(&mut self, id: Self::Savepoint) -> Result<(), TextError>;
    fn commit(&mut self, id: Self::Savepoint) -> Result<(), TextError>;
    fn decode_greedy(&mut self, token: u32) -> Result<u32, TextError>;
    fn decode_greedy_observed(
        &mut self,
        token: u32,
        health: Option<&mut VfHealth>,
    ) -> Result<u32, TextError>;
    fn decode_sampled(
        &mut self,
        token: u32,
        spec: &SamplingSpec,
        mask: Option<&[u32]>,
        health: Option<&mut VfHealth>,
    ) -> Result<u32, TextError>;
    fn mtp_ready(&self) -> bool;
    fn can_verify_mtp_pair(&self) -> bool;
    fn mtp_draft(&mut self, token: u32) -> Result<u32, TextError>;
    fn mtp_verify(&mut self, token: u32, draft: u32, max_rows: usize) -> Result<MtpStep, TextError>;
    fn copy_ready(&self) -> bool;
    fn copy_step(&mut self, token: u32, max_emit: usize) -> Result<DeepSeekCopyStep, TextError>;
    fn copy_step_sampled(
        &mut self, _token: u32, _max_emit: usize, _spec: &SamplingSpec,
    ) -> Result<Option<DeepSeekCopyStep>, TextError> {
        Ok(None)
    }
    fn dflash2_active(&self) -> bool;
    fn dflash2_verify_steps(&self) -> u64;
    fn dflash2_qmv_calls(&self) -> u64;
    fn dflash2_verify_step(
        &mut self,
        token: u32,
        max_rows: usize,
        spec: &SamplingSpec,
    ) -> Result<DFlash2Step, TextError>;
}

impl PromptSession for TextSession<'_> {
    type Savepoint = SavepointId;

    fn plan(&self) -> Plan {
        TextSession::plan(self)
    }

    fn decode_plan_for_width(&self, width: usize) -> Plan {
        TextSession::decode_plan_for_width(self, width)
    }

    fn set_plan(&mut self, plan: Plan) -> Result<(), TextError> {
        TextSession::set_plan(self, plan)
    }

    fn savepoint(&mut self) -> Result<SavepointId, TextError> {
        TextSession::savepoint(self)
    }

    fn rollback(&mut self, id: SavepointId) -> Result<(), TextError> {
        TextSession::rollback(self, id)
    }

    fn commit(&mut self, id: SavepointId) -> Result<(), TextError> {
        TextSession::commit(self, id)
    }

    fn decode_greedy(&mut self, token: u32) -> Result<u32, TextError> {
        TextSession::decode_greedy(self, token)
    }

    fn decode_greedy_observed(
        &mut self,
        token: u32,
        health: Option<&mut VfHealth>,
    ) -> Result<u32, TextError> {
        TextSession::decode_greedy_observed(self, token, health)
    }

    fn decode_sampled(
        &mut self,
        token: u32,
        spec: &SamplingSpec,
        mask: Option<&[u32]>,
        health: Option<&mut VfHealth>,
    ) -> Result<u32, TextError> {
        TextSession::decode_sampled(self, token, spec, mask, health)
    }

    fn mtp_ready(&self) -> bool {
        TextSession::mtp_ready(self)
    }

    fn can_verify_mtp_pair(&self) -> bool {
        TextSession::can_verify_mtp_pair(self)
    }

    fn mtp_draft(&mut self, token: u32) -> Result<u32, TextError> {
        TextSession::mtp_draft(self, token)
    }

    fn mtp_verify(&mut self, token: u32, draft: u32, max_rows: usize) -> Result<MtpStep, TextError> {
        TextSession::mtp_verify(self, token, draft, max_rows)
    }

    fn copy_ready(&self) -> bool {
        TextSession::copy_ready(self)
    }

    fn copy_step(&mut self, token: u32, max_emit: usize) -> Result<DeepSeekCopyStep, TextError> {
        TextSession::copy_step_wide(self, token, max_emit)
    }

    fn copy_step_sampled(
        &mut self, token: u32, max_emit: usize, spec: &SamplingSpec,
    ) -> Result<Option<DeepSeekCopyStep>, TextError> {
        TextSession::copy_step_sampled(self, token, max_emit, spec)
    }

    fn dflash2_active(&self) -> bool {
        TextSession::dflash2_active(self)
    }

    fn dflash2_verify_steps(&self) -> u64 {
        self.dflash2_stats().verify_steps
            .saturating_add(self.history_copy_stats().map_or(0, |copy| copy.steps))
    }

    fn dflash2_qmv_calls(&self) -> u64 {
        vesperforge::text::nax_verify_qmv_calls_by_width()[8]
    }

    fn dflash2_verify_step(
        &mut self,
        token: u32,
        max_rows: usize,
        spec: &SamplingSpec,
    ) -> Result<DFlash2Step, TextError> {
        TextSession::dflash2_verify_step(self, token, max_rows, spec)
    }
}

fn replay_exact<S: PromptSession>(session: &mut S, last: u32) -> Result<u32, TextError> {
    session.set_plan(Plan::EXACT)?;
    let mut health = VfHealth::default();
    let token = session.decode_greedy_observed(last, Some(&mut health))?;
    if health.is_finite() {
        Ok(token)
    } else {
        Err(TextError::from("the lane produced non-finite logits after exact replay"))
    }
}

fn decode_greedy_step<S: PromptSession>(session: &mut S, last: u32) -> Result<u32, TextError> {
    let lossy = !session.decode_plan_for_width(1).for_decode().is_exact();
    if !lossy {
        return session.decode_greedy(last);
    }
    let sp = session.savepoint()?;
    let mut health = VfHealth::default();
    let token = match session.decode_greedy_observed(last, Some(&mut health)) {
        Ok(token) => token,
        Err(err) => {
            let _ = session.rollback(sp);
            let _ = session.commit(sp);
            return Err(err);
        }
    };
    if health.is_finite() {
        session.commit(sp)?;
        return Ok(token);
    }
    session.rollback(sp)?;
    session.commit(sp)?;
    replay_exact(session, last)
}

/// Supplies tokens one at a time from plain decode or a verified draft block.
struct Decoder {
    mode: MtpMode,
    dflash2: bool,
    dflash2_verify_plan: Plan,
    sampling: SamplingSpec,
    queue: VecDeque<u32>,
    draft: Option<u32>,
    probe_drafts: u64,
    probe_hits: u64,
}

impl Decoder {
    fn new(mode: MtpMode, dflash2: bool, sampling: SamplingSpec) -> Self {
        Self {
            mode,
            dflash2: dflash2 && sampling.supports_dflash2(),
            dflash2_verify_plan: Plan::EXACT,
            sampling,
            queue: VecDeque::new(),
            draft: None,
            probe_drafts: 0,
            probe_hits: 0,
        }
    }

    /// Return the token after `last`. `remaining` counts the tokens the caller
    /// can still emit, including the returned one.
    fn next<S: PromptSession>(&mut self, session: &mut S, last: u32, remaining: usize)
        -> Result<u32, TextError> {
        if let Some(token) = self.queue.pop_front() {
            return Ok(token);
        }
        if self.dflash2 && session.dflash2_active()
            && (remaining >= 2 || session.decode_plan_for_width(1).intersects(Plan::DFLASH2_NAX_VERIFY))
        {
            let previous_verify_steps = session.dflash2_verify_steps();
            let qmv_before = session.plan().contains(Plan::C_VERIFY_NAX_QMV)
                .then(|| session.dflash2_qmv_calls());
            let result = session.dflash2_verify_step(last, remaining, &self.sampling);
            let step = match result {
                Err(err) if session.decode_plan_for_width(1).intersects(Plan::DFLASH2_NAX_VERIFY)
                    && err.is_dflash2_nonfinite() =>
                {
                    session.set_plan(Plan::EXACT)?;
                    session.dflash2_verify_step(last, remaining, &self.sampling)?
                }
                result => result?,
            };
            if session.dflash2_verify_steps() > previous_verify_steps {
                let qmv_hit = qmv_before.is_some_and(|before| session.dflash2_qmv_calls() > before);
                self.dflash2_verify_plan = self.dflash2_verify_plan | session.plan().exercised_dflash2(qmv_hit);
            }
            self.queue.extend(&step.committed()[1..]);
            return Ok(step.tokens[0]);
        }
        if self.sampling.uses_sampled_readout(false) {
            if let Some(step) = session.copy_step_sampled(last, remaining, &self.sampling)? {
                self.queue.extend(&step.committed()[1..]);
                return Ok(step.tokens[0]);
            }
            return session.decode_sampled(last, &self.sampling, None, None);
        }
        match self.mode {
            MtpMode::Draft if remaining >= 2 && session.can_verify_mtp_pair() && session.mtp_ready() => {
                let lossy = !session.decode_plan_for_width(1).for_decode().is_exact();
                let draft = match self.draft.take() {
                    Some(draft) => draft,
                    None => session.mtp_draft(last)?,
                };
                let step = session.mtp_verify(last, draft, remaining)?;
                if step.count == 0 {
                    self.draft = None;
                    if lossy {
                        return replay_exact(session, last);
                    }
                    return Err(TextError::from("non-finite MTP verification logits"));
                }
                self.draft = step.proposal();
                self.queue.extend(&step.committed()[1..]);
                Ok(step.tokens[0])
            }
            MtpMode::Probe if session.mtp_ready() => {
                let draft = match self.draft.take() {
                    Some(draft) => draft,
                    None => session.mtp_draft(last)?,
                };
                let next = decode_greedy_step(session, last)?;
                self.probe_drafts += 1;
                self.probe_hits += u64::from(draft == next);
                if remaining >= 2 && session.mtp_ready() {
                    self.draft = Some(session.mtp_draft(next)?);
                } else {
                    self.draft = None;
                }
                Ok(next)
            }
            MtpMode::Off if remaining >= 2 && session.copy_ready() => {
                let step = match session.copy_step(last, remaining) {
                    Err(err) if err.copy_nonfinite_rows().is_some()
                        && !session.decode_plan_for_width(1).for_decode().is_exact() =>
                    {
                        return replay_exact(session, last);
                    }
                    result => result?,
                };
                self.queue.extend(&step.committed()[1..]);
                Ok(step.tokens[0])
            }
            _ => {
                self.draft = None;
                decode_greedy_step(session, last)
            }
        }
    }

    fn dflash2_verify_plan(&self) -> Plan {
        self.dflash2_verify_plan
    }

    fn report(&self, session: &TextSession<'_>) -> serde_json::Value {
        let stats = session.mtp_stats();
        let mut report = json!({ "mode": self.mode.name(), "head": stats });
        let rate = |hits: u64, total: u64| if total == 0 { 0.0 } else { hits as f64 / total as f64 };
        match self.mode {
            MtpMode::Draft => {
                let alpha = rate(stats.accepted, stats.verify_steps);
                report["acceptance"] = json!(alpha);
                report["tokens_per_step"] = json!(rate(stats.committed, stats.verify_steps));
            }
            MtpMode::Probe => {
                let alpha = rate(self.probe_hits, self.probe_drafts);
                report["probe_drafts"] = json!(self.probe_drafts);
                report["probe_hits"] = json!(self.probe_hits);
                report["acceptance"] = json!(alpha);
                // Expected committed tokens per verification step with one draft.
                report["tokens_per_step"] = json!(1.0 + alpha);
                report["gate_1_5"] = json!(1.0 + alpha >= 1.5);
            }
            MtpMode::Off => {}
        }
        report
    }
}

enum Command {
    Run(Options),
    Batch(batch::Options),
    Help,
    Version,
}

fn resolve_quant_cache(explicit: Option<PathBuf>, env_dir: Option<OsString>) -> Option<PathBuf> {
    explicit.or_else(|| env_dir.filter(|value| !value.is_empty()).map(PathBuf::from))
}

fn parse_args(args: impl IntoIterator<Item = OsString>) -> CliResult<Command> {
    parse_args_with_env(
        args,
        io::stdin().is_terminal(),
        env::var_os("VESPERFORGE_QUANT_CACHE_DIR"),
    )
}

#[cfg(test)]
fn parse_args_with_tty(
    args: impl IntoIterator<Item = OsString>,
    stdin_is_terminal: bool,
) -> CliResult<Command> {
    parse_args_with_env(args, stdin_is_terminal, None)
}

fn parse_args_with_env(
    args: impl IntoIterator<Item = OsString>,
    stdin_is_terminal: bool,
    quant_cache_env: Option<OsString>,
) -> CliResult<Command> {
    let mut model = None;
    let mut prompt = None;
    let mut prompt_file = None;
    let mut system = None;
    let mut images = Vec::new();
    let mut max_tokens = None;
    let mut context_length = None;
    let mut temperature = None;
    let mut top_p = None;
    let mut top_k = None;
    let mut presence_penalty = None;
    let mut seed = None;
    let mut stops = Vec::new();
    let mut raw = false;
    let mut hide_thinking = false;
    let mut quiet = false;
    let mut wired_gib = None;
    let mut glm_sparse_nax = false;
    let mut thinking = false;
    let mut json = false;
    let mut dry_run = false;
    let mut requests = None;
    let mut stream = false;
    let mut streams = None;
    let mut precision = PrecisionMode::default();
    let mut sentinel = None;
    let mut mtp = None;
    let mut mtp_file = None;
    let mut draft_model = None;
    let mut draft_quant = None;
    let mut convert = quant_convert::Options::default();
    let mut context_cache = None;
    let mut context_cache_max_gib = None;
    let mut args = args.into_iter();

    while let Some(arg) = args.next() {
        let (flag, mut inline) = split_long_flag(arg)?;
        let flag = flag.as_str();
        let mut value = || {
            inline
                .take()
                .or_else(|| args.next())
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        let mut text = || {
            value()?
                .into_string()
                .map_err(|_| format!("{flag} requires UTF-8 text"))
        };
        let reject_inline = |inline: Option<OsString>| -> CliResult<()> {
            if inline.is_some() {
                return Err(format!("{flag} does not take a value").into());
            }
            Ok(())
        };
        match flag {
            "-m" | "--model" => model = Some(PathBuf::from(value()?)),
            "-p" | "--prompt" => prompt = Some(text()?),
            "--prompt-file" => prompt_file = Some(PathBuf::from(value()?)),
            "--system" => system = Some(text()?),
            "--image" => images.push(PathBuf::from(value()?)),
            "-n" | "--max-tokens" => {
                max_tokens = Some(
                    text()?
                        .parse::<usize>()
                        .ok()
                        .filter(|&count| count > 0)
                        .ok_or("--max-tokens requires a positive integer")?,
                );
            }
            "--context-length" => {
                context_length = Some(
                    text()?
                        .parse::<usize>()
                        .ok()
                        .filter(|&count| count > 0)
                        .ok_or("--context-length requires a positive integer")?,
                );
            }
            "--temperature" => {
                let parsed = text()?
                    .parse::<f32>()
                    .ok()
                    .filter(|t| t.is_finite() && *t >= 0.0)
                    .ok_or("--temperature requires a finite number >= 0")?;
                temperature = Some(parsed);
            }
            "--top-p" => {
                let parsed = text()?
                    .parse::<f32>()
                    .ok()
                    .filter(|p| p.is_finite() && (0.0..=1.0).contains(p))
                    .ok_or("--top-p requires a finite number in [0, 1]")?;
                top_p = Some(parsed);
            }
            "--top-k" => {
                let parsed = text()?
                    .parse::<usize>()
                    .ok()
                    .filter(|&k| k <= u32::MAX as usize)
                    .ok_or("--top-k requires a non-negative 32-bit integer")?;
                top_k = (parsed > 0).then_some(parsed as u32);
            }
            "--presence-penalty" => {
                let parsed = text()?
                    .parse::<f32>()
                    .ok()
                    .filter(|p| p.is_finite() && (-2.0..=2.0).contains(p))
                    .ok_or("--presence-penalty requires a finite number in [-2, 2]")?;
                presence_penalty = Some(parsed);
            }
            "--seed" => {
                let raw_seed = text()?;
                seed = Some(if raw_seed.eq_ignore_ascii_case("random") {
                    SeedArg::Random
                } else {
                    SeedArg::Fixed(
                        raw_seed
                            .parse::<u64>()
                            .map_err(|_| "--seed requires a u64 integer or random")?,
                    )
                });
            }
            "--stop" => {
                let stop = text()?;
                if stop.is_empty() || stop.len() > MAX_STOP_BYTES {
                    return Err(format!(
                        "--stop requires a non-empty string of at most {MAX_STOP_BYTES} bytes"
                    )
                    .into());
                }
                if stops.len() >= MAX_STOP_SEQUENCES {
                    return Err(format!(
                        "--stop accepts at most {MAX_STOP_SEQUENCES} sequences"
                    )
                    .into());
                }
                stops.push(stop);
            }
            "--raw" => {
                reject_inline(inline)?;
                raw = true;
            }
            "--hide-thinking" => {
                reject_inline(inline)?;
                hide_thinking = true;
            }
            "-q" | "--quiet" => {
                reject_inline(inline)?;
                quiet = true;
            }
            "--requests" => requests = Some(PathBuf::from(value()?)),
            "--stream" => {
                reject_inline(inline)?;
                stream = true;
            }
            "--streams" => {
                streams = Some(
                    text()?
                        .parse::<usize>()
                        .ok()
                        .filter(|n| (1..=vesperforge::scheduler::MAX_DEEPSEEK_DECODE_LANES).contains(n))
                        .ok_or("--streams must be between 1 and 32")?,
                );
            }
            "--glm-sparse-nax" => {
                reject_inline(inline)?;
                glm_sparse_nax = true;
            }
            "--wired-gib" => {
                wired_gib = Some(
                    text()?
                        .parse::<u64>()
                        .ok()
                        .filter(|&size| size > 0 && size.checked_mul(1 << 30).is_some())
                        .ok_or("--wired-gib requires a positive integer number of GiB")?,
                );
            }
            "--precision" => precision = text()?.parse::<PrecisionMode>()?,
            "--sentinel" => sentinel = Some(text()?.parse::<SentinelMode>()?),
            "--mtp" | "--no-mtp" | "--mtp-probe" => {
                reject_inline(inline)?;
                let mode = match flag {
                    "--mtp" => MtpMode::Draft,
                    "--no-mtp" => MtpMode::Off,
                    "--mtp-probe" => MtpMode::Probe,
                    _ => unreachable!(),
                };
                if let Some(prev) = mtp && prev != mode {
                    return Err("Choose only one of --mtp, --no-mtp, or --mtp-probe".into());
                }
                mtp = Some(mode);
            }
            "--mtp-file" => mtp_file = Some(PathBuf::from(value()?)),
            "--draft-model" => draft_model = Some(PathBuf::from(value()?)),
            "--draft-quant" => {
                draft_quant = Some(text()?.parse::<vesperforge::dflash2::DraftQuant>()?);
            }
            "--convert-target" => convert.target = text()?.parse()?,
            "--quant-cache" => convert.cache = Some(PathBuf::from(value()?)),
            "--thinking" => {
                reject_inline(inline)?;
                thinking = true;
            }
            "--context-cache" => context_cache = Some(PathBuf::from(value()?)),
            "--context-cache-max-gib" => {
                context_cache_max_gib = Some(
                    text()?
                        .parse::<u64>()
                        .ok()
                        .filter(|&gib| gib > 0 && gib.checked_mul(1 << 30).is_some())
                        .ok_or("--context-cache-max-gib requires a positive integer number of GiB")?,
                );
            }
            "--json" => {
                reject_inline(inline)?;
                json = true;
            }
            "--dry-run" => {
                reject_inline(inline)?;
                dry_run = true;
            }
            "-h" | "--help" => {
                reject_inline(inline)?;
                return Ok(Command::Help);
            }
            "-V" | "--version" => {
                reject_inline(inline)?;
                return Ok(Command::Version);
            }
            _ => return Err(format!("Unknown option {flag}. See --help.").into()),
        }
    }

    if mtp_file.is_some() {
        if mtp == Some(MtpMode::Off) {
            return Err("--mtp-file cannot be combined with --no-mtp".into());
        }
        if draft_model.is_some() {
            return Err("--mtp-file cannot be combined with --draft-model".into());
        }
        mtp.get_or_insert(MtpMode::Draft);
    }
    if draft_quant.is_some() && draft_model.is_none() {
        return Err("--draft-quant requires --draft-model".into());
    }
    if draft_model.is_some() && matches!(mtp, Some(MtpMode::Draft | MtpMode::Probe)) {
        return Err("--draft-model cannot be combined with --mtp or --mtp-probe".into());
    }
    if context_cache_max_gib.is_some() && context_cache.is_none() {
        return Err("--context-cache-max-gib requires --context-cache".into());
    }
    if glm_sparse_nax && precision == PrecisionMode::Exact {
        return Err("--glm-sparse-nax cannot be combined with --precision exact".into());
    }
    let quant_cache_from_cli = convert.cache.is_some();
    convert.cache = resolve_quant_cache(convert.cache, quant_cache_env);

    if let Some(requests) = requests {
        if mtp == Some(MtpMode::Probe) {
            return Err("--mtp-probe applies to a single --prompt run".into());
        }
        if json {
            return Err("--requests already emits JSONL and cannot be combined with --json".into());
        }
        if prompt.is_some() || prompt_file.is_some() || system.is_some() || !images.is_empty()
            || thinking || dry_run
            || temperature.is_some() || top_p.is_some() || top_k.is_some()
            || presence_penalty.is_some() || seed.is_some()
            || !stops.is_empty() || raw || hide_thinking
        {
            return Err("Batch mode accepts text prompt settings in the JSONL requests".into());
        }
        return Ok(Command::Batch(batch::Options {
            model,
            requests,
            streams: streams.unwrap_or(2),
            max_tokens: max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            context_length,
            quiet,
            wired_gib,
            glm_sparse_nax,
            mtp: draft_model.is_none() && mtp == Some(MtpMode::Draft),
            no_mtp: mtp == Some(MtpMode::Off) || draft_model.is_some(),
            mtp_file,
            draft_model,
            draft_quant,
            stream,
            precision,
            sentinel: sentinel.unwrap_or_default(),
            convert,
            quant_cache_from_cli,
            context_cache,
            context_cache_max_gib,
        }));
    }
    if stream {
        return Err("--stream requires --requests".into());
    }
    if streams.is_some() {
        return Err("--streams requires --requests".into());
    }
    if sentinel.is_some() {
        return Err("--sentinel requires --requests".into());
    }
    if draft_model.is_some() && !images.is_empty() {
        return Err("--draft-model requires a text-only prompt".into());
    }
    if raw && (!images.is_empty() || system.is_some()) {
        return Err("--raw requires a text-only prompt without --system".into());
    }
    let mtp_override = if draft_model.is_some() {
        Some(false)
    } else {
        match mtp {
            Some(MtpMode::Off) => Some(false),
            Some(MtpMode::Draft | MtpMode::Probe) => Some(true),
            None => None,
        }
    };
    let no_mtp = mtp_override == Some(false);
    let mtp = if draft_model.is_some() {
        MtpMode::Off
    } else {
        match mtp {
            Some(mode) => mode,
            None => MtpMode::from_env(env::var_os("VESPERFORGE_MTP"))?,
        }
    };
    let sampling_active = (temperature.is_some_and(|t| t > 0.0) && top_p != Some(0.0))
        || presence_penalty.is_some_and(|p| p != 0.0);
    if sampling_active && mtp_file.is_some() {
        return Err("--mtp-file requires greedy decoding (temperature 0, presence-penalty 0)".into());
    }
    if sampling_active && mtp == MtpMode::Probe {
        return Err("--mtp-probe requires greedy decoding (temperature 0, presence-penalty 0)".into());
    }
    if mtp != MtpMode::Off && !images.is_empty() {
        return Err("--mtp requires a text-only prompt".into());
    }
    if context_cache.is_some() && !images.is_empty() {
        return Err("--context-cache requires a text-only prompt".into());
    }
    let prompt = match (prompt, prompt_file) {
        (Some(text), None) => PromptInput::Text(text),
        (None, Some(file)) => PromptInput::File(file),
        (Some(_), Some(_)) => return Err("Choose either --prompt or --prompt-file".into()),
        (None, None) if !stdin_is_terminal => PromptInput::File(PathBuf::from("-")),
        (None, None) => return Err("Pass a user message with --prompt or --prompt-file".into()),
    };
    Ok(Command::Run(Options {
        model,
        prompt,
        system,
        images,
        max_tokens,
        context_length,
        temperature,
        top_p,
        top_k,
        presence_penalty,
        seed,
        stops,
        raw,
        hide_thinking,
        quiet,
        wired_gib,
        glm_sparse_nax,
        thinking,
        json,
        dry_run,
        precision,
        mtp,
        mtp_override,
        no_mtp,
        mtp_file,
        draft_model,
        draft_quant,
        convert,
        quant_cache_from_cli,
        context_cache,
        context_cache_max_gib,
    }))
}

pub(crate) fn random_u64() -> u64 {
    let mut bytes = [0u8; 8];
    // SAFETY: `arc4random_buf` fills the buffer with OS CSPRNG bytes.
    unsafe { libc::arc4random_buf(bytes.as_mut_ptr().cast(), bytes.len()) };
    u64::from_le_bytes(bytes)
}

fn looks_like_hf_repo_id(path: &Path) -> bool {
    if path.is_absolute() {
        return false;
    }
    let mut parts = path.components();
    let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let is_plain = |comp: std::path::Component<'_>| match comp {
        std::path::Component::Normal(s) => s
            .to_str()
            .is_some_and(|name| !name.is_empty() && !name.starts_with('.') && !name.starts_with('~')),
        _ => false,
    };
    is_plain(a) && is_plain(b)
}

pub(crate) fn validate_model_path(path: &Path) -> CliResult<()> {
    if !path.exists() {
        if looks_like_hf_repo_id(path) {
            return Err(format!(
                "Model path does not exist: {} (Vesperforge runs local checkpoints only. Download the Hugging Face repository to a local directory first)",
                path.display()
            )
            .into());
        }
        return Err(format!(
            "Model path does not exist: {}. Pass a local checkpoint directory or .gguf file",
            path.display()
        )
        .into());
    }
    if path.is_dir() && !path.join("config.json").is_file()
        && let Ok(entries) = fs::read_dir(path)
    {
        let mut ggufs: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && vesperforge::gguf::is_gguf(p))
            .collect();
        ggufs.sort();
        if let Some(first) = ggufs.first() {
            if ggufs.len() > 1 {
                return Err(format!(
                    "Model path {} is a directory containing {} GGUF files (for example {}). Pass the first model .gguf shard directly to --model",
                    path.display(),
                    ggufs.len(),
                    first.display()
                )
                .into());
            }
            return Err(format!(
                "Model path {} is a directory containing GGUF file(s) (for example {}). Pass the .gguf file path directly to --model",
                path.display(),
                first.display()
            )
            .into());
        }
    }
    Ok(())
}

pub(crate) fn unused_convert_warnings(
    convert: &quant_convert::Options,
    quant_cache_from_cli: bool,
    is_gguf: bool,
    checkpoint: &Checkpoint,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let skips_quant_convert = is_gguf
        || checkpoint.bailing
        || checkpoint.inkling2
        || checkpoint.ernie55
        || checkpoint.deepseek41;
    if skips_quant_convert && convert.target != quant_convert::Target::Auto {
        warnings.push(format!(
            "vesperforge: warning: --convert-target {} applies only to Hugging Face FP8 and GPTQ checkpoints and is ignored for this model",
            convert.target.name()
        ));
    }
    if quant_cache_from_cli
        && convert.cache.is_some()
        && (checkpoint.bailing || checkpoint.inkling2 || checkpoint.ernie55)
    {
        warnings.push(
            "vesperforge: warning: --quant-cache applies only to Hugging Face FP8/GPTQ, DeepSeek, and GGUF checkpoints and is ignored for this model"
                .into(),
        );
    }
    warnings
}

pub(crate) fn warn_unused_convert_options(
    convert: &quant_convert::Options,
    quant_cache_from_cli: bool,
    is_gguf: bool,
    checkpoint: &Checkpoint,
    quiet: bool,
) {
    if quiet {
        return;
    }
    for warning in unused_convert_warnings(convert, quant_cache_from_cli, is_gguf, checkpoint) {
        eprintln!("{warning}");
    }
}

pub(crate) fn open_context_cache(dir: &Path, quiet: bool) -> CliResult<Option<Arc<SessionCache>>> {
    match SessionCache::open(dir) {
        Ok(cache) => {
            cache.store().advance_generation();
            Ok(Some(Arc::new(cache)))
        }
        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
            if !quiet {
                eprintln!(
                    "vesperforge: note: context cache {} is locked by another process, continuing without disk cache",
                    dir.display()
                );
            }
            Ok(None)
        }
        Err(error) => Err(format!("Open the context cache: {error}").into()),
    }
}

fn context_cache_watermarks(max_gib: u64) -> Option<vesperforge::context_store::gc::Watermarks> {
    let high_bytes = max_gib.checked_mul(1u64 << 30).filter(|&bytes| bytes > 0)?;
    let low_bytes = ((u128::from(high_bytes) * 4) / 5) as u64;
    Some(vesperforge::context_store::gc::Watermarks {
        high_bytes,
        low_bytes,
        keep_generations: 2,
    })
}

fn collect_context_cache(
    store: &vesperforge::context_store::ContextStore,
    max_gib: u64,
    quiet: bool,
) -> Option<vesperforge::context_store::gc::Collection> {
    let Some(watermarks) = context_cache_watermarks(max_gib) else {
        if !quiet {
            eprintln!("vesperforge: warning: invalid --context-cache-max-gib {max_gib}");
        }
        return None;
    };
    store.advance_generation();
    match store.collect(watermarks) {
        Ok(report) => Some(report),
        Err(error) => {
            if !quiet {
                eprintln!("vesperforge: warning: failed to collect context cache: {error}");
            }
            None
        }
    }
}

fn model_path(model: Option<PathBuf>) -> CliResult<PathBuf> {
    match model {
        Some(path) => Ok(path),
        None => Ok(vesperforge::paths::default_models_dir()?.join(DEFAULT_MODEL)),
    }
}

fn open_cli_gguf(
    path: &Path,
    mtp: Option<&Path>,
) -> CliResult<Option<vesperforge::gguf::Checkpoint>> {
    use vesperforge::gguf::{self, Checkpoint};
    match mtp {
        Some(mtp) => Ok(Some(Checkpoint::open_with_mtp(path, mtp)?)),
        None => Ok(gguf::is_gguf(path)
            .then(|| Checkpoint::open(path))
            .transpose()?),
    }
}

fn gguf_prompt_loads_mtp(load: load_policy::ModelLoad) -> bool {
    matches!(
        load,
        load_policy::ModelLoad::Mtp | load_policy::ModelLoad::GlmSparseNax { mtp: true }
    )
}

fn context_len(prompt_tokens: usize, max_tokens: usize) -> CliResult<usize> {
    prompt_tokens
        .checked_add(max_tokens)
        .ok_or_else(|| "Prompt length plus --max-tokens exceeds the supported size".into())
}

#[cfg(test)]
fn literal_stop_boundary(text: &str, markers: &[&str]) -> (usize, bool) {
    if let Some(offset) = markers.iter().filter_map(|marker| text.find(marker)).min() {
        return (offset, true);
    }
    let held = markers.iter().filter_map(|marker| {
        (1..marker.len()).rev().find(|&len| {
            marker.is_char_boundary(len) && text.ends_with(&marker[..len])
        })
    }).max().unwrap_or(0);
    (text.len() - held, false)
}

struct ChatCodec<'a>(&'a Chat);

impl Codec for ChatCodec<'_> {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.0.encode_dialect_text(text).unwrap_or_default()
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.tokenizer.decode(ids, false).unwrap_or_default()
    }
}

#[derive(Default)]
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

    fn finish(&mut self, chat: &Chat) -> CliResult<String> {
        if self.ids.len() == self.prefix {
            return Ok(String::new());
        }
        let before = chat.tokenizer.decode(&self.ids[..self.prefix], false)?;
        let text = chat.tokenizer.decode(&self.ids, false)?;
        let fresh = if let Some(rest) = text.strip_prefix(&before) {
            rest.to_owned()
        } else {
            chat.tokenizer.decode(&self.ids[self.prefix..], false)?
        };
        self.ids.clear();
        self.prefix = 0;
        Ok(fresh)
    }
}

struct StopPattern {
    bytes: Vec<u8>,
    fallback: Vec<usize>,
    matched: usize,
}

impl StopPattern {
    fn new(text: &str) -> Self {
        let bytes = text.as_bytes().to_vec();
        let mut pattern = Self {
            fallback: vec![0; bytes.len()],
            bytes,
            matched: 0,
        };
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
    fn new(sequences: &[String]) -> Option<Self> {
        (!sequences.is_empty()).then(|| Self {
            patterns: sequences.iter().map(|s| StopPattern::new(s)).collect(),
            held: None,
        })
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
                SemanticEvent::OutputTextDelta { item_index, text } => (item_index, text),
                other => {
                    self.flush(&mut events);
                    events.push(other);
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
                let matched = self
                    .patterns
                    .iter_mut()
                    .filter_map(|pattern| pattern.advance(byte).then_some(pattern.bytes.len()))
                    .max();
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

enum ResponseParser {
    Dialect(Box<StreamParser>, Detok, DialectKind),
    Think(ThinkParser, Detok),
}

impl ResponseParser {
    fn detected_kind(chat: &Chat, model_type: Option<&str>, raw: bool) -> Option<DialectKind> {
        if raw {
            None
        } else {
            DialectKind::detect(model_type, chat.template_source()).or_else(|| chat.dialect_kind())
        }
    }

    fn for_run(
        chat: &Chat,
        model_type: Option<&str>,
        prompt: &str,
        token_ids: &[u32],
        thinking: bool,
        raw: bool,
    ) -> Self {
        if let Some(kind) = Self::detected_kind(chat, model_type, raw)
            && let Ok(ids) = ControlIds::resolve(
                kind,
                |token| chat.tokenizer.token_to_id(token),
                chat.eos_ids(),
            )
            && let Ok(dialect) = Dialect::new(kind, ids.clone())
        {
            let (starts_in_reasoning, reasoning_prefix) = match kind {
                DialectKind::Ernie55 => {
                    let starts = thinking;
                    let prefix = if starts { vec![ids.think_open] } else { Vec::new() };
                    (starts, prefix)
                }
                DialectKind::Inkling2 => (false, Vec::new()),
                _ => {
                    let open = (ids.think_open != u32::MAX).then_some(ids.think_open);
                    let close = (ids.think_close != u32::MAX).then_some(ids.think_close);
                    let last = |token: Option<u32>| {
                        token.and_then(|tok| token_ids.iter().rposition(|&id| id == tok))
                    };
                    let prefix = if last(open) > last(close) {
                        token_ids[last(open).expect("open think marker")..].to_vec()
                    } else {
                        dialect.literal_reasoning_prefix(token_ids, &ChatCodec(chat))
                    };
                    (!prefix.is_empty(), prefix)
                }
            };
            let parser = StreamParser::new(ParserConfig {
                dialect,
                tools: vec![],
                starts_in_reasoning,
                reasoning_prefix,
                parallel_tool_calls: false,
                tools_enabled: false,
                call_id_prefix: "call".into(),
            });
            return Self::Dialect(Box::new(parser), Detok::default(), kind);
        }
        let starts_in_reasoning = !raw && prompt.trim_end().ends_with("<think>");
        Self::Think(ThinkParser::new(starts_in_reasoning), Detok::default())
    }

    fn push(&mut self, chat: &Chat, id: u32) -> CliResult<(Vec<SemanticEvent>, bool)> {
        match self {
            Self::Dialect(parser, detok, kind) => {
                if matches!(kind, DialectKind::Bailing | DialectKind::Inkling2 | DialectKind::Ernie55) {
                    let bytes = chat.tokenizer.raw_token_bytes(id).unwrap_or_default();
                    parser.push(id, &bytes);
                } else {
                    let text = detok.step(chat, id)?;
                    parser.push(id, text.as_bytes());
                }
                Ok((parser.take_events(), parser.hit_literal_stop()))
            }
            Self::Think(parser, detok) => {
                let text = detok.step(chat, id)?;
                Ok((parser.push(text.as_bytes()), false))
            }
        }
    }

    fn finish(
        &mut self,
        chat: &Chat,
        stop_token: Option<u32>,
        reason: StopReason,
    ) -> CliResult<Vec<SemanticEvent>> {
        match self {
            Self::Dialect(parser, detok, kind) => {
                if !matches!(
                    kind,
                    DialectKind::Bailing | DialectKind::Inkling2 | DialectKind::Ernie55
                ) {
                    let tail = detok.finish(chat)?;
                    if !tail.is_empty() {
                        // `u32::MAX` is reserved by `ControlIds` as the absent sentinel.
                        parser.push(u32::MAX - 1, tail.as_bytes());
                    }
                }
                let _outcome = parser.finish(stop_token, reason);
                Ok(parser.take_events())
            }
            Self::Think(parser, detok) => {
                let tail = detok.finish(chat)?;
                let mut events = if tail.is_empty() {
                    Vec::new()
                } else {
                    parser.push(tail.as_bytes())
                };
                if let Some(event) = parser.finish() {
                    events.push(event);
                }
                Ok(events)
            }
        }
    }
}

struct OutputSink {
    stream_stdout: bool,
    hide_thinking: bool,
    in_think: bool,
    wrote_any: bool,
    ends_with_newline: bool,
    reasoning: String,
    content: String,
}

impl OutputSink {
    fn new(stream_stdout: bool, hide_thinking: bool) -> Self {
        Self {
            stream_stdout,
            hide_thinking,
            in_think: false,
            wrote_any: false,
            ends_with_newline: false,
            reasoning: String::new(),
            content: String::new(),
        }
    }

    fn write_events(&mut self, events: Vec<SemanticEvent>, output: &mut impl Write) -> CliResult<()> {
        for event in events {
            match event {
                SemanticEvent::ReasoningDelta { text, .. } => {
                    self.reasoning.push_str(&text);
                    if self.stream_stdout && !self.hide_thinking && !text.is_empty() {
                        if !self.in_think {
                            output.write_all(b"<think>")?;
                            self.in_think = true;
                        }
                        output.write_all(text.as_bytes())?;
                        output.flush()?;
                        self.wrote_any = true;
                        self.ends_with_newline = text.ends_with('\n');
                    }
                }
                SemanticEvent::OutputTextDelta { text, .. } => {
                    self.content.push_str(&text);
                    if self.stream_stdout && !text.is_empty() {
                        if self.in_think {
                            output.write_all(b"</think>\n")?;
                            self.in_think = false;
                        }
                        output.write_all(text.as_bytes())?;
                        output.flush()?;
                        self.wrote_any = true;
                        self.ends_with_newline = text.ends_with('\n');
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn finish(&mut self, output: &mut impl Write) -> CliResult<()> {
        if self.stream_stdout {
            if self.in_think {
                output.write_all(b"</think>\n")?;
                self.in_think = false;
                self.wrote_any = true;
                self.ends_with_newline = true;
            }
            if self.wrote_any && !self.ends_with_newline {
                writeln!(output)?;
            }
            output.flush()?;
        }
        Ok(())
    }
}

fn sample_multimodal_first_token(
    out: &TextOutput,
    sampling: &SamplingSpec,
    sampling_active: bool,
    prompt_len: usize,
) -> CliResult<u32> {
    if !sampling_active {
        return Ok(out.token_id);
    }
    let params = SampleParams::new(sampling, prompt_len as u64);
    reference_sample(&out.logits, &params, None, None)
        .map_err(|err| format!("sample multimodal first token: {err}").into())
}

fn run(options: Options, output: &mut impl Write) -> CliResult<()> {
    precision::candidate_plan_override()?;
    quant_convert::set_quiet(options.quiet);
    let user = match options.prompt {
        PromptInput::Text(text) => text,
        PromptInput::File(path) if path == Path::new("-") => {
            let mut text = String::new();
            io::stdin().lock().read_to_string(&mut text)?;
            text
        }
        PromptInput::File(path) => fs::read_to_string(&path)
            .map_err(|error| format!("Read {}: {error}", path.display()))?,
    };
    if user.trim().is_empty() && options.images.is_empty() {
        return Err("The user message must contain text or be accompanied by --image".into());
    }
    let model_path = model_path(options.model)?;
    validate_model_path(&model_path)?;
    let gguf = open_cli_gguf(&model_path, options.mtp_file.as_deref())?;
    if gguf.is_some() && !options.images.is_empty() {
        return Err("GGUF text checkpoints do not accept --image".into());
    }

    let checkpoint = gguf.as_ref().map_or_else(|| Checkpoint::probe(&model_path), Checkpoint::from_gguf);
    let model_type = gguf
        .as_ref()
        .and_then(|c| c.config().ok())
        .or_else(|| {
            fs::read_to_string(model_path.join("config.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        })
        .and_then(|cfg| {
            cfg["text_config"]["model_type"]
                .as_str()
                .or_else(|| cfg["model_type"].as_str())
                .map(str::to_owned)
        });
    warn_unused_convert_options(
        &options.convert,
        options.quant_cache_from_cli,
        gguf.is_some(),
        &checkpoint,
        options.quiet,
    );
    let chat = match &gguf {
        Some(checkpoint) => Chat::from_gguf_with_raw(&model_path, checkpoint, options.raw)?,
        None => Chat::load_with_raw(&model_path, options.raw)?,
    };
    let (prompt, token_ids) = chat.prompt(
        &user,
        options.system.as_deref(),
        options.images.len(),
        options.thinking,
    )?;
    if options.dry_run {
        if options.json {
            let mut result = json!({
                "prompt": prompt,
                "prompt_tokens": token_ids.len(),
                "token_ids": token_ids,
                "eos_token_ids": chat.eos_token_ids,
            });
            if let Some(gib) = options.wired_gib {
                result["glm_wired_requested_bytes"] = json!(gib << 30);
            }
            writeln!(output, "{result}")?;
        } else {
            output.write_all(prompt.as_bytes())?;
        }
        return Ok(());
    }

    // Under `auto` and `fast`, GLM defaults to a host-admitted wired budget and a 2 GiB MLX
    // cache. Explicit flags and `--precision exact` keep their meaning.

    let requested_temp = options.temperature.unwrap_or(0.0);
    let top_p = options.top_p.unwrap_or(1.0);
    let effective_temp = if top_p == 0.0 { 0.0 } else { requested_temp };
    let presence_penalty = options.presence_penalty.unwrap_or(0.0);
    let sampling_active = effective_temp > 0.0;
    let (seed, random_seed_generated) = if sampling_active {
        match options.seed {
            Some(SeedArg::Fixed(seed)) => (seed, false),
            Some(SeedArg::Random) | None => (random_u64(), true),
        }
    } else {
        (
            match options.seed {
                Some(SeedArg::Fixed(seed)) => seed,
                _ => SamplingSpec::default().seed,
            },
            false,
        )
    };
    let sampling = SamplingSpec {
        temperature: effective_temp,
        top_p: if sampling_active { top_p } else { 1.0 },
        top_k: options.top_k,
        presence_penalty,
        seed,
        ..SamplingSpec::default()
    };

    if (checkpoint.inkling2 || checkpoint.ernie55 || checkpoint.deepseek41) && options.mtp == MtpMode::Probe {
        return Err("DSpark does not support --mtp-probe".into());
    }
    let non_greedy = sampling.uses_sampled_readout(false);
    let use_external_draft = options.draft_model.is_some()
        && sampling.supports_dflash2()
        && !(checkpoint.inkling2 && non_greedy);
    let effective_mtp_override = if non_greedy || use_external_draft {
        Some(false)
    } else {
        options.mtp_override
    };
    let effective_no_mtp = options.no_mtp || non_greedy || use_external_draft;
    if non_greedy
        && !options.quiet
        && (options.mtp_override == Some(true)
            || (options.mtp_override.is_none()
                && (checkpoint.deepseek41 || checkpoint.inkling2 || checkpoint.ernie55)))
    {
        eprintln!("vesperforge: note: disabled greedy speculative drafting for sampled decoding");
    }
    if options.draft_model.is_some() && !use_external_draft && !options.quiet {
        eprintln!("vesperforge: note: disabled external DFlash2 drafting for sampled or constrained decoding");
    }
    if random_seed_generated && !options.quiet {
        eprintln!("vesperforge: using random seed {seed}");
    }

    let draft_setup = if let Some(draft_dir) = &options.draft_model
        && use_external_draft
    {
        let (_target_kind, target_spec) = vesperforge::text::TextModel::probe_dflash2_target(&model_path)?;
        let manifest = vesperforge::dflash2::load_and_validate_manifest(draft_dir, true)?;
        vesperforge::dflash2::check_target_compatibility(&manifest.config, &target_spec)?;
        let quant = options.draft_quant.unwrap_or(vesperforge::dflash2::DraftQuant::Q4);
        Some((manifest, quant, target_spec))
    } else {
        None
    };
    let policy = load_policy::resolve_for_host(
        &LoadPolicyInput {
            entry: Entry::Prompt,
            precision: options.precision,
            mtp: effective_mtp_override == Some(true),
            no_mtp: effective_no_mtp,
            glm_sparse_nax: options.glm_sparse_nax,
            comparison: false,
        },
        &checkpoint,
        &EnvKnobs::from_env(),
        vesperforge::text::host_memory_bytes().unwrap_or(0),
    );
    let wired = match options.wired_gib.filter(|_| !checkpoint.manages_wired_budget()) {
        Some(gib) => Some(glm_wired::Budget::for_checkpoint(
            gib,
            &model_path,
            policy.load,
            options.convert.target,
            1,
            gguf.as_ref(),
        )?),
        None => {
            glm_wired::Budget::default_for_checkpoint(
                &model_path,
                policy.wired_candidates_gib,
                policy.load,
                options.convert.target,
                1,
                gguf.as_ref(),
                draft_setup.as_ref().map(|(manifest, quant, _)| (&manifest.config, *quant)),
            )?
        }
    };
    let wired = wired.map(glm_wired::Budget::enter).transpose()?;
    let _deepseek_wired = (checkpoint.deepseek41 && options.wired_gib.is_none())
        .then(|| load_policy::configure_deepseek41_wired_with_mtp(&model_path, 1, effective_mtp_override))
        .transpose()?;
    let _cache = policy.cache_limit_bytes
        .map(|bytes| vesperforge::governor::WiredLimitArbiter::global().cache_lease(bytes))
        .transpose()?;
    let images = if options.images.is_empty() {
        Vec::new()
    } else {
        let vision = Vision::load(&model_path)?;
        options
            .images
            .iter()
            .map(|path| vision.encode(path))
            .collect::<Result<Vec<_>, _>>()?
    };
    let multimodal = (!images.is_empty())
        .then(|| vision::prepare_prompt(&token_ids, &images))
        .transpose()?;
    let prompt_tokens = multimodal
        .as_ref()
        .map_or(token_ids.len(), |prompt| prompt.token_ids.len());
    let requested_context = match options.context_length {
        Some(ctx) => {
            if prompt_tokens >= ctx {
                return Err(format!(
                    "Prompt length ({prompt_tokens}) reaches or exceeds --context-length ({ctx})"
                )
                .into());
            }
            ctx
        }
        None => options.max_tokens.map_or(
            Ok(prompt_tokens.saturating_add(1)),
            |limit| context_len(prompt_tokens, limit),
        )?,
    };
    let mut model = load_policy::with_cli_mtp_override(effective_mtp_override, || -> CliResult<_> {
        let model_limit = wired.as_ref().map(glm_wired::Scope::effective_model_limit_bytes);
        let model = if model_limit.is_some() {
            vesperforge::text::TextModel::load_cli_target_with_options(
                &model_path, gguf.as_ref(), 1, policy.load, &options.convert,
                vesperforge::text::TextLoadOptions { wired_model_limit_bytes: model_limit, ..Default::default() },
                |_| Ok(()),
            )?
        } else if let Some(checkpoint) = &gguf {
            let sparse_nax = matches!(policy.load, load_policy::ModelLoad::GlmSparseNax { .. });
            vesperforge::text::TextModel::load_gguf_prompt_with_options(
                &model_path,
                checkpoint,
                &options.convert,
                sparse_nax,
                gguf_prompt_loads_mtp(policy.load),
            )?
        } else if checkpoint.ernie55 {
            vesperforge::text::TextModel::load_ernie55_for_context(
                &model_path, 1, !effective_no_mtp && matches!(policy.load, load_policy::ModelLoad::Mtp),
                requested_context, options.wired_gib.map(|gib| gib << 30),
            )?
        } else if checkpoint.inkling2 {
            let external_draft_bytes = draft_setup
                .as_ref()
                .map(|(manifest, quant, _)| load_policy::dflash2_wired_reserve(&manifest.config, *quant, 1))
                .transpose()?
                .unwrap_or(0);
            vesperforge::text::TextModel::load_inkling2_for_context_with_draft(
                &model_path, 1, matches!(policy.load, load_policy::ModelLoad::Mtp),
                requested_context, options.wired_gib.map(|gib| gib << 30), external_draft_bytes,
            )?
        } else if checkpoint.bailing {
            vesperforge::text::TextModel::load_bailing_for_context(
                &model_path, 1, matches!(policy.load, load_policy::ModelLoad::Mtp),
                requested_context, options.wired_gib.map(|gib| gib << 30),
            )?
        } else {
            policy.load.load_single_with_options(&model_path, &options.convert)?
        };
        Ok(model)
    })?;
    if !options.quiet && let Some(routes) = model.flash_moe_routes()? {
        eprintln!("Flash MoE {routes}");
    }
    let loaded_dflash2 = draft_setup
        .map(|(manifest, quant, target_spec)| model.load_dflash2(manifest, quant, &target_spec))
        .transpose()?;
    let mtp = if non_greedy
        || checkpoint.inkling2
        || checkpoint.ernie55
        || checkpoint.deepseek41
        || (checkpoint.bailing && !matches!(policy.load, load_policy::ModelLoad::Mtp))
    {
        MtpMode::Off
    } else {
        options.mtp
    };
    let (mut session, max_tokens, plan_context) = match (options.context_length, options.max_tokens) {
        (Some(ctx), Some(limit)) => {
            let needed = context_len(prompt_tokens, limit)?;
            if needed > ctx {
                return Err(format!(
                    "Prompt length ({prompt_tokens}) plus --max-tokens ({limit}) exceeds --context-length ({ctx})"
                )
                .into());
            }
            (model.session(ctx)?, limit, ctx)
        }
        (Some(ctx), None) => {
            let remaining = ctx
                .checked_sub(prompt_tokens)
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    format!(
                        "Prompt length ({prompt_tokens}) reaches or exceeds --context-length ({ctx})"
                    )
                })?;
            (model.session(ctx)?, remaining, ctx)
        }
        (None, Some(limit)) => {
            let context_len = context_len(prompt_tokens, limit)?;
            (model.session(context_len)?, limit, context_len)
        }
        (None, None) => {
            let max_context = model.max_context();
            let remaining = max_context
                .checked_sub(prompt_tokens)
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    format!(
                        "Prompt length ({prompt_tokens}) reaches or exceeds the model context window ({max_context})"
                    )
                })?;
            (model.session_unbounded()?, remaining, prompt_tokens.max(1))
        }
    };
    let plan = precision::try_resolve_for_draft(
        options.precision, model.kind(), plan_context, 1, loaded_dflash2.is_some(),
    )?;
    let explicit_bits = if options.precision == PrecisionMode::Exact {
        Plan::EXACT
    } else {
        precision::candidate_plan_override()?.unwrap_or(Plan::EXACT)
    };
    let plan = normalize_prompt_plan(plan, model.kind(), loaded_dflash2.is_some(), non_greedy,
        explicit_bits, || model.has_qwen27_dflash2_nax_qmv(), || model.has_nax_sdpa())?;
    let plan = apply_default_glm_sparse_nax(
        plan,
        options.precision,
        multimodal.is_some(),
        loaded_dflash2.is_some(),
        model.default_glm_sparse_nax(),
    );
    session.set_precision_mode(options.precision);
    session.set_scheduled_plan(plan)?;
    let plan = session.plan();
    let mtp = prompt_mtp_for_plan(mtp, plan, model.kind());
    if options.mtp_file.is_some() && mtp == MtpMode::Off {
        return Err("--mtp-file requires a precision plan that supports MTP".into());
    }
    session.set_stop_ids(&chat.eos_ids());
    if mtp != MtpMode::Off {
        session.enable_mtp()?;
    }
    if loaded_dflash2.is_some() {
        session.enable_dflash2()?;
    }
    let mut decoder = Decoder::new(mtp, loaded_dflash2.is_some(), sampling.clone());
    let cache = options
        .context_cache
        .as_deref()
        .map(|dir| open_context_cache(dir, options.quiet))
        .transpose()?
        .flatten();
    let weights = if multimodal.is_none() && cache.is_some() {
        Some(model.fingerprint_source_weights(options.convert.cache.as_deref())?)
    } else {
        None
    };

    let start = Instant::now();
    let mut cached_tokens = 0;
    let mut next_token = match (multimodal, &cache) {
        (Some(prompt), _) => {
            let out = session.prefill_with_vision(&prompt.token_ids, &prompt.spans)?;
            sample_multimodal_first_token(&out, &sampling, sampling_active, prompt.token_ids.len())?
        }
        (None, Some(cache)) => {
            let (token, restored) = cached_prefill(
                &mut session,
                cache,
                weights.expect("weights fingerprint"),
                &token_ids,
                &sampling,
            )?;
            cached_tokens = restored;
            token
        }
        (None, None) if sampling_active => {
            session.start_text_prefill(token_ids.clone())?;
            loop {
                vesperforge::signal::check()?;
                if let Some(token) = session.prefill_step_sampled(&sampling, None)? {
                    break token;
                }
            }
        }
        (None, None) => session.prefill(&token_ids)?.token_id,
    };
    let prefill_seconds = start.elapsed().as_secs_f64();
    if decoder.dflash2 && session.dflash2_active() && max_tokens > 2 && !chat.is_eos(next_token) {
        session.dflash2_propose(next_token, &sampling)?;
    }

    let start = Instant::now();
    let mut generated = Vec::new();
    let mut stop_reason = "length";
    let mut parser = ResponseParser::for_run(
        &chat,
        model_type.as_deref(),
        &prompt,
        &token_ids,
        options.thinking,
        options.raw,
    );
    let mut stop_filter = StopSequences::new(&options.stops);
    let mut sink = OutputSink::new(!options.json, options.hide_thinking);
    let literal_stop_ids: Vec<_> =
        if ResponseParser::detected_kind(&chat, model_type.as_deref(), options.raw)
            == Some(DialectKind::Bailing)
        {
        DialectKind::Bailing
            .literal_stop_strings()
            .iter()
            .filter_map(|marker| chat.tokenizer.token_to_id(marker))
            .collect()
    } else {
        Vec::new()
    };

    for index in 0..max_tokens {
        vesperforge::signal::check()?;
        if chat.is_eos(next_token) || literal_stop_ids.contains(&next_token) {
            stop_reason = "eos";
            break;
        }
        generated.push(next_token);
        let (events, literal_stopped) = parser.push(&chat, next_token)?;
        let (events, user_stopped) = match &mut stop_filter {
            Some(filter) => filter.filter(events),
            None => (events, false),
        };
        sink.write_events(events, output)?;
        if user_stopped {
            stop_reason = "stop";
            break;
        }
        if literal_stopped {
            stop_reason = "eos";
            break;
        }
        if index + 1 < max_tokens {
            next_token = decoder.next(&mut session, next_token, max_tokens - index - 1)?;
        }
    }

    if stop_reason != "stop" {
        let (stop, reason) = if stop_reason == "eos" {
            (Some(next_token), StopReason::EndTurn)
        } else {
            (None, StopReason::MaxOutputTokens)
        };
        let mut events = parser.finish(&chat, stop, reason)?;
        if let Some(filter) = &mut stop_filter {
            let (filtered, user_stopped) = filter.filter(events);
            events = filtered;
            if user_stopped {
                stop_reason = "stop";
            } else {
                filter.flush(&mut events);
            }
        }
        sink.write_events(events, output)?;
    }
    sink.finish(output)?;

    let dspark = session.dspark_stats();
    let history_copy = session.history_copy_stats();
    let dflash2_receipt = loaded_dflash2.as_ref().map(|loaded| {
        let stats = session.dflash2_stats();
        let copy = if model.kind() == precision::ModelKind::Qwen27 {
            history_copy.unwrap_or_default()
        } else {
            vesperforge::text::HistoryCopyStats::default()
        };
        let verify_steps = stats.verify_steps.saturating_add(copy.steps);
        let draft_tokens = stats.draft_tokens.saturating_add(copy.draft_tokens);
        let accepted = stats.accepted.saturating_add(copy.accepted);
        let committed = stats.committed.saturating_add(copy.committed);
        vesperforge::dflash2::ExternalDraftReceipt::from_run(
            &loaded.manifest,
            loaded.quant,
            loaded.resident_bytes,
            verify_steps,
            draft_tokens,
            accepted,
            committed,
            stats.sentinel_disabled_steps,
            &[(0, &generated)],
            verify_steps > 0 && sampling_active,
            decoder.dflash2_verify_plan(),
        )
    });
    let generation_seconds = start.elapsed().as_secs_f64();
    let generated_tokens = generated.len();
    let mtp_report = (mtp != MtpMode::Off && (options.json || !options.quiet))
        .then(|| decoder.report(&session));
    drop(session);
    let wired_receipt = wired.map(glm_wired::Scope::finish).transpose()?;
    finish_context_cache(cache, options.context_cache_max_gib, options.quiet)?;
    if options.json {
        let mut result = json!({
            "text": sink.content,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "generated_tokens": generated_tokens,
            "stop_reason": stop_reason,
            "prefill_seconds": prefill_seconds,
            "generation_seconds": generation_seconds,
        });
        if let Some(summary) = model.ple_stream_summary() {
            result["ple_stream"] = json!(summary);
        }
        if let Some(receipt) = wired_receipt {
            result["glm_wired"] = json!(receipt);
        }
        if !sink.reasoning.is_empty() {
            result["reasoning"] = json!(sink.reasoning);
        }
        if sampling_active {
            result["seed"] = json!(seed);
        }
        if let Some(report) = mtp_report {
            result["mtp"] = report;
        }
        if dspark.dspark_loaded {
            result["dspark"] = json!(dspark);
        }
        if (dspark.dspark_loaded || dflash2_receipt.is_some())
            && let Some(copy) = history_copy
        {
            result["history_copy"] = json!(copy);
        }
        if let Some(receipt) = &dflash2_receipt {
            result["external_draft"] = json!(receipt);
            result["nax_verify_sdpa_calls_by_width"] =
                json!(vesperforge::text::nax_verify_sdpa_calls_by_width().as_slice());
            let qmv = vesperforge::text::nax_verify_qmv_calls_by_width();
            let qmv_wide = vesperforge::text::nax_verify_qmv_wide_calls();
            if qmv[8] > 0 || qmv_wide > 0 {
                result["max_active_sessions"] = json!(1);
                result["nax_verify_qmv_calls_by_width"] = json!(qmv);
                if qmv[8] > 0 {
                    result["nax_verify_qmv_calls_8"] = json!(qmv[8]);
                }
                if qmv_wide > 0 {
                    result["nax_verify_qmv_wide_calls"] = json!(qmv_wide);
                }
            }
        } else {
            result["output_tokens_sha256"] = json!(vesperforge::dflash2::output_streams_sha256(&[(0, &generated)]));
        }
        writeln!(output, "{result}")?;
    } else if !options.quiet {
        eprintln!(
            "{prompt_tokens} prompt tokens ({cached_tokens} cached), {generated_tokens} generated tokens ({stop_reason}), prefill {prefill_seconds:.3}s, generation {generation_seconds:.3}s"
        );
        if let Some(report) = mtp_report {
            eprintln!("mtp {report}");
        }
        if dspark.dspark_loaded {
            eprintln!("dspark {}", json!(dspark));
        }
        if (dspark.dspark_loaded || dflash2_receipt.is_some())
            && let Some(copy) = history_copy
        {
            eprintln!("history_copy {}", json!(copy));
        }
        if let Some(receipt) = &dflash2_receipt {
            eprintln!("dflash2 {}", json!(receipt));
        }
    }

    Ok(())
}

pub(crate) fn finish_context_cache(
    cache: Option<Arc<SessionCache>>, max_gib: Option<u64>, quiet: bool,
) -> CliResult<()> {
    if let Some(cache) = cache {
        let cache = Arc::into_inner(cache).ok_or("Context cache still has open scopes")?;
        let store = max_gib.map(|_| cache.store().clone());
        cache.finish().map_err(|error| format!("Write the context cache: {error}"))?;
        if let (Some(max_gib), Some(store)) = (max_gib, store) {
            let _ = collect_context_cache(&store, max_gib, quiet);
        }
    }
    Ok(())
}

fn allow_snapshot_fault_restart(snapshot_restarted: &mut bool, is_snapshot_fault: bool) -> bool {
    if !is_snapshot_fault || *snapshot_restarted {
        return false;
    }
    *snapshot_restarted = true;
    true
}

/// Restore the deepest cached prefix of `tokens`, prefill the rest one chunk at a time and
/// store a snapshot at the start of the last chunk. Return the seed token and the
/// number of restored tokens.
fn cached_prefill(
    session: &mut TextSession<'_>,
    cache: &Arc<SessionCache>,
    weights: [u8; 32],
    tokens: &[u32],
    sampling: &SamplingSpec,
) -> CliResult<(u32, usize)> {
    let domain = session.model().session_cache_domain(weights, session);
    let scope = CacheScope::durable(cache.clone()).waiting_for_ring();
    let boundaries = session.prefill_boundaries(tokens.len());
    let mut restored = 0;
    session.model().verify_streaming_weights()?;
    if let Some(snapshot) = scope.find(&domain, tokens, &boundaries) {
        let started = if scope.can_persist_cold_blocks() {
            snapshot.start_live_paged(session, tokens.to_vec())
        } else {
            snapshot.start(session, tokens.to_vec())
        };
        if started.is_ok() {
            restored = snapshot.end;
        } else {
            session.model().verify_streaming_weights()?;
        }
    }
    if restored == 0 {
        session.start_text_prefill(tokens.to_vec())?;
        if scope.can_persist_cold_blocks() {
            session.maybe_enable_live_qsa_paging(&scope, tokens.len())?;
        }
    }
    session.hold_snapshot_point();
    let mut chain = vesperforge::session_cache::BlockChain::default();
    let mut snapshot_restarted = false;
    loop {
        vesperforge::signal::check()?;
        let boundary = session.snapshot_boundary().map(|(at, _)| at);
        let step = scope.capture_with_chain(&domain, &mut chain, session, tokens)
            .and_then(|_| {
                if let Some(at) = boundary
                    && session.has_qsa_paging()
                    && at.is_multiple_of(vesperforge::text::SNAPSHOT_BLOCK)
                {
                    let promoted = session.qsa_promoted_blocks();
                    let target = at / vesperforge::text::SNAPSHOT_BLOCK;
                    if target > promoted {
                        let keys = chain.exported_keys_range(promoted, target);
                        if keys.len() == target - promoted {
                            let _ = session.promote_qsa_cold(&scope, at, &keys)?;
                        }
                    }
                }
                session.prefill_step_sampled(sampling, None)
            });
        match step {
            Ok(Some(token)) => return Ok((token, restored)),
            Ok(None) => {}
            Err(error) if allow_snapshot_fault_restart(&mut snapshot_restarted, error.is_snapshot_fault()) => {
                session.model().verify_streaming_weights()?;
                session.start_text_prefill(tokens.to_vec())?;
                session.hold_snapshot_point();
                chain.clear();
                restored = 0;
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn main() -> ExitCode {
    run_cli(env::args_os().skip(1).collect())
}

fn run_cli(mut args: Vec<OsString>) -> ExitCode {
    match args.first().and_then(|arg| arg.to_str()) {
        #[cfg(feature = "serve")]
        Some("serve") => return vf_serve::run_cli(args.into_iter().skip(1)),
        #[cfg(not(feature = "serve"))]
        Some("serve") => {
            eprintln!("vesperforge: serve is unavailable. Rebuild with the serve feature.");
            return ExitCode::from(2);
        }
        Some("image") => return image_cli::main(args.split_off(1)),
        Some("upscale") => return vesperforge::upscale::cli::main(args.split_off(1)),
        Some("probe") => return probe::main(args.split_off(1)),
        Some("quantize") => return vesperforge::quantize::main(args.split_off(1)),
        _ => {}
    }
    vesperforge::signal::install();
    let result = parse_args(args).and_then(|command| {
        let mut output = io::stdout().lock();
        match command {
            Command::Run(options) => run(options, &mut output)?,
            Command::Batch(options) => batch::run(options, &mut output)?,
            Command::Help => write!(output, "{USAGE}{SERVE_HELP}{HELP}")?,
            Command::Version => writeln!(output, "vesperforge {}", env!("CARGO_PKG_VERSION"))?,
        }
        output.flush()?;
        Ok(())
    });

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if vesperforge::signal::interrupted()
                || error.downcast_ref::<vesperforge::signal::Interrupted>().is_some()
                || error.downcast_ref::<TextError>().is_some_and(TextError::is_interrupted)
                || error
                    .downcast_ref::<io::Error>()
                    .is_some_and(|error| error.kind() == io::ErrorKind::Interrupted)
            {
                return ExitCode::from(130);
            }
            if error
                .downcast_ref::<io::Error>()
                .is_some_and(|error| error.kind() == io::ErrorKind::BrokenPipe)
            {
                return ExitCode::SUCCESS;
            }
            eprintln!("vesperforge: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(all(test, not(feature = "serve")))]
#[test]
fn disabled_serve_is_hidden_and_exits_with_usage_error() {
    assert!(SERVE_HELP.is_empty());
    assert_eq!(run_cli(vec!["serve".into(), "--help".into()]), ExitCode::from(2));
}

#[cfg(test)]
mod batch_cli_tests {
    #[test]
    fn literal_stop_holds_an_incomplete_marker() {
        let marker = &["<|role_end|>"];
        assert_eq!(super::literal_stop_boundary("visible<|role", marker), (7, false));
        assert_eq!(super::literal_stop_boundary("<|role_end|>trailing", marker), (0, true));
        assert_eq!(super::literal_stop_boundary("<|role_else", marker), (11, false));
    }

    use super::*;

    fn parse(args: &[&str]) -> CliResult<Command> {
        parse_args(args.iter().map(OsString::from))
    }

    #[test]
    fn batch_options_validate_without_loading_a_model() {
        let Command::Batch(options) = parse(&["--requests", "-", "--streams", "4"]).unwrap() else {
            panic!("expected batch mode");
        };
        assert_eq!(options.streams, 4);
        assert_eq!(options.requests, Path::new("-"));
        assert!(parse(&["--requests", "-", "--streams", "33"]).is_err());
        assert!(parse(&["--prompt", "hello", "--streams", "2"]).is_err());
        assert!(parse(&["--requests", "-", "--image", "photo.png"]).is_err());
        let Command::Batch(glm) = parse(&[
            "--requests", "-", "--streams", "2", "--wired-gib", "184", "--glm-sparse-nax",
        ]).unwrap() else {
            panic!("expected GLM batch options");
        };
        assert_eq!(glm.wired_gib, Some(184));
        assert!(glm.glm_sparse_nax);
        assert!(!options.glm_sparse_nax);
        assert!(parse(&["--requests", "-", "--wired-gib", "0"]).is_err());
        assert!(parse(&["--requests", "-", "--glm-wired-gib", "184"]).is_err());
        assert_eq!(options.precision, PrecisionMode::Auto);
        let Command::Batch(exact) = parse(&["--requests", "-", "--precision", "exact"]).unwrap() else {
            panic!("expected batch mode");
        };
        assert_eq!(exact.precision, PrecisionMode::Exact);
        let Command::Batch(fast) = parse(&["--requests", "-", "--precision", "fast"]).unwrap() else {
            panic!("expected batch mode");
        };
        assert_eq!(fast.precision, PrecisionMode::Fast);
        assert!(parse(&["--requests", "-", "--precision", "lossy"]).is_err());
        assert_eq!(options.sentinel, SentinelMode::Shadow);
        let Command::Batch(active) = parse(&["--requests", "-", "--sentinel", "active"]).unwrap() else {
            panic!("expected batch mode");
        };
        assert_eq!(active.sentinel, SentinelMode::Active);
        assert!(parse(&["--prompt", "hi", "--sentinel", "off"]).is_err());
        let Command::Batch(streamed) = parse(&["--requests", "-", "--stream"]).unwrap() else {
            panic!("expected batch mode");
        };
        assert!(streamed.stream);
        assert!(!options.stream);
        assert!(parse(&["--prompt", "hi", "--stream"]).is_err());
    }

    #[test]
    fn glm_sparse_nax_flag_defaults_false_and_parses_explicitly() {
        let Command::Run(default) = parse(&["--prompt", "hello"]).unwrap() else {
            panic!("expected single chat");
        };
        let Command::Run(nax) = parse(&["--prompt", "hello", "--glm-sparse-nax"]).unwrap() else {
            panic!("expected single chat");
        };
        assert!(!default.glm_sparse_nax);
        assert!(nax.glm_sparse_nax);
        assert_eq!(default.max_tokens, None);
        let Err(prompt_err) = parse(&["--prompt", "hello", "--glm-sparse-nax", "--precision", "exact"]) else {
            panic!("expected conflict error for --prompt");
        };
        assert_eq!(
            prompt_err.to_string(),
            "--glm-sparse-nax cannot be combined with --precision exact"
        );
        let Err(batch_err) = parse(&["--requests", "-", "--glm-sparse-nax", "--precision", "exact"]) else {
            panic!("expected conflict error for --requests");
        };
        assert_eq!(
            batch_err.to_string(),
            "--glm-sparse-nax cannot be combined with --precision exact"
        );
        let Command::Run(capped) = parse(&["--prompt", "hello", "--max-tokens", "4096"]).unwrap() else {
            panic!("expected single chat");
        };
        assert_eq!(capped.max_tokens, Some(4096));
    }

    #[test]
    fn mtp_supports_text_only_prompt_and_batch_modes() {
        let Command::Run(draft) = parse(&["--prompt", "hello", "--mtp"]).unwrap() else {
            panic!("expected single chat");
        };
        let Command::Run(probe) = parse(&["--prompt", "hello", "--mtp-probe"]).unwrap() else {
            panic!("expected single chat");
        };
        assert_eq!(draft.mtp, MtpMode::Draft);
        assert_eq!(probe.mtp, MtpMode::Probe);
        let Command::Batch(batch) = parse(&["--requests", "-", "--mtp"]).unwrap() else {
            panic!("expected batch mode");
        };
        assert!(batch.mtp);
        assert!(parse(&["--requests", "-", "--mtp-probe"]).is_err());
        assert!(parse(&["--prompt", "hello", "--image", "photo.png", "--mtp"]).is_err());
        let Command::Run(glm_mtp) = parse(&[
            "--prompt", "hello", "--wired-gib", "192", "--glm-sparse-nax", "--mtp",
        ]).unwrap() else {
            panic!("expected GLM single chat with MTP");
        };
        assert_eq!(glm_mtp.mtp, MtpMode::Draft);
        assert!(glm_mtp.glm_sparse_nax);
        assert_eq!(glm_mtp.wired_gib, Some(192));
        let Command::Batch(glm_batch_mtp) = parse(&[
            "--requests", "-", "--streams", "4", "--wired-gib", "192",
            "--glm-sparse-nax", "--mtp",
        ]).unwrap() else {
            panic!("expected GLM batch with MTP");
        };
        assert!(glm_batch_mtp.mtp);
        assert!(glm_batch_mtp.glm_sparse_nax);
        assert_eq!(glm_batch_mtp.wired_gib, Some(192));
        assert_eq!(MtpMode::from_env(None).unwrap(), MtpMode::Off);
        assert_eq!(MtpMode::from_env(Some("0".into())).unwrap(), MtpMode::Off);
        assert_eq!(MtpMode::from_env(Some("1".into())).unwrap(), MtpMode::Draft);
        assert_eq!(MtpMode::from_env(Some("probe".into())).unwrap(), MtpMode::Probe);
        assert!(MtpMode::from_env(Some("yes".into())).is_err());
    }

    #[test]
    fn cli_mtp_file_enables_prompt_and_batch_mtp_and_rejects_conflicts() {
        let head = Path::new("draft.gguf");
        let Command::Run(prompt) =
            parse(&["--prompt", "hello", "--mtp-file", "draft.gguf"]).unwrap()
        else {
            panic!("expected prompt");
        };
        assert_eq!(prompt.mtp_file.as_deref(), Some(head));
        assert_eq!(prompt.mtp, MtpMode::Draft);
        assert_eq!(prompt.mtp_override, Some(true));
        let Command::Batch(batch) = parse(&["--requests", "-", "--mtp-file=draft.gguf"]).unwrap()
        else {
            panic!("expected batch");
        };
        assert_eq!(batch.mtp_file.as_deref(), Some(head));
        assert!(batch.mtp && !batch.no_mtp);
        for conflict in ["--no-mtp", "--draft-model=other", "--temperature=1"] {
            let err = parse(&["--prompt", "hello", "--mtp-file", "draft.gguf", conflict])
                .err()
                .unwrap()
                .to_string();
            assert!(err.contains("--mtp-file"), "{err}");
            if conflict == "--no-mtp" {
                assert!(err.contains(conflict), "{err}");
            }
        }
        let err = open_cli_gguf(Path::new("safetensors"), Some(head))
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("requires a GGUF --model"), "{err}");
        assert!(HELP.contains("--mtp-file PATH"));
    }

    #[test]
    fn cli_mtp_file_admission_checks_the_widest_effective_decode_plan() {
        use vesperforge::precision::ModelKind::{FlashNext, Qwen4Moe35B};
        use vesperforge::text_engine;

        let plan = Plan::C_VERIFY_NAX_QMV;
        for kind in [FlashNext, Qwen4Moe35B] {
            let prefill_mtp = text_engine::session_mtp(kind, true, plan, true);
            assert!(prefill_mtp);
            for width in [1, 2, 4] {
                let effective = precision::effective_decode_plans(&vec![plan; width]);
                let supported = text_engine::lane_mtp(kind, true, effective[0], true);
                let admission = batch::check_batch_mtp_file(kind, plan, width, prefill_mtp);
                assert_eq!(admission.is_ok(), supported);
            }
            assert!(batch::check_batch_mtp_file(kind, Plan::C_QWEN_DFLASH_QMM, 4, true).is_err());
            assert!(batch::check_batch_mtp_file(kind, Plan::EXACT, 4, true).is_ok());
        }
    }

    #[test]
    fn cli_mtp_file_rejects_comparison_margins_only_when_enabled() {
        let Command::Batch(options) = parse(&["--requests", "-", "--mtp-file=draft.gguf"]).unwrap()
        else {
            panic!("expected batch");
        };
        let enabled = Some(std::ffi::OsStr::new("1"));
        let has_mtp_file = options.mtp_file.is_some();
        let error = batch::comparison_margins(true, enabled, has_mtp_file).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("--mtp-file cannot be used with batch comparison margins")
        );
        assert!(!batch::comparison_margins(false, enabled, has_mtp_file).unwrap());
        assert!(
            !batch::comparison_margins(true, Some(std::ffi::OsStr::new("0")), has_mtp_file)
                .unwrap()
        );
        assert!(batch::comparison_margins(true, enabled, false).unwrap());
    }

    #[test]
    fn draft_model_cli_parsing_and_conflicts() {
        let Command::Run(run) = parse(&[
            "--prompt", "hello", "--draft-model", "/tmp/dflash2", "--draft-quant", "q8",
        ]).unwrap() else {
            panic!("expected single prompt with draft model");
        };
        assert_eq!(run.draft_model.as_deref(), Some(Path::new("/tmp/dflash2")));
        assert_eq!(run.draft_quant, Some(vesperforge::dflash2::DraftQuant::Q8));
        assert_eq!(run.mtp, MtpMode::Off);
        assert!(run.no_mtp);

        let Command::Batch(batch) = parse(&[
            "--requests", "-", "--streams", "4", "--draft-model", "/tmp/dflash2", "--draft-quant", "bf16",
        ]).unwrap() else {
            panic!("expected batch mode with draft model");
        };
        assert_eq!(batch.draft_model.as_deref(), Some(Path::new("/tmp/dflash2")));
        assert_eq!(batch.draft_quant, Some(vesperforge::dflash2::DraftQuant::Bf16));
        assert!(!batch.mtp);
        assert!(batch.no_mtp);

        assert!(parse(&["--prompt", "hello", "--draft-quant", "q4"]).is_err());
        assert!(parse(&["--prompt", "hello", "--draft-model", "/tmp/d", "--draft-quant", "fp8"]).is_err());
        assert!(parse(&["--prompt", "hello", "--draft-model", "/tmp/d", "--mtp"]).is_err());
        assert!(parse(&["--prompt", "hello", "--draft-model", "/tmp/d", "--mtp-probe"]).is_err());
        assert!(parse(&["--prompt", "hello", "--draft-model", "/tmp/d", "--image", "a.png"]).is_err());
        assert!(parse(&["--requests", "-", "--draft-model", "/tmp/d", "--mtp"]).is_err());
    }

    #[test]
    fn requests_rejects_json_and_tracks_tri_state_mtp_override() {
        assert!(parse(&["--requests", "-", "--json"]).is_err());
        let Command::Run(unset) = parse(&["--prompt", "hello"]).unwrap() else {
            panic!("expected single chat");
        };
        assert_eq!(unset.mtp_override, None);
        let Command::Run(explicit_on) = parse(&["--prompt", "hello", "--mtp"]).unwrap() else {
            panic!("expected single chat");
        };
        assert_eq!(explicit_on.mtp_override, Some(true));
        let Command::Run(explicit_off) = parse(&["--prompt", "hello", "--no-mtp"]).unwrap() else {
            panic!("expected single chat");
        };
        assert_eq!(explicit_off.mtp_override, Some(false));
    }

    #[test]
    fn cli_decoder_allows_unconstrained_sampled_dflash2() {
        let sampling = SamplingSpec {
            temperature: 0.8,
            top_p: 0.9,
            top_k: Some(24),
            ..SamplingSpec::default()
        };
        assert!(Decoder::new(MtpMode::Off, true, sampling.clone()).dflash2);
        assert!(!Decoder::new(MtpMode::Off, false, sampling.clone()).dflash2);
        let constrained = SamplingSpec {
            contract: vesperforge::protocol::OutputContract::JsonObject,
            ..sampling
        };
        assert!(!Decoder::new(MtpMode::Off, true, constrained).dflash2);
        let greedy_constrained = SamplingSpec {
            temperature: 0.0,
            contract: vesperforge::protocol::OutputContract::JsonObject,
            ..SamplingSpec::default()
        };
        assert!(!Decoder::new(MtpMode::Off, true, greedy_constrained).dflash2);
    }

    #[test]
    fn external_draft_receipt_matches_bench_guard_contract() {
        let manifest = vesperforge::dflash2::DFlash2Manifest {
            dir: PathBuf::from("/tmp/Qwen3.8-27B-DFlash2"),
            config: vesperforge::dflash2::DFlash2Config {
                architecture: "DFlash2DraftModel".into(),
                num_hidden_layers: 5,
                block_size: 8,
                hidden_size: 5120,
                intermediate_size: 17408,
                num_attention_heads: 40,
                num_key_value_heads: 8,
                head_dim: 128,
                sliding_window: 2048,
                conv_kernel_size: 2,
                conv_group_size: 16,
                selector_rank: 256,
                selector_top_k: 16,
                vocab_size: 248320,
                valid_vocab_size: Some(248320),
                mask_token_id: 248071,
                rope_theta: 10000000.0,
                rms_norm_eps: 1e-6,
                max_position_embeddings: 1048576,
                is_causal: false,
                target_hidden_reduction: None,
                final_logit_softcapping: None,
                target_layer_ids: vec![1, 13, 25, 37, 49],
            },
            license_spdx: "Apache-2.0".into(),
            safetensors_path: PathBuf::from("/tmp/Qwen3.8-27B-DFlash2/model.safetensors"),
            disk_bytes: 3_848_817_896,
            tensor_count: 81,
            safetensors_sha256: Some("a".repeat(64)),
        };
        let tokens = [11u32, 22, 33, 44, 55, 66, 77];
        let receipt = vesperforge::dflash2::ExternalDraftReceipt::from_run(
            &manifest,
            vesperforge::dflash2::DraftQuant::Q4,
            1_307_516_928,
            2,
            14,
            5,
            12,
            4,
            &[(0, &tokens)],
            false,
            Plan::EXACT,
        );
        let value = json!({ "external_draft": receipt });
        let ext = value.get("external_draft").expect("external_draft object");
        assert_eq!(ext["enabled"], json!(true));
        assert_eq!(ext["kind"], json!("dflash2"));
        assert_eq!(ext["architecture"], json!("DFlash2DraftModel"));
        assert_eq!(ext["license_spdx"], json!("Apache-2.0"));
        assert_eq!(ext["resident_quant"], json!("oq4_g64_bf16_codebooks"));
        assert_eq!(ext["safetensors_sha256"].as_str().map(str::len), Some(64));
        assert_eq!(ext["verify_steps"], json!(2));
        assert_eq!(ext["draft_tokens"], json!(14));
        assert_eq!(ext["accepted"], json!(5));
        assert_eq!(ext["committed_tokens"], json!(7));
        assert_eq!(ext["sentinel_disabled_steps"], json!(4));
        assert_eq!(ext["lossless_mode"], json!("greedy_0ulp_certified"));
        assert_eq!(ext["output_hash_version"], json!(2));
        assert_eq!(ext["output_tokens_sha256"].as_str().map(str::len), Some(64));
        assert_eq!(ext["mean_acceptance_length"], json!(3.5));
    }

    #[test]
    fn gguf_prompt_loads_mtp_includes_glm_sparse_nax_with_mtp() {
        use vesperforge::load_policy::ModelLoad;
        assert!(gguf_prompt_loads_mtp(ModelLoad::Mtp));
        assert!(gguf_prompt_loads_mtp(ModelLoad::GlmSparseNax { mtp: true }));
        assert!(!gguf_prompt_loads_mtp(ModelLoad::GlmSparseNax { mtp: false }));
        assert!(!gguf_prompt_loads_mtp(ModelLoad::Plain));
        assert!(!gguf_prompt_loads_mtp(ModelLoad::AutoMtp {
            dense: true,
            flash: true,
        }));
    }

    #[test]
    fn cli_flag_equals_aliases_sampling_and_conflicts_parse_cleanly() {
        let cmd = parse_args_with_tty(
            [
                "-m",
                "/tmp/model",
                "-p",
                "hi",
                "-n",
                "32",
                "-q",
                "--temperature=0.7",
                "--top-p=0.9",
                "--top-k=40",
                "--seed=1234",
                "--stop=DONE",
                "--stop=END",
                "--context-length=4096",
                "--raw",
                "--hide-thinking",
            ]
            .into_iter()
            .map(OsString::from),
            true,
        )
        .unwrap();
        let Command::Run(opts) = cmd else {
            panic!("expected Run command");
        };
        assert_eq!(opts.model, Some(PathBuf::from("/tmp/model")));
        assert!(matches!(opts.prompt, PromptInput::Text(ref s) if s == "hi"));
        assert_eq!(opts.max_tokens, Some(32));
        assert!(opts.quiet);
        assert!((opts.temperature.unwrap() - 0.7).abs() < 1e-6);
        assert!((opts.top_p.unwrap() - 0.9).abs() < 1e-6);
        assert_eq!(opts.top_k, Some(40));
        assert_eq!(opts.seed, Some(SeedArg::Fixed(1234)));
        assert_eq!(opts.stops, vec!["DONE", "END"]);
        assert_eq!(opts.context_length, Some(4096));
        assert!(opts.raw);
        assert!(opts.hide_thinking);

        let random_seed_cmd = parse_args_with_tty(
            ["--prompt=hi", "--temperature=0.5", "--seed=random"]
                .into_iter()
                .map(OsString::from),
            true,
        )
        .unwrap();
        let Command::Run(random_opts) = random_seed_cmd else {
            panic!("expected Run command");
        };
        assert_eq!(random_opts.seed, Some(SeedArg::Random));

        assert!(parse_args_with_tty(
            ["-p", "hi", "--mtp", "--no-mtp"].into_iter().map(OsString::from),
            true,
        )
        .is_err());
        assert!(parse_args_with_tty(
            ["-p", "hi", "--mtp=yes"].into_iter().map(OsString::from),
            true,
        )
        .is_err());
        assert!(parse_args_with_tty(
            ["-p", "hi", "--stop="].into_iter().map(OsString::from),
            true,
        )
        .is_err());
        let Command::Run(pen) = parse_args_with_tty(
            ["-p", "hi", "--presence-penalty", "1.5"].into_iter().map(OsString::from),
            true,
        )
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(pen.presence_penalty, Some(1.5));
        // Penalized greedy (--temperature 0 --presence-penalty 1.5 --mtp, or --top-p 0) disables
        // MTP/DFlash2 and strips lossy NAX decode plans while keeping temperature 0.
        for argv in [
            vec!["-p", "hi", "--temperature", "0", "--presence-penalty", "1.5", "--mtp"],
            vec!["-p", "hi", "--temperature", "0.8", "--top-p", "0", "--presence-penalty", "1.5", "--mtp"],
        ] {
            let Command::Run(opts) = parse_args_with_tty(argv.into_iter().map(OsString::from), true).unwrap() else {
                panic!("expected Run");
            };
            let top_p = opts.top_p.unwrap_or(1.0);
            let effective_temp = if top_p == 0.0 { 0.0 } else { opts.temperature.unwrap_or(0.0) };
            let spec = SamplingSpec {
                temperature: effective_temp,
                presence_penalty: opts.presence_penalty.unwrap_or(0.0),
                ..SamplingSpec::default()
            };
            assert_eq!(spec.temperature, 0.0);
            assert!(spec.uses_sampled_readout(false));
            assert!(!spec.is_greedy_unconstrained());
            assert!(!spec.supports_dflash2());
            let plan = normalize_prompt_plan(
                Plan::C_VERIFY_NAX_SDPA,
                precision::ModelKind::Qwen27,
                false,
                spec.uses_sampled_readout(false),
                Plan::EXACT,
                || false,
                || true,
            )
            .unwrap();
            assert_eq!(plan, Plan::EXACT);
        }
        assert!(parse_args_with_tty(
            ["-p", "hi", "--temperature", "0", "--presence-penalty", "1.5", "--mtp-probe"]
                .into_iter()
                .map(OsString::from),
            true,
        )
        .is_err());
        assert!(parse_args_with_tty(
            ["-p", "hi", "--presence-penalty=2.5"].into_iter().map(OsString::from),
            true,
        )
        .is_err());
        assert!(parse_args_with_tty(
            ["-p", "hi", "--presence-penalty=-2.5"].into_iter().map(OsString::from),
            true,
        )
        .is_err());
        assert!(parse_args_with_tty(
            [
                "-p", "hi", "--stop", "1", "--stop", "2", "--stop", "3", "--stop", "4", "--stop", "5",
            ]
            .into_iter()
            .map(OsString::from),
            true,
        )
        .is_err());
        assert!(parse_args_with_tty(
            ["-p", "hi", "--temperature=-0.1"].into_iter().map(OsString::from),
            true,
        )
        .is_err());
        assert!(parse_args_with_tty(
            ["-p", "hi", "--top-p=1.2"].into_iter().map(OsString::from),
            true,
        )
        .is_err());
        assert!(parse_args_with_tty(
            ["-p", "hi", "--context-length=0"].into_iter().map(OsString::from),
            true,
        )
        .is_err());

        // Without prompt on a TTY, parser asks for prompt rather than blocking.
        assert!(parse_args_with_tty(std::iter::empty::<OsString>(), true).is_err());
    }

    #[test]
    fn stop_sequences_truncate_across_chunks_and_flush_partial_prefixes() {
        let mut stopper = StopSequences::new(&["<|end|>".to_string(), "STOP".to_string()]).unwrap();
        let (out1, hit1) = stopper.filter(vec![SemanticEvent::OutputTextDelta {
            item_index: 0,
            text: "hello ST".into(),
        }]);
        assert!(!hit1);
        assert_eq!(out1.len(), 1);
        if let SemanticEvent::OutputTextDelta { text, .. } = &out1[0] {
            assert_eq!(text, "hello ");
        } else {
            panic!("unexpected event");
        }

        let (out2, hit2) = stopper.filter(vec![SemanticEvent::OutputTextDelta {
            item_index: 0,
            text: "OP world".into(),
        }]);
        assert!(hit2);
        assert!(out2.is_empty());

        let mut stopper2 = StopSequences::new(&["STOP".to_string()]).unwrap();
        let (part1, hit_a) = stopper2.filter(vec![SemanticEvent::OutputTextDelta {
            item_index: 0,
            text: "abc ST".into(),
        }]);
        assert!(!hit_a);
        assert_eq!(part1.len(), 1);
        let mut flushed = Vec::new();
        stopper2.flush(&mut flushed);
        assert_eq!(flushed.len(), 1);
        if let SemanticEvent::OutputTextDelta { text, .. } = &flushed[0] {
            assert_eq!(text, "ST");
        } else {
            panic!("expected flushed suffix");
        }
    }

    #[test]
    fn sampling_spec_reference_sample_supports_greedy_top_p_zero_and_seeded_temperature() {
        let logits = [0.2f32, 3.0, 2.8, -1.0];
        let greedy = SamplingSpec {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: 42,
            ..SamplingSpec::default()
        };
        let p_zero = vesperforge::sampling::SampleParams::new(&SamplingSpec {
            temperature: 0.9,
            top_p: 0.0,
            top_k: None,
            seed: 42,
            ..SamplingSpec::default()
        }, 5);
        let p_greedy = vesperforge::sampling::SampleParams::new(&greedy, 5);
        assert_eq!(
            vesperforge::sampling::reference_sample(&logits, &p_zero, None, None).unwrap(),
            1
        );
        assert_eq!(
            vesperforge::sampling::reference_sample(&logits, &p_greedy, None, None).unwrap(),
            1
        );

        let a = random_u64();
        let b = random_u64();
        assert_ne!(a, b);
        let s1 = vesperforge::sampling::SampleParams::new(&SamplingSpec {
            temperature: 1.2,
            top_p: 0.95,
            top_k: Some(3),
            seed: a,
            ..SamplingSpec::default()
        }, 0);
        let s2 = vesperforge::sampling::SampleParams::new(&SamplingSpec {
            temperature: 1.2,
            top_p: 0.95,
            top_k: Some(3),
            seed: a,
            ..SamplingSpec::default()
        }, 0);
        assert_eq!(
            vesperforge::sampling::reference_sample(&logits, &s1, None, None).unwrap(),
            vesperforge::sampling::reference_sample(&logits, &s2, None, None).unwrap(),
        );
    }

    #[test]
    fn output_sink_formats_thinking_tags_and_respects_hide_thinking() {
        let events = vec![
            SemanticEvent::ReasoningDelta {
                item_index: 0,
                text: "plan step".into(),
            },
            SemanticEvent::OutputTextDelta {
                item_index: 0,
                text: "final answer".into(),
            },
        ];

        let mut shown = OutputSink::new(true, false);
        let mut buf = Vec::new();
        shown.write_events(events.clone(), &mut buf).unwrap();
        shown.finish(&mut buf).unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "<think>plan step</think>\nfinal answer\n"
        );
        assert_eq!(shown.reasoning, "plan step");
        assert_eq!(shown.content, "final answer");

        let mut hidden = OutputSink::new(true, true);
        let mut buf_hidden = Vec::new();
        hidden.write_events(events, &mut buf_hidden).unwrap();
        hidden.finish(&mut buf_hidden).unwrap();
        assert_eq!(String::from_utf8(buf_hidden).unwrap(), "final answer\n");
        assert_eq!(hidden.reasoning, "plan step");
        assert_eq!(hidden.content, "final answer");

        let mut reasoning_only = OutputSink::new(true, false);
        let mut buf_only = Vec::new();
        reasoning_only
            .write_events(
                vec![SemanticEvent::ReasoningDelta {
                    item_index: 0,
                    text: "only think".into(),
                }],
                &mut buf_only,
            )
            .unwrap();
        reasoning_only.finish(&mut buf_only).unwrap();
        assert_eq!(String::from_utf8(buf_only).unwrap(), "<think>only think</think>\n");
    }

    #[test]
    fn validate_model_path_reports_hf_repo_and_gguf_directory_errors() {
        let hf_err = validate_model_path(Path::new("Qwen/Qwen3-8B")).unwrap_err().to_string();
        assert!(hf_err.contains("Download the Hugging Face repository"));

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("vf-cli-model-check-{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        let gguf = dir.join("tiny.gguf");
        fs::write(&gguf, b"GGUF\x03\x00\x00\x00").unwrap();
        let dir_err = validate_model_path(&dir).unwrap_err().to_string();
        assert!(dir_err.contains("tiny.gguf"));
        assert!(dir_err.contains("--model"));
        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
#[path = "../../../tests/support/ernie55.rs"]
mod ernie55_support;

#[cfg(test)]
#[test]
fn response_parser_unifies_dialect_and_generic_think_streams() {
    use vesperforge::ernie55_chat::Control;

    let dir = env::temp_dir().join(format!("vf-main-ernie55-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    ernie55_support::write_chat(&dir);
    let chat = Chat::load(&dir).unwrap();

    let mut dialect_parser = ResponseParser::for_run(&chat, None, "hi", &[], true, false);
    assert!(matches!(
        dialect_parser,
        ResponseParser::Dialect(_, _, DialectKind::Ernie55)
    ));
    let mut sink = OutputSink::new(true, false);
    let mut out = Vec::new();
    let ok_ids = chat.tokenizer.encode("ok", false).unwrap().get_ids().to_vec();
    let (events_close, _) = dialect_parser
        .push(&chat, Control::ThinkClose as u32)
        .unwrap();
    sink.write_events(events_close, &mut out).unwrap();
    for id in ok_ids {
        let (events_ok, _) = dialect_parser.push(&chat, id).unwrap();
        sink.write_events(events_ok, &mut out).unwrap();
    }
    let tail = dialect_parser
        .finish(&chat, None, StopReason::EndTurn)
        .unwrap();
    sink.write_events(tail, &mut out).unwrap();
    sink.finish(&mut out).unwrap();
    assert_eq!(sink.content, "ok");

    let raw_parser = ResponseParser::for_run(&chat, None, "<think>", &[], true, true);
    assert!(matches!(raw_parser, ResponseParser::Think(_, _)));

    // Dialect `finish()` must flush non-empty `detok.finish()` tail bytes rather than dropping them.
    let ids = ControlIds::resolve(
        DialectKind::Ernie55,
        |token| chat.tokenizer.token_to_id(token),
        chat.eos_ids(),
    )
    .unwrap();
    let dialect = Dialect::new(DialectKind::Ernie55, ids).unwrap();
    let inner = StreamParser::new(ParserConfig {
        dialect,
        tools: vec![],
        starts_in_reasoning: false,
        reasoning_prefix: vec![],
        parallel_tool_calls: false,
        tools_enabled: false,
        call_id_prefix: "call".into(),
    });
    let mut parser = ResponseParser::Dialect(
        Box::new(inner),
        Detok {
            ids: chat.tokenizer.encode("hi", false).unwrap().get_ids().to_vec(),
            prefix: 0,
        },
        DialectKind::Qwen38,
    );
    let flushed = parser.finish(&chat, None, StopReason::EndTurn).unwrap();
    let mut tail_sink = OutputSink::new(true, false);
    let mut tail_out = Vec::new();
    tail_sink.write_events(flushed, &mut tail_out).unwrap();
    tail_sink.finish(&mut tail_out).unwrap();
    assert_eq!(tail_sink.content, "hi");

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(test)]
#[test]
fn multimodal_first_token_samples_when_active_and_uses_greedy_token_otherwise() {
    let out = TextOutput {
        token_id: 2,
        logits: vec![1.0, 2.5, 2.4, 2.6],
    };
    let spec = SamplingSpec {
        temperature: 0.8,
        top_p: 0.9,
        top_k: Some(3),
        seed: 77,
        ..SamplingSpec::default()
    };
    assert_eq!(
        sample_multimodal_first_token(&out, &spec, false, 19).unwrap(),
        2
    );
    let expected = reference_sample(&out.logits, &SampleParams::new(&spec, 19), None, None).unwrap();
    assert_eq!(
        sample_multimodal_first_token(&out, &spec, true, 19).unwrap(),
        expected
    );
}

#[cfg(test)]
#[test]
fn context_cache_max_gib_validation_and_watermarks() {
    let parse = |args: &[&str]| parse_args_with_env(args.iter().map(OsString::from), true, None);
    let Command::Run(space) = parse(&[
        "--prompt", "hi", "--context-cache", "/tmp/ctx", "--context-cache-max-gib", "4",
    ])
    .unwrap() else {
        panic!("expected Run");
    };
    assert_eq!(space.context_cache_max_gib, Some(4));
    let Command::Run(eq) = parse(&[
        "--prompt", "hi", "--context-cache=/tmp/ctx", "--context-cache-max-gib=1",
    ])
    .unwrap() else {
        panic!("expected Run");
    };
    assert_eq!(eq.context_cache_max_gib, Some(1));

    assert!(parse(&["--prompt", "hi", "--context-cache", "/tmp/ctx", "--context-cache-max-gib", "0"]).is_err());
    assert!(parse(&["--prompt", "hi", "--context-cache", "/tmp/ctx", "--context-cache-max-gib", "abc"]).is_err());
    assert!(parse(&["--prompt", "hi", "--context-cache", "/tmp/ctx", "--context-cache-max-gib", "17179869184"]).is_err());
    let missing_cache = match parse(&["--prompt", "hi", "--context-cache-max-gib", "4"]) {
        Ok(_) => panic!("expected error without --context-cache"),
        Err(err) => err.to_string(),
    };
    assert!(missing_cache.contains("--context-cache-max-gib requires --context-cache"), "{missing_cache}");
    assert!(HELP.contains("--context-cache-max-gib"));
    assert!(HELP.contains("VESPERFORGE_QUANT_CACHE_DIR"));

    let wm1 = context_cache_watermarks(1).unwrap();
    assert_eq!(wm1.high_bytes, 1u64 << 30);
    assert!(wm1.high_bytes >= 2 * vesperforge::context_store::segment::SEGMENT_BYTES);
    assert_eq!(wm1.low_bytes, ((u128::from(1u64 << 30) * 4) / 5) as u64);
    assert_eq!(wm1.keep_generations, 2);

    let wm10 = context_cache_watermarks(10).unwrap();
    assert_eq!(wm10.high_bytes, 10u64 << 30);
    assert_eq!(wm10.low_bytes, 8u64 << 30);
    assert_eq!(wm10.keep_generations, 2);
}

#[cfg(test)]
#[test]
fn context_cache_lock_conflict_falls_back_to_none_and_collect_runs() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("vf-cli-ctx-lock-{}-{nanos}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let held = vesperforge::context_store::ContextStore::open(&dir).unwrap();
    assert!(open_context_cache(&dir, true).unwrap().is_none());
    let collected = collect_context_cache(&held, 1, true).unwrap();
    assert_eq!(collected.before_bytes, 0);
    assert_eq!(collected.after_bytes, 0);
    drop(held);

    let reopened = open_context_cache(&dir, true).unwrap();
    assert!(reopened.is_some());
    if let Some(cache) = reopened.and_then(Arc::into_inner) {
        let store = cache.store().clone();
        cache.finish().unwrap();
        assert!(collect_context_cache(&store, 1, true).is_some());
    }

    let file_path = dir.join("not-a-directory");
    fs::write(&file_path, b"x").unwrap();
    assert!(open_context_cache(&file_path, true).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(test)]
#[test]
fn context_cache_reopen_collects_unhit_segments_and_preserves_leased_and_new_keys() {
    use vesperforge::context_store::{
        BlockKey, PayloadKind, RecordId,
        ring::{CaptureTicket, Enqueue},
    };

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("vf-cli-ctx-gc-{}-{nanos}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);

    let write_record = |cache: &SessionCache, id: RecordId, bytes: &[u8]| {
        let ticket = CaptureTicket::default();
        loop {
            match cache.ring().try_enqueue(id, bytes, &ticket) {
                Enqueue::Queued => break,
                Enqueue::SkippedBusy => std::thread::yield_now(),
                other => panic!("unexpected enqueue result: {other:?}"),
            }
        }
        assert!(matches!(
            ticket.status(),
            vesperforge::context_store::ring::CaptureStatus::Pending
                | vesperforge::context_store::ring::CaptureStatus::Durable
        ));
    };

    let record_for = |tag: u8| RecordId {
        key: BlockKey([tag; 32]),
        kind: PayloadKind::Anchor,
        end: u64::from(tag) * 256,
    };

    // Each reopen appends to a new 256 MiB sparse segment, so 5 opens produce 1.25 GiB (> 1 GiB).
    for tag in 1u8..=5 {
        let cache = SessionCache::open(&dir).unwrap();
        write_record(&cache, record_for(tag), &[tag; 128]);
        cache.finish().unwrap();
    }

    let cache = Arc::into_inner(open_context_cache(&dir, true).unwrap().unwrap()).unwrap();
    let store = cache.store().clone();
    // Touch one historical key via lease (generation 1) and drop the lease before collection.
    let touched = store.lease(record_for(1).key).expect("historical key 1 present");
    assert_eq!(touched.read().unwrap().as_ref(), &[1u8; 128]);
    drop(touched);

    // Append a new key in generation 1 so a sixth active segment exists for compaction.
    write_record(&cache, record_for(99), &[99u8; 128]);
    cache.finish().unwrap();

    let report = collect_context_cache(&store, 1, true).unwrap();
    let low_bytes = context_cache_watermarks(1).unwrap().low_bytes;
    assert!(report.segments_removed > 0, "expected segment eviction, got {report:?}");
    assert!(
        report.after_bytes <= low_bytes,
        "after_bytes {} exceeded low_bytes {low_bytes}",
        report.after_bytes
    );
    assert_eq!(
        store.lease(record_for(1).key).unwrap().read().unwrap().as_ref(),
        &[1u8; 128]
    );
    assert_eq!(
        store.lease(record_for(99).key).unwrap().read().unwrap().as_ref(),
        &[99u8; 128]
    );
    assert!(store.lease(record_for(2).key).is_none());

    drop(store);
    let _ = fs::remove_dir_all(&dir);
}

fn normalize_prompt_plan(
    mut plan: Plan,
    kind: precision::ModelKind,
    has_dflash2: bool,
    sampling_active: bool,
    explicit_bits: Plan,
    has_dflash_qmv: impl FnOnce() -> bool,
    has_sdpa: impl FnOnce() -> bool,
) -> Result<Plan, String> {
    if !has_dflash2 {
        plan = plan.without(Plan::C_QWEN_DFLASH_QMM);
        if sampling_active {
            plan = plan.for_sampled_decode();
        }
    } else if !plan.allows_single_dflash2(kind) {
        return Err(format!("--draft-model does not support precision plan {plan:?} for {kind:?}"));
    } else {
        return precision::admit_dflash2_nax_with_explicit(plan, explicit_bits, (1, sampling_active, false),
            has_dflash_qmv, has_sdpa);
    }
    Ok(plan)
}

fn apply_default_glm_sparse_nax(
    plan: Plan,
    mode: PrecisionMode,
    has_media: bool,
    has_dflash2: bool,
    default_glm_sparse_nax: bool,
) -> Plan {
    if mode != PrecisionMode::Exact && !has_media && !has_dflash2 && default_glm_sparse_nax {
        plan | Plan::C_GLM_SPARSE_NAX
    } else {
        plan
    }
}

fn prompt_mtp_for_plan(mtp: MtpMode, plan: Plan, kind: precision::ModelKind) -> MtpMode {
    if mtp != MtpMode::Off && !plan.for_decode_width(1).allows_mtp(kind) {
        MtpMode::Off
    } else {
        mtp
    }
}

#[cfg(test)]
#[test]
fn prompt_plan_strips_sampled_decode_and_gates_mtp_by_model() {
    use precision::ModelKind::*;
    let sdpa = Plan::C_VERIFY_NAX_SDPA;
    let combined = Plan::C_VERIFY_NAX_QMV | sdpa;
    let normalize = |plan, kind, draft, sampled| normalize_prompt_plan(plan, kind, draft, sampled, plan, || true, || true);
    assert_eq!(normalize(sdpa, Qwen27, false, true), Ok(Plan::EXACT));
    assert_eq!(normalize(combined, Qwen27, false, true), Ok(Plan::EXACT));
    assert_eq!(normalize(sdpa, Qwen27, false, false), Ok(sdpa));
    assert_eq!(normalize(Plan::C_QWEN_DFLASH_QMM, Qwen27, false, false), Ok(Plan::EXACT));
    assert_eq!(normalize(Plan::C_QWEN_DFLASH_QMM, Qwen27, true, false), Ok(Plan::C_QWEN_DFLASH_QMM));
    assert_eq!(normalize(sdpa, Qwen27, true, false), Ok(sdpa));
    assert_eq!(normalize(sdpa, Qwen27, true, true), Ok(Plan::EXACT));
    for plan in [Plan::C_VERIFY_NAX_QMV, combined] {
        assert_eq!(normalize(plan, Qwen27, true, false), Ok(plan));
        assert!(normalize(plan, Qwen27, true, true).is_err());
    }
    assert_eq!(normalize(Plan::C_VERIFY_NAX_QMV, FlashNext, true, false), Ok(Plan::C_VERIFY_NAX_QMV));
    assert_eq!(normalize(Plan::C_VERIFY_NAX_QMV, Qwen4Moe35B, true, false), Ok(Plan::C_VERIFY_NAX_QMV));
    assert!(normalize(Plan::C_VERIFY_NAX_QMV, FlashNext, true, true).is_err());
    assert!(normalize(Plan::C_VERIFY_NAX_QMV, Qwen4Moe35B, true, true).is_err());
    assert!(normalize(combined, FlashNext, true, false).is_err());
    assert!(normalize(combined, Qwen4Moe35B, true, false).is_err());
    if precision::candidate_plan_override() == Ok(None) {
        let resolved = precision::try_resolve_for_draft(PrecisionMode::Auto, Qwen27, 8192, 1, true).unwrap();
        assert_eq!(resolved, Plan::DFLASH2_NAX_VERIFY);
        assert_eq!(normalize_prompt_plan(resolved, Qwen27, true, false, Plan::EXACT, || true, || true), Ok(resolved));
        for mode in [PrecisionMode::Auto, PrecisionMode::Fast, PrecisionMode::Exact] {
            let base = precision::try_resolve_for_draft(mode, Glm53, 8192, 1, false).unwrap();
            assert_eq!(base, Plan::EXACT);
            assert_eq!(apply_default_glm_sparse_nax(base, mode, false, false, false), Plan::EXACT);
            let opted = apply_default_glm_sparse_nax(base, mode, false, false, true);
            let expected = if mode == PrecisionMode::Exact { Plan::EXACT } else { Plan::C_GLM_SPARSE_NAX };
            assert_eq!(opted, expected);
            assert_eq!(apply_default_glm_sparse_nax(base, mode, true, false, true), Plan::EXACT);
            assert_eq!(apply_default_glm_sparse_nax(base, mode, false, true, true), Plan::EXACT);
            assert_eq!(prompt_mtp_for_plan(MtpMode::Draft, opted, Glm53), MtpMode::Draft);
        }
    }
    // Unset candidate and candidate=0 resolve and admit identically through the real chain.
    for raw in [None, Some("0")] {
        let candidate = precision::parse_candidate_plan_override(raw).unwrap();
        let explicit_bits = candidate.unwrap_or(Plan::EXACT);
        let resolved = precision::resolve_with_candidate(PrecisionMode::Auto, Qwen27, 8192, 1, true, candidate);
        assert_eq!(
            normalize_prompt_plan(resolved, Qwen27, true, false, explicit_bits, || false, || true),
            Ok(sdpa)
        );
    }
    // Explicit C_QWEN_DFLASH_QMM resolves and admits standalone without incompatible auto NAX bits.
    {
        let candidate = precision::parse_candidate_plan_override(Some("0x80")).unwrap();
        let explicit_bits = candidate.unwrap_or(Plan::EXACT);
        let resolved = precision::resolve_with_candidate(PrecisionMode::Auto, Qwen27, 8192, 1, true, candidate);
        assert_eq!(
            normalize_prompt_plan(resolved, Qwen27, true, false, explicit_bits, || false, || false),
            Ok(Plan::C_QWEN_DFLASH_QMM)
        );
    }
    for (sampled, qmv_available, sdpa_available, expected) in [
        (false, true, true, combined), (false, false, true, sdpa),
        (false, true, false, Plan::EXACT), (true, true, true, Plan::EXACT),
    ] {
        assert_eq!(normalize_prompt_plan(combined, Qwen27, true, sampled, Plan::EXACT,
            || qmv_available, || sdpa_available), Ok(expected));
    }
    assert!(normalize_prompt_plan(combined, Qwen27, true, false, combined, || false, || true).is_err());

    assert_eq!(prompt_mtp_for_plan(MtpMode::Draft, sdpa, Qwen27), MtpMode::Draft);
    assert_eq!(prompt_mtp_for_plan(MtpMode::Draft, combined, Qwen27), MtpMode::Draft);
    assert_eq!(prompt_mtp_for_plan(MtpMode::Draft, sdpa, Qwen4Moe35B), MtpMode::Off);
    assert_eq!(prompt_mtp_for_plan(MtpMode::Draft, sdpa, FlashNext), MtpMode::Off);
    assert_eq!(prompt_mtp_for_plan(MtpMode::Draft, Plan::C_VERIFY_NAX_QMV, Qwen4Moe35B), MtpMode::Draft);
    assert_eq!(prompt_mtp_for_plan(MtpMode::Off, Plan::EXACT, Qwen27), MtpMode::Off);
}

#[cfg(test)]
#[test]
fn quant_cache_env_opt_in_and_cli_precedence() {
    let parse = |args: &[&str], env_val: Option<&str>| {
        parse_args_with_env(
            args.iter().map(OsString::from),
            true,
            env_val.map(OsString::from),
        )
    };
    let Command::Run(none_unset) = parse(&["--prompt", "hi"], None).unwrap() else {
        panic!("expected Run");
    };
    assert_eq!(none_unset.convert.cache, None);
    assert!(!none_unset.quant_cache_from_cli);

    let Command::Run(none_empty) = parse(&["--prompt", "hi"], Some("")).unwrap() else {
        panic!("expected Run");
    };
    assert_eq!(none_empty.convert.cache, None);
    assert!(!none_empty.quant_cache_from_cli);

    let Command::Run(from_env) = parse(&["--prompt", "hi"], Some("/tmp/env-qcache")).unwrap() else {
        panic!("expected Run");
    };
    assert_eq!(from_env.convert.cache.as_deref(), Some(Path::new("/tmp/env-qcache")));
    assert!(!from_env.quant_cache_from_cli);

    let Command::Run(cli_wins) = parse(
        &["--prompt", "hi", "--quant-cache", "/tmp/cli-qcache"],
        Some("/tmp/env-qcache"),
    )
    .unwrap() else {
        panic!("expected Run");
    };
    assert_eq!(cli_wins.convert.cache.as_deref(), Some(Path::new("/tmp/cli-qcache")));
    assert!(cli_wins.quant_cache_from_cli);

    let Command::Batch(batch_env) = parse(&["--requests", "-"], Some("/tmp/env-qcache")).unwrap() else {
        panic!("expected Batch");
    };
    assert_eq!(batch_env.convert.cache.as_deref(), Some(Path::new("/tmp/env-qcache")));
    assert!(!batch_env.quant_cache_from_cli);

    let Command::Batch(batch_cli) = parse(
        &["--requests", "-", "--quant-cache=/tmp/cli-qcache"],
        Some("/tmp/env-qcache"),
    )
    .unwrap() else {
        panic!("expected Batch");
    };
    assert_eq!(batch_cli.convert.cache.as_deref(), Some(Path::new("/tmp/cli-qcache")));
    assert!(batch_cli.quant_cache_from_cli);

    for checkpoint in [
        Checkpoint { bailing: true, ..Checkpoint::default() },
        Checkpoint { inkling2: true, ..Checkpoint::default() },
        Checkpoint { ernie55: true, ..Checkpoint::default() },
    ] {
        assert!(
            unused_convert_warnings(&from_env.convert, from_env.quant_cache_from_cli, false, &checkpoint)
                .is_empty(),
            "env quant cache must not warn for {checkpoint:?}"
        );
        assert!(
            unused_convert_warnings(&batch_env.convert, batch_env.quant_cache_from_cli, false, &checkpoint)
                .is_empty(),
            "batch env quant cache must not warn for {checkpoint:?}"
        );
        let cli_warnings =
            unused_convert_warnings(&cli_wins.convert, cli_wins.quant_cache_from_cli, false, &checkpoint);
        assert_eq!(cli_warnings.len(), 1);
        assert!(cli_warnings[0].contains("--quant-cache") && cli_warnings[0].contains("is ignored"));
    }
}

#[cfg(test)]
mod prompt_decoder_tests {
    use super::*;
    use vesperforge::text::MTP_VERIFY_ROWS;

    struct FakePromptSession {
        plan: Plan,
        mtp_ready: bool,
        can_verify_mtp_pair: bool,
        greedy_tokens: VecDeque<u32>,
        observed_outcomes: VecDeque<Result<(u32, bool), &'static str>>,
        mtp_verify_steps: VecDeque<MtpStep>,
        copy_error: Option<TextError>,
        dflash_steps: VecDeque<Result<(DFlash2Step, bool), &'static str>>,
        dflash_verify_steps: u64,
        dflash_qmv_calls: u64,
        dflash_attempts: Vec<(Plan, u32, usize)>,
        calls: Vec<&'static str>,
    }

    impl FakePromptSession {
        fn new(plan: Plan) -> Self {
            Self {
                plan,
                mtp_ready: false,
                can_verify_mtp_pair: false,
                greedy_tokens: VecDeque::new(),
                observed_outcomes: VecDeque::new(),
                mtp_verify_steps: VecDeque::new(),
                copy_error: None,
                dflash_steps: VecDeque::new(),
                dflash_verify_steps: 0,
                dflash_qmv_calls: 0,
                dflash_attempts: Vec::new(),
                calls: Vec::new(),
            }
        }
    }

    impl PromptSession for FakePromptSession {
        type Savepoint = u8;

        fn plan(&self) -> Plan {
            self.plan
        }

        fn decode_plan_for_width(&self, _width: usize) -> Plan {
            self.plan
        }

        fn set_plan(&mut self, plan: Plan) -> Result<(), TextError> {
            self.calls.push("set_plan");
            self.plan = plan;
            Ok(())
        }

        fn savepoint(&mut self) -> Result<u8, TextError> {
            self.calls.push("savepoint");
            Ok(1)
        }

        fn rollback(&mut self, _id: u8) -> Result<(), TextError> {
            self.calls.push("rollback");
            self.mtp_ready = false;
            self.can_verify_mtp_pair = false;
            Ok(())
        }

        fn commit(&mut self, _id: u8) -> Result<(), TextError> {
            self.calls.push("commit");
            Ok(())
        }

        fn decode_greedy(&mut self, _token: u32) -> Result<u32, TextError> {
            self.calls.push("decode_greedy");
            Ok(self.greedy_tokens.pop_front().expect("queued greedy token"))
        }

        fn decode_greedy_observed(
            &mut self,
            _token: u32,
            health: Option<&mut VfHealth>,
        ) -> Result<u32, TextError> {
            self.calls.push("decode_greedy_observed");
            match self.observed_outcomes.pop_front().expect("queued observed outcome") {
                Ok((token, finite)) => {
                    if let Some(health) = health {
                        health.finite = u8::from(finite);
                    }
                    Ok(token)
                }
                Err(message) => Err(TextError::from(message)),
            }
        }

        fn decode_sampled(
            &mut self,
            _token: u32,
            _spec: &SamplingSpec,
            _mask: Option<&[u32]>,
            _health: Option<&mut VfHealth>,
        ) -> Result<u32, TextError> {
            unreachable!("sampled decode not exercised")
        }

        fn mtp_ready(&self) -> bool {
            self.mtp_ready
        }

        fn can_verify_mtp_pair(&self) -> bool {
            self.can_verify_mtp_pair
        }

        fn mtp_draft(&mut self, _token: u32) -> Result<u32, TextError> {
            assert!(self.mtp_ready, "mtp_draft called while mtp_ready is false");
            self.calls.push("mtp_draft");
            Ok(42)
        }

        fn mtp_verify(&mut self, _token: u32, _draft: u32, _max_rows: usize) -> Result<MtpStep, TextError> {
            self.calls.push("mtp_verify");
            let step = self.mtp_verify_steps.pop_front().expect("queued mtp_verify step");
            if step.count == 0 {
                self.mtp_ready = false;
            }
            Ok(step)
        }

        fn copy_ready(&self) -> bool {
            self.copy_error.is_some()
        }

        fn copy_step(&mut self, _token: u32, _max_emit: usize) -> Result<DeepSeekCopyStep, TextError> {
            self.calls.push("copy_step");
            Err(self.copy_error.take().expect("queued copy error"))
        }

        fn dflash2_active(&self) -> bool {
            !self.dflash_steps.is_empty()
        }

        fn dflash2_verify_steps(&self) -> u64 {
            self.dflash_verify_steps
        }

        fn dflash2_qmv_calls(&self) -> u64 {
            self.dflash_qmv_calls
        }

        fn dflash2_verify_step(
            &mut self,
            token: u32,
            max_rows: usize,
            _spec: &SamplingSpec,
        ) -> Result<DFlash2Step, TextError> {
            self.calls.push("dflash2_verify");
            self.dflash_attempts.push((self.plan, token, max_rows));
            self.dflash_qmv_calls += u64::from(self.plan.contains(Plan::C_VERIFY_NAX_QMV) && max_rows == 8);
            let (step, verified) = self.dflash_steps
                .pop_front()
                .expect("queued DFlash2 step")
                .map_err(TextError::from)?;
            self.dflash_verify_steps += u64::from(verified);
            Ok(step)
        }
    }

    #[test]
    fn prompt_replays_rolled_back_lossy_copy_once() {
        for finite in [true, false] {
            let mut session = FakePromptSession::new(Plan::C_VERIFY_NAX_SDPA);
            session.copy_error = Some(TextError::copy_nonfinite(1, "non-finite text logits"));
            session.observed_outcomes.push_back(Ok((11, finite)));
            let mut decoder = Decoder::new(MtpMode::Off, false, SamplingSpec::default());
            let result = decoder.next(&mut session, 1, 4);
            if finite {
                assert_eq!(result.unwrap(), 11);
            } else {
                assert_eq!(result.unwrap_err().to_string(), "the lane produced non-finite logits after exact replay");
            }
            assert_eq!(session.plan, Plan::EXACT);
            assert_eq!(session.calls, ["copy_step", "set_plan", "decode_greedy_observed"]);
        }
    }

    #[test]
    fn prompt_reports_exact_and_unrecoverable_copy_errors_directly() {
        for (plan, error) in [
            (Plan::EXACT, TextError::copy_nonfinite(1, "non-finite text logits")),
            (Plan::C_VERIFY_NAX_SDPA, TextError::from("device lost")),
        ] {
            let message = error.to_string();
            let mut session = FakePromptSession::new(plan);
            session.copy_error = Some(error);
            let mut decoder = Decoder::new(MtpMode::Off, false, SamplingSpec::default());
            assert_eq!(decoder.next(&mut session, 1, 4).unwrap_err().to_string(), message);
            assert_eq!(session.plan, plan);
            assert_eq!(session.calls, ["copy_step"]);
        }
    }

    #[test]
    fn prompt_plan_replays_dflash_sdpa_step_after_nonfinite_readout() {
        for (error, remaining, count) in [
            ("non-finite MTP verification logits", 4, 2),
            ("non-finite text logits", 1, 1),
        ] {
            let mut session = FakePromptSession::new(Plan::C_VERIFY_NAX_SDPA);
            let mut decoder = Decoder::new(MtpMode::Off, true, SamplingSpec::default());
            let mut tokens = [0; vesperforge::text::DFLASH2_SINGLE_VERIFY_ROWS];
            tokens[..2].copy_from_slice(&[11, 12]);
            session.dflash_steps.push_back(Err(error));
            session.dflash_steps.push_back(Ok((
                DFlash2Step { tokens, count, next_armed: false, stopped: false, nonfinite: false },
                count > 1,
            )));
            assert_eq!(decoder.next(&mut session, 1, remaining).unwrap(), 11);
            if count == 2 {
                assert_eq!(decoder.next(&mut session, 11, remaining - 1).unwrap(), 12);
            }
            assert_eq!(session.plan, Plan::EXACT);
            assert_eq!(decoder.dflash2_verify_plan(), Plan::EXACT);
            assert_eq!(session.calls, ["dflash2_verify", "set_plan", "dflash2_verify"]);
        }
    }

    #[test]
    fn prompt_plan_retries_same_dflash_qmv_input_and_only_reports_commits() {
        use vesperforge::text::DFLASH2_SINGLE_VERIFY_ROWS;
        for plan in [Plan::C_VERIFY_NAX_QMV, Plan::DFLASH2_NAX_VERIFY] {
            for committed_before_error in [false, true] {
                let mut session = FakePromptSession::new(plan);
                let mut decoder = Decoder::new(MtpMode::Off, true, SamplingSpec::default());
                let mut tokens = [0; DFLASH2_SINGLE_VERIFY_ROWS];
                tokens[0] = 11;
                let step = || Ok((DFlash2Step { tokens, count: 1, next_armed: false,
                    stopped: false, nonfinite: false }, true));
                if committed_before_error {
                    session.dflash_steps.push_back(step());
                    assert_eq!(decoder.next(&mut session, 3, 8).unwrap(), 11);
                    assert_eq!(decoder.dflash2_verify_plan(), plan);
                }
                session.dflash_steps.extend([Err("non-finite MTP verification logits"), step()]);
                assert_eq!(decoder.next(&mut session, 5, 8).unwrap(), 11);
                assert!(session.dflash_attempts.ends_with(&[(plan, 5, 8), (Plan::EXACT, 5, 8)]));
                assert_eq!(session.plan(), Plan::EXACT);
                assert_eq!(decoder.dflash2_verify_plan(), if committed_before_error { plan } else { Plan::EXACT });
            }
        }
    }

    #[test]
    fn prompt_plan_reports_only_committed_dflash_verifications() {
        let sdpa = Plan::C_VERIFY_NAX_SDPA;
        let mut session = FakePromptSession::new(sdpa);
        let mut decoder = Decoder::new(MtpMode::Off, true, SamplingSpec::default());
        let mut tokens = [0; vesperforge::text::DFLASH2_SINGLE_VERIFY_ROWS];
        tokens[0] = 11;
        let step = || DFlash2Step { tokens, count: 1, next_armed: false, stopped: false, nonfinite: false };
        session.dflash_steps.extend([
            Ok((step(), false)),
            Ok((step(), true)),
            Err("non-finite MTP verification logits"),
            Ok((step(), true)),
        ]);

        assert_eq!(decoder.next(&mut session, 1, 4).unwrap(), 11);
        assert_eq!(decoder.dflash2_verify_plan(), Plan::EXACT);
        assert_eq!(decoder.next(&mut session, 11, 4).unwrap(), 11);
        assert_eq!(decoder.dflash2_verify_plan(), sdpa);
        assert_eq!(decoder.next(&mut session, 11, 4).unwrap(), 11);
        assert_eq!(session.plan, Plan::EXACT);
        assert_eq!(decoder.dflash2_verify_plan(), sdpa);
    }

    #[test]
    fn prompt_decoder_off_mode_handles_exact_lossy_and_rollback_replay() {
        let mut decoder = Decoder::new(MtpMode::Off, false, SamplingSpec::default());

        let mut exact = FakePromptSession::new(Plan::EXACT);
        exact.greedy_tokens.push_back(7);
        assert_eq!(decoder.next(&mut exact, 1, 4).unwrap(), 7);
        assert_eq!(exact.calls, ["decode_greedy"]);

        let mut finite_lossy = FakePromptSession::new(Plan::C_VERIFY_NAX_SDPA);
        finite_lossy.observed_outcomes.push_back(Ok((9, true)));
        assert_eq!(decoder.next(&mut finite_lossy, 1, 4).unwrap(), 9);
        assert_eq!(finite_lossy.plan, Plan::C_VERIFY_NAX_SDPA);
        assert_eq!(finite_lossy.calls, ["savepoint", "decode_greedy_observed", "commit"]);

        let mut replayed = FakePromptSession::new(Plan::C_VERIFY_NAX_SDPA);
        replayed.observed_outcomes.push_back(Ok((9, false)));
        replayed.observed_outcomes.push_back(Ok((11, true)));
        assert_eq!(decoder.next(&mut replayed, 1, 4).unwrap(), 11);
        assert_eq!(replayed.plan, Plan::EXACT);
        assert_eq!(
            replayed.calls,
            ["savepoint", "decode_greedy_observed", "rollback", "commit", "set_plan", "decode_greedy_observed"]
        );

        let mut replay_non_finite = FakePromptSession::new(Plan::C_VERIFY_NAX_SDPA);
        replay_non_finite.observed_outcomes.push_back(Ok((9, false)));
        replay_non_finite.observed_outcomes.push_back(Ok((11, false)));
        assert_eq!(
            decoder.next(&mut replay_non_finite, 1, 4).unwrap_err().to_string(),
            "the lane produced non-finite logits after exact replay"
        );
        assert_eq!(replay_non_finite.plan, Plan::EXACT);

        let mut decode_err = FakePromptSession::new(Plan::C_VERIFY_NAX_SDPA);
        decode_err.observed_outcomes.push_back(Err("device error"));
        assert_eq!(decoder.next(&mut decode_err, 1, 4).unwrap_err().to_string(), "device error");
        assert_eq!(decode_err.calls, ["savepoint", "decode_greedy_observed", "rollback", "commit"]);
    }

    #[test]
    fn prompt_decoder_draft_mode_replays_lossy_zero_count_and_errors_on_exact() {
        let zero_step = MtpStep { tokens: [0; MTP_VERIFY_ROWS], count: 0, draft: u32::MAX };

        let mut decoder = Decoder::new(MtpMode::Draft, false, SamplingSpec::default());
        let mut lossy = FakePromptSession::new(Plan::C_VERIFY_NAX_SDPA);
        lossy.mtp_ready = true;
        lossy.can_verify_mtp_pair = true;
        lossy.mtp_verify_steps.push_back(zero_step);
        lossy.observed_outcomes.push_back(Ok((13, true)));
        lossy.greedy_tokens.push_back(15);
        assert_eq!(decoder.next(&mut lossy, 1, 4).unwrap(), 13);
        assert!(!lossy.mtp_ready);
        assert!(lossy.can_verify_mtp_pair);
        assert_eq!(lossy.plan, Plan::EXACT);
        assert_eq!(decoder.draft, None);
        assert_eq!(lossy.calls, ["mtp_draft", "mtp_verify", "set_plan", "decode_greedy_observed"]);
        assert_eq!(decoder.next(&mut lossy, 13, 3).unwrap(), 15);
        assert_eq!(lossy.calls.last(), Some(&"decode_greedy"));

        let mut exact_decoder = Decoder::new(MtpMode::Draft, false, SamplingSpec::default());
        let mut exact = FakePromptSession::new(Plan::EXACT);
        exact.mtp_ready = true;
        exact.can_verify_mtp_pair = true;
        exact.mtp_verify_steps.push_back(zero_step);
        assert_eq!(
            exact_decoder.next(&mut exact, 1, 4).unwrap_err().to_string(),
            "non-finite MTP verification logits"
        );
        assert_eq!(exact.calls, ["mtp_draft", "mtp_verify"]);
    }

    #[test]
    fn prompt_decoder_probe_mode_disables_draft_after_lossy_rollback_and_continues_exact() {
        let mut decoder = Decoder::new(MtpMode::Probe, false, SamplingSpec::default());
        let mut session = FakePromptSession::new(Plan::C_VERIFY_NAX_SDPA);
        session.mtp_ready = true;
        session.observed_outcomes.push_back(Ok((5, false)));
        session.observed_outcomes.push_back(Ok((17, true)));
        session.greedy_tokens.push_back(19);

        assert_eq!(decoder.next(&mut session, 1, 4).unwrap(), 17);
        assert!(!session.mtp_ready);
        assert_eq!(session.plan, Plan::EXACT);
        assert_eq!(decoder.draft, None);
        assert_eq!(
            session.calls,
            [
                "mtp_draft",
                "savepoint",
                "decode_greedy_observed",
                "rollback",
                "commit",
                "set_plan",
                "decode_greedy_observed",
            ]
        );

        assert_eq!(decoder.next(&mut session, 17, 3).unwrap(), 19);
        assert_eq!(session.calls.last(), Some(&"decode_greedy"));
    }

    #[test]
    fn prompt_snapshot_fault_restart_handles_zero_restored_once_then_fails() {
        let mut restarted = false;

        assert!(!allow_snapshot_fault_restart(&mut restarted, false));
        assert!(!restarted);
        assert!(allow_snapshot_fault_restart(&mut restarted, true));
        assert!(restarted);
        assert!(!allow_snapshot_fault_restart(&mut restarted, true));
    }
}
