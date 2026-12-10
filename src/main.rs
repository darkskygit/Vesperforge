mod batch;
mod chat;
mod private_pipe;
mod glm_wired;

use std::collections::VecDeque;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use chat::{Chat, CliResult};
use serde_json::json;
use vesperforge::load_policy::{self, Checkpoint, EnvKnobs, Entry, LoadPolicyInput};
use vesperforge::precision::{self, Plan, PrecisionMode};
use vesperforge::quant_convert;
use vesperforge::sentinel::SentinelMode;
use vesperforge::session_cache::{CacheScope, SessionCache};
use vesperforge::text::{TextError, TextSession};
use vesperforge::vision::{self, Vision};

const DEFAULT_MODEL: &str = "models/Qwen3.8-Flash-Next-oQ4e-mtp";
const DEFAULT_MAX_TOKENS: usize = 128;
const HELP: &str = "Usage: vesperforge (--prompt TEXT | --prompt-file PATH) [OPTIONS]
       vesperforge --requests PATH [--streams 1|2|4] [OPTIONS]

Options:
  --prompt TEXT      User message
  --prompt-file PATH Read a UTF-8 user message from a file, or use - for stdin
  --system TEXT      System message
  --model PATH       Checkpoint directory or GGUF file (default: ~/models/Qwen3.8-Flash-Next-oQ4e-mtp)
  --image PATH       Attach an image (repeat to attach multiple images)
  --max-tokens N     Maximum generated tokens (default: until EOS in --prompt, 128 in --requests)
  --glm-sparse-nax    Enable GLM long indexed NAX prefill (default for GLM under --precision auto)
  --glm-wired-gib N  GLM-only process-local Metal wired limit in GiB (auto runs pick a
                     default budget that this host admits)
  --precision MODE   auto, exact or fast (default: auto; auto uses certified plans only)
  --sentinel MODE    Batch fallback sentinel: off, shadow or active (default: shadow)
  --thinking         Enable the checkpoint's reasoning mode
  --mtp              Enable MTP, NextN or DSpark (overrides VESPERFORGE_MTP=0; default on
                     for DeepSeek-V4.1, Inkling 2 and ERNIE 5.5, and in batch runs)
  --no-mtp           Disable MTP, NextN or DSpark across all model families
  --mtp-probe        Qwen3.8-27B, Flash-Next or GLM-5.3-Flash: plain greedy decode that
                     reports the MTP head's top-1 hit rate (or VESPERFORGE_MTP=probe)
  --draft-model PATH Load an external Apache-2.0/MIT DFlash2 draft model directory
                     (opt-in; unsupported with --image, --mtp, or --mtp-probe)
  --draft-quant T    DFlash2 weight layout: q4, q8 or bf16 (default: q4)
  --convert-target T Layout for Hugging Face FP8 and activation-order GPTQ weights that
                     convert while the model loads: auto, bf16, q8 or oq4 (default: auto,
                     the widest layout whose weights fit in half of the host memory)
  --quant-cache DIR  Keep converted Hugging Face or GGUF checkpoints in DIR and
                     load them from there next time
  --context-cache DIR Restore the longest cached prompt prefix from DIR and store this
                     prompt's prefix there (text prompts only)
  --json             Write one JSON result to stdout
  --dry-run          Render and tokenize the prompt without loading weights or images
  --requests PATH    Run text JSONL requests, or use - for stdin
  --stream           Emit JSONL semantic events for every batch request (or VESPERFORGE_BATCH_STREAM=1)
  --streams N        Active batch slots (1, 2 or 4, default: 2)
  -h, --help         Show help
  -V, --version      Show version
";

enum PromptInput {
    Text(String),
    File(PathBuf),
}

struct Options {
    model: Option<PathBuf>,
    prompt: PromptInput,
    system: Option<String>,
    images: Vec<PathBuf>,
    max_tokens: Option<usize>,
    glm_wired_gib: Option<u64>,
    glm_sparse_nax: bool,
    thinking: bool,
    json: bool,
    dry_run: bool,
    precision: PrecisionMode,
    mtp: MtpMode,
    mtp_override: Option<bool>,
    no_mtp: bool,
    draft_model: Option<PathBuf>,
    draft_quant: Option<vesperforge::dflash2::DraftQuant>,
    convert: quant_convert::Options,
    context_cache: Option<PathBuf>,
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

/// Supplies greedy tokens one at a time. With MTP the trunk commits one or more
/// tokens per step. Every token equals the plain one-token greedy decode.
struct Decoder {
    mode: MtpMode,
    dflash2: bool,
    queue: VecDeque<u32>,
    draft: Option<u32>,
    probe_drafts: u64,
    probe_hits: u64,
}

impl Decoder {
    fn new(mode: MtpMode, dflash2: bool) -> Self {
        Self {
            mode,
            dflash2,
            queue: VecDeque::new(),
            draft: None,
            probe_drafts: 0,
            probe_hits: 0,
        }
    }

    /// Return the token after `last`. `remaining` counts the tokens the caller
    /// can still emit, including the returned one.
    fn next(&mut self, session: &mut TextSession<'_>, last: u32, remaining: usize)
        -> Result<u32, TextError> {
        if let Some(token) = self.queue.pop_front() {
            return Ok(token);
        }
        if self.dflash2 && remaining >= 2 && session.dflash2_active() {
            let step = session.dflash2_verify_step(last, remaining)?;
            self.queue.extend(&step.committed()[1..]);
            return Ok(step.tokens[0]);
        }
        match self.mode {
            MtpMode::Draft if remaining >= 2 && session.can_verify_mtp_pair() => {
                let draft = match self.draft.take() {
                    Some(draft) => draft,
                    None => session.mtp_draft(last)?,
                };
                let step = session.mtp_verify(last, draft, remaining)?;
                self.draft = step.proposal();
                self.queue.extend(&step.committed()[1..]);
                Ok(step.tokens[0])
            }
            MtpMode::Probe => {
                let draft = match self.draft.take() {
                    Some(draft) => draft,
                    None => session.mtp_draft(last)?,
                };
                let next = session.decode_greedy(last)?;
                self.probe_drafts += 1;
                self.probe_hits += u64::from(draft == next);
                if remaining >= 2 {
                    self.draft = Some(session.mtp_draft(next)?);
                }
                Ok(next)
            }
            MtpMode::Off if remaining >= 2 && session.copy_ready() => {
                let step = session.copy_step(last, remaining)?;
                self.queue.extend(&step.committed()[1..]);
                Ok(step.tokens[0])
            }
            _ => {
                self.draft = None;
                session.decode_greedy(last)
            }
        }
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

fn parse_args(args: impl IntoIterator<Item = OsString>) -> CliResult<Command> {
    let mut model = None;
    let mut prompt = None;
    let mut prompt_file = None;
    let mut system = None;
    let mut images = Vec::new();
    let mut max_tokens = None;
    let mut glm_wired_gib = None;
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
    let mut draft_model = None;
    let mut draft_quant = None;
    let mut convert = quant_convert::Options::default();
    let mut context_cache = None;
    let mut args = args.into_iter();

    while let Some(flag) = args.next() {
        let flag = flag.to_str().ok_or("Expected a UTF-8 option name")?;
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        let mut text = || {
            value()?
                .into_string()
                .map_err(|_| format!("{flag} requires UTF-8 text"))
        };
        match flag {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--prompt" => prompt = Some(text()?),
            "--prompt-file" => prompt_file = Some(PathBuf::from(value()?)),
            "--system" => system = Some(text()?),
            "--image" => images.push(PathBuf::from(value()?)),
            "--max-tokens" => {
            max_tokens = Some(
                text()?
                    .parse::<usize>()
                    .ok()
                    .filter(|&count| count > 0)
                    .ok_or("--max-tokens requires a positive integer")?,
            );
            }
            "--requests" => requests = Some(PathBuf::from(value()?)),
            "--stream" => stream = true,
            "--streams" => {
                streams = Some(text()?.parse::<usize>().ok()
                    .filter(|n| matches!(*n, 1 | 2 | 4))
                    .ok_or("--streams must be 1, 2 or 4")?);
            }
            "--glm-sparse-nax" => glm_sparse_nax = true,
            "--glm-wired-gib" => {
                glm_wired_gib = Some(
                    text()?.parse::<u64>().ok()
                        .filter(|&size| size > 0 && size.checked_mul(1 << 30).is_some())
                        .ok_or("--glm-wired-gib requires a positive integer number of GiB")?,
                );
            }
            "--precision" => precision = text()?.parse::<PrecisionMode>()?,
            "--sentinel" => sentinel = Some(text()?.parse::<SentinelMode>()?),
            "--mtp" => mtp = Some(MtpMode::Draft),
            "--no-mtp" => mtp = Some(MtpMode::Off),
            "--mtp-probe" => mtp = Some(MtpMode::Probe),
            "--draft-model" => draft_model = Some(PathBuf::from(value()?)),
            "--draft-quant" => draft_quant = Some(text()?.parse::<vesperforge::dflash2::DraftQuant>()?),
            "--convert-target" => convert.target = text()?.parse()?,
            "--quant-cache" => convert.cache = Some(PathBuf::from(value()?)),
            "--thinking" => thinking = true,
            "--context-cache" => context_cache = Some(PathBuf::from(value()?)),
            "--json" => json = true,
            "--dry-run" => dry_run = true,
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            _ => return Err(format!("Unknown option {flag}. See --help.").into()),
        }
    }

    if draft_quant.is_some() && draft_model.is_none() {
        return Err("--draft-quant requires --draft-model".into());
    }
    if draft_model.is_some() && matches!(mtp, Some(MtpMode::Draft | MtpMode::Probe)) {
        return Err("--draft-model cannot be combined with --mtp or --mtp-probe".into());
    }

    if let Some(requests) = requests {
        if mtp == Some(MtpMode::Probe) {
            return Err("--mtp-probe applies to a single --prompt run".into());
        }
        if json {
            return Err("--requests already emits JSONL and cannot be combined with --json".into());
        }
        if prompt.is_some() || prompt_file.is_some() || system.is_some() || !images.is_empty()
            || thinking || dry_run || context_cache.is_some()
        {
            return Err("Batch mode accepts text prompt settings in the JSONL requests".into());
        }
        return Ok(Command::Batch(batch::Options {
            model,
            requests,
            streams: streams.unwrap_or(2),
            max_tokens: max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            glm_wired_gib,
            glm_sparse_nax,
            mtp: draft_model.is_none() && mtp == Some(MtpMode::Draft),
            no_mtp: mtp == Some(MtpMode::Off) || draft_model.is_some(),
            draft_model,
            draft_quant,
            stream,
            precision,
            sentinel: sentinel.unwrap_or_default(),
            convert,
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
        (None, None) => return Err("Pass a user message with --prompt or --prompt-file".into()),
    };
    Ok(Command::Run(Options {
        model,
        prompt,
        system,
        images,
        max_tokens,
        glm_wired_gib,
        glm_sparse_nax,
        thinking,
        json,
        dry_run,
        precision,
        mtp,
        mtp_override,
        no_mtp,
        draft_model,
        draft_quant,
        convert,
        context_cache,
    }))
}

fn model_path(model: Option<PathBuf>) -> CliResult<PathBuf> {
    match model {
        Some(path) => Ok(path),
        None => env::var_os("HOME")
            .map(|home| PathBuf::from(home).join(DEFAULT_MODEL))
            .ok_or_else(|| "Set HOME or pass --model".into()),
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

fn run(options: Options, output: &mut impl Write) -> CliResult<()> {
    precision::candidate_plan_override()?;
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
    let gguf = vesperforge::gguf::is_gguf(&model_path)
        .then(|| vesperforge::gguf::Checkpoint::open(&model_path)).transpose()?;
    if gguf.is_some() && !options.images.is_empty() {
        return Err("GGUF text checkpoints do not accept --image".into());
    }

    let checkpoint = gguf.as_ref().map_or_else(|| Checkpoint::probe(&model_path), Checkpoint::from_gguf);
    let wired = options.glm_wired_gib.filter(|_| !checkpoint.inkling2 && !checkpoint.ernie55)
        .map(|gib| glm_wired::Budget::for_checkpoint(gib, &model_path))
        .transpose()?;
    let chat = match &gguf {
        Some(checkpoint) => Chat::from_gguf(&model_path, checkpoint)?,
        None => Chat::load(&model_path)?,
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
            if let Some(budget) = &wired {
                result["glm_wired_requested_bytes"] = json!(budget.requested_bytes());
            }
            writeln!(output, "{result}")?;
        } else {
            output.write_all(prompt.as_bytes())?;
        }
        return Ok(());
    }

    // Under `auto`, GLM defaults to long indexed NAX prefill, a host-admitted wired budget and
    // a 2 GiB MLX cache; explicit flags and `--precision exact|fast` keep their meaning.
    if (checkpoint.bailing || checkpoint.inkling2 || checkpoint.ernie55) && options.context_cache.is_some() {
        return Err("This checkpoint does not support disk snapshots".into());
    }
    if (checkpoint.inkling2 || checkpoint.ernie55 || checkpoint.deepseek41) && options.mtp == MtpMode::Probe {
        return Err("DSpark does not support --mtp-probe".into());
    }
    let draft_setup = if let Some(draft_dir) = &options.draft_model {
        if options.precision == PrecisionMode::Fast {
            return Err("--draft-model requires lossless exact or auto precision".into());
        }
        let manifest = vesperforge::dflash2::load_and_validate_manifest(draft_dir, true)?;
        let (_, target_spec) = vesperforge::text::TextModel::probe_dflash2_target(&model_path)?;
        vesperforge::dflash2::check_target_compatibility(&manifest.config, &target_spec)?;
        let quant = options.draft_quant.unwrap_or(vesperforge::dflash2::DraftQuant::Q4);
        Some((manifest, quant, target_spec))
    } else {
        None
    };
    let policy = load_policy::resolve(
        &LoadPolicyInput {
            entry: Entry::Prompt,
            precision: options.precision,
            mtp: options.mtp_override == Some(true),
            no_mtp: options.mtp_override == Some(false),
            glm_sparse_nax: options.glm_sparse_nax,
            comparison: false,
        },
        &checkpoint,
        &EnvKnobs::from_env(),
    );
    let wired = match wired {
        Some(budget) => Some(budget),
        None if !policy.wired_candidates_gib.is_empty() => {
            glm_wired::Budget::default_for_indexed_checkpoint(&model_path, policy.wired_candidates_gib)?
        }
        None => None,
    };
    let wired = wired.map(glm_wired::Budget::enter).transpose()?;
    if checkpoint.deepseek41 {
        load_policy::configure_deepseek41_wired_with_mtp(&model_path, 1, options.mtp_override)?;
    }
    if let Some(bytes) = policy.cache_limit_bytes {
        load_policy::exchange_cache_limit(bytes)?;
    }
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
    let mut model = load_policy::with_cli_mtp_override(options.mtp_override, || -> CliResult<_> {
        let model = if let Some(checkpoint) = &gguf {
            let sparse_nax = matches!(policy.load, load_policy::ModelLoad::GlmSparseNax { .. });
            vesperforge::text::TextModel::load_gguf_prompt_with_options(
                &model_path,
                checkpoint,
                &options.convert,
                sparse_nax,
                gguf_prompt_loads_mtp(policy.load),
            )?
        } else if checkpoint.ernie55 {
            let requested = options.max_tokens.map_or(
                Ok(prompt_tokens.saturating_add(1)), |limit| context_len(prompt_tokens, limit),
            )?;
            vesperforge::text::TextModel::load_ernie55_for_context(
                &model_path, 1, !options.no_mtp && matches!(policy.load, load_policy::ModelLoad::Mtp),
                requested, options.glm_wired_gib.map(|gib| gib << 30),
            )?
        } else if checkpoint.inkling2 {
            let requested = options.max_tokens.map_or(
                Ok(prompt_tokens.saturating_add(1)),
                |limit| context_len(prompt_tokens, limit),
            )?;
            vesperforge::text::TextModel::load_inkling2_for_context(
                &model_path, 1, matches!(policy.load, load_policy::ModelLoad::Mtp),
                requested, options.glm_wired_gib.map(|gib| gib << 30),
            )?
        } else if checkpoint.bailing {
            let requested = options.max_tokens.map_or(Ok(prompt_tokens.saturating_add(1)), |limit| context_len(prompt_tokens, limit))?;
            vesperforge::text::TextModel::load_bailing_for_context(
                &model_path, 1, matches!(policy.load, load_policy::ModelLoad::Mtp),
                requested, None,
            )?
        } else {
            policy.load.load_single_with_options(&model_path, &options.convert)?
        };
        Ok(model)
    })?;
    if let Some(routes) = model.flash_moe_routes()? {
        eprintln!("Flash MoE {routes}");
    }
    let loaded_dflash2 = draft_setup
        .map(|(manifest, quant, target_spec)| model.load_dflash2(manifest, quant, &target_spec))
        .transpose()?;
    let mtp = if checkpoint.inkling2
        || checkpoint.ernie55
        || checkpoint.deepseek41
        || (checkpoint.bailing && !matches!(policy.load, load_policy::ModelLoad::Mtp))
    {
        MtpMode::Off
    } else {
        options.mtp
    };
    let (mut session, max_tokens, plan_context) = match options.max_tokens {
        Some(limit) => {
            let context_len = context_len(prompt_tokens, limit)?;
            (model.session(context_len)?, limit, context_len)
        }
        None => {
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
    let plan = if loaded_dflash2.is_some() {
        Plan::EXACT
    } else {
        precision::try_resolve(options.precision, model.kind(), plan_context, 1)?
    };
    session.set_plan(plan)?;
    session.set_stop_ids(&chat.eos_ids());
    if mtp != MtpMode::Off {
        session.enable_mtp()?;
    }
    if loaded_dflash2.is_some() {
        session.enable_dflash2()?;
    }
    let mut decoder = Decoder::new(mtp, loaded_dflash2.is_some());
    let cache = options.context_cache.as_deref().map(SessionCache::open).transpose()
        .map_err(|error| format!("Open the context cache: {error}"))?
        .map(Arc::new);
    let weights = if multimodal.is_none() && cache.is_some() {
        Some(model.fingerprint_source_weights(options.convert.cache.as_deref())?)
    } else {
        None
    };

    let start = Instant::now();
    let mut cached_tokens = 0;
    let mut next_token = match (multimodal, &cache) {
        (Some(prompt), _) => session.prefill_with_vision(&prompt.token_ids, &prompt.spans)?.token_id,
        (None, Some(cache)) => {
            let (token, restored) = cached_prefill(&mut session, cache, weights.expect("weights fingerprint"), &token_ids)?;
            cached_tokens = restored;
            token
        }
        (None, None) => session.prefill(&token_ids)?.token_id,
    };
    let prefill_seconds = start.elapsed().as_secs_f64();
    if loaded_dflash2.is_some()
        && session.dflash2_active()
        && max_tokens > 2
        && !chat.is_eos(next_token)
    {
        session.dflash2_propose(next_token)?;
    }

    let start = Instant::now();
    let mut generated = Vec::new();
    let mut stop_reason = "length";
    let mut stream = chat.tokenizer.decode_stream(true);
    let mut parser = if checkpoint.inkling2 || checkpoint.ernie55 {
        use vesperforge::dialect::{ControlIds, Dialect, DialectKind};
        use vesperforge::stream_parser::{ParserConfig, StreamParser};
        let kind = if checkpoint.ernie55 { DialectKind::Ernie55 } else { DialectKind::Inkling2 };
        let ids = ControlIds::resolve(kind, |token| chat.tokenizer.token_to_id(token), chat.eos_ids())?;
        let starts_in_reasoning = checkpoint.ernie55 && options.thinking;
        let reasoning_prefix = if starts_in_reasoning { vec![ids.think_open] } else { vec![] };
        Some(StreamParser::new(ParserConfig {
            dialect: Dialect::new(kind, ids)?, tools: vec![], starts_in_reasoning,
            reasoning_prefix, parallel_tool_calls: false, tools_enabled: false,
            call_id_prefix: "call".into(),
        }))
    } else {
        None
    };
    let mut streamed = String::new();
    let mut pending_stop = String::new();
    let literal_stops = if checkpoint.bailing {
        vesperforge::dialect::DialectKind::Bailing.literal_stop_strings()
    } else {
        &[]
    };
    let literal_stop_ids: Vec<_> = literal_stops.iter()
        .filter_map(|marker| chat.tokenizer.token_to_id(marker)).collect();

    for index in 0..max_tokens {
        vesperforge::signal::check()?;
        if chat.is_eos(next_token) || literal_stop_ids.contains(&next_token) {
            stop_reason = "eos";
            break;
        }
        generated.push(next_token);
        if let Some(parser) = &mut parser {
            parser.push(next_token, &chat.tokenizer.raw_token_bytes(next_token).unwrap_or_default());
            for event in parser.take_events() {
                if !options.json && let vesperforge::protocol::SemanticEvent::OutputTextDelta { text, .. } = event {
                    output.write_all(text.as_bytes())?;
                    output.flush()?;
                    streamed.push_str(&text);
                }
            }
        } else if (!options.json || !literal_stops.is_empty()) && let Some(text) = stream.step(next_token)? {
            pending_stop.push_str(&text);
            let (safe, stopped) = literal_stop_boundary(&pending_stop, literal_stops);
            if !options.json && safe > 0 {
                let visible = &pending_stop[..safe];
                output.write_all(visible.as_bytes())?;
                output.flush()?;
                streamed.push_str(visible);
            }
            pending_stop.drain(..safe);
            if stopped {
                stop_reason = "eos";
                break;
            }
        }
        if index + 1 < max_tokens {
            next_token = decoder.next(&mut session, next_token, max_tokens - index - 1)?;
        }
    }

    let parsed = parser.as_mut().map(|parser| {
        let (stop, reason) = if stop_reason == "eos" {
            (Some(next_token), vesperforge::protocol::StopReason::EndTurn)
        } else {
            (None, vesperforge::protocol::StopReason::MaxOutputTokens)
        };
        parser.finish(stop, reason)
    });
    let mut text = match &parsed {
        Some(parsed) => parsed.content.clone(),
        None => chat.tokenizer.decode(&generated, true)?,
    };
    let dspark = session.dspark_stats();
    let dflash2_receipt = loaded_dflash2.as_ref().map(|loaded| {
        let stats = session.dflash2_stats();
        vesperforge::dflash2::ExternalDraftReceipt::from_run(
            &loaded.manifest,
            loaded.quant,
            loaded.resident_bytes,
            stats.verify_steps,
            stats.draft_tokens,
            stats.accepted,
            stats.committed,
            stats.sentinel_disabled_steps,
            &generated,
        )
    });
    let (end, stopped) = literal_stop_boundary(&text, literal_stops);
    if stopped {
        stop_reason = "eos";
        text.truncate(end);
    }
    let generation_seconds = start.elapsed().as_secs_f64();
    let generated_tokens = generated.len();
    let wired_receipt = wired.map(glm_wired::Scope::finish).transpose()?;
    if let Some(cache) = cache.and_then(Arc::into_inner) {
        cache.finish().map_err(|error| format!("Write the context cache: {error}"))?;
    }
    if options.json {
        let mut result = json!({
            "text": text,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "generated_tokens": generated_tokens,
            "stop_reason": stop_reason,
            "prefill_seconds": prefill_seconds,
            "generation_seconds": generation_seconds,
        });
        if let Some(receipt) = wired_receipt {
            result["glm_wired"] = json!(receipt);
        }
        if let Some(parsed) = &parsed && !parsed.reasoning.is_empty() {
            result["reasoning"] = json!(parsed.reasoning);
        }
        if mtp != MtpMode::Off {
            result["mtp"] = decoder.report(&session);
        }
        if dspark.dspark_loaded {
            result["dspark"] = json!(dspark);
        }
        if let Some(receipt) = &dflash2_receipt {
            result["external_draft"] = json!(receipt);
        }
        writeln!(output, "{result}")?;
    } else {
        let remainder = text
            .strip_prefix(&streamed)
            .ok_or("Streamed tokens differ from the decoded response")?;
        output.write_all(remainder.as_bytes())?;
        if !text.is_empty() && !text.ends_with('\n') {
            writeln!(output)?;
        }
        eprintln!(
            "{prompt_tokens} prompt tokens ({cached_tokens} cached), {generated_tokens} generated tokens ({stop_reason}), prefill {prefill_seconds:.3}s, generation {generation_seconds:.3}s"
        );
        if mtp != MtpMode::Off {
            eprintln!("mtp {}", decoder.report(&session));
        }
        if dspark.dspark_loaded {
            eprintln!("dspark {}", json!(dspark));
        }
        if let Some(receipt) = &dflash2_receipt {
            eprintln!("dflash2 {}", json!(receipt));
        }
    }

    Ok(())
}

/// Restore the deepest cached prefix of `tokens`, prefill the rest one chunk at a time and
/// store a snapshot at the start of the last chunk. Return the greedy seed token and the
/// number of restored tokens.
fn cached_prefill(
    session: &mut TextSession<'_>,
    cache: &Arc<SessionCache>,
    weights: [u8; 32],
    tokens: &[u32],
) -> CliResult<(u32, usize)> {
    let domain = session.model().session_cache_domain(weights, session);
    let scope = CacheScope::durable(cache.clone());
    let boundaries = session.prefill_boundaries(tokens.len());
    let mut restored = 0;
    session.model().verify_streaming_weights()?;
    if let Some(snapshot) = scope.find(&domain, tokens, &boundaries) {
        snapshot.start(session, tokens.to_vec())?;
        restored = snapshot.end;
    } else {
        session.start_text_prefill(tokens.to_vec())?;
    }
    loop {
        vesperforge::signal::check()?;
        if session.snapshot_boundary().is_some() {
            scope.capture(&domain, session, tokens)?;
        }
        if let Some((token, _)) = session.prefill_step_greedy_with_margin()? {
            return Ok((token, restored));
        }
    }
}

fn main() -> ExitCode {
    vesperforge::signal::install();
    let result = parse_args(env::args_os().skip(1)).and_then(|command| {
        let mut output = io::stdout().lock();
        match command {
            Command::Run(options) => run(options, &mut output)?,
            Command::Batch(options) => batch::run(options, &mut output)?,
            Command::Help => output.write_all(HELP.as_bytes())?,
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
        assert!(parse(&["--requests", "-", "--streams", "3"]).is_err());
        assert!(parse(&["--prompt", "hello", "--streams", "2"]).is_err());
        assert!(parse(&["--requests", "-", "--image", "photo.png"]).is_err());
        let Command::Batch(glm) = parse(&[
            "--requests", "-", "--streams", "2", "--glm-wired-gib", "184", "--glm-sparse-nax",
        ]).unwrap() else {
            panic!("expected GLM batch options");
        };
        assert_eq!(glm.glm_wired_gib, Some(184));
        assert!(glm.glm_sparse_nax);
        assert!(!options.glm_sparse_nax);
        assert!(parse(&["--requests", "-", "--glm-wired-gib", "0"]).is_err());
        assert_eq!(options.precision, PrecisionMode::Auto);
        let Command::Batch(exact) = parse(&["--requests", "-", "--precision", "exact"]).unwrap() else {
            panic!("expected batch mode");
        };
        assert_eq!(exact.precision, PrecisionMode::Exact);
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
    fn glm_sparse_nax_requires_explicit_opt_in() {
        let Command::Run(default) = parse(&["--prompt", "hello"]).unwrap() else {
            panic!("expected single chat");
        };
        let Command::Run(nax) = parse(&["--prompt", "hello", "--glm-sparse-nax"]).unwrap() else {
            panic!("expected single chat");
        };
        assert!(!default.glm_sparse_nax);
        assert!(nax.glm_sparse_nax);
        assert_eq!(default.max_tokens, None);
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
            "--prompt", "hello", "--glm-wired-gib", "192", "--glm-sparse-nax", "--mtp",
        ]).unwrap() else {
            panic!("expected GLM single chat with MTP");
        };
        assert_eq!(glm_mtp.mtp, MtpMode::Draft);
        assert!(glm_mtp.glm_sparse_nax);
        assert_eq!(glm_mtp.glm_wired_gib, Some(192));
        let Command::Batch(glm_batch_mtp) = parse(&[
            "--requests", "-", "--streams", "4", "--glm-wired-gib", "192",
            "--glm-sparse-nax", "--mtp",
        ]).unwrap() else {
            panic!("expected GLM batch with MTP");
        };
        assert!(glm_batch_mtp.mtp);
        assert!(glm_batch_mtp.glm_sparse_nax);
        assert_eq!(glm_batch_mtp.glm_wired_gib, Some(192));
        assert_eq!(MtpMode::from_env(None).unwrap(), MtpMode::Off);
        assert_eq!(MtpMode::from_env(Some("0".into())).unwrap(), MtpMode::Off);
        assert_eq!(MtpMode::from_env(Some("1".into())).unwrap(), MtpMode::Draft);
        assert_eq!(MtpMode::from_env(Some("probe".into())).unwrap(), MtpMode::Probe);
        assert!(MtpMode::from_env(Some("yes".into())).is_err());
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
            &tokens,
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
}
