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
use std::time::Instant;

use chat::{Chat, CliResult};
use serde_json::json;
use vesperforge::load_policy::{self, Checkpoint, EnvKnobs, Entry, LoadPolicyInput};
use vesperforge::precision::{self, PrecisionMode};
use vesperforge::sentinel::SentinelMode;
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
  --model PATH       Checkpoint directory (default: ~/models/Qwen3.8-Flash-Next-oQ4e-mtp)
  --image PATH       Attach an image (repeat to attach multiple images)
  --max-tokens N     Maximum generated tokens (default: until EOS in --prompt, 128 in --requests)
  --glm-sparse-nax    Enable GLM long indexed NAX prefill (default for GLM under --precision auto)
  --glm-wired-gib N  GLM-only process-local Metal wired limit in GiB (auto runs pick a
                     default budget that this host admits)
  --precision MODE   auto, exact or fast (default: auto; auto uses certified plans only)
  --sentinel MODE    Batch fallback sentinel: off, shadow or active (default: shadow)
  --thinking         Enable the checkpoint's reasoning mode
  --mtp              Qwen3.8-27B, Flash-Next or GLM-5.3-Flash: draft and verify two tokens
                     per trunk step in prompt and exact-plan batch runs (prompt env:
                     VESPERFORGE_MTP=1). Flash batch runs enable it for --streams 1 unless
                     VESPERFORGE_FLASH_MTP=0 (VESPERFORGE_FLASH_MTP=1 also enables it for
                     more streams; VESPERFORGE_GLM_MTP=1 enables GLM NextN in batch runs)
  --mtp-probe        Qwen3.8-27B, Flash-Next or GLM-5.3-Flash: plain greedy decode that
                     reports the MTP head's top-1 hit rate (or VESPERFORGE_MTP=probe)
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

/// Supplies greedy tokens one at a time. With MTP the trunk commits one or two
/// tokens per step. Every token equals the plain one-token greedy decode.
struct Decoder {
    mode: MtpMode,
    queue: VecDeque<u32>,
    draft: Option<u32>,
    probe_drafts: u64,
    probe_hits: u64,
}

impl Decoder {
    fn new(mode: MtpMode) -> Self {
        Self { mode, queue: VecDeque::new(), draft: None, probe_drafts: 0, probe_hits: 0 }
    }

    /// Return the token after `last`. `remaining` counts the tokens the caller
    /// can still emit, including the returned one.
    fn next(&mut self, session: &mut TextSession<'_>, last: u32, remaining: usize)
        -> Result<u32, TextError> {
        if let Some(token) = self.queue.pop_front() {
            return Ok(token);
        }
        match self.mode {
            MtpMode::Draft if remaining >= 2 && session.can_verify_mtp_pair() => {
                let draft = match self.draft.take() {
                    Some(draft) => draft,
                    None => session.mtp_draft(last)?,
                };
                let step = session.mtp_verify(last, draft)?;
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
            "--mtp-probe" => mtp = Some(MtpMode::Probe),
            "--thinking" => thinking = true,
            "--json" => json = true,
            "--dry-run" => dry_run = true,
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            _ => return Err(format!("Unknown option {flag}. See --help.").into()),
        }
    }

    if let Some(requests) = requests {
        if mtp == Some(MtpMode::Probe) {
            return Err("--mtp-probe applies to a single --prompt run".into());
        }
        if prompt.is_some() || prompt_file.is_some() || system.is_some() || !images.is_empty()
            || thinking || dry_run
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
            mtp: mtp == Some(MtpMode::Draft),
            stream,
            precision,
            sentinel: sentinel.unwrap_or_default(),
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
    let mtp = match mtp {
        Some(mode) => mode,
        None => MtpMode::from_env(env::var_os("VESPERFORGE_MTP"))?,
    };
    if mtp != MtpMode::Off && !images.is_empty() {
        return Err("--mtp requires a text-only prompt".into());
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

fn context_len(prompt_tokens: usize, max_tokens: usize) -> CliResult<usize> {
    prompt_tokens
        .checked_add(max_tokens)
        .ok_or_else(|| "Prompt length plus --max-tokens exceeds the supported size".into())
}

fn run(options: Options, output: &mut impl Write) -> CliResult<()> {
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

    let wired = options.glm_wired_gib
        .map(|gib| glm_wired::Budget::for_checkpoint(gib, &model_path))
        .transpose()?;
    let chat = Chat::load(&model_path)?;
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
    let policy = load_policy::resolve(
        &LoadPolicyInput {
            entry: Entry::Prompt,
            precision: options.precision,
            mtp: options.mtp != MtpMode::Off,
            glm_sparse_nax: options.glm_sparse_nax,
            comparison: false,
        },
        &Checkpoint::probe(&model_path),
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
    let model = policy.load.load_single(&model_path)?;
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
    session.set_plan(precision::resolve(options.precision, model.kind(), plan_context, 1))?;
    if options.mtp != MtpMode::Off {
        session.enable_mtp()?;
    }
    let mut decoder = Decoder::new(options.mtp);

    let start = Instant::now();
    let mut next_token = match multimodal {
        Some(prompt) => session.prefill_with_vision(&prompt.token_ids, &prompt.spans)?,
        None => session.prefill(&token_ids)?,
    }
    .token_id;
    let prefill_seconds = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let mut generated = Vec::new();
    let mut stop_reason = "length";
    let mut stream = chat.tokenizer.decode_stream(true);
    let mut streamed = String::new();

    for index in 0..max_tokens {
        if chat.is_eos(next_token) {
            stop_reason = "eos";
            break;
        }
        generated.push(next_token);
        if !options.json
            && let Some(text) = stream.step(next_token)?
        {
            output.write_all(text.as_bytes())?;
            output.flush()?;
            streamed.push_str(&text);
        }
        if index + 1 < max_tokens {
            next_token = decoder.next(&mut session, next_token, max_tokens - index - 1)?;
        }
    }

    let text = chat.tokenizer.decode(&generated, true)?;
    let generation_seconds = start.elapsed().as_secs_f64();
    let generated_tokens = generated.len();
    let wired_receipt = wired.map(glm_wired::Scope::finish).transpose()?;
    if options.json {
        let mut result = json!({
            "text": text,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "stop_reason": stop_reason,
            "prefill_seconds": prefill_seconds,
            "generation_seconds": generation_seconds,
        });
        if let Some(receipt) = wired_receipt {
            result["glm_wired"] = json!(receipt);
        }
        if options.mtp != MtpMode::Off {
            result["mtp"] = decoder.report(&session);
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
            "{prompt_tokens} prompt tokens, {generated_tokens} generated tokens ({stop_reason}), prefill {prefill_seconds:.3}s, generation {generation_seconds:.3}s"
        );
        if options.mtp != MtpMode::Off {
            eprintln!("mtp {}", decoder.report(&session));
        }
    }

    Ok(())
}

fn main() -> ExitCode {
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
}
