use std::collections::HashSet;
use std::error::Error;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use std::{env, fs, io};

use serde::Deserialize;
use serde_json::{Value, json};
use tokenizers::Tokenizer;
use vesperforge::anima::{
    ANIMA_DEFAULT_SHIFT, AnimaLoraSpec, AnimaRequest, encode_anima_prompt, generate_anima_image,
    load_anima_tokenizer,
};
use vesperforge::h3_cond::tokenize_h3_prompt_from_path;
use vesperforge::h3_image::{
    H3_PDD_SIGMAS, H3ImageRequest, generate_h3_image, h3_pdd_schedule, resolve_h3_paths,
};
use vesperforge::image_flow::{FlowSampler, FlowSchedule, static_shift_sigmas};
use vesperforge::image_manifest::{
    ImageModelKind, Krea2Variant, detect_image_checkpoint_with_components, resolve_anima_paths,
    resolve_krea2_paths, resolve_moss_tokenizer_path, resolve_moss_weight_paths,
};
use vesperforge::krea2::{
    Krea2LoraSpec, Krea2Options, Krea2Request, compute_krea2_schedule, encode_krea2_prompt,
    generate_krea2_image, load_krea2_tokenizer, validate_krea2_options,
};
use vesperforge::moss::{
    DenoiseOptions, DenoisePrecision, DenoiseRoute, ImageOutput, ImageReceipt, ImageRequest,
    MossSampler, generate_with_options_and_loras, sgm_uniform_sigmas, validate_sigmas,
};
use vesperforge::moss_lora::{
    MossLoraLayer, SafetensorsHeader, TargetModel, normalize_lora_layers,
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const HELP: &str =
    "Usage: vesperforge-image --prompt TEXT (--output IMAGE.png | --queue FILE) [OPTIONS]

Auto-detects MOSS-Image, MiniMax-H3-Image, Anima and Krea 2 checkpoints from
--model-root or component paths.

  --model-root PATH    Model root directory or single-file checkpoint (default: ~/models/MOSS-Image)
  --transformer PATH   Denoiser file (MOSS, Anima, Krea 2) or Diffusers transformer dir (H3, Anima, Krea 2)
  --text-encoder PATH  Text encoder file (MOSS, Anima, Krea 2) or Diffusers text_encoder dir (H3, Anima, Krea 2)
  --vae PATH           VAE weights file (MOSS, Anima, Krea 2) or Diffusers vae dir (H3, Anima, Krea 2)
  --tokenizer PATH     Tokenizer JSON file or tokenizer directory
  --t5-tokenizer PATH  T5 tokenizer.json file or t5_tokenizer directory (Anima)
  --variant NAME       Krea 2 variant override: raw or turbo (auto-detected by default)
  --prompt TEXT        Prompt text
  --negative TEXT      Negative prompt for MOSS-Image, Anima and Krea 2 (default: empty)
  --width N            Width in pixels (multiple of 16 for MOSS/Anima/Krea 2, 32 for H3, default: 1024)
  --height N           Height in pixels (multiple of 16 for MOSS/Anima/Krea 2, 32 for H3, default: 1024)
  --steps N            Denoising steps (default: 50 MOSS, 30 Anima, 52 Krea 2 Raw, 8 Krea 2 Turbo, 6 PDD H3)
  --sampler NAME       Sampler: euler (default), unipc (MOSS-Image), or er_sde (Anima, Krea 2)
  --schedule NAME      Flow sigma schedule for Anima: simple (default) or linspace
  --cfg N              Classifier-free guidance (default: 3 MOSS, 4 Anima, 4.5 Krea 2 Raw, 1.0 Krea 2 Turbo)
  --shift N            Flow shift (default: 5 for MOSS, 3 for Anima)
  --seed N             Native noise seed (default: 42)
  --sigmas LIST        Custom comma-separated sigma schedule from 1.0 to 0.0 (MOSS-Image)
  --noise FILE         Use a float32 noise tensor (.safetensors or raw f32 binary)
  --dump FILE          Save MOSS-Image intermediate tensors
  --dump-stages DIR    Save MiniMax-H3-Image, Anima or Krea 2 per-stage tensors for parity verification
  --queue FILE         Render a JSON array of {output, seed, noise?} jobs serially (MOSS-Image)
  --moss-route ROUTE   Select sequential, paired or paired-precast (MOSS-Image)
  --precision MODE     auto (default, bf16_fused on MOSS-Image), exact, or fast
  --experimental-d1c-bf16  Opt in to uncertified BF16 block projections (MOSS-Image)
  --d1c-fp32-edge-steps N  Use FP32 projections for the first and last N steps (default: 0)
  --fast-cache-delta N  Opt in to experimental Newton step cache when RMS delta <= N (fast only)
  --lora PATH[:SCALE]  Apply a SafeTensors LoRA adapter (MOSS-Image, Anima and Krea 2, repeatable)
  --lora-strict        Fail on any unknown or unsupported LoRA tensor key (default)
  --skip-uncond-layer N  Skip one zero-based denoiser block in the negative pass (MOSS-Image)
  -f, --overwrite      Overwrite an existing --output file
  --dry-run            Validate options and return token IDs plus the sigma schedule
  -h, --help           Print this help
  -V, --version        Print version
";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CliSampler {
    Euler,
    UniPc,
    ErSde3,
}

impl CliSampler {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "euler" => Ok(Self::Euler),
            "unipc" => Ok(Self::UniPc),
            "er_sde" | "er-sde" | "er_sde_3" | "er-sde-3" | "ersde3" => Ok(Self::ErSde3),
            _ => Err(format!(
                "Unknown sampler `{raw}` (use euler, unipc for MOSS-Image, or er_sde for Anima and Krea 2)"
            )
            .into()),
        }
    }
}

#[derive(Default)]
struct Options {
    root: Option<PathBuf>,
    transformer: Option<PathBuf>,
    text_encoder: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    t5_tokenizer: Option<PathBuf>,
    vae: Option<PathBuf>,
    output: Option<PathBuf>,
    queue: Option<PathBuf>,
    noise: Option<PathBuf>,
    dump: Option<PathBuf>,
    dump_stages: Option<PathBuf>,
    prompt: Option<String>,
    negative: Option<String>,
    width: Option<i32>,
    height: Option<i32>,
    steps: Option<usize>,
    cfg: Option<f32>,
    shift: Option<f32>,
    seed: Option<u64>,
    skip: Option<i32>,
    route: Option<DenoiseRoute>,
    precision: Option<DenoisePrecision>,
    sampler: Option<CliSampler>,
    schedule: Option<FlowSchedule>,
    variant: Option<Krea2Variant>,
    fp32_edge_steps: Option<usize>,
    cache_delta: Option<f32>,
    experimental_d1c: bool,
    overwrite: bool,
    dry_run: bool,
    sigmas_override: Option<Vec<f32>>,
    loras: Vec<MossLoraLayer>,
    lora_strict: bool,
}

enum Command {
    Help,
    Version,
    Run(Options),
}

static NEXT_PARTIAL_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII guard for atomic PNG output via a hidden same-directory `.partial.*.png` file.
///
/// Uncommitted temporary files are removed on drop (including early errors and SIGINT).
struct TempOutputGuard {
    tmp: PathBuf,
    dst: PathBuf,
    committed: bool,
}

impl TempOutputGuard {
    fn new(dst: &Path) -> Result<Self> {
        let file_name = dst
            .file_name()
            .ok_or("Pass a PNG file name with --output")?
            .to_string_lossy();
        let parent = dst
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let pid = std::process::id();
        let seq = NEXT_PARTIAL_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".{file_name}.partial.{pid}-{seq}.png"));
        Ok(Self {
            tmp,
            dst: dst.to_path_buf(),
            committed: false,
        })
    }

    fn tmp_path(&self) -> &Path {
        &self.tmp
    }

    fn commit(mut self, overwrite: bool) -> Result<()> {
        if overwrite {
            fs::rename(&self.tmp, &self.dst)
                .map_err(|e| format!("Write {}: {e}", self.dst.display()))?;
        } else {
            commit_without_overwrite(&self.tmp, &self.dst, fs::hard_link(&self.tmp, &self.dst))?;
        }
        self.committed = true;
        Ok(())
    }
}

fn commit_without_overwrite(tmp: &Path, dst: &Path, hard_link_result: io::Result<()>) -> Result<()> {
    match hard_link_result {
        Ok(()) => {
            let _ = fs::remove_file(tmp);
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(format!(
            "Output file already exists: {} (pass -f or --overwrite to replace)",
            dst.display()
        )
        .into()),
        Err(e) if e.kind() == io::ErrorKind::Unsupported => {
            match fs::OpenOptions::new().write(true).create_new(true).open(dst) {
                Ok(placeholder) => {
                    drop(placeholder);
                    if let Err(rename_err) = fs::rename(tmp, dst) {
                        let _ = fs::remove_file(dst);
                        return Err(format!("Write {}: {rename_err}", dst.display()).into());
                    }
                    Ok(())
                }
                Err(claim_err) if claim_err.kind() == io::ErrorKind::AlreadyExists => Err(format!(
                    "Output file already exists: {} (pass -f or --overwrite to replace)",
                    dst.display()
                )
                .into()),
                Err(claim_err) => Err(format!("Write {}: {claim_err}", dst.display()).into()),
            }
        }
        Err(e) => Err(format!("Write {}: {e}", dst.display()).into()),
    }
}

impl Drop for TempOutputGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

fn prepare_output_path(output: &Path, overwrite: bool) -> Result<()> {
    if output.file_name().is_none() {
        return Err("Pass a valid PNG file path with --output".into());
    }
    if output.is_dir() {
        return Err(format!("Output path is a directory: {}", output.display()).into());
    }
    if !overwrite && output.symlink_metadata().is_ok() {
        return Err(format!(
            "Output file already exists: {} (pass -f or --overwrite to replace)",
            output.display()
        )
        .into());
    }
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Create output directory {}: {e}", parent.display()))?;
    }
    Ok(())
}

fn parse_lora_arg(raw: &str) -> Result<MossLoraLayer> {
    if let Some((path, scale_str)) = raw.rsplit_once(':') {
        if !path.is_empty() && !scale_str.is_empty() {
            if let Ok(scale) = scale_str.parse::<f32>() {
                if !scale.is_finite() {
                    return Err(format!("--lora scale must be finite, got `{scale_str}`").into());
                }
                return Ok(MossLoraLayer {
                    path: path.to_owned(),
                    scale,
                });
            }
        }
    }
    if raw.is_empty() {
        return Err("--lora requires a non-empty path".into());
    }
    Ok(MossLoraLayer {
        path: raw.to_owned(),
        scale: 1.0,
    })
}

fn parse_sigmas_arg(raw: &str) -> Result<Vec<f32>> {
    let values: Vec<f32> = raw
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<f32>()
                .map_err(|e| format!("Invalid sigma `{part}`: {e}"))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    validate_sigmas(&values)?;
    Ok(values)
}

fn parse_command(args: impl IntoIterator<Item = OsString>) -> Result<Command> {
    let mut options = Options::default();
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
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--model-root" => options.root = Some(PathBuf::from(value()?)),
            "--transformer" => options.transformer = Some(PathBuf::from(value()?)),
            "--text-encoder" => options.text_encoder = Some(PathBuf::from(value()?)),
            "--tokenizer" => options.tokenizer = Some(PathBuf::from(value()?)),
            "--t5-tokenizer" => options.t5_tokenizer = Some(PathBuf::from(value()?)),
            "--vae" => options.vae = Some(PathBuf::from(value()?)),
            "--output" => options.output = Some(PathBuf::from(value()?)),
            "--queue" => options.queue = Some(PathBuf::from(value()?)),
            "--noise" => options.noise = Some(PathBuf::from(value()?)),
            "--dump" => options.dump = Some(PathBuf::from(value()?)),
            "--dump-stages" => options.dump_stages = Some(PathBuf::from(value()?)),
            "--prompt" => options.prompt = Some(text()?),
            "--negative" => options.negative = Some(text()?),
            "--width" => options.width = Some(text()?.parse()?),
            "--height" => options.height = Some(text()?.parse()?),
            "--steps" => options.steps = Some(text()?.parse()?),
            "--cfg" => options.cfg = Some(text()?.parse()?),
            "--shift" => options.shift = Some(text()?.parse()?),
            "--seed" => options.seed = Some(text()?.parse()?),
            "--skip-uncond-layer" => options.skip = Some(text()?.parse()?),
            "--moss-route" => {
                options.route = Some(match text()?.as_str() {
                    "sequential" => DenoiseRoute::Sequential,
                    "paired" => DenoiseRoute::Paired,
                    "paired-precast" => DenoiseRoute::PairedPrecast,
                    _ => {
                        return Err(
                            "Use sequential, paired or paired-precast for --moss-route.".into()
                        );
                    }
                });
            }
            "--precision" => {
                options.precision = Some(match text()?.as_str() {
                    "exact" => DenoisePrecision::Exact,
                    "auto" => DenoisePrecision::Auto,
                    "fast" => DenoisePrecision::Fast,
                    _ => return Err("Use exact, auto or fast for --precision.".into()),
                });
            }
            "--sampler" => options.sampler = Some(CliSampler::parse(&text()?)?),
            "--schedule" => {
                options.schedule = Some(
                    FlowSchedule::parse(&text()?)
                        .map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?,
                );
            }
            "--variant" => {
                options.variant = Some(
                    Krea2Variant::parse(&text()?)
                        .map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?,
                );
            }
            "--d1c-fp32-edge-steps" => options.fp32_edge_steps = Some(text()?.parse()?),
            "--fast-cache-delta" => options.cache_delta = Some(text()?.parse()?),
            "--experimental-d1c-bf16" => options.experimental_d1c = true,
            "--sigmas" => options.sigmas_override = Some(parse_sigmas_arg(&text()?)?),
            "--lora" => options.loras.push(parse_lora_arg(&text()?)?),
            "--lora-strict" => options.lora_strict = true,
            "-f" | "--overwrite" => options.overwrite = true,
            "--dry-run" => options.dry_run = true,
            _ => return Err(format!("Unknown option {flag}. See --help.").into()),
        }
    }
    Ok(Command::Run(options))
}

#[cfg(test)]
fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Option<Options>> {
    match parse_command(args)? {
        Command::Run(options) => Ok(Some(options)),
        Command::Help | Command::Version => Ok(None),
    }
}

fn prompt_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let formatted = if text.starts_with("<|im_start|>") {
        text.to_owned()
    } else {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            text.trim()
        )
    };
    let ids = tokenizer
        .encode(formatted.as_str(), false)?
        .get_ids()
        .to_vec();
    if ids.is_empty() || ids.len() > 4096 {
        return Err("MOSS conditioning requires 1 to 4096 tokens".into());
    }
    Ok(ids)
}

fn sigmas(steps: usize, shift: f32) -> Vec<f32> {
    sgm_uniform_sigmas(steps, shift)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueueImage {
    output: PathBuf,
    seed: u64,
    noise: Option<PathBuf>,
}

fn resolve_queue_parent_for_dry_run(parent: Option<&Path>) -> Result<PathBuf> {
    let Some(raw) = parent else {
        return Ok(Path::new(".").canonicalize()?);
    };
    let mut resolved = if raw.is_absolute() {
        PathBuf::new()
    } else {
        env::current_dir()?.canonicalize()?
    };
    for component in raw.components() {
        match component {
            std::path::Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            std::path::Component::RootDir => resolved.push(std::path::MAIN_SEPARATOR_STR),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !resolved.pop() {
                    return Err("The queue output parent escapes the root directory".into());
                }
            }
            std::path::Component::Normal(part) => {
                resolved.push(part);
                if resolved.symlink_metadata().is_ok() {
                    if !resolved.is_dir() {
                        return Err("The queue output parent must be a directory".into());
                    }
                    resolved = resolved.canonicalize()?;
                }
            }
        }
    }
    Ok(resolved)
}

fn read_queue(path: &Path, overwrite: bool, dry_run: bool) -> Result<Vec<QueueImage>> {
    let images: Vec<QueueImage> = serde_json::from_reader(fs::File::open(path)?)?;
    if images.is_empty() {
        return Err("The MOSS queue requires at least one image".into());
    }

    let mut outputs = HashSet::new();
    for image in &images {
        let filename = image
            .output
            .file_name()
            .ok_or("A queue image needs a PNG output path")?;
        let parent = image
            .output
            .parent()
            .filter(|path| !path.as_os_str().is_empty());
        let directory = if dry_run {
            resolve_queue_parent_for_dry_run(parent)?
        } else {
            if let Some(dir) = parent {
                fs::create_dir_all(dir)
                    .map_err(|e| format!("Create output directory {}: {e}", dir.display()))?;
            }
            let dir = parent.unwrap_or_else(|| Path::new(".")).canonicalize()?;
            if !dir.is_dir() {
                return Err("The queue output parent must be a directory".into());
            }
            dir
        };
        let output = directory.join(filename);
        if output.is_dir() {
            return Err(format!("Output path is a directory: {}", image.output.display()).into());
        }
        if (!overwrite && output.symlink_metadata().is_ok()) || !outputs.insert(output) {
            return Err(format!(
                "Use a new, distinct queue output path: {}",
                image.output.display()
            )
            .into());
        }
        if let Some(noise) = &image.noise {
            if !noise.is_file() {
                return Err(format!("Missing input {}", noise.display()).into());
            }
        }
    }
    Ok(images)
}

fn denoise_receipt(receipt: &ImageReceipt, requested: DenoisePrecision) -> Value {
    let steady = if receipt.full_steps + receipt.cached_steps > 1 {
        json!({
            "p50": receipt.steady_p50_seconds,
            "p90": receipt.steady_p90_seconds,
            "p95": receipt.steady_p95_seconds,
            "p99": receipt.steady_p99_seconds,
        })
    } else {
        Value::Null
    };
    json!({
        "precision": {"requested": requested.as_str(), "used": receipt.precision_used.as_str()},
        "denoise_step_seconds": {"first": receipt.first_step_seconds, "steady": steady},
        "bf16_steps": receipt.bf16_steps, "full_steps": receipt.full_steps,
        "cached_steps": receipt.cached_steps, "probe_fallbacks": receipt.probe_fallbacks,
        "fp16_proj": receipt.fp16_proj_steps > 0,
        "fp16_sdpa": receipt.fp16_sdpa_steps > 0,
        "fp16_proj_steps": receipt.fp16_proj_steps,
        "fp16_sdpa_steps": receipt.fp16_sdpa_steps,
        "fp16_proj_calls": receipt.fp16_proj_calls,
        "fp16_proj_fallbacks": receipt.fp16_proj_fallbacks,
        "fp16_sdpa_calls": receipt.fp16_sdpa_calls,
        "fp16_sdpa_fallbacks": receipt.fp16_sdpa_fallbacks,
        "nonfinite_fallbacks": receipt.nonfinite_fallbacks,
    })
}

fn validate_h3_options(options: &Options) -> Result<()> {
    let unsupported: &[(&str, bool)] = &[
        ("--queue", options.queue.is_some()),
        ("--lora", !options.loras.is_empty()),
        ("--lora-strict", options.lora_strict),
        ("--steps", options.steps.is_some()),
        ("--cfg", options.cfg.is_some()),
        ("--shift", options.shift.is_some()),
        ("--negative", options.negative.is_some()),
        ("--precision", options.precision.is_some()),
        ("--sampler", options.sampler.is_some()),
        ("--schedule", options.schedule.is_some()),
        ("--t5-tokenizer", options.t5_tokenizer.is_some()),
        ("--variant", options.variant.is_some()),
        ("--moss-route", options.route.is_some()),
        ("--skip-uncond-layer", options.skip.is_some()),
        ("--dump", options.dump.is_some()),
        ("--experimental-d1c-bf16", options.experimental_d1c),
        ("--d1c-fp32-edge-steps", options.fp32_edge_steps.is_some()),
        ("--fast-cache-delta", options.cache_delta.is_some()),
        ("--sigmas", options.sigmas_override.is_some()),
    ];
    for &(flag, present) in unsupported {
        if present {
            return Err(format!("{flag} is not supported for MiniMax-H3-Image").into());
        }
    }
    Ok(())
}

fn validate_moss_options(options: &Options) -> Result<()> {
    if options.dump_stages.is_some() {
        return Err("--dump-stages is not supported for MOSS-Image".into());
    }
    if options.t5_tokenizer.is_some() {
        return Err("--t5-tokenizer is only supported for Anima".into());
    }
    if options.schedule.is_some() {
        return Err("--schedule is only supported for Anima".into());
    }
    if options.variant.is_some() {
        return Err("--variant is only supported for Krea 2".into());
    }
    if options.sampler == Some(CliSampler::ErSde3) {
        return Err("--sampler er_sde is only supported for Anima and Krea 2".into());
    }
    Ok(())
}

fn validate_anima_options(options: &Options) -> Result<()> {
    let unsupported: &[(&str, bool)] = &[
        ("--queue", options.queue.is_some()),
        ("--precision", options.precision.is_some()),
        ("--variant", options.variant.is_some()),
        ("--moss-route", options.route.is_some()),
        ("--skip-uncond-layer", options.skip.is_some()),
        ("--dump", options.dump.is_some()),
        ("--experimental-d1c-bf16", options.experimental_d1c),
        ("--d1c-fp32-edge-steps", options.fp32_edge_steps.is_some()),
        ("--fast-cache-delta", options.cache_delta.is_some()),
        ("--sigmas", options.sigmas_override.is_some()),
    ];
    for &(flag, present) in unsupported {
        if present {
            return Err(format!("{flag} is not supported for Anima").into());
        }
    }
    if options.sampler == Some(CliSampler::UniPc) {
        return Err("--sampler unipc is only supported for MOSS-Image".into());
    }
    Ok(())
}

fn validate_krea2_cli_options(options: &Options) -> Result<()> {
    let unsupported: &[(&str, bool)] = &[
        ("--queue", options.queue.is_some()),
        ("--precision", options.precision.is_some()),
        ("--moss-route", options.route.is_some()),
        ("--skip-uncond-layer", options.skip.is_some()),
        ("--dump", options.dump.is_some()),
        ("--experimental-d1c-bf16", options.experimental_d1c),
        ("--d1c-fp32-edge-steps", options.fp32_edge_steps.is_some()),
        ("--fast-cache-delta", options.cache_delta.is_some()),
        ("--sigmas", options.sigmas_override.is_some()),
        ("--t5-tokenizer", options.t5_tokenizer.is_some()),
        ("--schedule", options.schedule.is_some()),
        ("--shift", options.shift.is_some()),
    ];
    for &(flag, present) in unsupported {
        if present {
            return Err(format!("{flag} is not supported for Krea 2").into());
        }
    }
    if options.sampler == Some(CliSampler::UniPc) {
        return Err("--sampler unipc is only supported for MOSS-Image".into());
    }
    Ok(())
}

fn run_krea2_image(options: Options, root: &Path, prompt: &str) -> Result<()> {
    validate_krea2_cli_options(&options)?;
    let output_guard = if options.dry_run {
        None
    } else {
        let output = options
            .output
            .as_ref()
            .ok_or("Pass a PNG path with --output")?;
        prepare_output_path(output, options.overwrite)?;
        Some((output.clone(), TempOutputGuard::new(output)?))
    };
    let resolved = resolve_krea2_paths(
        root,
        options.transformer.as_deref(),
        options.text_encoder.as_deref(),
        options.vae.as_deref(),
        options.tokenizer.as_deref(),
        options.variant,
    )
    .map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;
    let defaults = Krea2Options::for_variant(resolved.variant);
    let width_i32 = options.width.unwrap_or(defaults.width as i32);
    let height_i32 = options.height.unwrap_or(defaults.height as i32);
    if width_i32 <= 0 || height_i32 <= 0 {
        return Err("Krea 2 width and height must be multiples of 16 from 16 to 4096".into());
    }
    let sampler = match options.sampler.unwrap_or(CliSampler::Euler) {
        CliSampler::Euler => FlowSampler::Euler,
        CliSampler::ErSde3 => FlowSampler::ErSde3,
        CliSampler::UniPc => {
            return Err("--sampler unipc is only supported for MOSS-Image".into());
        }
    };
    let negative = options.negative.as_deref().unwrap_or("");
    let _ = options.lora_strict;
    let loras: Vec<Krea2LoraSpec> = options
        .loras
        .iter()
        .map(|l| {
            let path = PathBuf::from(&l.path);
            if !path.is_file() {
                return Err(format!("Missing Krea 2 LoRA file {}", path.display()).into());
            }
            Ok(Krea2LoraSpec {
                path,
                scale: l.scale,
            })
        })
        .collect::<Result<_>>()?;
    let lora_json: Vec<Value> = options
        .loras
        .iter()
        .map(|l| json!({"path": l.path, "scale": l.scale}))
        .collect();

    let krea2_opts = Krea2Options {
        width: width_i32 as u32,
        height: height_i32 as u32,
        steps: options.steps.unwrap_or(defaults.steps),
        cfg: options.cfg.unwrap_or(defaults.cfg),
        sampler,
        variant: resolved.variant,
        seed: options.seed.unwrap_or(defaults.seed),
        noise: options.noise.clone(),
        dump_stages: options.dump_stages.clone(),
        loras,
    };
    let krea_guidance_scale = validate_krea2_options(&krea2_opts)?;
    let (mu, sigmas) = compute_krea2_schedule(&krea2_opts)?;

    if options.dry_run {
        let tok = load_krea2_tokenizer(&resolved.tokenizer)?;
        let pos = encode_krea2_prompt(&tok, prompt)?;
        let neg = if krea_guidance_scale > 0.0 {
            Some(encode_krea2_prompt(&tok, negative)?)
        } else {
            None
        };
        let result = json!({
            "model": ImageModelKind::Krea2.as_str(),
            "variant": resolved.variant.as_str(),
            "layout": resolved.layout.as_str(),
            "lifecycle": "staged",
            "positive_ids": pos.ids,
            "positive_prefix_drop": pos.prefix_drop,
            "positive_user_tokens": pos.user_token_count,
            "negative_ids": neg.as_ref().map(|n| &n.ids),
            "sigmas": sigmas,
            "mu": mu,
            "steps": krea2_opts.steps,
            "sampler": sampler.as_str(),
            "width": krea2_opts.width,
            "height": krea2_opts.height,
            "cfg": krea2_opts.cfg,
            "krea_guidance_scale": krea_guidance_scale,
            "seed": krea2_opts.seed,
            "loras": lora_json,
        });
        println!("{result}");
        return Ok(());
    }

    let (output, guard) = output_guard.expect("output validated before loading weights");
    vesperforge::signal::check()?;
    let req = Krea2Request {
        paths: &resolved,
        prompt,
        negative_prompt: negative,
        output: guard.tmp_path(),
        options: &krea2_opts,
    };
    let receipt = generate_krea2_image(&req)?;
    vesperforge::signal::check()?;
    guard.commit(options.overwrite)?;
    let result = json!({
        "model": receipt.model,
        "variant": receipt.variant,
        "layout": receipt.layout,
        "lifecycle": "staged",
        "output": output,
        "width": receipt.width,
        "height": receipt.height,
        "steps": receipt.steps,
        "sampler": receipt.sampler,
        "cfg": receipt.cfg,
        "krea_guidance_scale": receipt.krea_guidance_scale,
        "mu": receipt.mu,
        "seed": receipt.seed,
        "dit_layers": receipt.dit_layers,
        "text_layers": receipt.text_layers,
        "quantized_dit_layers": receipt.quantized_dit_layers,
        "quantized_text_layers": receipt.quantized_text_layers,
        "seconds": receipt.total_seconds,
        "encode_seconds": receipt.encode_seconds,
        "denoise_seconds": receipt.denoise_seconds,
        "decode_seconds": receipt.decode_seconds,
        "noise": options.noise,
        "dump_stages": options.dump_stages,
        "loras": lora_json,
    });
    println!("{result}");
    Ok(())
}

fn run_anima_image(options: Options, root: &Path, prompt: &str) -> Result<()> {
    validate_anima_options(&options)?;
    let output_guard = if options.dry_run {
        None
    } else {
        let output = options
            .output
            .as_ref()
            .ok_or("Pass a PNG path with --output")?;
        prepare_output_path(output, options.overwrite)?;
        Some((output.clone(), TempOutputGuard::new(output)?))
    };
    let width = options.width.unwrap_or(1024);
    let height = options.height.unwrap_or(1024);
    let steps = options.steps.unwrap_or(30);
    let cfg = options.cfg.unwrap_or(4.0);
    let shift = options.shift.unwrap_or(ANIMA_DEFAULT_SHIFT);
    let seed = options.seed.unwrap_or(42);
    let schedule = options.schedule.unwrap_or(FlowSchedule::Simple);
    let sampler = match options.sampler.unwrap_or(CliSampler::Euler) {
        CliSampler::Euler => FlowSampler::Euler,
        CliSampler::ErSde3 => FlowSampler::ErSde3,
        CliSampler::UniPc => {
            return Err("--sampler unipc is only supported for MOSS-Image".into());
        }
    };
    if [width, height]
        .into_iter()
        .any(|n| !(16..=4096).contains(&n) || n % 16 != 0)
    {
        return Err("Anima width and height must be multiples of 16 from 16 to 4096".into());
    }
    if steps == 0 || !shift.is_finite() || shift <= 0.0 || !cfg.is_finite() || cfg < 0.0 {
        return Err("Require positive steps and shift and a finite nonnegative CFG".into());
    }

    let sigmas = static_shift_sigmas(steps, shift, schedule)
        .map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;
    let resolved = resolve_anima_paths(
        root,
        options.transformer.as_deref(),
        options.text_encoder.as_deref(),
        options.vae.as_deref(),
        options.tokenizer.as_deref(),
        options.t5_tokenizer.as_deref(),
    )
    .map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;
    let layout = if resolved.is_diffusers_layout {
        "diffusers"
    } else {
        "single_file"
    };
    let negative = options.negative.as_deref().unwrap_or("");
    let _ = options.lora_strict;
    let loras: Vec<AnimaLoraSpec> = options
        .loras
        .iter()
        .map(|l| {
            let path = PathBuf::from(&l.path);
            if !path.is_file() {
                return Err(format!("Missing Anima LoRA file {}", path.display()).into());
            }
            Ok(AnimaLoraSpec {
                path,
                scale: l.scale,
            })
        })
        .collect::<Result<_>>()?;
    let lora_json: Vec<Value> = options
        .loras
        .iter()
        .map(|l| json!({"path": l.path, "scale": l.scale}))
        .collect();

    if options.dry_run {
        let qwen_tok = load_anima_tokenizer(&resolved.qwen_tokenizer, "Qwen3")?;
        let t5_tok = load_anima_tokenizer(&resolved.t5_tokenizer, "T5")?;
        let pos = encode_anima_prompt(&qwen_tok, &t5_tok, prompt)?;
        let neg = if (cfg - 1.0).abs() > 1e-6 {
            Some(encode_anima_prompt(&qwen_tok, &t5_tok, negative)?)
        } else {
            None
        };
        let result = json!({
            "model": ImageModelKind::Anima.as_str(),
            "layout": layout,
            "lifecycle": "staged",
            "positive_qwen_ids": pos.qwen_ids,
            "positive_t5_ids": pos.t5_ids,
            "negative_qwen_ids": neg.as_ref().map(|n| &n.qwen_ids),
            "negative_t5_ids": neg.as_ref().map(|n| &n.t5_ids),
            "sigmas": sigmas,
            "steps": steps,
            "sampler": sampler.as_str(),
            "schedule": schedule.as_str(),
            "width": width,
            "height": height,
            "cfg": cfg,
            "shift": shift,
            "seed": seed,
            "loras": lora_json,
        });
        println!("{result}");
        return Ok(());
    }

    let (output, guard) = output_guard.expect("output validated before loading weights");
    if let Some(noise) = &options.noise {
        if !noise.is_file() {
            return Err(format!("Missing noise file {}", noise.display()).into());
        }
    }
    vesperforge::signal::check()?;

    let req = AnimaRequest {
        paths: &resolved,
        prompt,
        negative_prompt: negative,
        output: guard.tmp_path(),
        noise_file: options.noise.as_deref(),
        dump_stages_dir: options.dump_stages.as_deref(),
        loras: &loras,
        sampler,
        schedule,
        steps,
        cfg_scale: cfg,
        shift,
        width,
        height,
        seed,
    };
    let receipt = generate_anima_image(&req)?;
    vesperforge::signal::check()?;
    guard.commit(options.overwrite)?;
    let result = json!({
        "model": ImageModelKind::Anima.as_str(),
        "layout": layout,
        "lifecycle": "staged",
        "output": output,
        "width": width,
        "height": height,
        "steps": receipt.steps,
        "sampler": sampler.as_str(),
        "schedule": schedule.as_str(),
        "cfg": cfg,
        "shift": shift,
        "seed": seed,
        "dit_layers": receipt.dit_layers,
        "conditioner_layers": receipt.conditioner_layers,
        "seconds": receipt.total_seconds,
        "encode_seconds": receipt.encode_seconds,
        "denoise_seconds": receipt.denoise_seconds,
        "decode_seconds": receipt.decode_seconds,
        "noise": options.noise,
        "dump_stages": options.dump_stages,
        "loras": lora_json,
    });
    println!("{result}");
    Ok(())
}

fn run_h3_image(options: Options, root: &Path, prompt: &str) -> Result<()> {
    validate_h3_options(&options)?;
    let output_guard = if options.dry_run {
        None
    } else {
        let output = options
            .output
            .as_ref()
            .ok_or("Pass a PNG path with --output")?;
        prepare_output_path(output, options.overwrite)?;
        Some((output.clone(), TempOutputGuard::new(output)?))
    };
    let width = options.width.unwrap_or(1024);
    let height = options.height.unwrap_or(1024);
    let seed = options.seed.unwrap_or(42);
    if [width, height]
        .into_iter()
        .any(|n| !(32..=4096).contains(&n) || n % 32 != 0)
    {
        return Err("MiniMax-H3-Image width and height must be multiples of 32 from 32 to 4096".into());
    }

    let sigma_schedule = H3_PDD_SIGMAS.to_vec();
    let steps_info = h3_pdd_schedule(&sigma_schedule)?;
    let paths = resolve_h3_paths(
        root,
        options.transformer,
        options.text_encoder,
        options.vae,
        options.tokenizer,
    );
    let cond = tokenize_h3_prompt_from_path(&paths.tokenizer, prompt)?;

    if options.dry_run {
        let t_steps: Vec<f32> = steps_info.iter().map(|s| s.t_k).collect();
        let result = json!({
            "model": ImageModelKind::MinimaxH3Image.as_str(),
            "token_ids": cond.token_ids,
            "token_tags": cond.token_tags,
            "sigmas": sigma_schedule,
            "t_steps": t_steps,
            "steps": steps_info.len(),
            "width": width,
            "height": height,
            "seed": seed,
            "lifecycle": "staged",
        });
        println!("{result}");
        return Ok(());
    }

    let (output, guard) = output_guard.expect("output validated before loading weights");
    for path in [&paths.text_encoder, &paths.transformer, &paths.vae] {
        if !path.exists() {
            return Err(format!("Missing MiniMax-H3-Image component {}", path.display()).into());
        }
    }
    if let Some(noise) = &options.noise {
        if !noise.is_file() {
            return Err(format!("Missing noise file {}", noise.display()).into());
        }
    }
    vesperforge::signal::check()?;

    let req = H3ImageRequest {
        text_encoder: &paths.text_encoder,
        transformer: &paths.transformer,
        vae: &paths.vae,
        output: guard.tmp_path(),
        noise_file: options.noise.as_deref(),
        dump_stages_dir: options.dump_stages.as_deref(),
        token_ids: &cond.token_ids,
        token_tags: &cond.token_tags,
        sigmas: &sigma_schedule,
        width,
        height,
        seed,
    };
    let receipt = generate_h3_image(&req)?;
    vesperforge::signal::check()?;
    guard.commit(options.overwrite)?;
    let result = json!({
        "model": ImageModelKind::MinimaxH3Image.as_str(),
        "lifecycle": "staged",
        "output": output,
        "width": width,
        "height": height,
        "steps": receipt.steps,
        "seed": seed,
        "seconds": receipt.total_seconds,
        "encode_seconds": receipt.encode_seconds,
        "denoise_seconds": receipt.denoise_seconds,
        "decode_seconds": receipt.decode_seconds,
        "noise": options.noise,
        "dump_stages": options.dump_stages,
    });
    println!("{result}");
    Ok(())
}

fn run_moss_image(options: Options, root: &Path, prompt: &str) -> Result<()> {
    validate_moss_options(&options)?;
    let width = options.width.unwrap_or(1024);
    let height = options.height.unwrap_or(1024);
    let steps = options.steps.unwrap_or(50);
    let guidance = options.cfg.unwrap_or(3.0);
    let shift = options.shift.unwrap_or(5.0);
    let seed = options.seed.unwrap_or(42);
    let skip = options.skip.unwrap_or(-1);
    let precision = options.precision.unwrap_or(DenoisePrecision::Auto);
    let fp32_edge_steps = options.fp32_edge_steps.unwrap_or(0);
    if [width, height]
        .into_iter()
        .any(|n| !(16..=4096).contains(&n) || n % 16 != 0)
    {
        return Err("Width and height must be multiples of 16 from 16 to 4096".into());
    }
    if steps == 0 || !shift.is_finite() || shift <= 0.0 || !guidance.is_finite() || guidance < 0.0 {
        return Err("Require positive steps and shift and a finite nonnegative CFG".into());
    }
    if !(-1..42).contains(&skip) {
        return Err("The skipped block must be 0 to 41".into());
    }
    if options.cache_delta.is_some_and(|delta| {
        !delta.is_finite() || delta < 0.0 || precision != DenoisePrecision::Fast
    }) {
        return Err(
            "--fast-cache-delta requires fast precision and a finite nonnegative value".into(),
        );
    }
    let moss_sampler = match options.sampler.unwrap_or(CliSampler::Euler) {
        CliSampler::Euler => MossSampler::Euler,
        CliSampler::UniPc => MossSampler::UniPc,
        CliSampler::ErSde3 => {
            return Err("--sampler er_sde is only supported for Anima and Krea 2".into());
        }
    };
    let denoise = DenoiseOptions {
        route: options.route.unwrap_or(DenoiseRoute::Environment),
        precision,
        fp32_edge_steps,
        cache_delta: options.cache_delta,
        experimental_d1c: options.experimental_d1c || options.cache_delta.is_some(),
        sampler: moss_sampler,
    };

    let tokenizer = resolve_moss_tokenizer_path(options.tokenizer, root);
    let tokenizer = Tokenizer::from_file(&tokenizer)
        .map_err(|e| format!("Load {}: {e}", tokenizer.display()))?;
    let positive = prompt_ids(&tokenizer, prompt)?;
    let negative = if guidance != 1.0 {
        prompt_ids(&tokenizer, options.negative.as_deref().unwrap_or(""))?
    } else {
        Vec::new()
    };
    let sigma_schedule = match &options.sigmas_override {
        Some(custom) => custom.clone(),
        None => sigmas(steps, shift),
    };
    let effective_steps = sigma_schedule.len() - 1;
    let queue = options
        .queue
        .as_deref()
        .map(|path| read_queue(path, options.overwrite, options.dry_run))
        .transpose()?;
    if queue.is_some()
        && (options.output.is_some()
            || options.seed.is_some()
            || options.noise.is_some()
            || options.dump.is_some())
    {
        return Err("Set each queue output, seed and noise in the queue file. The queue does not support --dump.".into());
    }
    let single_guard = if !options.dry_run && queue.is_none() {
        let output = options
            .output
            .as_ref()
            .ok_or("Pass a PNG path with --output or use --queue")?;
        prepare_output_path(output, options.overwrite)?;
        Some((output.clone(), TempOutputGuard::new(output)?))
    } else {
        None
    };
    let _ = options.lora_strict;
    if options.dry_run {
        let mut result = json!({
            "model": ImageModelKind::MossImage.as_str(),
            "positive_ids": positive, "negative_ids": negative, "sigmas": sigma_schedule,
            "width": width, "height": height, "cfg": guidance, "shift": shift, "seed": seed,
            "skip_uncond_layer": options.skip,
            "precision": {"requested": denoise.precision.as_str()},
            "sampler": denoise.sampler.as_str(),
            "d1c_fp32_edge_steps": denoise.fp32_edge_steps, "fast_cache_delta": denoise.cache_delta,
        });
        if !options.loras.is_empty() {
            let target = match options.transformer.as_deref().filter(|p| p.is_file()) {
                Some(path) => TargetModel::from_header(&SafetensorsHeader::read(path)?)?,
                None => TargetModel::moss_default(),
            };
            let plan = normalize_lora_layers(&options.loras, &target)?;
            result["variant_key"] = json!(plan.variant_key.to_hex());
            result["loras"] = json!(plan.files);
        }
        if let Some(images) = &queue {
            result["queue_images"] = json!(images.len());
        }
        println!("{result}");
        return Ok(());
    }

    let first = queue.as_ref().map(|images| &images[0]);
    let mut queue_guards = if let Some(queue) = &queue {
        queue
            .iter()
            .map(|image| TempOutputGuard::new(&image.output))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let vesperforge::image_manifest::MossWeightPaths {
        transformer,
        text_encoder,
        vae,
    } = resolve_moss_weight_paths(root, options.transformer, options.text_encoder, options.vae);
    for path in [&transformer, &text_encoder, &vae]
        .into_iter()
        .chain(options.noise.iter())
    {
        if !path.is_file() {
            return Err(format!("Missing input {}", path.display()).into());
        }
    }
    vesperforge::signal::check()?;
    let started = Instant::now();
    if let Some(queue) = &queue {
        let input = ImageRequest {
            transformer: &transformer,
            text_encoder: &text_encoder,
            vae: &vae,
            output: queue_guards[0].tmp_path(),
            noise: first.and_then(|image| image.noise.as_deref()),
            dump: options.dump.as_deref(),
            positive: &positive,
            negative: &negative,
            sigmas: &sigma_schedule,
            width,
            height,
            seed: first.map_or(seed, |image| image.seed),
            guidance,
            skip_unconditional: options.skip,
        };
        let followups: Vec<_> = queue[1..]
            .iter()
            .zip(&queue_guards[1..])
            .map(|(image, guard)| ImageOutput {
                output: guard.tmp_path(),
                noise: image.noise.as_deref(),
                dump: None,
                seed: image.seed,
            })
            .collect();
        let receipts =
            generate_with_options_and_loras(&input, &followups, denoise, &options.loras)?;
        vesperforge::signal::check()?;
        for guard in queue_guards.drain(..) {
            guard.commit(options.overwrite)?;
        }
        let first_used = receipts[0].precision_used;
        let used = if receipts.iter().all(|row| row.precision_used == first_used) {
            first_used.as_str()
        } else {
            "mixed"
        };
        let images: Vec<_> = queue
            .iter()
            .zip(receipts)
            .map(|(image, receipt)| {
                let mut row = denoise_receipt(&receipt, denoise.precision);
                row["output"] = json!(image.output);
                row["seed"] = json!(image.seed);
                row["seconds"] = json!(receipt.seconds);
                row
            })
            .collect();
        let mut out = json!({
            "model": ImageModelKind::MossImage.as_str(),
            "mode": "serial_model_reuse", "batch_size": 1, "images": images,
            "seconds": started.elapsed().as_secs_f64(), "width": width, "height": height,
            "steps": effective_steps, "cfg": guidance, "shift": shift,
            "precision": {"requested": denoise.precision.as_str(), "used": used},
            "sampler": denoise.sampler.as_str(),
            "d1c_fp32_edge_steps": denoise.fp32_edge_steps, "fast_cache_delta": denoise.cache_delta,
        });
        if !options.loras.is_empty() {
            let target = TargetModel::from_header(&SafetensorsHeader::read(&transformer)?)?;
            let plan = normalize_lora_layers(&options.loras, &target)?;
            out["variant_key"] = json!(plan.variant_key.to_hex());
            out["loras"] = json!(plan.files);
        }
        println!("{out}");
        return Ok(());
    }

    let (output, guard) = single_guard.expect("output validated before loading weights");
    let input = ImageRequest {
        transformer: &transformer,
        text_encoder: &text_encoder,
        vae: &vae,
        output: guard.tmp_path(),
        noise: options.noise.as_deref(),
        dump: options.dump.as_deref(),
        positive: &positive,
        negative: &negative,
        sigmas: &sigma_schedule,
        width,
        height,
        seed,
        guidance,
        skip_unconditional: options.skip,
    };
    let receipts = generate_with_options_and_loras(&input, &[], denoise, &options.loras)?;
    vesperforge::signal::check()?;
    guard.commit(options.overwrite)?;
    let metrics = denoise_receipt(&receipts[0], denoise.precision);
    let mut result = json!({
        "model": ImageModelKind::MossImage.as_str(),
        "output": output, "seconds": started.elapsed().as_secs_f64(), "seed": seed,
        "width": width, "height": height, "steps": effective_steps, "cfg": guidance,
        "shift": shift, "noise": options.noise, "dump": options.dump,
        "sampler": denoise.sampler.as_str(),
        "d1c_fp32_edge_steps": denoise.fp32_edge_steps, "fast_cache_delta": denoise.cache_delta,
    });
    if !options.loras.is_empty() {
        let target = TargetModel::from_header(&SafetensorsHeader::read(&transformer)?)?;
        let plan = normalize_lora_layers(&options.loras, &target)?;
        result["variant_key"] = json!(plan.variant_key.to_hex());
        result["loras"] = json!(plan.files);
    }
    for (key, value) in metrics.as_object().unwrap() {
        result[key] = value.clone();
    }
    println!("{result}");
    Ok(())
}

fn resolve_model_root(explicit: Option<&Path>) -> Result<PathBuf> {
    match explicit {
        Some(root) => {
            if !root.exists() {
                return Err(format!("Model root does not exist: {}", root.display()).into());
            }
            if !root.is_dir() && !root.is_file() {
                return Err(format!(
                    "Model root is neither a file nor a directory: {}",
                    root.display()
                )
                .into());
            }
            Ok(root.to_path_buf())
        }
        None => Ok(
            PathBuf::from(env::var_os("HOME").ok_or("Set HOME or pass --model-root")?)
                .join("models/MOSS-Image"),
        ),
    }
}

fn run(options: Options) -> Result<()> {
    let prompt = options
        .prompt
        .as_deref()
        .filter(|p| !p.trim().is_empty())
        .ok_or("Pass text with --prompt")?
        .to_owned();
    let explicit_root = options.root.is_some();
    let root = resolve_model_root(options.root.as_deref())?;
    let kind = match detect_image_checkpoint_with_components(
        &root,
        options.transformer.as_deref(),
        options.text_encoder.as_deref(),
        options.vae.as_deref(),
    ) {
        Ok(kind) => kind,
        Err(err) => {
            let allow_implicit_moss = !explicit_root
                && options.t5_tokenizer.is_none()
                && options.schedule.is_none()
                && options.variant.is_none()
                && options.sampler != Some(CliSampler::ErSde3)
                && (options.dry_run
                    || (options.transformer.is_some()
                        && options.text_encoder.is_some()
                        && options.vae.is_some()));
            if allow_implicit_moss {
                ImageModelKind::MossImage
            } else {
                return Err(err.into());
            }
        }
    };
    match kind {
        ImageModelKind::MinimaxH3Image => run_h3_image(options, &root, &prompt),
        ImageModelKind::MossImage => run_moss_image(options, &root, &prompt),
        ImageModelKind::Anima => run_anima_image(options, &root, &prompt),
        ImageModelKind::Krea2 => run_krea2_image(options, &root, &prompt),
    }
}

fn main() -> ExitCode {
    vesperforge::signal::install();
    match parse_command(env::args_os().skip(1)).and_then(|command| match command {
        Command::Run(options) => run(options),
        Command::Help => {
            print!("{HELP}");
            Ok(())
        }
        Command::Version => {
            println!("vesperforge-image {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if vesperforge::signal::interrupted()
                || e.downcast_ref::<vesperforge::signal::Interrupted>().is_some()
                || e.downcast_ref::<io::Error>()
                    .is_some_and(|err| err.kind() == io::ErrorKind::Interrupted)
            {
                return ExitCode::from(130);
            }
            eprintln!("vesperforge-image: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgm_uniform_includes_full_noise_and_terminal_zero() {
        let schedule = sigmas(50, 5.0);
        assert_eq!(schedule.len(), 51);
        assert_eq!(schedule[0], 1.0);
        assert_eq!(schedule[50], 0.0);
        assert!(schedule.windows(2).all(|pair| pair[0] > pair[1]));
        assert!((schedule[1] - 0.995956).abs() < 1e-5);
    }

    #[test]
    fn default_auto_and_fast_stay_lossless_without_experimental_opt_in() {
        let auto_opts = parse(["--prompt", "test", "--output", "a.png"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert_eq!(auto_opts.precision, None);
        assert!(!auto_opts.experimental_d1c);
        assert!(auto_opts.cache_delta.is_none());

        let fast_opts = parse(
            ["--prompt", "test", "--output", "a.png", "--precision", "fast"].map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(fast_opts.precision, Some(DenoisePrecision::Fast));
        assert!(!fast_opts.experimental_d1c);
        assert!(fast_opts.cache_delta.is_none());

        let exp_opts = parse(
            [
                "--prompt",
                "test",
                "--output",
                "a.png",
                "--precision",
                "auto",
                "--experimental-d1c-bf16",
            ]
            .map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert!(exp_opts.experimental_d1c);
    }

    #[test]
    fn parses_repeatable_lora_and_custom_sigmas() {
        let opts = parse(
            [
                "--prompt",
                "test",
                "--output",
                "out.png",
                "--lora",
                "distill.safetensors",
                "--lora",
                "style.safetensors:0.75",
                "--lora",
                "slider.safetensors:-0.5",
                "--lora-strict",
                "--sigmas",
                "1.0,0.91,0.717,0.024,0.0",
            ]
            .map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(opts.loras.len(), 3);
        assert_eq!(opts.loras[0].path, "distill.safetensors");
        assert_eq!(opts.loras[0].scale, 1.0);
        assert_eq!(opts.loras[1].path, "style.safetensors");
        assert_eq!(opts.loras[1].scale, 0.75);
        assert_eq!(opts.loras[2].path, "slider.safetensors");
        assert_eq!(opts.loras[2].scale, -0.5);
        assert!(opts.lora_strict);
        assert_eq!(
            opts.sigmas_override.as_deref(),
            Some(&[1.0, 0.91, 0.717, 0.024, 0.0][..])
        );
    }

    #[test]
    fn parses_h3_noise_and_dump_stages_and_rejects_cross_model_flags() {
        let opts = parse(
            [
                "--model-root",
                "/tmp/MiniMax-H3-Image",
                "--prompt",
                "test",
                "--output",
                "out.png",
                "--noise",
                "init.safetensors",
                "--dump-stages",
                "/tmp/stages",
                "--dry-run",
            ]
            .map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(opts.noise.as_deref(), Some(Path::new("init.safetensors")));
        assert_eq!(opts.dump_stages.as_deref(), Some(Path::new("/tmp/stages")));
        assert!(opts.dry_run);
        assert!(validate_h3_options(&opts).is_ok());
        assert!(validate_moss_options(&opts).is_err());

        // Legacy alias --noise-file is removed.
        assert!(
            parse(["--prompt", "test", "--noise-file", "init.safetensors"].map(OsString::from))
                .is_err()
        );

        let rejected_h3_cases: &[&[&str]] = &[
            &["--steps", "20"],
            &["--cfg", "3"],
            &["--shift", "5"],
            &["--negative", "blurry"],
            &["--precision", "exact"],
            &["--sampler", "unipc"],
            &["--sampler", "euler"],
            &["--sampler", "er_sde"],
            &["--schedule", "simple"],
            &["--t5-tokenizer", "t5.json"],
            &["--variant", "turbo"],
            &["--moss-route", "paired"],
            &["--skip-uncond-layer", "22"],
            &["--dump", "x.st"],
            &["--experimental-d1c-bf16"],
            &["--d1c-fp32-edge-steps", "2"],
            &["--fast-cache-delta", "0.05"],
            &["--sigmas", "1.0,0.5,0.0"],
            &["--queue", "jobs.json"],
            &["--lora", "style.safetensors"],
            &["--lora-strict"],
        ];
        for extra in rejected_h3_cases {
            let mut argv: Vec<OsString> = vec!["--prompt".into(), "test".into()];
            argv.extend(extra.iter().map(OsString::from));
            let parsed = parse(argv).unwrap().unwrap();
            assert!(
                validate_h3_options(&parsed).is_err(),
                "expected H3 to reject {extra:?}"
            );
        }
    }

    #[test]
    fn moss_tokenizer_directory_resolves_to_tokenizer_json() {
        let dir = env::temp_dir().join(format!("vf-img-tok-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let resolved = resolve_moss_tokenizer_path(Some(dir.clone()), Path::new("/unused"));
        assert_eq!(resolved, dir.join("tokenizer.json"));
        let explicit_file = dir.join("custom.json");
        assert_eq!(
            resolve_moss_tokenizer_path(Some(explicit_file.clone()), Path::new("/unused")),
            explicit_file
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_missing_model_root_fails_closed() {
        let missing = env::temp_dir().join(format!("vf-missing-root-{}", std::process::id()));
        let _ = fs::remove_dir_all(&missing);
        let err = resolve_model_root(Some(&missing)).unwrap_err().to_string();
        assert!(err.contains("Model root does not exist"), "unexpected: {err}");
    }

    #[test]
    fn sampler_option_defaults_to_euler_even_with_lora_or_custom_sigmas() {
        let base = parse(
            [
                "--prompt",
                "test",
                "--output",
                "out.png",
                "--lora",
                "style.safetensors",
                "--sigmas",
                "1.0,0.5,0.0",
            ]
            .map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(base.sampler, None);

        let unipc = parse(
            ["--prompt", "test", "--output", "out.png", "--sampler", "UniPC"].map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(unipc.sampler, Some(CliSampler::UniPc));

        let euler = parse(
            ["--prompt", "test", "--output", "out.png", "--sampler", "EULER"].map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(euler.sampler, Some(CliSampler::Euler));

        let ersde = parse(
            ["--prompt", "test", "--output", "out.png", "--sampler", "er_sde"].map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(ersde.sampler, Some(CliSampler::ErSde3));

        assert!(
            parse(["--prompt", "test", "--sampler", "dpmpp"].map(OsString::from)).is_err()
        );
        assert!(
            parse(["--prompt", "test", "--schedule", "karras"].map(OsString::from)).is_err()
        );
        assert!(parse(["--prompt", "test", "--sigmas", ""].map(OsString::from)).is_err());
        assert!(
            parse(["--prompt", "test", "--sigmas", "1.0,0.5,0.6,0.0"].map(OsString::from))
                .is_err()
        );
        assert!(
            parse(["--prompt", "test", "--sigmas", "1.0,-0.2,0.0"].map(OsString::from)).is_err()
        );
    }

    #[test]
    fn parses_anima_flags_and_rejects_cross_model_flags() {
        let opts = parse(
            [
                "--model-root",
                "/tmp/Anima-Base-v1.0-Diffusers",
                "--t5-tokenizer",
                "/tmp/t5_tokenizer/tokenizer.json",
                "--prompt",
                "anime sky",
                "--negative",
                "blurry",
                "--steps",
                "10",
                "--cfg",
                "4.0",
                "--shift",
                "3.0",
                "--sampler",
                "er_sde",
                "--schedule",
                "linspace",
                "--lora",
                "turbo.safetensors:0.8",
                "--dump-stages",
                "/tmp/anima-stages",
                "--output",
                "out.png",
            ]
            .map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(opts.sampler, Some(CliSampler::ErSde3));
        assert_eq!(opts.schedule, Some(FlowSchedule::Linspace));
        assert_eq!(
            opts.t5_tokenizer.as_deref(),
            Some(Path::new("/tmp/t5_tokenizer/tokenizer.json"))
        );
        assert!(validate_anima_options(&opts).is_ok());
        assert!(validate_moss_options(&opts).is_err());
        assert!(validate_h3_options(&opts).is_err());

        let rejected_anima_cases: &[&[&str]] = &[
            &["--queue", "jobs.json"],
            &["--precision", "fast"],
            &["--variant", "raw"],
            &["--sampler", "unipc"],
            &["--moss-route", "paired"],
            &["--skip-uncond-layer", "5"],
            &["--dump", "x.st"],
            &["--experimental-d1c-bf16"],
            &["--d1c-fp32-edge-steps", "2"],
            &["--fast-cache-delta", "0.05"],
            &["--sigmas", "1.0,0.5,0.0"],
        ];
        for extra in rejected_anima_cases {
            let mut argv: Vec<OsString> = vec!["--prompt".into(), "test".into()];
            argv.extend(extra.iter().map(OsString::from));
            let parsed = parse(argv).unwrap().unwrap();
            assert!(
                validate_anima_options(&parsed).is_err(),
                "expected Anima to reject {extra:?}"
            );
        }
    }

    #[test]
    fn single_file_model_root_is_accepted() {
        let path = env::temp_dir().join(format!("vf-single-root-{}.safetensors", std::process::id()));
        fs::write(&path, b"stub").unwrap();
        let resolved = resolve_model_root(Some(&path)).unwrap();
        assert_eq!(resolved, path);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn parses_krea2_flags_and_rejects_cross_model_flags() {
        let opts = parse(
            [
                "--model-root",
                "/tmp/Krea-2",
                "--variant",
                "turbo",
                "--prompt",
                "coastal lighthouse at dawn",
                "--negative",
                "blurry",
                "--steps",
                "8",
                "--cfg",
                "1.0",
                "--sampler",
                "er_sde",
                "--lora",
                "darkbrush.safetensors:0.75",
                "--dump-stages",
                "/tmp/krea2-stages",
                "--output",
                "out.png",
            ]
            .map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(opts.variant, Some(Krea2Variant::Turbo));
        assert_eq!(opts.sampler, Some(CliSampler::ErSde3));
        assert!(validate_krea2_cli_options(&opts).is_ok());
        assert!(validate_moss_options(&opts).is_err());
        assert!(validate_h3_options(&opts).is_err());
        assert!(validate_anima_options(&opts).is_err());

        let rejected_krea2_cases: &[&[&str]] = &[
            &["--queue", "jobs.json"],
            &["--precision", "fast"],
            &["--sampler", "unipc"],
            &["--moss-route", "paired"],
            &["--skip-uncond-layer", "5"],
            &["--dump", "x.st"],
            &["--experimental-d1c-bf16"],
            &["--d1c-fp32-edge-steps", "2"],
            &["--fast-cache-delta", "0.05"],
            &["--sigmas", "1.0,0.5,0.0"],
            &["--t5-tokenizer", "t5.json"],
            &["--schedule", "simple"],
            &["--shift", "3.0"],
        ];
        for extra in rejected_krea2_cases {
            let mut argv: Vec<OsString> = vec!["--prompt".into(), "test".into()];
            argv.extend(extra.iter().map(OsString::from));
            let parsed = parse(argv).unwrap().unwrap();
            assert!(
                validate_krea2_cli_options(&parsed).is_err(),
                "expected Krea 2 to reject {extra:?}"
            );
        }
        assert!(
            parse(["--prompt", "test", "--variant", "unknown"].map(OsString::from)).is_err()
        );
    }

    #[test]
    fn parses_version_and_overwrite_flags() {
        assert!(matches!(
            parse_command(["--version"].map(OsString::from)).unwrap(),
            Command::Version
        ));
        assert!(matches!(
            parse_command(["-V"].map(OsString::from)).unwrap(),
            Command::Version
        ));
        let opts = parse(["--prompt", "test", "-f", "--output", "out.png"].map(OsString::from))
            .unwrap()
            .unwrap();
        assert!(opts.overwrite);
        let opts_long =
            parse(["--prompt", "test", "--overwrite", "--output", "out.png"].map(OsString::from))
                .unwrap()
                .unwrap();
        assert!(opts_long.overwrite);
    }

    #[test]
    fn prepare_output_path_creates_parent_and_guards_existing_files() {
        let dir = env::temp_dir().join(format!("vf-img-out-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let nested = dir.join("sub").join("image.png");
        prepare_output_path(&nested, false).unwrap();
        assert!(dir.join("sub").is_dir());

        fs::write(&nested, b"existing").unwrap();
        assert!(prepare_output_path(&nested, false).is_err());
        assert!(prepare_output_path(&nested, true).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn temp_output_guard_commits_atomically_and_cleans_uncommitted_files() {
        let dir = env::temp_dir().join(format!("vf-img-guard-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dst = dir.join("out.png");

        // Uncommitted guard removes its .partial.*.png file on drop.
        {
            let guard = TempOutputGuard::new(&dst).unwrap();
            let tmp = guard.tmp_path().to_path_buf();
            assert!(tmp.file_name().unwrap().to_str().unwrap().starts_with(".out.png.partial."));
            assert!(tmp.extension().is_some_and(|e| e == "png"));
            fs::write(&tmp, b"partial").unwrap();
            assert!(tmp.exists());
        }
        assert!(fs::read_dir(&dir).unwrap().next().is_none());

        // Atomic create succeeds when destination is absent.
        let guard = TempOutputGuard::new(&dst).unwrap();
        fs::write(guard.tmp_path(), b"first").unwrap();
        guard.commit(false).unwrap();
        assert_eq!(fs::read(&dst).unwrap(), b"first");

        // Without overwrite, hard_link fails atomically and preserves existing destination.
        let racing = TempOutputGuard::new(&dst).unwrap();
        let racing_tmp = racing.tmp_path().to_path_buf();
        fs::write(&racing_tmp, b"second").unwrap();
        assert!(racing.commit(false).is_err());
        assert!(!racing_tmp.exists());
        assert_eq!(fs::read(&dst).unwrap(), b"first");

        // With overwrite, rename replaces atomically.
        let replace = TempOutputGuard::new(&dst).unwrap();
        fs::write(replace.tmp_path(), b"third").unwrap();
        replace.commit(true).unwrap();
        assert_eq!(fs::read(&dst).unwrap(), b"third");

        // When hard_link returns Unsupported (e.g., exFAT/SMB), exclusive placeholder + rename
        // still writes cleanly when absent and refuses to overwrite when present.
        let unsupported_src = dir.join("unsupported-src.png");
        let unsupported_dst = dir.join("unsupported-dst.png");
        fs::write(&unsupported_src, b"fallback-bytes").unwrap();
        commit_without_overwrite(
            &unsupported_src,
            &unsupported_dst,
            Err(io::Error::new(io::ErrorKind::Unsupported, "no hard links")),
        )
        .unwrap();
        assert_eq!(fs::read(&unsupported_dst).unwrap(), b"fallback-bytes");
        assert!(!unsupported_src.exists());

        let race_src = dir.join("race-src.png");
        fs::write(&race_src, b"new-bytes").unwrap();
        let err = commit_without_overwrite(
            &race_src,
            &unsupported_dst,
            Err(io::Error::new(io::ErrorKind::Unsupported, "no hard links")),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("Output file already exists"), "unexpected: {err}");
        assert_eq!(fs::read(&unsupported_dst).unwrap(), b"fallback-bytes");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_queue_dry_run_skips_mkdir_and_checks_directory_targets() {
        let dir = env::temp_dir().join(format!("vf-img-queue-dry-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let missing_parent = dir.join("never").join("created");
        let queue_path = dir.join("queue.json");
        let out_a = missing_parent.join("a.png");
        let out_b = missing_parent.join("sub").join("..").join("a.png");
        let single_queue = serde_json::json!([{"output": out_a, "seed": 1}]);
        fs::write(&queue_path, single_queue.to_string()).unwrap();

        read_queue(&queue_path, false, true).unwrap();
        assert!(!dir.join("never").exists(), "dry-run must not create output parents");

        // Duplicate canonical paths across non-existent parents are still rejected in dry-run.
        let dup_queue = serde_json::json!([
            {"output": out_a, "seed": 1},
            {"output": out_b, "seed": 2}
        ]);
        fs::write(&queue_path, dup_queue.to_string()).unwrap();
        assert!(read_queue(&queue_path, false, true).is_err());
        assert!(!dir.join("never").exists());

        // Existing directory outputs fail upfront even when overwrite is true.
        let existing_dir = dir.join("existing-dir");
        fs::create_dir_all(&existing_dir).unwrap();
        let dir_queue = serde_json::json!([{"output": existing_dir, "seed": 1}]);
        fs::write(&queue_path, dir_queue.to_string()).unwrap();
        let err = read_queue(&queue_path, true, true)
            .err()
            .expect("directory output must fail")
            .to_string();
        assert!(err.contains("Output path is a directory"), "unexpected: {err}");

        // Non-dry-run creates missing parents and rejects existing files when !overwrite.
        let real_queue = serde_json::json!([{"output": out_a, "seed": 1}]);
        fs::write(&queue_path, real_queue.to_string()).unwrap();
        read_queue(&queue_path, false, false).unwrap();
        assert!(missing_parent.is_dir());
        fs::write(&out_a, b"done").unwrap();
        assert!(read_queue(&queue_path, false, false).is_err());
        read_queue(&queue_path, true, false).unwrap();

        let _ = fs::remove_dir_all(&dir);
    }
}
