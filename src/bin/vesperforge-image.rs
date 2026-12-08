use std::collections::HashSet;
use std::error::Error;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use std::{env, fs};

use serde::Deserialize;
use serde_json::{Value, json};
use tokenizers::Tokenizer;
use vesperforge::h3_cond::tokenize_h3_prompt_from_path;
use vesperforge::h3_image::{
    H3_PDD_SIGMAS, H3ImageRequest, ImageModelKind, detect_image_checkpoint, generate_h3_image,
    h3_pdd_schedule, resolve_h3_paths,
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

Auto-detects MOSS-Image and MiniMax-H3-Image checkpoints from --model-root or
component paths.

  --model-root DIR     Model root directory (default: ~/models/MOSS-Image)
  --transformer PATH   Denoiser weights file (MOSS) or Diffusers transformer dir (H3-Image)
  --text-encoder PATH  Text encoder file (MOSS) or Diffusers text_encoder dir (H3-Image)
  --vae PATH           VAE weights file (MOSS) or Diffusers vae dir (H3-Image)
  --tokenizer PATH     Tokenizer JSON file or tokenizer directory
  --prompt TEXT        Prompt text
  --negative TEXT      Negative prompt for MOSS-Image (default: empty)
  --width N            Width in pixels (multiple of 16 for MOSS, 32 for H3-Image, default: 1024)
  --height N           Height in pixels (multiple of 16 for MOSS, 32 for H3-Image, default: 1024)
  --steps N            Denoising steps for MOSS-Image (default: 50, H3-Image uses 6-step PDD)
  --sampler NAME       Sampler for MOSS-Image: euler (default) or unipc
  --cfg N              Classifier-free guidance for MOSS-Image (default: 3)
  --shift N            Flow shift for MOSS-Image (default: 5)
  --seed N             Native noise seed (default: 42)
  --sigmas LIST        Custom comma-separated sigma schedule from 1.0 to 0.0 (MOSS-Image)
  --noise FILE         Use a float32 noise tensor (.safetensors or raw f32 binary)
  --dump FILE          Save MOSS-Image intermediate tensors
  --dump-stages DIR    Save MiniMax-H3-Image per-stage tensors for parity verification
  --queue FILE         Render a JSON array of {output, seed, noise?} jobs serially (MOSS-Image)
  --moss-route ROUTE   Select sequential, paired or paired-precast (MOSS-Image)
  --precision MODE     auto (default, prescaled FP16 on MOSS-Image), exact, or fast
  --experimental-d1c-bf16  Opt in to uncertified BF16 block projections (MOSS-Image)
  --d1c-fp32-edge-steps N  Use FP32 projections for the first and last N steps (default: 0)
  --fast-cache-delta N  Opt in to experimental Newton step cache when RMS delta <= N (fast only)
  --lora PATH[:SCALE]  Apply a SafeTensors LoRA adapter in FP32 (MOSS-Image, repeatable)
  --lora-strict        Fail on any unknown or unsupported LoRA tensor key (default)
  --skip-uncond-layer N  Skip one zero-based denoiser block in the negative pass (MOSS-Image)
  --dry-run            Validate options and return token IDs plus the sigma schedule
  -h, --help           Print this help
";

#[derive(Default)]
struct Options {
    root: Option<PathBuf>,
    transformer: Option<PathBuf>,
    text_encoder: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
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
    sampler: Option<MossSampler>,
    fp32_edge_steps: Option<usize>,
    cache_delta: Option<f32>,
    experimental_d1c: bool,
    dry_run: bool,
    sigmas_override: Option<Vec<f32>>,
    loras: Vec<MossLoraLayer>,
    lora_strict: bool,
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

fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Option<Options>> {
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
            "-h" | "--help" => return Ok(None),
            "--model-root" => options.root = Some(PathBuf::from(value()?)),
            "--transformer" => options.transformer = Some(PathBuf::from(value()?)),
            "--text-encoder" => options.text_encoder = Some(PathBuf::from(value()?)),
            "--tokenizer" => options.tokenizer = Some(PathBuf::from(value()?)),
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
            "--sampler" => options.sampler = Some(MossSampler::parse(&text()?)?),
            "--d1c-fp32-edge-steps" => options.fp32_edge_steps = Some(text()?.parse()?),
            "--fast-cache-delta" => options.cache_delta = Some(text()?.parse()?),
            "--experimental-d1c-bf16" => options.experimental_d1c = true,
            "--sigmas" => options.sigmas_override = Some(parse_sigmas_arg(&text()?)?),
            "--lora" => options.loras.push(parse_lora_arg(&text()?)?),
            "--lora-strict" => options.lora_strict = true,
            "--dry-run" => options.dry_run = true,
            _ => return Err(format!("Unknown option {flag}. See --help.").into()),
        }
    }
    Ok(Some(options))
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

fn read_queue(path: &Path) -> Result<Vec<QueueImage>> {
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
        let directory = parent.unwrap_or_else(|| Path::new(".")).canonicalize()?;
        if !directory.is_dir() {
            return Err("The queue output parent must be a directory".into());
        }
        let output = directory.join(filename);
        if output.symlink_metadata().is_ok() || !outputs.insert(output) {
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
        return Err("--dump-stages is only supported for MiniMax-H3-Image".into());
    }
    Ok(())
}

fn run_h3_image(options: Options, root: &Path, prompt: &str) -> Result<()> {
    validate_h3_options(&options)?;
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

    let output = options
        .output
        .as_ref()
        .ok_or("Pass a PNG path with --output")?;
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

    let req = H3ImageRequest {
        text_encoder: &paths.text_encoder,
        transformer: &paths.transformer,
        vae: &paths.vae,
        output,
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
    let denoise = DenoiseOptions {
        route: options.route.unwrap_or(DenoiseRoute::Environment),
        precision,
        fp32_edge_steps,
        cache_delta: options.cache_delta,
        experimental_d1c: options.experimental_d1c || options.cache_delta.is_some(),
        sampler: options.sampler.unwrap_or(MossSampler::Euler),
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
    let queue = options.queue.as_deref().map(read_queue).transpose()?;
    if queue.is_some()
        && (options.output.is_some()
            || options.seed.is_some()
            || options.noise.is_some()
            || options.dump.is_some())
    {
        return Err("Set each queue output, seed and noise in the queue file. The queue does not support --dump.".into());
    }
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
    let output = first
        .map(|image| &image.output)
        .or(options.output.as_ref())
        .ok_or("Pass a PNG path with --output or use --queue")?;
    let transformer = options
        .transformer
        .unwrap_or_else(|| root.join("DiffusionModels/moss_image_sft_bf16.safetensors"));
    let text_encoder = options
        .text_encoder
        .unwrap_or_else(|| root.join("TextEncoders/qwen3.5_9b_bf16.safetensors"));
    let vae = options
        .vae
        .unwrap_or_else(|| root.join("VAE/flux2-vae.safetensors"));
    for path in [&transformer, &text_encoder, &vae]
        .into_iter()
        .chain(options.noise.iter())
    {
        if !path.is_file() {
            return Err(format!("Missing input {}", path.display()).into());
        }
    }
    let started = Instant::now();
    let input = ImageRequest {
        transformer: &transformer,
        text_encoder: &text_encoder,
        vae: &vae,
        output,
        noise: first.map_or(options.noise.as_deref(), |image| image.noise.as_deref()),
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
    if let Some(queue) = &queue {
        let followups: Vec<_> = queue[1..]
            .iter()
            .map(|image| ImageOutput {
                output: &image.output,
                noise: image.noise.as_deref(),
                dump: None,
                seed: image.seed,
            })
            .collect();
        let receipts =
            generate_with_options_and_loras(&input, &followups, denoise, &options.loras)?;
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

    let receipts = generate_with_options_and_loras(&input, &[], denoise, &options.loras)?;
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

fn resolve_moss_tokenizer_path(explicit: Option<PathBuf>, root: &Path) -> PathBuf {
    match explicit {
        Some(path) if path.is_dir() => path.join("tokenizer.json"),
        Some(path) => path,
        None => root.join("DiffusionModels/MOSS-Image-SFT/tokenizer/tokenizer.json"),
    }
}

fn resolve_model_root(explicit: Option<&Path>) -> Result<PathBuf> {
    match explicit {
        Some(root) => {
            if !root.is_dir() {
                return Err(format!(
                    "Model root does not exist or is not a directory: {}",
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
    let root = resolve_model_root(options.root.as_deref())?;
    let kind = detect_image_checkpoint(
        &root,
        options.transformer.as_deref(),
        options.text_encoder.as_deref(),
        options.vae.as_deref(),
    );
    match kind {
        ImageModelKind::MinimaxH3Image => run_h3_image(options, &root, &prompt),
        ImageModelKind::MossImage => run_moss_image(options, &root, &prompt),
    }
}

fn main() -> ExitCode {
    match parse(env::args_os().skip(1)).and_then(|options| match options {
        Some(options) => run(options),
        None => {
            print!("{HELP}");
            Ok(())
        }
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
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
        assert_eq!(unipc.sampler, Some(MossSampler::UniPc));

        let euler = parse(
            ["--prompt", "test", "--output", "out.png", "--sampler", "EULER"].map(OsString::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(euler.sampler, Some(MossSampler::Euler));

        assert!(
            parse(["--prompt", "test", "--sampler", "dpmpp"].map(OsString::from)).is_err()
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
}
