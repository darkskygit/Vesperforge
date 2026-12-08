//! Compact Qwen3-VL chat-template tokenization, shifted schedule planning,
//! and native FFI driver for Krea 2 (`Raw` and `Turbo`).
//! Prompt template reference: huggingface/diffusers Krea2Pipeline (Apache-2.0).

use std::error::Error;
use std::ffi::{CString, c_char, c_int};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;

use serde::Serialize;
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use crate::image_flow::{
    ErSde3Coeffs, FlowSampler, KREA2_MAX_SEQ_LEN, KREA2_TURBO_MU, er_sde3_step_coeffs,
    krea2_dynamic_mu, krea2_sigmas,
};
use crate::image_manifest::{ImageModelKind, Krea2Paths, Krea2Variant};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const KREA2_MIN_DIM: u32 = 16;
pub const KREA2_MAX_DIM: u32 = 4096;
pub const KREA2_PREFIX_DROP: usize = 34;
pub const KREA2_MAX_USER_TOKENS: usize = 473;
pub const KREA2_SUFFIX_TOKENS: usize = 5;
pub const KREA2_MAX_TEXT_TOKENS: usize =
    KREA2_PREFIX_DROP + KREA2_MAX_USER_TOKENS + KREA2_SUFFIX_TOKENS;

pub const KREA2_RAW_DEFAULT_STEPS: usize = 52;
pub const KREA2_RAW_DEFAULT_CFG: f32 = 4.5;
pub const KREA2_TURBO_DEFAULT_STEPS: usize = 8;
pub const KREA2_TURBO_DEFAULT_CFG: f32 = 1.0;

pub const KREA2_PROMPT_PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
pub const KREA2_PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// Compact Qwen3-VL token sequence `[34 sys | user (<=473) | 5 suffix]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Krea2PromptTokens {
    pub ids: Vec<u32>,
    pub prefix_drop: usize,
    pub user_token_count: usize,
}

/// LoRA adapter path and merge scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Krea2LoraSpec {
    pub path: PathBuf,
    pub scale: f32,
}

/// Generation options for Krea 2.
#[derive(Clone, Debug, PartialEq)]
pub struct Krea2Options {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub cfg: f32,
    pub sampler: FlowSampler,
    pub variant: Krea2Variant,
    pub seed: u64,
    pub noise: Option<PathBuf>,
    pub dump_stages: Option<PathBuf>,
    pub loras: Vec<Krea2LoraSpec>,
}

impl Krea2Options {
    /// Returns default generation options for the requested Krea 2 variant.
    pub fn for_variant(variant: Krea2Variant) -> Self {
        let (steps, cfg) = match variant {
            Krea2Variant::Raw => (KREA2_RAW_DEFAULT_STEPS, KREA2_RAW_DEFAULT_CFG),
            Krea2Variant::Turbo => (KREA2_TURBO_DEFAULT_STEPS, KREA2_TURBO_DEFAULT_CFG),
        };
        Self {
            width: 1024,
            height: 1024,
            steps,
            cfg,
            sampler: FlowSampler::Euler,
            variant,
            seed: 42,
            noise: None,
            dump_stages: None,
            loras: Vec::new(),
        }
    }
}

impl Default for Krea2Options {
    fn default() -> Self {
        Self::for_variant(Krea2Variant::Raw)
    }
}

/// High-level generation request for `generate_krea2_image`.
pub struct Krea2Request<'a> {
    pub paths: &'a Krea2Paths,
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub output: &'a Path,
    pub options: &'a Krea2Options,
}

/// Timing, guidance, and quantization receipt returned by `generate_krea2_image`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Krea2Receipt {
    pub model: String,
    pub variant: String,
    pub layout: String,
    pub output: PathBuf,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub sampler: String,
    pub cfg: f32,
    pub krea_guidance_scale: f32,
    pub mu: f32,
    pub seed: u64,
    pub encode_seconds: f64,
    pub denoise_seconds: f64,
    pub decode_seconds: f64,
    pub total_seconds: f64,
    pub dit_layers: i32,
    pub text_layers: i32,
    pub quantized_dit_layers: i32,
    pub quantized_text_layers: i32,
}

#[repr(C)]
struct NativeKrea2Lora {
    path: *const c_char,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeKrea2ErSde3StepCoeffs {
    x_scale: f32,
    d0_scale: f32,
    d1_scale: f32,
    d2_scale: f32,
    noise_scale: f32,
}

impl From<ErSde3Coeffs> for NativeKrea2ErSde3StepCoeffs {
    fn from(c: ErSde3Coeffs) -> Self {
        Self {
            x_scale: c.x_scale,
            d0_scale: c.d0_scale,
            d1_scale: c.d1_scale,
            d2_scale: c.d2_scale,
            noise_scale: c.noise_scale,
        }
    }
}

#[repr(C)]
struct NativeKrea2Request {
    text_encoder: *const c_char,
    transformer: *const c_char,
    vae: *const c_char,
    output: *const c_char,
    noise_path: *const c_char,
    dump_stages_dir: *const c_char,
    pos_ids: *const u32,
    pos_ids_len: usize,
    pos_prefix_drop: usize,
    neg_ids: *const u32,
    neg_ids_len: usize,
    neg_prefix_drop: usize,
    sigmas: *const f32,
    sigmas_len: usize,
    er_sde3_coeffs: *const NativeKrea2ErSde3StepCoeffs,
    er_sde3_len: usize,
    loras: *const NativeKrea2Lora,
    loras_len: usize,
    width: u32,
    height: u32,
    steps: u32,
    sampler_kind: u32,
    krea_guidance_scale: f32,
    seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeKrea2Receipt {
    encode_seconds: f64,
    denoise_seconds: f64,
    decode_seconds: f64,
    total_seconds: f64,
    dit_layers: i32,
    text_layers: i32,
    quantized_dit_layers: i32,
    quantized_text_layers: i32,
}

unsafe extern "C" {
    fn vf_krea2_generate(
        req: *const NativeKrea2Request,
        receipt: *mut NativeKrea2Receipt,
        error: *mut c_char,
        error_cap: usize,
    ) -> c_int;
}

/// Loads `tokenizer.json` for Qwen3-VL-4B from a file or tokenizer directory.
pub fn load_krea2_tokenizer(path: &Path) -> Result<Tokenizer> {
    let file = if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_path_buf()
    };
    Tokenizer::from_file(&file)
        .map_err(|e| format!("Load Krea 2 tokenizer {}: {e}", file.display()).into())
}

fn configure_user_truncation(tokenizer: &mut Tokenizer, max_length: usize) -> Result<()> {
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
            direction: TruncationDirection::Right,
        }))
        .map_err(|e| format!("Configure Krea 2 tokenizer truncation to {max_length}: {e}"))?;
    Ok(())
}

/// Encodes a prompt into the compact Qwen3-VL chat template `[34 sys | user (<=473) | 5 suffix]`.
pub fn encode_krea2_prompt(tokenizer: &Tokenizer, prompt: &str) -> Result<Krea2PromptTokens> {
    let mut base = tokenizer.clone();
    base.with_padding(None);
    let _ = base.with_truncation(None);

    let prefix_enc = base
        .encode(KREA2_PROMPT_PREFIX, false)
        .map_err(|e| format!("Encode Krea 2 prompt prefix: {e}"))?;
    let prefix_ids = prefix_enc.get_ids();
    if prefix_ids.len() != KREA2_PREFIX_DROP {
        return Err(format!(
            "Expected {KREA2_PREFIX_DROP} prefix tokens for Qwen3-VL template, got {}",
            prefix_ids.len()
        )
        .into());
    }

    let suffix_enc = base
        .encode(KREA2_PROMPT_SUFFIX, false)
        .map_err(|e| format!("Encode Krea 2 prompt suffix: {e}"))?;
    let suffix_ids = suffix_enc.get_ids();
    if suffix_ids.len() != KREA2_SUFFIX_TOKENS {
        return Err(format!(
            "Expected {KREA2_SUFFIX_TOKENS} suffix tokens for Qwen3-VL template, got {}",
            suffix_ids.len()
        )
        .into());
    }

    let body_ids = if prompt.is_empty() {
        prefix_ids.to_vec()
    } else {
        let mut combined_tok = tokenizer.clone();
        configure_user_truncation(
            &mut combined_tok,
            KREA2_PREFIX_DROP + KREA2_MAX_USER_TOKENS,
        )?;
        let combined = format!("{KREA2_PROMPT_PREFIX}{prompt}");
        let enc = combined_tok
            .encode(combined.as_str(), false)
            .map_err(|e| format!("Encode Krea 2 prompt: {e}"))?;
        let ids = enc.get_ids().to_vec();
        if ids.len() < KREA2_PREFIX_DROP {
            return Err(format!(
                "Krea 2 combined prompt shorter than {KREA2_PREFIX_DROP} prefix tokens: got {}",
                ids.len()
            )
            .into());
        }
        if ids.len() > KREA2_PREFIX_DROP + KREA2_MAX_USER_TOKENS {
            return Err(format!(
                "Krea 2 combined prompt exceeded {} tokens: got {}",
                KREA2_PREFIX_DROP + KREA2_MAX_USER_TOKENS,
                ids.len()
            )
            .into());
        }
        ids
    };

    let user_token_count = body_ids.len() - KREA2_PREFIX_DROP;
    let mut ids = Vec::with_capacity(body_ids.len() + KREA2_SUFFIX_TOKENS);
    ids.extend_from_slice(&body_ids);
    ids.extend_from_slice(suffix_ids);

    Ok(Krea2PromptTokens {
        ids,
        prefix_drop: KREA2_PREFIX_DROP,
        user_token_count,
    })
}

/// Validates Krea 2 options and returns the offset-1.0 guidance scale `(cfg - 1.0).max(0.0)`.
pub fn validate_krea2_options(options: &Krea2Options) -> Result<f32> {
    if [options.width, options.height]
        .into_iter()
        .any(|n| !(KREA2_MIN_DIM..=KREA2_MAX_DIM).contains(&n) || n % 16 != 0)
    {
        return Err(
            "Krea 2 width and height must be multiples of 16 from 16 to 4096".into(),
        );
    }
    if options.steps == 0 || options.steps > u32::MAX as usize {
        return Err("Krea 2 steps must be at least 1".into());
    }
    if !options.cfg.is_finite() || options.cfg < 1.0 {
        return Err(format!(
            "Krea 2 --cfg must be finite and >= 1.0 (krea_guidance_scale = cfg - 1.0), got {}",
            options.cfg
        )
        .into());
    }
    for lora in &options.loras {
        if !lora.scale.is_finite() {
            return Err(format!(
                "Krea 2 LoRA scale must be finite for {}",
                lora.path.display()
            )
            .into());
        }
    }
    Ok((options.cfg - 1.0).max(0.0))
}

/// Computes `(mu, sigmas)` for Krea 2 `Raw` (dynamic `mu` with `max_seq_len = 6400`) or
/// `Turbo` (fixed `mu = 1.15`).
pub fn compute_krea2_schedule(options: &Krea2Options) -> Result<(f32, Vec<f32>)> {
    validate_krea2_options(options)?;
    let mu = match options.variant {
        Krea2Variant::Turbo => KREA2_TURBO_MU,
        Krea2Variant::Raw => {
            let patch_count =
                ((options.width as usize) / 16) * ((options.height as usize) / 16);
            krea2_dynamic_mu(patch_count, KREA2_MAX_SEQ_LEN)
        }
    };
    let sigmas =
        krea2_sigmas(options.steps, mu).map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;
    Ok((mu, sigmas))
}

fn c_path(path: &Path) -> Result<CString> {
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

fn c_error_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn build_er_sde3_step_coeffs(sigmas: &[f32]) -> Vec<NativeKrea2ErSde3StepCoeffs> {
    let steps = sigmas.len().saturating_sub(1);
    let mut out = Vec::with_capacity(steps);
    for k in 0..steps {
        let recent = match k {
            0 => [0.0f32; 2],
            1 => [sigmas[0], 0.0f32],
            _ => [sigmas[k - 1], sigmas[k - 2]],
        };
        let prev = &recent[..k.min(2)];
        let coeffs = er_sde3_step_coeffs(sigmas[k], sigmas[k + 1], prev);
        out.push(NativeKrea2ErSde3StepCoeffs::from(coeffs));
    }
    out
}

/// Runs the staged sequential Krea 2 pipeline natively on Apple MLX.
pub fn generate_krea2_image(request: &Krea2Request<'_>) -> Result<Krea2Receipt> {
    let krea_guidance_scale = validate_krea2_options(request.options)?;
    let (mu, sigmas) = compute_krea2_schedule(request.options)?;

    if let Some(noise) = request.options.noise.as_deref() {
        if !noise.is_file() {
            return Err(format!("Missing Krea 2 noise file {}", noise.display()).into());
        }
    }
    for lora in &request.options.loras {
        if !lora.path.is_file() {
            return Err(format!("Missing Krea 2 LoRA file {}", lora.path.display()).into());
        }
    }

    let (sampler_kind, er_sde3_coeffs) = match request.options.sampler {
        FlowSampler::Euler => (0u32, Vec::new()),
        FlowSampler::ErSde3 => (1u32, build_er_sde3_step_coeffs(&sigmas)),
    };

    let tokenizer = load_krea2_tokenizer(&request.paths.tokenizer)?;
    let pos = encode_krea2_prompt(&tokenizer, request.prompt)?;
    let neg = if krea_guidance_scale > 0.0 {
        Some(encode_krea2_prompt(&tokenizer, request.negative_prompt)?)
    } else {
        None
    };

    let text_encoder = c_path(&request.paths.text_encoder)?;
    let transformer = c_path(&request.paths.transformer)?;
    let vae = c_path(&request.paths.vae)?;
    let output = c_path(request.output)?;
    let noise_path = request.options.noise.as_deref().map(c_path).transpose()?;
    let dump_dir = request
        .options
        .dump_stages
        .as_deref()
        .map(c_path)
        .transpose()?;

    let lora_cpaths: Vec<CString> = request
        .options
        .loras
        .iter()
        .map(|l| c_path(&l.path))
        .collect::<Result<_>>()?;
    let native_loras: Vec<NativeKrea2Lora> = lora_cpaths
        .iter()
        .zip(request.options.loras.iter())
        .map(|(p, l)| NativeKrea2Lora {
            path: p.as_ptr(),
            scale: l.scale,
        })
        .collect();

    let native_req = NativeKrea2Request {
        text_encoder: text_encoder.as_ptr(),
        transformer: transformer.as_ptr(),
        vae: vae.as_ptr(),
        output: output.as_ptr(),
        noise_path: noise_path.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        dump_stages_dir: dump_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        pos_ids: pos.ids.as_ptr(),
        pos_ids_len: pos.ids.len(),
        pos_prefix_drop: pos.prefix_drop,
        neg_ids: neg.as_ref().map_or(ptr::null(), |n| n.ids.as_ptr()),
        neg_ids_len: neg.as_ref().map_or(0, |n| n.ids.len()),
        neg_prefix_drop: neg.as_ref().map_or(0, |n| n.prefix_drop),
        sigmas: sigmas.as_ptr(),
        sigmas_len: sigmas.len(),
        er_sde3_coeffs: if er_sde3_coeffs.is_empty() {
            ptr::null()
        } else {
            er_sde3_coeffs.as_ptr()
        },
        er_sde3_len: er_sde3_coeffs.len(),
        loras: if native_loras.is_empty() {
            ptr::null()
        } else {
            native_loras.as_ptr()
        },
        loras_len: native_loras.len(),
        width: request.options.width,
        height: request.options.height,
        steps: request.options.steps as u32,
        sampler_kind,
        krea_guidance_scale,
        seed: request.options.seed,
    };

    let mut raw_receipt = NativeKrea2Receipt::default();
    let mut error_buf = vec![0u8; 1024];
    // SAFETY: all pointers remain valid for the duration of the synchronous FFI call.
    let rc = unsafe {
        vf_krea2_generate(
            &native_req,
            &mut raw_receipt,
            error_buf.as_mut_ptr().cast(),
            error_buf.len(),
        )
    };
    if rc != 0 {
        return Err(c_error_string(&error_buf).into());
    }

    Ok(Krea2Receipt {
        model: ImageModelKind::Krea2.as_str().to_owned(),
        variant: request.options.variant.as_str().to_owned(),
        layout: request.paths.layout.as_str().to_owned(),
        output: request.output.to_path_buf(),
        width: request.options.width,
        height: request.options.height,
        steps: request.options.steps,
        sampler: request.options.sampler.as_str().to_owned(),
        cfg: request.options.cfg,
        krea_guidance_scale,
        mu,
        seed: request.options.seed,
        encode_seconds: raw_receipt.encode_seconds,
        denoise_seconds: raw_receipt.denoise_seconds,
        decode_seconds: raw_receipt.decode_seconds,
        total_seconds: raw_receipt.total_seconds,
        dit_layers: raw_receipt.dit_layers,
        text_layers: raw_receipt.text_layers,
        quantized_dit_layers: raw_receipt.quantized_dit_layers,
        quantized_text_layers: raw_receipt.quantized_text_layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::str::FromStr;

    fn synthetic_qwen3vl_tokenizer() -> Tokenizer {
        // Build an exact 34-token prefix, 5-token suffix, and prompt vocabulary
        // with zero pad filler emitted into compact outputs.
        let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
        vocab.insert("<|endoftext|>".to_owned(), 151643);
        vocab.insert("<|im_start|>".to_owned(), 151644);
        vocab.insert("<|im_end|>".to_owned(), 151645);
        vocab.insert("\n".to_owned(), 198);
        vocab.insert("system".to_owned(), 8948);
        vocab.insert("user".to_owned(), 872);
        vocab.insert("assistant".to_owned(), 77091);

        let mut next_id = 10u32;
        for w in [
            "Describe",
            "the",
            "image",
            "by",
            "detailing",
            "color",
            "shape",
            "size",
            "texture",
            "quantity",
            "text",
            "spatial",
            "relationships",
            "of",
            "objects",
            "and",
            "background",
            ",",
            ":",
            "fox",
            "snow",
            "red",
            "blue",
        ] {
            vocab.entry(w.to_owned()).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
        }

        // Construct WordLevel + ByteLevel-free Punctuation+Whitespace split so
        // `KREA2_PROMPT_PREFIX` tokenizes to exactly 34 tokens and `KREA2_PROMPT_SUFFIX` to 5.
        let model_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 151643, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151644, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151645, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<|endoftext|>"
            },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": " "}, "behavior": "Removed", "invert": false},
                    {"type": "Split", "pattern": {"Regex": "\n"}, "behavior": "Isolated", "invert": false},
                    {"type": "Punctuation", "behavior": "Isolated"}
                ]
            }
        });
        Tokenizer::from_str(&model_json.to_string()).unwrap()
    }

    #[test]
    fn compact_template_tokenizes_without_pad_and_handles_empty_and_473_cap() {
        let tok = synthetic_qwen3vl_tokenizer();

        let empty = encode_krea2_prompt(&tok, "").unwrap();
        assert_eq!(empty.prefix_drop, 34);
        assert_eq!(empty.user_token_count, 0);
        assert_eq!(empty.ids.len(), 39);
        assert_eq!(empty.ids[0], 151644);
        assert_eq!(empty.ids[34], 151645);
        assert_eq!(empty.ids[38], 198);
        assert!(!empty.ids.contains(&151643));

        let short = encode_krea2_prompt(&tok, "red fox snow").unwrap();
        assert_eq!(short.prefix_drop, 34);
        assert_eq!(short.user_token_count, 3);
        assert_eq!(short.ids.len(), 34 + 3 + 5);
        assert_eq!(&short.ids[..34], &empty.ids[..34]);
        assert_eq!(&short.ids[37..], &empty.ids[34..]);
        assert!(!short.ids.contains(&151643));

        let long_prompt = vec!["fox"; 600].join(" ");
        let long = encode_krea2_prompt(&tok, &long_prompt).unwrap();
        assert_eq!(long.prefix_drop, 34);
        assert_eq!(long.user_token_count, 473);
        assert_eq!(long.ids.len(), 34 + 473 + 5);
        assert_eq!(long.ids.len(), KREA2_MAX_TEXT_TOKENS);
        assert!(!long.ids.contains(&151643));
    }

    #[test]
    fn cfg_validation_rejects_below_one_and_applies_offset_one() {
        let mut opts = Krea2Options::for_variant(Krea2Variant::Raw);
        assert_eq!(opts.steps, 52);
        assert_eq!(opts.cfg, 4.5);
        assert_eq!(validate_krea2_options(&opts).unwrap(), 3.5);

        let turbo = Krea2Options::for_variant(Krea2Variant::Turbo);
        assert_eq!(turbo.steps, 8);
        assert_eq!(turbo.cfg, 1.0);
        assert_eq!(validate_krea2_options(&turbo).unwrap(), 0.0);

        for bad_cfg in [0.99f32, 0.0, -1.0, f32::NAN, f32::INFINITY] {
            opts.cfg = bad_cfg;
            let err = validate_krea2_options(&opts).unwrap_err().to_string();
            assert!(
                err.contains("krea_guidance_scale = cfg - 1.0"),
                "unexpected error for cfg={bad_cfg}: {err}"
            );
        }
    }

    #[test]
    fn schedule_and_er_sde3_coeffs_preserve_most_recent_order() {
        let raw_opts = Krea2Options::for_variant(Krea2Variant::Raw);
        let (raw_mu, raw_sigmas) = compute_krea2_schedule(&raw_opts).unwrap();
        assert_eq!(raw_mu, 0.90625);
        assert_eq!(raw_sigmas.len(), 53);
        assert_eq!(raw_sigmas[0], 1.0);
        assert_eq!(raw_sigmas[52], 0.0);

        let turbo_opts = Krea2Options::for_variant(Krea2Variant::Turbo);
        let (turbo_mu, turbo_sigmas) = compute_krea2_schedule(&turbo_opts).unwrap();
        assert_eq!(turbo_mu, 1.15);
        assert_eq!(turbo_sigmas.len(), 9);
        assert_eq!(turbo_sigmas[0], 1.0);
        assert_eq!(turbo_sigmas[8], 0.0);

        let coeffs = build_er_sde3_step_coeffs(&turbo_sigmas);
        assert_eq!(coeffs.len(), 8);
        for k in 0..8 {
            let expected = match k {
                0 => er_sde3_step_coeffs(turbo_sigmas[0], turbo_sigmas[1], &[]),
                1 => er_sde3_step_coeffs(turbo_sigmas[1], turbo_sigmas[2], &[turbo_sigmas[0]]),
                _ => er_sde3_step_coeffs(
                    turbo_sigmas[k],
                    turbo_sigmas[k + 1],
                    &[turbo_sigmas[k - 1], turbo_sigmas[k - 2]],
                ),
            };
            assert_eq!(coeffs[k].x_scale.to_bits(), expected.x_scale.to_bits());
            assert_eq!(coeffs[k].d0_scale.to_bits(), expected.d0_scale.to_bits());
            assert_eq!(coeffs[k].d1_scale.to_bits(), expected.d1_scale.to_bits());
            assert_eq!(coeffs[k].d2_scale.to_bits(), expected.d2_scale.to_bits());
            assert_eq!(
                coeffs[k].noise_scale.to_bits(),
                expected.noise_scale.to_bits()
            );
        }

        let wrong_order = er_sde3_step_coeffs(
            turbo_sigmas[3],
            turbo_sigmas[4],
            &[turbo_sigmas[0], turbo_sigmas[1]],
        );
        assert_ne!(coeffs[3].d1_scale.to_bits(), wrong_order.d1_scale.to_bits());
    }

    #[test]
    fn receipt_json_includes_cfg_offset_and_quantized_layer_counts() {
        let receipt = Krea2Receipt {
            model: ImageModelKind::Krea2.as_str().to_owned(),
            variant: Krea2Variant::Turbo.as_str().to_owned(),
            layout: "single_file".to_owned(),
            output: PathBuf::from("out.png"),
            width: 1024,
            height: 1024,
            steps: 8,
            sampler: "euler".to_owned(),
            cfg: 4.5,
            krea_guidance_scale: 3.5,
            mu: 1.15,
            seed: 42,
            encode_seconds: 0.4,
            denoise_seconds: 2.1,
            decode_seconds: 0.3,
            total_seconds: 2.8,
            dit_layers: 28,
            text_layers: 35,
            quantized_dit_layers: 28,
            quantized_text_layers: 35,
        };
        let json = serde_json::to_value(&receipt).unwrap();
        assert_eq!(json["cfg"], 4.5);
        assert_eq!(json["krea_guidance_scale"], 3.5);
        assert_eq!(json["quantized_dit_layers"], 28);
        assert_eq!(json["quantized_text_layers"], 35);
    }
}
