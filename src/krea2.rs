//! Compact Qwen3-VL chat-template tokenization, shifted schedule planning,
//! and native FFI driver for Krea 2 (`Raw` and `Turbo`).
//! Prompt template reference: huggingface/diffusers Krea2Pipeline (Apache-2.0).

use std::collections::VecDeque;
use std::error::Error;
use std::ffi::{CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, Ordering},
};

use serde::Serialize;
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use crate::image_flow::{
    ErSde3Coeffs, FlowSampler, KREA2_MAX_SEQ_LEN, KREA2_TURBO_MU, er_sde3_step_coeffs,
    krea2_dynamic_mu, krea2_sigmas,
};
use crate::image_manifest::{ImageModelKind, Krea2Paths, Krea2Variant};
use crate::moss_lora::{PristineSource, SafetensorsDType};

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

/// Tokenized Krea 2 prompt together with the pre-truncation user token count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Krea2PromptEncoding {
    pub tokens: Krea2PromptTokens,
    pub original_user_tokens: usize,
    /// First omitted byte in the original user prompt.
    pub kept_byte_len: Option<usize>,
}

impl Krea2PromptEncoding {
    pub fn truncated(&self) -> bool {
        self.original_user_tokens > KREA2_MAX_USER_TOKENS
    }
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

/// Request parameters for stateful stepped `Krea2Run` execution.
pub struct Krea2RunRequest<'a> {
    pub paths: &'a Krea2Paths,
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub output: Option<&'a Path>,
    pub options: &'a Krea2Options,
}

impl<'a> From<&'a Krea2Request<'a>> for Krea2RunRequest<'a> {
    fn from(req: &'a Krea2Request<'a>) -> Self {
        Self {
            paths: req.paths,
            prompt: req.prompt,
            negative_prompt: req.negative_prompt,
            output: Some(req.output),
            options: req.options,
        }
    }
}

/// Execution stage reported by `Krea2Run::advance` and `Krea2Run::take_rgb8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Krea2RunStage {
    EncodeText = 0,
    PrepareDit = 1,
    WarmResidentDit = 2,
    DenoiseStep = 3,
    DecodeVae = 4,
    Done = 5,
}

impl Krea2RunStage {
    fn from_raw(raw: u32) -> Result<Self> {
        match raw {
            0 => Ok(Self::EncodeText),
            1 => Ok(Self::PrepareDit),
            2 => Ok(Self::WarmResidentDit),
            3 => Ok(Self::DenoiseStep),
            4 => Ok(Self::DecodeVae),
            5 => Ok(Self::Done),
            other => Err(format!("Unknown Krea 2 run stage {other}").into()),
        }
    }
}

/// Pre-read host tensor slice passed from a background CPU worker to `vf-device`.
#[derive(Clone, Debug)]
pub struct Krea2HostTensor {
    pub name: String,
    pub data: Vec<u8>,
    pub shape: Vec<i32>,
    pub dtype: u32,
}

/// One resident DiT block pre-read on a background CPU thread without MLX calls.
#[derive(Clone, Debug)]
pub struct Krea2PrefetchedBlock {
    pub layer_index: u32,
    pub tensors: Vec<Krea2HostTensor>,
}

/// Progress snapshot returned after each `Krea2Run::advance` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Krea2RunStep {
    pub stage: Krea2RunStage,
    pub step_index: u32,
    pub total_steps: u32,
    pub done: bool,
}

impl Krea2RunStep {
    pub fn is_done(self) -> bool {
        self.done
    }
}

/// Host-side RGB8 image exported by `Krea2Run::take_rgb8` without a temporary PNG file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Krea2ImageFrame {
    pub width: u32,
    pub height: u32,
    pub rgb_u8: Vec<u8>,
    pub stage: Krea2RunStage,
    pub step_index: u32,
    pub total_steps: u32,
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
    /// Leading DiT blocks kept in memory. The rest stream from the checkpoint each step.
    pub resident_dit_layers: i32,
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
    resident_dit_layers: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeKrea2RunStep {
    stage: u32,
    step_index: u32,
    total_steps: u32,
    done: bool,
}

#[repr(C)]
struct NativeKrea2HostTensor {
    name: *const c_char,
    data: *const u8,
    data_len: usize,
    shape: *const i32,
    ndim: usize,
    dtype: u32,
}

unsafe extern "C" {
    fn vf_krea2_run_new(
        req: *const NativeKrea2Request,
        out_run: *mut *mut c_void,
        error: *mut c_char,
        error_cap: usize,
    ) -> c_int;
    fn vf_krea2_run_step(
        run: *mut c_void,
        out_step: *mut NativeKrea2RunStep,
        out_receipt: *mut NativeKrea2Receipt,
        error: *mut c_char,
        error_cap: usize,
    ) -> c_int;
    fn vf_krea2_run_warm_dit_layer(
        run: *mut c_void,
        layer_index: u32,
        tensors: *const NativeKrea2HostTensor,
        tensors_len: usize,
        out_step: *mut NativeKrea2RunStep,
        out_receipt: *mut NativeKrea2Receipt,
        error: *mut c_char,
        error_cap: usize,
    ) -> c_int;
    fn vf_krea2_run_resident_layers_materialized(
        run: *const c_void,
        out_materialized: *mut i32,
        out_resident: *mut i32,
    ) -> c_int;
    fn vf_krea2_run_take_rgb8(
        run: *mut c_void,
        dst: *mut u8,
        dst_cap: usize,
        out_len: *mut usize,
        out_width: *mut u32,
        out_height: *mut u32,
        out_step: *mut NativeKrea2RunStep,
        error: *mut c_char,
        error_cap: usize,
    ) -> c_int;
    fn vf_krea2_run_free(run: *mut c_void);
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

/// Encodes a prompt into `[34 sys | user (<=473) | 5 suffix]` and records pre-truncation length.
pub fn encode_krea2_prompt_with_stats(
    tokenizer: &Tokenizer,
    prompt: &str,
) -> Result<Krea2PromptEncoding> {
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

    let (body_ids, original_user_tokens, kept_byte_len) = if prompt.is_empty() {
        (prefix_ids.to_vec(), 0, None)
    } else {
        let combined = format!("{KREA2_PROMPT_PREFIX}{prompt}");
        let full_enc = base
            .encode(combined.as_str(), false)
            .map_err(|e| format!("Encode Krea 2 prompt: {e}"))?;
        let full_ids = full_enc.get_ids();
        if full_ids.len() < KREA2_PREFIX_DROP {
            return Err(format!(
                "Krea 2 combined prompt shorter than {KREA2_PREFIX_DROP} prefix tokens: got {}",
                full_ids.len()
            )
            .into());
        }
        let original_user = full_ids.len() - KREA2_PREFIX_DROP;
        let (ids, kept_byte_len) = if original_user > KREA2_MAX_USER_TOKENS {
            let mut combined_tok = tokenizer.clone();
            configure_user_truncation(
                &mut combined_tok,
                KREA2_PREFIX_DROP + KREA2_MAX_USER_TOKENS,
            )?;
            let enc = combined_tok
                .encode(combined.as_str(), false)
                .map_err(|e| format!("Encode Krea 2 prompt: {e}"))?;
            let truncated = enc.get_ids().to_vec();
            if truncated.len() < KREA2_PREFIX_DROP {
                return Err(format!(
                    "Krea 2 combined prompt shorter than {KREA2_PREFIX_DROP} prefix tokens: got {}",
                    truncated.len()
                )
                .into());
            }
            if truncated.len() > KREA2_PREFIX_DROP + KREA2_MAX_USER_TOKENS {
                return Err(format!(
                    "Krea 2 combined prompt exceeded {} tokens: got {}",
                    KREA2_PREFIX_DROP + KREA2_MAX_USER_TOKENS,
                    truncated.len()
                )
                .into());
            }
            let (start, _) = full_enc.get_offsets()[truncated.len()];
            let offset = start.saturating_sub(KREA2_PROMPT_PREFIX.len());
            (truncated, Some(prompt.floor_char_boundary(offset)))
        } else {
            (full_ids.to_vec(), None)
        };
        (ids, original_user, kept_byte_len)
    };

    let user_token_count = body_ids.len() - KREA2_PREFIX_DROP;
    let mut ids = Vec::with_capacity(body_ids.len() + KREA2_SUFFIX_TOKENS);
    ids.extend_from_slice(&body_ids);
    ids.extend_from_slice(suffix_ids);

    Ok(Krea2PromptEncoding {
        tokens: Krea2PromptTokens {
            ids,
            prefix_drop: KREA2_PREFIX_DROP,
            user_token_count,
        },
        original_user_tokens,
        kept_byte_len,
    })
}

/// Encodes a prompt into the compact Qwen3-VL chat template `[34 sys | user (<=473) | 5 suffix]`.
pub fn encode_krea2_prompt(tokenizer: &Tokenizer, prompt: &str) -> Result<Krea2PromptTokens> {
    Ok(encode_krea2_prompt_with_stats(tokenizer, prompt)?.tokens)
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

pub const KREA2_LOAD_CACHE_CEILING_BYTES: u64 = 512 << 20;
const KREA2_STREAM_CACHE_CEILING_BYTES: u64 = 128 << 20;

const VF_KREA2_DTYPE_F32: u32 = 0;
const VF_KREA2_DTYPE_BF16: u32 = 1;
const VF_KREA2_DTYPE_F16: u32 = 2;
const VF_KREA2_DTYPE_I8: u32 = 3;
const VF_KREA2_DTYPE_U8: u32 = 4;

fn parse_dit_block_layer_index(raw_key: &str) -> Option<u32> {
    let mut k = raw_key;
    loop {
        let mut stripped = false;
        for prefix in [
            "base_model.model.",
            "model.diffusion_model.",
            "diffusion_model.",
            "transformer.",
        ] {
            if let Some(rest) = k.strip_prefix(prefix) {
                k = rest;
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    let rest = k
        .strip_prefix("blocks.")
        .or_else(|| k.strip_prefix("transformer_blocks."))?;
    let (idx_str, tail) = rest.split_once('.')?;
    if tail.ends_with(".weight_scale")
        || tail.ends_with(".weight_scale_inv")
        || tail.ends_with(".weight_scale_2")
        || tail.ends_with(".comfy_quant")
    {
        return None;
    }
    idx_str.parse::<u32>().ok()
}

fn collect_safetensors_shards(path: &Path) -> std::result::Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(format!("Krea 2 transformer path does not exist: {}", path.display()));
    }
    let mut files = Vec::new();
    let entries = std::fs::read_dir(path)
        .map_err(|err| format!("Read Krea 2 transformer directory {}: {err}", path.display()))?;
    for entry in entries {
        let entry = entry
            .map_err(|err| format!("Read Krea 2 transformer directory {}: {err}", path.display()))?;
        let p = entry.path();
        if p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors") {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("No .safetensors files found in {}", path.display()));
    }
    Ok(files)
}

fn host_dtype_code(dtype: SafetensorsDType, raw_dtype: &str) -> Option<u32> {
    match (dtype, raw_dtype) {
        (SafetensorsDType::F32, _) => Some(VF_KREA2_DTYPE_F32),
        (SafetensorsDType::BF16, _) => Some(VF_KREA2_DTYPE_BF16),
        (SafetensorsDType::F16, _) => Some(VF_KREA2_DTYPE_F16),
        (SafetensorsDType::I8, _) => Some(VF_KREA2_DTYPE_I8),
        (SafetensorsDType::U8, _) | (SafetensorsDType::Other, "F8_E4M3") => {
            Some(VF_KREA2_DTYPE_U8)
        }
        _ => None,
    }
}

struct PrefetchQueue {
    ready: VecDeque<std::result::Result<Krea2PrefetchedBlock, String>>,
    finished: bool,
}

/// Bounded 1-deep background CPU prefetcher for Krea 2 resident DiT blocks.
/// Never calls any MLX C++ API and never blocks on `cancel` or `Drop`.
pub struct Krea2DitPrefetcher {
    cancel: Arc<AtomicBool>,
    queue: Arc<(Mutex<PrefetchQueue>, Condvar)>,
}

impl Krea2DitPrefetcher {
    pub fn spawn(
        transformer_path: PathBuf,
        resident_layers: u32,
        cancel: Arc<AtomicBool>,
        wake: Arc<Mutex<Option<Arc<dyn Fn() + Send + Sync>>>>,
    ) -> Self {
        Self::spawn_with_hook(transformer_path, resident_layers, cancel, wake, None)
    }

    pub fn spawn_with_hook(
        transformer_path: PathBuf,
        resident_layers: u32,
        cancel: Arc<AtomicBool>,
        wake: Arc<Mutex<Option<Arc<dyn Fn() + Send + Sync>>>>,
        before_layer_read: Option<Box<dyn Fn(u32) + Send + 'static>>,
    ) -> Self {
        let queue = Arc::new((
            Mutex::new(PrefetchQueue {
                ready: VecDeque::with_capacity(1),
                finished: resident_layers == 0,
            }),
            Condvar::new(),
        ));
        if resident_layers == 0 {
            return Self { cancel, queue };
        }
        let worker_cancel = cancel.clone();
        let worker_queue = queue.clone();
        let notify = move || {
            let cb = wake.lock().unwrap().clone();
            if let Some(cb) = cb {
                cb();
            }
        };
        let _ = std::thread::Builder::new()
            .name("vf-krea2-io".into())
            .spawn(move || {
                let run_worker = || -> std::result::Result<(), String> {
                    let shard_paths = collect_safetensors_shards(&transformer_path)?;
                    let mut sources = Vec::with_capacity(shard_paths.len());
                    for shard in shard_paths {
                        if worker_cancel.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        sources.push(
                            PristineSource::open(&shard)
                                .map_err(|err| format!("Open {}: {err}", shard.display()))?,
                        );
                    }
                    let mut per_layer: Vec<Vec<(usize, String, u32)>> =
                        vec![Vec::new(); resident_layers as usize];
                    for (src_idx, source) in sources.iter().enumerate() {
                        for (name, meta) in &source.header().tensors {
                            let Some(dtype_code) =
                                host_dtype_code(meta.dtype, meta.raw_dtype.as_str())
                            else {
                                continue;
                            };
                            if let Some(layer_idx) = parse_dit_block_layer_index(name)
                                && layer_idx < resident_layers
                            {
                                per_layer[layer_idx as usize].push((
                                    src_idx,
                                    name.clone(),
                                    dtype_code,
                                ));
                            }
                        }
                    }

                    for (layer_idx, entries) in per_layer.into_iter().enumerate() {
                        if worker_cancel.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        if let Some(hook) = before_layer_read.as_ref() {
                            hook(layer_idx as u32);
                        }
                        if worker_cancel.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        let mut tensors = Vec::with_capacity(entries.len());
                        for (src_idx, name, dtype) in entries {
                            if worker_cancel.load(Ordering::Acquire) {
                                return Ok(());
                            }
                            let raw = sources[src_idx]
                                .read_tensor(&name)
                                .map_err(|err| format!("Read tensor {name}: {err}"))?;
                            let mut shape = Vec::with_capacity(raw.shape.len());
                            for dim in raw.shape {
                                let d = i32::try_from(dim)
                                    .map_err(|_| format!("Tensor {name} dim overflow: {dim}"))?;
                                shape.push(d);
                            }
                            tensors.push(Krea2HostTensor {
                                name: raw.name,
                                data: raw.data,
                                shape,
                                dtype,
                            });
                        }
                        if worker_cancel.load(Ordering::Acquire) {
                            return Ok(());
                        }
                        let (lock, cvar) = &*worker_queue;
                        let mut guard = lock.lock().unwrap();
                        while guard.ready.len() >= 1 && !worker_cancel.load(Ordering::Acquire) {
                            guard = cvar.wait(guard).unwrap();
                        }
                        if worker_cancel.load(Ordering::Acquire) {
                            guard.finished = true;
                            return Ok(());
                        }
                        guard.ready.push_back(Ok(Krea2PrefetchedBlock {
                            layer_index: layer_idx as u32,
                            tensors,
                        }));
                        drop(guard);
                        notify();
                    }
                    Ok(())
                };

                let outcome = run_worker();
                let (lock, _) = &*worker_queue;
                let mut guard = lock.lock().unwrap();
                if let Err(err) = outcome
                    && !worker_cancel.load(Ordering::Acquire)
                {
                    guard.ready.push_back(Err(err));
                }
                guard.finished = true;
                drop(guard);
                notify();
            });
        Self { cancel, queue }
    }

    pub fn is_waiting_io(&self) -> bool {
        if self.cancel.load(Ordering::Acquire) {
            return false;
        }
        let guard = self.queue.0.lock().unwrap();
        guard.ready.is_empty() && !guard.finished
    }

    pub fn try_take_next(&self) -> Option<std::result::Result<Krea2PrefetchedBlock, String>> {
        let (lock, cvar) = &*self.queue;
        let mut guard = lock.lock().unwrap();
        let next = guard.ready.pop_front();
        if next.is_some() {
            cvar.notify_one();
        }
        next
    }

    pub fn is_finished(&self) -> bool {
        let guard = self.queue.0.lock().unwrap();
        guard.finished && guard.ready.is_empty()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
        let (lock, cvar) = &*self.queue;
        let mut guard = lock.lock().unwrap();
        guard.ready.clear();
        guard.finished = true;
        cvar.notify_all();
    }
}

impl Drop for Krea2DitPrefetcher {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn next_stage_after(step: Krea2RunStep) -> Krea2RunStage {
    if step.done {
        return Krea2RunStage::Done;
    }
    match step.stage {
        Krea2RunStage::EncodeText => {
            if step.step_index >= step.total_steps {
                Krea2RunStage::PrepareDit
            } else {
                Krea2RunStage::EncodeText
            }
        }
        Krea2RunStage::PrepareDit => {
            if step.total_steps > 0 {
                Krea2RunStage::WarmResidentDit
            } else {
                Krea2RunStage::DenoiseStep
            }
        }
        Krea2RunStage::WarmResidentDit => {
            if step.step_index >= step.total_steps {
                Krea2RunStage::DenoiseStep
            } else {
                Krea2RunStage::WarmResidentDit
            }
        }
        Krea2RunStage::DenoiseStep => {
            if step.step_index + 1 >= step.total_steps {
                Krea2RunStage::DecodeVae
            } else {
                Krea2RunStage::DenoiseStep
            }
        }
        Krea2RunStage::DecodeVae | Krea2RunStage::Done => Krea2RunStage::Done,
    }
}

/// Stateful staged-streaming Krea 2 run handle that yields at stage and denoise step boundaries.
pub struct Krea2Run {
    raw: NonNull<c_void>,
    meta: Krea2Receipt,
    last_raw_receipt: NativeKrea2Receipt,
    last_step: Option<Krea2RunStep>,
    next_stage: Krea2RunStage,
}

impl Krea2Run {
    /// Creates an idle Krea 2 run handle from pre-tokenized prompt sequences without loading weights yet.
    pub fn from_tokens(
        paths: &Krea2Paths,
        pos: &Krea2PromptTokens,
        neg: Option<&Krea2PromptTokens>,
        output: Option<&Path>,
        options: &Krea2Options,
    ) -> Result<Self> {
        let krea_guidance_scale = validate_krea2_options(options)?;
        let (mu, sigmas) = compute_krea2_schedule(options)?;

        if krea_guidance_scale > 0.0 && neg.is_none() {
            return Err(
                "Krea 2 guidance > 0 requires pre-tokenized negative prompt tokens".into(),
            );
        }

        if let Some(noise) = options.noise.as_deref() {
            if !noise.is_file() {
                return Err(format!("Missing Krea 2 noise file {}", noise.display()).into());
            }
        }
        for lora in &options.loras {
            if !lora.path.is_file() {
                return Err(format!("Missing Krea 2 LoRA file {}", lora.path.display()).into());
            }
        }

        let (sampler_kind, er_sde3_coeffs) = match options.sampler {
            FlowSampler::Euler => (0u32, Vec::new()),
            FlowSampler::ErSde3 => (1u32, build_er_sde3_step_coeffs(&sigmas)),
        };

        let text_encoder = c_path(&paths.text_encoder)?;
        let transformer = c_path(&paths.transformer)?;
        let vae = c_path(&paths.vae)?;
        let output_cstr = output.map(c_path).transpose()?;
        let noise_path = options.noise.as_deref().map(c_path).transpose()?;
        let dump_dir = options.dump_stages.as_deref().map(c_path).transpose()?;

        let lora_cpaths: Vec<CString> = options
            .loras
            .iter()
            .map(|l| c_path(&l.path))
            .collect::<Result<_>>()?;
        let native_loras: Vec<NativeKrea2Lora> = lora_cpaths
            .iter()
            .zip(options.loras.iter())
            .map(|(p, l)| NativeKrea2Lora {
                path: p.as_ptr(),
                scale: l.scale,
            })
            .collect();

        let neg_active = if krea_guidance_scale > 0.0 { neg } else { None };
        let native_req = NativeKrea2Request {
            text_encoder: text_encoder.as_ptr(),
            transformer: transformer.as_ptr(),
            vae: vae.as_ptr(),
            output: output_cstr.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            noise_path: noise_path.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            dump_stages_dir: dump_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            pos_ids: pos.ids.as_ptr(),
            pos_ids_len: pos.ids.len(),
            pos_prefix_drop: pos.prefix_drop,
            neg_ids: neg_active.map_or(ptr::null(), |n| n.ids.as_ptr()),
            neg_ids_len: neg_active.map_or(0, |n| n.ids.len()),
            neg_prefix_drop: neg_active.map_or(0, |n| n.prefix_drop),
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
            width: options.width,
            height: options.height,
            steps: options.steps as u32,
            sampler_kind,
            krea_guidance_scale,
            seed: options.seed,
        };

        let mut raw: *mut c_void = ptr::null_mut();
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `vf_krea2_run_new` copies all request buffers before returning.
        let rc = unsafe {
            vf_krea2_run_new(
                &native_req,
                &mut raw,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        let raw = NonNull::new(raw).ok_or("vf_krea2_run_new returned null handle")?;

        let meta = Krea2Receipt {
            model: ImageModelKind::Krea2.as_str().to_owned(),
            variant: options.variant.as_str().to_owned(),
            layout: paths.layout.as_str().to_owned(),
            output: output.map(Path::to_path_buf).unwrap_or_default(),
            width: options.width,
            height: options.height,
            steps: options.steps,
            sampler: options.sampler.as_str().to_owned(),
            cfg: options.cfg,
            krea_guidance_scale,
            mu,
            seed: options.seed,
            encode_seconds: 0.0,
            denoise_seconds: 0.0,
            decode_seconds: 0.0,
            total_seconds: 0.0,
            dit_layers: 0,
            text_layers: 0,
            quantized_dit_layers: 0,
            quantized_text_layers: 0,
            resident_dit_layers: 0,
        };

        Ok(Self {
            raw,
            meta,
            last_raw_receipt: NativeKrea2Receipt::default(),
            last_step: None,
            next_stage: Krea2RunStage::EncodeText,
        })
    }

    /// Tokenizes the prompt and creates an idle Krea 2 run handle via `from_tokens`.
    pub fn new(request: &Krea2RunRequest<'_>) -> Result<Self> {
        let krea_guidance_scale = validate_krea2_options(request.options)?;
        let tokenizer = load_krea2_tokenizer(&request.paths.tokenizer)?;
        let pos = encode_krea2_prompt(&tokenizer, request.prompt)?;
        let neg = if krea_guidance_scale > 0.0 {
            Some(encode_krea2_prompt(&tokenizer, request.negative_prompt)?)
        } else {
            None
        };
        Self::from_tokens(
            request.paths,
            &pos,
            neg.as_ref(),
            request.output,
            request.options,
        )
    }

    /// Advances the Krea 2 pipeline by one stage or one denoising step.
    pub fn advance(&mut self) -> Result<Krea2RunStep> {
        self.advance_with_arbiter(crate::governor::WiredLimitArbiter::global())
    }

    /// Advances one step while scoping any cache ceiling lease strictly to this tick.
    pub fn advance_with_arbiter<B: crate::governor::LimitBackend>(
        &mut self,
        arbiter: &crate::governor::WiredLimitArbiter<B>,
    ) -> Result<Krea2RunStep> {
        let streaming = self.last_raw_receipt.dit_layers > 0
            && self.last_raw_receipt.resident_dit_layers < self.last_raw_receipt.dit_layers;
        let cache_ceiling = match self.next_stage {
            Krea2RunStage::EncodeText
            | Krea2RunStage::PrepareDit
            | Krea2RunStage::WarmResidentDit
            | Krea2RunStage::DecodeVae => Some(KREA2_LOAD_CACHE_CEILING_BYTES),
            Krea2RunStage::DenoiseStep if streaming => Some(KREA2_STREAM_CACHE_CEILING_BYTES),
            _ => None,
        };
        let mut cache_lease = cache_ceiling
            .map(|limit| arbiter.cache_ceiling_lease(limit))
            .transpose()?;

        let mut raw_step = NativeKrea2RunStep::default();
        let mut raw_receipt = self.last_raw_receipt;
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.raw` is a live `VfKrea2Run` handle owned exclusively by `self`.
        let rc = unsafe {
            vf_krea2_run_step(
                self.raw.as_ptr(),
                &mut raw_step,
                &mut raw_receipt,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if let Some(mut lease) = cache_lease.take() {
            let _ = lease.finish();
        }
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        self.last_raw_receipt = raw_receipt;
        let step = Krea2RunStep {
            stage: Krea2RunStage::from_raw(raw_step.stage)?,
            step_index: raw_step.step_index,
            total_steps: raw_step.total_steps,
            done: raw_step.done,
        };
        self.last_step = Some(step);
        self.next_stage = next_stage_after(step);
        Ok(step)
    }

    /// Warms one resident DiT layer on `vf-device` using pre-read host buffers.
    pub fn warm_dit_layer(
        &mut self,
        layer_index: u32,
        tensors: &[Krea2HostTensor],
    ) -> Result<Krea2RunStep> {
        self.warm_dit_layer_with_arbiter(
            crate::governor::WiredLimitArbiter::global(),
            layer_index,
            tensors,
        )
    }

    /// Warms one resident DiT layer while scoping the 512 MiB cache ceiling to this tick.
    pub fn warm_dit_layer_with_arbiter<B: crate::governor::LimitBackend>(
        &mut self,
        arbiter: &crate::governor::WiredLimitArbiter<B>,
        layer_index: u32,
        tensors: &[Krea2HostTensor],
    ) -> Result<Krea2RunStep> {
        let mut cache_lease = Some(arbiter.cache_ceiling_lease(KREA2_LOAD_CACHE_CEILING_BYTES)?);
        let c_names: Vec<CString> = tensors
            .iter()
            .map(|t| CString::new(t.name.as_str()))
            .collect::<std::result::Result<_, _>>()?;
        let native_tensors: Vec<NativeKrea2HostTensor> = c_names
            .iter()
            .zip(tensors.iter())
            .map(|(name, t)| NativeKrea2HostTensor {
                name: name.as_ptr(),
                data: if t.data.is_empty() {
                    ptr::null()
                } else {
                    t.data.as_ptr()
                },
                data_len: t.data.len(),
                shape: if t.shape.is_empty() {
                    ptr::null()
                } else {
                    t.shape.as_ptr()
                },
                ndim: t.shape.len(),
                dtype: t.dtype,
            })
            .collect();

        let mut raw_step = NativeKrea2RunStep::default();
        let mut raw_receipt = self.last_raw_receipt;
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.raw` is a live `VfKrea2Run` handle and `native_tensors` borrows live buffers.
        let rc = unsafe {
            vf_krea2_run_warm_dit_layer(
                self.raw.as_ptr(),
                layer_index,
                if native_tensors.is_empty() {
                    ptr::null()
                } else {
                    native_tensors.as_ptr()
                },
                native_tensors.len(),
                &mut raw_step,
                &mut raw_receipt,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if let Some(mut lease) = cache_lease.take() {
            let _ = lease.finish();
        }
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        self.last_raw_receipt = raw_receipt;
        let step = Krea2RunStep {
            stage: Krea2RunStage::from_raw(raw_step.stage)?,
            step_index: raw_step.step_index,
            total_steps: raw_step.total_steps,
            done: raw_step.done,
        };
        self.last_step = Some(step);
        self.next_stage = next_stage_after(step);
        Ok(step)
    }

    /// Returns `(materialized_resident_layers, total_resident_layers)` for the active DiT.
    pub fn resident_layers_materialized(&self) -> Result<(i32, i32)> {
        let mut materialized = 0i32;
        let mut resident = 0i32;
        // SAFETY: `self.raw` is a live `VfKrea2Run` handle.
        let rc = unsafe {
            vf_krea2_run_resident_layers_materialized(
                self.raw.as_ptr(),
                &mut materialized,
                &mut resident,
            )
        };
        if rc != 0 {
            return Err("Failed to query Krea 2 resident layer materialization".into());
        }
        Ok((materialized, resident))
    }

    /// Returns the next stage that will execute on the following tick.
    pub fn next_stage(&self) -> Krea2RunStage {
        self.next_stage
    }

    /// Extracts the decoded host-side RGB8 image once the run reaches `Done`.
    pub fn take_rgb8(&mut self) -> Result<Krea2ImageFrame> {
        let mut required_len = 0usize;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut raw_step = NativeKrea2RunStep::default();
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: passing null `dst` queries dimensions and buffer length without consuming.
        let query_rc = unsafe {
            vf_krea2_run_take_rgb8(
                self.raw.as_ptr(),
                ptr::null_mut(),
                0,
                &mut required_len,
                &mut width,
                &mut height,
                &mut raw_step,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if query_rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }

        let mut rgb_u8 = vec![0u8; required_len];
        let mut copied_len = 0usize;
        error_buf.fill(0);
        // SAFETY: `rgb_u8` has capacity `required_len` for the decoded RGB8 image.
        let copy_rc = unsafe {
            vf_krea2_run_take_rgb8(
                self.raw.as_ptr(),
                rgb_u8.as_mut_ptr(),
                rgb_u8.len(),
                &mut copied_len,
                &mut width,
                &mut height,
                &mut raw_step,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if copy_rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        rgb_u8.truncate(copied_len);
        Ok(Krea2ImageFrame {
            width,
            height,
            rgb_u8,
            stage: Krea2RunStage::from_raw(raw_step.stage)?,
            step_index: raw_step.step_index,
            total_steps: raw_step.total_steps,
        })
    }

    /// Returns the most recent `Krea2RunStep` snapshot, if `advance` has been called.
    pub fn last_step(&self) -> Option<Krea2RunStep> {
        self.last_step
    }

    /// Returns the current timing, guidance, and quantization receipt.
    pub fn receipt(&self) -> Krea2Receipt {
        let mut r = self.meta.clone();
        r.encode_seconds = self.last_raw_receipt.encode_seconds;
        r.denoise_seconds = self.last_raw_receipt.denoise_seconds;
        r.decode_seconds = self.last_raw_receipt.decode_seconds;
        r.total_seconds = self.last_raw_receipt.total_seconds;
        r.dit_layers = self.last_raw_receipt.dit_layers;
        r.text_layers = self.last_raw_receipt.text_layers;
        r.quantized_dit_layers = self.last_raw_receipt.quantized_dit_layers;
        r.quantized_text_layers = self.last_raw_receipt.quantized_text_layers;
        r.resident_dit_layers = self.last_raw_receipt.resident_dit_layers;
        r
    }
}

impl Drop for Krea2Run {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `vf_krea2_run_new` and is freed once here.
        unsafe {
            vf_krea2_run_free(self.raw.as_ptr());
        }
    }
}

/// Runs the staged sequential Krea 2 pipeline natively on Apple MLX.
pub fn generate_krea2_image(request: &Krea2Request<'_>) -> Result<Krea2Receipt> {
    let mut run = Krea2Run::new(&Krea2RunRequest::from(request))?;
    while !run.advance()?.is_done() {}
    Ok(run.receipt())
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
            "中文",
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

        let kept = format!("{}中文  ", "中文 fox ".repeat(236));
        let prompt = format!("{kept}fox {}", "中文 fox ".repeat(63));
        let encoding = encode_krea2_prompt_with_stats(&tok, &prompt).unwrap();
        assert_eq!(encoding.kept_byte_len, Some(kept.len()));
        assert!(prompt.is_char_boundary(encoding.kept_byte_len.unwrap()));
        let long = encoding.tokens;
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
            resident_dit_layers: 22,
        };
        let json = serde_json::to_value(&receipt).unwrap();
        assert_eq!(json["cfg"], 4.5);
        assert_eq!(json["krea_guidance_scale"], 3.5);
        assert_eq!(json["quantized_dit_layers"], 28);
        assert_eq!(json["quantized_text_layers"], 35);
        assert_eq!(json["resident_dit_layers"], 22);
    }

    #[test]
    fn run_stage_mapping_and_step_done_flag() {
        assert_eq!(Krea2RunStage::from_raw(0).unwrap(), Krea2RunStage::EncodeText);
        assert_eq!(Krea2RunStage::from_raw(1).unwrap(), Krea2RunStage::PrepareDit);
        assert_eq!(
            Krea2RunStage::from_raw(2).unwrap(),
            Krea2RunStage::WarmResidentDit
        );
        assert_eq!(
            Krea2RunStage::from_raw(3).unwrap(),
            Krea2RunStage::DenoiseStep
        );
        assert_eq!(Krea2RunStage::from_raw(4).unwrap(), Krea2RunStage::DecodeVae);
        assert_eq!(Krea2RunStage::from_raw(5).unwrap(), Krea2RunStage::Done);
        assert!(Krea2RunStage::from_raw(99).is_err());

        let mid = Krea2RunStep {
            stage: Krea2RunStage::DenoiseStep,
            step_index: 1,
            total_steps: 8,
            done: false,
        };
        assert!(!mid.is_done());

        let done = Krea2RunStep {
            stage: Krea2RunStage::DecodeVae,
            step_index: 8,
            total_steps: 8,
            done: true,
        };
        assert!(done.is_done());
    }

    #[test]
    fn from_tokens_rejects_missing_negative_when_cfg_enabled() {
        let tok = synthetic_qwen3vl_tokenizer();
        let pos = encode_krea2_prompt(&tok, "red fox").unwrap();
        let paths = Krea2Paths {
            layout: crate::image_manifest::Krea2Layout::SingleFile,
            variant: Krea2Variant::Raw,
            text_encoder: PathBuf::from("/nonexistent/te"),
            transformer: PathBuf::from("/nonexistent/dit.safetensors"),
            vae: PathBuf::from("/nonexistent/vae.safetensors"),
            tokenizer: PathBuf::from("/nonexistent/tokenizer.json"),
        };
        let opts = Krea2Options::for_variant(Krea2Variant::Raw);
        let err = Krea2Run::from_tokens(&paths, &pos, None, None, &opts)
            .err()
            .expect("cfg > 1.0 without negative tokens must fail")
            .to_string();
        assert!(err.contains("pre-tokenized negative prompt tokens"), "{err}");
    }

    #[test]
    fn krea2_dit_prefetcher_covers_fp8_nested_prefixes_and_mod_lin() {
        let dir = std::env::temp_dir().join(format!(
            "vf_krea2_prefetch_fp8_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dit_path = dir.join("dit_fp8.safetensors");
        let pfx = "base_model.model.diffusion_model.blocks.0.";
        let fp8_bytes = vec![0x38u8; 16];
        let scale_bytes = 1.0f32.to_le_bytes().to_vec();
        let cq_bytes = br#"{"format":"float8_e4m3fn"}"#.to_vec();
        let mod_bytes = vec![0u8; 32];

        let specs: [(&str, &str, &[usize], &[u8]); 4] = [
            ("attn.wq.weight", "F8_E4M3", &[4, 4], &fp8_bytes),
            ("attn.wq.weight_scale", "F32", &[1], &scale_bytes),
            ("attn.wq.comfy_quant", "U8", &[cq_bytes.len()], &cq_bytes),
            ("mod.lin", "F32", &[8], &mod_bytes),
        ];
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (tail, dtype, shape, data) in &specs {
            let end = offset + data.len();
            header.insert(
                format!("{pfx}{tail}"),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_str = serde_json::Value::Object(header).to_string();
        let header_bytes = header_str.as_bytes();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(header_bytes);
        for (_, _, _, data) in &specs {
            file_bytes.extend_from_slice(data);
        }
        std::fs::write(&dit_path, file_bytes).unwrap();

        let cancel = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(Mutex::new(None));
        let prefetcher = Krea2DitPrefetcher::spawn(dit_path, 1, cancel, wake);
        let block = loop {
            if let Some(next) = prefetcher.try_take_next() {
                break next.unwrap();
            }
            std::thread::yield_now();
        };
        assert_eq!(block.layer_index, 0);
        let mut names: Vec<(&str, u32)> = block
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.dtype))
            .collect();
        names.sort_by_key(|(n, _)| *n);
        assert_eq!(
            names,
            vec![
                ("base_model.model.diffusion_model.blocks.0.attn.wq.weight", VF_KREA2_DTYPE_U8),
                ("base_model.model.diffusion_model.blocks.0.mod.lin", VF_KREA2_DTYPE_F32),
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
