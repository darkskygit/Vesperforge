//! Dual-tokenizer conditioning, path resolution, and staged native driver for
//! Anima (Qwen3-0.6B + AnimaTextConditioner + CosmosTransformer3DModel + z16 VAE).

use std::error::Error;
use std::ffi::{CString, OsStr, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};

use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use crate::image_flow::{
    ErSde3Coeffs, FlowSampler, FlowSchedule, er_sde3_step_coeffs, static_shift_sigmas,
};
use crate::image_manifest::AnimaPaths;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub const ANIMA_MAX_TEXT_TOKENS: usize = 512;
pub const ANIMA_MIN_DIM: i32 = 16;
pub const ANIMA_MAX_DIM: i32 = 4096;
pub const ANIMA_DEFAULT_SHIFT: f32 = 3.0;
pub const ANIMA_T5_EOS_ID: u32 = 1;
pub const ANIMA_LOAD_CACHE_CEILING_BYTES: u64 = 512 << 20;

/// Tokenized Qwen3 and T5 inputs for a single prompt branch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimaPromptTokens {
    pub qwen_ids: Vec<u32>,
    pub qwen_mask: Vec<i32>,
    pub t5_ids: Vec<u32>,
    pub t5_mask: Vec<i32>,
}

/// Tokenized Anima prompt together with pre-truncation token counts for CLI warnings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimaPromptEncoding {
    pub tokens: AnimaPromptTokens,
    pub qwen_original_tokens: usize,
    pub t5_original_tokens: usize,
    /// First omitted byte in the original prompt, using the earlier encoder cutoff.
    pub kept_byte_len: Option<usize>,
}

impl AnimaPromptEncoding {
    pub fn truncated(&self) -> bool {
        self.qwen_original_tokens > ANIMA_MAX_TEXT_TOKENS
            || self.t5_original_tokens > ANIMA_MAX_TEXT_TOKENS
    }
}

/// LoRA adapter path and merge scale.
#[derive(Clone, Debug)]
pub struct AnimaLoraSpec {
    pub path: PathBuf,
    pub scale: f32,
}

/// High-level generation request for `generate_anima_image`.
pub struct AnimaRequest<'a> {
    pub paths: &'a AnimaPaths,
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub output: &'a Path,
    pub noise_file: Option<&'a Path>,
    pub dump_stages_dir: Option<&'a Path>,
    pub loras: &'a [AnimaLoraSpec],
    pub sampler: FlowSampler,
    pub schedule: FlowSchedule,
    pub steps: usize,
    pub cfg_scale: f32,
    pub shift: f32,
    pub width: i32,
    pub height: i32,
    pub seed: u64,
}

/// Timing and architecture receipt returned by the native Anima runner.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct AnimaReceipt {
    pub total_seconds: f64,
    pub encode_seconds: f64,
    pub denoise_seconds: f64,
    pub decode_seconds: f64,
    pub steps: usize,
    pub dit_layers: i32,
    pub conditioner_layers: i32,
}

/// Execution stage reported by [`AnimaRun::advance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AnimaRunStage {
    EncodeText = 0,
    EncodeConditioner = 1,
    PrepareDit = 2,
    WarmResidentDit = 3,
    DenoiseStep = 4,
    DecodeVae = 5,
    Done = 6,
}

impl TryFrom<i32> for AnimaRunStage {
    type Error = Box<dyn Error + Send + Sync>;

    fn try_from(value: i32) -> Result<Self> {
        match value {
            0 => Ok(Self::EncodeText),
            1 => Ok(Self::EncodeConditioner),
            2 => Ok(Self::PrepareDit),
            3 => Ok(Self::WarmResidentDit),
            4 => Ok(Self::DenoiseStep),
            5 => Ok(Self::DecodeVae),
            6 => Ok(Self::Done),
            _ => Err(format!("Unknown Anima run stage code: {value}").into()),
        }
    }
}

/// Step snapshot returned by each [`AnimaRun::advance`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimaRunStep {
    pub stage: AnimaRunStage,
    pub done: bool,
    pub step_index: usize,
    pub total_steps: usize,
}

impl AnimaRunStep {
    /// Returns true once VAE decoding has finished and the host RGB8 frame is ready.
    pub fn is_done(self) -> bool {
        self.done
    }
}

/// Request parameters for constructing a stepped [`AnimaRun`].
pub struct AnimaRunRequest<'a> {
    pub paths: &'a AnimaPaths,
    pub positive: &'a AnimaPromptTokens,
    pub negative: Option<&'a AnimaPromptTokens>,
    pub noise_file: Option<&'a Path>,
    pub dump_stages_dir: Option<&'a Path>,
    pub loras: &'a [AnimaLoraSpec],
    pub sampler: FlowSampler,
    pub schedule: FlowSchedule,
    pub steps: usize,
    pub cfg_scale: f32,
    pub shift: f32,
    pub width: i32,
    pub height: i32,
    pub seed: u64,
    pub manage_cache_limit: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeErSde3StepCoeffs {
    x_scale: f32,
    d0_scale: f32,
    d1_scale: f32,
    d2_scale: f32,
    noise_scale: f32,
}

impl From<ErSde3Coeffs> for NativeErSde3StepCoeffs {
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
struct NativeAnimaRequest {
    text_encoder: *const c_char,
    conditioner: *const c_char,
    transformer: *const c_char,
    vae: *const c_char,
    output: *const c_char,
    noise_file: *const c_char,
    dump_stages_dir: *const c_char,
    lora_paths: *const *const c_char,
    lora_scales: *const f32,
    lora_count: usize,
    pos_qwen_ids: *const u32,
    pos_qwen_mask: *const i32,
    pos_qwen_len: usize,
    pos_t5_ids: *const u32,
    pos_t5_mask: *const i32,
    pos_t5_len: usize,
    neg_qwen_ids: *const u32,
    neg_qwen_mask: *const i32,
    neg_qwen_len: usize,
    neg_t5_ids: *const u32,
    neg_t5_mask: *const i32,
    neg_t5_len: usize,
    sigmas: *const f32,
    sigma_count: usize,
    er_sde_coeffs: *const NativeErSde3StepCoeffs,
    sampler_kind: i32,
    cfg_scale: f32,
    width: i32,
    height: i32,
    seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeAnimaRunStep {
    stage: i32,
    done: bool,
    step_index: usize,
    total_steps: usize,
}

unsafe extern "C" {
    fn vf_anima_run_new(
        req: *const NativeAnimaRequest,
        out_run: *mut *mut c_void,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_anima_run_step(
        run: *mut c_void,
        out_step: *mut NativeAnimaRunStep,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_anima_run_take_rgb8(
        run: *mut c_void,
        out_width: *mut u32,
        out_height: *mut u32,
        out_len: *mut usize,
        error: *mut c_char,
        error_cap: usize,
    ) -> *mut u8;
    fn vf_anima_free_u8_buf(ptr: *mut u8);
    fn vf_anima_run_write_png(
        run: *mut c_void,
        output_path: *const c_char,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_anima_run_receipt(
        run: *const c_void,
        out_receipt: *mut AnimaReceipt,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_anima_run_free(run: *mut c_void);
}

/// Loads a `tokenizer.json` file for Qwen3 or T5. Rejects bare `spiece.model`
/// paths with an explicit error pointing to `t5_tokenizer/tokenizer.json`.
pub fn load_anima_tokenizer(path: &Path, role: &str) -> Result<Tokenizer> {
    if path.file_name() == Some(OsStr::new("spiece.model"))
        || path.extension() == Some(OsStr::new("model"))
    {
        return Err(format!(
            "Unsupported {role} tokenizer file {}: pass t5_tokenizer/tokenizer.json instead of bare spiece.model",
            path.display()
        )
        .into());
    }
    let file = if path.is_dir() {
        let json = path.join("tokenizer.json");
        if !json.is_file() && path.join("spiece.model").is_file() {
            return Err(format!(
                "Directory {} contains spiece.model without tokenizer.json: pass t5_tokenizer/tokenizer.json",
                path.display()
            )
            .into());
        }
        json
    } else {
        path.to_path_buf()
    };

    let mut tokenizer = Tokenizer::from_file(&file)
        .map_err(|e| format!("Load {role} tokenizer {}: {e}", file.display()))?;
    configure_truncation(&mut tokenizer, ANIMA_MAX_TEXT_TOKENS)?;
    Ok(tokenizer)
}

fn configure_truncation(tokenizer: &mut Tokenizer, max_length: usize) -> Result<()> {
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
            direction: TruncationDirection::Right,
        }))
        .map_err(|e| format!("Configure tokenizer truncation to {max_length}: {e}"))?;
    Ok(())
}

/// Encodes a prompt on the Qwen3 side (`add_special_tokens = false`, no chat
/// template). Empty prompts map to `ids = [0], mask = [0]` so the native
/// conditioner zeroes the single-token hidden state.
pub fn encode_anima_qwen(tokenizer: &Tokenizer, prompt: &str) -> Result<(Vec<u32>, Vec<i32>)> {
    let (ids, mask, _, _) = encode_anima_qwen_with_count(tokenizer, prompt)?;
    Ok((ids, mask))
}

fn encode_anima_qwen_with_count(
    tokenizer: &Tokenizer,
    prompt: &str,
) -> Result<(Vec<u32>, Vec<i32>, usize, Option<usize>)> {
    if prompt.is_empty() {
        return Ok((vec![0], vec![0], 0, None));
    }
    let mut tok = tokenizer.clone();
    tok.with_padding(None);
    let _ = tok.with_truncation(None);
    let enc = tok
        .encode(prompt, false)
        .map_err(|e| format!("Encode Qwen3 prompt: {e}"))?;
    let original_len = enc.get_ids().len();
    let (encoding, kept_byte_len) = if original_len > ANIMA_MAX_TEXT_TOKENS {
        configure_truncation(&mut tok, ANIMA_MAX_TEXT_TOKENS)?;
        let truncated = tok.encode(prompt, false)
            .map_err(|e| format!("Encode Qwen3 prompt: {e}"))?;
        let kept_byte_len = anima_truncation_offset(prompt, &enc, &truncated);
        (truncated, kept_byte_len)
    } else {
        (enc, None)
    };
    let ids = encoding.get_ids().to_vec();
    if ids.is_empty() {
        return Ok((vec![0], vec![0], 0, None));
    }
    let mask = vec![1i32; ids.len()];
    Ok((ids, mask, original_len, kept_byte_len))
}

/// Encodes a prompt on the T5 side (`add_special_tokens = true`) with
/// pre-postprocessor truncation to 512 so trailing `</s> = 1` is preserved.
/// Empty prompts produce `ids = [1], mask = [1]`.
pub fn encode_anima_t5(tokenizer: &Tokenizer, prompt: &str) -> Result<(Vec<u32>, Vec<i32>)> {
    let (ids, mask, _, _) = encode_anima_t5_with_count(tokenizer, prompt)?;
    Ok((ids, mask))
}

fn encode_anima_t5_with_count(
    tokenizer: &Tokenizer,
    prompt: &str,
) -> Result<(Vec<u32>, Vec<i32>, usize, Option<usize>)> {
    let mut tok = tokenizer.clone();
    tok.with_padding(None);
    let _ = tok.with_truncation(None);
    let enc = tok
        .encode(prompt, true)
        .map_err(|e| format!("Encode T5 prompt: {e}"))?;
    let original_len = enc.get_ids().len();
    let (encoding, kept_byte_len) = if original_len > ANIMA_MAX_TEXT_TOKENS {
        configure_truncation(&mut tok, ANIMA_MAX_TEXT_TOKENS)?;
        let truncated = tok.encode(prompt, true)
            .map_err(|e| format!("Encode T5 prompt: {e}"))?;
        let kept_byte_len = anima_truncation_offset(prompt, &enc, &truncated);
        (truncated, kept_byte_len)
    } else {
        (enc, None)
    };
    let ids = encoding.get_ids().to_vec();
    if ids.is_empty() {
        return Err("T5 tokenizer returned zero tokens (expected trailing </s> = 1)".into());
    }
    if ids.len() > ANIMA_MAX_TEXT_TOKENS {
        return Err(format!(
            "T5 tokenizer exceeded max length {ANIMA_MAX_TEXT_TOKENS}: got {}",
            ids.len()
        )
        .into());
    }
    let mask = vec![1i32; ids.len()];
    Ok((ids, mask, original_len, kept_byte_len))
}

fn anima_truncation_offset(
    prompt: &str,
    full: &tokenizers::Encoding,
    truncated: &tokenizers::Encoding,
) -> Option<usize> {
    // T5 reserves room for its EOS token when it truncates the input.
    let kept_tokens = truncated.get_special_tokens_mask().iter().filter(|&&mask| mask == 0).count();
    full.get_offsets().iter()
        .zip(full.get_special_tokens_mask())
        .filter(|&(_, &mask)| mask == 0)
        .nth(kept_tokens)
        .map(|(&(start, _), _)| prompt.floor_char_boundary(start))
}

/// Encodes a prompt through both Qwen3 and T5 tokenizers and reports original token counts.
pub fn encode_anima_prompt_with_stats(
    qwen_tokenizer: &Tokenizer,
    t5_tokenizer: &Tokenizer,
    prompt: &str,
) -> Result<AnimaPromptEncoding> {
    let (qwen_ids, qwen_mask, qwen_original_tokens, qwen_kept) =
        encode_anima_qwen_with_count(qwen_tokenizer, prompt)?;
    let (t5_ids, t5_mask, t5_original_tokens, t5_kept) =
        encode_anima_t5_with_count(t5_tokenizer, prompt)?;
    Ok(AnimaPromptEncoding {
        tokens: AnimaPromptTokens {
            qwen_ids,
            qwen_mask,
            t5_ids,
            t5_mask,
        },
        qwen_original_tokens,
        t5_original_tokens,
        kept_byte_len: qwen_kept.into_iter().chain(t5_kept).min(),
    })
}

/// Encodes a prompt through both Qwen3 and T5 tokenizers.
pub fn encode_anima_prompt(
    qwen_tokenizer: &Tokenizer,
    t5_tokenizer: &Tokenizer,
    prompt: &str,
) -> Result<AnimaPromptTokens> {
    Ok(encode_anima_prompt_with_stats(qwen_tokenizer, t5_tokenizer, prompt)?.tokens)
}

fn c_path(path: &Path) -> Result<CString> {
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

fn c_error_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn build_er_sde3_step_coeffs(sigmas: &[f32]) -> Vec<NativeErSde3StepCoeffs> {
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
        out.push(NativeErSde3StepCoeffs::from(coeffs));
    }
    out
}

fn validate_token_pair(tokens: &AnimaPromptTokens, branch: &str) -> Result<()> {
    if tokens.qwen_ids.is_empty() || tokens.qwen_ids.len() != tokens.qwen_mask.len() {
        return Err(format!("Anima {branch} Qwen tokens and mask must be non-empty and equal length").into());
    }
    if tokens.t5_ids.is_empty() || tokens.t5_ids.len() != tokens.t5_mask.len() {
        return Err(format!("Anima {branch} T5 tokens and mask must be non-empty and equal length").into());
    }
    Ok(())
}

fn next_stage_after(step: AnimaRunStep) -> AnimaRunStage {
    if step.done {
        return AnimaRunStage::Done;
    }
    match step.stage {
        AnimaRunStage::EncodeText => {
            if step.step_index >= step.total_steps {
                AnimaRunStage::EncodeConditioner
            } else {
                AnimaRunStage::EncodeText
            }
        }
        AnimaRunStage::EncodeConditioner => AnimaRunStage::PrepareDit,
        AnimaRunStage::PrepareDit => {
            if step.step_index >= step.total_steps {
                AnimaRunStage::WarmResidentDit
            } else {
                AnimaRunStage::PrepareDit
            }
        }
        AnimaRunStage::WarmResidentDit => {
            if step.step_index >= step.total_steps {
                AnimaRunStage::DenoiseStep
            } else {
                AnimaRunStage::WarmResidentDit
            }
        }
        AnimaRunStage::DenoiseStep => {
            if step.step_index + 1 >= step.total_steps {
                AnimaRunStage::DecodeVae
            } else {
                AnimaRunStage::DenoiseStep
            }
        }
        AnimaRunStage::DecodeVae | AnimaRunStage::Done => AnimaRunStage::Done,
    }
}

fn with_vae_cache<B: crate::governor::LimitBackend, T>(
    arbiter: &crate::governor::WiredLimitArbiter<B>,
    manage_cache_limit: bool,
    last_step: Option<AnimaRunStep>,
    advance: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let decode_vae = last_step.is_some_and(|step| {
        step.stage == AnimaRunStage::DenoiseStep && step.step_index + 1 == step.total_steps
    });
    let mut cache = (manage_cache_limit && decode_vae)
        .then(|| arbiter.cache_ceiling_lease(ANIMA_LOAD_CACHE_CEILING_BYTES))
        .transpose()?;
    let result = advance();
    if let Some(cache) = cache.as_mut() {
        let finish = cache.finish();
        if result.is_ok() {
            finish?;
        }
    }
    result
}

fn with_stage_cache<B: crate::governor::LimitBackend, T>(
    arbiter: &crate::governor::WiredLimitArbiter<B>,
    manage_cache_limit: bool,
    next_stage: AnimaRunStage,
    last_step: Option<AnimaRunStep>,
    advance: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if next_stage == AnimaRunStage::DecodeVae {
        return with_vae_cache(arbiter, manage_cache_limit, last_step, advance);
    }
    let scoped = matches!(
        next_stage,
        AnimaRunStage::EncodeText
            | AnimaRunStage::PrepareDit
            | AnimaRunStage::WarmResidentDit
    );
    let mut cache = (manage_cache_limit && scoped)
        .then(|| arbiter.cache_ceiling_lease(ANIMA_LOAD_CACHE_CEILING_BYTES))
        .transpose()?;
    let result = advance();
    if let Some(cache) = cache.as_mut() {
        let finish = cache.finish();
        if result.is_ok() {
            finish?;
        }
    }
    result
}

/// Stateful staged Anima generation handle yielding at stage and denoising-step boundaries.
pub struct AnimaRun {
    ptr: NonNull<c_void>,
    last_step: Option<AnimaRunStep>,
    next_stage: AnimaRunStage,
    manage_cache_limit: bool,
}

impl Drop for AnimaRun {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `vf_anima_run_new` and is freed once on drop.
        unsafe { vf_anima_run_free(self.ptr.as_ptr()) };
    }
}

impl AnimaRun {
    /// Creates a new idle Anima run handle without allocating GPU tensors until [`Self::advance`].
    pub fn new(request: &AnimaRunRequest<'_>) -> Result<Self> {
        if [request.width, request.height]
            .into_iter()
            .any(|n| !(ANIMA_MIN_DIM..=ANIMA_MAX_DIM).contains(&n) || n % 16 != 0)
        {
            return Err("Anima width and height must be multiples of 16 from 16 to 4096".into());
        }
        if request.steps == 0 {
            return Err("Anima steps must be at least 1".into());
        }
        if !request.cfg_scale.is_finite() || request.cfg_scale < 0.0 {
            return Err("Anima cfg_scale must be finite and non-negative".into());
        }
        if !request.shift.is_finite() || request.shift <= 0.0 {
            return Err("Anima shift must be finite and positive".into());
        }

        validate_token_pair(request.positive, "positive")?;
        let use_cfg = (request.cfg_scale - 1.0).abs() > 1e-6;
        let neg = if use_cfg {
            let neg = request
                .negative
                .ok_or("Anima cfg_scale != 1.0 requires negative prompt tokens")?;
            validate_token_pair(neg, "negative")?;
            Some(neg)
        } else {
            None
        };

        let sigmas = static_shift_sigmas(request.steps, request.shift, request.schedule)
            .map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;

        let (sampler_kind, er_sde_coeffs) = match request.sampler {
            FlowSampler::Euler => (0, Vec::new()),
            FlowSampler::ErSde3 => (1, build_er_sde3_step_coeffs(&sigmas)),
        };

        let text_encoder = c_path(&request.paths.text_encoder)?;
        let conditioner = request
            .paths
            .text_conditioner
            .as_deref()
            .map(c_path)
            .transpose()?;
        let transformer = c_path(&request.paths.transformer)?;
        let vae = c_path(&request.paths.vae)?;
        let noise_file = request.noise_file.map(c_path).transpose()?;
        let dump_dir = request.dump_stages_dir.map(c_path).transpose()?;

        let lora_cpaths: Vec<CString> = request
            .loras
            .iter()
            .map(|l| c_path(&l.path))
            .collect::<Result<_>>()?;
        let lora_ptrs: Vec<*const c_char> = lora_cpaths.iter().map(|s| s.as_ptr()).collect();
        let lora_scales: Vec<f32> = request.loras.iter().map(|l| l.scale).collect();

        let native_req = NativeAnimaRequest {
            text_encoder: text_encoder.as_ptr(),
            conditioner: conditioner.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            transformer: transformer.as_ptr(),
            vae: vae.as_ptr(),
            output: ptr::null(),
            noise_file: noise_file.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            dump_stages_dir: dump_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            lora_paths: if lora_ptrs.is_empty() {
                ptr::null()
            } else {
                lora_ptrs.as_ptr()
            },
            lora_scales: if lora_scales.is_empty() {
                ptr::null()
            } else {
                lora_scales.as_ptr()
            },
            lora_count: lora_ptrs.len(),
            pos_qwen_ids: request.positive.qwen_ids.as_ptr(),
            pos_qwen_mask: request.positive.qwen_mask.as_ptr(),
            pos_qwen_len: request.positive.qwen_ids.len(),
            pos_t5_ids: request.positive.t5_ids.as_ptr(),
            pos_t5_mask: request.positive.t5_mask.as_ptr(),
            pos_t5_len: request.positive.t5_ids.len(),
            neg_qwen_ids: neg.map_or(ptr::null(), |n| n.qwen_ids.as_ptr()),
            neg_qwen_mask: neg.map_or(ptr::null(), |n| n.qwen_mask.as_ptr()),
            neg_qwen_len: neg.map_or(0, |n| n.qwen_ids.len()),
            neg_t5_ids: neg.map_or(ptr::null(), |n| n.t5_ids.as_ptr()),
            neg_t5_mask: neg.map_or(ptr::null(), |n| n.t5_mask.as_ptr()),
            neg_t5_len: neg.map_or(0, |n| n.t5_ids.len()),
            sigmas: sigmas.as_ptr(),
            sigma_count: sigmas.len(),
            er_sde_coeffs: if er_sde_coeffs.is_empty() {
                ptr::null()
            } else {
                er_sde_coeffs.as_ptr()
            },
            sampler_kind,
            cfg_scale: request.cfg_scale,
            width: request.width,
            height: request.height,
            seed: request.seed,
        };

        let mut raw_run: *mut c_void = ptr::null_mut();
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `vf_anima_run_new` copies all request slices and strings before returning.
        let rc = unsafe {
            vf_anima_run_new(
                &native_req,
                &mut raw_run,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        let ptr = NonNull::new(raw_run)
            .ok_or("vf_anima_run_new succeeded with null handle")?;
        Ok(Self {
            ptr,
            last_step: None,
            next_stage: AnimaRunStage::EncodeText,
            manage_cache_limit: request.manage_cache_limit,
        })
    }

    /// Tokenizes a high-level [`AnimaRequest`] and creates a stepped [`AnimaRun`].
    pub fn from_request(request: &AnimaRequest<'_>, manage_cache_limit: bool) -> Result<Self> {
        let qwen_tok = load_anima_tokenizer(&request.paths.qwen_tokenizer, "Qwen3")?;
        let t5_tok = load_anima_tokenizer(&request.paths.t5_tokenizer, "T5")?;
        let pos = encode_anima_prompt(&qwen_tok, &t5_tok, request.prompt)?;

        let use_cfg = (request.cfg_scale - 1.0).abs() > 1e-6;
        let neg = if use_cfg {
            Some(encode_anima_prompt(&qwen_tok, &t5_tok, request.negative_prompt)?)
        } else {
            None
        };

        let run_req = AnimaRunRequest {
            paths: request.paths,
            positive: &pos,
            negative: neg.as_ref(),
            noise_file: request.noise_file,
            dump_stages_dir: request.dump_stages_dir,
            loras: request.loras,
            sampler: request.sampler,
            schedule: request.schedule,
            steps: request.steps,
            cfg_scale: request.cfg_scale,
            shift: request.shift,
            width: request.width,
            height: request.height,
            seed: request.seed,
            manage_cache_limit,
        };
        Self::new(&run_req)
    }

    /// Advances execution by one stage or one denoising step and yields at the boundary.
    pub fn advance(&mut self) -> Result<AnimaRunStep> {
        self.advance_with_arbiter(crate::governor::WiredLimitArbiter::global())
    }

    /// Advances one tick while scoping the load or VAE cache ceiling lease strictly to this tick.
    pub fn advance_with_arbiter<B: crate::governor::LimitBackend>(
        &mut self,
        arbiter: &crate::governor::WiredLimitArbiter<B>,
    ) -> Result<AnimaRunStep> {
        let manage_cache_limit = self.manage_cache_limit;
        let next_stage = self.next_stage;
        let last_step = self.last_step;
        with_stage_cache(arbiter, manage_cache_limit, next_stage, last_step, || {
            self.advance_native()
        })
    }

    fn advance_native(&mut self) -> Result<AnimaRunStep> {
        let mut raw = NativeAnimaRunStep::default();
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.ptr` is a valid non-null handle owned exclusively by `&mut self`.
        let rc = unsafe {
            vf_anima_run_step(
                self.ptr.as_ptr(),
                &mut raw,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        let step = AnimaRunStep {
            stage: AnimaRunStage::try_from(raw.stage)?,
            done: raw.done,
            step_index: raw.step_index,
            total_steps: raw.total_steps,
        };
        // Keep the native stage even if restoring the temporary cache limit fails.
        self.last_step = Some(step);
        self.next_stage = next_stage_after(step);
        Ok(step)
    }

    /// Returns the most recent completed step reported by [`Self::advance`], if any.
    pub fn last_step(&self) -> Option<AnimaRunStep> {
        self.last_step
    }

    /// Returns the stage that the next [`Self::advance`] call will execute.
    pub fn next_stage(&self) -> AnimaRunStage {
        self.next_stage
    }

    /// Takes the evaluated host `RGB8` image bytes (`width * height * 3`) once decoding is done.
    pub fn take_rgb8(&mut self) -> Result<(u32, u32, Vec<u8>)> {
        let mut width = 0u32;
        let mut height = 0u32;
        let mut len = 0usize;
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.ptr` is valid and `vf_anima_free_u8_buf` frees the returned allocation.
        let raw = unsafe {
            vf_anima_run_take_rgb8(
                self.ptr.as_ptr(),
                &mut width,
                &mut height,
                &mut len,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if raw.is_null() {
            return Err(c_error_string(&error_buf).into());
        }
        let data = if len == 0 {
            Vec::new()
        } else {
            // SAFETY: `raw` points to `len` initialized `u8` bytes from `vf_anima_run_take_rgb8`.
            unsafe { std::slice::from_raw_parts(raw, len) }.to_vec()
        };
        // SAFETY: `raw` was allocated by `vf_anima_run_take_rgb8`.
        unsafe { vf_anima_free_u8_buf(raw) };
        Ok((width, height, data))
    }

    /// Writes the decoded `RGB8` image as a PNG file.
    pub fn write_png(&mut self, output: &Path) -> Result<()> {
        let c_out = c_path(output)?;
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.ptr` and `c_out` are valid for the duration of the synchronous call.
        let rc = unsafe {
            vf_anima_run_write_png(
                self.ptr.as_ptr(),
                c_out.as_ptr(),
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        Ok(())
    }

    /// Reads the current timing and architecture receipt for this run.
    pub fn receipt(&self) -> Result<AnimaReceipt> {
        let mut receipt = AnimaReceipt::default();
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.ptr` and `&mut receipt` are valid for the duration of the call.
        let rc = unsafe {
            vf_anima_run_receipt(
                self.ptr.as_ptr(),
                &mut receipt,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        Ok(receipt)
    }
}

/// Runs the staged sequential Anima pipeline natively on Apple MLX.
pub fn generate_anima_image(request: &AnimaRequest<'_>) -> Result<AnimaReceipt> {
    let mut run = AnimaRun::from_request(request, true)?;
    while !run.advance()?.is_done() {}
    run.write_png(request.output)?;
    run.receipt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::str::FromStr;

    fn synthetic_qwen_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<pad>": 0, "<eos>": 1, "anime": 2, "sky": 3, "cloud": 4, "中文": 5},
                "unk_token": "<eos>"
            },
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "<eos>", "type_id": 0}}
                ],
                "pair": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "<eos>", "type_id": 0}}
                ],
                "special_tokens": {
                    "<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]}
                }
            }
        }"#;
        Tokenizer::from_str(json).unwrap()
    }

    fn synthetic_t5_tokenizer() -> Tokenizer {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<pad>": 0, "</s>": 1, "anime": 2, "sky": 3, "cloud": 4, "中文": 5},
                "unk_token": "</s>"
            },
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "pair": [
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "special_tokens": {
                    "</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}
                }
            }
        }"#;
        Tokenizer::from_str(json).unwrap()
    }

    #[test]
    fn managed_vae_decode_scopes_the_cache_ceiling() {
        use crate::governor::{LimitBackend, UnloadBarrierSnapshot, WiredLimitArbiter};
        use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
        #[derive(Clone)]
        struct CacheBackend(Arc<AtomicU64>);
        impl LimitBackend for CacheBackend {
            fn exchange_wired_limit(&self, _: u64) -> std::result::Result<u64, String> {
                unreachable!()
            }
            fn exchange_cache_limit(&self, limit: u64) -> std::result::Result<u64, String> {
                Ok(self.0.swap(limit, Ordering::Relaxed))
            }
            fn purge_tls_caches(&self) {}
            fn sync_all_streams(&self) -> std::result::Result<(), String> { Ok(()) }
            fn clear_cache(&self) -> std::result::Result<(), String> { Ok(()) }
            fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> { None }
        }

        let original = 768 << 20;
        let cache = Arc::new(AtomicU64::new(original));
        let arbiter = WiredLimitArbiter::with_backend(CacheBackend(cache.clone()), None, None);
        let denoised = AnimaRunStep {
            stage: AnimaRunStage::DenoiseStep, done: false, step_index: 1, total_steps: 2,
        };
        for (manage, step, expected) in [
            (true, Some(denoised), 512 << 20),
            (false, Some(denoised), original),
            (true, None, original),
        ] {
            with_vae_cache(&arbiter, manage, step, || {
                assert_eq!(cache.load(Ordering::Relaxed), expected);
                Ok(())
            }).unwrap();
            assert_eq!(cache.load(Ordering::Relaxed), original);
            assert_eq!(arbiter.active_slot_count(), 0);
        }
    }

    #[test]
    fn stage_cache_ceiling_scopes_load_and_vae_ticks_and_restores_on_error() {
        use crate::governor::{LimitBackend, UnloadBarrierSnapshot, WiredDemand, WiredLimitArbiter};
        use std::sync::{Arc, atomic::{AtomicU64, Ordering}};

        #[derive(Clone)]
        struct TrackingBackend {
            wired: Arc<AtomicU64>,
            cache: Arc<AtomicU64>,
            ceiling_hits: Arc<AtomicU64>,
        }
        impl LimitBackend for TrackingBackend {
            fn exchange_wired_limit(&self, limit: u64) -> std::result::Result<u64, String> {
                Ok(self.wired.swap(limit, Ordering::AcqRel))
            }
            fn exchange_cache_limit(&self, limit: u64) -> std::result::Result<u64, String> {
                if limit == ANIMA_LOAD_CACHE_CEILING_BYTES {
                    self.ceiling_hits.fetch_add(1, Ordering::Relaxed);
                }
                Ok(self.cache.swap(limit, Ordering::AcqRel))
            }
            fn purge_tls_caches(&self) {}
            fn sync_all_streams(&self) -> std::result::Result<(), String> { Ok(()) }
            fn clear_cache(&self) -> std::result::Result<(), String> { Ok(()) }
            fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> { None }
        }

        let outer_cache = 2u64 << 30;
        let cache = Arc::new(AtomicU64::new(outer_cache));
        let ceiling_hits = Arc::new(AtomicU64::new(0));
        let arbiter = WiredLimitArbiter::with_backend(
            TrackingBackend {
                wired: Arc::new(AtomicU64::new(32u64 << 30)),
                cache: cache.clone(),
                ceiling_hits: ceiling_hits.clone(),
            },
            None,
            None,
        );
        let _outer = arbiter
            .lease(WiredDemand {
                cache_limit_bytes: Some(outer_cache),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(cache.load(Ordering::Acquire), outer_cache);

        let final_denoise = AnimaRunStep {
            stage: AnimaRunStage::DenoiseStep,
            done: false,
            step_index: 1,
            total_steps: 2,
        };
        let cases = [
            (AnimaRunStage::EncodeText, true, None, ANIMA_LOAD_CACHE_CEILING_BYTES),
            (AnimaRunStage::EncodeText, false, None, outer_cache),
            (AnimaRunStage::EncodeConditioner, true, None, outer_cache),
            (AnimaRunStage::PrepareDit, true, None, ANIMA_LOAD_CACHE_CEILING_BYTES),
            (AnimaRunStage::PrepareDit, false, None, outer_cache),
            (AnimaRunStage::WarmResidentDit, true, None, ANIMA_LOAD_CACHE_CEILING_BYTES),
            (AnimaRunStage::WarmResidentDit, false, None, outer_cache),
            (AnimaRunStage::DenoiseStep, true, None, outer_cache),
            (AnimaRunStage::DecodeVae, true, Some(final_denoise), ANIMA_LOAD_CACHE_CEILING_BYTES),
            (AnimaRunStage::DecodeVae, false, Some(final_denoise), outer_cache),
            (AnimaRunStage::Done, true, None, outer_cache),
        ];

        for (stage, manage, last_step, expected) in cases {
            let hits_before = ceiling_hits.load(Ordering::Relaxed);
            with_stage_cache(&arbiter, manage, stage, last_step, || {
                assert_eq!(cache.load(Ordering::Acquire), expected, "{stage:?}");
                Ok(())
            })
            .unwrap();
            assert_eq!(cache.load(Ordering::Acquire), outer_cache, "{stage:?} ok restore");
            if expected == ANIMA_LOAD_CACHE_CEILING_BYTES {
                assert_eq!(ceiling_hits.load(Ordering::Relaxed), hits_before + 1);
            } else {
                assert_eq!(ceiling_hits.load(Ordering::Relaxed), hits_before);
            }

            let err = with_stage_cache(&arbiter, manage, stage, last_step, || -> Result<()> {
                assert_eq!(cache.load(Ordering::Acquire), expected, "{stage:?} err");
                Err("injected stage failure".into())
            });
            assert!(err.is_err());
            assert_eq!(cache.load(Ordering::Acquire), outer_cache, "{stage:?} err restore");
        }

        // Verify deterministic stage transitions across multi-tick boundaries.
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::EncodeText, done: false, step_index: 4, total_steps: 6,
            }),
            AnimaRunStage::EncodeText
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::EncodeText, done: false, step_index: 6, total_steps: 6,
            }),
            AnimaRunStage::EncodeConditioner
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::EncodeConditioner, done: false, step_index: 1, total_steps: 1,
            }),
            AnimaRunStage::PrepareDit
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::PrepareDit, done: false, step_index: 2, total_steps: 5,
            }),
            AnimaRunStage::PrepareDit
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::PrepareDit, done: false, step_index: 5, total_steps: 5,
            }),
            AnimaRunStage::WarmResidentDit
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::WarmResidentDit, done: false, step_index: 1, total_steps: 2,
            }),
            AnimaRunStage::WarmResidentDit
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::WarmResidentDit, done: false, step_index: 2, total_steps: 2,
            }),
            AnimaRunStage::DenoiseStep
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::WarmResidentDit, done: false, step_index: 0, total_steps: 0,
            }),
            AnimaRunStage::DenoiseStep
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::DenoiseStep, done: false, step_index: 0, total_steps: 2,
            }),
            AnimaRunStage::DenoiseStep
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::DenoiseStep, done: false, step_index: 1, total_steps: 2,
            }),
            AnimaRunStage::DecodeVae
        );
        assert_eq!(
            next_stage_after(AnimaRunStep {
                stage: AnimaRunStage::DecodeVae, done: true, step_index: 2, total_steps: 2,
            }),
            AnimaRunStage::Done
        );
    }

    #[test]
    fn empty_prompt_produces_asymmetric_qwen_and_t5_tokens() {
        let qwen = synthetic_qwen_tokenizer();
        let t5 = synthetic_t5_tokenizer();
        let toks = encode_anima_prompt(&qwen, &t5, "").unwrap();
        assert_eq!(toks.qwen_ids, vec![0]);
        assert_eq!(toks.qwen_mask, vec![0]);
        assert_eq!(toks.t5_ids, vec![ANIMA_T5_EOS_ID]);
        assert_eq!(toks.t5_mask, vec![1]);
    }

    #[test]
    fn long_prompt_truncates_to_512_and_preserves_t5_eos() {
        let qwen = synthetic_qwen_tokenizer();
        let t5 = synthetic_t5_tokenizer();
        let kept = format!("{}中文  ", "中文 anime ".repeat(255));
        let prompt = format!("{kept}anime {}", "中文 anime ".repeat(44));
        let encoding = encode_anima_prompt_with_stats(&qwen, &t5, &prompt).unwrap();
        assert_eq!(encoding.kept_byte_len, Some(kept.len()));
        assert!(prompt.is_char_boundary(encoding.kept_byte_len.unwrap()));
        let toks = encoding.tokens;
        assert_eq!(toks.qwen_ids.len(), ANIMA_MAX_TEXT_TOKENS);
        assert_eq!(toks.qwen_mask.len(), ANIMA_MAX_TEXT_TOKENS);
        assert!(toks.qwen_ids.chunks_exact(2).all(|pair| pair == [5, 2]));

        assert_eq!(toks.t5_ids.len(), ANIMA_MAX_TEXT_TOKENS);
        assert_eq!(toks.t5_mask.len(), ANIMA_MAX_TEXT_TOKENS);
        assert_eq!(toks.t5_ids[ANIMA_MAX_TEXT_TOKENS - 1], ANIMA_T5_EOS_ID);
        assert_eq!(toks.t5_ids[ANIMA_MAX_TEXT_TOKENS - 2], 5);
        assert!(toks.t5_ids[..ANIMA_MAX_TEXT_TOKENS - 2].chunks_exact(2).all(|pair| pair == [5, 2]));
    }

    #[test]
    fn bare_spiece_model_fails_closed() {
        let err = load_anima_tokenizer(Path::new("/tmp/spiece.model"), "T5").unwrap_err();
        assert!(err.to_string().contains("tokenizer.json"));

        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("vf_anima_spiece_test_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("spiece.model"), b"fake").unwrap();
        let dir_err = load_anima_tokenizer(&tmp, "T5").unwrap_err();
        assert!(dir_err.to_string().contains("tokenizer.json"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn er_sde3_coeffs_pass_most_recent_sigmas_first() {
        let sigmas = static_shift_sigmas(10, ANIMA_DEFAULT_SHIFT, FlowSchedule::Simple).unwrap();
        let coeffs = build_er_sde3_step_coeffs(&sigmas);
        assert_eq!(coeffs.len(), 10);

        for k in 0..10 {
            let expected = match k {
                0 => er_sde3_step_coeffs(sigmas[0], sigmas[1], &[]),
                1 => er_sde3_step_coeffs(sigmas[1], sigmas[2], &[sigmas[0]]),
                _ => er_sde3_step_coeffs(sigmas[k], sigmas[k + 1], &[sigmas[k - 1], sigmas[k - 2]]),
            };
            assert_eq!(coeffs[k].x_scale.to_bits(), expected.x_scale.to_bits());
            assert_eq!(coeffs[k].d0_scale.to_bits(), expected.d0_scale.to_bits());
            assert_eq!(coeffs[k].d1_scale.to_bits(), expected.d1_scale.to_bits());
            assert_eq!(coeffs[k].d2_scale.to_bits(), expected.d2_scale.to_bits());
            assert_eq!(coeffs[k].noise_scale.to_bits(), expected.noise_scale.to_bits());
        }

        // Step k=3 must differ from passing oldest-first [sigmas[0], sigmas[1]].
        let wrong = er_sde3_step_coeffs(sigmas[3], sigmas[4], &sigmas[..3]);
        assert_ne!(coeffs[3].d1_scale.to_bits(), wrong.d1_scale.to_bits());
    }

    #[test]
    fn anima_run_stage_and_step_helpers() {
        assert_eq!(AnimaRunStage::try_from(0).unwrap(), AnimaRunStage::EncodeText);
        assert_eq!(AnimaRunStage::try_from(1).unwrap(), AnimaRunStage::EncodeConditioner);
        assert_eq!(AnimaRunStage::try_from(2).unwrap(), AnimaRunStage::PrepareDit);
        assert_eq!(AnimaRunStage::try_from(3).unwrap(), AnimaRunStage::WarmResidentDit);
        assert_eq!(AnimaRunStage::try_from(4).unwrap(), AnimaRunStage::DenoiseStep);
        assert_eq!(AnimaRunStage::try_from(5).unwrap(), AnimaRunStage::DecodeVae);
        assert_eq!(AnimaRunStage::try_from(6).unwrap(), AnimaRunStage::Done);
        assert!(AnimaRunStage::try_from(7).is_err());

        let pending = AnimaRunStep {
            stage: AnimaRunStage::DenoiseStep,
            done: false,
            step_index: 1,
            total_steps: 4,
        };
        assert!(!pending.is_done());

        let finished = AnimaRunStep {
            stage: AnimaRunStage::DecodeVae,
            done: true,
            step_index: 4,
            total_steps: 4,
        };
        assert!(finished.is_done());
        assert_eq!(
            std::mem::size_of::<NativeAnimaRunStep>(),
            std::mem::size_of::<usize>() * 3
        );
    }

    #[test]
    fn anima_run_new_validates_inputs_and_fails_closed_before_done() {
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("vf_anima_run_test_{pid}"));
        fs::create_dir(&root).unwrap();
        let paths = AnimaPaths {
            text_encoder: root.join("text_encoder.safetensors"),
            text_conditioner: None,
            transformer: root.join("dit.safetensors"),
            vae: root.join("vae.safetensors"),
            qwen_tokenizer: root.join("qwen/tokenizer.json"),
            t5_tokenizer: root.join("t5/tokenizer.json"),
            is_diffusers_layout: false,
        };
        for path in [&paths.text_encoder, &paths.transformer, &paths.vae] {
            fs::write(path, []).unwrap();
        }
        let pos = AnimaPromptTokens {
            qwen_ids: vec![2, 3],
            qwen_mask: vec![1, 1],
            t5_ids: vec![4, 1],
            t5_mask: vec![1, 1],
        };
        let base_req = || AnimaRunRequest {
            paths: &paths,
            positive: &pos,
            negative: None,
            noise_file: None,
            dump_stages_dir: None,
            loras: &[],
            sampler: FlowSampler::ErSde3,
            schedule: FlowSchedule::Simple,
            steps: 4,
            cfg_scale: 1.0,
            shift: ANIMA_DEFAULT_SHIFT,
            width: 64,
            height: 64,
            seed: 42,
            manage_cache_limit: false,
        };

        let mut bad_dim = base_req();
        bad_dim.width = 24;
        assert!(AnimaRun::new(&bad_dim).is_err());

        let mut zero_steps = base_req();
        zero_steps.steps = 0;
        assert!(AnimaRun::new(&zero_steps).is_err());

        let mut bad_cfg = base_req();
        bad_cfg.cfg_scale = 3.5;
        assert!(AnimaRun::new(&bad_cfg).is_err());

        let bad_toks = AnimaPromptTokens {
            qwen_ids: vec![1, 2],
            qwen_mask: vec![1],
            t5_ids: vec![1],
            t5_mask: vec![1],
        };
        let mut mismatch_req = base_req();
        mismatch_req.positive = &bad_toks;
        assert!(AnimaRun::new(&mismatch_req).is_err());

        let mut run = AnimaRun::new(&base_req()).unwrap();
        assert!(run.last_step().is_none());
        assert!(run.take_rgb8().is_err());
        assert!(run.write_png(&root.join("unused.png")).is_err());
        assert!(run.advance().is_err());
        drop(run);

        fs::remove_file(&paths.text_encoder).unwrap();
        assert!(AnimaRun::new(&base_req()).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
