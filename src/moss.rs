//! Native MLX text-to-image inference, F_NOCACHE static FP32 LoRA fusion,
//! and block-group yielding (`MossRun::advance`) for `MOSS-Image`.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::ffi::{CString, c_char, c_int, c_void};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use crate::moss_lora::{
    AdapterOpKind, LoraOp, LoraPlan, MossLoraLayer, PreparedLoras, PristineSource, SafetensorsDType,
    TargetModel, VariantKey, VariantLease, VariantLeaseManager, normalize_lora_layers,
};
use crate::precision::ImagePrecision;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Encode a MOSS prompt, including the chat wrapper for plain text.
pub fn encode_prompt(tokenizer: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
    let formatted;
    let text = if text.starts_with("<|im_start|>") {
        text
    } else {
        formatted = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            text.trim()
        );
        &formatted
    };
    let mut untruncated;
    let tokenizer = if tokenizer.get_truncation().is_some() {
        untruncated = tokenizer.clone();
        untruncated.with_truncation(None)?;
        &untruncated
    } else {
        tokenizer
    };
    let encoding = tokenizer.encode(text, false)?;
    let ids = encoding.get_ids();
    if ids.is_empty() {
        return Err("Image prompt must contain tokens".into());
    }
    Ok(ids.to_vec())
}

/// Default number of DiT blocks executed per `MossRun::advance` slice (`~250 ms` on Apple Silicon).
pub const DEFAULT_MOSS_MAX_BLOCKS: usize = 6;

/// Default flow shift of the sigma schedule.
pub const MOSS_SHIFT: f32 = 5.0;

pub struct ImageRequest<'a> {
    pub transformer: &'a Path,
    pub text_encoder: &'a Path,
    pub vae: &'a Path,
    pub output: &'a Path,
    pub noise: Option<&'a Path>,
    pub dump: Option<&'a Path>,
    pub positive: &'a [u32],
    pub negative: &'a [u32],
    pub sigmas: &'a [f32],
    pub sampler: MossSampler,
    pub seed: u64,
    pub width: i32,
    pub height: i32,
    pub guidance: f32,
}

pub struct ImageOutput<'a> {
    pub output: &'a Path,
    pub noise: Option<&'a Path>,
    pub dump: Option<&'a Path>,
    pub seed: u64,
}

#[derive(Clone, Copy, Default)]
#[repr(i32)]
pub enum DenoiseRoute {
    #[default]
    Environment = 0,
    Sequential = 1,
    Paired = 2,
    PairedPrecast = 3,
    /// Use the environment CFG route and keep resident blocks in checkpoint dtype.
    StagedEnvironment = 4,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum DenoisePrecision {
    Exact = 0,
    #[default]
    Auto = 1,
    Fast = 2,
}

impl DenoisePrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Auto => "auto",
            Self::Fast => "fast",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum MossSampler {
    #[default]
    Euler = 0,
    UniPc = 1,
}

impl MossSampler {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::UniPc => "unipc",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "euler" => Ok(Self::Euler),
            "unipc" => Ok(Self::UniPc),
            _ => Err(format!("Use euler or unipc for --sampler, got `{raw}`").into()),
        }
    }
}

/// Settings of one image request, resolved from its precision. The resident model never stores them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub precision: ImagePrecision,
    /// Numeric route of the block projections. `fast` and `veryfast` only change the schedule.
    pub route: DenoisePrecision,
    pub sampler: MossSampler,
    pub steps: usize,
}

impl ImagePlan {
    pub const fn new(precision: ImagePrecision) -> Self {
        let (route, sampler, steps) = match precision {
            ImagePrecision::Exact => (DenoisePrecision::Exact, MossSampler::Euler, 50),
            ImagePrecision::Auto => (DenoisePrecision::Auto, MossSampler::Euler, 50),
            ImagePrecision::Fast => (DenoisePrecision::Auto, MossSampler::UniPc, 30),
            ImagePrecision::VeryFast => (DenoisePrecision::Auto, MossSampler::UniPc, 15),
        };
        Self { precision, route, sampler, steps }
    }

    /// Default sigma schedule of this plan at the given flow shift.
    pub fn sigmas(&self, shift: f32) -> Vec<f32> {
        match self.precision {
            ImagePrecision::VeryFast => beta_shift_sigmas(self.steps, shift),
            ImagePrecision::Exact | ImagePrecision::Auto | ImagePrecision::Fast => {
                sgm_uniform_sigmas(self.steps, shift)
            }
        }
    }
}

/// Settings that shape the loaded weights and the experimental routes of a model.
#[derive(Clone, Copy, Default)]
pub struct DenoiseOptions {
    pub route: DenoiseRoute,
    pub precision: DenoisePrecision,
}

#[derive(Clone)]
#[repr(C)]
pub struct ImageReceipt {
    pub seconds: f64,
    pub first_step_seconds: f64,
    pub steady_p50_seconds: f64,
    pub steady_p90_seconds: f64,
    pub steady_p95_seconds: f64,
    pub steady_p99_seconds: f64,
    pub full_steps: usize,
    pub cached_steps: usize,
    pub probe_fallbacks: usize,
    pub bf16_steps: usize,
    pub nonfinite_fallbacks: usize,
    pub precision_used: DenoisePrecision,
}

impl Default for ImageReceipt {
    fn default() -> Self {
        Self {
            seconds: 0.0,
            first_step_seconds: 0.0,
            steady_p50_seconds: 0.0,
            steady_p90_seconds: 0.0,
            steady_p95_seconds: 0.0,
            steady_p99_seconds: 0.0,
            full_steps: 0,
            cached_steps: 0,
            probe_fallbacks: 0,
            bf16_steps: 0,
            nonfinite_fallbacks: 0,
            precision_used: DenoisePrecision::Exact,
        }
    }
}

/// Progress snapshot returned after each `MossRun::advance(max_blocks)` yield.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MossStepProgress {
    pub done: bool,
    pub vae_decoded: bool,
    pub current_step: usize,
    pub total_steps: usize,
    pub current_block: usize,
    pub blocks_per_step: usize,
    pub blocks_executed_in_call: usize,
}

/// In-memory decoded RGB frame for zero-PNG-roundtrip handoff to post-processing upscalers.
#[derive(Clone, Debug)]
pub struct MossImageFrame {
    pub width: u32,
    pub height: u32,
    pub rgb_u8: Vec<u8>,
    pub rgb_f32: Vec<f32>,
}

/// Request parameters for stateful `MossRun` execution.
pub struct MossRunRequest<'a> {
    pub sigmas: Option<&'a [f32]>,
    pub sampler: MossSampler,
    /// `Exact` runs the exact route on any model. A model opened with `Exact` keeps that route for every run.
    /// Without LoRA adapters an exact run matches a model opened with `Exact` bit for bit. Adapters fuse at the
    /// precision the model was opened with, so FP32 fusion needs a model opened with `Exact`.
    pub precision: DenoisePrecision,
    pub seed: u64,
    pub width: i32,
    pub height: i32,
    pub guidance: f32,
    pub noise: Option<&'a Path>,
    pub dump: Option<&'a Path>,
    pub loras: &'a [MossLoraLayer],
}

/// SGM Uniform schedule with flow shift, the default of `exact`, `auto` and `fast`.
pub fn sgm_uniform_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let shifted = |t: f32| shift * t / (1.0 + (shift - 1.0) * t);
    let minimum = shifted(0.001);
    let mut values = (0..steps)
        .map(|step| shifted(1.0 - (1.0 - minimum) * step as f32 / steps as f32))
        .collect::<Vec<_>>();
    values[0] = 1.0;
    values.push(0.0);
    values
}

/// Shape of the symmetric Beta distribution behind [`beta_shift_sigmas`].
const BETA_SHAPE: f64 = 0.6;

/// Quantiles of Beta(0.6, 0.6) at evenly spaced probabilities with flow shift, the default of `veryfast`. It places
/// more steps near both ends than [`sgm_uniform_sigmas`], which lowers the last sigma before zero.
fn beta_shift_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let shift = f64::from(shift);
    let mut values = (0..steps)
        .map(|step| {
            // The distribution is symmetric, so the smaller tail gives both `t` and `1 - t` without cancellation.
            let tail = beta_lower_quantile(step.min(steps - step) as f64 / steps as f64);
            let (t, rest) = if 2 * step <= steps { (1.0 - tail, tail) } else { (tail, 1.0 - tail) };
            (shift * t / (shift * t + rest)) as f32
        })
        .collect::<Vec<_>>();
    values.push(0.0);
    values
}

/// Inverse CDF of Beta([`BETA_SHAPE`], [`BETA_SHAPE`]) for a probability of at most one half.
fn beta_lower_quantile(probability: f64) -> f64 {
    // Power series of the incomplete beta integral. Its terms shrink by more than half for `x <= 0.5`.
    let integral = |x: f64| {
        let (mut power, mut sum) = (1.0, 0.0);
        for n in 0..64 {
            let n = f64::from(n);
            sum += power / (BETA_SHAPE + n);
            power *= x * (n + 1.0 - BETA_SHAPE) / (n + 1.0);
        }
        x.powf(BETA_SHAPE) * sum
    };
    // Half of the mass lies below 0.5, so the integral up to there also normalizes the CDF.
    let target = 2.0 * probability * integral(0.5);
    let (mut low, mut high) = (0.0, 0.5);
    for _ in 0..64 {
        let middle = 0.5 * (low + high);
        if integral(middle) < target {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

pub fn validate_sigmas(sigmas: &[f32]) -> Result<()> {
    if sigmas.len() < 2
        || sigmas.first() != Some(&1.0)
        || sigmas.last() != Some(&0.0)
        || sigmas
            .windows(2)
            .any(|pair| !pair[0].is_finite() || !pair[1].is_finite() || pair[0] <= pair[1])
    {
        return Err("Invalid MOSS sigma schedule (expected finite decreasing values from 1.0 to 0.0)".into());
    }
    Ok(())
}

fn path_arg(path: &Path) -> Result<CString> {
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

fn str_arg(s: &str) -> Result<CString> {
    Ok(CString::new(s)?)
}

fn optional_ptr(path: Option<&CString>) -> *const c_char {
    path.map_or(ptr::null(), |path| path.as_ptr())
}

fn c_error_string(error: &[u8]) -> String {
    let end = error
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(error.len());
    String::from_utf8_lossy(&error[..end]).into_owned()
}

fn is_block_weight_name(name: &str) -> bool {
    name.starts_with("layers.")
        && (name.ends_with(".proj.qkv.weight")
            || name.ends_with(".proj.o.weight")
            || name.ends_with(".proj.ffn_up_gate.weight")
            || name.ends_with(".proj.ffn_down.weight"))
}

#[repr(C)]
struct Output {
    output: *const c_char,
    noise: *const c_char,
    dump: *const c_char,
    seed: u64,
}

#[repr(C)]
struct Request {
    text_encoder: *const c_char,
    transformer: *const c_char,
    vae: *const c_char,
    outputs: *const Output,
    output_count: usize,
    receipts: *mut ImageReceipt,
    positive_ids: *const u32,
    positive_length: usize,
    negative_ids: *const u32,
    negative_length: usize,
    sigmas: *const f32,
    sigma_count: usize,
    width: i32,
    height: i32,
    guidance: f32,
    route: DenoiseRoute,
    precision: DenoisePrecision,
    sampler: MossSampler,
}

#[repr(i32)]
#[derive(Clone, Copy)]
enum NativeDType {
    F32 = 0,
    BF16 = 1,
    F16 = 2,
    I8 = 3,
    U8 = 4,
}

impl NativeDType {
    fn from_safetensors(dtype: SafetensorsDType) -> Result<Self> {
        match dtype {
            SafetensorsDType::F32 => Ok(Self::F32),
            SafetensorsDType::BF16 => Ok(Self::BF16),
            SafetensorsDType::F16 => Ok(Self::F16),
            SafetensorsDType::I8 => Ok(Self::I8),
            SafetensorsDType::U8 => Ok(Self::U8),
            other => Err(format!("unsupported GPU tensor dtype {}", other.as_str()).into()),
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
enum NativeLoraOpKind {
    LowRank = 0,
    FullWeight = 1,
    FullBias = 2,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeTensorBytes {
    ptr: *const u8,
    byte_len: usize,
    dtype: NativeDType,
    shape: *const i32,
    ndim: usize,
}

#[repr(C)]
struct NativeLoraTensorOp {
    target_row_begin: u32,
    target_row_end: u32,
    lora_row_offset: u32,
    kind: NativeLoraOpKind,
    effective_scale: f32,
    down: NativeTensorBytes,
    up: NativeTensorBytes,
    diff: NativeTensorBytes,
}

unsafe extern "C" {
    fn vf_moss_w8a8_nax_available() -> bool;

    fn vf_moss_generate(request: *const Request, error: *mut c_char, capacity: usize) -> i32;

    fn vf_moss_model_create_empty(
        vae_path: *const c_char,
        route: i32,
        precision: i32,
        header_online_convrot: bool,
        out_model: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_streaming_online_convrot(model: *const c_void) -> bool;
    fn vf_moss_model_load_lazy_fd(
        model: *mut c_void,
        fd: c_int,
        label: *const c_char,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_begin_exact_restore_lazy_fd(
        model: *mut c_void,
        fd: c_int,
        label: *const c_char,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_commit_exact_restore(
        model: *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_abort_exact_restore(model: *mut c_void);
    fn vf_moss_model_resident_dit_layers(model: *const c_void) -> usize;
    fn vf_moss_model_insert_pristine_tensor(
        model: *mut c_void,
        name: *const c_char,
        bytes: *const NativeTensorBytes,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_finalize(
        model: *mut c_void,
        out_precast_f32: *mut bool,
        out_supports_bf16: *mut bool,
        out_paired: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_finalize_step(
        model: *mut c_void,
        max_layers: usize,
        out_done: *mut bool,
        out_precast_f32: *mut bool,
        out_supports_bf16: *mut bool,
        out_paired: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_destroy(model: *mut c_void);
    fn vf_moss_model_gpu_fence(model: *mut c_void);
    fn vf_moss_model_begin_lora_tx(
        model: *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_commit_lora_tx(
        model: *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_abort_lora_tx(model: *mut c_void);
    fn vf_moss_model_restore_tensor(
        model: *mut c_void,
        name: *const c_char,
        bytes: *const NativeTensorBytes,
        is_block: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_apply_lora_tensor(
        model: *mut c_void,
        name: *const c_char,
        pristine_bytes: *const NativeTensorBytes,
        ops: *const NativeLoraTensorOp,
        op_count: usize,
        is_block: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_weight_dtype(
        model: *mut c_void,
        name: *const c_char,
        out_dtype: *mut i32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_model_read_weight_f32(
        model: *mut c_void,
        name: *const c_char,
        out_shape: *mut i32,
        max_dims: usize,
        out_ndim: *mut usize,
        out_len: *mut usize,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut f32;
    fn vf_moss_free_f32_buf(ptr: *mut f32);

    fn vf_moss_encode_text(
        text_encoder_path: *const c_char,
        positive_ids: *const u32,
        positive_length: usize,
        negative_ids: *const u32,
        negative_length: usize,
        guidance: f32,
        resident_bytes: usize,
        out_cond: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_cond_synthetic(
        pos_f32: *const f32,
        pos_rows: i32,
        pos_cols: i32,
        neg_f32: *const f32,
        neg_rows: i32,
        neg_cols: i32,
        out_cond: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_cond_synthetic_bf16(
        pos_f32: *const f32,
        pos_rows: i32,
        pos_cols: i32,
        neg_f32: *const f32,
        neg_rows: i32,
        neg_cols: i32,
        out_cond: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_cond_destroy(cond: *mut c_void);
    fn vf_moss_clear_cache();

    fn vf_moss_run_create(
        model: *mut c_void,
        cond: *mut c_void,
        noise_path: *const c_char,
        seed: u64,
        sigmas: *const f32,
        sigma_count: usize,
        width: i32,
        height: i32,
        guidance: f32,
        requested_precision: i32,
        record_dump: bool,
        release_dit_on_finish: bool,
        sampler: i32,
        out_run: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_run_destroy(run: *mut c_void);
    fn vf_moss_run_awaits_exact_weights(run: *const c_void) -> bool;
    fn vf_moss_run_advance(
        run: *mut c_void,
        max_blocks: usize,
        out_progress: *mut MossStepProgress,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_run_take_frame_u8(
        run: *mut c_void,
        out_width: *mut u32,
        out_height: *mut u32,
        out_len: *mut usize,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut u8;
    fn vf_moss_free_u8_buf(ptr: *mut u8);
    fn vf_moss_run_take_frame_f32(
        run: *mut c_void,
        out_width: *mut u32,
        out_height: *mut u32,
        out_len: *mut usize,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut f32;
    fn vf_moss_run_write_outputs(
        run: *mut c_void,
        output_png: *const c_char,
        dump_path: *const c_char,
        out_receipt: *mut ImageReceipt,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_text_encoder_create(
        text_encoder_path: *const c_char,
        positive_ids: *const u32,
        positive_length: usize,
        negative_ids: *const u32,
        negative_length: usize,
        guidance: f32,
        out_encoder: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_text_encoder_step(
        encoder: *mut c_void,
        max_layers: i32,
        out_done: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_text_encoder_take_conditioning(
        encoder: *mut c_void,
        out_cond: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_moss_text_encoder_destroy(encoder: *mut c_void);
}

/// Encoded prompt conditioning held on GPU for one or more `MossRun` executions.
pub struct MossConditioning {
    ptr: NonNull<c_void>,
}

impl MossConditioning {
    pub fn encode_text(
        text_encoder: &Path,
        positive: &[u32],
        negative: &[u32],
        guidance: f32,
    ) -> Result<Self> {
        Self::encode_text_with_resident_bytes(text_encoder, positive, negative, guidance, 0)
    }

    pub fn encode_text_with_resident_bytes(
        text_encoder: &Path,
        positive: &[u32],
        negative: &[u32],
        guidance: f32,
        resident_bytes: usize,
    ) -> Result<Self> {
        if positive.is_empty()
            || !guidance.is_finite()
            || guidance < 0.0
            || (guidance != 1.0 && negative.is_empty())
        {
            return Err("Invalid MOSS text conditioning inputs".into());
        }
        let c_te = path_arg(text_encoder)?;
        let mut raw = ptr::null_mut();
        let mut error = [0u8; 2048];
        let rc = unsafe {
            vf_moss_encode_text(
                c_te.as_ptr(),
                positive.as_ptr(),
                positive.len(),
                negative.as_ptr(),
                negative.len(),
                guidance,
                resident_bytes,
                &mut raw,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        let ptr = NonNull::new(raw).ok_or("null text conditioning handle")?;
        Ok(Self { ptr })
    }

    pub fn from_synthetic_f32(
        positive: &[f32],
        pos_rows: i32,
        pos_cols: i32,
        negative: Option<(&[f32], i32, i32)>,
    ) -> Result<Self> {
        Self::from_synthetic_impl(positive, pos_rows, pos_cols, negative, false)
    }

    pub fn from_synthetic_bf16(
        positive: &[f32],
        pos_rows: i32,
        pos_cols: i32,
        negative: Option<(&[f32], i32, i32)>,
    ) -> Result<Self> {
        Self::from_synthetic_impl(positive, pos_rows, pos_cols, negative, true)
    }

    fn from_synthetic_impl(
        positive: &[f32],
        pos_rows: i32,
        pos_cols: i32,
        negative: Option<(&[f32], i32, i32)>,
        bf16: bool,
    ) -> Result<Self> {
        if pos_rows <= 0 || pos_cols <= 0 || positive.len() != (pos_rows as usize) * (pos_cols as usize)
        {
            return Err("invalid positive synthetic conditioning shape".into());
        }
        let (neg_ptr, neg_rows, neg_cols) = if let Some((neg, r, c)) = negative {
            if r <= 0 || c <= 0 || neg.len() != (r as usize) * (c as usize) {
                return Err("invalid negative synthetic conditioning shape".into());
            }
            (neg.as_ptr(), r, c)
        } else {
            (ptr::null(), 0, 0)
        };
        let mut raw = ptr::null_mut();
        let mut error = [0u8; 2048];
        let rc = unsafe {
            if bf16 {
                vf_moss_cond_synthetic_bf16(
                    positive.as_ptr(),
                    pos_rows,
                    pos_cols,
                    neg_ptr,
                    neg_rows,
                    neg_cols,
                    &mut raw,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            } else {
                vf_moss_cond_synthetic(
                    positive.as_ptr(),
                    pos_rows,
                    pos_cols,
                    neg_ptr,
                    neg_rows,
                    neg_cols,
                    &mut raw,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            }
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        let ptr = NonNull::new(raw).ok_or("null synthetic conditioning handle")?;
        Ok(Self { ptr })
    }
}

impl Drop for MossConditioning {
    fn drop(&mut self) {
        unsafe { vf_moss_cond_destroy(self.ptr.as_ptr()) };
    }
}

/// Bounded cooperative stepper for MOSS prompt text encoding on the device thread.
pub struct MossTextStepper {
    ptr: NonNull<c_void>,
}

impl MossTextStepper {
    pub fn create(
        text_encoder: &Path,
        positive: &[u32],
        negative: &[u32],
        guidance: f32,
    ) -> Result<Self> {
        Self::create_with_arbiter(
            text_encoder,
            positive,
            negative,
            guidance,
            crate::governor::WiredLimitArbiter::global(),
        )
    }

    pub(crate) fn create_with_arbiter<B: crate::governor::LimitBackend>(
        text_encoder: &Path,
        positive: &[u32],
        negative: &[u32],
        guidance: f32,
        arbiter: &crate::governor::WiredLimitArbiter<B>,
    ) -> Result<Self> {
        if positive.is_empty()
            || !guidance.is_finite()
            || guidance < 0.0
            || (guidance != 1.0 && negative.is_empty())
        {
            return Err("Invalid MOSS text conditioning inputs".into());
        }
        let c_te = path_arg(text_encoder)?;
        let mut raw = ptr::null_mut();
        let mut error = [0u8; 2048];
        let mut cache_lease = arbiter.cache_ceiling_lease(MOSS_LOAD_CACHE_CEILING_BYTES)?;
        let rc = unsafe {
            vf_moss_text_encoder_create(
                c_te.as_ptr(),
                positive.as_ptr(),
                positive.len(),
                negative.as_ptr(),
                negative.len(),
                guidance,
                &mut raw,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            let _ = cache_lease.finish();
            return Err(c_error_string(&error).into());
        }
        cache_lease.finish()?;
        let ptr = NonNull::new(raw).ok_or("null MOSS text encoder handle")?;
        Ok(Self { ptr })
    }

    pub fn step(&mut self, max_layers: i32) -> Result<bool> {
        self.step_with_arbiter(max_layers, crate::governor::WiredLimitArbiter::global())
    }

    pub(crate) fn step_with_arbiter<B: crate::governor::LimitBackend>(
        &mut self,
        max_layers: i32,
        arbiter: &crate::governor::WiredLimitArbiter<B>,
    ) -> Result<bool> {
        let mut done = false;
        let mut error = [0u8; 2048];
        let mut cache_lease = arbiter.cache_ceiling_lease(MOSS_LOAD_CACHE_CEILING_BYTES)?;
        let rc = unsafe {
            vf_moss_text_encoder_step(
                self.ptr.as_ptr(),
                max_layers.max(1),
                &mut done,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            let _ = cache_lease.finish();
            return Err(c_error_string(&error).into());
        }
        cache_lease.finish()?;
        Ok(done)
    }

    pub fn take_conditioning(self) -> Result<MossConditioning> {
        let mut raw = ptr::null_mut();
        let mut error = [0u8; 2048];
        let rc = unsafe {
            vf_moss_text_encoder_take_conditioning(
                self.ptr.as_ptr(),
                &mut raw,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        let ptr = NonNull::new(raw).ok_or("null text conditioning handle")?;
        Ok(MossConditioning { ptr })
    }
}

impl Drop for MossTextStepper {
    fn drop(&mut self) {
        unsafe { vf_moss_text_encoder_destroy(self.ptr.as_ptr()) };
    }
}

fn group_ops_by_target(plan: &LoraPlan) -> BTreeMap<&str, Vec<&LoraOp>> {
    let mut ops_by_target: BTreeMap<&str, Vec<&LoraOp>> = BTreeMap::new();
    for op in &plan.ops {
        ops_by_target
            .entry(op.target_tensor.as_str())
            .or_default()
            .push(op);
    }
    ops_by_target
}

fn open_lora_sources(plan: &LoraPlan) -> Result<HashMap<PathBuf, PristineSource>> {
    let mut lora_sources: HashMap<PathBuf, PristineSource> = HashMap::new();
    for op in &plan.ops {
        if !lora_sources.contains_key(&op.source_path) {
            lora_sources.insert(
                op.source_path.clone(),
                PristineSource::open(&op.source_path)?,
            );
        }
    }
    Ok(lora_sources)
}

/// Resident MOSS DiT model with `F_NOCACHE` `PristineSource` and `VariantKey` lease management.
pub struct MossModel {
    ptr: NonNull<c_void>,
    pristine: PristineSource,
    target: TargetModel,
    leases: VariantLeaseManager,
    active_plan: LoraPlan,
    active_lora_sources: Option<HashMap<PathBuf, PristineSource>>,
    precast_f32: bool,
    supports_bf16: bool,
    paired: bool,
    dit_released: bool,
}

impl Drop for MossModel {
    fn drop(&mut self) {
        unsafe { vf_moss_model_destroy(self.ptr.as_ptr()) };
    }
}

const MOSS_STREAMING_TENSORS_PER_STEP: usize = 8;
const MOSS_FINALIZE_LAYERS_PER_STEP: usize = 2;

struct RawMossHandle(NonNull<c_void>);

impl RawMossHandle {
    fn into_raw(self) -> NonNull<c_void> {
        let ptr = self.0;
        std::mem::forget(self);
        ptr
    }
}

impl Drop for RawMossHandle {
    fn drop(&mut self) {
        unsafe { vf_moss_model_destroy(self.0.as_ptr()) };
    }
}

fn count_dit_layers(tensor_names: &[String]) -> usize {
    let mut max_layer: Option<usize> = None;
    for name in tensor_names {
        if let Some(rest) = name.strip_prefix("layers.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            max_layer = Some(max_layer.map_or(idx, |cur| cur.max(idx)));
        }
    }
    max_layer.map_or(0, |m| m + 1)
}

fn set_progress(progress: &Option<Arc<AtomicU8>>, pct: u8) {
    if let Some(slot) = progress {
        slot.store(pct.min(99), Ordering::Relaxed);
    }
}

impl MossModel {
    pub fn open(transformer: &Path, vae: Option<&Path>, options: DenoiseOptions) -> Result<Self> {
        crate::text::finish_steps(Self::open_impl(
            transformer.to_path_buf(),
            vae.map(Path::to_path_buf),
            options,
            None,
            false,
            crate::governor::WiredLimitArbiter::global(),
        ))
    }

    /// Open a MOSS DiT checkpoint cooperatively from the device thread, offloading pure CPU
    /// safetensors parsing and streaming tensor reads to `load_io` and yielding between bounded
    /// MLX steps without holding the finalize cache ceiling across yield points.
    pub async fn open_steps(
        transformer: PathBuf,
        vae: Option<PathBuf>,
        options: DenoiseOptions,
        progress_pct: Option<Arc<AtomicU8>>,
    ) -> Result<Self> {
        Self::open_impl(
            transformer,
            vae,
            options,
            progress_pct,
            true,
            crate::governor::WiredLimitArbiter::global(),
        )
        .await
    }

    async fn open_impl<B: crate::governor::LimitBackend>(
        transformer: PathBuf,
        vae: Option<PathBuf>,
        options: DenoiseOptions,
        progress_pct: Option<Arc<AtomicU8>>,
        cooperative: bool,
        arbiter: &crate::governor::WiredLimitArbiter<B>,
    ) -> Result<Self> {
        let transformer_io = transformer.clone();
        let opened = crate::text::load_io(cooperative, move |cancel| {
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "MOSS load cancelled",
                ));
            }
            let init = (|| -> Result<(PristineSource, TargetModel, Vec<String>, bool)> {
                let pristine = PristineSource::open(&transformer_io)?;
                if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::Interrupted,
                        "MOSS load cancelled",
                    )
                    .into());
                }
                let target = TargetModel::from_header(pristine.header())?;
                let tensor_names = collect_dit_loadable_tensors(pristine.header())?;
                let header_online_convrot = header_supports_online_convrot(pristine.header());
                Ok((pristine, target, tensor_names, header_online_convrot))
            })();
            Ok(init)
        })
        .await??;
        let (pristine, target, tensor_names, header_online_convrot) = opened;
        set_progress(&progress_pct, 5);

        let c_vae = vae.as_deref().map(path_arg).transpose()?;
        let mut raw = ptr::null_mut();
        let mut precast_f32 = false;
        let mut supports_bf16 = false;
        let mut paired = false;
        let mut error = [0u8; 2048];
        let rc = unsafe {
            vf_moss_model_create_empty(
                optional_ptr(c_vae.as_ref()),
                options.route as i32,
                options.precision as i32,
                header_online_convrot,
                &mut raw,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        let handle = RawMossHandle(NonNull::new(raw).ok_or("null MOSS model handle")?);
        let streaming = unsafe { vf_moss_model_streaming_online_convrot(handle.0.as_ptr()) };

        let pristine = if streaming {
            let total = tensor_names.len().max(1);
            let mut inserted = 0usize;
            let mut pristine_opt = Some(pristine);
            for chunk in tensor_names.chunks(MOSS_STREAMING_TENSORS_PER_STEP) {
                let batch_names: Vec<String> = chunk.to_vec();
                let source = pristine_opt.take().expect("pristine source available");
                let read_result = crate::text::load_io(cooperative, move |cancel| {
                    let mut batch = Vec::with_capacity(batch_names.len());
                    for name in batch_names {
                        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::Interrupted,
                                "MOSS load cancelled",
                            ));
                        }
                        match source.read_tensor(&name) {
                            Ok(t) => batch.push((name, t)),
                            Err(err) => return Ok(Err(err)),
                        }
                    }
                    Ok(Ok((source, batch)))
                })
                .await?;
                let (source, batch) = read_result?;
                pristine_opt = Some(source);

                let mut cache_lease = arbiter.cache_ceiling_lease(MOSS_FINALIZE_CACHE_CEILING_BYTES)?;
                for (name, t) in batch {
                    let shape = match shape_to_i32(&t.shape, &name) {
                        Ok(s) => s,
                        Err(err) => {
                            let _ = cache_lease.finish();
                            return Err(err);
                        }
                    };
                    let dtype = match NativeDType::from_safetensors(t.dtype) {
                        Ok(d) => d,
                        Err(err) => {
                            let _ = cache_lease.finish();
                            return Err(err);
                        }
                    };
                    let desc = NativeTensorBytes {
                        ptr: t.data.as_ptr(),
                        byte_len: t.data.len(),
                        dtype,
                        shape: shape.as_ptr(),
                        ndim: shape.len(),
                    };
                    let c_name = match str_arg(&name) {
                        Ok(c) => c,
                        Err(err) => {
                            let _ = cache_lease.finish();
                            return Err(err);
                        }
                    };
                    let ins_rc = unsafe {
                        vf_moss_model_insert_pristine_tensor(
                            handle.0.as_ptr(),
                            c_name.as_ptr(),
                            &desc,
                            error.as_mut_ptr().cast(),
                            error.len(),
                        )
                    };
                    if ins_rc != 0 {
                        let _ = cache_lease.finish();
                        return Err(c_error_string(&error).into());
                    }
                    inserted += 1;
                }
                cache_lease.finish()?;
                let pct = 5 + ((inserted * 85) / total).min(90) as u8;
                set_progress(&progress_pct, pct);
                if cooperative {
                    crate::text::yield_load_step().await;
                }
            }
            let mut cache_lease = arbiter.cache_ceiling_lease(MOSS_FINALIZE_CACHE_CEILING_BYTES)?;
            let fin_rc = unsafe {
                vf_moss_model_finalize(
                    handle.0.as_ptr(),
                    &mut precast_f32,
                    &mut supports_bf16,
                    &mut paired,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if fin_rc != 0 {
                let _ = cache_lease.finish();
                return Err(c_error_string(&error).into());
            }
            cache_lease.finish()?;
            pristine_opt.take().expect("pristine source available")
        } else {
            let c_label = path_arg(&transformer)?;
            let mut cache_lease = arbiter.cache_ceiling_lease(MOSS_FINALIZE_CACHE_CEILING_BYTES)?;
            let load_rc = unsafe {
                vf_moss_model_load_lazy_fd(
                    handle.0.as_ptr(),
                    pristine.file().as_raw_fd(),
                    c_label.as_ptr(),
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if load_rc != 0 {
                let _ = cache_lease.finish();
                return Err(c_error_string(&error).into());
            }
            cache_lease.finish()?;

            if cooperative {
                set_progress(&progress_pct, 10);
                crate::text::yield_load_step().await;
                let total_layers = count_dit_layers(&tensor_names).max(1);
                let total_steps = total_layers.div_ceil(MOSS_FINALIZE_LAYERS_PER_STEP) + 1;
                let mut step_idx = 0usize;
                loop {
                    let mut cache_lease =
                        arbiter.cache_ceiling_lease(MOSS_FINALIZE_CACHE_CEILING_BYTES)?;
                    let mut done = false;
                    let step_rc = unsafe {
                        vf_moss_model_finalize_step(
                            handle.0.as_ptr(),
                            MOSS_FINALIZE_LAYERS_PER_STEP,
                            &mut done,
                            &mut precast_f32,
                            &mut supports_bf16,
                            &mut paired,
                            error.as_mut_ptr().cast(),
                            error.len(),
                        )
                    };
                    if step_rc != 0 {
                        let _ = cache_lease.finish();
                        return Err(c_error_string(&error).into());
                    }
                    cache_lease.finish()?;
                    if done {
                        break;
                    }
                    step_idx += 1;
                    let pct = 10 + ((step_idx * 85) / total_steps).min(88) as u8;
                    set_progress(&progress_pct, pct);
                    crate::text::yield_load_step().await;
                }
            } else {
                let mut cache_lease =
                    arbiter.cache_ceiling_lease(MOSS_FINALIZE_CACHE_CEILING_BYTES)?;
                let fin_rc = unsafe {
                    vf_moss_model_finalize(
                        handle.0.as_ptr(),
                        &mut precast_f32,
                        &mut supports_bf16,
                        &mut paired,
                        error.as_mut_ptr().cast(),
                        error.len(),
                    )
                };
                if fin_rc != 0 {
                    let _ = cache_lease.finish();
                    return Err(c_error_string(&error).into());
                }
                cache_lease.finish()?;
            }
            pristine
        };

        Ok(Self {
            ptr: handle.into_raw(),
            pristine,
            target,
            leases: VariantLeaseManager::default(),
            active_plan: LoraPlan::empty(),
            active_lora_sources: None,
            precast_f32,
            supports_bf16,
            paired,
            dit_released: false,
        })
    }

    pub fn encode_text(
        &self,
        text_encoder: &Path,
        positive: &[u32],
        negative: &[u32],
        guidance: f32,
    ) -> Result<MossConditioning> {
        MossConditioning::encode_text(text_encoder, positive, negative, guidance)
    }

    pub fn encode_text_with_resident_bytes(
        &self,
        text_encoder: &Path,
        positive: &[u32],
        negative: &[u32],
        guidance: f32,
        resident_bytes: usize,
    ) -> Result<MossConditioning> {
        MossConditioning::encode_text_with_resident_bytes(
            text_encoder,
            positive,
            negative,
            guidance,
            resident_bytes,
        )
    }

    pub fn pristine_source(&self) -> &PristineSource {
        &self.pristine
    }

    pub fn target_model(&self) -> &TargetModel {
        &self.target
    }

    pub fn leases(&self) -> &VariantLeaseManager {
        &self.leases
    }

    pub fn current_variant(&self) -> Option<VariantKey> {
        self.leases.current_variant()
    }

    pub fn active_plan(&self) -> &LoraPlan {
        &self.active_plan
    }

    pub fn precast_f32(&self) -> bool {
        self.precast_f32
    }

    pub fn supports_bf16(&self) -> bool {
        self.supports_bf16
    }

    pub fn resident_dit_layers(&self) -> usize {
        unsafe { vf_moss_model_resident_dit_layers(self.ptr.as_ptr()) }
    }

    /// Normalize `layers`, check `VariantKey` lease cache, and on swap fence GPU,
    /// reload affected tensors via `F_NOCACHE` `PristineSource`, and fuse on GPU in `FP32`
    /// (retaining `FP32` for precast block weights or rounding back to `base.dtype()` symmetrically).
    pub fn set_loras(&mut self, layers: &[MossLoraLayer]) -> Result<VariantLease> {
        if self.dit_released {
            return Err("MOSS DiT weights were already released by a single-shot run".into());
        }
        let plan = normalize_lora_layers(layers, &self.target)?;
        self.set_lora_plan(plan, None)
    }

    fn set_lora_plan(
        &mut self,
        plan: LoraPlan,
        bound_sources: Option<HashMap<PathBuf, PristineSource>>,
    ) -> Result<VariantLease> {
        if self.dit_released {
            return Err("MOSS DiT weights were already released by a single-shot run".into());
        }
        let needs_empty_recovery = self.weight_dtype("layers.0.proj.o.weight").is_err();
        match self.leases.begin_acquire(plan.variant_key)? {
            crate::moss_lora::AcquireOutcome::Hit(lease) => {
                if needs_empty_recovery {
                    self.restore_exact_weights_for_plan(&plan, bound_sources.as_ref())?;
                }
                self.active_plan = plan;
                self.active_lora_sources = bound_sources;
                Ok(lease)
            }
            crate::moss_lora::AcquireOutcome::NeedsSwap(pending) => {
                if needs_empty_recovery {
                    self.restore_exact_weights_for_plan(&plan, bound_sources.as_ref())?;
                    let new_touched = plan.touched_tensors.clone();
                    self.active_plan = plan;
                    self.active_lora_sources = bound_sources;
                    return Ok(pending.commit(new_touched));
                }
                unsafe { vf_moss_model_gpu_fence(self.ptr.as_ptr()) };
                let refresh = pending.tensors_to_restore(&plan.touched_tensors);
                let ops_by_target = group_ops_by_target(&plan);
                let reopened;
                let lora_sources = if let Some(sources) = &bound_sources {
                    sources
                } else {
                    reopened = open_lora_sources(&plan)?;
                    &reopened
                };
                struct LoraTxGuard {
                    model: *mut c_void,
                    committed: bool,
                }
                impl Drop for LoraTxGuard {
                    fn drop(&mut self) {
                        if !self.committed {
                            unsafe { vf_moss_model_abort_lora_tx(self.model) };
                        }
                    }
                }
                let mut tx_error = [0u8; 2048];
                let tx_rc = unsafe {
                    vf_moss_model_begin_lora_tx(
                        self.ptr.as_ptr(),
                        tx_error.as_mut_ptr().cast(),
                        tx_error.len(),
                    )
                };
                if tx_rc != 0 {
                    return Err(c_error_string(&tx_error).into());
                }
                let mut tx = LoraTxGuard {
                    model: self.ptr.as_ptr(),
                    committed: false,
                };
                for tensor_name in &refresh {
                    let target_ops = ops_by_target
                        .get(tensor_name.as_str())
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    self.load_dit_tensor(tensor_name, target_ops, lora_sources)?;
                }
                let mut commit_error = [0u8; 2048];
                let commit_rc = unsafe {
                    vf_moss_model_commit_lora_tx(
                        self.ptr.as_ptr(),
                        commit_error.as_mut_ptr().cast(),
                        commit_error.len(),
                    )
                };
                if commit_rc != 0 {
                    return Err(c_error_string(&commit_error).into());
                }
                tx.committed = true;

                let new_touched = plan.touched_tensors.clone();
                self.active_plan = plan;
                self.active_lora_sources = bound_sources;
                Ok(pending.commit(new_touched))
            }
        }
    }

    /// Restore every DiT tensor in its exact form from the `F_NOCACHE` `PristineSource`, with the active
    /// LoRA plan fused again, inside a single atomic staging transaction. Any failure mid-restore leaves
    /// the previously published DiT weights, streaming state, and active LoRA variant untouched.
    pub fn restore_exact_weights(&self) -> Result<()> {
        self.restore_exact_weights_for_plan(&self.active_plan, self.active_lora_sources.as_ref())
    }

    fn restore_exact_weights_for_plan(
        &self,
        plan: &LoraPlan,
        bound_sources: Option<&HashMap<PathBuf, PristineSource>>,
    ) -> Result<()> {
        unsafe {
            vf_moss_model_gpu_fence(self.ptr.as_ptr());
        }
        let ops_by_target = group_ops_by_target(plan);
        let reopened;
        let lora_sources = if plan.ops.is_empty() {
            None
        } else if let Some(sources) = bound_sources {
            Some(sources)
        } else {
            reopened = open_lora_sources(plan)?;
            Some(&reopened)
        };
        struct ExactRestoreTxGuard {
            model: *mut c_void,
            committed: bool,
        }
        impl Drop for ExactRestoreTxGuard {
            fn drop(&mut self) {
                if !self.committed {
                    unsafe { vf_moss_model_abort_exact_restore(self.model) };
                }
            }
        }
        let c_label = path_arg(self.pristine.path())?;
        let mut error = [0u8; 2048];
        let begin_rc = unsafe {
            vf_moss_model_begin_exact_restore_lazy_fd(
                self.ptr.as_ptr(),
                self.pristine.file().as_raw_fd(),
                c_label.as_ptr(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if begin_rc != 0 {
            return Err(c_error_string(&error).into());
        }
        let mut tx = ExactRestoreTxGuard {
            model: self.ptr.as_ptr(),
            committed: false,
        };
        if let Some(lora_sources) = lora_sources {
            let mut targets: Vec<&str> = ops_by_target.keys().copied().collect();
            targets.sort_unstable();
            for name in targets {
                let target_ops = ops_by_target[name].as_slice();
                self.load_dit_tensor(name, target_ops, lora_sources)?;
            }
        }
        let mut commit_error = [0u8; 2048];
        let _restore_cache = crate::governor::WiredLimitArbiter::global()
            .cache_ceiling_lease(MOSS_FINALIZE_CACHE_CEILING_BYTES)?;
        let commit_rc = unsafe {
            vf_moss_model_commit_exact_restore(
                self.ptr.as_ptr(),
                commit_error.as_mut_ptr().cast(),
                commit_error.len(),
            )
        };
        drop(_restore_cache);
        if commit_rc != 0 {
            return Err(c_error_string(&commit_error).into());
        }
        tx.committed = true;
        Ok(())
    }

    /// Read one DiT tensor from the `PristineSource` and upload it, fused on GPU in `FP32` with
    /// `target_ops` when the active plan touches it.
    fn load_dit_tensor(
        &self,
        tensor_name: &str,
        target_ops: &[&LoraOp],
        lora_sources: &HashMap<PathBuf, PristineSource>,
    ) -> Result<()> {
        let pristine = self.pristine.read_tensor(tensor_name)?;
        let p_shape = shape_to_i32(&pristine.shape, tensor_name)?;
        let p_desc = NativeTensorBytes {
            ptr: pristine.data.as_ptr(),
            byte_len: pristine.data.len(),
            dtype: NativeDType::from_safetensors(pristine.dtype)?,
            shape: p_shape.as_ptr(),
            ndim: p_shape.len(),
        };
        let c_name = str_arg(tensor_name)?;
        let mut error = [0u8; 2048];
        if target_ops.is_empty() {
            let rc = unsafe {
                vf_moss_model_restore_tensor(
                    self.ptr.as_ptr(),
                    c_name.as_ptr(),
                    &p_desc,
                    is_block_weight_name(tensor_name),
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if rc != 0 {
                return Err(c_error_string(&error).into());
            }
            return Ok(());
        }
        struct OwnedTensor {
            data: Vec<u8>,
            shape: Vec<i32>,
            dtype: NativeDType,
        }
        let mut owned_buffers: Vec<OwnedTensor> = Vec::with_capacity(target_ops.len() * 2);
        let mut op_descs: Vec<NativeLoraTensorOp> = Vec::with_capacity(target_ops.len());
        // Load all factor buffers first so `Vec` never reallocates while pointers are taken.
        struct OpBufferIndices {
            down_idx: Option<usize>,
            up_idx: Option<usize>,
            diff_idx: Option<usize>,
        }
        let mut indices = Vec::with_capacity(target_ops.len());
        for op in target_ops {
            let src = &lora_sources[&op.source_path];
            let mut load = |key: &Option<String>| -> Result<Option<usize>> {
                let Some(k) = key else {
                    return Ok(None);
                };
                let t = src.read_tensor(k)?;
                let shape = shape_to_i32(&t.shape, k)?;
                owned_buffers.push(OwnedTensor {
                    dtype: NativeDType::from_safetensors(t.dtype)?,
                    shape,
                    data: t.data,
                });
                Ok(Some(owned_buffers.len() - 1))
            };
            indices.push(OpBufferIndices {
                down_idx: load(&op.down_tensor)?,
                up_idx: load(&op.up_tensor)?,
                diff_idx: load(&op.diff_tensor)?,
            });
        }
        let empty_desc = NativeTensorBytes {
            ptr: ptr::null(),
            byte_len: 0,
            dtype: NativeDType::F32,
            shape: ptr::null(),
            ndim: 0,
        };
        let make_desc = |idx: Option<usize>| -> NativeTensorBytes {
            match idx {
                Some(i) => {
                    let b = &owned_buffers[i];
                    NativeTensorBytes {
                        ptr: b.data.as_ptr(),
                        byte_len: b.data.len(),
                        dtype: b.dtype,
                        shape: b.shape.as_ptr(),
                        ndim: b.shape.len(),
                    }
                }
                None => empty_desc,
            }
        };
        for (op, idx) in target_ops.iter().zip(indices.iter()) {
            op_descs.push(NativeLoraTensorOp {
                target_row_begin: op.target_rows.start,
                target_row_end: op.target_rows.end,
                lora_row_offset: op.lora_row_offset,
                kind: match op.kind {
                    AdapterOpKind::LowRank { .. } => NativeLoraOpKind::LowRank,
                    AdapterOpKind::FullWeight => NativeLoraOpKind::FullWeight,
                    AdapterOpKind::FullBias => NativeLoraOpKind::FullBias,
                },
                effective_scale: op.effective_scale,
                down: make_desc(idx.down_idx),
                up: make_desc(idx.up_idx),
                diff: make_desc(idx.diff_idx),
            });
        }
        let rc = unsafe {
            vf_moss_model_apply_lora_tensor(
                self.ptr.as_ptr(),
                c_name.as_ptr(),
                &p_desc,
                op_descs.as_ptr(),
                op_descs.len(),
                is_block_weight_name(tensor_name),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        Ok(())
    }

    /// Query the resident GPU `SafetensorsDType` of a loaded DiT tensor.
    pub fn weight_dtype(&self, tensor_name: &str) -> Result<SafetensorsDType> {
        let c_name = str_arg(tensor_name)?;
        let mut raw_dtype = -1i32;
        let mut error = [0u8; 2048];
        let rc = unsafe {
            vf_moss_model_weight_dtype(
                self.ptr.as_ptr(),
                c_name.as_ptr(),
                &mut raw_dtype,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        match raw_dtype {
            0 => Ok(SafetensorsDType::F32),
            1 => Ok(SafetensorsDType::BF16),
            2 => Ok(SafetensorsDType::F16),
            3 => Ok(SafetensorsDType::I8),
            4 => Ok(SafetensorsDType::U8),
            other => Err(format!("unexpected native dtype code {other}").into()),
        }
    }

    /// Read any DiT weight from GPU memory as `f32` (for bit-exact / reference parity checks).
    pub fn read_weight_f32(&self, tensor_name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let c_name = str_arg(tensor_name)?;
        let mut shape = [0i32; 8];
        let mut ndim = 0usize;
        let mut len = 0usize;
        let mut error = [0u8; 2048];
        let raw = unsafe {
            vf_moss_model_read_weight_f32(
                self.ptr.as_ptr(),
                c_name.as_ptr(),
                shape.as_mut_ptr(),
                shape.len(),
                &mut ndim,
                &mut len,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if raw.is_null() {
            return Err(c_error_string(&error).into());
        }
        let values = unsafe { std::slice::from_raw_parts(raw, len) }.to_vec();
        unsafe { vf_moss_free_f32_buf(raw) };
        let dims = shape[..ndim.min(shape.len())]
            .iter()
            .map(|&d| d as usize)
            .collect();
        Ok((dims, values))
    }

    pub fn start_run<'m>(
        &'m mut self,
        request: &MossRunRequest<'_>,
        conditioning: &MossConditioning,
    ) -> Result<MossRun<'m>> {
        self.start_run_inner(request, conditioning, false, None)
    }

    /// Start a run that releases the DiT weights before its VAE decode. The model cannot start another run.
    pub fn start_single_run<'m>(
        &'m mut self,
        request: &MossRunRequest<'_>,
        conditioning: &MossConditioning,
    ) -> Result<MossRun<'m>> {
        self.start_run_inner(request, conditioning, true, None)
    }

    pub fn start_owned_run(
        model: Rc<RefCell<Self>>,
        request: &MossRunRequest<'_>,
        conditioning: &MossConditioning,
    ) -> Result<OwnedMossRun> {
        Self::start_owned_run_inner(model, request, conditioning, false, None)
    }

    pub fn start_owned_single_run(
        model: Rc<RefCell<Self>>,
        request: &MossRunRequest<'_>,
        conditioning: &MossConditioning,
    ) -> Result<OwnedMossRun> {
        Self::start_owned_run_inner(model, request, conditioning, true, None)
    }

    /// Start a single run using the exact LoRA plan and descriptors used for admission.
    pub fn start_owned_single_run_with_loras(
        model: Rc<RefCell<Self>>,
        request: &MossRunRequest<'_>,
        conditioning: &MossConditioning,
        loras: PreparedLoras,
    ) -> Result<OwnedMossRun> {
        Self::start_owned_run_inner(model, request, conditioning, true, Some(loras))
    }

    fn start_owned_run_inner(
        model: Rc<RefCell<Self>>,
        request: &MossRunRequest<'_>,
        conditioning: &MossConditioning,
        release_dit_on_finish: bool,
        prepared_loras: Option<PreparedLoras>,
    ) -> Result<OwnedMossRun> {
        let (ptr, lease, cache, last_progress) = {
            let mut guard = model.borrow_mut();
            let run = guard.start_run_inner(request, conditioning, release_dit_on_finish, prepared_loras)?;
            let ptr = run.ptr;
            let progress = run.last_progress;
            // Transfer the native handle and its leases without destroying the run.
            let run = std::mem::ManuallyDrop::new(run);
            let lease = unsafe { ptr::read(&run._lease) };
            let cache = unsafe { ptr::read(&run._cache) };
            (ptr, lease, cache, progress)
        };
        Ok(OwnedMossRun {
            ptr,
            _model: model,
            _lease: lease,
            _cache: cache,
            last_progress,
        })
    }

    fn start_run_inner<'m>(
        &'m mut self,
        request: &MossRunRequest<'_>,
        conditioning: &MossConditioning,
        release_dit_on_finish: bool,
        prepared_loras: Option<PreparedLoras>,
    ) -> Result<MossRun<'m>> {
        if [request.width, request.height]
            .into_iter()
            .any(|n| !(16..=4096).contains(&n) || n % 16 != 0)
            || !request.guidance.is_finite()
            || request.guidance < 0.0
        {
            return Err("Invalid MOSS image dimensions or guidance".into());
        }
        let default_schedule;
        let sigmas = match request.sigmas {
            Some(s) => s,
            None => {
                default_schedule = sgm_uniform_sigmas(50, MOSS_SHIFT);
                &default_schedule
            }
        };
        validate_sigmas(sigmas)?;

        if let Some(loras) = &prepared_loras {
            loras.validate()?;
        }
        let cache = image_cache_lease(request.width, request.height)?;
        let lease = if let Some(loras) = prepared_loras {
            let (plan, sources) = loras.into_parts();
            self.set_lora_plan(plan, Some(sources))?
        } else {
            self.set_loras(request.loras)?
        };
        let c_noise = request.noise.map(path_arg).transpose()?;
        let mut raw_run = ptr::null_mut();
        let mut error = [0u8; 2048];
        let _create_cache = crate::governor::WiredLimitArbiter::global()
            .cache_ceiling_lease(MOSS_FINALIZE_CACHE_CEILING_BYTES)?;
        let rc = unsafe {
            vf_moss_run_create(
                self.ptr.as_ptr(),
                conditioning.ptr.as_ptr(),
                optional_ptr(c_noise.as_ref()),
                request.seed,
                sigmas.as_ptr(),
                sigmas.len(),
                request.width,
                request.height,
                request.guidance,
                request.precision as i32,
                request.dump.is_some(),
                release_dit_on_finish,
                request.sampler as i32,
                &mut raw_run,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        drop(_create_cache);
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        if release_dit_on_finish {
            self.dit_released = true;
        }
        let run_ptr = NonNull::new(raw_run).ok_or("null MOSS run handle")?;
        let steps = sigmas.len() - 1;
        let _ = self.paired;
        let run = MossRun {
            ptr: run_ptr,
            _model: self,
            _lease: lease,
            _cache: cache,
            last_progress: MossStepProgress {
                done: false,
                vae_decoded: false,
                current_step: 0,
                total_steps: steps,
                current_block: 0,
                blocks_per_step: 0,
                blocks_executed_in_call: 0,
            },
        };
        // An exact run cannot start on a model that released its DiT weights before a prior decode.
        if unsafe { vf_moss_run_awaits_exact_weights(run.ptr.as_ptr()) } {
            run._model.restore_exact_weights()?;
        }
        Ok(run)
    }
}

const MOSS_FINALIZE_CACHE_CEILING_BYTES: u64 = 512 << 20;
pub const MOSS_LOAD_CACHE_CEILING_BYTES: u64 = MOSS_FINALIZE_CACHE_CEILING_BYTES;

fn image_cache_lease(width: i32, height: i32) -> Result<crate::governor::WiredLease<'static>> {
    const GIB: u64 = 1 << 30;
    let host = crate::text::host_memory_bytes().unwrap_or(0);
    let limit = if host > 0 && host <= 32 * GIB {
        crate::load_policy::text_cache_limit_for_host(host)
    } else if (width / 16) * (height / 16) <= 4096 {
        4 * GIB
    } else if host >= 192 * GIB {
        12 * GIB
    } else if host >= 64 * GIB {
        8 * GIB
    } else {
        4 * GIB
    };
    Ok(crate::governor::WiredLimitArbiter::global().cache_ceiling_lease(limit)?)
}

/// Stateful diffusion session yielding every `max_blocks` DiT blocks with GPU `eval` sync.
pub struct MossRun<'m> {
    ptr: NonNull<c_void>,
    _model: &'m MossModel,
    _lease: VariantLease,
    _cache: crate::governor::WiredLease<'static>,
    last_progress: MossStepProgress,
}

impl Drop for MossRun<'_> {
    fn drop(&mut self) {
        unsafe { vf_moss_run_destroy(self.ptr.as_ptr()) };
    }
}

/// Device-thread-owned diffusion session keeping its [`MossModel`] and [`VariantLease`] alive.
pub struct OwnedMossRun {
    ptr: NonNull<c_void>,
    _model: Rc<RefCell<MossModel>>,
    _lease: VariantLease,
    _cache: crate::governor::WiredLease<'static>,
    last_progress: MossStepProgress,
}

impl Drop for OwnedMossRun {
    fn drop(&mut self) {
        unsafe { vf_moss_run_destroy(self.ptr.as_ptr()) };
    }
}

fn restore_exact_replay(
    awaits_exact_weights: bool,
    allow_exact_replay: bool,
    restore: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if awaits_exact_weights && !allow_exact_replay {
        return Err("MOSS non-finite result requires exact replay. Retry with precision: \"exact\" to reserve the full memory budget.".into());
    }
    if awaits_exact_weights {
        restore()?;
    }
    Ok(())
}

impl OwnedMossRun {
    pub fn advance(&mut self, max_blocks: usize) -> Result<MossStepProgress> {
        self.advance_with_exact_replay(max_blocks, true)
    }

    /// Advance with the caller's permission to reload full exact weights.
    pub fn advance_with_exact_replay(
        &mut self,
        max_blocks: usize,
        allow_exact_replay: bool,
    ) -> Result<MossStepProgress> {
        if max_blocks == 0 {
            return Err("OwnedMossRun::advance requires max_blocks >= 1".into());
        }
        let mut progress = self.last_progress;
        let mut error = [0u8; 2048];
        let rc = unsafe {
            vf_moss_run_advance(
                self.ptr.as_ptr(),
                max_blocks,
                &mut progress,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        let awaits_exact_weights =
            !progress.done && unsafe { vf_moss_run_awaits_exact_weights(self.ptr.as_ptr()) };
        restore_exact_replay(awaits_exact_weights, allow_exact_replay, || {
            self._model
                .try_borrow()
                .map_err(|_| "MOSS model is borrowed while an exact run or stock replay restores its weights")?
                .restore_exact_weights()
        })?;
        self.last_progress = progress;
        Ok(progress)
    }

    pub fn take_rgb_f32(&self) -> Result<(u32, u32, Vec<f32>)> {
        let mut w = 0u32;
        let mut h = 0u32;
        let mut len = 0usize;
        let mut error = [0u8; 2048];
        let raw = unsafe {
            vf_moss_run_take_frame_f32(
                self.ptr.as_ptr(),
                &mut w,
                &mut h,
                &mut len,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if raw.is_null() {
            return Err(c_error_string(&error).into());
        }
        let data = unsafe { std::slice::from_raw_parts(raw, len) }.to_vec();
        unsafe { vf_moss_free_f32_buf(raw) };
        Ok((w, h, data))
    }
}

impl MossRun<'_> {
    pub fn advance(&mut self, max_blocks: usize) -> Result<MossStepProgress> {
        if max_blocks == 0 {
            return Err("MossRun::advance requires max_blocks >= 1".into());
        }
        let mut progress = self.last_progress;
        let mut error = [0u8; 2048];
        let rc = unsafe {
            vf_moss_run_advance(
                self.ptr.as_ptr(),
                max_blocks,
                &mut progress,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        if !progress.done && unsafe { vf_moss_run_awaits_exact_weights(self.ptr.as_ptr()) } {
            self._model.restore_exact_weights()?;
        }
        self.last_progress = progress;
        Ok(progress)
    }

    pub fn progress(&self) -> MossStepProgress {
        self.last_progress
    }

    pub fn take_rgb_u8(&self) -> Result<(u32, u32, Vec<u8>)> {
        let mut w = 0u32;
        let mut h = 0u32;
        let mut len = 0usize;
        let mut error = [0u8; 2048];
        let raw = unsafe {
            vf_moss_run_take_frame_u8(
                self.ptr.as_ptr(),
                &mut w,
                &mut h,
                &mut len,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if raw.is_null() {
            return Err(c_error_string(&error).into());
        }
        let data = unsafe { std::slice::from_raw_parts(raw, len) }.to_vec();
        unsafe { vf_moss_free_u8_buf(raw) };
        Ok((w, h, data))
    }

    pub fn take_rgb_f32(&self) -> Result<(u32, u32, Vec<f32>)> {
        let mut w = 0u32;
        let mut h = 0u32;
        let mut len = 0usize;
        let mut error = [0u8; 2048];
        let raw = unsafe {
            vf_moss_run_take_frame_f32(
                self.ptr.as_ptr(),
                &mut w,
                &mut h,
                &mut len,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if raw.is_null() {
            return Err(c_error_string(&error).into());
        }
        let data = unsafe { std::slice::from_raw_parts(raw, len) }.to_vec();
        unsafe { vf_moss_free_f32_buf(raw) };
        Ok((w, h, data))
    }

    pub fn take_image_frame(&self) -> Result<MossImageFrame> {
        let (width, height, rgb_u8) = self.take_rgb_u8()?;
        let (_, _, rgb_f32) = self.take_rgb_f32()?;
        Ok(MossImageFrame {
            width,
            height,
            rgb_u8,
            rgb_f32,
        })
    }

    pub fn write_outputs(&self, output: &Path, dump: Option<&Path>) -> Result<ImageReceipt> {
        let c_out = path_arg(output)?;
        let c_dump = dump.map(path_arg).transpose()?;
        let mut receipt = ImageReceipt::default();
        let mut error = [0u8; 2048];
        let rc = unsafe {
            vf_moss_run_write_outputs(
                self.ptr.as_ptr(),
                c_out.as_ptr(),
                optional_ptr(c_dump.as_ref()),
                &mut receipt,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error).into());
        }
        Ok(receipt)
    }
}

pub fn generate(input: &ImageRequest<'_>) -> Result<()> {
    generate_with_followups(input, &[], DenoiseRoute::Environment).map(|_| ())
}

pub fn generate_with_followups(
    input: &ImageRequest<'_>,
    followups: &[ImageOutput<'_>],
    route: DenoiseRoute,
) -> Result<Vec<f64>> {
    let options = DenoiseOptions {
        route,
        precision: DenoisePrecision::Exact,
        ..Default::default()
    };
    generate_with_options(input, followups, options)
        .map(|rows| rows.into_iter().map(|row| row.seconds).collect())
}

fn validate_request(input: &ImageRequest<'_>) -> Result<()> {
    if [input.width, input.height]
        .into_iter()
        .any(|n| !(16..=4096).contains(&n) || n % 16 != 0)
        || input.positive.is_empty()
        || !input.guidance.is_finite()
        || input.guidance < 0.0
        || (input.guidance != 1.0 && input.negative.is_empty())
    {
        return Err("Invalid MOSS image dimensions or conditioning".into());
    }
    validate_sigmas(input.sigmas)?;
    Ok(())
}

pub fn generate_with_options(
    input: &ImageRequest<'_>,
    followups: &[ImageOutput<'_>],
    options: DenoiseOptions,
) -> Result<Vec<ImageReceipt>> {
    validate_request(input)?;

    let transformer = path_arg(input.transformer)?;
    let text_encoder = path_arg(input.text_encoder)?;
    let vae = path_arg(input.vae)?;
    let first = ImageOutput {
        output: input.output,
        noise: input.noise,
        dump: input.dump,
        seed: input.seed,
    };
    let paths = std::iter::once(&first)
        .chain(followups)
        .map(|image| {
            Ok((
                path_arg(image.output)?,
                image.noise.map(path_arg).transpose()?,
                image.dump.map(path_arg).transpose()?,
                image.seed,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let outputs: Vec<_> = paths
        .iter()
        .map(|(output, noise, dump, seed)| Output {
            output: output.as_ptr(),
            noise: optional_ptr(noise.as_ref()),
            dump: optional_ptr(dump.as_ref()),
            seed: *seed,
        })
        .collect();
    let mut receipts = vec![ImageReceipt::default(); outputs.len()];
    let request = Request {
        transformer: transformer.as_ptr(),
        text_encoder: text_encoder.as_ptr(),
        vae: vae.as_ptr(),
        outputs: outputs.as_ptr(),
        output_count: outputs.len(),
        receipts: receipts.as_mut_ptr(),
        positive_ids: input.positive.as_ptr(),
        positive_length: input.positive.len(),
        negative_ids: input.negative.as_ptr(),
        negative_length: input.negative.len(),
        sigmas: input.sigmas.as_ptr(),
        sigma_count: input.sigmas.len(),
        width: input.width,
        height: input.height,
        guidance: input.guidance,
        route: options.route,
        precision: options.precision,
        sampler: input.sampler,
    };
    let mut error = [0u8; 2048];
    let _cache = image_cache_lease(input.width, input.height)?;
    if unsafe { vf_moss_generate(&request, error.as_mut_ptr().cast(), error.len()) } != 0 {
        return Err(c_error_string(&error).into());
    }
    Ok(receipts)
}

/// Synchronizes the GPU and clears the MLX buffer cache after releasing large
/// temporary conditioning or denoiser tensors.
pub fn clear_cache() {
    unsafe { vf_moss_clear_cache() };
}

/// Generate one or more images with static FP32 LoRA fusion via `MossModel` + `MossRun::advance`.
pub fn generate_with_options_and_loras(
    input: &ImageRequest<'_>,
    followups: &[ImageOutput<'_>],
    options: DenoiseOptions,
    loras: &[MossLoraLayer],
) -> Result<Vec<ImageReceipt>> {
    if loras.is_empty() {
        return generate_with_options(input, followups, options);
    }
    validate_request(input)?;
    // Validate LoRA and VAE paths fail-closed before loading the large text encoder or transformer.
    let pristine = PristineSource::open(input.transformer)?;
    let target = TargetModel::from_header(pristine.header())?;
    let _ = normalize_lora_layers(loras, &target)?;
    if !input.vae.is_file() {
        return Err(format!("MOSS VAE file does not exist: {}", input.vae.display()).into());
    }

    let started_all = Instant::now();
    // Encode text first and release standalone CLI buffer cache before DiT loads.
    let cond = MossConditioning::encode_text(
        input.text_encoder,
        input.positive,
        input.negative,
        input.guidance,
    )?;
    unsafe { vf_moss_clear_cache() };
    let mut model = MossModel::open(input.transformer, Some(input.vae), options)?;

    let first = ImageOutput {
        output: input.output,
        noise: input.noise,
        dump: input.dump,
        seed: input.seed,
    };
    let all_outputs: Vec<&ImageOutput<'_>> =
        std::iter::once(&first).chain(followups.iter()).collect();
    let single_shot = all_outputs.len() == 1;
    let mut receipts = Vec::with_capacity(all_outputs.len());

    for (idx, item) in all_outputs.iter().enumerate() {
        let img_started = Instant::now();
        let req = MossRunRequest {
            sigmas: Some(input.sigmas),
            sampler: input.sampler,
            precision: options.precision,
            seed: item.seed,
            width: input.width,
            height: input.height,
            guidance: input.guidance,
            noise: item.noise,
            dump: item.dump,
            loras,
        };
        let mut run = model.start_run_inner(&req, &cond, single_shot, None)?;
        loop {
            let progress = run.advance(usize::MAX)?;
            if progress.done {
                break;
            }
        }
        let mut receipt = run.write_outputs(item.output, item.dump)?;
        receipt.seconds = if idx == 0 {
            started_all.elapsed().as_secs_f64()
        } else {
            img_started.elapsed().as_secs_f64()
        };
        receipts.push(receipt);
    }
    Ok(receipts)
}

/// Whether the GPU supports the online W8A8 projection kernels.
pub fn w8a8_nax_available() -> bool {
    unsafe { vf_moss_w8a8_nax_available() }
}

fn shape_to_i32(shape: &[usize], name: &str) -> Result<Vec<i32>> {
    shape
        .iter()
        .map(|&d| {
            i32::try_from(d)
                .map_err(|_| format!("MOSS tensor `{name}` dimension {d} exceeds i32::MAX").into())
        })
        .collect()
}

fn is_moss_u8_metadata_key(name: &str) -> bool {
    name.ends_with(".comfy_quant") || name.ends_with(".comfy_attention.config")
}

fn header_supports_online_convrot(header: &crate::moss_lora::SafetensorsHeader) -> bool {
    let mut num_layers = 0usize;
    while header
        .tensors
        .contains_key(&format!("layers.{num_layers}.proj.qkv.weight"))
    {
        num_layers += 1;
    }
    if num_layers == 0 {
        return false;
    }
    let Some(o_meta) = header.tensors.get("layers.0.proj.o.weight") else {
        return false;
    };
    let Some(ffn_down_meta) = header.tensors.get("layers.0.proj.ffn_down.weight") else {
        return false;
    };
    if o_meta.shape.len() != 2 || ffn_down_meta.shape.len() != 2 {
        return false;
    }
    let hidden = o_meta.shape[0];
    let ffn = ffn_down_meta.shape[1];
    if hidden == 0 || hidden % 256 != 0 || ffn == 0 || ffn % 256 != 0 {
        return false;
    }
    let (Some(qkv_out), Some(ffn_up_out)) = (hidden.checked_mul(3), ffn.checked_mul(2)) else {
        return false;
    };
    let expected_specs = [
        (".proj.qkv", [qkv_out, hidden]),
        (".proj.o", [hidden, hidden]),
        (".proj.ffn_up_gate", [ffn_up_out, hidden]),
        (".proj.ffn_down", [hidden, ffn]),
    ];
    for layer in 0..num_layers {
        for &(suffix, expected_shape) in &expected_specs {
            let prefix = format!("layers.{layer}{suffix}");
            let Some(meta) = header.tensors.get(&format!("{prefix}.weight")) else {
                return false;
            };
            if meta.dtype != SafetensorsDType::BF16
                || meta.shape != expected_shape
                || header.tensors.contains_key(&format!("{prefix}.scales"))
                || header.tensors.contains_key(&format!("{prefix}.comfy_quant"))
                || header.tensors.contains_key(&format!("{prefix}.weight_scale"))
            {
                return false;
            }
        }
    }
    let block_count = header
        .tensors
        .keys()
        .filter(|name| is_block_weight_name(name))
        .count();
    block_count == num_layers * 4
}

fn collect_dit_loadable_tensors(header: &crate::moss_lora::SafetensorsHeader) -> Result<Vec<String>> {
    let mut names = Vec::with_capacity(header.tensors.len());
    for (name, meta) in &header.tensors {
        if meta.dtype == SafetensorsDType::U8 && !is_moss_u8_metadata_key(name) {
            return Err(format!(
                "MOSS DiT rejects unsupported U8 tensor `{name}` (only .comfy_quant or .comfy_attention.config metadata may use U8)"
            )
            .into());
        }
        if meta.dtype.is_dit_loadable() {
            names.push(name.clone());
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moss_exact_replay_requires_permission_before_readback() {
        for (awaits, allow) in [(false, false), (false, true), (true, true), (true, false)] {
            let mut restored = false;
            let result = restore_exact_replay(awaits, allow, || {
                restored = true;
                Ok(())
            });
            assert_eq!(restored, awaits && allow);
            if awaits && !allow {
                assert!(result.unwrap_err().to_string().contains("precision: \"exact\""));
            } else {
                result.unwrap();
            }
        }
    }

    #[test]
    fn w8a8_probe_requires_nax() {
        unsafe extern "C" {
            fn vf_mlx_is_nax_available() -> bool;
        }

        let available = w8a8_nax_available();
        if !unsafe { vf_mlx_is_nax_available() } {
            assert!(!available);
        }
    }

    #[test]
    fn encode_prompt_keeps_all_tokens_and_chat_markers() {
        let mut tokenizer = tokenizers::Tokenizer::from_bytes(br#"{
            "version":"1.0",
            "pre_tokenizer":{"type":"WhitespaceSplit"},
            "model":{"type":"WordLevel","vocab":{
                "[UNK]":0,"<|im_start|>user":1,"test":2,"last<|im_end|>":3,
                "<|im_start|>assistant":4,"<think>":5
            },"unk_token":"[UNK]"}
        }"#)
        .unwrap();
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: 512,
                ..Default::default()
            }))
            .unwrap();

        for count in [768, 1024, 4097] {
            let body = format!("{}last", "test ".repeat(count));
            let mut expected = vec![1];
            expected.extend(std::iter::repeat_n(2, count));
            expected.extend([3, 4, 5]);
            assert_eq!(encode_prompt(&tokenizer, &body).unwrap(), expected);
            let wrapped = format!("<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n<think>\n");
            assert_eq!(encode_prompt(&tokenizer, &wrapped).unwrap(), expected);
        }
        assert_eq!(tokenizer.get_truncation().unwrap().max_length, 512);
    }

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header_map = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header_map.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header_map).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    fn make_synthetic_header(entries: &[(&str, &str, &[usize])]) -> crate::moss_lora::SafetensorsHeader {
        let mut tensors = std::collections::BTreeMap::new();
        let mut offset = 0u64;
        for &(name, raw_dtype, shape) in entries {
            let (dtype, elem_bytes) = SafetensorsDType::from_raw(raw_dtype);
            let elems: usize = shape.iter().product::<usize>().max(1);
            let byte_len = (elems * elem_bytes.max(1)) as u64;
            tensors.insert(
                name.to_string(),
                crate::moss_lora::SafetensorsTensorMeta {
                    dtype,
                    raw_dtype: raw_dtype.to_string(),
                    shape: shape.to_vec(),
                    file_offset_start: offset,
                    file_offset_end: offset + byte_len,
                },
            );
            offset += byte_len;
        }
        crate::moss_lora::SafetensorsHeader {
            data_start: 0,
            file_len: offset,
            metadata: std::collections::BTreeMap::new(),
            tensors,
        }
    }

    #[test]
    fn mixed_lora_targeting_quantized_weight_fails_closed_before_mutation() {
        let header = make_synthetic_header(&[
            ("video_embedder.weight", "F32", &[16, 8]),
            ("layers.0.proj.qkv.weight", "I8", &[48, 16]),
            ("layers.0.proj.qkv.weight_scale", "F32", &[48, 1]),
            ("layers.0.proj.qkv.comfy_quant", "U8", &[16]),
        ]);
        let target = TargetModel::from_header(&header).unwrap();

        let dir = std::env::temp_dir().join(format!("vf_moss_lora_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mixed_path = dir.join("mixed.safetensors");
        let float_path = dir.join("float_only.safetensors");

        let zeros_f32 = |n: usize| vec![0u8; n * 4];
        write_test_safetensors(
            &mixed_path,
            &[
                ("video_embedder.lora_down.weight", "F32", &[2, 8], &zeros_f32(16)),
                ("video_embedder.lora_up.weight", "F32", &[16, 2], &zeros_f32(32)),
                ("layers.0.proj.qkv.lora_down.weight", "F32", &[2, 16], &zeros_f32(32)),
                ("layers.0.proj.qkv.lora_up.weight", "F32", &[48, 2], &zeros_f32(96)),
            ],
        );
        write_test_safetensors(
            &float_path,
            &[
                ("video_embedder.lora_down.weight", "F32", &[2, 8], &zeros_f32(16)),
                ("video_embedder.lora_up.weight", "F32", &[16, 2], &zeros_f32(32)),
            ],
        );

        let leases = VariantLeaseManager::default();
        let err = normalize_lora_layers(
            &[MossLoraLayer {
                path: mixed_path.to_string_lossy().into_owned(),
                scale: 1.0,
            }],
            &target,
        )
        .expect_err("mixed float + I8 LoRA must fail closed");
        let msg = err.to_string();
        assert!(msg.contains("layers.0.proj.qkv.weight"), "unexpected error: {msg}");
        assert!(msg.contains("I8"), "unexpected error: {msg}");
        assert_eq!(leases.current_variant(), Some(VariantKey::base()));

        let ok_plan = normalize_lora_layers(
            &[MossLoraLayer {
                path: float_path.to_string_lossy().into_owned(),
                scale: 1.0,
            }],
            &target,
        )
        .expect("float-only LoRA should still normalize");
        assert_eq!(ok_plan.ops.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dit_loadable_tensors_allows_u8_metadata_and_rejects_u8_weights() {
        let valid = make_synthetic_header(&[
            ("video_embedder.weight", "BF16", &[16, 8]),
            ("layers.0.proj.qkv.weight", "I8", &[48, 16]),
            ("layers.0.proj.qkv.weight_scale", "F32", &[48, 1]),
            ("layers.0.proj.qkv.comfy_quant", "U8", &[16]),
            ("layers.0.comfy_attention.config", "U8", &[24]),
        ]);
        let names = collect_dit_loadable_tensors(&valid).unwrap();
        assert_eq!(names.len(), 5);

        let invalid = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "U8", &[48, 8]),
            ("layers.0.proj.qkv.comfy_quant", "U8", &[16]),
            ("layers.0.comfy_attention.config", "U8", &[24]),
        ]);
        let err = collect_dit_loadable_tensors(&invalid)
            .expect_err("non-metadata U8 tensor must be rejected");
        assert!(err.to_string().contains("layers.0.proj.qkv.weight"));
    }

    #[test]
    fn header_online_convrot_checks_bf16_alignment_and_absence_of_quant_metadata() {
        let valid = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "BF16", &[768, 256]),
            ("layers.0.proj.o.weight", "BF16", &[256, 256]),
            ("layers.0.proj.ffn_up_gate.weight", "BF16", &[1024, 256]),
            ("layers.0.proj.ffn_down.weight", "BF16", &[256, 512]),
            ("video_embedder.weight", "BF16", &[256, 128]),
        ]);
        assert!(header_supports_online_convrot(&valid));

        let unaligned_hidden = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "BF16", &[384, 128]),
            ("layers.0.proj.o.weight", "BF16", &[128, 128]),
            ("layers.0.proj.ffn_up_gate.weight", "BF16", &[512, 128]),
            ("layers.0.proj.ffn_down.weight", "BF16", &[128, 256]),
        ]);
        assert!(!header_supports_online_convrot(&unaligned_hidden));

        let with_comfy_quant = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "BF16", &[768, 256]),
            ("layers.0.proj.qkv.comfy_quant", "U8", &[16]),
            ("layers.0.proj.o.weight", "BF16", &[256, 256]),
            ("layers.0.proj.ffn_up_gate.weight", "BF16", &[1024, 256]),
            ("layers.0.proj.ffn_down.weight", "BF16", &[256, 512]),
        ]);
        assert!(!header_supports_online_convrot(&with_comfy_quant));

        let with_scales = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "BF16", &[768, 256]),
            ("layers.0.proj.o.weight", "BF16", &[256, 256]),
            ("layers.0.proj.o.scales", "BF16", &[256, 4]),
            ("layers.0.proj.ffn_up_gate.weight", "BF16", &[1024, 256]),
            ("layers.0.proj.ffn_down.weight", "BF16", &[256, 512]),
        ]);
        assert!(!header_supports_online_convrot(&with_scales));

        let non_bf16 = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "F32", &[768, 256]),
            ("layers.0.proj.o.weight", "BF16", &[256, 256]),
            ("layers.0.proj.ffn_up_gate.weight", "BF16", &[1024, 256]),
            ("layers.0.proj.ffn_down.weight", "BF16", &[256, 512]),
        ]);
        assert!(!header_supports_online_convrot(&non_bf16));

        let missing_proj = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "BF16", &[768, 256]),
            ("layers.0.proj.o.weight", "BF16", &[256, 256]),
            ("layers.0.proj.ffn_down.weight", "BF16", &[256, 512]),
        ]);
        assert!(!header_supports_online_convrot(&missing_proj));

        let malformed_qkv_width = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "BF16", &[1024, 256]),
            ("layers.0.proj.o.weight", "BF16", &[256, 256]),
            ("layers.0.proj.ffn_up_gate.weight", "BF16", &[1024, 256]),
            ("layers.0.proj.ffn_down.weight", "BF16", &[256, 512]),
        ]);
        assert!(!header_supports_online_convrot(&malformed_qkv_width));

        let orphaned_layer_key = make_synthetic_header(&[
            ("layers.0.proj.qkv.weight", "BF16", &[768, 256]),
            ("layers.0.proj.o.weight", "BF16", &[256, 256]),
            ("layers.2.proj.ffn_up_gate.weight", "BF16", &[1024, 256]),
            ("layers.0.proj.ffn_down.weight", "BF16", &[256, 512]),
        ]);
        assert!(!header_supports_online_convrot(&orphaned_layer_key));
    }

    #[test]
    fn sampler_parsing_normalizes_case_and_rejects_unknown_names() {
        assert_eq!(MossSampler::default(), MossSampler::Euler);
        assert_eq!(MossSampler::parse("euler").unwrap(), MossSampler::Euler);
        assert_eq!(MossSampler::parse("EULER").unwrap(), MossSampler::Euler);
        assert_eq!(MossSampler::parse("unipc").unwrap(), MossSampler::UniPc);
        assert_eq!(MossSampler::parse("UniPC").unwrap(), MossSampler::UniPc);
        assert_eq!(MossSampler::parse("  UniPc  ").unwrap(), MossSampler::UniPc);
        assert!(MossSampler::parse("ddim").is_err());
        assert!(MossSampler::parse("").is_err());
    }

    #[test]
    fn image_plan_separates_the_precision_from_the_numeric_route() {
        for (precision, route, sampler, steps) in [
            (ImagePrecision::Exact, DenoisePrecision::Exact, MossSampler::Euler, 50),
            (ImagePrecision::Auto, DenoisePrecision::Auto, MossSampler::Euler, 50),
            (ImagePrecision::Fast, DenoisePrecision::Auto, MossSampler::UniPc, 30),
            (ImagePrecision::VeryFast, DenoisePrecision::Auto, MossSampler::UniPc, 15),
        ] {
            assert_eq!(ImagePlan::new(precision), ImagePlan { precision, route, sampler, steps });
        }
    }

    #[test]
    fn only_veryfast_replaces_the_sgm_uniform_schedule() {
        for precision in ImagePrecision::ALL {
            let plan = ImagePlan::new(precision);
            for shift in [1.0, 3.0, MOSS_SHIFT] {
                let uniform = plan.sigmas(shift) == sgm_uniform_sigmas(plan.steps, shift);
                assert_eq!(uniform, precision != ImagePrecision::VeryFast, "{precision} shift {shift}");
            }
        }
    }

    #[test]
    fn beta_shift_sigmas_match_reference_quantiles() {
        // Computed with 30-digit arithmetic from the regularized incomplete beta function.
        let reference = [
            (1.0, [
                1.0, 0.9797611901, 0.9364589163, 0.8770782495, 0.8054331031, 0.7245867092, 0.6372990092, 0.5461889545,
                0.4538110455, 0.3627009908, 0.2754132908, 0.1945668969, 0.1229217505, 0.06354108369, 0.02023880992, 0.0,
            ]),
            (3.0, [
                1.0, 0.9931614608, 0.9778827355, 0.9553686399, 0.9254780285, 0.887548473, 0.8405428178, 0.7831122936,
                0.7136807353, 0.6306373726, 0.5327738653, 0.4201904045, 0.2959964483, 0.1691298617, 0.05835438322, 0.0,
            ]),
            (MOSS_SHIFT, [
                1.0, 0.9958856219, 0.9866111918, 0.972734424, 0.9539130201, 0.9293512603, 0.8978075635, 0.8575052307,
                0.8059887814, 0.739963286, 0.6552301198, 0.5470686703, 0.4120225969, 0.253320406, 0.09361539302, 0.0,
            ]),
        ];
        for (shift, expected) in reference {
            let sigmas = ImagePlan::new(ImagePrecision::VeryFast).sigmas(shift);
            assert_eq!(sigmas.len(), expected.len());
            for (step, (sigma, expected)) in sigmas.iter().zip(expected).enumerate() {
                let error = (f64::from(*sigma) - expected).abs();
                assert!(error < 1e-7, "shift {shift} step {step}: {sigma} vs {expected}");
            }
        }
        assert!((f64::from(beta_shift_sigmas(25, 5.0)[24]) - 0.04186791121).abs() < 1e-8);
    }

    #[test]
    fn beta_shift_sigmas_stay_finite_and_strictly_decreasing() {
        for steps in (1..=200).chain([500, 1000]) {
            for shift in [0.5, 1.0, 3.0, 5.0, 12.0] {
                let sigmas = beta_shift_sigmas(steps, shift);
                assert_eq!(sigmas.len(), steps + 1);
                assert!(validate_sigmas(&sigmas).is_ok(), "{steps} steps, shift {shift}");
            }
        }
    }

    #[test]
    fn validate_sigmas_enforces_nonempty_decreasing_nonnegative_bounds() {
        assert!(validate_sigmas(&[1.0, 0.0]).is_ok());
        assert!(validate_sigmas(&[1.0, 0.7, 0.3, 0.0]).is_ok());
        assert!(validate_sigmas(&[]).is_err());
        assert!(validate_sigmas(&[1.0]).is_err());
        assert!(validate_sigmas(&[1.0, 0.5, 0.5, 0.0]).is_err());
        assert!(validate_sigmas(&[1.0, 0.3, 0.6, 0.0]).is_err());
        assert!(validate_sigmas(&[1.0, -0.1, 0.0]).is_err());
        assert!(validate_sigmas(&[1.0, f32::NAN, 0.0]).is_err());
        assert!(validate_sigmas(&[1.0, f32::INFINITY, 0.0]).is_err());
        assert!(validate_sigmas(&[0.9, 0.5, 0.0]).is_err());
        assert!(validate_sigmas(&[1.0, 0.5, 0.1]).is_err());
    }

    #[test]
    fn finalize_cache_ceiling_lease_is_512_mib_and_nestable() {
        assert_eq!(MOSS_FINALIZE_CACHE_CEILING_BYTES, 512 << 20);
        let outer = image_cache_lease(1024, 1024).unwrap();
        let inner = crate::governor::WiredLimitArbiter::global()
            .cache_ceiling_lease(MOSS_FINALIZE_CACHE_CEILING_BYTES)
            .unwrap();
        drop(inner);
        drop(outer);
    }

    fn write_synthetic_moss_dit(path: &Path, num_layers: usize, hidden: usize, ffn: usize) {
        let mut seed = 1000u64;
        let mut next_bf16 = |len: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 2);
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                let v = (u * 2.0 - 1.0) * scale;
                let bits = v.to_bits();
                let lsb = (bits >> 16) & 1;
                let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
                out.extend_from_slice(&bf16.to_le_bytes());
            }
            out
        };
        let head_dim = 64usize;
        let text_in = 64usize;
        let latent_ch = 16usize;
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: String, shape: Vec<usize>, scale: f32| {
            let len: usize = shape.iter().product();
            tensors.push((name, shape, next_bf16(len, scale)));
        };
        for l in 0..num_layers {
            push(format!("layers.{l}.proj.qkv.weight"), vec![3 * hidden, hidden], 0.03);
            push(format!("layers.{l}.proj.o.weight"), vec![hidden, hidden], 0.03);
            push(format!("layers.{l}.proj.ffn_up_gate.weight"), vec![2 * ffn, hidden], 0.03);
            push(format!("layers.{l}.proj.ffn_down.weight"), vec![hidden, ffn], 0.03);
            push(format!("layers.{l}.norm1.weight"), vec![hidden], 1.0);
            push(format!("layers.{l}.norm2.weight"), vec![hidden], 1.0);
            push(format!("layers.{l}.q_norm.weight"), vec![head_dim], 1.0);
            push(format!("layers.{l}.k_norm.weight"), vec![head_dim], 1.0);
        }
        push("text_embedder.proj.weight".into(), vec![hidden, text_in], 0.03);
        push("text_embedder.proj.bias".into(), vec![hidden], 0.01);
        push("time_embedding.0.weight".into(), vec![hidden, 256], 0.03);
        push("time_embedding.0.bias".into(), vec![hidden], 0.01);
        push("time_embedding.2.weight".into(), vec![hidden, hidden], 0.03);
        push("time_embedding.2.bias".into(), vec![hidden], 0.01);
        push("shared_block_modulation.weight".into(), vec![6 * hidden, hidden], 0.02);
        push("shared_block_modulation.bias".into(), vec![6 * hidden], 0.01);
        push("video_embedder.weight".into(), vec![hidden, latent_ch], 0.03);
        push("video_embedder.bias".into(), vec![hidden], 0.01);
        push("video_head_modulation.weight".into(), vec![2 * hidden, hidden], 0.02);
        push("video_head_modulation.bias".into(), vec![2 * hidden], 0.01);
        push("final_norm_video.weight".into(), vec![hidden], 1.0);
        push("final_linear_video.weight".into(), vec![latent_ch, hidden], 0.03);

        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut body = Vec::new();
        for (name, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            body.extend_from_slice(&bytes);
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file = std::fs::File::create(path).unwrap();
        use std::io::Write;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&body).unwrap();
        file.sync_all().unwrap();
    }

    #[test]
    fn moss_cooperative_open_releases_cache_ceiling_lease_across_yield_points() {
        use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

        struct IsolatedLimitBackend {
            wired: AtomicU64,
            cache: AtomicU64,
            ceiling_hits: AtomicU64,
        }

        impl crate::governor::LimitBackend for IsolatedLimitBackend {
            fn exchange_wired_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                Ok(self.wired.swap(requested, AtomicOrdering::AcqRel))
            }

            fn exchange_cache_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                if requested == MOSS_FINALIZE_CACHE_CEILING_BYTES {
                    self.ceiling_hits.fetch_add(1, AtomicOrdering::Relaxed);
                }
                Ok(self.cache.swap(requested, AtomicOrdering::AcqRel))
            }

            fn purge_tls_caches(&self) {}

            fn sync_all_streams(&self) -> std::result::Result<(), String> {
                Ok(())
            }

            fn clear_cache(&self) -> std::result::Result<(), String> {
                Ok(())
            }

            fn memory_counters(&self) -> Option<crate::governor::UnloadBarrierSnapshot> {
                Some(crate::governor::UnloadBarrierSnapshot::default())
            }
        }

        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir_path = std::env::temp_dir().join(format!(
            "vf-moss-coop-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir_path).unwrap();
        let _dir = TempDirGuard(dir_path.clone());
        let dit_path = dir_path.join("dit.safetensors");
        write_synthetic_moss_dit(&dit_path, 4, 256, 512);

        let baseline_cache = 2u64 << 30;
        let backend = IsolatedLimitBackend {
            wired: AtomicU64::new(32u64 << 30),
            cache: AtomicU64::new(baseline_cache),
            ceiling_hits: AtomicU64::new(0),
        };
        let arbiter = crate::governor::WiredLimitArbiter::with_backend(backend, None, None);
        let _baseline = arbiter
            .lease(crate::governor::WiredDemand {
                cache_limit_bytes: Some(baseline_cache),
                ..Default::default()
            })
            .unwrap();
        let expected_cache = arbiter.current_limits().1;
        assert_eq!(expected_cache, Some(baseline_cache));

        for precision in [DenoisePrecision::Exact, DenoisePrecision::Auto] {
            let options = DenoiseOptions {
                route: DenoiseRoute::Environment,
                precision,
            };
            let progress = Arc::new(AtomicU8::new(0));
            let mut fut = Box::pin(MossModel::open_impl(
                dit_path.clone(),
                None,
                options,
                Some(progress.clone()),
                true,
                &arbiter,
            ));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            let mut waiting_io_yields = 0usize;
            let mut progress_yields = 0usize;

            let coop_model = loop {
                let (poll, waiting_io) = crate::text::poll_load_io(|| fut.as_mut().poll(&mut cx));
                match poll {
                    std::task::Poll::Pending => {
                        let cache_at_yield = arbiter.current_limits().1;
                        assert_eq!(
                            cache_at_yield, expected_cache,
                            "cache ceiling lease must not remain active across yield ({precision:?})"
                        );
                        if waiting_io {
                            waiting_io_yields += 1;
                            std::thread::yield_now();
                        } else {
                            progress_yields += 1;
                        }
                    }
                    std::task::Poll::Ready(result) => break result.unwrap(),
                }
            };

            assert!(
                waiting_io_yields >= 1,
                "cooperative open must offload header/tensor IO ({precision:?})"
            );
            assert!(
                progress_yields >= 2,
                "cooperative open must yield between bounded MLX steps ({precision:?}): got {progress_yields}"
            );
            assert_eq!(arbiter.current_limits().1, expected_cache);
            assert_eq!(arbiter.active_slot_count(), 1);

            let sync_model = MossModel::open(&dit_path, None, options).unwrap();
            assert_eq!(coop_model.precast_f32(), sync_model.precast_f32());
            assert_eq!(coop_model.supports_bf16(), sync_model.supports_bf16());
            assert_eq!(coop_model.resident_dit_layers(), sync_model.resident_dit_layers());

            for name in [
                "layers.0.proj.qkv.weight",
                "layers.0.proj.o.weight",
                "layers.3.proj.ffn_up_gate.weight",
                "layers.3.proj.ffn_down.weight",
                "final_linear_video.weight",
            ] {
                assert_eq!(
                    coop_model.weight_dtype(name).unwrap(),
                    sync_model.weight_dtype(name).unwrap(),
                    "dtype mismatch on {name} ({precision:?})"
                );
                let (coop_shape, coop_w) = coop_model.read_weight_f32(name).unwrap();
                let (sync_shape, sync_w) = sync_model.read_weight_f32(name).unwrap();
                assert_eq!(
                    coop_shape, sync_shape,
                    "shape mismatch on {name} ({precision:?})"
                );
                assert_eq!(
                    coop_w.len(),
                    sync_w.len(),
                    "length mismatch on {name} ({precision:?})"
                );
                for (i, (&a, &b)) in coop_w.iter().zip(sync_w.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "bitwise mismatch on {name}[{i}] ({precision:?}): {a} vs {b}"
                    );
                }
            }
            drop(coop_model);
            drop(sync_model);
        }
    }

    fn write_synthetic_moss_text_encoder(path: &Path) {
        fn bf16_bytes(len: usize, seed: &mut u64, scale: f32, offset: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 2);
            for _ in 0..len {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let unit = ((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                let v = offset + unit * scale;
                let bits = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }

        let vocab = 32usize;
        let hidden = 64usize;
        let mlp_dim = 64usize;
        let key_width = 16 * 128usize;
        let value_width = 32 * 128usize;
        let conv_width = 2 * key_width + value_width;
        let attn_q_out = 16 * 2 * 256usize;
        let attn_kv_out = 4 * 256usize;
        let attn_o_in = 16 * 256usize;

        let mut seed = 101u64;
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: String, shape: Vec<usize>, scale: f32, offset: f32| {
            let count: usize = shape.iter().product();
            let bytes = bf16_bytes(count, &mut seed, scale, offset);
            tensors.push((name, shape, bytes));
        };

        let root = "model.language_model.";
        push(format!("{root}embed_tokens.weight"), vec![vocab, hidden], 0.1, 0.0);
        push(format!("{root}norm.weight"), vec![hidden], 0.05, 0.0);
        for i in 0..32usize {
            let p = format!("{root}layers.{i}.");
            push(format!("{p}input_layernorm.weight"), vec![hidden], 0.05, 0.0);
            push(format!("{p}post_attention_layernorm.weight"), vec![hidden], 0.05, 0.0);
            if i % 4 == 3 {
                let a = format!("{p}self_attn.");
                push(format!("{a}q_proj.weight"), vec![attn_q_out, hidden], 0.02, 0.0);
                push(format!("{a}k_proj.weight"), vec![attn_kv_out, hidden], 0.02, 0.0);
                push(format!("{a}v_proj.weight"), vec![attn_kv_out, hidden], 0.02, 0.0);
                push(format!("{a}o_proj.weight"), vec![hidden, attn_o_in], 0.02, 0.0);
                push(format!("{a}q_norm.weight"), vec![256], 0.05, 0.0);
                push(format!("{a}k_norm.weight"), vec![256], 0.05, 0.0);
            } else {
                let l = format!("{p}linear_attn.");
                push(format!("{l}in_proj_qkv.weight"), vec![conv_width, hidden], 0.02, 0.0);
                push(format!("{l}in_proj_z.weight"), vec![value_width, hidden], 0.02, 0.0);
                push(format!("{l}in_proj_a.weight"), vec![32, hidden], 0.02, 0.0);
                push(format!("{l}in_proj_b.weight"), vec![32, hidden], 0.02, 0.0);
                push(format!("{l}out_proj.weight"), vec![hidden, value_width], 0.02, 0.0);
                push(format!("{l}conv1d.weight"), vec![conv_width, 1, 4], 0.02, 0.0);
                push(format!("{l}A_log"), vec![32], 0.1, -2.0);
                push(format!("{l}dt_bias"), vec![32], 0.1, 0.0);
                push(format!("{l}norm.weight"), vec![128], 0.05, 1.0);
            }
            push(format!("{p}mlp.gate_proj.weight"), vec![mlp_dim, hidden], 0.02, 0.0);
            push(format!("{p}mlp.up_proj.weight"), vec![mlp_dim, hidden], 0.02, 0.0);
            push(format!("{p}mlp.down_proj.weight"), vec![hidden, mlp_dim], 0.02, 0.0);
        }

        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut body = Vec::new();
        for (name, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            body.extend_from_slice(&bytes);
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file = std::fs::File::create(path).unwrap();
        use std::io::Write;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&body).unwrap();
        file.sync_all().unwrap();
    }

    #[test]
    fn moss_text_stepper_releases_512mib_cache_ceiling_across_every_yield() {
        use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

        struct IsolatedLimitBackend {
            wired: AtomicU64,
            cache: AtomicU64,
            ceiling_hits: Arc<AtomicU64>,
        }

        impl crate::governor::LimitBackend for IsolatedLimitBackend {
            fn exchange_wired_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                Ok(self.wired.swap(requested, AtomicOrdering::AcqRel))
            }

            fn exchange_cache_limit(&self, requested: u64) -> std::result::Result<u64, String> {
                if requested == MOSS_LOAD_CACHE_CEILING_BYTES {
                    self.ceiling_hits.fetch_add(1, AtomicOrdering::Relaxed);
                }
                Ok(self.cache.swap(requested, AtomicOrdering::AcqRel))
            }

            fn purge_tls_caches(&self) {}

            fn sync_all_streams(&self) -> std::result::Result<(), String> {
                Ok(())
            }

            fn clear_cache(&self) -> std::result::Result<(), String> {
                Ok(())
            }

            fn memory_counters(&self) -> Option<crate::governor::UnloadBarrierSnapshot> {
                Some(crate::governor::UnloadBarrierSnapshot::default())
            }
        }

        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir_path = std::env::temp_dir().join(format!(
            "vf-moss-text-stepper-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir_path).unwrap();
        let _dir = TempDirGuard(dir_path.clone());
        let te_path = dir_path.join("text_encoder.safetensors");
        write_synthetic_moss_text_encoder(&te_path);

        let baseline_cache = 2u64 << 30;
        let ceiling_hits = Arc::new(AtomicU64::new(0));
        let backend = IsolatedLimitBackend {
            wired: AtomicU64::new(32u64 << 30),
            cache: AtomicU64::new(baseline_cache),
            ceiling_hits: ceiling_hits.clone(),
        };
        let arbiter = crate::governor::WiredLimitArbiter::with_backend(backend, None, None);
        let _baseline = arbiter
            .lease(crate::governor::WiredDemand {
                cache_limit_bytes: Some(baseline_cache),
                ..Default::default()
            })
            .unwrap();
        let expected_cache = arbiter.current_limits().1;
        assert_eq!(expected_cache, Some(baseline_cache));

        let pos = [5u32, 3, 4, 12];
        let neg = [2u32, 8, 19];
        let mut stepper = MossTextStepper::create_with_arbiter(&te_path, &pos, &neg, 4.0, &arbiter)
            .unwrap();
        assert_eq!(
            arbiter.current_limits().1,
            expected_cache,
            "create must release cache ceiling before returning"
        );
        assert_eq!(ceiling_hits.load(AtomicOrdering::Relaxed), 1);

        let mut ticks = 0usize;
        loop {
            let done = stepper.step_with_arbiter(2, &arbiter).unwrap();
            ticks += 1;
            assert_eq!(
                arbiter.current_limits().1,
                expected_cache,
                "step {ticks} must release cache ceiling before yielding"
            );
            if done {
                break;
            }
        }
        assert_eq!(ticks, 16);
        assert_eq!(ceiling_hits.load(AtomicOrdering::Relaxed), 17);
        let stepped_cond = stepper.take_conditioning().unwrap();
        assert_eq!(arbiter.current_limits().1, expected_cache);
        let sync_cond = MossConditioning::encode_text(&te_path, &pos, &neg, 4.0).unwrap();
        drop(stepped_cond);
        drop(sync_cond);
    }
}
