//! Native MLX text-to-image inference for the MOSS-Image-SFT checkpoint.

use std::error::Error;
use std::ffi::{CString, c_char};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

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
    pub seed: u64,
    pub width: i32,
    pub height: i32,
    pub guidance: f32,
    pub skip_unconditional: Option<i32>,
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

#[derive(Clone, Copy, Default)]
pub struct DenoiseOptions {
    pub route: DenoiseRoute,
    pub precision: DenoisePrecision,
    pub fp32_edge_steps: usize,
    pub cache_delta: Option<f32>,
    pub experimental_d1c: bool,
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
            precision_used: DenoisePrecision::Exact,
        }
    }
}

fn path_arg(path: &Path) -> Result<CString> {
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

fn optional_ptr(path: Option<&CString>) -> *const c_char {
    path.map_or(ptr::null(), |path| path.as_ptr())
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
    skip_unconditional: i32,
    route: DenoiseRoute,
    precision: DenoisePrecision,
    fp32_edge_steps: usize,
    cache_delta: f32,
    experimental_d1c: bool,
}

unsafe extern "C" {
    fn vf_moss_generate(request: *const Request, error: *mut c_char, capacity: usize) -> i32;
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

pub fn generate_with_options(
    input: &ImageRequest<'_>,
    followups: &[ImageOutput<'_>],
    options: DenoiseOptions,
) -> Result<Vec<ImageReceipt>> {
    if options.cache_delta.is_some_and(|delta| {
        !delta.is_finite() || delta < 0.0 || options.precision != DenoisePrecision::Fast
    }) {
        return Err(
            "MOSS cache delta requires fast precision and a finite nonnegative value".into(),
        );
    }
    if [input.width, input.height]
        .into_iter()
        .any(|n| !(16..=4096).contains(&n) || n % 16 != 0)
        || input.positive.is_empty()
        || input.positive.len() > 4096
        || !input.guidance.is_finite()
        || input.guidance < 0.0
        || (input.guidance != 1.0 && (input.negative.is_empty() || input.negative.len() > 4096))
        || input
            .skip_unconditional
            .is_some_and(|index| !(0..42).contains(&index))
        || input.sigmas.len() < 2
        || input.sigmas.first() != Some(&1.0)
        || input.sigmas.last() != Some(&0.0)
        || input
            .sigmas
            .windows(2)
            .any(|pair| !pair[1].is_finite() || pair[0] <= pair[1])
    {
        return Err("Invalid MOSS image dimensions, conditioning or sigma schedule".into());
    }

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
        skip_unconditional: input.skip_unconditional.unwrap_or(-1),
        route: options.route,
        precision: options.precision,
        fp32_edge_steps: options.fp32_edge_steps,
        cache_delta: options.cache_delta.unwrap_or(-1.0),
        experimental_d1c: options.experimental_d1c,
    };
    let mut error = [0u8; 2048];
    if unsafe { vf_moss_generate(&request, error.as_mut_ptr().cast(), error.len()) } != 0 {
        let end = error
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(error.len());
        return Err(String::from_utf8_lossy(&error[..end]).into_owned().into());
    }
    Ok(receipts)
}
