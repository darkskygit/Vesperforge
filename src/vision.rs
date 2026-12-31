//! Vision tower specification, image decoding, preprocessing, and chat-template placeholder expansion.

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;

use serde_json::Value;

use crate::deepseek41_loader::FileIdentity;
use crate::dialect::{BAILING_VISION_CONTROL_IDS, QWEN_VISION_CONTROL_IDS};
use crate::moss_lora::Sha256;
use crate::text::VisionSpan;

mod preprocess;
pub use preprocess::PreparedImage;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const MERGE_SIZE: usize = 2;
const ERROR_CAPACITY: usize = 1024;

/// Default decoded pixel cap (64 MP) for in-memory image decoding.
pub const DEFAULT_MAX_IMAGE_PIXELS: u32 = 64 * 1024 * 1024;
/// Maximum encoded image payload size accepted by in-memory decoders (32 MiB).
pub const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;

/// Resized 8-bit RGB image with content digest and grid metadata, safe to pass across threads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImageInput {
    pub width: usize,
    pub height: usize,
    pub rgb: Arc<[u8]>,
    pub sha256: [u8; 32],
    pub grid_thw: [usize; 3],
    pub rows: usize,
    pub is_video: bool,
}

/// Model-specific vision control token IDs read from the checkpoint configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionControlTokens {
    pub vision_start: u32,
    pub vision_end: u32,
    pub image_pad: u32,
    pub video_start: u32,
    pub video_end: u32,
    pub video_pad: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionFlavor {
    Qwen,
    Glm,
    Bailing,
    Inkling2,
    DeepSeek41,
}

type Flavor = VisionFlavor;

impl Flavor {
    fn tokens(self) -> (u32, u32, u32, u32) {
        let c = self.default_control_tokens();
        (c.vision_start, c.image_pad, c.vision_end, c.video_pad)
    }

    fn default_control_tokens(self) -> VisionControlTokens {
        match self {
            Self::Qwen => VisionControlTokens {
                vision_start: QWEN_VISION_CONTROL_IDS.vision_start,
                vision_end: QWEN_VISION_CONTROL_IDS.vision_end,
                image_pad: QWEN_VISION_CONTROL_IDS.image_pad,
                video_start: QWEN_VISION_CONTROL_IDS.video_start,
                video_end: QWEN_VISION_CONTROL_IDS.video_end,
                video_pad: QWEN_VISION_CONTROL_IDS.video_pad,
            },
            Self::Glm => VisionControlTokens {
                vision_start: 154830,
                vision_end: 154831,
                image_pad: 154854,
                video_start: 154830,
                video_end: 154831,
                video_pad: 154855,
            },
            Self::Bailing => VisionControlTokens {
                vision_start: BAILING_VISION_CONTROL_IDS.vision_start,
                vision_end: BAILING_VISION_CONTROL_IDS.vision_end,
                image_pad: BAILING_VISION_CONTROL_IDS.image_pad,
                video_start: BAILING_VISION_CONTROL_IDS.video_start,
                video_end: BAILING_VISION_CONTROL_IDS.video_end,
                video_pad: BAILING_VISION_CONTROL_IDS.video_pad,
            },
            Self::Inkling2 => VisionControlTokens {
                vision_start: 0,
                vision_end: 0,
                image_pad: 200054,
                video_start: 0,
                video_end: 0,
                video_pad: 200054,
            },
            Self::DeepSeek41 => VisionControlTokens {
                vision_start: 0,
                vision_end: 0,
                image_pad: 129264,
                video_start: 0,
                video_end: 0,
                video_pad: 129264,
            },
        }
    }

    fn patch_size(self) -> usize {
        match self {
            Self::Qwen | Self::Bailing => 16,
            Self::Glm | Self::DeepSeek41 => 14,
            Self::Inkling2 => 20,
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct RgbView {
    pixels: *const u8,
    len: usize,
    width: u32,
    height: u32,
}

unsafe extern "C" {
    fn vf_glm_vision_load(
        shards: *const *const c_char,
        count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_inkling2_vision_load(
        shards: *const *const c_char,
        count: usize,
        num_hidden_layers: u32,
        output_width: u32,
        layer_norm_eps: f32,
        rope_theta: f32,
        projector_bias: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_deepseek41_vision_load(
        shards: *const *const c_char,
        count: usize,
        num_hidden_layers: u32,
        output_width: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_vision_load_shards(
        shards: *const *const c_char,
        count: usize,
        prefix: *const c_char,
        output_width: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_vision_weight_bytes(vision: *const c_void) -> u64;
    fn vf_vision_free(vision: *mut c_void);
    fn vf_vision_try_free(vision: *mut c_void) -> bool;
    fn vf_vision_read_rgb(
        path: *const c_char,
        view: *mut RgbView,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_vision_read_rgb_bytes(
        data: *const u8,
        len: usize,
        max_pixels: u32,
        view: *mut RgbView,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_vision_read_rgb_bytes_checkerboard(
        data: *const u8,
        len: usize,
        max_pixels: u32,
        view: *mut RgbView,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_vision_free_rgb(image: *mut c_void);
    fn vf_vision_encode_coords_thw(
        vision: *const c_void,
        pixels: *const f32,
        pixel_count: usize,
        patch_y: *const i32,
        patch_x: *const i32,
        patch_count: usize,
        grid_t: u32,
        grid_h: u32,
        grid_w: u32,
        patch_extent: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_inkling2_vision_encode(
        vision: *const c_void,
        pixels: *const f32,
        pixel_count: usize,
        grid_rows: u32,
        grid_cols: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_deepseek41_vision_encode(
        vision: *const c_void,
        pixels: *const f32,
        pixel_count: usize,
        grid_h: u32,
        grid_w: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_vision_embedding_rows(embedding: *const c_void) -> usize;
    fn vf_vision_embedding_free(embedding: *mut c_void);
    fn vf_vision_embedding_copy(
        embedding: *const c_void,
        output: *mut f32,
        count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

fn c_path(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("Path contains an embedded NUL byte: {}", path.display()))
}

fn native_error(buffer: &[c_char; ERROR_CAPACITY]) -> String {
    // The buffer starts zeroed and the native functions terminate error messages.
    unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

struct DecodedImage {
    handle: NonNull<c_void>,
    view: RgbView,
}

impl DecodedImage {
    fn read(path: &CStr) -> Result<Self, String> {
        let mut view = RgbView::default();
        let mut error = [0; ERROR_CAPACITY];
        let handle = unsafe {
            vf_vision_read_rgb(path.as_ptr(), &mut view, error.as_mut_ptr(), error.len())
        };
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| native_error(&error))?,
            view,
        })
    }

    fn read_bytes(bytes: &[u8], max_pixels: u32) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("Image byte buffer is empty".into());
        }
        if bytes.len() > MAX_IMAGE_BYTES {
            return Err(format!(
                "Image payload exceeds maximum size of {} bytes",
                MAX_IMAGE_BYTES
            ));
        }
        let mut view = RgbView::default();
        let mut error = [0; ERROR_CAPACITY];
        let handle = unsafe {
            vf_vision_read_rgb_bytes(
                bytes.as_ptr(),
                bytes.len(),
                max_pixels,
                &mut view,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| native_error(&error))?,
            view,
        })
    }

    fn read_bytes_checkerboard(bytes: &[u8], max_pixels: u32) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("Image byte buffer is empty".into());
        }
        if bytes.len() > MAX_IMAGE_BYTES {
            return Err(format!(
                "Image payload exceeds maximum size of {} bytes",
                MAX_IMAGE_BYTES
            ));
        }
        let mut view = RgbView::default();
        let mut error = [0; ERROR_CAPACITY];
        let handle = unsafe {
            vf_vision_read_rgb_bytes_checkerboard(
                bytes.as_ptr(),
                bytes.len(),
                max_pixels,
                &mut view,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| native_error(&error))?,
            view,
        })
    }

    fn pixels(&self) -> &[u8] {
        // The native decoder owns this view until the handle is freed.
        unsafe { std::slice::from_raw_parts(self.view.pixels, self.view.len) }
    }
}

impl Drop for DecodedImage {
    fn drop(&mut self) {
        unsafe { vf_vision_free_rgb(self.handle.as_ptr()) }
    }
}

/// Owned 8-bit RGB image decoded from in-memory JPEG, PNG, or WebP bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedRgb {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Decodes in-memory JPEG, PNG, or WebP bytes into an EXIF-oriented RGB buffer.
/// Passing `max_pixels == 0` uses `DEFAULT_MAX_IMAGE_PIXELS` (64 MP).
pub fn decode_rgb_bytes(bytes: &[u8], max_pixels: u32) -> Result<DecodedRgb, String> {
    let decoded = DecodedImage::read_bytes(bytes, max_pixels)?;
    Ok(DecodedRgb {
        width: decoded.view.width,
        height: decoded.view.height,
        pixels: decoded.pixels().to_vec(),
    })
}

/// Decodes in-memory JPEG, PNG, or WebP bytes into an EXIF-oriented RGB buffer,
/// compositing transparent pixels over an 8x8 checkerboard (204 / 153) in oriented coordinates.
pub fn decode_rgb_bytes_checkerboard(bytes: &[u8], max_pixels: u32) -> Result<DecodedRgb, String> {
    let decoded = DecodedImage::read_bytes_checkerboard(bytes, max_pixels)?;
    Ok(DecodedRgb {
        width: decoded.view.width,
        height: decoded.view.height,
        pixels: decoded.pixels().to_vec(),
    })
}

fn decode_base64(input: &str, max_decoded_bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() / 4).saturating_mul(3).min(max_decoded_bytes));
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if pad > 0 && b != b'=' {
            return Err("Invalid base64 padding".into());
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => return Err("Invalid base64 character".into()),
        };
        buf[count] = val;
        count += 1;
        if count == 4 {
            if pad > 2 {
                return Err("Invalid base64 padding".into());
            }
            let emit = 3 - pad;
            if out.len() + emit > max_decoded_bytes {
                return Err(format!(
                    "Decoded image payload exceeds maximum size of {} bytes",
                    max_decoded_bytes
                ));
            }
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad == 0 {
                out.push((buf[2] << 6) | buf[3]);
            }
            count = 0;
        }
    }
    if count != 0 {
        return Err("Truncated base64 image payload".into());
    }
    Ok(out)
}

/// Parses a base64-encoded inline image `data:` URL into raw image bytes.
pub fn decode_data_url(data_url: &str) -> Result<Vec<u8>, String> {
    let rest = data_url
        .strip_prefix("data:")
        .ok_or("Expected a data: URL for inline image")?;
    let (header, payload) = rest
        .split_once(',')
        .ok_or("Malformed image data URL (missing comma)")?;
    let mut parts = header.split(';');
    let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    if !matches!(mime.as_str(), "image/jpeg" | "image/jpg" | "image/png" | "image/webp") {
        return Err(format!("Unsupported inline image MIME type: {mime}"));
    }
    if !parts.any(|p| p.trim().eq_ignore_ascii_case("base64")) {
        return Err("Inline image data URL must be base64-encoded".into());
    }
    decode_base64(payload, MAX_IMAGE_BYTES)
}

fn read_json(path: &Path) -> Result<Value, String> {
    let contents =
        std::fs::read(path).map_err(|error| format!("Read {}: {error}", path.display()))?;
    serde_json::from_slice(&contents).map_err(|error| format!("Parse {}: {error}", path.display()))
}

#[derive(Clone, Debug)]
struct Processor {
    min_pixels: u64,
    max_pixels: u64,
    mean: [f32; 3],
    stddev: [f32; 3],
    rescale_factor: f32,
    max_image_tokens: usize,
    max_wh_ratio: Option<f64>,
}

impl Processor {
    fn load_glm(model_dir: &Path) -> Result<Self, String> {
        let config = read_json(&model_dir.join("processor_config.json"))?;
        let config = &config["image_processor"];
        for (name, expected) in [
            ("patch_size", 14),
            ("temporal_patch_size", 2),
            ("merge_size", 2),
            ("patch_expand_factor", 1),
        ] {
            if config[name].as_u64() != Some(expected) {
                return Err(format!("GLM vision requires {name} = {expected}"));
            }
        }
        let count = |name: &str| {
            config[name]
                .as_u64()
                .filter(|n| (1..=8000).contains(n))
                .ok_or_else(|| format!("Invalid GLM vision token budget {name}"))
        };
        let min_pixels = count("min_image_tokens")? * 28 * 28;
        let max_pixels = count("max_image_tokens")? * 28 * 28;
        if min_pixels > max_pixels {
            return Err("Invalid GLM vision pixel budget".into());
        }
        let channel = |name: &str| -> Result<[f32; 3], String> {
            serde_json::from_value::<[f32; 3]>(config[name].clone())
                .map_err(|_| format!("Invalid GLM vision {name}"))
        };
        let mean = channel("image_mean")?;
        let stddev = channel("image_std")?;
        if mean.iter().any(|v| !v.is_finite()) || stddev.iter().any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("Invalid GLM vision normalization".into());
        }
        Ok(Self {
            min_pixels,
            max_pixels,
            mean,
            stddev,
            rescale_factor: 1.0 / 255.0,
            max_image_tokens: 1280,
            max_wh_ratio: None,
        })
    }

    fn load(model_dir: &Path) -> Result<Self, String> {
        let config = read_json(&model_dir.join("preprocessor_config.json"))?;
        for (field, supported) in [
            ("patch_size", 16),
            ("temporal_patch_size", 2),
            ("merge_size", MERGE_SIZE as u64),
        ] {
            if config[field].as_u64() != Some(supported) {
                return Err(format!("Qwen vision requires {field} = {supported}"));
            }
        }

        let pixel_budget = |field: &str| {
            config["size"][field]
                .as_u64()
                .filter(|value| (1024..=16_777_216).contains(value))
                .ok_or_else(|| format!("Invalid Qwen vision pixel budget: {field}"))
        };
        let channel_values = |field: &str| -> Result<[f32; 3], String> {
            let error = || format!("Qwen vision requires three finite values for {field}");
            let values = config[field].as_array().ok_or_else(error)?;
            if values.len() != 3 {
                return Err(error());
            }
            let mut result = [0.0f32; 3];
            for (output, input) in result.iter_mut().zip(values) {
                *output = input.as_f64().ok_or_else(error)? as f32;
                if !output.is_finite() {
                    return Err(error());
                }
            }
            Ok(result)
        };
        let min_pixels = pixel_budget("shortest_edge")?;
        let max_pixels = pixel_budget("longest_edge")?;
        let mean = channel_values("image_mean")?;
        let stddev = channel_values("image_std")?;
        if min_pixels > max_pixels || stddev.iter().any(|value| *value <= 0.0) {
            return Err("Invalid Qwen vision normalization or pixel range".into());
        }
        Ok(Self {
            min_pixels,
            max_pixels,
            mean,
            stddev,
            rescale_factor: 1.0 / 255.0,
            max_image_tokens: 1280,
            max_wh_ratio: None,
        })
    }

    fn load_bailing(model_dir: &Path) -> Result<Self, String> {
        let config = read_json(&model_dir.join("preprocessor_config.json"))?;
        for (field, supported) in [
            ("patch_size", 16),
            ("temporal_patch_size", 2),
            ("merge_size", MERGE_SIZE as u64),
        ] {
            if !config[field].is_null() && config[field].as_u64() != Some(supported) {
                return Err(format!("Bailing vision requires {field} = {supported}"));
            }
        }
        let min_pixels = config["size"]["shortest_edge"]
            .as_u64()
            .or_else(|| config["min_pixels"].as_u64())
            .unwrap_or(3136);
        let max_pixels = config["size"]["longest_edge"]
            .as_u64()
            .or_else(|| config["max_pixels"].as_u64())
            .unwrap_or(12_845_056);
        if !(1024..=16_777_216).contains(&min_pixels)
            || !(1024..=16_777_216).contains(&max_pixels)
            || min_pixels > max_pixels
        {
            return Err("Invalid Bailing vision pixel budget".into());
        }
        let channel_values = |field: &str, default: [f32; 3]| -> Result<[f32; 3], String> {
            if config[field].is_null() {
                return Ok(default);
            }
            let error = || format!("Bailing vision requires three finite values for {field}");
            let values = config[field].as_array().ok_or_else(error)?;
            if values.len() != 3 {
                return Err(error());
            }
            let mut result = [0.0f32; 3];
            for (output, input) in result.iter_mut().zip(values) {
                *output = input.as_f64().ok_or_else(error)? as f32;
                if !output.is_finite() {
                    return Err(error());
                }
            }
            Ok(result)
        };
        let mean = channel_values("image_mean", CLIP_MEAN)?;
        let stddev = channel_values("image_std", CLIP_STD)?;
        if stddev.iter().any(|value| *value <= 0.0) {
            return Err("Invalid Bailing vision normalization".into());
        }
        Ok(Self {
            min_pixels,
            max_pixels,
            mean,
            stddev,
            rescale_factor: 1.0 / 255.0,
            max_image_tokens: 1280,
            max_wh_ratio: None,
        })
    }

    fn load_inkling2(model_dir: &Path) -> Result<Self, String> {
        let mut mean = [0.5f32, 0.5, 0.5];
        let mut stddev = [0.5f32, 0.5, 0.5];
        let mut rescale_factor = 1.0f32 / 255.0;
        let path = model_dir.join("processor_config.json");
        if path.exists() {
            let root = read_json(&path)?;
            let cfg = if root["image_processor"].is_object() {
                &root["image_processor"]
            } else {
                &root
            };
            if !cfg["size"].is_null() {
                if cfg["size"]["height"].as_u64() != Some(40)
                    || cfg["size"]["width"].as_u64() != Some(40)
                {
                    return Err("Inkling-2 vision requires processor size {height: 40, width: 40}".into());
                }
            }
            let parse_channel = |field: &str, default: [f32; 3]| -> Result<[f32; 3], String> {
                if cfg[field].is_null() {
                    return Ok(default);
                }
                let error = || format!("Inkling-2 vision requires three finite values for {field}");
                let values = cfg[field].as_array().ok_or_else(error)?;
                if values.len() != 3 {
                    return Err(error());
                }
                let mut result = [0.0f32; 3];
                for (output, input) in result.iter_mut().zip(values) {
                    *output = input.as_f64().ok_or_else(error)? as f32;
                    if !output.is_finite() {
                        return Err(error());
                    }
                }
                Ok(result)
            };
            mean = parse_channel("image_mean", mean)?;
            stddev = parse_channel("image_std", stddev)?;
            if stddev.iter().any(|v| *v <= 0.0) {
                return Err("Invalid Inkling-2 vision image_std".into());
            }
            if !cfg["rescale_factor"].is_null() {
                rescale_factor = cfg["rescale_factor"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or("Invalid Inkling-2 vision rescale_factor")? as f32;
            }
        }
        Ok(Self {
            min_pixels: 40 * 40,
            max_pixels: 1280 * 40 * 40,
            mean,
            stddev,
            rescale_factor,
            max_image_tokens: 1280,
            max_wh_ratio: None,
        })
    }

    fn load_deepseek41(model_dir: &Path, config: &Value) -> Result<Self, String> {
        let mut mean = [0.5f32, 0.5, 0.5];
        let mut stddev = [0.5f32, 0.5, 0.5];
        let mut rescale_factor = 1.0f32 / 255.0;
        let mut min_pixels = config["vision_config"]["min_pixels"]
            .as_u64()
            .unwrap_or(295_936);
        let mut max_image_tokens = config["vision_config"]["max_image_tokens"]
            .as_u64()
            .unwrap_or(1024) as usize;
        let parse_wh_ratio = |v: &Value| -> Result<Option<f64>, String> {
            if v.is_null() {
                return Ok(None);
            }
            let r = v
                .as_f64()
                .filter(|r| r.is_finite() && *r > 0.0)
                .ok_or("Invalid DeepSeek-V4.1 vision max_wh_ratio")?;
            Ok(Some(r))
        };
        let mut max_wh_ratio = parse_wh_ratio(&config["vision_config"]["max_wh_ratio"])?;
        for candidate in ["processor_config.json", "preprocessor_config.json"] {
            let path = model_dir.join(candidate);
            if !path.exists() {
                continue;
            }
            let root = read_json(&path)?;
            let cfg = if root["image_processor"].is_object() {
                &root["image_processor"]
            } else {
                &root
            };
            if let Some(v) = cfg["min_pixels"].as_u64() {
                min_pixels = v;
            }
            if let Some(v) = cfg["max_image_tokens"].as_u64() {
                max_image_tokens = v as usize;
            }
            if cfg.get("max_wh_ratio").is_some() {
                max_wh_ratio = parse_wh_ratio(&cfg["max_wh_ratio"])?;
            }
            let parse_channel = |field: &str, default: [f32; 3]| -> Result<[f32; 3], String> {
                if cfg[field].is_null() {
                    return Ok(default);
                }
                let error = || format!("DeepSeek-V4.1 vision requires three finite values for {field}");
                let values = cfg[field].as_array().ok_or_else(error)?;
                if values.len() != 3 {
                    return Err(error());
                }
                let mut result = [0.0f32; 3];
                for (output, input) in result.iter_mut().zip(values) {
                    *output = input.as_f64().ok_or_else(error)? as f32;
                    if !output.is_finite() {
                        return Err(error());
                    }
                }
                Ok(result)
            };
            mean = parse_channel("image_mean", mean)?;
            stddev = parse_channel("image_std", stddev)?;
            if !cfg["rescale_factor"].is_null() {
                rescale_factor = cfg["rescale_factor"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or("Invalid DeepSeek-V4.1 vision rescale_factor")? as f32;
            }
            break;
        }
        if stddev.iter().any(|v| *v <= 0.0) || max_image_tokens < 4 {
            return Err("Invalid DeepSeek-V4.1 vision processor parameters".into());
        }
        Ok(Self {
            min_pixels,
            max_pixels: (max_image_tokens as u64).saturating_mul(14 * 14 * 9),
            mean,
            stddev,
            rescale_factor,
            max_image_tokens,
            max_wh_ratio,
        })
    }
}

fn validate_shard_relpath(raw: &str) -> Result<PathBuf, String> {
    let path = Path::new(raw);
    if !matches!(
        path.components().collect::<Vec<_>>().as_slice(),
        [Component::Normal(_)]
    ) || path.extension().and_then(|ext| ext.to_str()) != Some("safetensors")
    {
        return Err(format!("Invalid vision shard path: {raw}"));
    }
    Ok(path.to_path_buf())
}

fn scan_safetensors_dir(model_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut shards = BTreeSet::new();
    let entries = std::fs::read_dir(model_dir)
        .map_err(|error| format!("Read directory {}: {error}", model_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|error| format!("Read entry in {}: {error}", model_dir.display()))?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            shards.insert(path);
        }
    }
    if shards.is_empty() {
        return Err(format!("No safetensors shards found in {}", model_dir.display()));
    }
    Ok(shards.into_iter().collect())
}

fn collect_indexed_shards(
    model_dir: &Path,
    weights: &serde_json::Map<String, Value>,
    prefixes: &[&str],
) -> Result<Option<(String, Vec<PathBuf>)>, String> {
    for &prefix in prefixes {
        let mut shards = BTreeSet::new();
        for (key, value) in weights {
            if key.starts_with(prefix) {
                let raw = value
                    .as_str()
                    .ok_or_else(|| format!("Invalid vision shard path for {key}"))?;
                let rel = validate_shard_relpath(raw)?;
                shards.insert(model_dir.join(rel));
            }
        }
        if !shards.is_empty() {
            return Ok(Some((prefix.to_string(), shards.into_iter().collect())));
        }
    }
    Ok(None)
}

fn collect_union_indexed_shards(
    model_dir: &Path,
    weights: &serde_json::Map<String, Value>,
    prefixes: &[&str],
) -> Result<Option<Vec<PathBuf>>, String> {
    let mut shards = BTreeSet::new();
    for &prefix in prefixes {
        let mut matched = false;
        for (key, value) in weights {
            if key.starts_with(prefix) {
                let raw = value
                    .as_str()
                    .ok_or_else(|| format!("Invalid vision shard path for {key}"))?;
                let rel = validate_shard_relpath(raw)?;
                shards.insert(model_dir.join(rel));
                matched = true;
            }
        }
        if !matched {
            return Ok(None);
        }
    }
    Ok(Some(shards.into_iter().collect()))
}

fn read_token_id(config: &Value, key: &str, default: u32) -> u32 {
    config[key]
        .as_u64()
        .or_else(|| config["text_config"][key].as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(default)
}

#[derive(Clone, Debug)]
struct Inkling2VisionParams {
    num_hidden_layers: u32,
    layer_norm_eps: f32,
    rope_theta: f32,
    projector_bias: bool,
}

#[derive(Clone, Debug)]
struct DeepSeek41VisionParams {
    num_hidden_layers: u32,
}

/// Pure-data, thread-safe specification of a checkpoint's vision tower.
/// Can be cloned and shared across HTTP threads without holding any GPU handle.
#[derive(Clone, Debug)]
pub struct VisionSpec {
    flavor: VisionFlavor,
    processor: Processor,
    output_width: usize,
    weight_prefix: String,
    shards: Vec<PathBuf>,
    shard_identities: Option<Result<Vec<FileIdentity>, String>>,
    control_tokens: VisionControlTokens,
    inkling2: Option<Inkling2VisionParams>,
    deepseek41: Option<DeepSeek41VisionParams>,
}

impl VisionSpec {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let config = read_json(&model_dir.join("config.json"))?;
        let index_path = model_dir.join("model.safetensors.index.json");
        let index_weights = if index_path.is_file() {
            let index = read_json(&index_path)?;
            Some(
                index["weight_map"]
                    .as_object()
                    .ok_or("Checkpoint index has no weight_map")?
                    .clone(),
            )
        } else {
            None
        };

        if config["model_type"] == "glm5_next" {
            let v = &config["vision_config"];
            let geometry = [
                ("depth", 24),
                ("hidden_size", 1024),
                ("num_heads", 16),
                ("out_hidden_size", 4096),
                ("patch_size", 14),
                ("spatial_merge_size", 2),
                ("temporal_patch_size", 2),
                ("intermediate_size", 4096),
                ("projection_intermediate_size", 10240),
            ];
            if v["model_type"] != "glm5_next_vision"
                || geometry.iter().any(|(k, n)| v[*k].as_u64() != Some(*n))
            {
                return Err("Unsupported GLM vision checkpoint geometry".into());
            }
            let processor = Processor::load_glm(model_dir)?;
            let (weight_prefix, shards) = if let Some(ref weights) = index_weights {
                collect_indexed_shards(model_dir, weights, &["model.visual."])?
                    .ok_or("Checkpoint has no GLM vision tensors")?
            } else {
                ("model.visual.".to_string(), scan_safetensors_dir(model_dir)?)
            };
            return Ok(Self {
                flavor: VisionFlavor::Glm,
                processor,
                output_width: 4096,
                weight_prefix,
                shards,
                shard_identities: None,
                control_tokens: VisionFlavor::Glm.default_control_tokens(),
                inkling2: None,
                deepseek41: None,
            });
        }

        let vision_cfg = &config["vision_config"];
        let model_type = config["model_type"]
            .as_str()
            .ok_or("Unsupported vision checkpoint architecture")?;
        if matches!(
            model_type,
            "bailing_moe_v3_vl" | "bailing_hybrid" | "bailing_moe_v3" | "bailing_moe"
        ) {
            if vision_cfg["model_type"].as_str() != Some("qwen3_moe_vit")
                || vision_cfg["disable_merger_proj"].as_bool() != Some(true)
            {
                return Err(format!(
                    "Unsupported Bailing vision checkpoint geometry for {model_type}"
                ));
            }
            for (field, expected) in [
                ("depth", 27u64),
                ("hidden_size", 1152u64),
                ("intermediate_size", 4304u64),
                ("num_heads", 16u64),
                ("patch_size", 16u64),
                ("temporal_patch_size", 2u64),
                ("spatial_merge_size", MERGE_SIZE as u64),
                ("out_hidden_size", 4608u64),
            ] {
                if !vision_cfg[field].is_null() && vision_cfg[field].as_u64() != Some(expected) {
                    return Err(format!("Unsupported Bailing vision geometry for {field}"));
                }
            }
            let out_hidden = config["text_config"]["hidden_size"]
                .as_u64()
                .or_else(|| config["hidden_size"].as_u64())
                .filter(|&w| w > 0 && w % 2 == 0 && w <= u32::MAX as u64)
                .ok_or("Unsupported or missing Bailing text hidden_size")?
                as usize;
            let processor = Processor::load_bailing(model_dir)?;
            let shards = if let Some(ref weights) = index_weights {
                collect_union_indexed_shards(model_dir, weights, &["model.visual.", "linear_proj."])?
                    .ok_or("Checkpoint index is missing Bailing model.visual or linear_proj tensors")?
            } else {
                scan_safetensors_dir(model_dir)?
            };
            let d = BAILING_VISION_CONTROL_IDS;
            let control_tokens = VisionControlTokens {
                vision_start: read_token_id(&config, "vision_start_token_id", d.vision_start),
                vision_end: read_token_id(&config, "vision_end_token_id", d.vision_end),
                image_pad: read_token_id(&config, "image_token_id", d.image_pad),
                video_start: read_token_id(&config, "video_start_token_id", d.video_start),
                video_end: read_token_id(&config, "video_end_token_id", d.video_end),
                video_pad: read_token_id(&config, "video_token_id", d.video_pad),
            };
            let distinct = BTreeSet::from([
                control_tokens.vision_start,
                control_tokens.vision_end,
                control_tokens.image_pad,
                control_tokens.video_start,
                control_tokens.video_end,
                control_tokens.video_pad,
            ]);
            if distinct.len() != 6 {
                return Err("Bailing vision control token IDs must be pairwise distinct".into());
            }
            return Ok(Self {
                flavor: VisionFlavor::Bailing,
                processor,
                output_width: out_hidden,
                weight_prefix: "model.visual.".to_string(),
                shards,
                shard_identities: None,
                control_tokens,
                inkling2: None,
                deepseek41: None,
            });
        }
        if matches!(model_type, "inkling2" | "inkling2_loop") {
            if vision_cfg["model_type"].as_str() != Some("inkling2_vision") {
                return Err("Unsupported Inkling-2 vision checkpoint geometry".into());
            }
            for (field, expected) in [
                ("hidden_size", 1024u64),
                ("intermediate_size", 4096u64),
                ("num_attention_heads", 16u64),
                ("native_patch_size", 20u64),
                ("patch_size", 20u64),
                ("adapter_merge_size", MERGE_SIZE as u64),
                ("merge_size", MERGE_SIZE as u64),
                ("posemb_grid_size", 32u64),
                ("projection_hidden_dim", 4096u64),
            ] {
                if !vision_cfg[field].is_null() && vision_cfg[field].as_u64() != Some(expected) {
                    return Err(format!("Unsupported Inkling-2 vision geometry for {field}"));
                }
            }
            if !vision_cfg["mlp_ratio"].is_null() {
                let ratio = vision_cfg["mlp_ratio"]
                    .as_f64()
                    .ok_or("Unsupported Inkling-2 vision geometry for mlp_ratio")?;
                if (ratio - 4.0).abs() > 1e-6 {
                    return Err("Unsupported Inkling-2 vision geometry for mlp_ratio".into());
                }
            }
            let num_hidden_layers = vision_cfg["num_hidden_layers"]
                .as_u64()
                .unwrap_or(23);
            if num_hidden_layers == 0 || num_hidden_layers > 64 {
                return Err("Unsupported Inkling-2 vision layer count".into());
            }
            let layer_norm_eps = vision_cfg["layer_norm_eps"].as_f64().unwrap_or(1e-5) as f32;
            let rope_theta = vision_cfg["rope_theta"].as_f64().unwrap_or(10000.0) as f32;
            if !(layer_norm_eps > 0.0)
                || !layer_norm_eps.is_finite()
                || !(rope_theta > 0.0)
                || !rope_theta.is_finite()
            {
                return Err("Invalid Inkling-2 vision norm eps or RoPE theta".into());
            }
            let projector_bias = vision_cfg["projector_bias"].as_bool().unwrap_or(false);
            let vis_text_hidden = vision_cfg["text_hidden_size"].as_u64();
            let text_cfg_hidden = config["text_config"]["hidden_size"].as_u64();
            if let (Some(a), Some(b)) = (vis_text_hidden, text_cfg_hidden)
                && a != b
            {
                return Err(format!(
                    "Inkling-2 vision text_hidden_size ({a}) disagrees with text_config.hidden_size ({b})"
                ));
            }
            let out_hidden = vis_text_hidden
                .or(text_cfg_hidden)
                .or_else(|| vision_cfg["projector_output_size"].as_u64())
                .or_else(|| config["hidden_size"].as_u64())
                .unwrap_or(2304);
            if out_hidden == 0 || out_hidden % 2 != 0 || out_hidden > u32::MAX as u64 {
                return Err("Unsupported Inkling-2 vision output width".into());
            }
            let processor = Processor::load_inkling2(model_dir)?;
            let shards = if let Some(ref weights) = index_weights {
                collect_indexed_shards(model_dir, weights, &["model.visual."])?
                    .ok_or("Checkpoint index has no Inkling-2 vision tensors")?
                    .1
            } else {
                scan_safetensors_dir(model_dir)?
            };
            let image_pad = read_token_id(&config, "image_token_id", 200054);
            let control_tokens = VisionControlTokens {
                image_pad,
                video_pad: image_pad,
                ..VisionFlavor::Inkling2.default_control_tokens()
            };
            return Ok(Self {
                flavor: VisionFlavor::Inkling2,
                processor,
                output_width: out_hidden as usize,
                weight_prefix: "model.visual.".to_string(),
                shards,
                shard_identities: None,
                control_tokens,
                inkling2: Some(Inkling2VisionParams {
                    num_hidden_layers: num_hidden_layers as u32,
                    layer_norm_eps,
                    rope_theta,
                    projector_bias,
                }),
                deepseek41: None,
            });
        }
        if model_type == "deepseek_v41" {
            if vision_cfg["model_type"].as_str() != Some("deepseek_v41_vision") {
                return Err("Unsupported DeepSeek-V4.1 vision checkpoint geometry".into());
            }
            for (field, expected) in [
                ("hidden_size", 1024u64),
                ("num_attention_heads", 16u64),
                ("intermediate_size", 2816u64),
                ("patch_size", 14u64),
                ("downsample_ratio", 3u64),
            ] {
                if !vision_cfg[field].is_null() && vision_cfg[field].as_u64() != Some(expected) {
                    return Err(format!("Unsupported DeepSeek-V4.1 vision geometry for {field}"));
                }
            }
            if !vision_cfg["rope_theta"].is_null() {
                let theta = vision_cfg["rope_theta"]
                    .as_f64()
                    .ok_or("Unsupported DeepSeek-V4.1 vision geometry for rope_theta")?;
                if (theta - 10000.0).abs() > 1e-6 {
                    return Err("Unsupported DeepSeek-V4.1 vision geometry for rope_theta".into());
                }
            }
            let num_hidden_layers = vision_cfg["num_hidden_layers"]
                .as_u64()
                .unwrap_or(32);
            if num_hidden_layers == 0 || num_hidden_layers > 64 {
                return Err("Unsupported DeepSeek-V4.1 vision layer count".into());
            }
            let out_hidden = config["text_config"]["hidden_size"]
                .as_u64()
                .or_else(|| config["hidden_size"].as_u64())
                .or_else(|| vision_cfg["aligner_output_size"].as_u64())
                .unwrap_or(5120);
            if out_hidden == 0 || out_hidden % 2 != 0 || out_hidden > u32::MAX as u64 {
                return Err("Unsupported DeepSeek-V4.1 vision output width".into());
            }
            let processor = Processor::load_deepseek41(model_dir, &config)?;
            let shards = if let Some(ref weights) = index_weights {
                collect_union_indexed_shards(
                    model_dir,
                    weights,
                    &["vision.", "aligner.", "image_start", "image_newline", "image_end"],
                )?
                .ok_or("Checkpoint index has no DeepSeek-V4.1 vision tensors")?
            } else {
                scan_safetensors_dir(model_dir)?
            };
            let image_pad = read_token_id(&config, "image_token_id", 129264);
            let control_tokens = VisionControlTokens {
                image_pad,
                video_pad: image_pad,
                ..VisionFlavor::DeepSeek41.default_control_tokens()
            };
            return Ok(Self {
                flavor: VisionFlavor::DeepSeek41,
                processor,
                output_width: out_hidden as usize,
                weight_prefix: "vision.".to_string(),
                shards,
                shard_identities: None,
                control_tokens,
                inkling2: None,
                deepseek41: Some(DeepSeek41VisionParams {
                    num_hidden_layers: num_hidden_layers as u32,
                }),
            });
        }
        if let Some(vis_type) = vision_cfg["model_type"].as_str()
            && matches!(vis_type, "inkling2_vision" | "deepseek_v41_vision")
        {
            return Err(format!("Unsupported vision tower type: {vis_type}"));
        }
        for (field, expected) in [
            ("depth", 27u64),
            ("hidden_size", 1152u64),
            ("intermediate_size", 4304u64),
            ("num_heads", 16u64),
            ("patch_size", 16u64),
            ("temporal_patch_size", 2u64),
            ("spatial_merge_size", MERGE_SIZE as u64),
        ] {
            if !vision_cfg[field].is_null() && vision_cfg[field].as_u64() != Some(expected) {
                return Err(format!("Unsupported Qwen vision geometry for {field}"));
            }
        }
        let out_hidden = vision_cfg["out_hidden_size"]
            .as_u64()
            .filter(|&w| w > 0 && w % 2 == 0 && w <= u32::MAX as u64)
            .ok_or("Unsupported or missing vision output width")? as usize;
        let expected_known = match model_type {
            "qwen4_exp" => Some(2560),
            "qwen4_moe" => Some(2048),
            "qwen3_5" => Some(5120),
            _ => None,
        };
        if let Some(expected) = expected_known
            && out_hidden != expected
        {
            return Err("Unsupported vision output width".into());
        }
        let processor = Processor::load(model_dir)?;
        let (weight_prefix, shards) = if let Some(ref weights) = index_weights {
            collect_indexed_shards(model_dir, weights, &["vision_tower.", "model.visual."])?
                .ok_or("Checkpoint index has no Qwen vision tower")?
        } else {
            (String::new(), scan_safetensors_dir(model_dir)?)
        };

        Ok(Self {
            flavor: VisionFlavor::Qwen,
            processor,
            output_width: out_hidden,
            weight_prefix,
            shards,
            shard_identities: None,
            control_tokens: VisionFlavor::Qwen.default_control_tokens(),
            inkling2: None,
            deepseek41: None,
        })
    }

    pub fn pin_shard_identities(mut self) -> Self {
        self.shard_identities = Some(self.shards.iter().map(|path| {
            File::open(path).and_then(|file| FileIdentity::of(&file))
                .map_err(|error| format!("Vision shard {}: {error}", path.display()))
        }).collect());
        self
    }

    fn open_verified_shards(&self) -> Result<Option<Vec<File>>, String> {
        let Some(identities) = self.shard_identities.as_ref() else { return Ok(None); };
        let identities = identities.as_ref().map_err(Clone::clone)?;
        self.shards.iter().zip(identities).map(|(path, &expected)| {
            let file = File::open(path).map_err(|error| format!("Vision shard {}: {error}", path.display()))?;
            if FileIdentity::of(&file).map_err(|error| error.to_string())? != expected {
                return Err(format!("Vision shard {} changed after checkpoint inspection", path.display()));
            }
            Ok(file)
        }).collect::<Result<Vec<_>, _>>().map(Some)
    }

    /// Sum the payload of the Qwen tower selected by the native shard loader.
    pub fn qwen_weight_bytes(&self) -> Result<u64, String> {
        let files = self.open_verified_shards()?;
        let mut tower = std::collections::BTreeMap::new();
        let mut visual = std::collections::BTreeMap::new();
        let mut projector = std::collections::BTreeMap::new();
        for (idx, path) in self.shards.iter().enumerate() {
            let header = match &files {
                Some(files) => crate::moss_lora::SafetensorsHeader::read_from_fd(&files[idx], path),
                None => crate::moss_lora::SafetensorsHeader::read(path),
            }.map_err(|error| error.to_string())?;
            for (name, tensor) in header.tensors {
                let target = if name.starts_with("linear_proj.") {
                    &mut projector
                } else if name.starts_with("vision_tower.") && self.weight_prefix != "model.visual." {
                    &mut tower
                } else if name.starts_with("model.visual.") && self.weight_prefix != "vision_tower." {
                    &mut visual
                } else {
                    continue;
                };
                target.entry(name).or_insert(tensor.file_offset_end - tensor.file_offset_start);
            }
        }
        let weights = if tower.is_empty() { visual } else { tower };
        Ok(weights.values().chain(projector.values()).fold(0u64, |sum, bytes| sum.saturating_add(*bytes)))
    }

    pub fn flavor(&self) -> VisionFlavor {
        self.flavor
    }

    pub fn supports_video(&self) -> bool {
        matches!(self.flavor, VisionFlavor::Qwen | VisionFlavor::Bailing)
    }

    /// Estimated transient ViT activation scratch bytes for encoding `rows` merged visual tokens
    /// across `grid_t` temporal slices.
    pub fn transient_vit_scratch_bytes(&self, rows: usize, grid_t: usize) -> u64 {
        match self.flavor {
            VisionFlavor::Inkling2 => {
                // Inkling2Vision uses fused mx::fast::scaled_dot_product_attention (linear scratch).
                let n_vit = (rows as u64).saturating_mul(4).saturating_add(1);
                n_vit.saturating_mul(1024).saturating_mul(32)
            }
            VisionFlavor::DeepSeek41 => {
                // DeepSeekV41Vision uses fused mx::fast::scaled_dot_product_attention (linear scratch).
                (rows as u64)
                    .saturating_mul(9)
                    .saturating_mul(1024)
                    .saturating_mul(32)
                    .max(64 << 20)
            }
            _ => {
                let gt = (grid_t.max(1)) as u64;
                let spatial = (rows as u64 / gt).saturating_mul(4);
                if spatial == 0 {
                    return 0;
                }
                // Block-diagonal attention per temporal slice: 16 heads * grid_t * spatial^2 * 4 bytes,
                // plus MLP/projection activations: grid_t * spatial * 1152 * 16 bytes.
                let attn = gt
                    .saturating_mul(spatial)
                    .saturating_mul(spatial)
                    .saturating_mul(16 * 4);
                let act = gt.saturating_mul(spatial).saturating_mul(1152 * 16);
                attn.saturating_add(act)
            }
        }
    }

    pub fn output_width(&self) -> usize {
        self.output_width
    }

    pub fn patch_size(&self) -> usize {
        self.flavor.patch_size()
    }

    pub fn merge_size(&self) -> usize {
        MERGE_SIZE
    }

    pub fn weight_prefix(&self) -> &str {
        &self.weight_prefix
    }

    /// Model-specific visual placeholder token IDs (`[image_pad, video_pad]`).
    pub fn vision_pad_tokens(&self) -> [u32; 2] {
        [self.control_tokens.image_pad, self.control_tokens.video_pad]
    }

    /// Model-specific vision control token IDs.
    pub fn vision_control_tokens(&self) -> VisionControlTokens {
        self.control_tokens
    }

    pub fn shards(&self) -> &[PathBuf] {
        &self.shards
    }

    /// Computes target `(width, height)` after smart resize / alignment without GPU state.
    pub fn smart_resize(&self, width: usize, height: usize) -> Result<(usize, usize), String> {
        let (w, h, _) = preprocess::target_dimensions(self.flavor, &self.processor, width, height)?;
        Ok((w, h))
    }

    /// Computes unmerged patch grid `[grid_h, grid_w]` for an image of size `(width, height)`.
    pub fn image_grid(&self, width: usize, height: usize) -> Result<[usize; 2], String> {
        let (w, h, patch) =
            preprocess::target_dimensions(self.flavor, &self.processor, width, height)?;
        Ok([h / patch, w / patch])
    }

    /// Computes the number of merged visual tokens an image of size `(width, height)` expands to.
    pub fn image_tokens(&self, width: usize, height: usize) -> Result<usize, String> {
        let [grid_h, grid_w] = self.image_grid(width, height)?;
        if self.flavor == VisionFlavor::DeepSeek41 {
            return Ok(preprocess::deepseek41_tokens(grid_h, grid_w));
        }
        Ok((grid_h / MERGE_SIZE) * (grid_w / MERGE_SIZE))
    }

    /// Preprocesses an already-decoded RGB buffer into normalized patches ready for encoding.
    pub fn preprocess_rgb(
        &self,
        width: usize,
        height: usize,
        pixels: &[u8],
    ) -> Result<PreparedImage, String> {
        preprocess::prepare(self.flavor, &self.processor, width, height, pixels)
    }

    /// Decodes in-memory JPEG/PNG/WebP bytes (with magic-byte, pixel-cap, and EXIF orientation
    /// handling) and preprocesses them into normalized patches on CPU.
    pub fn preprocess_bytes(&self, bytes: &[u8], max_pixels: u32) -> Result<PreparedImage, String> {
        let decoded = if self.flavor == VisionFlavor::Inkling2 {
            DecodedImage::read_bytes_checkerboard(bytes, max_pixels)?
        } else {
            DecodedImage::read_bytes(bytes, max_pixels)?
        };
        preprocess::prepare(
            self.flavor,
            &self.processor,
            decoded.view.width as usize,
            decoded.view.height as usize,
            decoded.pixels(),
        )
    }

    /// Decodes a base64-encoded inline image `data:` URL and preprocesses it into normalized patches on CPU.
    pub fn preprocess_data_url(
        &self,
        data_url: &str,
        max_pixels: u32,
    ) -> Result<PreparedImage, String> {
        let bytes = decode_data_url(data_url)?;
        self.preprocess_bytes(&bytes, max_pixels)
    }

    /// Decodes and resizes in-memory image bytes on CPU, returning a compact resized RGB buffer
    /// and its SHA-256 digest (dropping the original encoded bytes immediately).
    pub fn prepare_input_bytes(
        &self,
        bytes: &[u8],
        max_pixels_decode: u32,
        max_image_tokens: Option<usize>,
    ) -> Result<DecodedImageInput, String> {
        let decoded = if self.flavor == VisionFlavor::Inkling2 {
            DecodedImage::read_bytes_checkerboard(bytes, max_pixels_decode)?
        } else {
            DecodedImage::read_bytes(bytes, max_pixels_decode)?
        };
        let (width, height, patch_size, rgb) = preprocess::resize_for_model(
            self.flavor,
            &self.processor,
            decoded.view.width as usize,
            decoded.view.height as usize,
            decoded.pixels(),
            max_image_tokens,
        )?;
        let (grid_h, grid_w, rows) = if self.flavor == VisionFlavor::Inkling2 {
            let cell = patch_size * MERGE_SIZE;
            let cell_rows = height.div_ceil(cell);
            let cell_cols = width.div_ceil(cell);
            (cell_rows * MERGE_SIZE, cell_cols * MERGE_SIZE, cell_rows * cell_cols)
        } else if self.flavor == VisionFlavor::DeepSeek41 {
            let gh = height / patch_size;
            let gw = width / patch_size;
            (gh, gw, preprocess::deepseek41_tokens(gh, gw))
        } else {
            let gh = height / patch_size;
            let gw = width / patch_size;
            (gh, gw, (gh / MERGE_SIZE) * (gw / MERGE_SIZE))
        };
        let grid_thw = [1, grid_h, grid_w];
        let mut hasher = Sha256::new();
        hasher.update(match self.flavor {
            VisionFlavor::Qwen => b"qwen-rgb-v1",
            VisionFlavor::Glm => b"glm-rgb-v1",
            VisionFlavor::Bailing => b"bailing-rgb-v1",
            VisionFlavor::Inkling2 => b"inkling2-rgb-v1",
            VisionFlavor::DeepSeek41 => b"deepseek41-rgb-v1",
        });
        for dim in grid_thw {
            hasher.update(&(dim as u64).to_le_bytes());
        }
        hasher.update(&rgb);
        Ok(DecodedImageInput {
            width,
            height,
            rgb: Arc::from(rgb),
            sha256: hasher.finalize(),
            grid_thw,
            rows,
            is_video: false,
        })
    }

    /// Decodes an ordered sequence of in-memory image frames into one uniform-size RGB video buffer
    /// packed along temporal pairs (`temporal_patch_size = 2`, odd frame duplicates the last frame).
    /// All subsequent frames must match the first frame's decoded pixel dimensions.
    pub fn prepare_video_frames_bytes(
        &self,
        frame_bytes: &[&[u8]],
        max_pixels_decode: u32,
        max_tokens_per_pair: usize,
        max_video_tokens: usize,
    ) -> Result<DecodedImageInput, String> {
        self.prepare_video_frames_iter(
            frame_bytes.len(),
            frame_bytes.iter().map(|b| Ok(*b)),
            max_pixels_decode,
            max_tokens_per_pair,
            max_video_tokens,
        )
    }

    /// Streams and decodes video frames one at a time, dropping each raw frame buffer before
    /// decoding the next to bound peak host memory.
    pub fn prepare_video_frames_stream<B, I>(
        &self,
        frame_count: usize,
        frames: I,
        max_pixels_decode: u32,
        max_tokens_per_pair: usize,
        max_video_tokens: usize,
    ) -> Result<DecodedImageInput, String>
    where
        B: AsRef<[u8]>,
        I: IntoIterator<Item = Result<B, String>>,
    {
        self.prepare_video_frames_iter(
            frame_count,
            frames,
            max_pixels_decode,
            max_tokens_per_pair,
            max_video_tokens,
        )
    }

    fn prepare_video_frames_iter<B, I>(
        &self,
        frame_count: usize,
        frames: I,
        max_pixels_decode: u32,
        max_tokens_per_pair: usize,
        max_video_tokens: usize,
    ) -> Result<DecodedImageInput, String>
    where
        B: AsRef<[u8]>,
        I: IntoIterator<Item = Result<B, String>>,
    {
        if frame_count == 0 {
            return Err("Video input requires at least one frame".into());
        }
        if !matches!(self.flavor, VisionFlavor::Qwen | VisionFlavor::Bailing) {
            return Err("Video inputs are only supported on Qwen and Bailing vision checkpoints".into());
        }
        let mut iter = frames.into_iter();
        let first_bytes = iter
            .next()
            .ok_or_else(|| "Video input requires at least one frame".to_owned())??;
        let first = DecodedImage::read_bytes(first_bytes.as_ref(), max_pixels_decode)?;
        let (orig_w, orig_h) = (first.view.width, first.view.height);
        let (width, height, patch_size, first_rgb) = preprocess::resize_for_model(
            self.flavor,
            &self.processor,
            orig_w as usize,
            orig_h as usize,
            first.pixels(),
            Some(max_tokens_per_pair),
        )?;
        drop(first);
        drop(first_bytes);
        let grid_t = frame_count.div_ceil(2);
        let grid_h = height / patch_size;
        let grid_w = width / patch_size;
        let pair_rows = (grid_h / MERGE_SIZE) * (grid_w / MERGE_SIZE);
        let rows = grid_t
            .checked_mul(pair_rows)
            .ok_or_else(|| "Video visual token count overflow".to_owned())?;
        if rows > max_video_tokens {
            return Err(format!(
                "Video exceeds per-video visual token limit ({rows} > {max_video_tokens})"
            ));
        }
        let frame_len = first_rgb.len();
        let mut all_rgb = Vec::with_capacity(frame_len.saturating_mul(frame_count));
        all_rgb.extend_from_slice(&first_rgb);
        let mut seen = 1usize;
        for next_frame in iter {
            let bytes = next_frame?;
            let decoded = DecodedImage::read_bytes(bytes.as_ref(), max_pixels_decode)?;
            if decoded.view.width != orig_w || decoded.view.height != orig_h {
                return Err(format!(
                    "All video frames must share the same pixel dimensions ({}x{} != {orig_w}x{orig_h})",
                    decoded.view.width, decoded.view.height
                ));
            }
            let resized = preprocess::resize_to_exact(
                decoded.view.width as usize,
                decoded.view.height as usize,
                decoded.pixels(),
                width,
                height,
            );
            all_rgb.extend_from_slice(&resized);
            seen += 1;
        }
        if seen != frame_count {
            return Err("Video frame count mismatch".into());
        }
        let grid_thw = [grid_t, grid_h, grid_w];
        let mut hasher = Sha256::new();
        hasher.update(match self.flavor {
            VisionFlavor::Bailing => b"bailing-video-rgb-v1",
            _ => b"qwen-video-rgb-v1",
        });
        hasher.update(&(frame_count as u64).to_le_bytes());
        for dim in grid_thw {
            hasher.update(&(dim as u64).to_le_bytes());
        }
        hasher.update(&all_rgb);
        Ok(DecodedImageInput {
            width,
            height,
            rgb: Arc::from(all_rgb),
            sha256: hasher.finalize(),
            grid_thw,
            rows,
            is_video: true,
        })
    }

    /// Packs an already-resized `DecodedImageInput` (single image or multi-frame video)
    /// into normalized float32 patches for encoding.
    pub fn preprocess_resized(&self, input: &DecodedImageInput) -> Result<PreparedImage, String> {
        let frame_bytes = input
            .width
            .checked_mul(input.height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| "Resized RGB frame size overflow".to_owned())?;
        if frame_bytes == 0 || !input.rgb.len().is_multiple_of(frame_bytes) {
            return Err("Resized RGB buffer length mismatch".into());
        }
        let frame_count = input.rgb.len() / frame_bytes;
        if frame_count == 0 {
            return Err("Resized RGB buffer is empty".into());
        }
        if !input.is_video && input.grid_thw[0] == 1 && frame_count == 1 {
            if self.flavor == VisionFlavor::Inkling2 {
                return Ok(preprocess::pack_inkling2(
                    input.width,
                    input.height,
                    &input.rgb,
                    &self.processor,
                ));
            }
            if self.flavor == VisionFlavor::DeepSeek41 {
                return Ok(preprocess::pack_deepseek41(
                    input.width,
                    input.height,
                    &input.rgb,
                    &self.processor,
                ));
            }
            return Ok(preprocess::pack_resized(
                input.width,
                input.height,
                &input.rgb,
                self.flavor.patch_size(),
                &self.processor,
            ));
        }
        if frame_count.div_ceil(2) != input.grid_thw[0] {
            return Err("Video frame count does not match grid_thw[0]".into());
        }
        let frames: Vec<&[u8]> = input.rgb.chunks_exact(frame_bytes).collect();
        preprocess::pack_video_frames(
            input.width,
            input.height,
            &frames,
            self.flavor.patch_size(),
            &self.processor,
        )
    }
}

/// The BF16 vision tower loaded onto the device from a checkpoint.
pub struct VisionEncoder {
    handle: Option<NonNull<c_void>>,
    spec: VisionSpec,
}

/// Backwards-compatible alias for CLI callers.
pub type Vision = VisionEncoder;

impl VisionEncoder {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let spec = VisionSpec::load(model_dir)?;
        Self::from_spec(&spec)
    }

    pub fn from_spec(spec: &VisionSpec) -> Result<Self, String> {
        let pinned = spec.open_verified_shards()?;
        let paths = if let Some(files) = &pinned {
            files.iter().map(|file| CString::new(format!("/dev/fd/{}", file.as_raw_fd())).unwrap()).collect()
        } else {
            spec.shards.iter().map(|path| c_path(path)).collect::<Result<Vec<_>, _>>()?
        };
        let pointers: Vec<_> = paths.iter().map(|path| path.as_ptr()).collect();
        let mut error = [0; ERROR_CAPACITY];
        let handle = match spec.flavor {
            VisionFlavor::Glm => unsafe {
                vf_glm_vision_load(
                    pointers.as_ptr(),
                    pointers.len(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            },
            VisionFlavor::Inkling2 => {
                let params = spec
                    .inkling2
                    .as_ref()
                    .ok_or("Missing Inkling-2 vision parameters")?;
                unsafe {
                    vf_inkling2_vision_load(
                        pointers.as_ptr(),
                        pointers.len(),
                        params.num_hidden_layers,
                        spec.output_width as u32,
                        params.layer_norm_eps,
                        params.rope_theta,
                        params.projector_bias,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                }
            }
            VisionFlavor::DeepSeek41 => {
                let params = spec
                    .deepseek41
                    .as_ref()
                    .ok_or("Missing DeepSeek-V4.1 vision parameters")?;
                unsafe {
                    vf_deepseek41_vision_load(
                        pointers.as_ptr(),
                        pointers.len(),
                        params.num_hidden_layers,
                        spec.output_width as u32,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                }
            }
            VisionFlavor::Qwen | VisionFlavor::Bailing => {
                let prefix_c = if spec.weight_prefix.is_empty() {
                    None
                } else {
                    Some(
                        CString::new(spec.weight_prefix.as_str())
                            .map_err(|_| "Vision prefix contains an embedded NUL byte")?,
                    )
                };
                unsafe {
                    vf_vision_load_shards(
                        pointers.as_ptr(),
                        pointers.len(),
                        prefix_c.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                        spec.output_width as u32,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                }
            }
        };
        let encoder = Self {
            handle: Some(NonNull::new(handle).ok_or_else(|| native_error(&error))?),
            spec: spec.clone(),
        };
        spec.open_verified_shards()?;
        Ok(encoder)
    }

    pub fn spec(&self) -> &VisionSpec {
        &self.spec
    }

    /// Exact resident weight bytes held by the native vision tower.
    pub fn weight_bytes(&self) -> u64 {
        unsafe { vf_vision_weight_bytes(self.handle.expect("live vision encoder").as_ptr()) }
    }

    pub fn encode_prepared(&self, prepared: &PreparedImage) -> Result<ImageEmbedding, String> {
        let [height, width] = prepared.grid;
        let grid_t = prepared.grid_t.max(1);
        let mut error = [0; ERROR_CAPACITY];
        let handle = if self.spec.flavor == VisionFlavor::Inkling2 {
            let cell_rows = (height / MERGE_SIZE) as u32;
            let cell_cols = (width / MERGE_SIZE) as u32;
            unsafe {
                vf_inkling2_vision_encode(
                    self.handle.expect("live vision encoder").as_ptr(),
                    prepared.patches.as_ptr(),
                    prepared.patches.len(),
                    cell_rows,
                    cell_cols,
                    error.as_mut_ptr(),
                    error.len(),
                )
            }
        } else if self.spec.flavor == VisionFlavor::DeepSeek41 {
            unsafe {
                vf_deepseek41_vision_encode(
                    self.handle.expect("live vision encoder").as_ptr(),
                    prepared.patches.as_ptr(),
                    prepared.patches.len(),
                    height as u32,
                    width as u32,
                    error.as_mut_ptr(),
                    error.len(),
                )
            }
        } else {
            unsafe {
                vf_vision_encode_coords_thw(
                    self.handle.expect("live vision encoder").as_ptr(),
                    prepared.patches.as_ptr(),
                    prepared.patches.len(),
                    prepared.y.as_ptr(),
                    prepared.x.as_ptr(),
                    prepared.y.len(),
                    grid_t as u32,
                    height as u32,
                    width as u32,
                    prepared.patch_size as u32,
                    error.as_mut_ptr(),
                    error.len(),
                )
            }
        };
        let handle = NonNull::new(handle).ok_or_else(|| native_error(&error))?;
        let rows = unsafe { vf_vision_embedding_rows(handle.as_ptr()) };
        Ok(ImageEmbedding {
            handle,
            grid_thw: [grid_t, height, width],
            rows,
            output_width: self.spec.output_width,
            flavor: self.spec.flavor,
        })
    }

    pub fn encode_bytes(&self, bytes: &[u8], max_pixels: u32) -> Result<ImageEmbedding, String> {
        let prepared = self.spec.preprocess_bytes(bytes, max_pixels)?;
        self.encode_prepared(&prepared)
    }

    pub fn encode(&self, image_path: &Path) -> Result<ImageEmbedding, String> {
        let path = c_path(image_path)?;
        let image_error = |error| format!("{}: {error}", image_path.display());
        let prepared = {
            let image = DecodedImage::read(&path).map_err(image_error)?;
            self.spec
                .preprocess_rgb(
                    image.view.width as usize,
                    image.view.height as usize,
                    image.pixels(),
                )
                .map_err(image_error)?
        };
        self.encode_prepared(&prepared).map_err(image_error)
    }
}

impl VisionEncoder {
    pub(crate) fn try_release(mut self) -> Result<(), Self> {
        if unsafe { vf_vision_try_free(self.handle.expect("live vision encoder").as_ptr()) } {
            self.handle = None;
            Ok(())
        } else {
            Err(self)
        }
    }
}

impl Drop for VisionEncoder {
    fn drop(&mut self) {
        if let Some(handle) = self.handle {
            unsafe { vf_vision_free(handle.as_ptr()) }
        }
    }
}

/// Projected rows in the order of the merged image patches.
pub struct ImageEmbedding {
    handle: NonNull<c_void>,
    grid_thw: [usize; 3],
    rows: usize,
    output_width: usize,
    flavor: Flavor,
}

impl ImageEmbedding {
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the temporal, height and width grid in unmerged patch units.
    pub fn grid_thw(&self) -> [usize; 3] {
        self.grid_thw
    }

    /// Projected hidden width per merged visual row.
    pub fn output_width(&self) -> usize {
        self.output_width
    }

    /// Estimated BF16 resident bytes held by this embedding on device.
    pub fn byte_size(&self) -> usize {
        self.rows().saturating_mul(self.output_width).saturating_mul(2)
    }

    /// Copies the projected rows into a row-major float32 buffer.
    pub fn to_vec(&self) -> Result<Vec<f32>, String> {
        let mut values = vec![0.0; self.rows() * self.output_width];
        let mut error = [0; ERROR_CAPACITY];
        let copied = unsafe {
            vf_vision_embedding_copy(
                self.handle.as_ptr(),
                values.as_mut_ptr(),
                values.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if copied {
            Ok(values)
        } else {
            Err(native_error(&error))
        }
    }

    pub(crate) fn as_raw(&self) -> *const c_void {
        self.handle.as_ptr()
    }
}

impl Drop for ImageEmbedding {
    fn drop(&mut self) {
        unsafe { vf_vision_embedding_free(self.handle.as_ptr()) }
    }
}

pub struct MultimodalPrompt<'a> {
    pub token_ids: Vec<u32>,
    pub spans: Vec<VisionSpan<'a>>,
}

/// Expands each template image marker and associates it with its projected rows.
/// The image pad IDs remain in the sequence for the text tower's n-gram embedding.
pub fn prepare_prompt<'a>(
    token_ids: &[u32],
    images: &'a [ImageEmbedding],
) -> Result<MultimodalPrompt<'a>, String> {
    let flavor = images.first().map_or(Flavor::Qwen, |image| image.flavor);
    if images.iter().any(|image| image.flavor != flavor) {
        return Err("Images must use the same vision model".into());
    }
    let (start, pad, end, video) = flavor.tokens();
    let mut token_ids_expanded = Vec::with_capacity(token_ids.len());
    let mut spans = Vec::with_capacity(images.len());
    let mut remaining = token_ids;
    while let Some((&token, tail)) = remaining.split_first() {
        match token {
            marker if marker == start && tail.starts_with(&[pad, end]) => {
                let embedding = images
                    .get(spans.len())
                    .ok_or("Prompt has more image markers than attached images")?;
                token_ids_expanded.push(start);
                spans.push(VisionSpan {
                    offset: token_ids_expanded.len(),
                    embedding,
                });
                token_ids_expanded.extend(std::iter::repeat_n(pad, embedding.rows()));
                token_ids_expanded.push(end);
                remaining = &tail[2..];
            }
            marker if [start, end, pad, video].contains(&marker) => {
                return Err("Expected a complete image marker from the chat template".into());
            }
            _ => {
                token_ids_expanded.push(token);
                remaining = tail;
            }
        }
    }
    if spans.len() != images.len() {
        return Err("Prompt has fewer image markers than attached images".into());
    }
    Ok(MultimodalPrompt {
        token_ids: token_ids_expanded,
        spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync_clone<T: Clone + Send + Sync>() {}

    #[test]
    fn qwen_separate_unindexed_vision_shard_is_counted_and_replacement_is_rejected() {
        let dir = std::env::temp_dir().join(format!("vf-vision-unindexed-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let root = dir.as_path();
        let config = serde_json::json!({
            "model_type": "qwen4_moe",
            "vision_config": {"depth": 27, "hidden_size": 1152, "intermediate_size": 4304,
                              "num_heads": 16, "out_hidden_size": 2048}
        });
        std::fs::write(root.join("config.json"), config.to_string()).unwrap();
        std::fs::write(root.join("preprocessor_config.json"), r#"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"size":{"shortest_edge":1024,"longest_edge":65536},"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#).unwrap();
        let write = |path: &Path, name: &str, count: usize| {
            let header = format!(r#"{{"{name}":{{"dtype":"BF16","shape":[{count}],"data_offsets":[0,{}]}}}}"#, count * 2);
            let mut data = (header.len() as u64).to_le_bytes().to_vec();
            data.extend(header.as_bytes());
            data.resize(data.len() + count * 2, 0);
            std::fs::write(path, data).unwrap();
        };
        write(&root.join("model.safetensors"), "model.embed_tokens.weight", 32);
        let shard = root.join("vision.safetensors");
        write(&shard, "model.visual.patch_embed.proj.weight", 8);
        let spec = VisionSpec::load(root).unwrap().pin_shard_identities();
        assert_eq!(spec.qwen_weight_bytes().unwrap(), 16);
        let replacement = root.join("replacement");
        write(&replacement, "model.visual.patch_embed.proj.weight", 8);
        std::fs::rename(replacement, shard).unwrap();
        let error = VisionEncoder::from_spec(&spec).err().expect("replacement must fail before native load");
        assert!(error.contains("changed after checkpoint inspection"), "{error}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn vision_spec_is_clone_send_sync_and_loads_generalized_checkpoints() {
        assert_send_sync_clone::<VisionSpec>();

        let dir = std::env::temp_dir().join(format!(
            "vf-vision-spec-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen_vl_custom","vision_config":{"depth":27,"hidden_size":1152,"intermediate_size":4304,"num_heads":16,"out_hidden_size":4608}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"size":{"shortest_edge":1024,"longest_edge":65536},"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.visual.patch_embed.proj.weight":"s1.safetensors","model.visual.merger.linear_fc2.weight":"s2.safetensors"}}"#,
        )
        .unwrap();

        let spec = VisionSpec::load(&dir).unwrap();
        assert_eq!(spec.flavor(), VisionFlavor::Qwen);
        assert_eq!(spec.output_width(), 4608);
        assert_eq!(spec.weight_prefix(), "model.visual.");
        assert_eq!(spec.shards().len(), 2);
        assert_eq!(spec.smart_resize(80, 112).unwrap(), (64, 128));
        assert_eq!(spec.image_grid(80, 112).unwrap(), [8, 4]);
        assert_eq!(spec.image_tokens(80, 112).unwrap(), 8);

        // Unsupported architectures and mismatched geometries are rejected.
        for bad_cfg in [
            r#"{"model_type":"bailing_moe","vision_config":{"out_hidden_size":4608}}"#,
            r#"{"model_type":"qwen_vl_custom","vision_config":{"model_type":"inkling2_vision","out_hidden_size":2048}}"#,
            r#"{"model_type":"qwen_vl_custom","vision_config":{"model_type":"deepseek_v41_vision","out_hidden_size":2048}}"#,
            r#"{"model_type":"qwen_vl_custom","vision_config":{"depth":24,"hidden_size":1152,"out_hidden_size":4608}}"#,
        ] {
            std::fs::write(dir.join("config.json"), bad_cfg).unwrap();
            assert!(VisionSpec::load(&dir).is_err(), "expected rejection for {bad_cfg}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn data_url_and_magic_validation_reject_invalid_inputs() {
        // Minimal valid 1x1 red RGB PNG.
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let url = format!("data:image/png;base64,{png_b64}");
        let raw = decode_data_url(&url).unwrap();
        assert!(raw.starts_with(b"\x89PNG\r\n\x1a\n"));

        let rgb = decode_rgb_bytes(&raw, DEFAULT_MAX_IMAGE_PIXELS).unwrap();
        assert_eq!((rgb.width, rgb.height), (1, 1));
        assert_eq!(rgb.pixels, vec![255, 0, 0]);

        // Unsupported MIME type rejected.
        assert!(decode_data_url("data:image/gif;base64,R0lGODlhAQABAAAAACw=").is_err());
        // Non-base64 rejected.
        assert!(decode_data_url("data:image/png,rawbytes").is_err());
        // Non-whitelisted magic rejected by native decoder.
        assert!(decode_rgb_bytes(b"GIF89a\x01\x00\x01\x00\x00\x00\x00;", 0).is_err());
        // Oversized payload rejected before native call.
        let oversized = vec![0xFFu8; MAX_IMAGE_BYTES + 1];
        assert!(decode_rgb_bytes(&oversized, 0).is_err());
    }

    #[test]
    fn bailing_vision_spec_loads_clip_norm_custom_tokens_and_union_shards() {
        let dir = std::env::temp_dir().join(format!(
            "vf-bailing-vision-spec-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "bailing_moe_v3_vl",
                "hidden_size": 2560,
                "image_token_id": 157157,
                "video_token_id": 156909,
                "vision_start_token_id": 157158,
                "vision_end_token_id": 157159,
                "video_start_token_id": 157160,
                "video_end_token_id": 157161,
                "vision_config": {
                    "model_type": "qwen3_moe_vit",
                    "depth": 27,
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "num_heads": 16,
                    "patch_size": 16,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "out_hidden_size": 4608,
                    "disable_merger_proj": true
                }
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            r#"{
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "min_pixels": 3136,
                "max_pixels": 65536,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711]
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.visual.patch_embed.proj.weight":"s1.safetensors","linear_proj.0.weight":"s2.safetensors","linear_proj.2.weight":"s2.safetensors"}}"#,
        )
        .unwrap();

        let spec = VisionSpec::load(&dir).unwrap();
        assert_eq!(spec.flavor(), VisionFlavor::Bailing);
        assert_eq!(spec.output_width(), 2560);
        assert_eq!(spec.weight_prefix(), "model.visual.");
        assert_eq!(spec.shards().len(), 2);
        assert_eq!(spec.vision_pad_tokens(), [157157, 156909]);
        let ctrl = spec.vision_control_tokens();
        assert_eq!(ctrl.vision_start, 157158);
        assert_eq!(ctrl.vision_end, 157159);
        assert_eq!(ctrl.image_pad, 157157);
        assert_eq!(ctrl.video_start, 157160);
        assert_eq!(ctrl.video_end, 157161);
        assert_eq!(ctrl.video_pad, 156909);

        // Verify CLIP normalization (not Qwen [0.5, 0.5, 0.5]) on a solid 32x32 red image.
        let mut rgb = vec![0u8; 32 * 32 * 3];
        for px in rgb.chunks_exact_mut(3) {
            px[0] = 255;
            px[1] = 0;
            px[2] = 0;
        }
        let prepared = spec.preprocess_rgb(32, 32, &rgb).unwrap();
        let expected_r = (1.0f32 - 0.48145466f32) / 0.26862954f32;
        let expected_g = (0.0f32 - 0.4578275f32) / 0.26130258f32;
        let expected_b = (0.0f32 - 0.40821073f32) / 0.27577711f32;
        assert!((prepared.patches[0] - expected_r).abs() < 1e-5);
        assert!((prepared.patches[1] - expected_g).abs() < 1e-5);
        assert!((prepared.patches[2] - expected_b).abs() < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inkling2_vision_spec_resize_padding_and_video_rejection() {
        let dir = std::env::temp_dir().join(format!(
            "vf-inkling2-vision-spec-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "inkling2_loop",
                "image_token_id": 200054,
                "text_config": {
                    "hidden_size": 2304
                },
                "vision_config": {
                    "model_type": "inkling2_vision",
                    "num_hidden_layers": 23,
                    "hidden_size": 1024,
                    "mlp_ratio": 4.0,
                    "num_attention_heads": 16,
                    "native_patch_size": 20,
                    "adapter_merge_size": 2,
                    "posemb_grid_size": 32,
                    "projection_hidden_dim": 4096,
                    "text_hidden_size": 2304,
                    "layer_norm_eps": 1e-5,
                    "rope_theta": 10000.0,
                    "projector_bias": false
                }
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("processor_config.json"),
            r#"{
                "image_processor": {
                    "size": {"height": 40, "width": 40},
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 0.00392156862745098
                }
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.visual.backbone.embeddings.class_embedding":"s1.safetensors","model.visual.proj_out.weight":"s2.safetensors"}}"#,
        )
        .unwrap();

        let spec = VisionSpec::load(&dir).unwrap();
        assert_eq!(spec.flavor(), VisionFlavor::Inkling2);
        assert_eq!(spec.output_width(), 2304);
        assert_eq!(spec.weight_prefix(), "model.visual.");
        assert_eq!(spec.shards().len(), 2);
        assert_eq!(spec.vision_pad_tokens(), [200054, 200054]);
        assert!(!spec.supports_video());
        assert_eq!(spec.transient_vit_scratch_bytes(6, 1), (6 * 4 + 1) * 1024 * 32);

        // Video frames are rejected for Inkling-2 checkpoints.
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let raw_png = decode_data_url(&format!("data:image/png;base64,{png_b64}")).unwrap();
        assert!(spec
            .prepare_video_frames_bytes(&[raw_png.as_slice()], DEFAULT_MAX_IMAGE_PIXELS, 256, 4096)
            .is_err());

        // Extreme aspect ratios and high-res images converge cleanly under 1280 tokens.
        for (w, h) in [(1usize, 1usize), (1, 50_000), (50_000, 1), (2001, 1001), (4000, 3000)] {
            let (rw, rh) = spec.smart_resize(w, h).unwrap();
            assert!(rw >= 1 && rh >= 1);
            let rows = rh.div_ceil(40);
            let cols = rw.div_ceil(40);
            assert!(
                rows * cols <= 1280,
                "({w}x{h}) -> ({rw}x{rh}) yielded {} tokens > 1280",
                rows * cols
            );
            assert_eq!(spec.image_grid(w, h).unwrap(), [rows * 2, cols * 2]);
            assert_eq!(spec.image_tokens(w, h).unwrap(), rows * cols);
        }

        // Low-detail budget (512 tokens) caps the cell grid.
        let low = spec
            .prepare_input_bytes(&raw_png, DEFAULT_MAX_IMAGE_PIXELS, Some(512))
            .unwrap();
        assert_eq!(low.rows, 1);
        assert_eq!(low.grid_thw, [1, 2, 2]);
        let (lw, lh, _, _) = preprocess::resize_for_model(
            VisionFlavor::Inkling2,
            &spec.processor,
            2001,
            1001,
            &vec![128u8; 2001 * 1001 * 3],
            Some(512),
        )
        .unwrap();
        assert!(lh.div_ceil(40) * lw.div_ceil(40) <= 512);

        // Right/bottom padding fills -1.0f before normalization -> (-1/255 - 0.5)/0.5 = -257/255.
        let rgb = vec![255u8, 0, 128]; // 1x1 image -> padded into 1x1 cell (40x40x3)
        let prepared = spec.preprocess_rgb(1, 1, &rgb).unwrap();
        assert_eq!(prepared.grid, [2, 2]);
        assert_eq!(prepared.patches.len(), 40 * 40 * 3);
        assert!((prepared.patches[0] - 1.0).abs() < 1e-6);
        assert!((prepared.patches[1] - (-1.0)).abs() < 1e-6);
        assert!((prepared.patches[2] - ((128.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-6);
        let expected_pad = ((-1.0f32 / 255.0f32) - 0.5f32) / 0.5f32;
        for idx in [3usize, 4, 5, 40 * 3, 40 * 3 + 1, 40 * 3 + 2] {
            assert!((prepared.patches[idx] - expected_pad).abs() < 1e-6);
        }

        // preprocess_bytes routes Inkling-2 through checkerboard compositing.
        let transparent_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=";
        let raw_transparent =
            decode_data_url(&format!("data:image/png;base64,{transparent_png_b64}")).unwrap();
        let prep_transparent = spec
            .preprocess_bytes(&raw_transparent, DEFAULT_MAX_IMAGE_PIXELS)
            .unwrap();
        let expected_204 = (204.0f32 / 255.0f32 - 0.5f32) / 0.5f32;
        for ch in 0..3 {
            assert!((prep_transparent.patches[ch] - expected_204).abs() < 1e-6);
        }

        // Legacy "inkling2" model_type remains compatible, while mismatched text_hidden_size or size is rejected.
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"inkling2","hidden_size":2304,"vision_config":{"model_type":"inkling2_vision","num_hidden_layers":23,"hidden_size":1024,"intermediate_size":4096,"num_attention_heads":16,"patch_size":20,"merge_size":2}}"#,
        )
        .unwrap();
        let compat = VisionSpec::load(&dir).unwrap();
        assert_eq!(compat.flavor(), VisionFlavor::Inkling2);
        assert_eq!(compat.vision_pad_tokens(), [200054, 200054]);

        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"inkling2_loop","text_config":{"hidden_size":2048},"vision_config":{"model_type":"inkling2_vision","text_hidden_size":2304}}"#,
        )
        .unwrap();
        assert!(VisionSpec::load(&dir).is_err());

        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"inkling2_loop","vision_config":{"model_type":"inkling2_vision","text_hidden_size":2304}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("processor_config.json"),
            r#"{"image_processor":{"size":{"height":32,"width":32}}}"#,
        )
        .unwrap();
        assert!(VisionSpec::load(&dir).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inkling2_checkerboard_decode_composites_transparent_rgba_png() {
        // Minimal valid 1x1 fully transparent RGBA PNG (pixel 0,0 -> light checkerboard 204).
        let transparent_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=";
        let raw = decode_data_url(&format!("data:image/png;base64,{transparent_png_b64}")).unwrap();
        let decoded = decode_rgb_bytes_checkerboard(&raw, DEFAULT_MAX_IMAGE_PIXELS).unwrap();
        assert_eq!((decoded.width, decoded.height), (1, 1));
        assert_eq!(decoded.pixels, vec![204, 204, 204]);
    }

    #[test]
    fn deepseek41_vision_spec_grid_pad_chw_and_video_rejection() {
        let dir = std::env::temp_dir().join(format!(
            "vf-deepseek41-vision-spec-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "deepseek_v41",
                "hidden_size": 5120,
                "image_token_id": 129264,
                "vision_config": {
                    "model_type": "deepseek_v41_vision",
                    "num_hidden_layers": 32,
                    "hidden_size": 1024,
                    "num_attention_heads": 16,
                    "intermediate_size": 2816,
                    "patch_size": 14,
                    "downsample_ratio": 3,
                    "max_image_tokens": 1024,
                    "min_pixels": 295936,
                    "max_wh_ratio": null,
                    "rope_theta": 10000.0
                }
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"vision.patch_embed.proj.weight":"s1.safetensors","aligner.w2.weight":"s2.safetensors","image_start":"s3.safetensors","image_newline":"s3.safetensors","image_end":"s3.safetensors"}}"#,
        )
        .unwrap();

        let spec = VisionSpec::load(&dir).unwrap();
        assert_eq!(spec.flavor(), VisionFlavor::DeepSeek41);
        assert_eq!(spec.output_width(), 5120);
        assert_eq!(spec.shards().len(), 3);
        assert_eq!(spec.vision_pad_tokens(), [129264, 129264]);
        assert!(!spec.supports_video());
        assert_eq!(spec.transient_vit_scratch_bytes(8, 1), 64 << 20);
        assert_eq!(
            spec.transient_vit_scratch_bytes(1024, 1),
            1024 * 9 * 1024 * 32
        );

        // Golden closed-form resize assertions matching processing_deepseek_v41.py:71-160.
        assert_eq!(spec.smart_resize(1920, 1080).unwrap(), (1708, 966));
        assert_eq!(spec.image_tokens(1920, 1080).unwrap(), 968);
        assert_eq!(spec.smart_resize(4000, 3000).unwrap(), (1512, 1134));
        assert_eq!(spec.image_tokens(4000, 3000).unwrap(), 1001);

        // With max_wh_ratio == null, 1400x140 (10:1) is not clamped to 6:1.
        let (wide_w, wide_h) = spec.smart_resize(1400, 140).unwrap();
        assert!(wide_w as f64 / wide_h as f64 > 9.0, "expected unclamped 10:1, got {wide_w}x{wide_h}");

        // Video frames are rejected on DeepSeek-V4.1.
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let raw_png = decode_data_url(&format!("data:image/png;base64,{png_b64}")).unwrap();
        assert!(spec
            .prepare_video_frames_bytes(&[raw_png.as_slice()], DEFAULT_MAX_IMAGE_PIXELS, 256, 4096)
            .is_err());

        // < min_pixels upscales to >= min_pixels (295936) and aligns to 14.
        let (up_w, up_h) = spec.smart_resize(64, 64).unwrap();
        assert!(up_w % 14 == 0 && up_h % 14 == 0);
        assert!((up_w * up_h) as u64 >= 295_936);
        let [gh, gw] = spec.image_grid(64, 64).unwrap();
        assert_eq!(spec.image_tokens(64, 64).unwrap(), gh.div_ceil(3) * (gw.div_ceil(3) + 1) + 2);

        // > 1024 tokens shrinks cleanly under 1024, and extreme ratios stay bounded.
        for (w, h) in [(4000usize, 3000usize), (1, 50_000), (50_000, 1)] {
            let toks = spec.image_tokens(w, h).unwrap();
            assert!(toks <= 1024 && toks >= 4, "({w}x{h}) yielded {toks} tokens");
        }

        // detail: "low" (512 tokens) caps the grid.
        let (lw, lh, _, _) = preprocess::resize_for_model(
            VisionFlavor::DeepSeek41,
            &spec.processor,
            4000,
            3000,
            &vec![128u8; 4000 * 3000 * 3],
            Some(512),
        )
        .unwrap();
        assert!(preprocess::deepseek41_tokens(lh / 14, lw / 14) <= 512);

        // Centered gray (127, 127, 127) pad when aspect ratio differs slightly from 14-aligned canvas.
        let mut rect_red = vec![0u8; 560 * 550 * 3];
        for px in rect_red.chunks_exact_mut(3) {
            px[0] = 255;
            px[1] = 0;
            px[2] = 0;
        }
        let (pw, ph, _, padded_rgb) = preprocess::resize_for_model(
            VisionFlavor::DeepSeek41,
            &spec.processor,
            560,
            550,
            &rect_red,
            None,
        )
        .unwrap();
        assert_eq!((pw, ph), (560, 560));
        // Top-left corner (0, 0) is padded with gray (127, 127, 127).
        assert_eq!(&padded_rgb[0..3], &[127, 127, 127]);
        let prepared = preprocess::pack_deepseek41(pw, ph, &padded_rgb, &spec.processor);
        assert_eq!(prepared.grid, [ph / 14, pw / 14]);
        assert_eq!(prepared.patches.len(), (ph / 14) * (pw / 14) * 3 * 14 * 14);
        // CHW check on a 14x14 solid (255, 0, 128) image: channel 0 = +1.0, channel 1 = -1.0, channel 2 = (128/255-0.5)/0.5.
        let mut solid = vec![0u8; 14 * 14 * 3];
        for px in solid.chunks_exact_mut(3) {
            px[0] = 255;
            px[1] = 0;
            px[2] = 128;
        }
        let chw = preprocess::pack_deepseek41(14, 14, &solid, &spec.processor);
        assert_eq!(chw.patches.len(), 3 * 14 * 14);
        assert!((chw.patches[0] - 1.0).abs() < 1e-6);
        assert!((chw.patches[195] - 1.0).abs() < 1e-6);
        assert!((chw.patches[196] - (-1.0)).abs() < 1e-6);
        assert!((chw.patches[391] - (-1.0)).abs() < 1e-6);
        assert!((chw.patches[392] - ((128.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-6);

        // Invalid rope_theta or mismatched pixel buffer length is rejected.
        assert!(spec.preprocess_rgb(0, 14, &[]).is_err());
        assert!(spec.preprocess_rgb(14, 14, &[0u8; 10]).is_err());
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","hidden_size":5120,"vision_config":{"model_type":"deepseek_v41_vision","rope_theta":5000.0}}"#,
        )
        .unwrap();
        assert!(VisionSpec::load(&dir).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
