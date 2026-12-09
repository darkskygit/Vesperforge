//! Unified image job contract and frame pipeline.
//!
//! * [`ImageFrame`] carries one whole image between stages: host `RGB8`,
//!   `RGBA8` or `F16` pixels, or a GPU-resident [`DeviceFrame`] so stages hand
//!   frames over on the device without PNG round trips.
//! * [`ImageProcessor`] is the composable pre/post-processing stage
//!   ([`ResizeFit`], [`PadMultiple`], [`AlphaComposite`], [`UpscaleProcessor`]).
//!   Upscaling therefore runs standalone (API / `vesperforge-upscale`) or as a
//!   `post_processors` entry after synthesis, with the same code.
//! * [`ImageJobSpec`] is the single canonical synthesis stage with orthogonal
//!   conditioning slots (`base`, `mask`, `references`, `controls`, `strength`);
//!   an edit is a `generate` with a `base`. [`ModelCapabilities::validate`]
//!   rejects slot combinations a model does not support before any work runs.

use std::{
    collections::HashMap,
    ffi::CString,
    fmt, fs,
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};

use crate::protocol::{ImageSizeSpec, MossLoraLayer, UpscaleModelKind};
use crate::upscale::{self, Precision, RunOptions, Tiling, UpscaleError, Upscaler, ffi};

// ------------------------------------------------------------------ errors

#[derive(Debug)]
pub enum ImageError {
    Io(String),
    Codec(String),
    Native(String),
    Invalid(String),
    Upscale(String),
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io: {e}"),
            Self::Codec(e) => write!(f, "codec: {e}"),
            Self::Native(e) => write!(f, "native: {e}"),
            Self::Invalid(e) => write!(f, "invalid: {e}"),
            Self::Upscale(e) => write!(f, "upscale: {e}"),
        }
    }
}

impl std::error::Error for ImageError {}

impl From<UpscaleError> for ImageError {
    fn from(e: UpscaleError) -> Self {
        Self::Upscale(e.to_string())
    }
}

impl From<std::io::Error> for ImageError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

fn invalid<T>(message: impl Into<String>) -> Result<T, ImageError> {
    Err(ImageError::Invalid(message.into()))
}

// ------------------------------------------------------------- device frame

/// A `[H, W, C]` float image (values in `[0, 1]`) resident in MLX unified
/// memory; handles are moved between stages without host copies.
pub struct DeviceFrame {
    raw: NonNull<ffi::VfFrame>,
    height: u32,
    width: u32,
    channels: u32,
}

// SAFETY: frames are immutable once created and freed exactly once.
unsafe impl Send for DeviceFrame {}

impl Drop for DeviceFrame {
    fn drop(&mut self) {
        // SAFETY: owned handle.
        unsafe { ffi::vf_frame_free(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for DeviceFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DeviceFrame({}x{}x{})", self.width, self.height, self.channels)
    }
}

fn native<T>(ptr: *mut ffi::VfFrame, error: &ffi::ErrorBuf, what: &str, wrap: impl FnOnce(DeviceFrame) -> T) -> Result<T, ImageError> {
    DeviceFrame::from_raw(ptr).map(wrap).ok_or_else(|| ImageError::Native(error.message(what)))
}

impl DeviceFrame {
    pub(crate) fn from_raw(raw: *mut ffi::VfFrame) -> Option<Self> {
        let raw = NonNull::new(raw)?;
        let (mut h, mut w, mut c) = (0, 0, 0);
        // SAFETY: valid handle; out-parameters.
        unsafe { ffi::vf_frame_info(raw.as_ptr(), &mut h, &mut w, &mut c) };
        Some(Self { raw, height: h as u32, width: w as u32, channels: c as u32 })
    }

    pub(crate) fn raw(&self) -> *const ffi::VfFrame {
        self.raw.as_ptr()
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn channels(&self) -> u32 {
        self.channels
    }

    fn upload(data: *const std::ffi::c_void, kind: i32, w: u32, h: u32, c: u32) -> Result<Self, ImageError> {
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: caller provides w*h*c elements of the declared kind.
        let ptr = unsafe { ffi::vf_frame_from_host(data, kind, h as i32, w as i32, c as i32, error.ptr(), 1024) };
        native(ptr, &error, "frame upload failed", |f| f)
    }

    fn download_u8(&self) -> Result<Vec<u8>, ImageError> {
        let mut out = vec![0u8; self.width as usize * self.height as usize * self.channels as usize];
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: buffer sized exactly for the frame.
        let ok = unsafe {
            ffi::vf_frame_to_host(self.raw(), ffi::HOST_U8, out.as_mut_ptr().cast(), out.len(), error.ptr(), 1024)
        };
        if ok == 0 {
            return Err(ImageError::Native(error.message("frame download failed")));
        }
        Ok(out)
    }

    fn download_f16(&self) -> Result<Vec<u16>, ImageError> {
        let mut out = vec![0u16; self.width as usize * self.height as usize * self.channels as usize];
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: buffer sized exactly for the frame.
        let ok = unsafe {
            ffi::vf_frame_to_host(self.raw(), ffi::HOST_F16, out.as_mut_ptr().cast(), out.len() * 2, error.ptr(), 1024)
        };
        if ok == 0 {
            return Err(ImageError::Native(error.message("frame download failed")));
        }
        Ok(out)
    }

    fn download_f32(&self) -> Result<Vec<f32>, ImageError> {
        let mut out = vec![0f32; self.width as usize * self.height as usize * self.channels as usize];
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: buffer sized exactly for the frame.
        let ok = unsafe {
            ffi::vf_frame_to_host(self.raw(), ffi::HOST_F32, out.as_mut_ptr().cast(), out.len() * 4, error.ptr(), 1024)
        };
        if ok == 0 {
            return Err(ImageError::Native(error.message("frame download failed")));
        }
        Ok(out)
    }

    pub fn resize(&self, width: u32, height: u32) -> Result<Self, ImageError> {
        if width == 0 || height == 0 {
            return invalid("resize to an empty image");
        }
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: valid handle.
        let ptr = unsafe { ffi::vf_frame_resize(self.raw(), height as i32, width as i32, error.ptr(), 1024) };
        native(ptr, &error, "resize failed", |f| f)
    }

    /// Reflect padding (total for any size, period `2N - 2`).
    pub fn pad(&self, top: u32, left: u32, bottom: u32, right: u32) -> Result<Self, ImageError> {
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: valid handle.
        let ptr = unsafe {
            ffi::vf_frame_pad(self.raw(), top as i32, left as i32, bottom as i32, right as i32, error.ptr(), 1024)
        };
        native(ptr, &error, "pad failed", |f| f)
    }

    pub fn crop(&self, top: u32, left: u32, width: u32, height: u32) -> Result<Self, ImageError> {
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: valid handle; bounds checked natively.
        let ptr = unsafe {
            ffi::vf_frame_crop(self.raw(), top as i32, left as i32, height as i32, width as i32, error.ptr(), 1024)
        };
        native(ptr, &error, "crop failed", |f| f)
    }

    pub fn composite(&self, background: [u8; 3]) -> Result<Self, ImageError> {
        let [r, g, b] = background.map(|v| f32::from(v) / 255.0);
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: valid handle.
        let ptr = unsafe { ffi::vf_frame_composite(self.raw(), r, g, b, error.ptr(), 1024) };
        native(ptr, &error, "composite failed", |f| f)
    }

    pub fn split_alpha(&self) -> Result<(Self, Self), ImageError> {
        let mut rgb = std::ptr::null_mut();
        let mut alpha = std::ptr::null_mut();
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: valid handle and out-parameters.
        let ok = unsafe { ffi::vf_frame_split_alpha(self.raw(), &mut rgb, &mut alpha, error.ptr(), 1024) };
        if ok == 0 {
            return Err(ImageError::Native(error.message("alpha split failed")));
        }
        let rgb = Self::from_raw(rgb).ok_or_else(|| ImageError::Native("alpha split".into()))?;
        let alpha = Self::from_raw(alpha).ok_or_else(|| ImageError::Native("alpha split".into()))?;
        Ok((rgb, alpha))
    }

    pub fn merge_alpha(&self, alpha: &Self) -> Result<Self, ImageError> {
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: valid handles.
        let ptr = unsafe { ffi::vf_frame_merge_alpha(self.raw(), alpha.raw(), error.ptr(), 1024) };
        native(ptr, &error, "alpha merge failed", |f| f)
    }
}

// --------------------------------------------------------------- ImageFrame

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelFormat {
    Rgb8,
    Rgba8,
    /// IEEE half floats in `[0, 1]`, RGB or RGBA (see `channels`).
    F16,
}

enum Storage {
    U8(Vec<u8>),
    F16(Vec<u16>),
    Device(DeviceFrame),
}

/// One whole image passed between pipeline stages.
pub struct ImageFrame {
    width: u32,
    height: u32,
    channels: u32,
    storage: Storage,
}

impl fmt::Debug for ImageFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let place = match self.storage {
            Storage::U8(_) => "host-u8",
            Storage::F16(_) => "host-f16",
            Storage::Device(_) => "device",
        };
        write!(f, "ImageFrame({}x{}x{} {place})", self.width, self.height, self.channels)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EncodeFormat {
    #[default]
    Png,
    Jpeg,
    Webp,
    Tiff,
}

impl EncodeFormat {
    pub fn from_extension(path: &Path) -> Option<Self> {
        Some(match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "png" => Self::Png,
            "jpg" | "jpeg" => Self::Jpeg,
            "webp" => Self::Webp,
            "tif" | "tiff" => Self::Tiff,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::Webp => "webp",
            Self::Tiff => "tiff",
        }
    }
}

impl ImageFrame {
    fn check(width: u32, height: u32, channels: u32, len: usize) -> Result<(), ImageError> {
        if width == 0 || height == 0 {
            return invalid("empty image");
        }
        if width as usize * height as usize * channels as usize != len {
            return invalid(format!("pixel buffer of {len} elements does not match {width}x{height}x{channels}"));
        }
        Ok(())
    }

    pub fn from_rgb8(width: u32, height: u32, data: Vec<u8>) -> Result<Self, ImageError> {
        Self::check(width, height, 3, data.len())?;
        Ok(Self { width, height, channels: 3, storage: Storage::U8(data) })
    }

    pub fn from_rgba8(width: u32, height: u32, data: Vec<u8>) -> Result<Self, ImageError> {
        Self::check(width, height, 4, data.len())?;
        Ok(Self { width, height, channels: 4, storage: Storage::U8(data) })
    }

    /// Half-float pixels (bits), 3 or 4 channels.
    pub fn from_f16(width: u32, height: u32, channels: u32, data: Vec<u16>) -> Result<Self, ImageError> {
        if channels != 3 && channels != 4 {
            return invalid("F16 frames are RGB or RGBA");
        }
        Self::check(width, height, channels, data.len())?;
        Ok(Self { width, height, channels, storage: Storage::F16(data) })
    }

    pub fn from_device(frame: DeviceFrame) -> Self {
        Self { width: frame.width, height: frame.height, channels: frame.channels, storage: Storage::Device(frame) }
    }

    /// Uploads full-precision RGB `[0, 1]` pixels directly to a GPU [`DeviceFrame`]
    /// without 8-bit quantisation or PNG round trips.
    pub fn from_f32_rgb(width: u32, height: u32, data: &[f32]) -> Result<Self, ImageError> {
        Self::from_f32(width, height, 3, data)
    }

    /// Uploads full-precision RGB or RGBA `[0, 1]` pixels directly to a GPU [`DeviceFrame`].
    pub fn from_f32(width: u32, height: u32, channels: u32, data: &[f32]) -> Result<Self, ImageError> {
        if channels != 3 && channels != 4 {
            return invalid("F32 frames are RGB or RGBA");
        }
        Self::check(width, height, channels, data.len())?;
        Ok(Self::from_device(DeviceFrame::upload(
            data.as_ptr().cast(),
            ffi::HOST_F32,
            width,
            height,
            channels,
        )?))
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn channels(&self) -> u32 {
        self.channels
    }

    pub fn is_device(&self) -> bool {
        matches!(self.storage, Storage::Device(_))
    }

    pub fn has_alpha(&self) -> bool {
        self.channels == 4
    }

    pub fn format(&self) -> PixelFormat {
        match (&self.storage, self.channels) {
            (Storage::U8(_), 3) => PixelFormat::Rgb8,
            (Storage::U8(_), _) => PixelFormat::Rgba8,
            _ => PixelFormat::F16,
        }
    }

    /// Moves the pixels to the GPU (no-op for device frames).
    pub fn into_device(self) -> Result<DeviceFrame, ImageError> {
        match self.storage {
            Storage::Device(frame) => Ok(frame),
            Storage::U8(data) => DeviceFrame::upload(data.as_ptr().cast(), ffi::HOST_U8, self.width, self.height, self.channels),
            Storage::F16(data) => DeviceFrame::upload(data.as_ptr().cast(), ffi::HOST_F16, self.width, self.height, self.channels),
        }
    }

    pub fn to_device(self) -> Result<Self, ImageError> {
        Ok(Self::from_device(self.into_device()?))
    }

    /// Quantised 8-bit pixels with this frame's channel count.
    pub fn to_u8(&self) -> Result<Vec<u8>, ImageError> {
        match &self.storage {
            Storage::U8(data) => Ok(data.clone()),
            Storage::F16(data) => Ok(data
                .iter()
                .map(|&h| (upscale::pth::f16_to_f32(h).clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect()),
            Storage::Device(frame) => frame.download_u8(),
        }
    }

    /// Full-precision pixels (device frames are read back without rounding).
    pub fn to_f32(&self) -> Result<Vec<f32>, ImageError> {
        match &self.storage {
            Storage::U8(data) => Ok(data.iter().map(|&v| f32::from(v) / 255.0).collect()),
            Storage::F16(data) => Ok(data.iter().map(|&h| upscale::pth::f16_to_f32(h)).collect()),
            Storage::Device(frame) => frame.download_f32(),
        }
    }

    pub fn to_f16(&self) -> Result<Vec<u16>, ImageError> {
        match &self.storage {
            Storage::U8(data) => Ok(data.iter().map(|&v| upscale::pth::f32_to_f16(f32::from(v) / 255.0)).collect()),
            Storage::F16(data) => Ok(data.clone()),
            Storage::Device(frame) => frame.download_f16(),
        }
    }

    /// Decodes PNG / JPEG / WebP / HEIC / TIFF bytes via ImageIO (EXIF
    /// orientation applied, colour converted to sRGB, straight alpha).
    pub fn decode(bytes: &[u8]) -> Result<Self, ImageError> {
        if bytes.is_empty() {
            return Err(ImageError::Codec("empty image data".into()));
        }
        let mut rgba = std::ptr::null_mut();
        let (mut w, mut h, mut alpha) = (0, 0, 0);
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: input slice is live; outputs are written on success.
        let ok = unsafe {
            ffi::vf_image_decode(bytes.as_ptr(), bytes.len(), &mut rgba, &mut w, &mut h, &mut alpha, error.ptr(), 1024)
        };
        if ok == 0 || rgba.is_null() {
            return Err(ImageError::Codec(error.message("decode failed")));
        }
        let n = w as usize * h as usize * 4;
        // SAFETY: native malloc'ed n bytes; copied then released.
        let data = unsafe { std::slice::from_raw_parts(rgba, n) }.to_vec();
        unsafe { ffi::vf_buffer_free(rgba.cast()) };
        if alpha != 0 {
            Self::from_rgba8(w as u32, h as u32, data)
        } else {
            let rgb = data.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            Self::from_rgb8(w as u32, h as u32, rgb)
        }
    }

    pub fn read(path: &Path) -> Result<Self, ImageError> {
        let bytes = fs::read(path).map_err(|e| ImageError::Io(format!("{}: {e}", path.display())))?;
        Self::decode(&bytes)
    }

    /// Encodes in memory (the only host copy of a device frame).
    pub fn encode(&self, format: EncodeFormat, quality: f32) -> Result<Vec<u8>, ImageError> {
        let pixels = self.to_u8()?;
        let fmt = CString::new(format.name()).expect("static name");
        let mut out = std::ptr::null_mut();
        let mut len = 0usize;
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: pixel buffer sized for the frame.
        let ok = unsafe {
            ffi::vf_image_encode(
                pixels.as_ptr(),
                self.width as i32,
                self.height as i32,
                self.channels as i32,
                fmt.as_ptr(),
                quality,
                &mut out,
                &mut len,
                error.ptr(),
                1024,
            )
        };
        if ok == 0 || out.is_null() {
            return Err(ImageError::Codec(error.message("encode failed")));
        }
        // SAFETY: native malloc'ed len bytes; copied then released.
        let bytes = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        unsafe { ffi::vf_buffer_free(out.cast()) };
        Ok(bytes)
    }

    /// Encodes and writes atomically (temporary file, then rename).
    pub fn write(&self, path: &Path, format: Option<EncodeFormat>, quality: f32) -> Result<(), ImageError> {
        let format = format.or_else(|| EncodeFormat::from_extension(path)).unwrap_or_default();
        let bytes = self.encode(format, quality)?;
        let tmp = path.with_extension(format!("{}.partial", path.extension().and_then(|e| e.to_str()).unwrap_or("img")));
        fs::write(&tmp, &bytes)?;
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            ImageError::Io(e.to_string())
        })
    }
}

// ----------------------------------------------------------- ImageProcessor

/// A composable pre/post-processing stage. `yield_fence` must be invoked at
/// every GPU fence of long stages so the device coordinator can interleave
/// text decode ticks.
pub trait ImageProcessor: Send {
    fn name(&self) -> &str;
    fn apply(&mut self, frame: ImageFrame, yield_fence: &mut dyn FnMut()) -> Result<ImageFrame, ImageError>;
}

/// Fits the image inside `max_width x max_height` keeping the aspect ratio
/// (bilinear). Smaller images are left alone unless `upscale` is set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResizeFit {
    pub max_width: u32,
    pub max_height: u32,
    #[serde(default)]
    pub upscale: bool,
}

impl ResizeFit {
    pub fn target(&self, width: u32, height: u32) -> (u32, u32) {
        let s = (f64::from(self.max_width) / f64::from(width)).min(f64::from(self.max_height) / f64::from(height));
        if s >= 1.0 && !self.upscale {
            return (width, height);
        }
        let w = ((f64::from(width) * s).round() as u32).clamp(1, self.max_width.max(1));
        let h = ((f64::from(height) * s).round() as u32).clamp(1, self.max_height.max(1));
        (w, h)
    }
}

impl ImageProcessor for ResizeFit {
    fn name(&self) -> &str {
        "resize_fit"
    }

    fn apply(&mut self, frame: ImageFrame, _: &mut dyn FnMut()) -> Result<ImageFrame, ImageError> {
        if self.max_width == 0 || self.max_height == 0 {
            return invalid("resize_fit needs positive bounds");
        }
        let (w, h) = self.target(frame.width(), frame.height());
        if (w, h) == (frame.width(), frame.height()) {
            return Ok(frame);
        }
        Ok(ImageFrame::from_device(frame.into_device()?.resize(w, h)?))
    }
}

/// Reflect-pads right/bottom so both sides are multiples of `multiple`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadMultiple {
    pub multiple: u32,
}

impl ImageProcessor for PadMultiple {
    fn name(&self) -> &str {
        "pad_multiple"
    }

    fn apply(&mut self, frame: ImageFrame, _: &mut dyn FnMut()) -> Result<ImageFrame, ImageError> {
        if self.multiple == 0 {
            return invalid("pad_multiple needs a positive multiple");
        }
        let m = self.multiple;
        let bottom = (m - frame.height() % m) % m;
        let right = (m - frame.width() % m) % m;
        if bottom == 0 && right == 0 {
            return Ok(frame);
        }
        Ok(ImageFrame::from_device(frame.into_device()?.pad(0, 0, bottom, right)?))
    }
}

/// Composites straight-alpha RGBA over a solid background, producing RGB.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlphaComposite {
    pub background: [u8; 3],
}

impl ImageProcessor for AlphaComposite {
    fn name(&self) -> &str {
        "alpha_composite"
    }

    fn apply(&mut self, frame: ImageFrame, _: &mut dyn FnMut()) -> Result<ImageFrame, ImageError> {
        if !frame.has_alpha() {
            return Ok(frame);
        }
        Ok(ImageFrame::from_device(frame.into_device()?.composite(self.background)?))
    }
}

/// Super-resolution as a pipeline stage.
pub struct UpscaleProcessor {
    pub upscaler: Arc<Upscaler>,
    pub options: RunOptions,
    pub last_stats: upscale::RunStats,
}

impl UpscaleProcessor {
    pub fn new(upscaler: Arc<Upscaler>, options: RunOptions) -> Self {
        Self { upscaler, options, last_stats: upscale::RunStats::default() }
    }
}

impl ImageProcessor for UpscaleProcessor {
    fn name(&self) -> &str {
        "upscale"
    }

    fn apply(&mut self, frame: ImageFrame, yield_fence: &mut dyn FnMut()) -> Result<ImageFrame, ImageError> {
        let (out, stats) = self.upscaler.run(frame, &self.options, yield_fence)?;
        self.last_stats = stats;
        Ok(out)
    }
}

/// Serializable processor description (HTTP / job store / CLI).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProcessorSpec {
    ResizeFit(ResizeFit),
    PadMultiple(PadMultiple),
    AlphaComposite(AlphaComposite),
    Upscale(UpscaleSpec),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpscaleSpec {
    /// Registered product; checked against the checkpoint when given.
    #[serde(default)]
    pub model: Option<UpscaleModelKind>,
    /// Local checkpoint path (`.safetensors` or `.pth`).
    pub weights: PathBuf,
    #[serde(default = "default_tile")]
    pub tile_size: u32,
    /// `exact` (default), `whole`, or a halo in pixels for approximate tiles.
    #[serde(default)]
    pub halo: Option<u32>,
    #[serde(default)]
    pub whole: bool,
    #[serde(default)]
    pub fp32: bool,
}

fn default_tile() -> u32 {
    512
}

/// Shares one loaded network per (checkpoint, precision).
#[derive(Default)]
pub struct UpscalerRegistry {
    loaded: Mutex<HashMap<(PathBuf, bool), Arc<Upscaler>>>,
}

impl UpscalerRegistry {
    pub fn get(&self, spec: &UpscaleSpec) -> Result<Arc<Upscaler>, ImageError> {
        let key = (spec.weights.clone(), spec.fp32);
        let mut loaded = self.loaded.lock().map_err(|_| ImageError::Native("registry poisoned".into()))?;
        if let Some(model) = loaded.get(&key) {
            if spec.model.is_none_or(|k| model.arch().kind() == Some(k)) {
                return Ok(model.clone());
            }
            return invalid(format!("{} is not a {:?} checkpoint", spec.weights.display(), spec.model));
        }
        let precision = if spec.fp32 { Precision::Fp32 } else { Precision::Fp16 };
        let model = Arc::new(Upscaler::load(&spec.weights, spec.model, precision)?);
        loaded.insert(key, model.clone());
        Ok(model)
    }
}

impl UpscaleSpec {
    pub fn run_options(&self) -> RunOptions {
        let tiling = match (self.whole, self.halo) {
            (true, _) => Tiling::Whole,
            (false, Some(h)) => Tiling::Halo(h),
            (false, None) => Tiling::Exact,
        };
        RunOptions {
            tiling,
            tile: self.tile_size.max(1),
            clamp: true,
        }
    }
}

impl ProcessorSpec {
    pub fn build(&self, registry: &UpscalerRegistry) -> Result<Box<dyn ImageProcessor>, ImageError> {
        self.build_with(|spec| registry.get(spec))
    }

    pub fn build_with(
        &self,
        mut resolve_upscaler: impl FnMut(&UpscaleSpec) -> Result<Arc<Upscaler>, ImageError>,
    ) -> Result<Box<dyn ImageProcessor>, ImageError> {
        Ok(match self {
            Self::ResizeFit(p) => Box::new(p.clone()),
            Self::PadMultiple(p) => Box::new(p.clone()),
            Self::AlphaComposite(p) => Box::new(p.clone()),
            Self::Upscale(spec) => {
                Box::new(UpscaleProcessor::new(resolve_upscaler(spec)?, spec.run_options()))
            }
        })
    }
}

/// An ordered processor chain; frames stay on the device between stages.
#[derive(Default)]
pub struct ImagePipeline {
    pub processors: Vec<Box<dyn ImageProcessor>>,
}

impl ImagePipeline {
    pub fn new(processors: Vec<Box<dyn ImageProcessor>>) -> Self {
        Self { processors }
    }

    pub fn from_specs(specs: &[ProcessorSpec], registry: &UpscalerRegistry) -> Result<Self, ImageError> {
        Self::from_specs_with(specs, |spec| registry.get(spec))
    }

    pub fn from_specs_with(
        specs: &[ProcessorSpec],
        mut resolve_upscaler: impl FnMut(&UpscaleSpec) -> Result<Arc<Upscaler>, ImageError>,
    ) -> Result<Self, ImageError> {
        Ok(Self {
            processors: specs
                .iter()
                .map(|s| s.build_with(&mut resolve_upscaler))
                .collect::<Result<_, _>>()?,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.processors.is_empty()
    }

    pub fn run(&mut self, mut frame: ImageFrame, yield_fence: &mut dyn FnMut()) -> Result<ImageFrame, ImageError> {
        for p in &mut self.processors {
            frame = p
                .apply(frame, yield_fence)
                .map_err(|e| ImageError::Invalid(format!("{}: {e}", p.name())))?;
        }
        Ok(frame)
    }
}

/// Standalone upscale of encoded image bytes into encoded bytes, no files.
pub fn upscale_bytes(
    upscaler: &Upscaler,
    input: &[u8],
    options: &RunOptions,
    format: EncodeFormat,
    yield_fence: &mut dyn FnMut(),
) -> Result<(Vec<u8>, upscale::RunStats), ImageError> {
    let frame = ImageFrame::decode(input)?;
    let (out, stats) = upscaler.run(frame, options, yield_fence)?;
    Ok((out.encode(format, 0.92)?, stats))
}

// ----------------------------------------------------------- ImageJobSpec

/// An image supplied to a job: a local path, an uploaded asset, or bytes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum ImageInput {
    Path { path: PathBuf },
    Asset { id: String },
    #[serde(skip)]
    Bytes { data: Arc<Vec<u8>> },
}

/// Single-channel edit mask: `0 = keep`, `1 = may change`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaskInput {
    pub image: ImageInput,
    /// Interpret the source inverted (white = keep), as some UIs export.
    #[serde(default)]
    pub invert: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceRole {
    Style,
    Subject,
    Identity,
    Composition,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReferenceImage {
    pub image: ImageInput,
    pub role: ReferenceRole,
    #[serde(default = "one")]
    pub weight: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlKind {
    Canny,
    Depth,
    Pose,
    Scribble,
    Segmentation,
    Tile,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlInput {
    pub kind: ControlKind,
    pub image: ImageInput,
    #[serde(default = "one")]
    pub strength: f32,
}

fn one() -> f32 {
    1.0
}

/// The single canonical synthesis stage. Text-to-image leaves every image
/// slot empty; an edit sets `base` (and optionally `mask`); image-to-image
/// sets `base` + `strength`. Processors run before conditioning (`pre`, on
/// supplied images) and after decoding (`post`, on each output frame).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageJobSpec {
    pub model: String,
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub base: Option<ImageInput>,
    #[serde(default)]
    pub mask: Option<MaskInput>,
    #[serde(default)]
    pub references: Vec<ReferenceImage>,
    #[serde(default)]
    pub controls: Vec<ControlInput>,
    #[serde(default)]
    pub strength: Option<f32>,
    pub size: ImageSizeSpec,
    #[serde(default)]
    pub loras: Vec<MossLoraLayer>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default = "one_image")]
    pub count: u32,
    #[serde(default)]
    pub pre_processors: Vec<ProcessorSpec>,
    #[serde(default)]
    pub post_processors: Vec<ProcessorSpec>,
}

fn one_image() -> u32 {
    1
}

/// The canonical generate job contract (`/v1/images/edits` normalises into it).
pub type GenerateJob = ImageJobSpec;

impl ImageJobSpec {
    pub fn text_to_image(model: impl Into<String>, prompt: impl Into<String>, size: ImageSizeSpec) -> Self {
        Self {
            model: model.into(),
            prompt: prompt.into(),
            negative_prompt: None,
            base: None,
            mask: None,
            references: Vec::new(),
            controls: Vec::new(),
            strength: None,
            size,
            loras: Vec::new(),
            seed: None,
            count: 1,
            pre_processors: Vec::new(),
            post_processors: Vec::new(),
        }
    }

    /// Normalises an edit request into a generate job with a `base`.
    pub fn edit(
        model: impl Into<String>,
        prompt: impl Into<String>,
        base: ImageInput,
        mask: Option<MaskInput>,
        size: ImageSizeSpec,
    ) -> Self {
        Self { base: Some(base), mask, ..Self::text_to_image(model, prompt, size) }
    }

    /// The conditioning slots this job uses.
    pub fn slots(&self) -> Vec<Slot> {
        let mut v = Vec::new();
        if self.negative_prompt.is_some() {
            v.push(Slot::NegativePrompt);
        }
        if self.base.is_some() {
            v.push(Slot::Base);
        }
        if self.mask.is_some() {
            v.push(Slot::Mask);
        }
        if !self.references.is_empty() {
            v.push(Slot::References);
        }
        if !self.controls.is_empty() {
            v.push(Slot::Controls);
        }
        if self.strength.is_some() {
            v.push(Slot::Strength);
        }
        if !self.loras.is_empty() {
            v.push(Slot::Loras);
        }
        if !self.pre_processors.is_empty() {
            v.push(Slot::PreProcessors);
        }
        v
    }

    pub fn pixels(&self, caps: &ModelCapabilities) -> Result<(u32, u32), CapabilityError> {
        let (w, h) = match self.size {
            ImageSizeSpec::Exact { width, height } => (width, height),
            ImageSizeSpec::MaxArea { max_pixels } => {
                let side = (f64::from(max_pixels).sqrt() as u32 / caps.size_multiple.max(1)) * caps.size_multiple.max(1);
                (side, side)
            }
            ImageSizeSpec::AspectPreset { num, den, max_side } => {
                if num == 0 || den == 0 {
                    return Err(CapabilityError::invalid("size", "aspect ratio terms must be positive"));
                }
                let m = caps.size_multiple.max(1);
                let (n, d) = (u32::from(num), u32::from(den));
                let (w, h) = if n >= d { (max_side, max_side * d / n) } else { (max_side * n / d, max_side) };
                ((w / m) * m, (h / m) * m)
            }
        };
        Ok((w, h))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Slot {
    NegativePrompt,
    Base,
    Mask,
    References,
    Controls,
    Strength,
    Loras,
    PreProcessors,
}

/// Structured validation error (serialised as `{code, slot?, field?, message}`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum CapabilityError {
    UnsupportedSlot { model: String, slot: Slot, message: String },
    UnsupportedControl { model: String, kind: ControlKind, message: String },
    InvalidField { field: String, message: String },
}

impl CapabilityError {
    fn invalid(field: &str, message: impl Into<String>) -> Self {
        Self::InvalidField { field: field.into(), message: message.into() }
    }
}

impl fmt::Display for CapabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSlot { message, .. }
            | Self::UnsupportedControl { message, .. }
            | Self::InvalidField { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for CapabilityError {}

/// What a synthesis model accepts. New editing models (inpainting,
/// instruction edits, reference/control conditioning) only declare more here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub model: String,
    pub negative_prompt: bool,
    /// Image-to-image / instruction edit from a base image.
    pub base_image: bool,
    /// Masked inpainting (requires `base_image`).
    pub mask: bool,
    pub max_references: u32,
    pub reference_roles: Vec<ReferenceRole>,
    pub controls: Vec<ControlKind>,
    /// `strength` accepted (denoise amount for base-image jobs).
    pub strength: bool,
    pub loras: bool,
    pub max_loras: u32,
    pub min_side: u32,
    pub max_side: u32,
    pub max_pixels: u64,
    pub size_multiple: u32,
    pub max_count: u32,
}

impl ModelCapabilities {
    /// MOSS-Image: text-to-image with CFG negative prompt and static LoRA fusion.
    pub fn moss_image() -> Self {
        Self {
            model: "moss-image".into(),
            negative_prompt: true,
            base_image: false,
            mask: false,
            max_references: 0,
            reference_roles: Vec::new(),
            controls: Vec::new(),
            strength: false,
            loras: true,
            max_loras: 8,
            min_side: 256,
            max_side: 2048,
            max_pixels: 2048 * 2048,
            size_multiple: 16,
            max_count: 8,
        }
    }

    pub fn validate(&self, job: &ImageJobSpec) -> Result<(), CapabilityError> {
        let unsupported = |slot: Slot, what: &str| CapabilityError::UnsupportedSlot {
            model: self.model.clone(),
            slot,
            message: format!("model {} does not support {what}", self.model),
        };
        if job.prompt.trim().is_empty() && job.base.is_none() {
            return Err(CapabilityError::invalid("prompt", "a prompt is required for text-to-image"));
        }
        if job.negative_prompt.is_some() && !self.negative_prompt {
            return Err(unsupported(Slot::NegativePrompt, "negative prompts"));
        }
        if job.base.is_some() && !self.base_image {
            return Err(unsupported(Slot::Base, "base-image editing"));
        }
        if job.mask.is_some() {
            if job.base.is_none() {
                return Err(CapabilityError::invalid("mask", "a mask requires a base image"));
            }
            if !self.mask {
                return Err(unsupported(Slot::Mask, "masked inpainting"));
            }
        }
        if let Some(strength) = job.strength {
            if job.base.is_none() {
                return Err(CapabilityError::invalid("strength", "strength only applies to base-image jobs"));
            }
            if !self.strength {
                return Err(unsupported(Slot::Strength, "strength"));
            }
            if !(strength > 0.0 && strength <= 1.0) {
                return Err(CapabilityError::invalid("strength", "strength must be in (0, 1]"));
            }
        }
        if !job.references.is_empty() {
            if self.max_references == 0 {
                return Err(unsupported(Slot::References, "reference images"));
            }
            if job.references.len() > self.max_references as usize {
                return Err(CapabilityError::invalid(
                    "references",
                    format!("at most {} reference images", self.max_references),
                ));
            }
            if let Some(r) = job.references.iter().find(|r| !self.reference_roles.contains(&r.role)) {
                return Err(CapabilityError::invalid("references", format!("role {:?} is not supported", r.role)));
            }
        }
        for c in &job.controls {
            if !self.controls.contains(&c.kind) {
                return Err(CapabilityError::UnsupportedControl {
                    model: self.model.clone(),
                    kind: c.kind,
                    message: format!("model {} does not support {:?} control", self.model, c.kind),
                });
            }
            if !(0.0..=2.0).contains(&c.strength) {
                return Err(CapabilityError::invalid("controls", "control strength must be in [0, 2]"));
            }
        }
        if !job.loras.is_empty() {
            if !self.loras {
                return Err(unsupported(Slot::Loras, "LoRA adapters"));
            }
            if job.loras.len() > self.max_loras as usize {
                return Err(CapabilityError::invalid("loras", format!("at most {} LoRA adapters", self.max_loras)));
            }
            if job.loras.iter().any(|l| !l.scale.is_finite()) {
                return Err(CapabilityError::invalid("loras", "LoRA scale must be finite"));
            }
        }
        if !job.pre_processors.is_empty() && job.base.is_none() && job.references.is_empty() && job.controls.is_empty() {
            return Err(CapabilityError::invalid(
                "pre_processors",
                "pre-processors need a supplied image (base, reference or control)",
            ));
        }
        if job.count == 0 || job.count > self.max_count {
            return Err(CapabilityError::invalid("count", format!("count must be in 1..={}", self.max_count)));
        }
        let (w, h) = job.pixels(self)?;
        let m = self.size_multiple.max(1);
        if w < self.min_side || h < self.min_side || w > self.max_side || h > self.max_side {
            return Err(CapabilityError::invalid(
                "size",
                format!("{w}x{h} outside {}..={} per side", self.min_side, self.max_side),
            ));
        }
        if u64::from(w) * u64::from(h) > self.max_pixels {
            return Err(CapabilityError::invalid("size", format!("{w}x{h} exceeds {} pixels", self.max_pixels)));
        }
        if w % m != 0 || h % m != 0 {
            return Err(CapabilityError::invalid("size", format!("{w}x{h} must be a multiple of {m}")));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job() -> ImageJobSpec {
        ImageJobSpec::text_to_image("moss-image", "a lighthouse", ImageSizeSpec::Exact { width: 1024, height: 1024 })
    }

    #[test]
    fn moss_accepts_text_to_image_and_rejects_edit_slots() {
        let caps = ModelCapabilities::moss_image();
        let mut j = job();
        j.negative_prompt = Some("blurry".into());
        j.loras.push(MossLoraLayer { path: "style.safetensors".into(), scale: 0.8 });
        assert_eq!(caps.validate(&j), Ok(()));

        let edit = ImageJobSpec::edit(
            "moss-image",
            "make it night",
            ImageInput::Path { path: "in.png".into() },
            None,
            ImageSizeSpec::Exact { width: 1024, height: 1024 },
        );
        assert!(matches!(caps.validate(&edit), Err(CapabilityError::UnsupportedSlot { slot: Slot::Base, .. })));

        let mut j = job();
        j.controls.push(ControlInput { kind: ControlKind::Depth, image: ImageInput::Asset { id: "d".into() }, strength: 1.0 });
        assert!(matches!(caps.validate(&j), Err(CapabilityError::UnsupportedControl { kind: ControlKind::Depth, .. })));
    }

    #[test]
    fn slot_consistency_rules() {
        let mut caps = ModelCapabilities::moss_image();
        caps.base_image = true;
        caps.mask = true;
        caps.strength = true;
        let mut j = job();
        j.mask = Some(MaskInput { image: ImageInput::Asset { id: "m".into() }, invert: false });
        assert!(matches!(caps.validate(&j), Err(CapabilityError::InvalidField { ref field, .. }) if field == "mask"));
        j.base = Some(ImageInput::Asset { id: "b".into() });
        j.strength = Some(0.6);
        assert_eq!(caps.validate(&j), Ok(()));
        j.strength = Some(1.5);
        assert!(matches!(caps.validate(&j), Err(CapabilityError::InvalidField { ref field, .. }) if field == "strength"));

        let mut j = job();
        j.pre_processors.push(ProcessorSpec::PadMultiple(PadMultiple { multiple: 16 }));
        assert!(matches!(caps.validate(&j), Err(CapabilityError::InvalidField { ref field, .. }) if field == "pre_processors"));

        let mut j = job();
        j.size = ImageSizeSpec::Exact { width: 1000, height: 1024 };
        assert!(caps.validate(&j).is_err());
        j.size = ImageSizeSpec::AspectPreset { num: 16, den: 9, max_side: 1536 };
        assert_eq!(j.pixels(&caps).unwrap(), (1536, 864));
        assert_eq!(caps.validate(&j), Ok(()));
        j.size = ImageSizeSpec::MaxArea { max_pixels: 1_000_000 };
        assert_eq!(j.pixels(&caps).unwrap(), (992, 992));
    }

    #[test]
    fn job_json_round_trip_with_processors() {
        let json = serde_json::json!({
            "model": "moss-image",
            "prompt": "harbor at dusk",
            "size": {"mode": "exact", "width": 1024, "height": 768},
            "post_processors": [
                {"type": "upscale", "model": "real_esrgan_general_x4_v3", "weights": "/models/x4v3.pth", "tile_size": 256},
                {"type": "resize_fit", "max_width": 2048, "max_height": 2048}
            ]
        });
        let j: ImageJobSpec = serde_json::from_value(json).unwrap();
        assert_eq!(j.post_processors.len(), 2);
        assert!(matches!(&j.post_processors[0], ProcessorSpec::Upscale(u) if u.tile_size == 256 && !u.whole));
        let back: ImageJobSpec = serde_json::from_value(serde_json::to_value(&j).unwrap()).unwrap();
        assert_eq!(back, j);
        let err = CapabilityError::UnsupportedSlot { model: "m".into(), slot: Slot::Mask, message: "x".into() };
        assert_eq!(serde_json::to_value(&err).unwrap()["code"], "unsupported_slot");
    }

    #[test]
    fn resize_fit_targets() {
        let r = ResizeFit { max_width: 512, max_height: 512, upscale: false };
        assert_eq!(r.target(1024, 768), (512, 384));
        assert_eq!(r.target(300, 200), (300, 200));
        let r = ResizeFit { max_width: 512, max_height: 512, upscale: true };
        assert_eq!(r.target(300, 200), (512, 341));
    }
}
