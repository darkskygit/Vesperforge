//! Native Apple MLX / Metal Real-ESRGAN and Real-CUGAN super-resolution.
//!
//! Upscaling is a first-class operation: [`Upscaler`] loads any supported
//! checkpoint (`.safetensors`, PyTorch ZIP `.pth` or legacy `.pth`, read by
//! [`pth`] without Python) and runs on an [`ImageFrame`] that stays on the GPU.
//! The same object backs the `vesperforge upscale` CLI, the standalone API and
//! the `UpscaleProcessor` post-processor of the image pipeline
//! ([`crate::image_job`]).
//!
//! Tiling is exact by default: Real-ESRGAN synchronises the feature map after
//! every RRDB block with the exact receptive-field halo (equivalent to the
//! one-shot `15 * blocks + 4` feature-pixel halo, i.e. 349 px for 23 blocks),
//! and Real-CUGAN shares four global, non-overlapping SE statistics barriers
//! across tiles so tiled output equals a whole-image pass.

pub mod cli;
pub mod cugan;
pub mod esrgan;
pub mod pth;

use std::{
    ffi::c_void,
    fmt,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    ptr::NonNull,
};

use crate::image_job::{DeviceFrame, ImageError, ImageFrame};
use crate::protocol::UpscaleModelKind;

pub(crate) mod ffi {
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    pub struct VfUpscaleDesc {
        pub arch: i32,
        pub scale: i32,
        pub blocks: i32,
        pub features: i32,
        pub growth: i32,
        pub unshuffle: i32,
        pub pro: i32,
        pub fp32: i32,
    }

    #[repr(C)]
    pub struct VfTensor {
        pub name: *const c_char,
        pub data: *const f32,
        pub shape: *const i64,
        pub ndim: i32,
    }

    #[repr(C)]
    pub struct VfUpscaleRun {
        pub tiling: i32,
        pub tile: i32,
        pub halo: i32,
        pub clamp: i32,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    pub struct VfUpscaleStats {
        pub tiles: i64,
        pub yields: i64,
        pub se_barriers: i64,
        pub halo: i64,
    }

    #[repr(C)]
    pub struct VfFrame {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct VfUpscaler {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct VfUpscaleRunHandle {
        _private: [u8; 0],
    }

    pub const HOST_U8: i32 = 0;
    pub const HOST_F16: i32 = 1;
    pub const HOST_F32: i32 = 2;

    pub type VfYield = Option<unsafe extern "C" fn(*mut c_void)>;

    unsafe extern "C" {
        pub fn vf_upscaler_new(
            desc: *const VfUpscaleDesc,
            tensors: *const VfTensor,
            count: usize,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfUpscaler;
        pub fn vf_upscaler_free(model: *mut VfUpscaler);
        pub fn vf_upscaler_run(
            model: *const VfUpscaler,
            input: *const VfFrame,
            options: *const VfUpscaleRun,
            yield_fn: VfYield,
            user: *mut c_void,
            stats: *mut VfUpscaleStats,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfFrame;

        pub fn vf_upscaler_run_new(
            model: *const VfUpscaler,
            input: *const VfFrame,
            options: *const VfUpscaleRun,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfUpscaleRunHandle;
        pub fn vf_upscaler_run_step(
            handle: *mut VfUpscaleRunHandle,
            error: *mut c_char,
            capacity: usize,
        ) -> i32;
        pub fn vf_upscaler_run_take(
            handle: *mut VfUpscaleRunHandle,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfFrame;
        pub fn vf_upscaler_run_free(handle: *mut VfUpscaleRunHandle);

        pub fn vf_frame_from_host(
            data: *const c_void,
            host_type: i32,
            height: i32,
            width: i32,
            channels: i32,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfFrame;
        pub fn vf_frame_to_host(
            frame: *const VfFrame,
            host_type: i32,
            out: *mut c_void,
            bytes: usize,
            error: *mut c_char,
            capacity: usize,
        ) -> i32;
        pub fn vf_frame_info(frame: *const VfFrame, height: *mut i32, width: *mut i32, channels: *mut i32);
        pub fn vf_frame_free(frame: *mut VfFrame);
        pub fn vf_frame_resize(
            frame: *const VfFrame,
            height: i32,
            width: i32,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfFrame;
        pub fn vf_frame_pad(
            frame: *const VfFrame,
            top: i32,
            left: i32,
            bottom: i32,
            right: i32,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfFrame;
        pub fn vf_frame_crop(
            frame: *const VfFrame,
            top: i32,
            left: i32,
            height: i32,
            width: i32,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfFrame;
        pub fn vf_frame_composite(
            frame: *const VfFrame,
            r: f32,
            g: f32,
            b: f32,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfFrame;
        pub fn vf_frame_split_alpha(
            frame: *const VfFrame,
            rgb: *mut *mut VfFrame,
            alpha: *mut *mut VfFrame,
            error: *mut c_char,
            capacity: usize,
        ) -> i32;
        pub fn vf_frame_merge_alpha(
            rgb: *const VfFrame,
            alpha: *const VfFrame,
            error: *mut c_char,
            capacity: usize,
        ) -> *mut VfFrame;

        pub fn vf_image_decode(
            bytes: *const u8,
            len: usize,
            rgba: *mut *mut u8,
            width: *mut i32,
            height: *mut i32,
            has_alpha: *mut i32,
            error: *mut c_char,
            capacity: usize,
        ) -> i32;
        pub fn vf_image_encode(
            pixels: *const u8,
            width: i32,
            height: i32,
            channels: i32,
            format: *const c_char,
            quality: f32,
            out: *mut *mut u8,
            out_len: *mut usize,
            error: *mut c_char,
            capacity: usize,
        ) -> i32;
        pub fn vf_buffer_free(buffer: *mut c_void);

        pub fn vf_upscale_memory(active: *mut usize, peak: *mut usize, cache: *mut usize);
        pub fn vf_upscale_reset_peak();
    }

    /// Error buffer for one native call.
    pub struct ErrorBuf(pub [c_char; 1024]);

    impl ErrorBuf {
        pub fn new() -> Self {
            Self([0; 1024])
        }
        pub fn ptr(&mut self) -> *mut c_char {
            self.0.as_mut_ptr()
        }
        pub fn message(&self, fallback: &str) -> String {
            // SAFETY: the buffer is NUL-initialised and native code writes a
            // NUL-terminated message with snprintf.
            let text = unsafe { std::ffi::CStr::from_ptr(self.0.as_ptr()) }.to_string_lossy();
            if text.is_empty() { fallback.to_owned() } else { text.into_owned() }
        }
    }
}

#[derive(Debug)]
pub enum UpscaleError {
    Checkpoint(pth::PthError),
    Schema(String),
    Native(String),
    Image(String),
}

impl fmt::Display for UpscaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkpoint(e) => write!(f, "checkpoint: {e}"),
            Self::Schema(e) => write!(f, "weights: {e}"),
            Self::Native(e) => write!(f, "native: {e}"),
            Self::Image(e) => write!(f, "image: {e}"),
        }
    }
}

impl std::error::Error for UpscaleError {}

impl From<pth::PthError> for UpscaleError {
    fn from(e: pth::PthError) -> Self {
        Self::Checkpoint(e)
    }
}

impl From<ImageError> for UpscaleError {
    fn from(e: ImageError) -> Self {
        Self::Image(e.to_string())
    }
}

pub(crate) fn schema<T>(message: impl Into<String>) -> Result<T, UpscaleError> {
    Err(UpscaleError::Schema(message.into()))
}

/// Network topology recovered from a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Rrdb { blocks: u32, features: u32, growth: u32, unshuffle: u32 },
    Compact { convs: u32, features: u32, scale: u32 },
    Cugan { scale: u32, pro: bool },
}

impl Arch {
    /// Output scale per axis relative to the input image.
    pub fn scale(self) -> u32 {
        match self {
            Self::Rrdb { unshuffle, .. } => 4 / unshuffle,
            Self::Compact { scale, .. } => scale,
            Self::Cugan { scale, .. } => scale,
        }
    }

    pub fn family(self) -> &'static str {
        match self {
            Self::Rrdb { .. } => "Real-ESRGAN RRDBNet",
            Self::Compact { .. } => "Real-ESRGAN SRVGGNetCompact",
            Self::Cugan { pro: false, .. } => "Real-CUGAN UpCunet",
            Self::Cugan { pro: true, .. } => "Real-CUGAN Pro UpCunet",
        }
    }

    /// Input-pixel halo that makes one-shot halo tiling exact.
    pub fn exact_halo(self) -> u32 {
        match self {
            Self::Rrdb { blocks, unshuffle, .. } => (15 * blocks + 4) * unshuffle,
            Self::Compact { convs, .. } => convs + 2,
            Self::Cugan { scale: 2, .. } => 18,
            Self::Cugan { scale: 3, .. } => 14,
            Self::Cugan { .. } => 19,
        }
    }

    /// The registered product this topology corresponds to, if any.
    pub fn kind(self) -> Option<UpscaleModelKind> {
        use UpscaleModelKind as K;
        Some(match self {
            Self::Rrdb { blocks: 23, features: 64, growth: 32, unshuffle: 1 } => K::RealEsrganX4Plus,
            Self::Rrdb { blocks: 23, features: 64, growth: 32, unshuffle: 2 } => K::RealEsrganX2Plus,
            Self::Rrdb { blocks: 6, features: 64, growth: 32, unshuffle: 1 } => K::RealEsrganAnime6B,
            Self::Compact { convs: 32, features: 64, scale: 4 } => K::RealEsrganGeneralX4V3,
            Self::Cugan { scale: 2, pro: false } => K::RealCugan2x,
            Self::Cugan { scale: 3, pro: false } => K::RealCugan3x,
            Self::Cugan { scale: 4, pro: false } => K::RealCugan4x,
            Self::Cugan { scale: 2, pro: true } => K::RealCuganPro2x,
            Self::Cugan { scale: 3, pro: true } => K::RealCuganPro3x,
            _ => return None,
        })
    }
}

/// Parses `realesrgan-x4plus`-style CLI names and the serde snake_case names.
pub fn parse_kind(name: &str) -> Option<UpscaleModelKind> {
    use UpscaleModelKind as K;
    let key: String = name.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_ascii_lowercase();
    Some(match key.as_str() {
        "realesrganx4plus" => K::RealEsrganX4Plus,
        "realesrganx2plus" => K::RealEsrganX2Plus,
        "realesrganx4plusanime6b" | "realesrgananime6b" => K::RealEsrganAnime6B,
        "realesrgeneralx4v3" | "realesrgangeneralx4v3" => K::RealEsrganGeneralX4V3,
        "realcugan2x" | "cugan2x" | "up2x" => K::RealCugan2x,
        "realcugan3x" | "cugan3x" | "up3x" => K::RealCugan3x,
        "realcugan4x" | "cugan4x" | "up4x" => K::RealCugan4x,
        "realcuganpro2x" | "cuganpro2x" | "pro2x" => K::RealCuganPro2x,
        "realcuganpro3x" | "cuganpro3x" | "pro3x" => K::RealCuganPro3x,
        _ => return None,
    })
}

/// One tensor in canonical name / PyTorch layout, widened to FP32.
#[derive(Clone, Debug)]
pub struct CanonicalTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// A validated, canonically named weight set ready for the native engine.
#[derive(Clone, Debug)]
pub struct PreparedWeights {
    pub arch: Arch,
    pub tensors: Vec<CanonicalTensor>,
}

/// Recognises the architecture of a checkpoint, normalises its key names and
/// validates every tensor shape. `kind`, when given, must agree.
pub fn prepare(checkpoint: &pth::Checkpoint, kind: Option<UpscaleModelKind>) -> Result<PreparedWeights, UpscaleError> {
    let prepared = if checkpoint.tensors.contains_key("unet1.conv1.conv.0.weight") {
        cugan::prepare(checkpoint)?
    } else if esrgan::looks_compact(checkpoint) {
        esrgan::prepare_compact(checkpoint)?
    } else {
        esrgan::prepare_rrdb(checkpoint)?
    };
    if let Some(kind) = kind {
        if prepared.arch.kind() != Some(kind) {
            return schema(format!(
                "checkpoint is {} ({:?}), not the requested {kind:?}",
                prepared.arch.family(),
                prepared.arch
            ));
        }
    }
    Ok(prepared)
}

/// Load and prepare an upscaler checkpoint off the device thread when cooperative.
pub async fn prepare_path_io(
    path: std::path::PathBuf,
    kind: Option<UpscaleModelKind>,
    cooperative: bool,
) -> Result<PreparedWeights, UpscaleError> {
    let prepared = crate::text::load_io(cooperative, move |cancel| {
        if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "upscale load cancelled",
            ));
        }
        let result = (|| -> Result<PreparedWeights, UpscaleError> {
            let checkpoint = pth::load(&path)?;
            if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
                return Err(UpscaleError::Checkpoint(pth::PthError(
                    "upscale load cancelled".into(),
                )));
            }
            prepare(&checkpoint, kind)
        })();
        Ok(result)
    })
    .await
    .map_err(|err| UpscaleError::Checkpoint(pth::PthError(err.to_string())))?;
    prepared
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// Default: FP16 weights and activations (FP32 SE statistics/gates).
    #[default]
    Fp16,
    Fp32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tiling {
    /// Whole image in one pass (reference; memory grows with the image).
    Whole,
    /// Seam-free tiling identical to `Whole` (default).
    Exact,
    /// Independent tiles with the given input-pixel halo (approximate below
    /// the receptive field; CUGAN always keeps exact global SE statistics).
    Halo(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunOptions {
    pub tiling: Tiling,
    /// Core tile size in input pixels.
    pub tile: u32,
    pub clamp: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self { tiling: Tiling::Exact, tile: 512, clamp: true }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunStats {
    pub tiles: u64,
    pub yields: u64,
    pub se_barriers: u64,
    pub halo: u64,
}

impl From<&RunOptions> for ffi::VfUpscaleRun {
    fn from(options: &RunOptions) -> Self {
        let (tiling, halo) = match options.tiling {
            Tiling::Whole => (0, 0),
            Tiling::Exact => (1, 0),
            Tiling::Halo(h) => (2, h as i32),
        };
        Self {
            tiling,
            tile: options.tile.clamp(1, i32::MAX as u32) as i32,
            halo,
            clamp: i32::from(options.clamp),
        }
    }
}

pub type UpscaleOutput = ImageFrame;

/// A device-thread run. Dropping it between steps releases the current image
/// and intermediates without evaluating any remaining tiles.
pub struct UpscaleRunHandle {
    raw: NonNull<ffi::VfUpscaleRunHandle>,
    alpha: Option<DeviceFrame>,
}

impl UpscaleRunHandle {
    pub fn step(&mut self) -> Result<bool, UpscaleError> {
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: the handle is live and restricted to the creating thread.
        match unsafe { ffi::vf_upscaler_run_step(self.raw.as_ptr(), error.ptr(), 1024) } {
            1 => Ok(false),
            2 => Ok(true),
            _ => Err(UpscaleError::Native(error.message("upscale step failed"))),
        }
    }

    pub fn finish(self) -> Result<UpscaleOutput, UpscaleError> {
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: the handle is live. Native code rejects taking the result early.
        let raw = unsafe { ffi::vf_upscaler_run_take(self.raw.as_ptr(), error.ptr(), 1024) };
        let rgb = DeviceFrame::from_raw(raw)
            .ok_or_else(|| UpscaleError::Native(error.message("upscale finish failed")))?;
        let frame = if let Some(alpha) = &self.alpha {
            rgb.merge_alpha(&alpha.resize(rgb.width(), rgb.height())?)?
        } else {
            rgb
        };
        Ok(ImageFrame::from_device(frame))
    }
}

impl Drop for UpscaleRunHandle {
    fn drop(&mut self) {
        // SAFETY: the handle was allocated by run_new and is uniquely owned.
        unsafe { ffi::vf_upscaler_run_free(self.raw.as_ptr()) };
    }
}

/// A loaded super-resolution network resident on the GPU.
pub struct Upscaler {
    raw: NonNull<ffi::VfUpscaler>,
    arch: Arch,
    precision: Precision,
}

// SAFETY: the native model is immutable after loading; callers serialise GPU
// work through the single device coordinator.
unsafe impl Send for Upscaler {}
unsafe impl Sync for Upscaler {}

impl Drop for Upscaler {
    fn drop(&mut self) {
        // SAFETY: created by vf_upscaler_new and released exactly once.
        unsafe { ffi::vf_upscaler_free(self.raw.as_ptr()) };
    }
}

impl fmt::Debug for Upscaler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Upscaler").field("arch", &self.arch).field("precision", &self.precision).finish()
    }
}

impl Upscaler {
    pub fn load(path: &Path, kind: Option<UpscaleModelKind>, precision: Precision) -> Result<Self, UpscaleError> {
        let checkpoint = pth::load(path)?;
        Self::from_checkpoint(&checkpoint, kind, precision)
    }

    pub fn from_bytes(bytes: &[u8], kind: Option<UpscaleModelKind>, precision: Precision) -> Result<Self, UpscaleError> {
        let checkpoint = pth::load_bytes(bytes)?;
        Self::from_checkpoint(&checkpoint, kind, precision)
    }

    pub fn from_checkpoint(
        checkpoint: &pth::Checkpoint,
        kind: Option<UpscaleModelKind>,
        precision: Precision,
    ) -> Result<Self, UpscaleError> {
        Self::from_prepared(&prepare(checkpoint, kind)?, precision)
    }

    pub fn from_prepared(weights: &PreparedWeights, precision: Precision) -> Result<Self, UpscaleError> {
        let (arch, scale, blocks, features, growth, unshuffle, pro) = match weights.arch {
            Arch::Rrdb { blocks, features, growth, unshuffle } => (0, 4, blocks, features, growth, unshuffle, false),
            Arch::Compact { convs, features, scale } => (1, scale, convs, features, 0, 1, false),
            Arch::Cugan { scale, pro } => (2, scale, 0, 0, 0, 1, pro),
        };
        let desc = ffi::VfUpscaleDesc {
            arch,
            scale: scale as i32,
            blocks: blocks as i32,
            features: features as i32,
            growth: growth as i32,
            unshuffle: unshuffle as i32,
            pro: i32::from(pro),
            fp32: i32::from(precision == Precision::Fp32),
        };
        let names: Vec<std::ffi::CString> = weights
            .tensors
            .iter()
            .map(|t| std::ffi::CString::new(t.name.as_str()).map_err(|_| UpscaleError::Schema("NUL in name".into())))
            .collect::<Result<_, _>>()?;
        let shapes: Vec<Vec<i64>> =
            weights.tensors.iter().map(|t| t.shape.iter().map(|&d| d as i64).collect()).collect();
        let views: Vec<ffi::VfTensor> = weights
            .tensors
            .iter()
            .zip(&names)
            .zip(&shapes)
            .map(|((t, name), shape)| ffi::VfTensor {
                name: name.as_ptr(),
                data: t.data.as_ptr(),
                shape: shape.as_ptr(),
                ndim: shape.len() as i32,
            })
            .collect();
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: all views point into live vectors for the duration of the call.
        let raw = unsafe { ffi::vf_upscaler_new(&desc, views.as_ptr(), views.len(), error.ptr(), 1024) };
        let raw = NonNull::new(raw).ok_or_else(|| UpscaleError::Native(error.message("model load failed")))?;
        Ok(Self { raw, arch: weights.arch, precision })
    }

    pub fn arch(&self) -> Arch {
        self.arch
    }

    pub fn scale(&self) -> u32 {
        self.arch.scale()
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Start a run on the device thread. A run retains its own model and input.
    pub fn start_run(&self, frame: ImageFrame, options: &RunOptions) -> Result<UpscaleRunHandle, UpscaleError> {
        let device = frame.into_device()?;
        let (rgb, alpha) = match device.channels() {
            3 => (device, None),
            4 => {
                let (rgb, alpha) = device.split_alpha()?;
                (rgb, Some(alpha))
            }
            channels => {
                return Err(UpscaleError::Image(format!("unsupported channel count {channels}")));
            }
        };
        let options = ffi::VfUpscaleRun::from(options);
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: the native run retains the model and frame data before returning.
        let raw = unsafe {
            ffi::vf_upscaler_run_new(self.raw.as_ptr(), rgb.raw(), &options, error.ptr(), 1024)
        };
        let raw = NonNull::new(raw).ok_or_else(|| UpscaleError::Native(error.message("upscale start failed")))?;
        Ok(UpscaleRunHandle { raw, alpha })
    }

    /// Upscales an RGB device frame. `yield_fence` runs after every GPU tile
    /// fence so a device coordinator can interleave other work.
    pub fn run_device(
        &self,
        input: &DeviceFrame,
        options: &RunOptions,
        yield_fence: &mut dyn FnMut(),
    ) -> Result<(DeviceFrame, RunStats), UpscaleError> {
        if input.channels() != 3 {
            return Err(UpscaleError::Image(format!("upscaler expects RGB, got {} channels", input.channels())));
        }
        let run = ffi::VfUpscaleRun::from(options);
        struct Hook<'a> {
            f: &'a mut dyn FnMut(),
            panicked: bool,
        }
        unsafe extern "C" fn trampoline(user: *mut c_void) {
            // SAFETY: `user` is the Hook below, alive for the native call.
            let hook = unsafe { &mut *user.cast::<Hook<'_>>() };
            if !hook.panicked && catch_unwind(AssertUnwindSafe(|| (hook.f)())).is_err() {
                hook.panicked = true;
            }
        }
        let mut hook = Hook { f: yield_fence, panicked: false };
        let mut stats = ffi::VfUpscaleStats::default();
        let mut error = ffi::ErrorBuf::new();
        // SAFETY: model/frame handles are live; hook outlives the call.
        let out = unsafe {
            ffi::vf_upscaler_run(
                self.raw.as_ptr(),
                input.raw(),
                &run,
                Some(trampoline),
                (&mut hook as *mut Hook<'_>).cast(),
                &mut stats,
                error.ptr(),
                1024,
            )
        };
        let out = DeviceFrame::from_raw(out).ok_or_else(|| UpscaleError::Native(error.message("upscale failed")))?;
        if hook.panicked {
            return Err(UpscaleError::Native("yield callback panicked".into()));
        }
        Ok((
            out,
            RunStats {
                tiles: stats.tiles as u64,
                yields: stats.yields as u64,
                se_barriers: stats.se_barriers as u64,
                halo: stats.halo as u64,
            },
        ))
    }

    /// Upscales any frame (moved to the GPU if needed). RGBA alpha is resized
    /// bilinearly and re-attached; the colour channels go through the network.
    pub fn run(
        &self,
        frame: ImageFrame,
        options: &RunOptions,
        yield_fence: &mut dyn FnMut(),
    ) -> Result<(ImageFrame, RunStats), UpscaleError> {
        let device = frame.into_device()?;
        let s = self.scale();
        if device.channels() == 4 {
            let (rgb, alpha) = device.split_alpha()?;
            let (rgb, stats) = self.run_device(&rgb, options, yield_fence)?;
            let alpha = alpha.resize(rgb.width(), rgb.height())?;
            return Ok((ImageFrame::from_device(rgb.merge_alpha(&alpha)?), stats));
        }
        if device.channels() != 3 {
            return Err(UpscaleError::Image(format!("unsupported channel count {}", device.channels())));
        }
        let (out, stats) = self.run_device(&device, options, yield_fence)?;
        debug_assert_eq!(out.width(), device.width() * s);
        Ok((ImageFrame::from_device(out), stats))
    }
}

/// The topology of a registered product.
pub fn arch_of(kind: UpscaleModelKind) -> Arch {
    use UpscaleModelKind as K;
    match kind {
        K::RealEsrganX4Plus => Arch::Rrdb { blocks: 23, features: 64, growth: 32, unshuffle: 1 },
        K::RealEsrganX2Plus => Arch::Rrdb { blocks: 23, features: 64, growth: 32, unshuffle: 2 },
        K::RealEsrganAnime6B => Arch::Rrdb { blocks: 6, features: 64, growth: 32, unshuffle: 1 },
        K::RealEsrganGeneralX4V3 => Arch::Compact { convs: 32, features: 64, scale: 4 },
        K::RealCugan2x => Arch::Cugan { scale: 2, pro: false },
        K::RealCugan3x => Arch::Cugan { scale: 3, pro: false },
        K::RealCugan4x => Arch::Cugan { scale: 4, pro: false },
        K::RealCuganPro2x => Arch::Cugan { scale: 2, pro: true },
        K::RealCuganPro3x => Arch::Cugan { scale: 3, pro: true },
    }
}

/// Every tensor of a topology in its canonical checkpoint names and
/// PyTorch shapes.
pub fn layout(arch: Arch) -> Vec<(String, Vec<usize>)> {
    match arch {
        Arch::Rrdb { blocks, features, growth, unshuffle } => {
            esrgan::rrdb_layout(blocks as usize, features as usize, growth as usize, unshuffle as usize)
        }
        Arch::Compact { convs, features, scale } => {
            esrgan::compact_layout(convs as usize, features as usize, scale as usize)
        }
        Arch::Cugan { scale, .. } => cugan::layout(scale),
    }
}

/// Deterministic random weights for a topology (fan-in scaled so FP16
/// activations stay in range). For tests, fixtures and the CLI self-test;
/// the result is a normal [`pth::Checkpoint`] that can be written in any of
/// the three containers.
pub fn synthetic_checkpoint(arch: Arch, seed: u64, dtype: pth::DType) -> pth::Checkpoint {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut checkpoint = pth::Checkpoint::default();
    for (name, shape) in layout(arch) {
        let n: usize = shape.iter().product();
        let values: Vec<f32> = if shape.len() == 4 {
            let transposed = matches!(
                name.as_str(),
                "unet1.conv2_up.weight" | "unet1.conv_bottom.weight" | "unet2.conv3_up.weight" | "unet2.conv4_up.weight"
            );
            let fan_in = if transposed { shape[0] } else { shape[1] * shape[2] * shape[3] };
            let a = 0.9 * (3.0 / fan_in as f64).sqrt();
            (0..n).map(|_| (next() * a) as f32).collect()
        } else if matches!(arch, Arch::Compact { .. }) && name.ends_with(".weight") {
            (0..n).map(|_| (0.2 + 0.05 * next()) as f32).collect()
        } else {
            (0..n).map(|_| (0.02 * next()) as f32).collect()
        };
        let data: Vec<u8> = match dtype {
            pth::DType::F16 => values.iter().flat_map(|&v| pth::f32_to_f16(v).to_le_bytes()).collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let dtype = if dtype == pth::DType::F16 { pth::DType::F16 } else { pth::DType::F32 };
        checkpoint.tensors.insert(name, pth::Tensor { dtype, shape, data });
    }
    if let Arch::Cugan { pro: true, .. } = arch {
        checkpoint.scalars.insert("pro".into(), 1);
    }
    checkpoint
}

/// MLX allocator telemetry in bytes: (active, peak, cache).
pub fn gpu_memory() -> (usize, usize, usize) {
    let (mut a, mut p, mut c) = (0, 0, 0);
    // SAFETY: plain out-parameters.
    unsafe { ffi::vf_upscale_memory(&mut a, &mut p, &mut c) };
    (a, p, c)
}

pub fn reset_peak_memory() {
    // SAFETY: no arguments.
    unsafe { ffi::vf_upscale_reset_peak() };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kind_names_and_halos() {
        assert_eq!(parse_kind("RealESRGAN_x4plus"), Some(UpscaleModelKind::RealEsrganX4Plus));
        assert_eq!(parse_kind("realesr-general-x4v3"), Some(UpscaleModelKind::RealEsrganGeneralX4V3));
        assert_eq!(parse_kind("real_cugan_pro3x"), Some(UpscaleModelKind::RealCuganPro3x));
        assert_eq!(parse_kind("RealESRGAN_x4plus_anime_6B"), Some(UpscaleModelKind::RealEsrganAnime6B));
        let x4 = Arch::Rrdb { blocks: 23, features: 64, growth: 32, unshuffle: 1 };
        assert_eq!(x4.exact_halo(), 349);
        assert_eq!(Arch::Rrdb { blocks: 6, features: 64, growth: 32, unshuffle: 1 }.exact_halo(), 94);
        assert_eq!(Arch::Rrdb { blocks: 23, features: 64, growth: 32, unshuffle: 2 }.exact_halo(), 698);
        assert_eq!(Arch::Compact { convs: 32, features: 64, scale: 4 }.exact_halo(), 34);
        assert_eq!(x4.kind(), Some(UpscaleModelKind::RealEsrganX4Plus));
        assert_eq!(Arch::Cugan { scale: 4, pro: true }.kind(), None);
    }
}
