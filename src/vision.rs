//! Flash-Next image encoding and chat-template placeholder expansion.

use std::ffi::{CStr, CString, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;

use serde_json::Value;

use crate::text::VisionSpan;

mod preprocess;
#[doc(hidden)]
pub use preprocess::vf_vision_patch_coordinates;

const VISION_START: u32 = 248053;
const VISION_END: u32 = 248054;
const IMAGE_PAD: u32 = 248056;
const VIDEO_PAD: u32 = 248057;
const MERGE_SIZE: usize = 2;
const ERROR_CAPACITY: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flavor {
    Qwen,
    Glm,
}

impl Flavor {
    fn tokens(self) -> (u32, u32, u32, u32) {
        match self {
            Self::Qwen => (VISION_START, IMAGE_PAD, VISION_END, VIDEO_PAD),
            Self::Glm => (154830, 154854, 154831, 154855),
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
    fn vf_vision_load(
        shard: *const c_char,
        output_width: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_vision_free(vision: *mut c_void);
    fn vf_vision_read_rgb(
        path: *const c_char,
        view: *mut RgbView,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn vf_vision_free_rgb(image: *mut c_void);
    fn vf_vision_encode_coords(
        vision: *const c_void,
        pixels: *const f32,
        pixel_count: usize,
        patch_y: *const i32,
        patch_x: *const i32,
        patch_count: usize,
        grid_h: u32,
        grid_w: u32,
        patch_extent: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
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

fn read_json(path: &Path) -> Result<Value, String> {
    let contents =
        std::fs::read(path).map_err(|error| format!("Read {}: {error}", path.display()))?;
    serde_json::from_slice(&contents).map_err(|error| format!("Parse {}: {error}", path.display()))
}

struct Processor {
    min_pixels: u64,
    max_pixels: u64,
    mean: [f32; 3],
    stddev: [f32; 3],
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
        })
    }
}

/// The BF16 vision tower loaded from the checkpoint.
pub struct Vision {
    handle: NonNull<c_void>,
    processor: Processor,
    output_width: usize,
    flavor: Flavor,
}

impl Vision {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let config = read_json(&model_dir.join("config.json"))?;
        let index = read_json(&model_dir.join("model.safetensors.index.json"))?;
        let weights = index["weight_map"]
            .as_object()
            .ok_or("Checkpoint index has no weight_map")?;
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
            let mut shards = std::collections::BTreeSet::new();
            for (key, value) in weights {
                if key.starts_with("model.visual.") {
                    let path = Path::new(value.as_str().ok_or("Invalid GLM vision shard path")?);
                    if !matches!(
                        path.components().collect::<Vec<_>>().as_slice(),
                        [std::path::Component::Normal(_)]
                    ) || path.extension().and_then(|ext| ext.to_str()) != Some("safetensors")
                    {
                        return Err("Invalid GLM vision shard path".into());
                    }
                    shards.insert(path);
                }
            }
            if shards.is_empty() {
                return Err("Checkpoint has no GLM vision tensors".into());
            }
            let paths = shards
                .iter()
                .map(|path| c_path(&model_dir.join(path)))
                .collect::<Result<Vec<_>, _>>()?;
            let pointers: Vec<_> = paths.iter().map(|path| path.as_ptr()).collect();
            let mut error = [0; ERROR_CAPACITY];
            let handle = unsafe {
                vf_glm_vision_load(
                    pointers.as_ptr(),
                    pointers.len(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            return Ok(Self {
                handle: NonNull::new(handle).ok_or_else(|| native_error(&error))?,
                processor,
                output_width: 4096,
                flavor: Flavor::Glm,
            });
        }
        let processor = Processor::load(model_dir)?;
        let output_width = match config["model_type"].as_str() {
            Some("qwen4_exp") => 2560,
            Some("qwen4_moe") => 2048,
            Some("qwen3_5") => 5120,
            _ => return Err("Unsupported vision checkpoint architecture".into()),
        };
        if config["vision_config"]["out_hidden_size"].as_u64() != Some(output_width as u64) {
            return Err("Unsupported vision output width".into());
        }
        let shard = weights
            .get("vision_tower.patch_embed.proj.weight")
            .and_then(Value::as_str)
            .ok_or("Checkpoint index has no Qwen vision tower")?;
        if weights
            .iter()
            .any(|(key, value)| key.starts_with("vision_tower.") && value.as_str() != Some(shard))
        {
            return Err("Qwen vision tensors must be in one checkpoint shard".into());
        }
        let shard = c_path(&model_dir.join(shard))?;
        let mut error = [0; ERROR_CAPACITY];
        let handle = unsafe {
            vf_vision_load(
                shard.as_ptr(),
                output_width as u32,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(Self {
            handle: NonNull::new(handle).ok_or_else(|| native_error(&error))?,
            processor,
            output_width,
            flavor: Flavor::Qwen,
        })
    }

    pub fn encode(&self, image_path: &Path) -> Result<ImageEmbedding, String> {
        let path = c_path(image_path)?;
        let image_error = |error| format!("{}: {error}", image_path.display());
        let prepared = {
            let image = DecodedImage::read(&path).map_err(image_error)?;
            preprocess::prepare(
                self.flavor,
                &self.processor,
                image.view.width as usize,
                image.view.height as usize,
                image.pixels(),
            )
            .map_err(image_error)?
        };
        let [height, width] = prepared.grid;
        let mut error = [0; ERROR_CAPACITY];
        let handle = unsafe {
            vf_vision_encode_coords(
                self.handle.as_ptr(),
                prepared.patches.as_ptr(),
                prepared.patches.len(),
                prepared.y.as_ptr(),
                prepared.x.as_ptr(),
                prepared.y.len(),
                height as u32,
                width as u32,
                prepared.patch_size as u32,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(ImageEmbedding {
            handle: NonNull::new(handle).ok_or_else(|| image_error(native_error(&error)))?,
            grid_thw: [1, height, width],
            output_width: self.output_width,
            flavor: self.flavor,
        })
    }
}

impl Drop for Vision {
    fn drop(&mut self) {
        unsafe { vf_vision_free(self.handle.as_ptr()) }
    }
}

/// Projected rows in the order of the merged image patches.
pub struct ImageEmbedding {
    handle: NonNull<c_void>,
    grid_thw: [usize; 3],
    output_width: usize,
    flavor: Flavor,
}

impl ImageEmbedding {
    pub fn rows(&self) -> usize {
        let [frames, height, width] = self.grid_thw;
        frames * (height / MERGE_SIZE) * (width / MERGE_SIZE)
    }

    /// Returns the temporal, height and width grid in unmerged patch units.
    pub fn grid_thw(&self) -> [usize; 3] {
        self.grid_thw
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
