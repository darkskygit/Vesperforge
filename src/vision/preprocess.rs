use std::borrow::Cow;

use super::{Flavor, MERGE_SIZE, Processor};

const CHANNELS: usize = 3;
const TEMPORAL_PATCH_SIZE: usize = 2;
const RESIZE_BITS: u32 = 22;

pub struct PreparedImage {
    pub patches: Vec<f32>,
    pub grid_t: usize,
    pub grid: [usize; 2],
    pub y: Vec<i32>,
    pub x: Vec<i32>,
    pub patch_size: usize,
}

struct RgbImage<'a> {
    width: usize,
    height: usize,
    pixels: Cow<'a, [u8]>,
}

impl RgbImage<'_> {
    fn resize(mut self, width: usize, height: usize) -> Self {
        if self.width != width {
            self = self.resize_axis(width, Axis::Horizontal);
        }
        if self.height != height {
            self = self.resize_axis(height, Axis::Vertical);
        }
        self
    }

    fn resize_axis(&self, size: usize, axis: Axis) -> Self {
        let (width, height, source, x_step, y_step) = match axis {
            Axis::Horizontal => (size, self.height, self.width, 1, 0),
            Axis::Vertical => (self.width, size, self.height, 0, 1),
        };
        let stride = self.width * CHANNELS;
        let step = x_step * CHANNELS + y_step * stride;
        let filters = filters_for(source, size);
        let mut pixels = vec![0; width * height * CHANNELS];
        for (y, row) in pixels.chunks_exact_mut(width * CHANNELS).enumerate() {
            for (x, pixel) in row.chunks_exact_mut(CHANNELS).enumerate() {
                let filter = &filters[x * x_step + y * y_step];
                let input = (y * x_step + filter.first * y_step) * stride
                    + (x * y_step + filter.first * x_step) * CHANNELS;
                for (channel, output) in pixel.iter_mut().enumerate() {
                    let mut value = 1 << (RESIZE_BITS - 1);
                    for (tap, &coefficient) in filter.coefficients.iter().enumerate() {
                        value += coefficient * i32::from(self.pixels[input + tap * step + channel]);
                    }
                    *output = (value >> RESIZE_BITS).clamp(0, 255) as u8;
                }
            }
        }
        Self {
            width,
            height,
            pixels: Cow::Owned(pixels),
        }
    }

    fn pad(self, width: usize, height: usize) -> Self {
        if self.width == width && self.height == height {
            return self;
        }
        let mut pixels = vec![0; width * height * CHANNELS];
        for (output, input) in pixels
            .chunks_exact_mut(width * CHANNELS)
            .zip(self.pixels.chunks_exact(self.width * CHANNELS))
        {
            output[..input.len()].copy_from_slice(input);
        }
        Self {
            width,
            height,
            pixels: Cow::Owned(pixels),
        }
    }
}

enum Axis {
    Horizontal,
    Vertical,
}

struct ResizeFilter {
    first: usize,
    coefficients: Vec<i32>,
}

fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    // Match contraction of the original polynomial on Apple silicon.
    if x < 1.0 {
        (x.mul_add(1.5, -2.5) * x).mul_add(x, 1.0)
    } else if x < 2.0 {
        x.mul_add(-0.5, 2.5).mul_add(x, -4.0).mul_add(x, 2.0)
    } else {
        0.0
    }
}

fn filters_for(source: usize, destination: usize) -> Vec<ResizeFilter> {
    let scale = source as f64 / destination as f64;
    let filter_scale = scale.max(1.0);
    let radius = 2.0 * filter_scale;
    (0..destination)
        .map(|index| {
            let center = (index as f64 + 0.5) * scale;
            let first = (center - radius + 0.5).max(0.0) as usize;
            let last = (center + radius + 0.5).min(source as f64) as usize;
            let weights: Vec<_> = (first..last)
                .map(|tap| bicubic((tap as f64 - center + 0.5) / filter_scale))
                .collect();
            let sum = weights.iter().sum::<f64>();
            // Quantize each pass like the 8-bit bicubic reference.
            let coefficients = weights
                .iter()
                .map(|weight| (weight * f64::from(1 << RESIZE_BITS) / sum).round() as i32)
                .collect();
            ResizeFilter {
                first,
                coefficients,
            }
        })
        .collect()
}

fn qwen_dimensions(
    width: usize,
    height: usize,
    processor: &Processor,
    factor: usize,
) -> Result<(usize, usize), String> {
    if width.max(height) as f64 / width.min(height) as f64 > 200.0 {
        return Err("Image aspect ratio exceeds 200:1".into());
    }
    let factor_float = factor as f64;
    let min_pixels = processor.min_pixels as f64;
    let max_pixels = processor.max_pixels as f64;
    let area = width as f64 * height as f64;
    let mut w = (width as f64 / factor_float).round_ties_even();
    let mut h = (height as f64 / factor_float).round_ties_even();
    let rounded = w * h * factor_float * factor_float;
    if rounded > max_pixels {
        let scale = (max_pixels / area).sqrt() / factor_float;
        w = (width as f64 * scale).floor().max(1.0);
        h = (height as f64 * scale).floor().max(1.0);
    } else if rounded < min_pixels {
        let scale = (min_pixels / area).sqrt() / factor_float;
        w = (width as f64 * scale).ceil();
        h = (height as f64 * scale).ceil();
    }
    Ok((w as usize * factor, h as usize * factor))
}

fn glm_dimensions(
    width: usize,
    height: usize,
    processor: &Processor,
    alignment: usize,
) -> ((usize, usize), (usize, usize)) {
    let area = height as f64 * width as f64;
    let min_pixels = processor.min_pixels as usize;
    let max_pixels = processor.max_pixels as usize;
    let align = |size: usize| size.div_ceil(alignment) * alignment;
    let (mut target_w, mut target_h) = (align(width), align(height));
    if target_w * target_h < min_pixels {
        let scale = (min_pixels as f64 / area).sqrt();
        target_w = align(((width as f64 * scale).ceil() as usize).max(1));
        target_h = align(((height as f64 * scale).ceil() as usize).max(1));
    }
    if target_w * target_h > max_pixels {
        let (mut low, mut high) = (1, height);
        (target_w, target_h) = (alignment, alignment);
        while low <= high {
            let h = (low + high) / 2;
            let w = (width * h / height).max(1);
            if align(h) * align(w) <= max_pixels {
                (target_w, target_h) = (align(w), align(h));
                low = h + 1;
            } else {
                high = h - 1;
            }
        }
    }
    let mut scale = (target_h as f64 / height as f64).min(target_w as f64 / width as f64);
    if area >= min_pixels as f64 {
        scale = scale.min(1.0);
    }
    let content_w = ((width as f64 * scale).floor() as usize).clamp(1, target_w);
    let content_h = ((height as f64 * scale).floor() as usize).clamp(1, target_h);
    ((content_w, content_h), (target_w, target_h))
}

const INKLING2_CELL: usize = 40;
const INKLING2_DEFAULT_MAX_TOKENS: usize = 1280;
const DEEPSEEK41_PATCH: usize = 14;
const DEEPSEEK41_DOWNSAMPLE: usize = 3;

pub(super) fn deepseek41_tokens(n_vit_h: usize, n_vit_w: usize) -> usize {
    n_vit_h.div_ceil(DEEPSEEK41_DOWNSAMPLE) * (n_vit_w.div_ceil(DEEPSEEK41_DOWNSAMPLE) + 1) + 2
}

pub(super) fn deepseek41_plan_grid(
    orig_w: usize,
    orig_h: usize,
    min_pixels: u64,
    max_tokens: usize,
    max_wh_ratio: Option<f64>,
) -> (usize, usize) {
    let cap = max_tokens.max(4);
    let mut w = orig_w.max(1);
    let mut h = orig_h.max(1);
    if let Some(ratio_cap) = max_wh_ratio
        && (w as f64) > (h as f64) * ratio_cap
    {
        w = ((h as f64) * ratio_cap) as usize;
        w = w.max(1);
    }
    if min_pixels > 0 && (w as u64).saturating_mul(h as u64) < min_pixels {
        let ratio = (min_pixels as f64 / (w as f64 * h as f64)).sqrt();
        w = ((w as f64 * ratio) as usize).max(1);
        h = ((h as f64 * ratio) as usize).max(1);
        w = w.div_ceil(DEEPSEEK41_PATCH) * DEEPSEEK41_PATCH;
        h = h.div_ceil(DEEPSEEK41_PATCH) * DEEPSEEK41_PATCH;
    }
    let ceil_w = w.div_ceil(DEEPSEEK41_PATCH);
    let ceil_h = h.div_ceil(DEEPSEEK41_PATCH);
    if deepseek41_tokens(ceil_h, ceil_w) <= cap {
        return (ceil_h, ceil_w);
    }
    // Closed-form solve_resize_ratio aligned with processing_deepseek_v41.py:71-160.
    let wf = w as f64;
    let hf = h as f64;
    let r = hf / wf;
    let max_w_float = ((cap - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let (target_h, target_w) = if max_w_float < 1.0 {
        (((cap - 2) / 2).max(1) * 42, 42usize)
    } else if max_h_float < 1.0 {
        (42usize, cap.saturating_sub(3).max(1) * 42)
    } else {
        let beta = (max_w_float.floor() * 42.0 / wf).min(max_h_float.floor() * 42.0 / hf);
        let new_h = (((hf * beta / DEEPSEEK41_PATCH as f64).floor() as usize) * DEEPSEEK41_PATCH)
            .max(DEEPSEEK41_PATCH);
        let new_w = (((wf * beta / DEEPSEEK41_PATCH as f64).floor() as usize) * DEEPSEEK41_PATCH)
            .max(DEEPSEEK41_PATCH);
        (new_h, new_w)
    };
    let mut n_vit_h = (target_h / DEEPSEEK41_PATCH).max(1);
    let mut n_vit_w = (target_w / DEEPSEEK41_PATCH).max(1);
    while deepseek41_tokens(n_vit_h, n_vit_w) > cap {
        if n_vit_w >= n_vit_h && n_vit_w > 1 {
            n_vit_w -= 1;
        } else if n_vit_h > 1 {
            n_vit_h -= 1;
        } else {
            break;
        }
    }
    (n_vit_h, n_vit_w)
}

fn pad_center_gray(image: RgbImage<'_>, target_w: usize, target_h: usize) -> RgbImage<'static> {
    let mut canvas = vec![127u8; target_w * target_h * CHANNELS];
    let pad_x = (target_w.saturating_sub(image.width) as f64 * 0.5).round_ties_even() as usize;
    let pad_y = (target_h.saturating_sub(image.height) as f64 * 0.5).round_ties_even() as usize;
    let copy_w = image.width.min(target_w.saturating_sub(pad_x));
    let copy_h = image.height.min(target_h.saturating_sub(pad_y));
    for y in 0..copy_h {
        let src_start = y * image.width * CHANNELS;
        let dst_start = ((pad_y + y) * target_w + pad_x) * CHANNELS;
        canvas[dst_start..dst_start + copy_w * CHANNELS]
            .copy_from_slice(&image.pixels[src_start..src_start + copy_w * CHANNELS]);
    }
    RgbImage {
        width: target_w,
        height: target_h,
        pixels: Cow::Owned(canvas),
    }
}

fn resize_deepseek41(
    image: RgbImage<'_>,
    processor: &Processor,
    max_tokens_override: Option<usize>,
) -> RgbImage<'static> {
    let orig_w = image.width;
    let orig_h = image.height;
    let cap = max_tokens_override
        .map_or(processor.max_image_tokens, |limit| limit.min(processor.max_image_tokens));
    let (n_vit_h, n_vit_w) = deepseek41_plan_grid(
        orig_w,
        orig_h,
        processor.min_pixels,
        cap,
        processor.max_wh_ratio,
    );
    let best_w = n_vit_w * DEEPSEEK41_PATCH;
    let best_h = n_vit_h * DEEPSEEK41_PATCH;
    if let Some(ratio_cap) = processor.max_wh_ratio
        && (orig_w as f64) >= (orig_h as f64) * ratio_cap
    {
        let direct = image.resize(best_w, best_h);
        return RgbImage {
            width: direct.width,
            height: direct.height,
            pixels: Cow::Owned(direct.pixels.into_owned()),
        };
    }
    let scale = (best_w as f64 / orig_w as f64).min(best_h as f64 / orig_h as f64);
    let resized_w = ((orig_w as f64 * scale).round_ties_even() as usize).clamp(1, best_w);
    let resized_h = ((orig_h as f64 * scale).round_ties_even() as usize).clamp(1, best_h);
    pad_center_gray(image.resize(resized_w, resized_h), best_w, best_h)
}

pub(super) fn pack_deepseek41(
    width: usize,
    height: usize,
    pixels: &[u8],
    processor: &Processor,
) -> PreparedImage {
    let n_vit_h = height / DEEPSEEK41_PATCH;
    let n_vit_w = width / DEEPSEEK41_PATCH;
    let count = n_vit_h * n_vit_w;
    let mut patches = Vec::with_capacity(count * CHANNELS * DEEPSEEK41_PATCH * DEEPSEEK41_PATCH);
    for py in 0..n_vit_h {
        for px in 0..n_vit_w {
            for ch in 0..CHANNELS {
                for dy in 0..DEEPSEEK41_PATCH {
                    let y = py * DEEPSEEK41_PATCH + dy;
                    for dx in 0..DEEPSEEK41_PATCH {
                        let x = px * DEEPSEEK41_PATCH + dx;
                        let sample = pixels[(y * width + x) * CHANNELS + ch];
                        let value = f32::from(sample) * processor.rescale_factor;
                        patches.push((value - processor.mean[ch]) / processor.stddev[ch]);
                    }
                }
            }
        }
    }
    PreparedImage {
        patches,
        grid_t: 1,
        grid: [n_vit_h, n_vit_w],
        y: Vec::new(),
        x: Vec::new(),
        patch_size: DEEPSEEK41_PATCH,
    }
}

pub(super) fn inkling2_dimensions(
    width: usize,
    height: usize,
    max_tokens: usize,
) -> ((usize, usize), (usize, usize)) {
    let cap = max_tokens.max(1);
    let (mut w, mut h) = (width.max(1), height.max(1));
    let rows = h.div_ceil(INKLING2_CELL);
    let cols = w.div_ceil(INKLING2_CELL);
    if rows.saturating_mul(cols) > cap {
        let scale = (cap as f64 / (rows as f64 * cols as f64)).sqrt();
        w = ((w as f64 * scale).floor() as usize).max(1);
        h = ((h as f64 * scale).floor() as usize).max(1);
        while h.div_ceil(INKLING2_CELL).saturating_mul(w.div_ceil(INKLING2_CELL)) > cap {
            let r = h.div_ceil(INKLING2_CELL);
            let c = w.div_ceil(INKLING2_CELL);
            if c >= r && w > INKLING2_CELL {
                w = (c - 1) * INKLING2_CELL;
            } else if h > INKLING2_CELL {
                h = (r - 1) * INKLING2_CELL;
            } else if w > 1 {
                w = 1;
            } else {
                h = 1;
            }
        }
    }
    ((w, h), (h.div_ceil(INKLING2_CELL), w.div_ceil(INKLING2_CELL)))
}

pub(super) fn pack_inkling2(
    width: usize,
    height: usize,
    pixels: &[u8],
    processor: &Processor,
) -> PreparedImage {
    let rows = height.div_ceil(INKLING2_CELL);
    let cols = width.div_ceil(INKLING2_CELL);
    let count = rows * cols;
    let pad = [
        ((-1.0f32 * processor.rescale_factor) - processor.mean[0]) / processor.stddev[0],
        ((-1.0f32 * processor.rescale_factor) - processor.mean[1]) / processor.stddev[1],
        ((-1.0f32 * processor.rescale_factor) - processor.mean[2]) / processor.stddev[2],
    ];
    let mut patches = vec![0.0f32; count * INKLING2_CELL * INKLING2_CELL * CHANNELS];
    for px in patches.chunks_exact_mut(CHANNELS) {
        px.copy_from_slice(&pad);
    }
    for r in 0..rows {
        for c in 0..cols {
            let cell_base = (r * cols + c) * INKLING2_CELL * INKLING2_CELL * CHANNELS;
            for dy in 0..INKLING2_CELL {
                let y = r * INKLING2_CELL + dy;
                if y >= height {
                    break;
                }
                for dx in 0..INKLING2_CELL {
                    let x = c * INKLING2_CELL + dx;
                    if x >= width {
                        break;
                    }
                    let src = (y * width + x) * CHANNELS;
                    let dst = cell_base + (dy * INKLING2_CELL + dx) * CHANNELS;
                    for ch in 0..CHANNELS {
                        let value = f32::from(pixels[src + ch]) * processor.rescale_factor;
                        patches[dst + ch] = (value - processor.mean[ch]) / processor.stddev[ch];
                    }
                }
            }
        }
    }
    PreparedImage {
        patches,
        grid_t: 1,
        grid: [rows * MERGE_SIZE, cols * MERGE_SIZE],
        y: Vec::new(),
        x: Vec::new(),
        patch_size: 20,
    }
}

fn fill_patch_coordinates(grid_h: usize, grid_w: usize, rows: &mut [i32], columns: &mut [i32]) {
    let mut index = 0;
    for block_y in (0..grid_h).step_by(MERGE_SIZE) {
        for block_x in (0..grid_w).step_by(MERGE_SIZE) {
            for dy in 0..MERGE_SIZE {
                for dx in 0..MERGE_SIZE {
                    rows[index] = (block_y + dy) as i32;
                    columns[index] = (block_x + dx) as i32;
                    index += 1;
                }
            }
        }
    }
}

/// C-ABI helper used by legacy 7-argument `vf_vision_encode` callers so
/// 2x2 merged patch coordinates have a single Rust implementation.
///
/// # Safety
/// When `patch_count > 0`, `patch_y` and `patch_x` must each point to
/// writable storage for `patch_count` `i32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vf_vision_patch_coordinates(
    grid_h: u32,
    grid_w: u32,
    patch_y: *mut i32,
    patch_x: *mut i32,
    patch_count: usize,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let h = grid_h as usize;
        let w = grid_w as usize;
        if h == 0
            || w == 0
            || h % MERGE_SIZE != 0
            || w % MERGE_SIZE != 0
            || h > i32::MAX as usize
            || w > i32::MAX as usize
            || h.checked_mul(w) != Some(patch_count)
            || patch_y.is_null()
            || patch_x.is_null()
        {
            return false;
        }
        // SAFETY: Validated non-null writable buffers of length patch_count.
        let (rows, columns) = unsafe {
            (
                std::slice::from_raw_parts_mut(patch_y, patch_count),
                std::slice::from_raw_parts_mut(patch_x, patch_count),
            )
        };
        fill_patch_coordinates(h, w, rows, columns);
        true
    }))
    .unwrap_or(false)
}

fn pack(image: &RgbImage<'_>, patch_size: usize, processor: &Processor) -> PreparedImage {
    let grid = [image.height / patch_size, image.width / patch_size];
    let patch_count = grid[0] * grid[1];
    let mut patches = Vec::with_capacity(image.pixels.len() * TEMPORAL_PATCH_SIZE);
    let mut rows = vec![0; patch_count];
    let mut columns = vec![0; patch_count];
    fill_patch_coordinates(grid[0], grid[1], &mut rows, &mut columns);
    // Visit merged blocks in text-token order, then patches in row-major order.
    for block_y in (0..grid[0]).step_by(MERGE_SIZE) {
        for block_x in (0..grid[1]).step_by(MERGE_SIZE) {
            for dy in 0..MERGE_SIZE {
                for dx in 0..MERGE_SIZE {
                    let x = (block_x + dx) * patch_size;
                    let y = (block_y + dy) * patch_size;
                    for _ in 0..TEMPORAL_PATCH_SIZE {
                        for row in y..y + patch_size {
                            let start = (row * image.width + x) * CHANNELS;
                            let end = start + patch_size * CHANNELS;
                            for pixel in image.pixels[start..end].chunks_exact(CHANNELS) {
                                for (channel, &sample) in pixel.iter().enumerate() {
                                    let value = f32::from(sample) * (1.0 / 255.0);
                                    patches.push(
                                        (value - processor.mean[channel])
                                            / processor.stddev[channel],
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    PreparedImage {
        patches,
        grid_t: 1,
        grid,
        y: rows,
        x: columns,
        patch_size,
    }
}

pub(super) fn resize_to_exact(
    width: usize,
    height: usize,
    pixels: &[u8],
    target_width: usize,
    target_height: usize,
) -> Vec<u8> {
    let image = RgbImage {
        width,
        height,
        pixels: Cow::Borrowed(pixels),
    };
    image.resize(target_width, target_height).pixels.into_owned()
}

pub(super) fn pack_video_frames(
    width: usize,
    height: usize,
    frames: &[&[u8]],
    patch_size: usize,
    processor: &Processor,
) -> Result<PreparedImage, String> {
    if frames.is_empty() {
        return Err("Video requires at least one frame".into());
    }
    let align = patch_size * MERGE_SIZE;
    if width == 0 || height == 0 || !width.is_multiple_of(align) || !height.is_multiple_of(align) {
        return Err("Video frame dimensions must be aligned to patch_size * merge_size".into());
    }
    let expected_frame_bytes = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(CHANNELS))
        .ok_or_else(|| "Video frame byte size overflow".to_owned())?;
    for frame in frames {
        if frame.len() != expected_frame_bytes {
            return Err("Video frame RGB buffer length mismatch".into());
        }
    }
    let grid = [height / patch_size, width / patch_size];
    let frame_patches = grid[0] * grid[1];
    let grid_t = frames.len().div_ceil(TEMPORAL_PATCH_SIZE);
    let total_patches = grid_t
        .checked_mul(frame_patches)
        .ok_or_else(|| "Video patch count overflow".to_owned())?;
    let mut base_y = vec![0; frame_patches];
    let mut base_x = vec![0; frame_patches];
    fill_patch_coordinates(grid[0], grid[1], &mut base_y, &mut base_x);
    let mut rows = Vec::with_capacity(total_patches);
    let mut columns = Vec::with_capacity(total_patches);
    for _ in 0..grid_t {
        rows.extend_from_slice(&base_y);
        columns.extend_from_slice(&base_x);
    }
    let mut patches = Vec::with_capacity(
        total_patches * TEMPORAL_PATCH_SIZE * patch_size * patch_size * CHANNELS,
    );
    for t in 0..grid_t {
        let f0 = frames[2 * t];
        let f1 = frames[(2 * t + 1).min(frames.len() - 1)];
        for block_y in (0..grid[0]).step_by(MERGE_SIZE) {
            for block_x in (0..grid[1]).step_by(MERGE_SIZE) {
                for dy in 0..MERGE_SIZE {
                    for dx in 0..MERGE_SIZE {
                        let x = (block_x + dx) * patch_size;
                        let y = (block_y + dy) * patch_size;
                        for frame in [f0, f1] {
                            for row in y..y + patch_size {
                                let start = (row * width + x) * CHANNELS;
                                let end = start + patch_size * CHANNELS;
                                for pixel in frame[start..end].chunks_exact(CHANNELS) {
                                    for (channel, &sample) in pixel.iter().enumerate() {
                                        let value = f32::from(sample) * (1.0 / 255.0);
                                        patches.push(
                                            (value - processor.mean[channel])
                                                / processor.stddev[channel],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(PreparedImage {
        patches,
        grid_t,
        grid,
        y: rows,
        x: columns,
        patch_size,
    })
}

pub(super) fn target_dimensions(
    flavor: Flavor,
    processor: &Processor,
    width: usize,
    height: usize,
) -> Result<(usize, usize, usize), String> {
    if width == 0 || height == 0 {
        return Err("Image dimensions must be non-zero".into());
    }
    match flavor {
        Flavor::Qwen | Flavor::Bailing => {
            let patch_size = 16;
            let (w, h) = qwen_dimensions(width, height, processor, patch_size * MERGE_SIZE)?;
            Ok((w, h, patch_size))
        }
        Flavor::Glm => {
            let patch_size = 14;
            let (_, (target_w, target_h)) =
                glm_dimensions(width, height, processor, patch_size * MERGE_SIZE);
            Ok((target_w, target_h, patch_size))
        }
        Flavor::Inkling2 => {
            let patch_size = 20;
            let max_tokens = (processor.max_pixels as usize / (INKLING2_CELL * INKLING2_CELL))
                .clamp(1, INKLING2_DEFAULT_MAX_TOKENS);
            let (_, (rows, cols)) = inkling2_dimensions(width, height, max_tokens);
            Ok((cols * INKLING2_CELL, rows * INKLING2_CELL, patch_size))
        }
        Flavor::DeepSeek41 => {
            let (n_vit_h, n_vit_w) = deepseek41_plan_grid(
                width,
                height,
                processor.min_pixels,
                processor.max_image_tokens,
                processor.max_wh_ratio,
            );
            Ok((
                n_vit_w * DEEPSEEK41_PATCH,
                n_vit_h * DEEPSEEK41_PATCH,
                DEEPSEEK41_PATCH,
            ))
        }
    }
}

pub(super) fn resize_for_model(
    flavor: Flavor,
    processor: &Processor,
    width: usize,
    height: usize,
    pixels: &[u8],
    max_tokens_override: Option<usize>,
) -> Result<(usize, usize, usize, Vec<u8>), String> {
    let expected = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(CHANNELS))
        .ok_or("Image dimensions overflow RGB buffer length")?;
    if width == 0 || height == 0 || pixels.len() != expected {
        return Err("Invalid RGB image dimensions or buffer length".into());
    }
    let mut effective = processor.clone();
    if let Some(max_tokens) = max_tokens_override {
        let unit = flavor.patch_size() * MERGE_SIZE;
        let cap_pixels = (max_tokens as u64).saturating_mul((unit * unit) as u64);
        effective.max_pixels = effective.max_pixels.min(cap_pixels);
        if effective.min_pixels > effective.max_pixels {
            effective.min_pixels = effective.max_pixels;
        }
    }
    let image = RgbImage {
        width,
        height,
        pixels: Cow::Borrowed(pixels),
    };
    let (resized, patch_size) = match flavor {
        Flavor::Qwen | Flavor::Bailing => {
            let patch_size = 16;
            let (w, h) = qwen_dimensions(width, height, &effective, patch_size * MERGE_SIZE)?;
            (image.resize(w, h), patch_size)
        }
        Flavor::Glm => {
            let patch_size = 14;
            let ((w, h), (target_w, target_h)) =
                glm_dimensions(width, height, &effective, patch_size * MERGE_SIZE);
            (image.resize(w, h).pad(target_w, target_h), patch_size)
        }
        Flavor::Inkling2 => {
            let patch_size = 20;
            let cap = (effective.max_pixels as usize / (INKLING2_CELL * INKLING2_CELL))
                .clamp(1, INKLING2_DEFAULT_MAX_TOKENS);
            let max_tokens = max_tokens_override.map_or(cap, |limit| limit.min(cap));
            let ((w, h), _) = inkling2_dimensions(width, height, max_tokens);
            (image.resize(w, h), patch_size)
        }
        Flavor::DeepSeek41 => {
            (resize_deepseek41(image, processor, max_tokens_override), DEEPSEEK41_PATCH)
        }
    };
    Ok((resized.width, resized.height, patch_size, resized.pixels.into_owned()))
}

pub(super) fn pack_resized(
    width: usize,
    height: usize,
    pixels: &[u8],
    patch_size: usize,
    processor: &Processor,
) -> PreparedImage {
    let image = RgbImage {
        width,
        height,
        pixels: Cow::Borrowed(pixels),
    };
    pack(&image, patch_size, processor)
}

pub(super) fn prepare(
    flavor: Flavor,
    processor: &Processor,
    width: usize,
    height: usize,
    pixels: &[u8],
) -> Result<PreparedImage, String> {
    let expected = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(CHANNELS))
        .ok_or("Image dimensions overflow RGB buffer length")?;
    if width == 0 || height == 0 || pixels.len() != expected {
        return Err("Invalid RGB image dimensions or buffer length".into());
    }
    let image = RgbImage {
        width,
        height,
        pixels: Cow::Borrowed(pixels),
    };
    if flavor == Flavor::Inkling2 {
        let max_tokens = (processor.max_pixels as usize / (INKLING2_CELL * INKLING2_CELL))
            .clamp(1, INKLING2_DEFAULT_MAX_TOKENS);
        let ((w, h), _) = inkling2_dimensions(width, height, max_tokens);
        let resized = image.resize(w, h);
        return Ok(pack_inkling2(resized.width, resized.height, &resized.pixels, processor));
    }
    if flavor == Flavor::DeepSeek41 {
        let padded = resize_deepseek41(image, processor, None);
        return Ok(pack_deepseek41(padded.width, padded.height, &padded.pixels, processor));
    }
    let (resized, patch_size) = match flavor {
        Flavor::Qwen | Flavor::Bailing => {
            let patch_size = 16;
            let (w, h) = qwen_dimensions(width, height, processor, patch_size * MERGE_SIZE)?;
            (image.resize(w, h), patch_size)
        }
        Flavor::Glm => {
            let patch_size = 14;
            let ((w, h), (target_w, target_h)) =
                glm_dimensions(width, height, processor, patch_size * MERGE_SIZE);
            (image.resize(w, h).pad(target_w, target_h), patch_size)
        }
        Flavor::Inkling2 | Flavor::DeepSeek41 => unreachable!(),
    };
    Ok(pack(&resized, patch_size, processor))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor(min_pixels: u64, max_pixels: u64) -> Processor {
        Processor {
            min_pixels,
            max_pixels,
            mean: [0.0, 0.5, 1.0],
            stddev: [1.0, 0.5, 0.25],
            rescale_factor: 1.0 / 255.0,
            max_image_tokens: 1280,
            max_wh_ratio: None,
        }
    }

    #[test]
    fn qwen_uses_ties_to_even_and_enforces_aspect_ratio() {
        let processor = processor(1024, 65_536);
        assert_eq!(qwen_dimensions(80, 112, &processor, 32), Ok((64, 128)),);
        assert!(qwen_dimensions(201, 1, &processor, 32).is_err());
    }

    #[test]
    fn bicubic_matches_the_reference_for_both_axes() {
        let image = RgbImage {
            width: 2,
            height: 2,
            pixels: Cow::Borrowed(&[0, 9, 170, 255, 37, 64, 128, 49, 255, 0, 0, 10]),
        };
        let resized = image.resize(4, 3);
        assert_eq!(
            resized.pixels.as_ref(),
            &[
                0, 4, 174, 50, 13, 144, 214, 32, 88, 255, 42, 59, 70, 30, 217, 77, 27, 176, 115,
                21, 74, 128, 20, 28, 148, 56, 255, 104, 41, 208, 15, 9, 59, 0, 0, 0,
            ],
        );
    }

    #[test]
    fn glm_pads_bottom_and_right_with_zero_rgb() {
        let processor = processor(28 * 28, 4 * 28 * 28);
        let mut rgb = vec![255; 29 * 29 * CHANNELS];
        rgb[..3].copy_from_slice(&[0, 0, 0]);
        let image = prepare(Flavor::Glm, &processor, 29, 29, &rgb).unwrap();
        let patch = 14 * 14 * CHANNELS * TEMPORAL_PATCH_SIZE;
        assert_eq!(image.grid, [4, 4]);
        assert_eq!(image.y, [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3]);
        assert_eq!(image.x, [0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3]);
        let mut c_y = [0_i32; 16];
        let mut c_x = [0_i32; 16];
        assert!(unsafe {
            vf_vision_patch_coordinates(4, 4, c_y.as_mut_ptr(), c_x.as_mut_ptr(), 16)
        });
        assert_eq!(c_y.as_slice(), image.y.as_slice());
        assert_eq!(c_x.as_slice(), image.x.as_slice());
        assert!(!unsafe {
            vf_vision_patch_coordinates(3, 4, c_y.as_mut_ptr(), c_x.as_mut_ptr(), 12)
        });
        assert!(!unsafe {
            vf_vision_patch_coordinates(4, 4, c_y.as_mut_ptr(), c_x.as_mut_ptr(), 15)
        });
        assert_eq!(&image.patches[..6], &[0.0, -1.0, -4.0, 1.0, 1.0, 0.0]);
        // The third patch in the first merged block starts the next patch row.
        assert_eq!(&image.patches[2 * patch..2 * patch + 3], &[1.0, 1.0, 0.0]);
        // The next merged block starts at column 28, then reaches right padding.
        assert_eq!(
            &image.patches[4 * patch..4 * patch + 6],
            &[1.0, 1.0, 0.0, 0.0, -1.0, -4.0]
        );
        assert_eq!(
            &image.patches[4 * patch..4 * patch + patch / 2],
            &image.patches[4 * patch + patch / 2..5 * patch]
        );
        // The last patch contains only bottom and right padding.
        assert_eq!(&image.patches[16 * patch - 3..], &[0.0, -1.0, -4.0]);
    }

    #[test]
    fn pack_video_frames_matches_single_image_and_pads_odd_frame() {
        let proc = processor(1024, 65_536);
        let f0 = vec![64u8; 32 * 32 * 3];
        let f1 = vec![128u8; 32 * 32 * 3];
        let f2 = vec![192u8; 32 * 32 * 3];
        let single_img = pack_resized(32, 32, &f0, 16, &proc);
        let single_vid = pack_video_frames(32, 32, &[f0.as_slice()], 16, &proc).unwrap();
        assert_eq!(single_vid.grid_t, 1);
        assert_eq!(single_vid.grid, single_img.grid);
        assert_eq!(single_vid.y, single_img.y);
        assert_eq!(single_vid.x, single_img.x);
        assert_eq!(single_vid.patches, single_img.patches);

        // Odd 3-frame video produces grid_t = 2 with frame 2 duplicated into slice 1.
        let odd = pack_video_frames(
            32,
            32,
            &[f0.as_slice(), f1.as_slice(), f2.as_slice()],
            16,
            &proc,
        )
        .unwrap();
        let dup = pack_video_frames(
            32,
            32,
            &[f0.as_slice(), f1.as_slice(), f2.as_slice(), f2.as_slice()],
            16,
            &proc,
        )
        .unwrap();
        assert_eq!(odd.grid_t, 2);
        assert_eq!(odd.y.len(), 8);
        assert_eq!(odd.patches, dup.patches);

        // 4 distinct frames preserve exact [f0, f1] and [f2, f3] temporal ordering.
        let f3 = vec![255u8; 32 * 32 * 3];
        let ordered = pack_video_frames(
            32,
            32,
            &[f0.as_slice(), f1.as_slice(), f2.as_slice(), f3.as_slice()],
            16,
            &proc,
        )
        .unwrap();
        let swapped = pack_video_frames(
            32,
            32,
            &[f1.as_slice(), f0.as_slice(), f2.as_slice(), f3.as_slice()],
            16,
            &proc,
        )
        .unwrap();
        assert_ne!(ordered.patches, swapped.patches);
        let half_patch = 16 * 16 * CHANNELS;
        let full_patch = half_patch * TEMPORAL_PATCH_SIZE;
        let slice_elems = 4 * full_patch;
        // Slice 0 slot 0 holds f0 (64), slice 0 slot 1 holds f1 (128).
        assert_eq!(ordered.patches[0], (64.0f32 * (1.0 / 255.0) - proc.mean[0]) / proc.stddev[0]);
        assert_eq!(ordered.patches[half_patch], (128.0f32 * (1.0 / 255.0) - proc.mean[0]) / proc.stddev[0]);
        // Slice 1 slot 0 holds f2 (192), slice 1 slot 1 holds f3 (255).
        assert_eq!(ordered.patches[slice_elems], (192.0f32 * (1.0 / 255.0) - proc.mean[0]) / proc.stddev[0]);
        assert_eq!(
            ordered.patches[slice_elems + half_patch],
            (255.0f32 * (1.0 / 255.0) - proc.mean[0]) / proc.stddev[0]
        );
    }
}
