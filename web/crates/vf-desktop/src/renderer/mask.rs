use std::ffi::c_void;
use std::ptr::null;

use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImageAlphaInfo, CGLineCap, CGLineJoin,
    CGMutablePath, CGPath,
};

use crate::svg_path::PathOp;

use super::{MAX_MASK_DIM, MAX_MASKS, MaskEntry, MetalRenderer};

impl MetalRenderer {
    pub(super) fn rasterize_mask(
        &mut self,
        key: u64,
        scale: f32,
        stroke: f32,
        fill_only: bool,
        ops: &[PathOp],
    ) -> Option<MaskEntry> {
        if let Some(&m) = self.masks.get(&key)
            && m.generation == self.atlas.gray.generation
        {
            return Some(m);
        }
        let [min_x, min_y, max_x, max_y] = path_padded_bounds(ops, scale, stroke, fill_only)?;
        let w = u32::try_from(max_x.checked_sub(min_x)?).ok()?;
        let h = u32::try_from(max_y.checked_sub(min_y)?).ok()?;
        if w == 0 || h == 0 || w > MAX_MASK_DIM || h > MAX_MASK_DIM {
            return None;
        }
        let (s_ops, f_ops) = if fill_only {
            (&[][..], Some(ops))
        } else {
            (ops, None)
        };
        let buf = render_cg_mask(
            w,
            h,
            f64::from(min_x),
            f64::from(min_y),
            f64::from(scale),
            f64::from(stroke),
            s_ops,
            f_ops,
            None,
        )?;
        self.store_mask(key, w, h, min_x as f32, min_y as f32, &buf)
    }

    pub(super) fn store_mask(
        &mut self,
        key: u64,
        w: u32,
        h: u32,
        ox: f32,
        oy: f32,
        buf: &[u8],
    ) -> Option<MaskEntry> {
        let prev = self.atlas.gray.generation;
        let (ax, ay) = self.atlas.gray.allocate(w, h)?;
        if self.atlas.gray.generation != prev || self.masks.len() >= MAX_MASKS {
            self.masks.clear();
        }
        self.atlas.gray.blit(ax, ay, w, h, buf);
        let entry = MaskEntry {
            x: ax,
            y: ay,
            w,
            h,
            ox,
            oy,
            generation: self.atlas.gray.generation,
        };
        self.masks.insert(key, entry);
        Some(entry)
    }
}

pub(super) fn split_subpaths(ops: &[PathOp]) -> Vec<&[PathOp]> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, op) in ops.iter().enumerate().skip(1) {
        if matches!(op, PathOp::MoveTo(..)) {
            if let Some(slice) = ops.get(start..idx) {
                out.push(slice);
            }
            start = idx;
        }
    }
    if let Some(tail) = ops.get(start..)
        && !tail.is_empty()
    {
        out.push(tail);
    }
    out
}

fn path_padded_bounds(
    ops: &[PathOp],
    scale: f32,
    stroke: f32,
    fill_only: bool,
) -> Option<[i32; 4]> {
    let bb = CGPath::bounding_box(Some(&build_cg_path(ops, None)));
    if !bb.origin.x.is_finite()
        || !bb.origin.y.is_finite()
        || !bb.size.width.is_finite()
        || !bb.size.height.is_finite()
    {
        return None;
    }
    let pad = if fill_only {
        2
    } else {
        (stroke * scale * 0.5).ceil() as i32 + 2
    };
    let min_x = (bb.origin.x * f64::from(scale)).floor() as i32 - pad;
    let min_y = (bb.origin.y * f64::from(scale)).floor() as i32 - pad;
    let max_x = ((bb.origin.x + bb.size.width) * f64::from(scale)).ceil() as i32 + pad;
    let max_y = ((bb.origin.y + bb.size.height) * f64::from(scale)).ceil() as i32 + pad;
    Some([min_x, min_y, max_x, max_y])
}

pub(super) fn subpaths_disjoint(
    subs: &[&[PathOp]],
    scale: f32,
    stroke: f32,
    fill_only: bool,
) -> bool {
    let mut boxes = Vec::with_capacity(subs.len());
    for sub in subs {
        let Some(b) = path_padded_bounds(sub, scale, stroke, fill_only) else {
            return false;
        };
        boxes.push(b);
    }
    for (i, a) in boxes.iter().enumerate() {
        for b in boxes.iter().skip(i + 1) {
            let disjoint = a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1];
            if !disjoint {
                return false;
            }
        }
    }
    true
}

fn build_cg_path(
    ops: &[PathOp],
    circle: Option<(f32, f32, f32)>,
) -> objc2_core_foundation::CFRetained<CGMutablePath> {
    let path = CGMutablePath::new();
    for &op in ops {
        match op {
            PathOp::MoveTo(x, y) => unsafe {
                CGMutablePath::move_to_point(Some(&path), null(), f64::from(x), f64::from(y));
            },
            PathOp::LineTo(x, y) => unsafe {
                CGMutablePath::add_line_to_point(Some(&path), null(), f64::from(x), f64::from(y));
            },
            PathOp::QuadTo(cx, cy, x, y) => unsafe {
                CGMutablePath::add_quad_curve_to_point(
                    Some(&path),
                    null(),
                    f64::from(cx),
                    f64::from(cy),
                    f64::from(x),
                    f64::from(y),
                );
            },
            PathOp::CubicTo(x1, y1, x2, y2, x, y) => unsafe {
                CGMutablePath::add_curve_to_point(
                    Some(&path),
                    null(),
                    f64::from(x1),
                    f64::from(y1),
                    f64::from(x2),
                    f64::from(y2),
                    f64::from(x),
                    f64::from(y),
                );
            },
            PathOp::Close => CGMutablePath::close_subpath(Some(&path)),
        }
    }
    if let Some((cx, cy, r)) = circle {
        let rect = CGRect::new(
            CGPoint::new(f64::from(cx - r), f64::from(cy - r)),
            CGSize::new(f64::from(r * 2.0), f64::from(r * 2.0)),
        );
        unsafe { CGMutablePath::add_ellipse_in_rect(Some(&path), null(), rect) };
    }
    path
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_cg_mask(
    w: u32,
    h: u32,
    ox: f64,
    oy: f64,
    scale: f64,
    stroke: f64,
    s_ops: &[PathOp],
    f_ops: Option<&[PathOp]>,
    circle: Option<(f32, f32, f32)>,
) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; (w as usize).checked_mul(h as usize)?];
    let space = CGColorSpace::new_device_gray()?;
    let ctx = unsafe {
        CGBitmapContextCreate(
            buf.as_mut_ptr().cast::<c_void>(),
            w as usize,
            h as usize,
            8,
            w as usize,
            Some(&space),
            CGImageAlphaInfo::None.0,
        )
    }?;
    CGContext::set_allows_antialiasing(Some(&ctx), true);
    CGContext::set_should_antialias(Some(&ctx), true);
    CGContext::translate_ctm(Some(&ctx), 0.0, f64::from(h));
    CGContext::scale_ctm(Some(&ctx), 1.0, -1.0);
    CGContext::translate_ctm(Some(&ctx), -ox, -oy);
    CGContext::scale_ctm(Some(&ctx), scale, scale);
    if !s_ops.is_empty() {
        let p = build_cg_path(s_ops, None);
        CGContext::set_gray_stroke_color(Some(&ctx), 1.0, 1.0);
        CGContext::set_line_width(Some(&ctx), stroke);
        CGContext::set_line_cap(Some(&ctx), CGLineCap::Round);
        CGContext::set_line_join(Some(&ctx), CGLineJoin::Round);
        CGContext::add_path(Some(&ctx), Some(&p));
        CGContext::stroke_path(Some(&ctx));
    }
    if f_ops.is_some() || circle.is_some() {
        let p = build_cg_path(f_ops.unwrap_or(&[]), circle);
        CGContext::set_gray_fill_color(Some(&ctx), 1.0, 1.0);
        CGContext::add_path(Some(&ctx), Some(&p));
        CGContext::fill_path(Some(&ctx));
    }
    Some(buf)
}
