use std::collections::{HashMap, hash_map::DefaultHasher};
use std::ffi::c_void;
use std::fmt::{Debug, Write as _};
use std::hash::{Hash, Hasher};
use std::ptr::{NonNull, null};
use std::rc::Rc;

use std::time::Instant;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImageAlphaInfo, CGLineCap, CGLineJoin,
    CGMutablePath, CGPath,
};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDrawable, MTLLoadAction,
    MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLScissorRect, MTLStoreAction, MTLTexture, MTLTextureUsage,
};
use objc2_quartz_core::CAMetalDrawable;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, FontWeight, IconId, TextAlign};
use vf_web::app::RenderedAppFrame;

use crate::atlas::GlyphAtlas;
use crate::color::parse_css_color;
use crate::core_text::{CoreTextMeasurer, optical_baseline};
use crate::ime::AnchorOverlay;
use crate::metal_ctx::MetalContext;
use crate::svg_path::{IconFill, PathOp, icon_spec, parse_svg_path};

type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
const MAX_IMAGES: usize = 128;
const MAX_MASKS: usize = 256;
const MAX_MASK_DIM: u32 = 4096;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Prim {
    bounds: [f32; 4],
    rect: [f32; 4],
    clip: [f32; 4],
    color0: [f32; 4],
    color1: [f32; 4],
    uv: [f32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
    kind: u32,
    flags: u32,
    stop_offset: u32,
    stop_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GradStop {
    color: [f32; 4],
    offset: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlurParams {
    dir: [f32; 2],
    sigma: f32,
    _pad: f32,
}

#[derive(Clone, Copy)]
struct Scope {
    alpha: f32,
    scale: f32,
    tx: f32,
    ty: f32,
    clip: [f32; 4],
}

struct Batch {
    start: usize,
    count: usize,
    tex: Option<Tex>,
}

struct CachedImage {
    width: u32,
    height: u32,
    tex: Tex,
    last_used: u64,
}

#[derive(Clone, Copy)]
struct MaskEntry {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    ox: f32,
    oy: f32,
    generation: u64,
}

/// Borrowed floating plate specification for native Metal backdrop blur, shadow, fill, and border.
#[derive(Clone, Copy, Debug)]
pub struct PlateSpec<'a> {
    pub rect: Rect,
    pub radius: f32,
    pub fill: &'a str,
    pub border_top: &'a str,
    pub border_bottom: &'a str,
    pub panel_shadow: bool,
    pub shadow_color: &'a str,
    pub opacity: f32,
}

/// Per-frame CPU encode and GPU execution timing from an offscreen Metal submission.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTiming {
    pub encode_cpu_ms: f64,
    pub gpu_ms: f64,
}

/// Retained Metal 2D renderer covering all 20 `DrawCommand` variants, 56 icons, and plate blur.
pub struct MetalRenderer {
    pub ctx: Rc<MetalContext>,
    pub atlas: GlyphAtlas,
    gray_tex: Tex,
    color_tex: Tex,
    gray_tex_gen: u64,
    color_tex_gen: u64,
    content_tex: Option<Tex>,
    ping_tex: Option<Tex>,
    pong_tex: Option<Tex>,
    cached_size: (u32, u32),
    has_content_cache: bool,
    cached_stage1: Vec<DrawCommand>,
    images_dirty: bool,
    images: HashMap<String, CachedImage>,
    masks: HashMap<u64, MaskEntry>,
    frame_tick: u64,
    prims: Vec<Prim>,
    stops: Vec<GradStop>,
    batches: Vec<Batch>,
}

impl MetalRenderer {
    /// Creates a Metal renderer with its own `MetalContext` and per-window atlas textures.
    pub fn new() -> Result<Self, String> {
        let ctx = Rc::new(MetalContext::new()?);
        Self::with_context(ctx)
    }

    /// Creates a Metal renderer sharing an existing `MetalContext` while owning per-window
    /// glyph atlas, offscreen blur textures, and image caches.
    pub fn with_context(ctx: Rc<MetalContext>) -> Result<Self, String> {
        let atlas = GlyphAtlas::new();
        let gray_tex = ctx.create_texture(
            atlas.gray.width,
            atlas.gray.height,
            MTLPixelFormat::R8Unorm,
            MTLTextureUsage::ShaderRead,
        )?;
        let color_tex = ctx.create_texture(
            atlas.color.width,
            atlas.color.height,
            MTLPixelFormat::BGRA8Unorm,
            MTLTextureUsage::ShaderRead,
        )?;
        let gray_tex_gen = atlas.gray.generation;
        let color_tex_gen = atlas.color.generation;
        Ok(Self {
            ctx,
            atlas,
            gray_tex,
            color_tex,
            gray_tex_gen,
            color_tex_gen,
            content_tex: None,
            ping_tex: None,
            pong_tex: None,
            cached_size: (0, 0),
            has_content_cache: false,
            cached_stage1: Vec::new(),
            images_dirty: false,
            images: HashMap::new(),
            masks: HashMap::new(),
            frame_tick: 0,
            prims: Vec::new(),
            stops: Vec::new(),
            batches: Vec::new(),
        })
    }

    /// Uploads or replaces a cached `BGRA8Unorm` image texture by content hash, returning the
    /// evicted cache key when LRU capacity is exceeded.
    pub fn set_image_bgra(
        &mut self,
        hash: &str,
        width: u32,
        height: u32,
        bgra: &[u8],
    ) -> Result<Option<String>, String> {
        if width == 0 || height == 0 {
            return Ok(None);
        }
        let tex = self.ctx.create_texture(
            width,
            height,
            MTLPixelFormat::BGRA8Unorm,
            MTLTextureUsage::ShaderRead,
        )?;
        self.ctx.upload_texture(&tex, width, height, 4, bgra);
        self.frame_tick = self.frame_tick.wrapping_add(1);
        let evicted = if self.images.len() >= MAX_IMAGES
            && !self.images.contains_key(hash)
            && let Some(evict) = self
                .images
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
        {
            self.images.remove(&evict);
            Some(evict)
        } else {
            None
        };
        self.images.insert(
            hash.to_owned(),
            CachedImage {
                width,
                height,
                tex,
                last_used: self.frame_tick,
            },
        );
        self.images_dirty = true;
        Ok(evicted)
    }

    pub fn remove_image(&mut self, hash: &str) {
        if self.images.remove(hash).is_some() {
            self.images_dirty = true;
        }
    }

    pub fn has_image(&self, hash: &str) -> bool {
        self.images.contains_key(hash)
    }

    pub fn invalidate_content_cache(&mut self) {
        self.has_content_cache = false;
        self.cached_stage1.clear();
    }

    /// Renders a complete `RenderedAppFrame` (Content, Scrim, FloatPlates, Overlay) into `target`
    /// and waits for GPU completion (for offscreen readback).
    pub fn render_app_frame(
        &mut self,
        frame: &RenderedAppFrame,
        measurer: &CoreTextMeasurer,
        dark: bool,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<(), String> {
        let _ = self.render_app_frame_timed(frame, measurer, dark, target)?;
        Ok(())
    }

    /// Renders `frame` with dual-plane `AnchorOverlay` commands into `target` and waits for GPU.
    pub fn render_app_frame_with_anchors(
        &mut self,
        frame: &RenderedAppFrame,
        anchors: &AnchorOverlay,
        measurer: &CoreTextMeasurer,
        dark: bool,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<(), String> {
        autoreleasepool(|_| {
            let cb = self
                .ctx
                .queue
                .commandBuffer()
                .ok_or("command buffer failed")?;
            self.encode_app_frame(&cb, frame, anchors, measurer, dark, target)?;
            cb.commit();
            cb.waitUntilCompleted();
            Ok(())
        })
    }

    /// Renders a complete `RenderedAppFrame` into offscreen `target`, waits for GPU completion
    /// without readback, and returns CPU encode time and Metal GPU execution time.
    pub fn render_app_frame_timed(
        &mut self,
        frame: &RenderedAppFrame,
        measurer: &CoreTextMeasurer,
        dark: bool,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<FrameTiming, String> {
        autoreleasepool(|_| {
            let t0 = Instant::now();
            let cb = self
                .ctx
                .queue
                .commandBuffer()
                .ok_or("command buffer failed")?;
            let empty = AnchorOverlay::default();
            self.encode_app_frame(&cb, frame, &empty, measurer, dark, target)?;
            cb.commit();
            let encode_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            cb.waitUntilCompleted();
            let gpu_start = cb.GPUStartTime();
            let gpu_end = cb.GPUEndTime();
            let gpu_ms = if gpu_end > gpu_start {
                (gpu_end - gpu_start) * 1000.0
            } else {
                0.0
            };
            Ok(FrameTiming {
                encode_cpu_ms,
                gpu_ms,
            })
        })
    }

    /// Renders `frame` into a `CAMetalDrawable` with optional dual-plane `AnchorOverlay`.
    pub fn render_app_frame_to_drawable(
        &mut self,
        frame: &RenderedAppFrame,
        anchors: &AnchorOverlay,
        measurer: &CoreTextMeasurer,
        dark: bool,
        drawable: &ProtocolObject<dyn CAMetalDrawable>,
        sync_transaction: bool,
    ) -> Result<(), String> {
        autoreleasepool(|_| {
            let target = drawable.texture();
            let cb = self
                .ctx
                .queue
                .commandBuffer()
                .ok_or("command buffer failed")?;
            self.encode_app_frame(&cb, frame, anchors, measurer, dark, &target)?;
            if sync_transaction {
                cb.commit();
                cb.waitUntilCompleted();
                drawable.present();
            } else {
                cb.presentDrawable(ProtocolObject::from_ref(drawable));
                cb.commit();
            }
            Ok(())
        })
    }

    fn encode_app_frame(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &RenderedAppFrame,
        anchors: &AnchorOverlay,
        measurer: &CoreTextMeasurer,
        dark: bool,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<(), String> {
        let dpr = frame.scene.dpr.max(1.0);
        let w_px = (frame.scene.width * dpr).round().max(1.0) as u32;
        let h_px = (frame.scene.height * dpr).round().max(1.0) as u32;
        let has_s4 = !anchors.stage4.is_empty();
        let stage1_unchanged = self.cached_stage1 == anchors.stage1;
        let reuse = frame.content_unchanged
            && stage1_unchanged
            && self.has_content_cache
            && !self.images_dirty;
        let direct = !reuse
            && frame.scrim.is_none()
            && frame.float_plates.is_empty()
            && frame.scene.overlay.is_empty()
            && !has_s4;
        if direct {
            self.images_dirty = false;
            self.record_pass_pair(
                &frame.scene.commands,
                &anchors.stage1,
                measurer,
                dark,
                dpr,
                w_px as f32,
                h_px as f32,
            );
            self.sync_atlases()?;
            self.encode_pass(cb, target, w_px, h_px, true)?;
            self.has_content_cache = false;
            self.cached_stage1.clear();
            return Ok(());
        }
        self.ensure_targets(w_px, h_px)?;
        let content_tex = self.content_tex.clone().ok_or("missing content texture")?;
        self.images_dirty = false;
        if !reuse {
            self.record_pass_pair(
                &frame.scene.commands,
                &anchors.stage1,
                measurer,
                dark,
                dpr,
                w_px as f32,
                h_px as f32,
            );
            self.sync_atlases()?;
            self.encode_pass(cb, &content_tex, w_px, h_px, true)?;
            self.cached_stage1.clone_from(&anchors.stage1);
            self.has_content_cache = true;
        }
        self.begin_pass();
        let full = [0.0, 0.0, w_px as f32, h_px as f32];
        self.push_prim(
            Prim {
                bounds: full,
                rect: full,
                clip: full,
                color0: [1.0; 4],
                uv: [0.0, 0.0, 1.0, 1.0],
                kind: 4,
                flags: 8,
                ..Prim::default()
            },
            Some(content_tex),
        );
        if let Some(scrim) = &frame.scrim {
            let mut col = parse_css_color(&scrim.color);
            col[3] *= scrim.opacity.clamp(0.0, 1.0);
            self.push_prim(
                Prim {
                    bounds: full,
                    rect: full,
                    clip: full,
                    color0: col,
                    kind: 0,
                    ..Prim::default()
                },
                None,
            );
        }
        self.encode_pass(cb, target, w_px, h_px, true)?;
        for p in &frame.float_plates {
            let spec = PlateSpec {
                rect: p.rect,
                radius: p.radius,
                fill: &p.fill,
                border_top: &p.border_top,
                border_bottom: &p.border_bottom,
                panel_shadow: is_panel_shadow(&p.shadow_tier),
                shadow_color: &p.shadow_color,
                opacity: p.opacity,
            };
            self.encode_float_plate(cb, target, &spec, dpr, w_px, h_px)?;
        }
        if !frame.scene.overlay.is_empty() || has_s4 {
            self.record_pass_pair(
                &frame.scene.overlay,
                &anchors.stage4,
                measurer,
                dark,
                dpr,
                w_px as f32,
                h_px as f32,
            );
            self.sync_atlases()?;
            self.encode_pass(cb, target, w_px, h_px, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_pass_pair(
        &mut self,
        primary: &[DrawCommand],
        extra: &[DrawCommand],
        measurer: &CoreTextMeasurer,
        dark: bool,
        dpr: f32,
        w_px: f32,
        h_px: f32,
    ) {
        let (g0, c0) = (self.atlas.gray.generation, self.atlas.color.generation);
        for _ in 0..2 {
            self.begin_pass();
            self.record_commands(primary, measurer, dark, dpr, w_px, h_px);
            if !extra.is_empty() {
                self.record_commands(extra, measurer, dark, dpr, w_px, h_px);
            }
            if (self.atlas.gray.generation, self.atlas.color.generation) == (g0, c0) {
                break;
            }
        }
    }
    #[cfg(test)]
    fn record_pass(
        &mut self,
        cmds: &[DrawCommand],
        measurer: &CoreTextMeasurer,
        dark: bool,
        dpr: f32,
        w_px: f32,
        h_px: f32,
    ) {
        self.record_pass_pair(cmds, &[], measurer, dark, dpr, w_px, h_px);
    }

    fn ensure_targets(&mut self, w_px: u32, h_px: u32) -> Result<(), String> {
        if self.cached_size == (w_px, h_px) && self.content_tex.is_some() {
            return Ok(());
        }
        let usage = MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead;
        let (hw, hh) = ((w_px / 2).max(1), (h_px / 2).max(1));
        self.content_tex =
            Some(
                self.ctx
                    .create_private_texture(w_px, h_px, MTLPixelFormat::BGRA8Unorm, usage)?,
            );
        self.ping_tex =
            Some(
                self.ctx
                    .create_private_texture(hw, hh, MTLPixelFormat::BGRA8Unorm, usage)?,
            );
        self.pong_tex =
            Some(
                self.ctx
                    .create_private_texture(hw, hh, MTLPixelFormat::BGRA8Unorm, usage)?,
            );
        self.cached_size = (w_px, h_px);
        self.has_content_cache = false;
        Ok(())
    }

    fn encode_float_plate(
        &mut self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        target: &ProtocolObject<dyn MTLTexture>,
        spec: &PlateSpec<'_>,
        dpr: f32,
        w_px: u32,
        h_px: u32,
    ) -> Result<(), String> {
        let mut fill = parse_css_color(spec.fill);
        let op = spec.opacity.clamp(0.0, 1.0);
        if op <= 0.0 {
            return Ok(());
        }
        let clip = [0.0, 0.0, w_px as f32, h_px as f32];
        let rect = [
            spec.rect.x * dpr,
            spec.rect.y * dpr,
            spec.rect.w * dpr,
            spec.rect.h * dpr,
        ];
        let rad = spec.radius.max(0.0) * dpr;
        let blur_tex = if fill[3] < 0.999 {
            let ping = self.ping_tex.clone().ok_or("missing ping")?;
            let pong = self.pong_tex.clone().ok_or("missing pong")?;
            let (hw, hh) = ((w_px / 2).max(1), (h_px / 2).max(1));
            for (src, dst, dir) in [
                (target, ping.as_ref(), [1.0 / hw as f32, 0.0]),
                (ping.as_ref(), pong.as_ref(), [0.0, 1.0 / hh as f32]),
            ] {
                let pass = MTLRenderPassDescriptor::new();
                let att = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
                att.setTexture(Some(dst));
                att.setLoadAction(MTLLoadAction::DontCare);
                att.setStoreAction(MTLStoreAction::Store);
                let enc = cb
                    .renderCommandEncoderWithDescriptor(&pass)
                    .ok_or("blur encoder failed")?;
                enc.setRenderPipelineState(&self.ctx.blur_pipe);
                let bp = BlurParams {
                    dir,
                    sigma: 6.0 * dpr,
                    _pad: 0.0,
                };
                unsafe {
                    enc.setFragmentBytes_length_atIndex(
                        NonNull::from(&bp).cast(),
                        std::mem::size_of_val(&bp),
                        0,
                    );
                    enc.setFragmentTexture_atIndex(Some(src), 0);
                    enc.setFragmentSamplerState_atIndex(Some(&self.ctx.linear_sampler), 0);
                    enc.setScissorRect(MTLScissorRect {
                        x: 0,
                        y: 0,
                        width: hw as usize,
                        height: hh as usize,
                    });
                    enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
                }
                enc.endEncoding();
            }
            Some(pong)
        } else {
            None
        };
        self.begin_pass();
        let (off_y, blur): (f32, f32) = if spec.panel_shadow {
            (6.0, 20.0)
        } else {
            (2.0, 8.0)
        };
        let mut sh = parse_css_color(spec.shadow_color);
        sh[3] *= op;
        self.push_prim(
            Prim {
                bounds: expand(rect, (blur * 1.5 + off_y.abs() + 2.0) * dpr),
                rect,
                clip,
                color0: sh,
                p0: [rad, (blur * 0.5 * dpr).max(0.001), dpr, off_y * dpr],
                kind: 5,
                ..Prim::default()
            },
            None,
        );
        if let Some(pong) = blur_tex {
            let uv = [
                rect[0] / w_px as f32,
                rect[1] / h_px as f32,
                (rect[0] + rect[2]) / w_px as f32,
                (rect[1] + rect[3]) / h_px as f32,
            ];
            self.push_prim(
                Prim {
                    bounds: rect,
                    rect,
                    clip,
                    color0: [1.0, 1.0, 1.0, op],
                    uv,
                    p0: [rad, 0.0, 1.0, 0.0],
                    kind: 4,
                    flags: 12,
                    ..Prim::default()
                },
                Some(pong),
            );
        }
        fill[3] *= op;
        self.push_prim(
            Prim {
                bounds: expand(rect, 1.0),
                rect,
                clip,
                color0: fill,
                p0: [rad, 0.0, dpr, 0.0],
                kind: 0,
                ..Prim::default()
            },
            None,
        );
        let bw = if dpr >= 2.0 { 0.5 } else { 1.0 } * dpr;
        let mut bt = parse_css_color(spec.border_top);
        let mut bb = parse_css_color(spec.border_bottom);
        bt[3] *= op;
        bb[3] *= op;
        self.push_prim(
            Prim {
                bounds: expand(rect, 1.0),
                rect,
                clip,
                color0: bt,
                color1: bb,
                p0: [rad, bw, dpr, 0.0],
                kind: 7,
                flags: 16,
                ..Prim::default()
            },
            None,
        );
        self.encode_pass(cb, target, w_px, h_px, false)
    }

    fn begin_pass(&mut self) {
        self.prims.clear();
        self.stops.clear();
        self.batches.clear();
    }

    fn push_prim(&mut self, prim: Prim, tex: Option<Tex>) {
        let idx = self.prims.len();
        self.prims.push(prim);
        let same = self.batches.last().is_some_and(|b| match (&b.tex, &tex) {
            (None, None) => true,
            (Some(a), Some(c)) => Retained::as_ptr(a) == Retained::as_ptr(c),
            _ => false,
        });
        if same && let Some(last) = self.batches.last_mut() {
            last.count += 1;
        } else {
            self.batches.push(Batch {
                start: idx,
                count: 1,
                tex,
            });
        }
    }

    fn sync_atlases(&mut self) -> Result<(), String> {
        for (page, tex, tex_gen, fmt, bpp) in [
            (
                &mut self.atlas.gray,
                &mut self.gray_tex,
                &mut self.gray_tex_gen,
                MTLPixelFormat::R8Unorm,
                1u32,
            ),
            (
                &mut self.atlas.color,
                &mut self.color_tex,
                &mut self.color_tex_gen,
                MTLPixelFormat::BGRA8Unorm,
                4u32,
            ),
        ] {
            let need_new = tex.width() as u32 != page.width
                || tex.height() as u32 != page.height
                || *tex_gen != page.generation;
            if need_new {
                *tex = self.ctx.create_texture(
                    page.width,
                    page.height,
                    fmt,
                    MTLTextureUsage::ShaderRead,
                )?;
                *tex_gen = page.generation;
                self.ctx.upload_texture_rows(
                    tex,
                    page.width,
                    0,
                    page.used_rows(),
                    bpp,
                    &page.pixels,
                );
                page.clear_dirty();
            } else if page.dirty && page.dirty_y1 > page.dirty_y0 {
                let y0 = page.dirty_y0.min(page.height.saturating_sub(1));
                let rows = page.dirty_y1.min(page.height).saturating_sub(y0);
                self.ctx
                    .upload_texture_rows(tex, page.width, y0, rows, bpp, &page.pixels);
                page.clear_dirty();
            }
        }
        Ok(())
    }

    fn encode_pass(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        target: &ProtocolObject<dyn MTLTexture>,
        w_px: u32,
        h_px: u32,
        clear: bool,
    ) -> Result<(), String> {
        let pass = MTLRenderPassDescriptor::new();
        let att = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        att.setTexture(Some(target));
        att.setLoadAction(if clear {
            MTLLoadAction::Clear
        } else {
            MTLLoadAction::Load
        });
        att.setStoreAction(MTLStoreAction::Store);
        let enc = cb
            .renderCommandEncoderWithDescriptor(&pass)
            .ok_or("render encoder failed")?;
        if !self.prims.is_empty() {
            enc.setRenderPipelineState(&self.ctx.prim_pipe);
            let pbuf = self.ctx.buffer_from_slice(&self.prims).ok_or("prim buf")?;
            let vp = [w_px as f32, h_px as f32];
            let stops_bytes = std::mem::size_of_val(self.stops.as_slice());
            let sbuf = (stops_bytes > 4096)
                .then(|| self.ctx.buffer_from_slice(&self.stops))
                .flatten();
            let zero_stop = GradStop::default();
            unsafe {
                enc.setVertexBuffer_offset_atIndex(Some(&pbuf), 0, 0);
                enc.setVertexBytes_length_atIndex(
                    NonNull::from(&vp).cast(),
                    std::mem::size_of_val(&vp),
                    1,
                );
                enc.setFragmentBuffer_offset_atIndex(Some(&pbuf), 0, 0);
                if let Some(ref sb) = sbuf {
                    enc.setFragmentBuffer_offset_atIndex(Some(sb), 0, 2);
                } else if let Some(first) = self.stops.first() {
                    enc.setFragmentBytes_length_atIndex(
                        NonNull::from(first).cast(),
                        stops_bytes,
                        2,
                    );
                } else {
                    enc.setFragmentBytes_length_atIndex(
                        NonNull::from(&zero_stop).cast(),
                        std::mem::size_of_val(&zero_stop),
                        2,
                    );
                }
                enc.setFragmentTexture_atIndex(Some(&self.gray_tex), 0);
                enc.setFragmentSamplerState_atIndex(Some(&self.ctx.linear_sampler), 0);
                enc.setFragmentSamplerState_atIndex(Some(&self.ctx.nearest_sampler), 1);
                enc.setScissorRect(MTLScissorRect {
                    x: 0,
                    y: 0,
                    width: w_px as usize,
                    height: h_px as usize,
                });
                for b in &self.batches {
                    enc.setFragmentTexture_atIndex(
                        Some(b.tex.as_deref().unwrap_or(&self.color_tex)),
                        1,
                    );
                    enc.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::Triangle,
                        0,
                        6,
                        b.count,
                        b.start,
                    );
                }
            }
        }
        enc.endEncoding();
        Ok(())
    }

    fn record_commands(
        &mut self,
        cmds: &[DrawCommand],
        measurer: &CoreTextMeasurer,
        dark: bool,
        dpr: f32,
        w_px: f32,
        h_px: f32,
    ) {
        let mut stack = vec![Scope {
            alpha: 1.0,
            scale: dpr,
            tx: 0.0,
            ty: 0.0,
            clip: [0.0, 0.0, w_px, h_px],
        }];
        for cmd in cmds {
            let sc = stack.last().copied().unwrap_or(Scope {
                alpha: 1.0,
                scale: dpr,
                tx: 0.0,
                ty: 0.0,
                clip: [0.0, 0.0, w_px, h_px],
            });
            let tr = |r: Rect| {
                [
                    sc.tx + r.x * sc.scale,
                    sc.ty + r.y * sc.scale,
                    r.w * sc.scale,
                    r.h * sc.scale,
                ]
            };
            let col = |s: &str| {
                let mut c = parse_css_color(s);
                c[3] *= sc.alpha;
                c
            };
            match cmd {
                DrawCommand::PushClip { rect } => {
                    let r = tr(*rect);
                    stack.push(Scope {
                        clip: [
                            sc.clip[0].max(r[0]),
                            sc.clip[1].max(r[1]),
                            sc.clip[2].min(r[0] + r[2]),
                            sc.clip[3].min(r[1] + r[3]),
                        ],
                        ..sc
                    });
                }
                DrawCommand::PopClip | DrawCommand::PopLayer => {
                    if stack.len() > 1 {
                        stack.pop();
                    }
                }
                DrawCommand::PushLayer {
                    alpha,
                    scale,
                    origin_x,
                    origin_y,
                    offset_x,
                    offset_y,
                } => {
                    stack.push(Scope {
                        alpha: sc.alpha * alpha.clamp(0.0, 1.0),
                        scale: sc.scale * *scale,
                        tx: sc.tx + sc.scale * (*offset_x + *origin_x * (1.0 - *scale)),
                        ty: sc.ty + sc.scale * (*offset_y + *origin_y * (1.0 - *scale)),
                        clip: sc.clip,
                    });
                }
                DrawCommand::FillRect {
                    rect,
                    color,
                    radius,
                } => {
                    let r = tr(*rect);
                    self.push_prim(
                        Prim {
                            bounds: expand(r, 1.0),
                            rect: r,
                            clip: sc.clip,
                            color0: col(color),
                            p0: [radius.max(0.0) * sc.scale, 0.0, sc.scale, 0.0],
                            kind: 0,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::StrokeRect {
                    rect,
                    color,
                    width,
                    radius,
                    dashed,
                } => {
                    let (r, w) = (tr(*rect), *width * sc.scale);
                    self.push_prim(
                        Prim {
                            bounds: expand(r, w * 0.5 + 1.5),
                            rect: r,
                            clip: sc.clip,
                            color0: col(color),
                            p0: [radius.max(0.0) * sc.scale, w, sc.scale, 0.0],
                            kind: 1,
                            flags: u32::from(*dashed),
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::Line {
                    x1,
                    y1,
                    x2,
                    y2,
                    color,
                    width,
                } => {
                    let (ax, ay) = (sc.tx + *x1 * sc.scale, sc.ty + *y1 * sc.scale);
                    let (bx, by, w) = (
                        sc.tx + *x2 * sc.scale,
                        sc.ty + *y2 * sc.scale,
                        *width * sc.scale,
                    );
                    let p = w * 0.5 + 1.5;
                    self.push_prim(
                        Prim {
                            bounds: [
                                ax.min(bx) - p,
                                ay.min(by) - p,
                                (ax - bx).abs() + 2.0 * p,
                                (ay - by).abs() + 2.0 * p,
                            ],
                            rect: [ax, ay, bx, by],
                            clip: sc.clip,
                            color0: col(color),
                            p0: [0.0, w, sc.scale, 0.0],
                            kind: 2,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::Text {
                    x,
                    y,
                    text,
                    color,
                    size,
                    line_height,
                    mono,
                    weight,
                    italic,
                    max_width,
                    align,
                } => {
                    let fw = font_weight(*weight);
                    let fit =
                        max_width.map(|mw| measurer.fit_text(text, mw, *size, *mono, fw, *italic));
                    let sh = measurer.shape_line_cached(
                        fit.as_deref().unwrap_or(text),
                        *size,
                        *mono,
                        fw,
                        *italic,
                    );
                    let ax = match align {
                        TextAlign::Left => *x,
                        TextAlign::Center => *x - sh.width * 0.5,
                        TextAlign::Right => *x - sh.width,
                    };
                    let base_y = optical_baseline(*y, *line_height, *size, sh.cap_height);
                    self.emit_shaped(
                        &sh,
                        sc.tx + ax * sc.scale,
                        sc.ty + base_y * sc.scale,
                        *size,
                        sc.scale,
                        sc.clip,
                        col(color),
                    );
                }
                DrawCommand::TextRun {
                    x,
                    baseline,
                    text,
                    color,
                    size,
                    mono,
                    weight,
                    background,
                } => {
                    if let Some(bg) = background {
                        let r = tr(bg.rect);
                        self.push_prim(
                            Prim {
                                bounds: expand(r, 1.0),
                                rect: r,
                                clip: sc.clip,
                                color0: col(&bg.color),
                                p0: [4.0 * sc.scale, 0.0, sc.scale, 0.0],
                                kind: 0,
                                ..Prim::default()
                            },
                            None,
                        );
                    }
                    let sh =
                        measurer.shape_line_cached(text, *size, *mono, font_weight(*weight), false);
                    self.emit_shaped(
                        &sh,
                        sc.tx + *x * sc.scale,
                        sc.ty + *baseline * sc.scale,
                        *size,
                        sc.scale,
                        sc.clip,
                        col(color),
                    );
                }
                DrawCommand::Image {
                    hash,
                    rect,
                    cover,
                    radius,
                } => {
                    self.frame_tick = self.frame_tick.wrapping_add(1);
                    if let Some(img) = self.images.get_mut(hash) {
                        img.last_used = self.frame_tick;
                        let (iw, ih, tex, rr) = (
                            img.width as f32,
                            img.height as f32,
                            img.tex.clone(),
                            tr(*rect),
                        );
                        let fit = if *cover {
                            (rect.w / iw).max(rect.h / ih)
                        } else {
                            (rect.w / iw).min(rect.h / ih)
                        };
                        let dst = tr(Rect::new(
                            rect.x + (rect.w - iw * fit) * 0.5,
                            rect.y + (rect.h - ih * fit) * 0.5,
                            iw * fit,
                            ih * fit,
                        ));
                        let clip_r = if *cover || *radius > 0.0 {
                            [
                                sc.clip[0].max(rr[0]),
                                sc.clip[1].max(rr[1]),
                                sc.clip[2].min(rr[0] + rr[2]),
                                sc.clip[3].min(rr[1] + rr[3]),
                            ]
                        } else {
                            sc.clip
                        };
                        let flags = u32::from(fit * sc.scale >= 2.0) * 2
                            | u32::from(*cover || *radius > 0.0) * 4;
                        self.push_prim(
                            Prim {
                                bounds: dst,
                                rect: rr,
                                clip: clip_r,
                                color0: [1.0, 1.0, 1.0, sc.alpha],
                                uv: [0.0, 0.0, 1.0, 1.0],
                                p0: [radius.max(0.0) * sc.scale, 0.0, sc.scale, 0.0],
                                kind: 4,
                                flags,
                                ..Prim::default()
                            },
                            Some(tex),
                        );
                    } else {
                        let r = tr(*rect);
                        let rad = if *radius == 0.0 { 8.0 } else { *radius } * sc.scale;
                        let sz = 20.0f32.min(rect.w).min(rect.h);
                        let (bd, ink) = if dark {
                            (
                                [1.0, 1.0, 1.0, 20.0 / 255.0 * sc.alpha],
                                [0.431, 0.435, 0.424, sc.alpha],
                            )
                        } else {
                            (
                                [0.0, 0.0, 0.0, 20.0 / 255.0 * sc.alpha],
                                [0.604, 0.604, 0.580, sc.alpha],
                            )
                        };
                        self.push_prim(
                            Prim {
                                bounds: expand(r, sc.scale + 1.0),
                                rect: r,
                                clip: sc.clip,
                                color0: bd,
                                p0: [rad, sc.scale, sc.scale, 0.0],
                                kind: 1,
                                ..Prim::default()
                            },
                            None,
                        );
                        self.emit_icon(
                            IconId::Image,
                            Rect::new(
                                rect.x + (rect.w - sz) * 0.5,
                                rect.y + (rect.h - sz) * 0.5,
                                sz,
                                sz,
                            ),
                            1.5,
                            ink,
                            sc,
                        );
                    }
                }
                DrawCommand::Spinner {
                    cx,
                    cy,
                    radius,
                    color,
                    phase_deg,
                } => {
                    let trk = if dark {
                        [1.0, 1.0, 1.0, 0.14 * sc.alpha]
                    } else {
                        [0.0, 0.0, 0.0, 0.14 * sc.alpha]
                    };
                    self.emit_arc(*cx, *cy, *radius, 0.0, 360.0, 1.5, trk, sc);
                    self.emit_arc(
                        *cx,
                        *cy,
                        *radius,
                        *phase_deg - 90.0,
                        90.0,
                        1.5,
                        col(color),
                        sc,
                    );
                }
                DrawCommand::Shadow {
                    rect,
                    radius,
                    offset_y,
                    blur,
                    color,
                } => {
                    let r = tr(*rect);
                    self.push_prim(
                        Prim {
                            bounds: expand(r, (*blur * 1.5 + offset_y.abs() + 2.0) * sc.scale),
                            rect: r,
                            clip: sc.clip,
                            color0: col(color),
                            p0: [
                                radius.max(0.0) * sc.scale,
                                (*blur * 0.5 * sc.scale).max(0.001),
                                sc.scale,
                                *offset_y * sc.scale,
                            ],
                            kind: 5,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::GradientFill { rect, top, bottom } => {
                    let r = tr(*rect);
                    let p1 = if rect.w <= 48.0 && rect.h > rect.w {
                        [r[0], r[1], r[0] + r[2], r[1]]
                    } else {
                        [r[0], r[1], r[0], r[1] + r[3]]
                    };
                    self.push_prim(
                        Prim {
                            bounds: r,
                            rect: r,
                            clip: sc.clip,
                            color0: col(top),
                            color1: col(bottom),
                            p1,
                            kind: 6,
                            stop_count: 0,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::GradientStroke {
                    rect,
                    radius,
                    top,
                    bottom,
                } => {
                    let r = tr(*rect);
                    self.push_prim(
                        Prim {
                            bounds: expand(r, 1.0),
                            rect: r,
                            clip: sc.clip,
                            color0: col(top),
                            color1: col(bottom),
                            p0: [radius.max(0.0) * sc.scale, sc.scale, sc.scale, 0.0],
                            kind: 7,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::LinearGradient {
                    rect,
                    radius,
                    x0,
                    y0,
                    x1,
                    y1,
                    stops,
                } => {
                    if stops.is_empty() {
                        continue;
                    }
                    let r = tr(*rect);
                    let off = self.stops.len() as u32;
                    let mut sorted: Vec<(f32, [f32; 4])> = stops
                        .iter()
                        .map(|s| (s.offset.clamp(0.0, 1.0), col(&s.color)))
                        .collect();
                    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
                    for &(offset, color) in &sorted {
                        self.stops.push(GradStop {
                            color,
                            offset,
                            _pad: [0.0; 3],
                        });
                    }
                    self.push_prim(
                        Prim {
                            bounds: expand(r, 1.0),
                            rect: r,
                            clip: sc.clip,
                            p0: [radius.max(0.0) * sc.scale, 0.0, sc.scale, 0.0],
                            p1: [
                                sc.tx + *x0 * sc.scale,
                                sc.ty + *y0 * sc.scale,
                                sc.tx + *x1 * sc.scale,
                                sc.ty + *y1 * sc.scale,
                            ],
                            kind: 6,
                            stop_offset: off,
                            stop_count: sorted.len() as u32,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::Arc {
                    cx,
                    cy,
                    radius,
                    start_deg,
                    sweep_deg,
                    color,
                    width,
                } => {
                    self.emit_arc(
                        *cx,
                        *cy,
                        *radius,
                        *start_deg,
                        *sweep_deg,
                        *width,
                        col(color),
                        sc,
                    );
                }
                DrawCommand::Dot {
                    cx,
                    cy,
                    radius,
                    color,
                    fill,
                    width,
                } => {
                    let (px, py) = (sc.tx + *cx * sc.scale, sc.ty + *cy * sc.scale);
                    let (pr, pw) = (*radius * sc.scale, *width * sc.scale);
                    let p = pr + pw + 2.0;
                    self.push_prim(
                        Prim {
                            bounds: [px - p, py - p, p * 2.0, p * 2.0],
                            rect: [px, py, pr, fill.clamp(0.0, 1.0)],
                            clip: sc.clip,
                            color0: col(color),
                            p0: [0.0, pw, sc.scale, 0.0],
                            kind: 9,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::Icon {
                    id,
                    rect,
                    color,
                    stroke,
                } => {
                    self.emit_icon(*id, *rect, *stroke, col(color), sc);
                }
                DrawCommand::Path { d, color, stroke } => {
                    let Ok(ops) = parse_svg_path(d) else { continue };
                    if ops.is_empty() {
                        continue;
                    }
                    let c = col(color);
                    let sw = stroke.unwrap_or(0.0);
                    let fill_only = stroke.is_none();
                    let scale_q = (sc.scale * 100.0).round() as u32;
                    let subs = split_subpaths(&ops);
                    if subs.len() > 1 && subpaths_disjoint(&subs, sc.scale, sw, fill_only) {
                        for (idx, sub) in subs.into_iter().enumerate() {
                            let key = hash_key(&(1u8, d, idx, stroke.map(f32::to_bits), scale_q));
                            if let Some(m) = self.rasterize_mask(key, sc.scale, sw, fill_only, sub)
                            {
                                self.emit_mask(m, sc.tx + m.ox, sc.ty + m.oy, sc.clip, c);
                            }
                        }
                    } else {
                        let key = hash_key(&(1u8, d, stroke.map(f32::to_bits), scale_q));
                        if let Some(m) = self.rasterize_mask(key, sc.scale, sw, fill_only, &ops) {
                            self.emit_mask(m, sc.tx + m.ox, sc.ty + m.oy, sc.clip, c);
                        }
                    }
                }
                DrawCommand::Polyline {
                    points,
                    color,
                    width,
                } => {
                    let Some((&first, rest)) = points.split_first() else {
                        continue;
                    };
                    let mut ops = Vec::with_capacity(points.len());
                    ops.push(PathOp::MoveTo(first[0], first[1]));
                    for &[x, y] in rest {
                        ops.push(PathOp::LineTo(x, y));
                    }
                    let mut h = DefaultHasher::new();
                    2u8.hash(&mut h);
                    for &[x, y] in points {
                        x.to_bits().hash(&mut h);
                        y.to_bits().hash(&mut h);
                    }
                    width.to_bits().hash(&mut h);
                    ((sc.scale * 100.0).round() as u32).hash(&mut h);
                    if let Some(m) = self.rasterize_mask(h.finish(), sc.scale, *width, false, &ops)
                    {
                        self.emit_mask(m, sc.tx + m.ox, sc.ty + m.oy, sc.clip, col(color));
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_shaped(
        &mut self,
        shaped: &crate::core_text::ShapedLine,
        bx: f32,
        by: f32,
        size: f32,
        scale: f32,
        clip: [f32; 4],
        color: [f32; 4],
    ) {
        for g in &shaped.glyphs {
            let (dx, dy) = (bx + g.x * scale, by - g.y * scale);
            let Some(e) = self
                .atlas
                .rasterize_glyph(&g.font, g.glyph, g.is_color, scale, dx)
            else {
                continue;
            };
            let [qx, qy] = e.quad_origin_px(dx, dy, size);
            let bounds = [qx, qy, e.width as f32, e.height as f32];
            let uv = [
                e.x as f32,
                e.y as f32,
                (e.x + e.width) as f32,
                (e.y + e.height) as f32,
            ];
            let (kind, flags, color0) = if e.is_color {
                (4, 8 | 32, [1.0, 1.0, 1.0, color[3]])
            } else {
                (3, 0, color)
            };
            self.push_prim(
                Prim {
                    bounds,
                    rect: bounds,
                    clip,
                    color0,
                    uv,
                    kind,
                    flags,
                    ..Prim::default()
                },
                None,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_arc(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        start_deg: f32,
        sweep_deg: f32,
        w: f32,
        color: [f32; 4],
        sc: Scope,
    ) {
        let (px, py, pr, pw) = (
            sc.tx + cx * sc.scale,
            sc.ty + cy * sc.scale,
            r * sc.scale,
            w * sc.scale,
        );
        let pad = pr + pw * 0.5 + 2.0;
        self.push_prim(
            Prim {
                bounds: [px - pad, py - pad, pad * 2.0, pad * 2.0],
                rect: [px, py, pr, start_deg.to_radians()],
                clip: sc.clip,
                color0: color,
                p0: [0.0, pw, sc.scale, sweep_deg.to_radians()],
                kind: 8,
                ..Prim::default()
            },
            None,
        );
    }

    fn emit_icon(&mut self, id: IconId, rect: Rect, stroke: f32, color: [f32; 4], sc: Scope) {
        let gs = rect.w.min(rect.h) / 16.0;
        let ps = gs * sc.scale;
        if ps <= 0.01 {
            return;
        }
        let key = hash_key(&(
            3u8,
            id.as_str(),
            (ps * 16.0).round() as u32,
            (stroke * 16.0).round() as u32,
        ));
        let entry = if let Some(&m) = self.masks.get(&key)
            && m.generation == self.atlas.gray.generation
        {
            Some(m)
        } else {
            let spec = icon_spec(id);
            let s_ops = (!spec.stroke.is_empty())
                .then(|| parse_svg_path(spec.stroke).ok())
                .flatten()
                .unwrap_or_default();
            let f_ops = match spec.fill {
                IconFill::Path(d) => parse_svg_path(d).ok(),
                _ => None,
            };
            let circle = match spec.fill {
                IconFill::Circle(x, y, r) => Some((x, y, r)),
                _ => None,
            };
            let pad = (stroke * ps * 0.5).ceil() as i32 + 2;
            let dim = u32::try_from((16.0 * ps).ceil() as i32 + pad * 2)
                .ok()
                .unwrap_or(1)
                .max(1);
            render_cg_mask(
                dim,
                dim,
                -pad as f64,
                -pad as f64,
                f64::from(ps),
                f64::from(stroke),
                &s_ops,
                f_ops.as_deref(),
                circle,
            )
            .and_then(|b| self.store_mask(key, dim, dim, -pad as f32, -pad as f32, &b))
        };
        if let Some(m) = entry {
            let ox = sc.tx + (rect.x + (rect.w - 16.0 * gs) * 0.5) * sc.scale + m.ox;
            let oy = sc.ty + (rect.y + (rect.h - 16.0 * gs) * 0.5) * sc.scale + m.oy;
            self.emit_mask(m, ox, oy, sc.clip, color);
        }
    }

    fn emit_mask(&mut self, m: MaskEntry, x: f32, y: f32, clip: [f32; 4], color: [f32; 4]) {
        let bounds = [x, y, m.w as f32, m.h as f32];
        let uv = [
            m.x as f32,
            m.y as f32,
            (m.x + m.w) as f32,
            (m.y + m.h) as f32,
        ];
        self.push_prim(
            Prim {
                bounds,
                rect: bounds,
                clip,
                color0: color,
                uv,
                kind: 3,
                ..Prim::default()
            },
            None,
        );
    }

    fn rasterize_mask(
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

    fn store_mask(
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

fn is_panel_shadow(tier: &impl Debug) -> bool {
    struct StackBuf {
        buf: [u8; 16],
        len: usize,
    }
    impl std::fmt::Write for StackBuf {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            let b = s.as_bytes();
            let take = b.len().min(self.buf.len().saturating_sub(self.len));
            if let (Some(dst), Some(src)) =
                (self.buf.get_mut(self.len..self.len + take), b.get(..take))
            {
                dst.copy_from_slice(src);
                self.len += take;
            }
            Ok(())
        }
    }
    let mut sb = StackBuf {
        buf: [0; 16],
        len: 0,
    };
    let _ = write!(sb, "{tier:?}");
    sb.buf.get(..sb.len) == Some(b"Panel")
}

fn split_subpaths(ops: &[PathOp]) -> Vec<&[PathOp]> {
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

fn subpaths_disjoint(subs: &[&[PathOp]], scale: f32, stroke: f32, fill_only: bool) -> bool {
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

fn expand(r: [f32; 4], pad: f32) -> [f32; 4] {
    [r[0] - pad, r[1] - pad, r[2] + 2.0 * pad, r[3] + 2.0 * pad]
}

fn font_weight(w: u16) -> FontWeight {
    if w >= 600 {
        FontWeight::Semibold
    } else if w >= 500 {
        FontWeight::Medium
    } else {
        FontWeight::Regular
    }
}

fn hash_key<T: Hash>(v: &T) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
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
fn render_cg_mask(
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

#[cfg(test)]
impl MetalRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_commands_and_plates(
        &mut self,
        cmds: &[DrawCommand],
        plates: &[PlateSpec<'_>],
        measurer: &CoreTextMeasurer,
        dark: bool,
        w_px: u32,
        h_px: u32,
        dpr: f32,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<(), String> {
        self.ensure_targets(w_px, h_px)?;
        autoreleasepool(|_| {
            let cb = self
                .ctx
                .queue
                .commandBuffer()
                .ok_or("command buffer failed")?;
            self.record_pass(cmds, measurer, dark, dpr, w_px as f32, h_px as f32);
            self.sync_atlases()?;
            self.encode_pass(&cb, target, w_px, h_px, true)?;
            for p in plates {
                self.encode_float_plate(&cb, target, p, dpr, w_px, h_px)?;
            }
            cb.commit();
            cb.waitUntilCompleted();
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use vf_gpui::anchor::DomAnchor;
    use vf_gpui::layout::Rect;
    use vf_gpui::scene::DrawCommand;
    use vf_web::app::RenderedAppFrame;

    use crate::headless::HeadlessSurface;
    use crate::ime::TextInputHost;

    #[test]
    fn metal_dual_plane_anchors_block_composer_bleed_and_draw_cmdk_on_top() {
        let mut surface = match HeadlessSurface::new() {
            Ok(s) => s,
            Err(e) if std::env::var("VF_REQUIRE_METAL").as_deref() == Ok("1") => {
                panic!("Metal required: {e}");
            }
            Err(_) => return,
        };
        let comp_rect = Rect::new(20.0, 30.0, 280.0, 44.0);
        let cmdk_rect = Rect::new(20.0, 110.0, 280.0, 36.0);
        let frame_json = json!({
            "scene": {
                "width": 320.0, "height": 200.0, "dpr": 1.0,
                "commands": [DrawCommand::FillRect {
                    rect: Rect::new(0.0, 0.0, 320.0, 200.0),
                    color: "#000000".to_owned(),
                    radius: 0.0,
                }],
                "overlay": [],
                "hit_regions": [],
                "dom_anchors": [
                    DomAnchor::composer("vf-composer", comp_rect, true),
                    DomAnchor::ephemeral_input("vf-cmdk", "palette", cmdk_rect, "Search", "MMMMMM"),
                ],
                "cursor": "default",
                "host": {
                    "left": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
                    "right": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0},
                    "safe_bottom": 0.0,
                    "dock": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
                }
            },
            "content_unchanged": false,
            "overlay_unchanged": false,
            "scrim": {"color": "#14181e", "opacity": 0.8},
            "float_plates": [{
                "rect": {"x": 10.0, "y": 10.0, "w": 300.0, "h": 180.0},
                "radius": 0.0,
                "fill": "#182028",
                "border_top": "#182028",
                "border_bottom": "#182028",
                "shadow_tier": "panel",
                "shadow_color": "rgba(0, 0, 0, 0.0)",
                "opacity": 1.0
            }],
            "composer_text": "WWWWWW",
            "composer_placeholder": "",
            "composer_disabled": false,
            "composer_theme": {
                "foreground": "#ffffff",
                "muted_foreground": "#888888",
                "font_sans": "system-ui",
                "font_size_px": 20.0,
                "line_height_px": 28.0,
                "ui_font_size_px": 16.0,
                "mono_font_size_px": 16.0
            },
            "ephemeral_opacity": 1.0,
            "safe_mode": false,
            "title": "",
            "security_dialog_open": false,
            "reduced_motion": false
        });
        let Ok(frame) = serde_json::from_value::<RenderedAppFrame>(frame_json) else {
            panic!("test RenderedAppFrame failed to deserialize");
        };

        let mut host = TextInputHost::new();
        let _ = host.sync_frame(&frame, ("s1", "main"), 100);
        let overlay = host.build_overlay(&*surface.measurer, true);
        assert!(!overlay.stage1.is_empty());
        assert!(!overlay.stage4.is_empty());

        let Ok(target) = surface.ensure_target(320, 200) else {
            panic!("target creation failed");
        };
        if let Err(err) = surface.renderer.render_app_frame_with_anchors(
            &frame,
            &overlay,
            &surface.measurer,
            true,
            &target,
        ) {
            panic!("render failed: {err}");
        }
        assert!(surface.renderer.has_content_cache);
        assert_eq!(surface.renderer.cached_stage1, overlay.stage1);

        let bgra = surface.renderer.ctx.readback_bgra(&target, 320, 200);
        let max_bright = |x0: u32, y0: u32, x1: u32, y1: u32| -> u8 {
            let mut best = 0u8;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = ((y * 320 + x) * 4) as usize;
                    let r = bgra.get(i + 2).copied().unwrap_or(0);
                    let g = bgra.get(i + 1).copied().unwrap_or(0);
                    let b = bgra.get(i).copied().unwrap_or(0);
                    best = best.max(r).max(g).max(b);
                }
            }
            best
        };

        let composer_peak = max_bright(20, 30, 220, 72);
        assert!(
            composer_peak <= 45,
            "composer text bled through opaque float plate: max channel {composer_peak}"
        );
        let cmdk_peak = max_bright(20, 110, 220, 146);
        assert!(
            cmdk_peak >= 200,
            "cmdk stage4 text did not render above float plate: max channel {cmdk_peak}"
        );

        let mut frame2 = frame;
        frame2.content_unchanged = true;
        frame2.scene.dom_anchors = vec![
            DomAnchor::composer("vf-composer", comp_rect, true),
            DomAnchor::ephemeral_input("vf-cmdk", "palette", cmdk_rect, "Search", "MMMMMM2"),
        ];
        let _ = host.sync_frame(&frame2, ("s1", "main"), 110);
        let overlay2 = host.build_overlay(&*surface.measurer, true);
        assert_eq!(overlay2.stage1, overlay.stage1);
        assert_ne!(overlay2.stage4, overlay.stage4);
        if let Err(err) = surface.renderer.render_app_frame_with_anchors(
            &frame2,
            &overlay2,
            &surface.measurer,
            true,
            &target,
        ) {
            panic!("second render failed: {err}");
        }
        assert!(surface.renderer.has_content_cache);
        assert_eq!(surface.renderer.cached_stage1, overlay2.stage1);
    }

    #[test]
    fn with_context_shares_metal_context_and_isolates_per_window_image_cache() {
        let Ok(first) = super::MetalRenderer::new() else {
            if std::env::var_os("VF_REQUIRE_METAL").is_some() {
                panic!("VF_REQUIRE_METAL=1 set but MetalRenderer::new failed");
            }
            return;
        };
        let Ok(mut second) = super::MetalRenderer::with_context(std::rc::Rc::clone(&first.ctx))
        else {
            panic!("MetalRenderer::with_context failed");
        };
        assert!(std::rc::Rc::ptr_eq(&first.ctx, &second.ctx));
        let pixel = [0u8, 128, 255, 255];
        assert!(
            second
                .set_image_bgra("a".repeat(64).as_str(), 1, 1, &pixel)
                .is_ok()
        );
        assert!(second.has_image(&"a".repeat(64)));
        assert!(!first.has_image(&"a".repeat(64)));
    }
}
