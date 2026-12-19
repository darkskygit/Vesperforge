use std::collections::HashMap;
use std::fmt::{Debug, Write as _};
use std::ptr::NonNull;
use std::rc::Rc;
use std::time::Instant;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDrawable, MTLLoadAction,
    MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLScissorRect, MTLStoreAction, MTLTexture, MTLTextureUsage,
};
use objc2_quartz_core::CAMetalDrawable;
use vf_gpui::layout::Rect;
use vf_gpui::scene::DrawCommand;
use vf_web::app::RenderedAppFrame;

use crate::atlas::GlyphAtlas;
use crate::color::parse_css_color;
use crate::core_text::CoreTextMeasurer;
use crate::ime::AnchorOverlay;
use crate::metal_ctx::MetalContext;

mod commands;
mod mask;

use commands::expand;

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
mod tests;
