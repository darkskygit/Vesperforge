use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLLibrary, MTLOrigin, MTLPixelFormat, MTLRegion, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerState, MTLSize, MTLStorageMode, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};

const SHADER_SRC: &str = include_str!("shader.metal");

/// Holds the Metal device, command queue, compiled 2D pipelines, and texture samplers.
pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub prim_pipe: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub blur_pipe: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub linear_sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    pub nearest_sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

impl MetalContext {
    /// Initializes the system Metal device and compiles the embedded 2D shader library.
    pub fn new() -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device available")?;
        let queue = device
            .newCommandQueue()
            .ok_or("failed to create Metal command queue")?;
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER_SRC), None)
            .map_err(|e| format!("Metal shader compile failed: {e}"))?;
        let (prim_pipe, blur_pipe) = (
            build_pipe(&device, &lib, "prim_vert", "prim_frag", true)?,
            build_pipe(&device, &lib, "blur_vert", "blur_frag", false)?,
        );
        let (linear_sampler, nearest_sampler) = (
            build_sampler(&device, MTLSamplerMinMagFilter::Linear)?,
            build_sampler(&device, MTLSamplerMinMagFilter::Nearest)?,
        );
        Ok(Self {
            device,
            queue,
            prim_pipe,
            blur_pipe,
            linear_sampler,
            nearest_sampler,
        })
    }

    /// Allocates a 2D `MTLTexture` in shared storage for CPU upload or readback.
    pub fn create_texture(
        &self,
        w: u32,
        h: u32,
        fmt: MTLPixelFormat,
        usage: MTLTextureUsage,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
        self.create_texture_with_mode(w, h, fmt, usage, MTLStorageMode::Shared)
    }

    /// Allocates a GPU-private 2D `MTLTexture` for lossless tile-compressed render targets.
    pub fn create_private_texture(
        &self,
        w: u32,
        h: u32,
        fmt: MTLPixelFormat,
        usage: MTLTextureUsage,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
        self.create_texture_with_mode(w, h, fmt, usage, MTLStorageMode::Private)
    }

    fn create_texture_with_mode(
        &self,
        w: u32,
        h: u32,
        fmt: MTLPixelFormat,
        usage: MTLTextureUsage,
        mode: MTLStorageMode,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                fmt,
                w.max(1) as usize,
                h.max(1) as usize,
                false,
            )
        };
        desc.setUsage(usage);
        desc.setStorageMode(mode);
        self.device
            .newTextureWithDescriptor(&desc)
            .ok_or_else(|| "failed to create Metal texture".to_owned())
    }

    /// Uploads tightly packed pixel bytes into a 2D texture.
    pub fn upload_texture(
        &self,
        tex: &ProtocolObject<dyn MTLTexture>,
        w: u32,
        h: u32,
        bpp: u32,
        bytes: &[u8],
    ) {
        self.upload_texture_rows(tex, w, 0, h, bpp, bytes);
    }

    /// Uploads a contiguous horizontal band `[y0..y0 + rows)` into a 2D texture.
    pub fn upload_texture_rows(
        &self,
        tex: &ProtocolObject<dyn MTLTexture>,
        w: u32,
        y0: u32,
        rows: u32,
        bpp: u32,
        bytes: &[u8],
    ) {
        if w == 0 || rows == 0 {
            return;
        }
        let row_bytes = (w as usize).saturating_mul(bpp as usize);
        let start = (y0 as usize).saturating_mul(row_bytes);
        let Some(slice) = bytes.get(start..) else {
            return;
        };
        if let Some(ptr) = NonNull::new(slice.as_ptr().cast_mut().cast()) {
            let r = MTLRegion {
                origin: MTLOrigin {
                    x: 0,
                    y: y0 as usize,
                    z: 0,
                },
                size: MTLSize {
                    width: w as usize,
                    height: rows as usize,
                    depth: 1,
                },
            };
            unsafe { tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(r, 0, ptr, row_bytes) };
        }
    }

    /// Allocates a shared `MTLBuffer` initialized from a typed slice.
    pub fn buffer_from_slice<T>(
        &self,
        data: &[T],
    ) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let len = std::mem::size_of_val(data).max(16);
        if data.is_empty() {
            return self
                .device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared);
        }
        unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::new(data.as_ptr().cast_mut().cast())?,
                len,
                MTLResourceOptions::StorageModeShared,
            )
        }
    }

    /// Copies a `BGRA8Unorm` texture back into host memory.
    pub fn readback_bgra(&self, tex: &ProtocolObject<dyn MTLTexture>, w: u32, h: u32) -> Vec<u8> {
        let row = (w as usize).saturating_mul(4);
        let mut out = vec![0u8; row.saturating_mul(h as usize)];
        if let Some(ptr) = NonNull::new(out.as_mut_ptr().cast()) {
            let r = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: w as usize,
                    height: h as usize,
                    depth: 1,
                },
            };
            unsafe { tex.getBytes_bytesPerRow_fromRegion_mipmapLevel(ptr, row, r, 0) };
        }
        out
    }
}

fn build_pipe(
    dev: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    v: &str,
    f: &str,
    blend: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
    let (vf, ff) = (
        lib.newFunctionWithName(&NSString::from_str(v)).ok_or(v)?,
        lib.newFunctionWithName(&NSString::from_str(f)).ok_or(f)?,
    );
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vf));
    desc.setFragmentFunction(Some(&ff));
    let att = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    att.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    if blend {
        att.setBlendingEnabled(true);
        att.setRgbBlendOperation(MTLBlendOperation::Add);
        att.setAlphaBlendOperation(MTLBlendOperation::Add);
        att.setSourceRGBBlendFactor(MTLBlendFactor::One);
        att.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        att.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        att.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    }
    dev.newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| format!("pipeline {f}: {e}"))
}

fn build_sampler(
    dev: &ProtocolObject<dyn MTLDevice>,
    filter: MTLSamplerMinMagFilter,
) -> Result<Retained<ProtocolObject<dyn MTLSamplerState>>, String> {
    let desc = MTLSamplerDescriptor::new();
    desc.setMinFilter(filter);
    desc.setMagFilter(filter);
    desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
    desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
    dev.newSamplerStateWithDescriptor(&desc)
        .ok_or_else(|| "failed to create Metal sampler".to_owned())
}
