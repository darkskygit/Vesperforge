//! ImageIO decoding to premultiplied BGRA8Unorm and lossless PNG encoding.

use std::path::Path;

/// Maximum pixel edge for inline thumbnails before lightbox full resolution.
pub const MAX_BITMAP_EDGE: u32 = 2048;

/// Rasterized image in premultiplied `BGRA8Unorm` layout ready for Metal upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub orig_width: u32,
    pub orig_height: u32,
    pub downscaled: bool,
    pub bgra: Vec<u8>,
}

/// Returns true when `hash` is a 64-character lowercase hexadecimal blob digest.
pub fn is_valid_blob_hash(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Returns true when `id` contains only URL-safe blob identifier characters.
pub fn is_safe_blob_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// Returns true when `bytes` begins with the standard 8-byte PNG signature.
pub fn is_png_bytes(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x89PNG\r\n\x1a\n")
}

/// Returns true when `mime` is an inline image type supported by `ImageIO`.
pub fn is_inline_image_mime(mime: &str) -> bool {
    let base = mime.split(';').next().unwrap_or("").trim();
    matches!(
        base.to_ascii_lowercase().as_str(),
        "image/png"
            | "image/jpeg"
            | "image/webp"
            | "image/gif"
            | "image/tiff"
            | "image/heic"
            | "image/heif"
    )
}

/// Infers a MIME type from a file extension, defaulting to `application/octet-stream`.
pub fn mime_from_extension(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("tif" | "tiff") => "image/tiff",
        Some("heic") => "image/heic",
        Some("heif") => "image/heif",
        Some("svg") => "image/svg+xml",
        Some("pdf") => "application/pdf",
        Some("txt" | "log") => "text/plain",
        Some("md" | "markdown") => "text/markdown",
        Some("json") => "application/json",
        Some("html" | "htm") => "text/html",
        Some("css") => "text/css",
        Some("js" | "mjs") => "text/javascript",
        Some("ts" | "tsx") => "text/typescript",
        Some("csv") => "text/csv",
        Some("xml") => "application/xml",
        Some("yaml" | "yml") => "application/yaml",
        Some("toml") => "application/toml",
        Some("rs") => "text/x-rust",
        _ => "application/octet-stream",
    }
}

/// Computes target dimensions bounded by `max_edge` while preserving aspect ratio.
pub fn bounded_dimensions(width: u32, height: u32, max_edge: Option<u32>) -> (u32, u32, bool) {
    if width == 0 || height == 0 {
        return (0, 0, false);
    }
    let Some(limit) = max_edge.filter(|&e| e > 0) else {
        return (width, height, false);
    };
    let edge = width.max(height);
    if edge <= limit {
        return (width, height, false);
    }
    let scale = f64::from(limit) / f64::from(edge);
    let tw = (f64::from(width) * scale).round().max(1.0) as u32;
    let th = (f64::from(height) * scale).round().max(1.0) as u32;
    (tw, th, true)
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;
    use std::ptr::null;

    use objc2_core_foundation::{
        CFDictionary, CFNumber, CFRetained, CFString, CFType, CGPoint, CGRect, CGSize,
    };
    use objc2_core_graphics::{CGColorSpace, kCGColorSpaceSRGB};

    use super::{DecodedImage, bounded_dimensions};

    type CFDataRef = *const c_void;
    type CFMutableDataRef = *mut c_void;
    type CGImageSourceRef = *const c_void;
    type CGImageDestinationRef = *const c_void;
    type CGImageRef = *const c_void;
    type CGContextRef = *mut c_void;
    type CGColorSpaceRef = *const c_void;

    const K_CG_IMAGE_ALPHA_PREMULTIPLIED_FIRST: u32 = 2;
    const K_CG_BITMAP_BYTE_ORDER_32_LITTLE: u32 = 2 << 12;
    const BGRA_PREMUL_INFO: u32 =
        K_CG_IMAGE_ALPHA_PREMULTIPLIED_FIRST | K_CG_BITMAP_BYTE_ORDER_32_LITTLE;
    const K_CG_INTERPOLATION_HIGH: i32 = 3;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFAllocatorDefault: *const c_void;
        static kCFBooleanTrue: *const c_void;
        fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize) -> CFDataRef;
        fn CFDataCreateMutable(allocator: *const c_void, capacity: isize) -> CFMutableDataRef;
        fn CFDataGetBytePtr(data: CFDataRef) -> *const u8;
        fn CFDataGetLength(data: CFDataRef) -> isize;
        fn CFDictionaryGetValue(dict: *const c_void, key: *const c_void) -> *const c_void;
        fn CFNumberGetValue(number: *const c_void, the_type: isize, value_ptr: *mut c_void)
        -> bool;
        fn CFRelease(cf: *const c_void);
    }

    const K_CF_NUMBER_SINT32_TYPE: isize = 3;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGImageGetWidth(image: CGImageRef) -> usize;
        fn CGImageGetHeight(image: CGImageRef) -> usize;
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: CGColorSpaceRef,
            bitmap_info: u32,
        ) -> CGContextRef;
        fn CGBitmapContextCreateImage(ctx: CGContextRef) -> CGImageRef;
        fn CGContextSetInterpolationQuality(ctx: CGContextRef, quality: i32);
        fn CGContextDrawImage(ctx: CGContextRef, rect: CGRect, image: CGImageRef);
    }

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        static kCGImagePropertyOrientation: &'static CFString;
        static kCGImageSourceCreateThumbnailFromImageAlways: &'static CFString;
        static kCGImageSourceCreateThumbnailWithTransform: &'static CFString;
        static kCGImageSourceThumbnailMaxPixelSize: &'static CFString;
        fn CGImageSourceCreateWithData(data: CFDataRef, options: *const c_void)
        -> CGImageSourceRef;
        fn CGImageSourceCopyPropertiesAtIndex(
            isrc: CGImageSourceRef,
            index: usize,
            options: *const c_void,
        ) -> *const c_void;
        fn CGImageSourceCreateImageAtIndex(
            isrc: CGImageSourceRef,
            index: usize,
            options: *const c_void,
        ) -> CGImageRef;
        fn CGImageSourceCreateThumbnailAtIndex(
            isrc: CGImageSourceRef,
            index: usize,
            options: *const c_void,
        ) -> CGImageRef;
        fn CGImageDestinationCreateWithData(
            data: CFMutableDataRef,
            uti: *const c_void,
            count: usize,
            options: *const c_void,
        ) -> CGImageDestinationRef;
        fn CGImageDestinationAddImage(
            idst: CGImageDestinationRef,
            image: CGImageRef,
            properties: *const c_void,
        );
        fn CGImageDestinationFinalize(idst: CGImageDestinationRef) -> bool;
    }

    struct CfGuard(*const c_void);

    impl CfGuard {
        fn new(ptr: *const c_void) -> Option<Self> {
            (!ptr.is_null()).then_some(Self(ptr))
        }

        fn as_ptr(&self) -> *const c_void {
            self.0
        }
    }

    impl Drop for CfGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    fn srgb_color_space() -> Result<CFRetained<CGColorSpace>, String> {
        CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))
            .ok_or_else(|| "failed to create sRGB color space".to_owned())
    }

    fn create_source(bytes: &[u8]) -> Result<CfGuard, String> {
        if bytes.is_empty() {
            return Err("empty image input".to_owned());
        }
        let len = isize::try_from(bytes.len()).map_err(|_| "image input too large".to_owned())?;
        let cf_data =
            CfGuard::new(unsafe { CFDataCreate(kCFAllocatorDefault, bytes.as_ptr(), len) })
                .ok_or_else(|| "CFDataCreate failed".to_owned())?;
        let source = CfGuard::new(unsafe { CGImageSourceCreateWithData(cf_data.as_ptr(), null()) })
            .ok_or_else(|| "CGImageSourceCreateWithData failed".to_owned())?;
        Ok(source)
    }

    fn rasterize_cg_image(image: CGImageRef, width: u32, height: u32) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 {
            return Err("decoded image has zero dimension".to_owned());
        }
        let w = width as usize;
        let h = height as usize;
        let row_bytes = w
            .checked_mul(4)
            .ok_or_else(|| "image row stride overflow".to_owned())?;
        let total = row_bytes
            .checked_mul(h)
            .ok_or_else(|| "image buffer size overflow".to_owned())?;
        let mut bgra = vec![0u8; total];
        let cs = srgb_color_space()?;
        let cs_ptr: CGColorSpaceRef = (&*cs as *const CGColorSpace).cast();
        let ctx = CfGuard::new(unsafe {
            CGBitmapContextCreate(
                bgra.as_mut_ptr().cast(),
                w,
                h,
                8,
                row_bytes,
                cs_ptr,
                BGRA_PREMUL_INFO,
            )
            .cast()
        })
        .ok_or_else(|| "CGBitmapContextCreate failed".to_owned())?;
        unsafe {
            let ctx_mut: CGContextRef = ctx.as_ptr().cast_mut();
            CGContextSetInterpolationQuality(ctx_mut, K_CG_INTERPOLATION_HIGH);
            let rect = CGRect::new(
                CGPoint::new(0.0, 0.0),
                CGSize::new(f64::from(width), f64::from(height)),
            );
            CGContextDrawImage(ctx_mut, rect, image);
        }
        Ok(bgra)
    }

    fn source_exif_orientation(source: CGImageSourceRef) -> i32 {
        let Some(props) =
            CfGuard::new(unsafe { CGImageSourceCopyPropertiesAtIndex(source, 0, null()) })
        else {
            return 1;
        };
        let key_ptr: *const c_void =
            std::ptr::from_ref(unsafe { kCGImagePropertyOrientation }).cast();
        let val = unsafe { CFDictionaryGetValue(props.as_ptr(), key_ptr) };
        if val.is_null() {
            return 1;
        }
        let mut orient = 1i32;
        let ok = unsafe {
            CFNumberGetValue(
                val,
                K_CF_NUMBER_SINT32_TYPE,
                std::ptr::from_mut(&mut orient).cast(),
            )
        };
        if ok { orient } else { 1 }
    }

    fn create_oriented_image(source: CGImageSourceRef, max_pixel_size: u32) -> Option<CfGuard> {
        let max_num = CFNumber::new_i32(max_pixel_size.max(1) as i32);
        let true_ref: &CFType = unsafe { &*(kCFBooleanTrue.cast::<CFType>()) };
        let opts = unsafe {
            CFDictionary::from_slices(
                &[
                    kCGImageSourceCreateThumbnailFromImageAlways,
                    kCGImageSourceCreateThumbnailWithTransform,
                    kCGImageSourceThumbnailMaxPixelSize,
                ],
                &[true_ref, true_ref, max_num.as_ref()],
            )
        };
        let opts_ptr: *const c_void = std::ptr::from_ref(&*opts).cast();
        CfGuard::new(unsafe { CGImageSourceCreateThumbnailAtIndex(source, 0, opts_ptr) })
    }

    pub fn decode_image_bgra(bytes: &[u8], max_edge: Option<u32>) -> Result<DecodedImage, String> {
        let source = create_source(bytes)?;
        let raw_image =
            CfGuard::new(unsafe { CGImageSourceCreateImageAtIndex(source.as_ptr(), 0, null()) })
                .ok_or_else(|| "unsupported or corrupt image data".to_owned())?;
        let raw_w = u32::try_from(unsafe { CGImageGetWidth(raw_image.as_ptr()) })
            .map_err(|_| "image width overflow".to_owned())?;
        let raw_h = u32::try_from(unsafe { CGImageGetHeight(raw_image.as_ptr()) })
            .map_err(|_| "image height overflow".to_owned())?;
        let raw_max = raw_w.max(raw_h);
        if raw_w == 0 || raw_h == 0 {
            return Err("decoded image has zero dimension".to_owned());
        }

        let orient = source_exif_orientation(source.as_ptr());
        let swapped = matches!(orient, 5..=8);
        let (orig_width, orig_height) = if swapped {
            (raw_h, raw_w)
        } else {
            (raw_w, raw_h)
        };
        let (target_w, target_h, downscaled) =
            bounded_dimensions(orig_width, orig_height, max_edge);
        let request_edge = if downscaled {
            max_edge.unwrap_or(raw_max)
        } else {
            raw_max
        };

        let oriented = create_oriented_image(source.as_ptr(), request_edge);
        let active_img = oriented.as_ref().unwrap_or(&raw_image);
        let (final_w, final_h) = if oriented.is_some() {
            let tw = u32::try_from(unsafe { CGImageGetWidth(active_img.as_ptr()) })
                .unwrap_or(target_w)
                .max(1);
            let th = u32::try_from(unsafe { CGImageGetHeight(active_img.as_ptr()) })
                .unwrap_or(target_h)
                .max(1);
            (tw, th)
        } else {
            (target_w, target_h)
        };
        let bgra = rasterize_cg_image(active_img.as_ptr(), final_w, final_h)?;
        Ok(DecodedImage {
            width: final_w,
            height: final_h,
            orig_width,
            orig_height,
            downscaled,
            bgra,
        })
    }

    fn encode_cg_image_as(
        image: CGImageRef,
        uti: &str,
        orientation: Option<i32>,
    ) -> Result<Vec<u8>, String> {
        let out_data = CfGuard::new(unsafe { CFDataCreateMutable(kCFAllocatorDefault, 0) }.cast())
            .ok_or_else(|| "CFDataCreateMutable failed".to_owned())?;
        let cf_uti = CFString::from_str(uti);
        let uti_ptr: *const c_void = (&*cf_uti as *const CFString).cast();
        let dest = CfGuard::new(unsafe {
            CGImageDestinationCreateWithData(out_data.as_ptr().cast_mut(), uti_ptr, 1, null())
        })
        .ok_or_else(|| format!("CGImageDestinationCreateWithData failed for {uti}"))?;
        let props = orientation.map(|orient| {
            let num = CFNumber::new_i32(orient);
            unsafe {
                CFDictionary::<CFString, CFType>::from_slices(
                    &[kCGImagePropertyOrientation],
                    &[num.as_ref()],
                )
            }
        });
        let props_ptr = props
            .as_ref()
            .map_or(null(), |d| std::ptr::from_ref(&**d).cast());
        unsafe {
            CGImageDestinationAddImage(dest.as_ptr(), image, props_ptr);
            if !CGImageDestinationFinalize(dest.as_ptr()) {
                return Err(format!("CGImageDestinationFinalize failed for {uti}"));
            }
        }
        let len = unsafe { CFDataGetLength(out_data.as_ptr()) };
        if len <= 0 {
            return Err(format!("encoded {uti} output is empty"));
        }
        let ptr = unsafe { CFDataGetBytePtr(out_data.as_ptr()) };
        if ptr.is_null() {
            return Err("CFDataGetBytePtr returned null".to_owned());
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
        Ok(slice.to_vec())
    }

    pub fn encode_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
        let source = create_source(bytes)?;
        let raw_image =
            CfGuard::new(unsafe { CGImageSourceCreateImageAtIndex(source.as_ptr(), 0, null()) })
                .ok_or_else(|| "failed to decode source image for PNG encoding".to_owned())?;
        let raw_w = u32::try_from(unsafe { CGImageGetWidth(raw_image.as_ptr()) }).unwrap_or(1);
        let raw_h = u32::try_from(unsafe { CGImageGetHeight(raw_image.as_ptr()) }).unwrap_or(1);
        let oriented = create_oriented_image(source.as_ptr(), raw_w.max(raw_h));
        let active = oriented.as_ref().unwrap_or(&raw_image);
        encode_cg_image_as(active.as_ptr(), "public.png", None)
    }

    /// Encodes premultiplied `BGRA8Unorm` pixels using `ImageIO` for `uti`, optionally tagging
    /// an EXIF orientation property.
    pub fn encode_bgra_as_with_orientation(
        width: u32,
        height: u32,
        bgra: &[u8],
        uti: &str,
        orientation: Option<i32>,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 {
            return Err("cannot encode empty image".to_owned());
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "image size overflow".to_owned())?;
        if bgra.len() < expected {
            return Err("BGRA buffer shorter than width * height * 4".to_owned());
        }
        let mut copy = bgra.get(..expected).unwrap_or(&[]).to_vec();
        let cs = srgb_color_space()?;
        let cs_ptr: CGColorSpaceRef = (&*cs as *const CGColorSpace).cast();
        let ctx = CfGuard::new(unsafe {
            CGBitmapContextCreate(
                copy.as_mut_ptr().cast(),
                width as usize,
                height as usize,
                8,
                (width as usize) * 4,
                cs_ptr,
                BGRA_PREMUL_INFO,
            )
            .cast()
        })
        .ok_or_else(|| "CGBitmapContextCreate failed".to_owned())?;
        let image = CfGuard::new(unsafe { CGBitmapContextCreateImage(ctx.as_ptr().cast_mut()) })
            .ok_or_else(|| "CGBitmapContextCreateImage failed".to_owned())?;
        encode_cg_image_as(image.as_ptr(), uti, orientation)
    }

    /// Encodes premultiplied `BGRA8Unorm` pixels into an `ImageIO` UTI format such as `public.png`,
    /// `public.jpeg`, or `public.tiff`.
    pub fn encode_bgra_as(
        width: u32,
        height: u32,
        bgra: &[u8],
        uti: &str,
    ) -> Result<Vec<u8>, String> {
        encode_bgra_as_with_orientation(width, height, bgra, uti, None)
    }
}

/// Decodes PNG, JPEG, WebP, GIF, TIFF, or HEIC bytes into premultiplied `BGRA8Unorm` pixels.
#[cfg(target_os = "macos")]
pub fn decode_image_bgra(bytes: &[u8], max_edge: Option<u32>) -> Result<DecodedImage, String> {
    macos::decode_image_bgra(bytes, max_edge)
}

/// Decodes image bytes into premultiplied `BGRA8Unorm` pixels (unavailable on non-macOS hosts).
#[cfg(not(target_os = "macos"))]
pub fn decode_image_bgra(_bytes: &[u8], _max_edge: Option<u32>) -> Result<DecodedImage, String> {
    Err("ImageIO decoding is only available on macOS".to_owned())
}

/// Converts any `ImageIO`-supported image buffer into a lossless PNG byte stream.
#[cfg(target_os = "macos")]
pub fn encode_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
    macos::encode_png(bytes)
}

/// Converts image bytes into PNG (unavailable on non-macOS hosts).
#[cfg(not(target_os = "macos"))]
pub fn encode_png(_bytes: &[u8]) -> Result<Vec<u8>, String> {
    Err("ImageIO PNG encoding is only available on macOS".to_owned())
}

/// Encodes premultiplied `BGRA8Unorm` pixels using `ImageIO` for the given UTI.
#[cfg(target_os = "macos")]
pub fn encode_bgra_as(width: u32, height: u32, bgra: &[u8], uti: &str) -> Result<Vec<u8>, String> {
    macos::encode_bgra_as(width, height, bgra, uti)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_validate_hashes_mimes_and_bounds() {
        assert!(is_valid_blob_hash(&"a1".repeat(32)));
        assert!(!is_valid_blob_hash(&"A1".repeat(32)));
        assert!(!is_valid_blob_hash("short"));
        assert!(is_safe_blob_id("abc_123-XYZ"));
        assert!(!is_safe_blob_id("../etc/passwd"));
        assert!(is_png_bytes(b"\x89PNG\r\n\x1a\nrest"));
        assert!(!is_png_bytes(b"JFIF"));
        assert!(is_inline_image_mime("image/png; charset=binary"));
        assert!(is_inline_image_mime("image/HEIC"));
        assert!(!is_inline_image_mime("application/pdf"));
        assert_eq!(mime_from_extension(Path::new("photo.HEIC")), "image/heic");
        assert_eq!(mime_from_extension(Path::new("notes.md")), "text/markdown");
        assert_eq!(
            mime_from_extension(Path::new("archive.bin")),
            "application/octet-stream"
        );
        assert_eq!(
            bounded_dimensions(4096, 2048, Some(MAX_BITMAP_EDGE)),
            (2048, 1024, true)
        );
        assert_eq!(
            bounded_dimensions(800, 600, Some(MAX_BITMAP_EDGE)),
            (800, 600, false)
        );
        assert_eq!(bounded_dimensions(4096, 2048, None), (4096, 2048, false));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn image_io_decodes_png_jpeg_tiff_and_bounds_max_edge() {
        // 2x2 premultiplied BGRA8: top-left opaque red, top-right opaque green,
        // bottom-left opaque blue, bottom-right half-transparent white (premultiplied 128).
        let src_bgra: Vec<u8> = vec![
            0, 0, 255, 255, // (0,0) red -> B=0, G=0, R=255, A=255
            0, 255, 0, 255, // (1,0) green -> B=0, G=255, R=0, A=255
            255, 0, 0, 255, // (0,1) blue -> B=255, G=0, R=0, A=255
            128, 128, 128, 128, // (1,1) premultiplied translucent white
        ];

        let png_bytes = encode_bgra_as(2, 2, &src_bgra, "public.png")
            .unwrap_or_else(|e| panic!("encode png failed: {e}"));
        assert!(is_png_bytes(&png_bytes));

        let decoded_png = decode_image_bgra(&png_bytes, None)
            .unwrap_or_else(|e| panic!("decode png failed: {e}"));
        assert_eq!(decoded_png.width, 2);
        assert_eq!(decoded_png.height, 2);
        assert_eq!(decoded_png.orig_width, 2);
        assert_eq!(decoded_png.orig_height, 2);
        assert!(!decoded_png.downscaled);
        assert_eq!(decoded_png.bgra.get(0..4), Some(&[0, 0, 255, 255][..]));
        assert_eq!(decoded_png.bgra.get(4..8), Some(&[0, 255, 0, 255][..]));
        assert_eq!(decoded_png.bgra.get(8..12), Some(&[255, 0, 0, 255][..]));
        let alpha_px = decoded_png.bgra.get(12..16).unwrap_or(&[]);
        assert_eq!(alpha_px.len(), 4);
        assert!(alpha_px.get(3).copied().unwrap_or(0).abs_diff(128) <= 2);

        // TIFF round-trip to lossless PNG via encode_png.
        let tiff_bytes = encode_bgra_as(2, 2, &src_bgra, "public.tiff")
            .unwrap_or_else(|e| panic!("encode tiff failed: {e}"));
        assert!(!is_png_bytes(&tiff_bytes));
        let roundtrip_png =
            encode_png(&tiff_bytes).unwrap_or_else(|e| panic!("encode_png from tiff failed: {e}"));
        assert!(is_png_bytes(&roundtrip_png));
        let decoded_rt = decode_image_bgra(&roundtrip_png, None)
            .unwrap_or_else(|e| panic!("decode roundtrip png failed: {e}"));
        assert_eq!(decoded_rt.width, 2);
        assert_eq!(decoded_rt.height, 2);
        assert_eq!(decoded_rt.bgra.get(0..4), Some(&[0, 0, 255, 255][..]));

        // JPEG decode verifying BGRA channel order (opaque red stays red-dominant).
        let mut solid_red = vec![0u8; 8 * 8 * 4];
        for px in solid_red.chunks_exact_mut(4) {
            if let Some(r) = px.get_mut(2) {
                *r = 255;
            }
            if let Some(a) = px.get_mut(3) {
                *a = 255;
            }
        }
        let jpeg_bytes = encode_bgra_as(8, 8, &solid_red, "public.jpeg")
            .unwrap_or_else(|e| panic!("encode jpeg failed: {e}"));
        let decoded_jpg = decode_image_bgra(&jpeg_bytes, None)
            .unwrap_or_else(|e| panic!("decode jpeg failed: {e}"));
        assert_eq!(decoded_jpg.width, 8);
        assert_eq!(decoded_jpg.height, 8);
        let b0 = decoded_jpg.bgra.first().copied().unwrap_or(255);
        let g0 = decoded_jpg.bgra.get(1).copied().unwrap_or(255);
        let r0 = decoded_jpg.bgra.get(2).copied().unwrap_or(0);
        let a0 = decoded_jpg.bgra.get(3).copied().unwrap_or(0);
        assert!(r0 > 220 && g0 < 35 && b0 < 35 && a0 == 255);

        // Large image downscale capped at MAX_BITMAP_EDGE = 2048.
        let large_w = 2400u32;
        let large_h = 1200u32;
        let large_bgra = vec![255u8; (large_w as usize) * (large_h as usize) * 4];
        let large_png = encode_bgra_as(large_w, large_h, &large_bgra, "public.png")
            .unwrap_or_else(|e| panic!("encode large png failed: {e}"));
        let bounded = decode_image_bgra(&large_png, Some(MAX_BITMAP_EDGE))
            .unwrap_or_else(|e| panic!("decode bounded png failed: {e}"));
        assert!(bounded.downscaled);
        assert_eq!(bounded.orig_width, large_w);
        assert_eq!(bounded.orig_height, large_h);
        assert_eq!(bounded.width, MAX_BITMAP_EDGE);
        assert_eq!(bounded.height, 1024);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn image_io_applies_exif_orientation_without_aspect_distortion() {
        let raw_bgra = vec![255u8; 8 * 4 * 4];
        let rotated_tiff =
            macos::encode_bgra_as_with_orientation(8, 4, &raw_bgra, "public.tiff", Some(6))
                .unwrap_or_else(|e| panic!("encode oriented tiff failed: {e}"));

        let full = decode_image_bgra(&rotated_tiff, None)
            .unwrap_or_else(|e| panic!("decode oriented full failed: {e}"));
        assert_eq!((full.width, full.height), (4, 8));
        assert_eq!((full.orig_width, full.orig_height), (4, 8));
        assert!(!full.downscaled);

        let scaled = decode_image_bgra(&rotated_tiff, Some(4))
            .unwrap_or_else(|e| panic!("decode oriented thumb failed: {e}"));
        assert_eq!((scaled.width, scaled.height), (2, 4));
        assert_eq!((scaled.orig_width, scaled.orig_height), (4, 8));
        assert!(scaled.downscaled);

        let png =
            encode_png(&rotated_tiff).unwrap_or_else(|e| panic!("encode oriented png failed: {e}"));
        let decoded_png = decode_image_bgra(&png, None)
            .unwrap_or_else(|e| panic!("decode re-encoded png failed: {e}"));
        assert_eq!((decoded_png.width, decoded_png.height), (4, 8));
    }
}
