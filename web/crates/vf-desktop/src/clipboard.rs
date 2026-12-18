//! Native macOS NSPasteboard text, image, and file clipboard integration.

use std::path::PathBuf;

/// Typed payload resolved from the system clipboard in priority order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClipboardContent {
    Files(Vec<PathBuf>),
    ImagePng { bytes: Vec<u8>, file_name: String },
    Text(String),
    Empty,
}

/// Resolves clipboard candidates in priority order: files, then PNG/TIFF image, then plain text.
pub fn select_clipboard_content<F>(
    files: Vec<PathBuf>,
    png: Option<Vec<u8>>,
    tiff: Option<Vec<u8>>,
    text: Option<String>,
    convert_tiff: F,
) -> ClipboardContent
where
    F: FnOnce(&[u8]) -> Result<Vec<u8>, String>,
{
    if !files.is_empty() {
        return ClipboardContent::Files(files);
    }
    if let Some(bytes) = png
        && !bytes.is_empty()
    {
        return ClipboardContent::ImagePng {
            bytes,
            file_name: "pasted-image.png".to_owned(),
        };
    }
    if let Some(raw_tiff) = tiff
        && !raw_tiff.is_empty()
        && let Ok(bytes) = convert_tiff(&raw_tiff)
        && !bytes.is_empty()
    {
        return ClipboardContent::ImagePng {
            bytes,
            file_name: "pasted-image.png".to_owned(),
        };
    }
    if let Some(s) = text
        && !s.is_empty()
    {
        return ClipboardContent::Text(s);
    }
    ClipboardContent::Empty
}

#[cfg(target_os = "macos")]
mod macos {
    use std::path::PathBuf;

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use objc2_foundation::{NSData, NSString, NSURL};

    use super::{ClipboardContent, select_clipboard_content};
    use crate::image_io;

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}

    fn general_pasteboard() -> *mut AnyObject {
        unsafe { msg_send![class!(NSPasteboard), generalPasteboard] }
    }

    fn read_file_urls(pb: *mut AnyObject) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let file_url_type = NSString::from_str("public.file-url");
        let items: *mut AnyObject = unsafe { msg_send![pb, pasteboardItems] };
        if !items.is_null() {
            let count: usize = unsafe { msg_send![items, count] };
            for idx in 0..count {
                let item: *mut AnyObject = unsafe { msg_send![items, objectAtIndex: idx] };
                if item.is_null() {
                    continue;
                }
                let raw_url: Option<Retained<NSString>> =
                    unsafe { msg_send![item, stringForType: &*file_url_type] };
                if let Some(raw_url) = raw_url
                    && let Some(url) = NSURL::URLWithString(&raw_url)
                    && url.isFileURL()
                    && let Some(path) = url.path()
                {
                    let pb_path = PathBuf::from(path.to_string());
                    if pb_path.exists() {
                        out.push(pb_path);
                    }
                }
            }
        }
        if !out.is_empty() {
            return out;
        }
        let legacy_type = NSString::from_str("NSFilenamesPboardType");
        let plist: *mut AnyObject = unsafe { msg_send![pb, propertyListForType: &*legacy_type] };
        if plist.is_null() {
            return out;
        }
        let is_array: bool = unsafe { msg_send![plist, isKindOfClass: class!(NSArray)] };
        if !is_array {
            return out;
        }
        let count: usize = unsafe { msg_send![plist, count] };
        for idx in 0..count {
            let entry: *mut AnyObject = unsafe { msg_send![plist, objectAtIndex: idx] };
            if entry.is_null() {
                continue;
            }
            let is_str: bool = unsafe { msg_send![entry, isKindOfClass: class!(NSString)] };
            if !is_str {
                continue;
            }
            let utf8: *const std::ffi::c_char = unsafe { msg_send![entry, UTF8String] };
            if !utf8.is_null()
                && let Ok(s) = unsafe { std::ffi::CStr::from_ptr(utf8) }.to_str()
            {
                let pb_path = PathBuf::from(s);
                if pb_path.exists() {
                    out.push(pb_path);
                }
            }
        }
        out
    }

    pub fn read_clipboard() -> ClipboardContent {
        autoreleasepool(|_| {
            let pb = general_pasteboard();
            if pb.is_null() {
                return ClipboardContent::Empty;
            }
            let files = read_file_urls(pb);
            let png_type = NSString::from_str("public.png");
            let png: Option<Vec<u8>> = unsafe {
                let data: Option<Retained<NSData>> = msg_send![pb, dataForType: &*png_type];
                data.map(|d| d.to_vec())
            };
            let tiff_type = NSString::from_str("public.tiff");
            let tiff: Option<Vec<u8>> = if png.as_ref().is_some_and(|b| !b.is_empty()) {
                None
            } else {
                unsafe {
                    let data: Option<Retained<NSData>> = msg_send![pb, dataForType: &*tiff_type];
                    data.map(|d| d.to_vec())
                }
            };
            let text_type = NSString::from_str("public.utf8-plain-text");
            let text: Option<String> = unsafe {
                let raw: Option<Retained<NSString>> = msg_send![pb, stringForType: &*text_type];
                raw.map(|s| s.to_string())
            };
            select_clipboard_content(files, png, tiff, text, image_io::encode_png)
        })
    }

    pub fn write_clipboard_text(text: &str) -> bool {
        autoreleasepool(|_| {
            let pb = general_pasteboard();
            if pb.is_null() {
                return false;
            }
            let ns_text = NSString::from_str(text);
            let text_type = NSString::from_str("public.utf8-plain-text");
            unsafe {
                let _: isize = msg_send![pb, clearContents];
                msg_send![pb, setString: &*ns_text, forType: &*text_type]
            }
        })
    }

    pub fn write_clipboard_png(png_bytes: &[u8]) -> bool {
        autoreleasepool(|_| {
            let pb = general_pasteboard();
            if pb.is_null() || png_bytes.is_empty() {
                return false;
            }
            let ns_data = NSData::with_bytes(png_bytes);
            let png_type = NSString::from_str("public.png");
            unsafe {
                let _: isize = msg_send![pb, clearContents];
                msg_send![pb, setData: &*ns_data, forType: &*png_type]
            }
        })
    }
}

/// Reads the system clipboard in priority order: files, image, then plain text.
#[cfg(target_os = "macos")]
pub fn read_clipboard() -> ClipboardContent {
    macos::read_clipboard()
}

/// Reads the system clipboard (empty placeholder on non-macOS hosts).
#[cfg(not(target_os = "macos"))]
pub fn read_clipboard() -> ClipboardContent {
    ClipboardContent::Empty
}

/// Writes UTF-8 plain text to the system clipboard.
#[cfg(target_os = "macos")]
pub fn write_clipboard_text(text: &str) -> bool {
    macos::write_clipboard_text(text)
}

/// Writes UTF-8 plain text to the system clipboard (no-op on non-macOS hosts).
#[cfg(not(target_os = "macos"))]
pub fn write_clipboard_text(_text: &str) -> bool {
    false
}

/// Writes PNG image bytes to the system clipboard.
#[cfg(target_os = "macos")]
pub fn write_clipboard_png(png_bytes: &[u8]) -> bool {
    macos::write_clipboard_png(png_bytes)
}

/// Writes PNG image bytes to the system clipboard (no-op on non-macOS hosts).
#[cfg(not(target_os = "macos"))]
pub fn write_clipboard_png(_png_bytes: &[u8]) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipboard_priority_prefers_files_then_image_then_text() {
        let files = vec![PathBuf::from("/tmp/sample.png")];
        let picked = select_clipboard_content(
            files.clone(),
            Some(vec![1, 2, 3]),
            Some(vec![4, 5, 6]),
            Some("fallback text".to_owned()),
            |_| Ok(vec![9]),
        );
        assert_eq!(picked, ClipboardContent::Files(files));

        let picked_png = select_clipboard_content(
            Vec::new(),
            Some(vec![0x89, 0x50, 0x4e, 0x47]),
            Some(vec![4, 5, 6]),
            Some("fallback text".to_owned()),
            |_| Ok(vec![9]),
        );
        assert_eq!(
            picked_png,
            ClipboardContent::ImagePng {
                bytes: vec![0x89, 0x50, 0x4e, 0x47],
                file_name: "pasted-image.png".to_owned(),
            }
        );

        let picked_tiff = select_clipboard_content(
            Vec::new(),
            None,
            Some(vec![0x49, 0x49, 0x2a, 0x00]),
            Some("fallback text".to_owned()),
            |raw| Ok(vec![raw.len() as u8, 0x50]),
        );
        assert_eq!(
            picked_tiff,
            ClipboardContent::ImagePng {
                bytes: vec![4, 0x50],
                file_name: "pasted-image.png".to_owned(),
            }
        );

        let picked_text = select_clipboard_content(
            Vec::new(),
            None,
            Some(vec![1, 2]),
            Some("hello clipboard".to_owned()),
            |_| Err("bad tiff".to_owned()),
        );
        assert_eq!(
            picked_text,
            ClipboardContent::Text("hello clipboard".to_owned())
        );

        let picked_empty =
            select_clipboard_content(Vec::new(), None, None, Some(String::new()), |_| {
                Err("unused".to_owned())
            });
        assert_eq!(picked_empty, ClipboardContent::Empty);
    }
}
