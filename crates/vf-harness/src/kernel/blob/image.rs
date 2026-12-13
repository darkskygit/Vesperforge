//! The display size of an image from its header, without decoding pixels.
//!
//! It reads PNG, JPEG, WebP and GIF headers within the first `HEAD_BYTES` bytes. In a JPEG or a
//! PNG an EXIF orientation that turns the image a quarter swaps width and height, as a browser
//! decodes it. A WebP keeps its encoded size, because a browser does not apply its EXIF
//! orientation. Unknown, truncated or malformed headers give `None`.

/// Bytes of the file the parser looks at, at most.
const HEAD_BYTES: usize = 512 * 1024;

/// Width and height in pixels as a browser shows the image, or `None` when the bytes are not a
/// readable PNG, JPEG, WebP or GIF image.
pub(crate) fn display_size(bytes: &[u8]) -> Option<[u32; 2]> {
    let head = &bytes[..bytes.len().min(HEAD_BYTES)];
    let (width, height, orientation) = if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        png(head)?
    } else if head.starts_with(&[0xff, 0xd8]) {
        jpeg(head)?
    } else if head.starts_with(b"RIFF") && head.get(8..12) == Some(b"WEBP") {
        webp(head)?
    } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        (le16(head, 6)?, le16(head, 8)?, 1)
    } else {
        return None;
    };
    if width == 0 || height == 0 {
        return None;
    }
    // Orientations 5 to 8 turn the image a quarter.
    Some(if (5..=8).contains(&orientation) {
        [height, width]
    } else {
        [width, height]
    })
}

fn be16(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at.checked_add(2)?)?;
    Some(u32::from(u16::from_be_bytes([b[0], b[1]])))
}

fn le16(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at.checked_add(2)?)?;
    Some(u32::from(u16::from_le_bytes([b[0], b[1]])))
}

fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn le24(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at.checked_add(3)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], 0]))
}

fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// `IHDR` gives the size. An `eXIf` chunk before the image data gives the orientation.
fn png(bytes: &[u8]) -> Option<(u32, u32, u16)> {
    if bytes.get(12..16) != Some(b"IHDR") || be32(bytes, 8)? != 13 {
        return None;
    }
    let (width, height) = (be32(bytes, 16)?, be32(bytes, 20)?);
    let mut orientation = 1;
    let mut at = 8usize;
    while let (Some(len), Some(kind)) = (be32(bytes, at), bytes.get(at + 4..at + 8)) {
        let start = at + 8;
        let end = start.checked_add(usize::try_from(len).ok()?)?;
        match kind {
            b"IDAT" | b"IEND" => break,
            b"eXIf" => {
                orientation = bytes
                    .get(start..end)
                    .and_then(tiff_orientation)
                    .unwrap_or(1);
                break;
            }
            _ => {}
        }
        // The chunk ends with a four byte CRC.
        at = end.checked_add(4)?;
    }
    Some((width, height, orientation))
}

/// The first start of frame gives the size. An `APP1` EXIF segment before it gives the
/// orientation.
fn jpeg(bytes: &[u8]) -> Option<(u32, u32, u16)> {
    let mut orientation = 1;
    let mut at = 2usize;
    loop {
        if *bytes.get(at)? != 0xff {
            return None;
        }
        // Fill bytes may pad a marker.
        while *bytes.get(at + 1)? == 0xff {
            at += 1;
        }
        let marker = *bytes.get(at + 1)?;
        at += 2;
        match marker {
            // Markers without a length.
            0x01 | 0xd0..=0xd7 => continue,
            // The image data starts before any frame header.
            0xd9 | 0xda => return None,
            _ => {}
        }
        let len = usize::try_from(be16(bytes, at)?).ok()?;
        if len < 2 {
            return None;
        }
        let segment = bytes.get(at + 2..at + len);
        match marker {
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                let frame = segment?;
                return Some((be16(frame, 3)?, be16(frame, 1)?, orientation));
            }
            0xe1 => {
                if let Some(tiff) = segment.and_then(|s| s.strip_prefix(b"Exif\0\0")) {
                    orientation = tiff_orientation(tiff).unwrap_or(orientation);
                }
            }
            _ => {}
        }
        at += len;
    }
}

/// `VP8 `, `VP8L` or `VP8X` gives the encoded size. An `EXIF` chunk does not turn it, as a
/// browser decodes the image unturned.
fn webp(bytes: &[u8]) -> Option<(u32, u32, u16)> {
    let kind = bytes.get(12..16)?;
    let data = 20usize;
    match kind {
        b"VP8 " => {
            // A frame tag of three bytes, then the start code of a key frame.
            if bytes.get(data + 3..data + 6) != Some(&[0x9d, 0x01, 0x2a]) {
                return None;
            }
            Some((
                le16(bytes, data + 6)? & 0x3fff,
                le16(bytes, data + 8)? & 0x3fff,
                1,
            ))
        }
        b"VP8L" => {
            if *bytes.get(data)? != 0x2f {
                return None;
            }
            let bits = le32(bytes, data + 1)?;
            Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1, 1))
        }
        b"VP8X" => Some((le24(bytes, data + 4)? + 1, le24(bytes, data + 7)? + 1, 1)),
        _ => None,
    }
}

/// The orientation tag of the first image directory of a TIFF stream.
fn tiff_orientation(tiff: &[u8]) -> Option<u16> {
    let big = match tiff.get(0..4)? {
        b"MM\0*" => true,
        b"II*\0" => false,
        _ => return None,
    };
    let u16_at = |at: usize| {
        let b = tiff.get(at..at.checked_add(2)?)?;
        Some(if big {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    };
    let u32_at = |at: usize| {
        let b = tiff.get(at..at.checked_add(4)?)?;
        Some(if big {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let ifd = usize::try_from(u32_at(4)?).ok()?;
    let entries = usize::from(u16_at(ifd)?);
    (0..entries).find_map(|index| {
        let entry = ifd.checked_add(2)?.checked_add(index.checked_mul(12)?)?;
        // Tag 0x0112 is the orientation, one SHORT value.
        (u16_at(entry)? == 0x0112 && u16_at(entry + 2)? == 3)
            .then(|| u16_at(entry + 8))
            .flatten()
            .filter(|orientation| (1..=8).contains(orientation))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiff(orientation: u16, big: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let u16b = |v: u16| {
            if big {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        let u32b = |v: u32| {
            if big {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        };
        out.extend_from_slice(if big { b"MM\0*" } else { b"II*\0" });
        out.extend_from_slice(&u32b(8));
        out.extend_from_slice(&u16b(1));
        out.extend_from_slice(&u16b(0x0112));
        out.extend_from_slice(&u16b(3));
        out.extend_from_slice(&u32b(1));
        out.extend_from_slice(&u16b(orientation));
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&u32b(0));
        out
    }

    fn png(width: u32, height: u32, exif: Option<Vec<u8>>) -> Vec<u8> {
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |kind: &[u8], data: &[u8]| {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(kind);
            out.extend_from_slice(data);
            out.extend_from_slice(&[0; 4]);
        };
        let mut ihdr = width.to_be_bytes().to_vec();
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        chunk(b"IHDR", &ihdr);
        if let Some(exif) = exif {
            chunk(b"eXIf", &exif);
        }
        chunk(b"IDAT", &[0; 4]);
        chunk(b"IEND", &[]);
        out
    }

    fn jpeg(width: u16, height: u16, orientation: Option<u16>) -> Vec<u8> {
        let mut out = vec![0xff, 0xd8];
        // A JFIF segment, then fill bytes before the next marker.
        out.extend_from_slice(&[0xff, 0xe0, 0, 16]);
        out.extend_from_slice(b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
        if let Some(orientation) = orientation {
            let mut app1 = b"Exif\0\0".to_vec();
            app1.extend_from_slice(&tiff(orientation, true));
            out.extend_from_slice(&[0xff, 0xff, 0xe1]);
            out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(&app1);
        }
        out.extend_from_slice(&[0xff, 0xc0, 0, 11, 8]);
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0]);
        out.extend_from_slice(&[0xff, 0xda, 0, 2, 0xff, 0xd9]);
        out
    }

    fn riff(chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut body = b"WEBP".to_vec();
        for (kind, data) in chunks {
            body.extend_from_slice(*kind);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
            if data.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn vp8(width: u16, height: u16) -> Vec<u8> {
        let mut data = vec![0x10, 0x02, 0x00, 0x9d, 0x01, 0x2a];
        data.extend_from_slice(&width.to_le_bytes());
        data.extend_from_slice(&height.to_le_bytes());
        data.extend_from_slice(&[0; 4]);
        riff(&[(b"VP8 ", data)])
    }

    fn vp8l(width: u32, height: u32) -> Vec<u8> {
        let bits = (width - 1) | ((height - 1) << 14);
        let mut data = vec![0x2f];
        data.extend_from_slice(&bits.to_le_bytes());
        riff(&[(b"VP8L", data)])
    }

    fn vp8x(width: u32, height: u32, orientation: Option<u16>) -> Vec<u8> {
        let mut header = vec![if orientation.is_some() { 0x08 } else { 0 }, 0, 0, 0];
        header.extend_from_slice(&(width - 1).to_le_bytes()[..3]);
        header.extend_from_slice(&(height - 1).to_le_bytes()[..3]);
        let mut chunks = vec![(b"VP8X", header)];
        if let Some(orientation) = orientation {
            chunks.push((b"EXIF", tiff(orientation, false)));
        }
        riff(&chunks)
    }

    fn gif(width: u16, height: u16) -> Vec<u8> {
        let mut out = b"GIF89a".to_vec();
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, b';']);
        out
    }

    #[test]
    fn headers_give_the_displayed_size() {
        let cases: Vec<(&str, Vec<u8>, Option<[u32; 2]>)> = vec![
            ("portrait png", png(30, 40, None), Some([30, 40])),
            (
                "png turned by exif",
                png(30, 40, Some(tiff(6, true))),
                Some([40, 30]),
            ),
            (
                "png mirrored by exif",
                png(30, 40, Some(tiff(2, false))),
                Some([30, 40]),
            ),
            ("portrait jpeg", jpeg(30, 40, None), Some([30, 40])),
            ("jpeg turned by exif", jpeg(40, 30, Some(6)), Some([30, 40])),
            (
                "jpeg turned the other way",
                jpeg(40, 30, Some(8)),
                Some([30, 40]),
            ),
            ("jpeg upside down", jpeg(40, 30, Some(3)), Some([40, 30])),
            ("lossy webp", vp8(320, 200), Some([320, 200])),
            ("lossless webp", vp8l(16_384, 7), Some([16_384, 7])),
            ("extended webp", vp8x(300, 100, None), Some([300, 100])),
            // A browser decodes a WebP unturned, whatever its EXIF orientation says.
            (
                "extended webp with an exif turn",
                vp8x(300, 100, Some(6)),
                Some([300, 100]),
            ),
            ("gif", gif(12, 34), Some([12, 34])),
            ("empty", Vec::new(), None),
            ("text", b"just some text".to_vec(), None),
            ("zero sized png", png(0, 40, None), None),
            ("zero sized gif", gif(12, 0), None),
            ("bad orientation", jpeg(40, 30, Some(9)), Some([40, 30])),
        ];
        for (name, bytes, expected) in cases {
            assert_eq!(display_size(&bytes), expected, "{name}");
        }
    }

    #[test]
    fn broken_headers_give_none_and_never_panic() {
        let samples = [
            png(30, 40, Some(tiff(6, true))),
            jpeg(40, 30, Some(6)),
            vp8(320, 200),
            vp8l(64, 32),
            vp8x(300, 100, Some(5)),
            gif(12, 34),
        ];
        for sample in &samples {
            // Every cut and every flipped byte parses without a panic.
            for len in 0..sample.len() {
                let _ = display_size(&sample[..len]);
            }
            for at in 0..sample.len() {
                let mut bad = sample.clone();
                bad[at] ^= 0xff;
                let _ = display_size(&bad);
            }
        }
        // A header cut before its size gives none.
        assert_eq!(display_size(&png(30, 40, None)[..20]), None);
        assert_eq!(display_size(&jpeg(30, 40, None)[..24]), None);
        assert_eq!(display_size(&vp8(320, 200)[..28]), None);
        assert_eq!(display_size(&gif(12, 34)[..8]), None);
        // Malformed headers give none.
        let mut no_ihdr = png(30, 40, None);
        no_ihdr[12..16].copy_from_slice(b"IHDX");
        assert_eq!(display_size(&no_ihdr), None);
        assert_eq!(display_size(&[0xff, 0xd8, 0xff, 0xda, 0, 2]), None);
        assert_eq!(display_size(&[0xff, 0xd8, 0xff, 0xe0, 0, 1]), None);
        let mut bad_vp8 = vp8(320, 200);
        bad_vp8[23] = 0;
        assert_eq!(display_size(&bad_vp8), None);
        // A segment length that runs past the end stops the scan.
        let mut long = jpeg(30, 40, None);
        long[4..6].copy_from_slice(&0xfff0u16.to_be_bytes());
        assert_eq!(display_size(&long), None);
    }
}
