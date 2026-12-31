use std::{fs::File, io, mem::MaybeUninit, os::fd::AsRawFd, path::Path};

pub(crate) const SHARD_READ_CHUNK: usize = 4 * 1024 * 1024;
#[cfg(target_os = "macos")]
const SHARD_PAGE_MASK: u64 = 16 * 1024 - 1;
#[cfg(not(target_os = "macos"))]
const SHARD_PAGE_MASK: u64 = 0;

#[cfg(target_os = "macos")]
#[repr(align(16384))]
struct AlignedChunk([MaybeUninit<u8>; SHARD_READ_CHUNK]);

pub(crate) struct AlignedScratch {
    #[cfg(target_os = "macos")]
    buf: Box<AlignedChunk>,
}

impl AlignedScratch {
    pub(crate) fn new() -> Self {
        Self {
            #[cfg(target_os = "macos")]
            // SAFETY: every byte of AlignedChunk may be uninitialized.
            buf: unsafe { Box::<AlignedChunk>::new_uninit().assume_init() },
        }
    }
}

pub(crate) fn enable_nocache(_file: &File, _path: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    // SAFETY: the descriptor is live and F_NOCACHE takes an integer argument.
    if unsafe { libc::fcntl(_file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(format!(
            "{}: F_NOCACHE: {}",
            _path.display(),
            io::Error::last_os_error()
        ));
    }
    Ok(())
}

pub(crate) fn pread_aligned_uninit(
    file: &File,
    file_len: u64,
    offset: u64,
    dst: &mut [MaybeUninit<u8>],
    _scratch: &mut AlignedScratch,
) -> io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let end = offset
        .checked_add(dst.len() as u64)
        .ok_or(io::ErrorKind::InvalidInput)?;
    if end > file_len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    #[cfg(target_os = "macos")]
    {
        // APFS cache bypass needs both the file offset and the buffer address page aligned.
        let mut cursor = offset & !SHARD_PAGE_MASK;
        let aligned_end = end
            .checked_add(SHARD_PAGE_MASK)
            .map_or(file_len, |rounded| {
                (rounded & !SHARD_PAGE_MASK).min(file_len)
            });
        while cursor < aligned_end {
            let count = (aligned_end - cursor).min(SHARD_READ_CHUNK as u64) as usize;
            let chunk = &mut _scratch.buf.0[..count];
            pread_chunk(file, cursor, chunk)?;
            let first = offset.max(cursor);
            let last = end.min(cursor + count as u64);
            dst[(first - offset) as usize..(last - offset) as usize]
                .copy_from_slice(&chunk[(first - cursor) as usize..(last - cursor) as usize]);
            cursor += count as u64;
        }
    }
    #[cfg(not(target_os = "macos"))]
    for (index, chunk) in dst.chunks_mut(SHARD_READ_CHUNK).enumerate() {
        pread_chunk(file, offset + (index * SHARD_READ_CHUNK) as u64, chunk)?;
    }
    Ok(())
}

fn pread_chunk(file: &File, offset: u64, chunk: &mut [MaybeUninit<u8>]) -> io::Result<()> {
    pread_chunk_with(file, offset, chunk, |at, dst| {
        // SAFETY: dst provides the stated number of writable bytes and the descriptor is live.
        let n = unsafe { libc::pread(file.as_raw_fd(), dst.as_mut_ptr().cast(), dst.len(), at) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    })
}

fn pread_chunk_with(
    file: &File,
    offset: u64,
    chunk: &mut [MaybeUninit<u8>],
    mut read: impl FnMut(libc::off_t, &mut [MaybeUninit<u8>]) -> io::Result<usize>,
) -> io::Result<()> {
    let page_mask = SHARD_PAGE_MASK as usize;
    let mut done = 0;
    let mut start = 0;
    while done < chunk.len() {
        let at = libc::off_t::try_from(offset + start as u64)
            .map_err(|_| io::ErrorKind::InvalidInput)?;
        let finishing_page = start & page_mask != 0;
        let limit = if finishing_page {
            ((start | page_mask) + 1).min(chunk.len())
        } else {
            chunk.len()
        };
        let n = match read(at, &mut chunk[start..limit]) {
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            result => result?,
        };
        let initialized = start + n;
        if initialized <= done {
            if file.metadata()?.len() < offset + chunk.len() as u64 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            // The aligned retry stalled. Finish this page from the first unread byte.
            start = done;
            continue;
        }
        done = initialized;
        // Rewind a partial page after an aligned read to preserve cache bypass.
        start = if finishing_page {
            done
        } else {
            done & !page_mask
        };
    }
    Ok(())
}

pub(crate) fn pread_aligned(
    file: &File,
    file_len: u64,
    offset: u64,
    dst: &mut [u8],
    scratch: &mut AlignedScratch,
) -> io::Result<()> {
    // SAFETY: both byte types have the same layout and pread only writes initialized bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
    pread_aligned_uninit(file, file_len, offset, dst, scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, io::Write};

    fn scratch_file(label: &str) -> (File, std::path::PathBuf) {
        let path = std::env::temp_dir().join(format!("vf-aligned-{label}-{}", std::process::id()));
        let file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        fs::remove_file(&path).unwrap();
        (file, path)
    }

    #[test]
    fn reads_unaligned_ranges_across_chunks_and_rejects_truncation() {
        let (mut file, path) = scratch_file("read");
        let data: Vec<_> = (0..2 * SHARD_READ_CHUNK + 891)
            .map(|i| (i ^ (i >> 12) ^ (i >> 19)) as u8)
            .collect();
        file.write_all(&data).unwrap();
        enable_nocache(&file, &path).unwrap();

        let mut scratch = AlignedScratch::new();
        let file_len = data.len() as u64;
        for range in [9..data.len(), 16_397..2 * SHARD_READ_CHUNK + 19] {
            let mut dst = vec![0; range.len()];
            pread_aligned(&file, file_len, range.start as u64, &mut dst, &mut scratch).unwrap();
            assert_eq!(data[range], dst);
        }
        pread_aligned(&file, file_len, u64::MAX, &mut [], &mut scratch).unwrap();

        file.set_len(SHARD_READ_CHUNK as u64 + 13).unwrap();
        for (len, offset, expected) in [
            (file_len, file_len - 31, io::ErrorKind::UnexpectedEof),
            (
                file_len,
                SHARD_READ_CHUNK as u64 + 3,
                io::ErrorKind::UnexpectedEof,
            ),
            (u64::MAX, u64::MAX, io::ErrorKind::InvalidInput),
            (u64::MAX, i64::MAX as u64 + 1, io::ErrorKind::InvalidInput),
        ] {
            let err = pread_aligned(&file, len, offset, &mut [0; 32], &mut scratch).unwrap_err();
            assert_eq!(err.kind(), expected, "offset {offset}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn positive_short_read_recovers_from_stalled_rewind_and_realigns() {
        const PAGE: usize = SHARD_PAGE_MASK as usize + 1;
        let (file, _) = scratch_file("short-read");
        let offset = 3 * PAGE;
        let data: Vec<_> = (0..2 * PAGE).map(|i| (i ^ (i >> 8)) as u8).collect();
        file.set_len((offset + data.len()) as u64).unwrap();
        let mut scratch = AlignedScratch::new();
        let chunk = &mut scratch.buf.0[..data.len()];
        let base = chunk.as_ptr() as usize;
        let mut reads = [
            (0, 2 * PAGE, Ok(13)),
            (0, 2 * PAGE, Ok(7)),
            (13, PAGE - 13, Err(io::ErrorKind::Interrupted)),
            (13, PAGE - 13, Ok(9)),
            (22, PAGE - 22, Ok(PAGE - 22)),
            (PAGE, PAGE, Ok(PAGE)),
        ]
        .into_iter();

        pread_chunk_with(&file, offset as u64, chunk, |at, dst| {
            let (start, len, result) = reads.next().expect("unexpected read");
            assert_eq!(at as usize, offset + start);
            assert_eq!(dst.as_ptr() as usize, base + start);
            assert_eq!(dst.len(), len);
            let n = result?;
            for (byte, &expected) in dst.iter_mut().zip(&data[start..start + n]) {
                byte.write(expected);
            }
            Ok(n)
        })
        .unwrap();
        assert!(reads.next().is_none());
        for (byte, expected) in chunk.iter().zip(data) {
            // SAFETY: the successful read initialized the entire chunk.
            assert_eq!(unsafe { byte.assume_init() }, expected);
        }
    }
}
