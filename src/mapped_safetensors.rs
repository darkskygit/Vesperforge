//! Read-only SafeTensors header parsing and range validation for host streaming.

use std::{
    collections::BTreeMap,
    fs::File,
    io,
    ops::Range,
    os::unix::fs::FileExt,
};

use serde::Deserialize;

const MAX_HEADER: usize = 100_000_000;

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[derive(Deserialize)]
pub(crate) struct Entry {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub(crate) struct Header {
    pub(crate) entries: BTreeMap<String, serde_json::Value>,
    data_start: usize,
    pub(crate) file_len: usize,
}

impl Header {
    /// Read the header with positional reads, so descriptors that share a file offset can
    /// read it concurrently.
    pub(crate) fn read(file: &File) -> io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(invalid("safetensors input is not a regular file"));
        }
        let file_len = usize::try_from(metadata.len())
            .map_err(|_| invalid("file too large for this address space"))?;
        let mut length = [0; 8];
        file.read_exact_at(&mut length, 0)?;
        let length = usize::try_from(u64::from_le_bytes(length))
            .map_err(|_| invalid("invalid safetensors header length"))?;
        if length == 0 || length >= MAX_HEADER || 8 + length > file_len {
            return Err(invalid("invalid safetensors header length"));
        }
        let data_start = 8 + length;
        let mut json = vec![0; length];
        file.read_exact_at(&mut json, 8)?;
        let mut entries: BTreeMap<_, _> = serde_json::from_slice(&json)?;
        entries.remove("__metadata__");
        Ok(Self {
            entries,
            data_start,
            file_len,
        })
    }

    pub(crate) fn range(&self, entry: &Entry, bytes: usize) -> io::Result<Range<usize>> {
        let [start, end] = entry.data_offsets;
        let absolute_end = self.data_start.checked_add(end);
        if end.checked_sub(start) != Some(bytes)
            || !absolute_end.is_some_and(|end| end <= self.file_len)
        {
            return Err(invalid("invalid safetensors data offsets"));
        }
        Ok(self.data_start + start..self.data_start + end)
    }

    pub(crate) fn byte_range(&self, entry: &Entry) -> io::Result<Range<usize>> {
        let [start, end] = entry.data_offsets;
        match (self.data_start.checked_add(start), self.data_start.checked_add(end)) {
            (Some(s), Some(e)) if start <= end && e <= self.file_len => Ok(s..e),
            _ => Err(invalid("invalid safetensors data offsets")),
        }
    }

    pub(crate) fn span_bytes(&self, entry: &Entry) -> Option<u64> {
        let [start, end] = entry.data_offsets;
        let len = end.checked_sub(start)?;
        let absolute_end = self.data_start.checked_add(end)?;
        (absolute_end <= self.file_len).then_some(len as u64)
    }
}
