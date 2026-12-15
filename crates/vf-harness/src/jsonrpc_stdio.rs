use std::io;

use serde::Serialize;
use tokio::io::{AsyncBufRead, AsyncBufReadExt};

pub(crate) use vf_harness_proto::limits::{MAX_PLUGIN_RPC_FRAME_BYTES, MAX_STDIO_RPC_FRAME_BYTES};

#[derive(Clone, Copy)]
pub(crate) enum OversizePolicy {
    SkipAndReport,
    Disconnect,
}

pub(crate) enum InboundFrame {
    Line(Vec<u8>),
    Oversize,
}

pub(crate) enum FrameReadError {
    Oversize,
    Eof,
    Io(io::Error),
}

/// Reads through one newline, retaining a final partial line for callers that accept it.
/// Keeps partial input in `buffer` so callers can interrupt a strict read in a select.
pub(crate) async fn read_jsonl_frame(
    reader: &mut (impl AsyncBufRead + Unpin),
    buffer: &mut Vec<u8>,
    limit: usize,
    policy: OversizePolicy,
) -> Result<InboundFrame, FrameReadError> {
    let mut oversize = false;
    loop {
        let chunk = reader.fill_buf().await.map_err(FrameReadError::Io)?;
        if chunk.is_empty() {
            break;
        }
        let end = chunk.iter().position(|&b| b == b'\n');
        let len = end.map_or(chunk.len(), |i| i + 1);
        if !oversize && len > limit - buffer.len() {
            if matches!(policy, OversizePolicy::Disconnect) {
                return Err(FrameReadError::Oversize);
            }
            buffer.clear();
            oversize = true;
        }
        if !oversize {
            let needed = buffer.len() + len;
            if needed > buffer.capacity() {
                let capacity = buffer.capacity().saturating_mul(2).clamp(needed, limit);
                buffer.reserve_exact(capacity - buffer.len());
            }
            buffer.extend_from_slice(&chunk[..len]);
        }
        reader.consume(len);
        if end.is_some() {
            break;
        }
    }
    if oversize {
        Ok(InboundFrame::Oversize)
    } else if buffer.is_empty() {
        Err(FrameReadError::Eof)
    } else {
        Ok(InboundFrame::Line(std::mem::take(buffer)))
    }
}

pub(crate) fn encode_jsonl(value: &impl Serialize) -> Result<Vec<u8>, serde_json::Error> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}
