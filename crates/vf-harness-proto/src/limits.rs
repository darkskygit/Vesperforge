//! Shared limits on newline-delimited RPC messages.

pub const MAX_STDIO_RPC_FRAME_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_PLUGIN_RPC_FRAME_BYTES: usize = 256 * 1024;
