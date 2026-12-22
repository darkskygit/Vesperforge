//! Shared limits on RPC messages and workspace payloads.

pub const MAX_STDIO_RPC_FRAME_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_PLUGIN_RPC_FRAME_BYTES: usize = 256 * 1024;
/// Includes the JSON-RPC envelope around a 1 MiB document batch.
pub const MAX_SERVICE_RPC_FRAME_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_PLUGIN_LIVE_STATE_BYTES: usize = 512 * 1024;

pub const MAX_WORKSPACE_TEXT_BYTES: u64 = 4 * 1024 * 1024;
pub const MAX_DIFF_PAYLOAD_BYTES: usize = 2_000_000;
