pub(crate) mod aligned_io;
pub mod anima;
pub mod bailing_loader;
pub mod bench_memory;
pub mod chat;
pub mod cli_args;
pub mod context_store;
pub mod deepseek41_engram;
pub mod deepseek41_loader;
pub mod dflash2;
pub mod dialect;
mod engram_stream;
pub mod ernie55_chat;
pub mod ernie55_loader;
pub mod gguf;
mod glm53;
mod glm_embed;
pub mod glm_wired;
pub mod governor;
pub mod grammar;
pub mod h3_cond;
pub mod h3_image;
pub mod image_flow;
pub mod image_job;
pub mod image_manifest;
pub mod inkling2_loader;
pub mod krea2;
pub mod load_policy;
mod mapped_safetensors;
pub mod moss;
pub mod moss_lora;
pub mod nemochonk_loader;
mod oqh;
mod ple;
pub mod paths;
pub mod precision;
pub mod protocol;
pub mod quant_config;
pub mod quant_convert;
pub mod quantize;
pub mod reclaim_telemetry;
pub mod sampling;
pub mod scheduler;
pub mod sentinel;
pub mod session_cache;
pub mod signal;
pub mod stream_parser;
pub mod text;
pub mod text_engine;
pub mod upscale;
pub mod vision;
mod sha256;
mod weight_digest;

#[cfg(test)]
pub(crate) fn signal_test_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}
