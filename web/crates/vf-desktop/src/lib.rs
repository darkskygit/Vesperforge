#![deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

pub mod clipboard;
pub mod color;
pub mod deep_link;
#[cfg(feature = "visual-fixture")]
pub mod demo_assets;
pub mod editor;
pub mod endpoint;
pub mod file_drop;
pub mod http_sse;
pub mod image_io;
pub mod ime;
pub mod keychain;
pub mod live_transport;
pub mod macos_menu;
pub mod notifications;
pub mod storage;
pub mod svg_path;
pub mod transport;

#[cfg(target_os = "macos")]
pub mod atlas;
#[cfg(all(target_os = "macos", feature = "visual-fixture"))]
pub mod bench;
#[cfg(target_os = "macos")]
pub mod core_text;
#[cfg(target_os = "macos")]
pub mod headless;
#[cfg(target_os = "macos")]
pub mod metal_ctx;
#[cfg(target_os = "macos")]
pub mod renderer;
#[cfg(target_os = "macos")]
pub mod window;
