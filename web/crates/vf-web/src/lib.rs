#![deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

pub mod app;
pub mod builtins;
pub mod composer;
pub mod dialogs;
pub mod recovery;
pub mod ring0;
pub mod rollback;
pub mod slot_panels;
pub mod stage_layout;
pub mod state;
pub mod transcript;
pub mod tree_nav;
pub mod ui;
pub mod view_renderer;

#[cfg(target_arch = "wasm32")]
pub mod wasm_api;
