#![deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

pub mod app;
pub mod bridge;
pub mod browser_measure;
pub mod btw_card;
pub mod composer;
pub mod deck;
pub mod deck_popovers;
pub mod deck_tray;
pub(crate) mod deck_vm;
#[cfg(feature = "visual-fixture")]
pub mod demo;
pub mod dialogs;
pub mod draft_store;
pub mod inspector;
mod global_stage;
pub mod launchpad;
pub mod lightbox;
pub mod layout_row;
pub mod mention_menu;
pub use ui::menu;
pub mod palette;
pub mod pause_card;
pub mod perm_rules;
pub mod plan_row;
pub mod prose;
mod proc_popover;
pub mod pulse;
pub mod rail;
pub mod recovery;
pub mod review_card;
pub mod ring0;
pub mod rollback;
pub(crate) mod context_menu;
pub(crate) mod surfaces;
pub mod state;
pub mod stream;
pub mod syntax;
mod team_feed;
mod team_strip;
mod team_tab;
pub mod tokens;
pub mod tooltip;
mod turn_detail;
pub mod topbar;
pub mod tray_attachments;
pub mod tray_queue;
pub mod ui;
pub mod view_renderer;
pub mod workbench;

#[cfg(target_arch = "wasm32")]
pub mod wasm_api;

mod tree_nav;

#[cfg(test)]
mod prose_steer_resync_tests;
