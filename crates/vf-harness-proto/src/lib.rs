#![deny(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

pub mod events;
pub mod expr;
pub mod ext;
pub mod jobs;
pub mod layout;
pub mod models;
pub mod plan;
pub mod review;
pub mod rollback;
pub mod search;
pub mod session;
pub mod team;
pub mod theme;
pub mod tree;
pub mod view;
pub mod workspace;

#[cfg(test)]
mod phase_two_tests;

pub mod fold;
pub mod limits;
