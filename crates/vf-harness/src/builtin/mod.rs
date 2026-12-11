//! `Origin::Core` providers: built-in tools, the core guard and the model backend.

pub(crate) mod fs_write;
pub mod guard;
pub mod llm;
pub mod tools;

use std::sync::Arc;

use crate::ext::{Contribution, Item, Origin};

/// Every built-in contribution: `read`, `edit`, `write`, `bash` and the core guard.
pub fn core_contributions(mode: guard::PermissionMode) -> Vec<Contribution> {
    let mut out: Vec<Contribution> = tools::core_tools()
        .into_iter()
        .map(|tool| Contribution {
            origin: Origin::Core,
            plugin_id: "core".to_owned(),
            order: 0,
            item: Item::Tool(tool),
        })
        .collect();
    out.push(Contribution {
        origin: Origin::Core,
        plugin_id: "core.guard".to_owned(),
        order: 0,
        item: Item::Guard(Arc::new(guard::CoreGuard { mode })),
    });
    out
}
