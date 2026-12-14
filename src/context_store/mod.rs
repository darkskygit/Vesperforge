//! Rebuildable context caches. The scheduler owns GPU buffers and calls the
//! write-behind queue only after the fence that commits their contents.

pub mod crypto;
pub mod gc;
pub mod key;
pub mod memory;
pub mod residency;
pub mod ring;
pub mod segment;

pub use crate::governor::{AcquireRoute, DualGateBudget, ResidencyTier};
pub use crypto::EphemeralColdPolicy;
pub use key::{BlockKey, KeyDomain, PayloadKind, RecordId};
pub use memory::{MemoryStats, MemoryStore};
pub use segment::{BlockLease, CELL_BYTES, CellReadRequest, ContextStore, EphemeralStore};
