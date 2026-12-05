//! Dual-gate unified-memory governor, context residency tiers, and single-device work classes.

use serde::{Deserialize, Serialize};

/// Default concurrent lane cap supporting 16+ interleaved agent sessions on unified memory.
pub const DEFAULT_MAX_ACTIVE_LANES: usize = 16;

/// Three-state context residency hierarchy (`Active ⇄ Warm ⇄ Cold`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyTier {
    /// Exclusively mutable GPU KV + recurrent state owned by a running lane.
    Active,
    /// Parked resident session state in unified memory (`0 ms` Move or `O(1)` Rewind).
    Warm,
    /// Self-describing `256 MiB` `.seg` blocks on NVMe accessed via `F_NOCACHE` `preadv`/`pwritev`.
    Cold,
}

/// Minimal-cost transition selected by `activate(hit)` when resuming or forking a prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcquireRoute {
    /// Exact Warm tip match with a single consumer (`0 ms`).
    Move,
    /// Deeper Warm session truncated logically to an earlier recurrent anchor.
    Rewind,
    /// Shared Warm fork source cloned synchronously on device within the same GPU fence.
    Copy,
    /// Singleflight `F_NOCACHE` `preadv` restoration from NVMe `.seg` segments.
    Restore,
}

/// Priority classes scheduled by the single-device GPU coordinator across completion fences.
/// Strict base order: `TextDecodeTick > TextPrefillSlice > ImageBlockGroup` (with aging).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkClass {
    TextDecodeTick = 0,
    TextPrefillSlice = 1,
    ImageBlockGroup = 2,
}

/// Dual-gate memory budget on Apple Silicon unified memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualGateBudget {
    /// Maximum Metal wired / device working set (`device_headroom = metal_cap - projected_wired`).
    pub metal_cap_bytes: u64,
    /// Process physical-footprint ceiling (`policy_cap - projected_peak`).
    pub policy_cap_bytes: u64,
    /// Minimum OS free/reclaimable safety reserve to guarantee zero swap avalanche.
    pub os_reserve_bytes: u64,
    /// Concurrent active stream slot ceiling (`>= 16`).
    pub max_active_lanes: usize,
}

impl DualGateBudget {
    pub fn for_host_memory(total_host_bytes: u64) -> Self {
        let gib = 1_u64 << 30;
        let os_reserve = (total_host_bytes / 16).clamp(8 * gib, 20 * gib);
        let policy_cap = total_host_bytes.saturating_sub(os_reserve);
        let metal_cap = total_host_bytes.saturating_sub(os_reserve + 4 * gib);
        Self {
            metal_cap_bytes: metal_cap,
            policy_cap_bytes: policy_cap,
            os_reserve_bytes: os_reserve,
            max_active_lanes: DEFAULT_MAX_ACTIVE_LANES,
        }
    }

    /// Evaluate both device wired headroom and host physical-footprint / OS headroom.
    pub fn check_admission(
        &self,
        projected_wired_bytes: u64,
        projected_peak_bytes: u64,
        pending_increment_bytes: u64,
        os_available_bytes: u64,
    ) -> Result<DualGateHeadroom, AdmissionDeny> {
        if projected_wired_bytes > self.metal_cap_bytes {
            return Err(AdmissionDeny::DeviceWiredExceeded {
                projected: projected_wired_bytes,
                cap: self.metal_cap_bytes,
            });
        }
        if projected_peak_bytes > self.policy_cap_bytes {
            return Err(AdmissionDeny::PolicyPeakExceeded {
                projected: projected_peak_bytes,
                cap: self.policy_cap_bytes,
            });
        }
        let os_after_reserve = os_available_bytes.saturating_sub(self.os_reserve_bytes);
        if pending_increment_bytes > os_after_reserve {
            return Err(AdmissionDeny::OsReserveExceeded {
                pending_increment: pending_increment_bytes,
                available_after_reserve: os_after_reserve,
            });
        }
        Ok(DualGateHeadroom {
            device_headroom_bytes: self.metal_cap_bytes - projected_wired_bytes,
            host_headroom_bytes: (self.policy_cap_bytes - projected_peak_bytes)
                .min(os_after_reserve - pending_increment_bytes),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualGateHeadroom {
    pub device_headroom_bytes: u64,
    pub host_headroom_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionDeny {
    DeviceWiredExceeded { projected: u64, cap: u64 },
    PolicyPeakExceeded { projected: u64, cap: u64 },
    OsReserveExceeded { pending_increment: u64, available_after_reserve: u64 },
}
