//! Dual-gate unified-memory governor and single-device work classes.

use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
    time::Duration,
};

use serde::{Deserialize, Serialize};

/// Default concurrent lane cap supporting 16+ interleaved agent sessions on unified memory.
pub const DEFAULT_MAX_ACTIVE_LANES: usize = 16;

/// Priority classes scheduled by the single-device GPU coordinator across completion fences.
/// Strict base order: `TextDecodeTick > TextPrefillSlice > ImageBlockGroup > ModelLoadShard`
/// (with aging).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkClass {
    TextDecodeTick = 0,
    TextPrefillSlice = 1,
    ImageBlockGroup = 2,
    ModelLoadShard = 3,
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
        let os_reserve = if total_host_bytes >= 64 * gib {
            (total_host_bytes / 16).clamp(8 * gib, 20 * gib)
        } else {
            (total_host_bytes.saturating_mul(3) / 16).min(8 * gib)
        };
        let metal_margin = (total_host_bytes / 16).clamp(3 * gib / 2, 4 * gib);
        let policy_cap = total_host_bytes.saturating_sub(os_reserve);
        let metal_cap = policy_cap.saturating_sub(metal_margin);
        Self {
            metal_cap_bytes: metal_cap,
            policy_cap_bytes: policy_cap,
            os_reserve_bytes: os_reserve,
            max_active_lanes: DEFAULT_MAX_ACTIVE_LANES,
        }
    }

    /// Clamp the Metal wired cap to the device working set limit when reported.
    pub fn clamp_metal_cap(&mut self, recommended_max_working_set: u64) {
        if recommended_max_working_set > 0 {
            self.metal_cap_bytes = self.metal_cap_bytes.min(recommended_max_working_set);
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
        if os_available_bytes < self.os_reserve_bytes || pending_increment_bytes > os_after_reserve {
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

/// Active model demand registered with [`WiredLimitArbiter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WiredDemand {
    /// Wired memory required by this model while resident (summed across active slots).
    pub resident_wired_bytes: u64,
    /// Optional total wired ceiling requested by this model family (maxed across active slots).
    pub target_wired_bytes: Option<u64>,
    /// Optional MLX buffer-cache ceiling (minimum across active slots wins).
    pub cache_limit_bytes: Option<u64>,
}

/// Opaque handle identifying a registered active slot in [`WiredLimitArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WiredSlotId(u64);

/// Memory counters sampled after executing steps 3 through 5 of the physical unload barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnloadBarrierSnapshot {
    pub active_bytes: u64,
    pub peak_bytes: u64,
    pub cache_bytes: u64,
}

/// Synchronous Metal/MLX allocator limit and barrier operations used by [`WiredLimitArbiter`].
pub trait LimitBackend: Send + Sync {
    fn exchange_wired_limit(&self, requested: u64) -> Result<u64, String>;
    fn exchange_cache_limit(&self, requested: u64) -> Result<u64, String>;
    fn purge_tls_caches(&self);
    fn sync_all_streams(&self) -> Result<(), String>;
    fn clear_cache(&self) -> Result<(), String>;
    fn memory_counters(&self) -> Option<UnloadBarrierSnapshot>;
}

/// Production MLX/Metal backend for [`WiredLimitArbiter`].
#[derive(Debug)]
pub struct MlxLimitBackend {
    _private: (),
}

impl LimitBackend for MlxLimitBackend {
    fn exchange_wired_limit(&self, requested: u64) -> Result<u64, String> {
        let mut previous = 0;
        if unsafe { vf_text_wired_exchange(requested, &mut previous) } {
            Ok(previous)
        } else {
            Err("MLX rejected the wired limit".into())
        }
    }

    fn exchange_cache_limit(&self, requested: u64) -> Result<u64, String> {
        let mut previous = 0;
        if unsafe { vf_bench_exchange_cache_limit(requested, &mut previous) } {
            Ok(previous)
        } else {
            Err("MLX rejected the buffer-cache limit".into())
        }
    }

    fn purge_tls_caches(&self) {
        unsafe { vf_device_purge_tls_caches() };
    }

    fn sync_all_streams(&self) -> Result<(), String> {
        if unsafe { vf_device_sync_all_streams() } {
            Ok(())
        } else {
            Err("MLX failed to synchronize all streams".into())
        }
    }

    fn clear_cache(&self) -> Result<(), String> {
        if unsafe { vf_device_clear_cache() } {
            Ok(())
        } else {
            Err("MLX failed to clear buffer cache".into())
        }
    }

    fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> {
        let (mut active_bytes, mut peak_bytes, mut cache_bytes) = (0, 0, 0);
        unsafe { vf_mlx_memory(&mut active_bytes, &mut peak_bytes, &mut cache_bytes) };
        Some(UnloadBarrierSnapshot {
            active_bytes,
            peak_bytes,
            cache_bytes,
        })
    }
}

/// Let the driver unpin a previous process's pool while sampling fresh headroom.
pub fn wait_for_wired_memory(
    mut limits: [u64; 4],
    attempts: usize,
    needed: u64,
    mut admitted: impl FnMut([u64; 4]) -> bool,
    mut resample: impl FnMut() -> Option<[u64; 4]>,
) -> Result<[u64; 4], crate::text::TextError> {
    const GIB: f64 = (1_u64 << 30) as f64;
    for step in 0..attempts {
        if admitted(limits) {
            break;
        }
        if crate::signal::interrupted() {
            return Err(crate::text::TextError::interrupted());
        }
        if step == 4 {
            eprintln!(
                "vesperforge: waiting for GPU memory to settle (need {:.2} GiB reclaimable, currently {:.2} GiB)",
                needed as f64 / GIB,
                limits[1] as f64 / GIB,
            );
        }
        if let Some(updated) = resample() {
            limits = updated;
        }
    }
    Ok(limits)
}

pub fn resample_wired_memory() -> Option<[u64; 4]> {
    std::thread::sleep(Duration::from_millis(250));
    crate::bench_memory::wired_limits()
}

/// Destroy any MLX streams created on the current thread before the thread exits so
/// subsequent `get_streams()` barrier sweeps never encounter a dead worker stream.
pub fn clear_thread_streams() {
    unsafe { vf_device_clear_thread_streams() };
}

#[derive(Default)]
struct ArbiterState {
    next_id: u64,
    slots: BTreeMap<WiredSlotId, ArbiterSlot>,
    metal_cap_bytes: Option<u64>,
    default_cache_limit_bytes: Option<u64>,
    initial_wired_limit: Option<u64>,
    initial_cache_limit: Option<u64>,
    current_wired_limit: Option<u64>,
    current_cache_limit: Option<u64>,
}

#[derive(Clone, Copy)]
struct ArbiterSlot {
    demand: WiredDemand,
    cache_ceiling: bool,
    lease: bool,
}

impl ArbiterState {
    fn aggregated(&self) -> (Option<u64>, Option<u64>) {
        let mut resident_sum = 0u64;
        let mut target_max = None::<u64>;
        let mut cache_min = self.default_cache_limit_bytes;
        let mut scoped_cache = None::<u64>;
        for slot in self.slots.values() {
            let demand = slot.demand;
            resident_sum = resident_sum.saturating_add(demand.resident_wired_bytes);
            if let Some(target) = demand.target_wired_bytes {
                target_max = Some(target_max.map_or(target, |cur| cur.max(target)));
            }
            if let Some(cache) = demand.cache_limit_bytes {
                let limit = if slot.cache_ceiling { &mut scoped_cache } else { &mut cache_min };
                *limit = Some(limit.map_or(cache, |cur| cur.min(cache)));
            }
        }
        let wired = if self.slots.is_empty() {
            None
        } else {
            let raw = match (resident_sum > 0, target_max) {
                (true, Some(target)) => Some(resident_sum.max(target)),
                (true, None) => Some(resident_sum),
                (false, Some(target)) => Some(target),
                (false, None) => None,
            };
            raw.map(|limit| self.metal_cap_bytes.map_or(limit, |cap| limit.min(cap)))
        };
        let cache = match scoped_cache {
            Some(cap) => Some(cache_min.or(self.initial_cache_limit).map_or(cap, |base| base.min(cap))),
            None => cache_min,
        };
        (wired, cache)
    }
}

/// Process-wide Metal wired and MLX cache-limit arbiter.
///
/// Aggregates active model demands under one lock, raises limits before allocations,
/// lowers limits only after the unload fence finishes, and restores process initial limits
/// on drop.
pub struct WiredLimitArbiter<B: LimitBackend = MlxLimitBackend> {
    backend: B,
    state: Mutex<ArbiterState>,
}

impl WiredLimitArbiter<MlxLimitBackend> {
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<WiredLimitArbiter<MlxLimitBackend>> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::with_backend(MlxLimitBackend { _private: () }, None, None))
    }
}

impl<B: LimitBackend> WiredLimitArbiter<B> {
    pub fn with_backend(
        backend: B,
        metal_cap_bytes: Option<u64>,
        default_cache_limit_bytes: Option<u64>,
    ) -> Self {
        Self {
            backend,
            state: Mutex::new(ArbiterState {
                metal_cap_bytes,
                default_cache_limit_bytes,
                ..ArbiterState::default()
            }),
        }
    }

    /// Update the server-wide metal cap and optional default cache ceiling.
    /// Raises wired / tightens cache immediately if needed.
    pub fn configure(
        &self,
        metal_cap_bytes: Option<u64>,
        default_cache_limit_bytes: Option<u64>,
    ) -> Result<(), String> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let prev_metal_cap = state.metal_cap_bytes;
        let prev_default_cache = state.default_cache_limit_bytes;
        state.metal_cap_bytes = metal_cap_bytes;
        state.default_cache_limit_bytes = default_cache_limit_bytes;
        let (desired_wired, desired_cache) = state.aggregated();
        if let Err(err) = self.apply_tighter_locked(&mut state, desired_wired, desired_cache) {
            state.metal_cap_bytes = prev_metal_cap;
            state.default_cache_limit_bytes = prev_default_cache;
            return Err(err);
        }
        Ok(())
    }

    /// Set only the server-wide default MLX buffer-cache limit (for example in image-only serving).
    pub fn set_default_cache_limit(&self, bytes: u64) -> Result<(), String> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let prev_default_cache = state.default_cache_limit_bytes;
        state.default_cache_limit_bytes = Some(bytes);
        let (desired_wired, desired_cache) = state.aggregated();
        if let Err(err) = self.apply_tighter_locked(&mut state, desired_wired, desired_cache) {
            state.default_cache_limit_bytes = prev_default_cache;
            return Err(err);
        }
        Ok(())
    }

    /// Register a demand whose lifetime owns its contribution to the limits.
    pub fn lease(&self, demand: WiredDemand) -> Result<WiredLease<'_, B>, String> {
        self.lease_with_ceiling(demand, false)
    }

    pub fn cache_ceiling_lease(&self, bytes: u64) -> Result<WiredLease<'_, B>, String> {
        self.lease_with_ceiling(
            WiredDemand { cache_limit_bytes: Some(bytes), ..WiredDemand::default() }, true,
        )
    }

    fn lease_with_ceiling(&self, demand: WiredDemand, cache_ceiling: bool) -> Result<WiredLease<'_, B>, String> {
        let (id, previous) = self.acquire(ArbiterSlot { demand, cache_ceiling, lease: true })?;
        Ok(WiredLease {
            arbiter: self,
            id: Some(id),
            previous,
        })
    }

    pub fn acquire_slot(&self, demand: WiredDemand) -> Result<WiredSlotId, String> {
        self.acquire(ArbiterSlot { demand, cache_ceiling: false, lease: false }).map(|(id, _)| id)
    }

    fn acquire(&self, slot: ArbiterSlot) -> Result<(WiredSlotId, (u64, u64)), String> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let (previous_wired, previous_cache) = (state.current_wired_limit, state.current_cache_limit);
        state.next_id = state.next_id.checked_add(1).expect("wired slot id overflow");
        let id = WiredSlotId(state.next_id);
        state.slots.insert(id, slot);
        let (desired_wired, desired_cache) = state.aggregated();
        let result = self.apply_tighter_locked(&mut state, desired_wired, desired_cache).and_then(|()| {
            // The first exchange reveals MLX's baseline. Apply that baseline if the lease
            // only caps the cache and the baseline is already tighter.
            if slot.demand.cache_limit_bytes.is_some() {
                let (_, cache) = state.aggregated();
                self.apply_cache_locked(&mut state, cache)?;
            }
            Ok(())
        });
        if let Err(err) = result {
            state.slots.remove(&id);
            return Err(err);
        }
        Ok((id, (
            previous_wired.or(state.initial_wired_limit).unwrap_or(0),
            previous_cache.or(state.initial_cache_limit).unwrap_or(0),
        )))
    }

    /// Update an existing slot's demand (for example after settled resident weight measurement).
    /// Raises wired / tightens cache immediately, while deferring relaxation until a fence.
    pub fn update_slot(&self, id: WiredSlotId, demand: WiredDemand) -> Result<(), String> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let Some(slot) = state.slots.get_mut(&id) else {
            return Err("unknown wired arbiter slot".into());
        };
        let previous = slot.demand;
        slot.demand = demand;
        let (desired_wired, desired_cache) = state.aggregated();
        if let Err(err) = self.apply_tighter_locked(&mut state, desired_wired, desired_cache) {
            if let Some(slot) = state.slots.get_mut(&id) {
                slot.demand = previous;
            }
            return Err(err);
        }
        Ok(())
    }

    /// Reconcile the actual wired limit after rolling back a temporary increase.
    pub fn settle_wired_limit(&self) -> Result<(), String> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let (desired, _) = state.aggregated();
        if let Some(target) = desired.or(state.initial_wired_limit)
            && state.current_wired_limit.is_some_and(|current| target < current)
        {
            self.backend.sync_all_streams()?;
            self.backend.clear_cache()?;
            self.backend.exchange_wired_limit(target)?;
            state.current_wired_limit = desired;
        }
        Ok(())
    }

    /// Finish unloading a model that can retry a failed fence.
    pub fn complete_unload_barrier(&self, id: WiredSlotId) -> Result<UnloadBarrierSnapshot, String> {
        self.release_slot(id, true)
    }

    /// Retire the demand of a dropped owner. A later successful fence can lower the
    /// limits if this fence fails.
    pub fn retire_slot(&self, id: WiredSlotId) -> Result<UnloadBarrierSnapshot, String> {
        self.release_slot(id, false)
    }

    fn release_slot(&self, id: WiredSlotId, retryable: bool) -> Result<UnloadBarrierSnapshot, String> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let slot = state.slots.remove(&id).ok_or("unknown wired arbiter slot")?;
        let (wired, cache) = state.aggregated();
        let cache_only = slot.lease && slot.demand.resident_wired_bytes == 0
            && slot.demand.target_wired_bytes.is_none();
        let mut setting_limits = false;
        let result = if cache_only {
            self.apply_lease_cache(&mut state, cache).map(|()| UnloadBarrierSnapshot::default())
        } else {
            self.backend.purge_tls_caches();
            self.backend.sync_all_streams().and_then(|()| self.backend.clear_cache()).and_then(|()| {
                let snapshot = self.backend.memory_counters().unwrap_or_default();
                setting_limits = true;
                self.apply_exact_locked(&mut state, wired, cache)?;
                Ok(snapshot)
            })
        };
        if let Err(error) = &result && retryable {
            state.slots.insert(id, slot);
            if setting_limits {
                let (wired, cache) = state.aggregated();
                if let Err(rollback) = self.apply_tighter_locked(&mut state, wired, cache) {
                    return Err(format!("{error}. Could not restore active allocator limits: {rollback}"));
                }
            }
        }
        result
    }

    /// Drain GPU work before destroying a resident model's resources.
    pub fn sync_before_unload(&self) -> Result<(), String> {
        self.backend.sync_all_streams()
    }

    /// Purge TLS caches, synchronize all streams, and clear the allocator cache without
    /// retiring any active model slot (used after L1 light table eviction).
    pub fn purge_and_sync(&self) -> Result<UnloadBarrierSnapshot, String> {
        let _state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        self.backend.purge_tls_caches();
        self.backend.sync_all_streams()?;
        self.backend.clear_cache()?;
        Ok(self.backend.memory_counters().unwrap_or_default())
    }

    /// Synchronize all streams, clear cache, and restore process initial limits.
    pub fn restore_initial(&self) -> Result<(), String> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        self.backend.purge_tls_caches();
        self.backend.sync_all_streams()?;
        self.backend.clear_cache()?;
        self.apply_exact_locked(&mut state, None, None)?;
        state.slots.clear();
        Ok(())
    }

    pub fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> {
        self.backend.memory_counters()
    }

    pub fn current_limits(&self) -> (Option<u64>, Option<u64>) {
        let state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        (state.current_wired_limit, state.current_cache_limit)
    }

    pub fn active_slot_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|err| err.into_inner()).slots.len()
    }

    fn apply_tighter_locked(
        &self,
        state: &mut ArbiterState,
        desired_wired: Option<u64>,
        desired_cache: Option<u64>,
    ) -> Result<(), String> {
        let prev_initial_wired = state.initial_wired_limit;
        let prev_current_wired = state.current_wired_limit;
        let mut rollback_wired = None;
        if let Some(target) = desired_wired
            && state.current_wired_limit.is_none_or(|cur| target > cur)
        {
            let previous = self.backend.exchange_wired_limit(target)?;
            state.initial_wired_limit.get_or_insert(previous);
            state.current_wired_limit = Some(target);
            rollback_wired = Some(prev_current_wired.unwrap_or(previous));
        }
        let cache_result = (|| -> Result<(), String> {
            if let Some(target) = desired_cache
                && state.current_cache_limit.is_none_or(|cur| target < cur)
            {
                self.backend.sync_all_streams()?;
                self.backend.clear_cache()?;
                let previous = self.backend.exchange_cache_limit(target)?;
                state.initial_cache_limit.get_or_insert(previous);
                state.current_cache_limit = Some(target);
            }
            Ok(())
        })();
        if let Err(err) = cache_result {
            if let Some(restore_wired) = rollback_wired
                && self.backend.exchange_wired_limit(restore_wired).is_ok()
            {
                state.initial_wired_limit = prev_initial_wired;
                state.current_wired_limit = prev_current_wired;
            }
            return Err(err);
        }
        Ok(())
    }

    fn apply_exact_locked(
        &self,
        state: &mut ArbiterState,
        desired_wired: Option<u64>,
        desired_cache: Option<u64>,
    ) -> Result<(), String> {
        let target_wired = desired_wired.or(state.initial_wired_limit);
        if let Some(target) = target_wired
            && state.current_wired_limit != Some(target)
        {
            let previous = self.backend.exchange_wired_limit(target)?;
            state.initial_wired_limit.get_or_insert(previous);
        }
        state.current_wired_limit = desired_wired;
        self.apply_cache_locked(state, desired_cache)
    }

    fn apply_lease_cache(&self, state: &mut ArbiterState, desired: Option<u64>) -> Result<(), String> {
        if let Some(target) = desired.or(state.initial_cache_limit)
            && state.current_cache_limit.is_none_or(|current| target < current)
        {
            self.backend.sync_all_streams()?;
            self.backend.clear_cache()?;
        }
        self.apply_cache_locked(state, desired)
    }

    fn apply_cache_locked(&self, state: &mut ArbiterState, desired_cache: Option<u64>) -> Result<(), String> {
        let target_cache = desired_cache.or(state.initial_cache_limit);
        if let Some(target) = target_cache
            && state.current_cache_limit != Some(target)
        {
            let previous = self.backend.exchange_cache_limit(target)?;
            state.initial_cache_limit.get_or_insert(previous);
        }
        state.current_cache_limit = desired_cache;
        Ok(())
    }
}

/// A wired and cache demand. Drop it after the resources it covers.
#[must_use]
pub struct WiredLease<'a, B: LimitBackend = MlxLimitBackend> {
    arbiter: &'a WiredLimitArbiter<B>,
    id: Option<WiredSlotId>,
    previous: (u64, u64),
}

impl<B: LimitBackend> WiredLease<'_, B> {
    pub fn previous_limits(&self) -> (u64, u64) {
        self.previous
    }

    pub fn set_cache_limit(&mut self, bytes: u64) -> Result<(), String> {
        let id = self.id.expect("active allocator lease");
        let mut state = self.arbiter.state.lock().unwrap_or_else(|err| err.into_inner());
        let slot = state.slots.get_mut(&id).ok_or("unknown wired arbiter slot")?;
        let previous = slot.demand.cache_limit_bytes.replace(bytes);
        let (_, cache) = state.aggregated();
        let result = self.arbiter.apply_lease_cache(&mut state, cache);
        if result.is_err() && let Some(slot) = state.slots.get_mut(&id) {
            slot.demand.cache_limit_bytes = previous;
        }
        result
    }

    /// Release explicitly. A failed fence leaves the lease available for retry.
    pub fn finish(&mut self) -> Result<UnloadBarrierSnapshot, String> {
        let id = self.id.expect("active allocator lease");
        let snapshot = self.arbiter.complete_unload_barrier(id)?;
        self.id = None;
        Ok(snapshot)
    }
}

impl<B: LimitBackend> Drop for WiredLease<'_, B> {
    fn drop(&mut self) {
        if let Some(id) = self.id.take()
            && let Err(error) = self.arbiter.retire_slot(id)
        {
            eprintln!("vesperforge: allocator lease release failed: {error}");
        }
    }
}

impl WiredLimitArbiter<MlxLimitBackend> {
    pub fn wired_lease(&self, bytes: u64) -> Result<WiredLease<'_>, String> {
        self.lease(WiredDemand { target_wired_bytes: Some(bytes), ..WiredDemand::default() })
    }

    pub fn cache_lease(&self, bytes: u64) -> Result<WiredLease<'_>, String> {
        self.lease(WiredDemand { cache_limit_bytes: Some(bytes), ..WiredDemand::default() })
    }


}

impl<B: LimitBackend> Drop for WiredLimitArbiter<B> {
    fn drop(&mut self) {
        if let Err(error) = self.restore_initial() {
            eprintln!("vesperforge: allocator limits could not be restored: {error}");
        }
    }
}

pub fn current_wired_limit() -> u64 {
    unsafe { vf_text_wired_limit() }
}

/// Synchronize current-thread Metal streams and release idle MLX allocator buffers
/// without purging thread-local readout or decoder caches held by active text lanes.
pub fn sync_and_clear_device_cache() {
    // SAFETY: `vf_mlx_synchronize_and_clear_cache` synchronizes current-thread streams
    // and clears idle MLX allocator buffers without touching active TLS readout state.
    unsafe {
        vf_mlx_synchronize_and_clear_cache();
    }
}

unsafe extern "C" {
    fn vf_text_wired_limit() -> u64;
    fn vf_text_wired_exchange(requested: u64, previous: *mut u64) -> bool;
    fn vf_bench_exchange_cache_limit(bytes: u64, previous: *mut u64) -> bool;
    fn vf_device_purge_tls_caches();
    fn vf_device_sync_all_streams() -> bool;
    fn vf_device_clear_cache() -> bool;
    fn vf_device_clear_thread_streams();
    fn vf_mlx_synchronize_and_clear_cache();
    fn vf_mlx_memory(active: *mut u64, peak: *mut u64, cache: *mut u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockBackend {
        events: Mutex<Vec<String>>,
        wired: Mutex<u64>,
        cache: Mutex<u64>,
        fail_sync: Mutex<bool>,
        fail_cache: Mutex<bool>,
    }

    impl MockBackend {
        fn new(initial_wired: u64, initial_cache: u64) -> Self {
            Self {
                events: Mutex::new(Vec::new()),
                wired: Mutex::new(initial_wired),
                cache: Mutex::new(initial_cache),
                fail_sync: Mutex::new(false),
                fail_cache: Mutex::new(false),
            }
        }

        fn take_events(&self) -> Vec<String> {
            std::mem::take(&mut *self.events.lock().unwrap())
        }
    }

    impl LimitBackend for MockBackend {
        fn exchange_wired_limit(&self, requested: u64) -> Result<u64, String> {
            let mut wired = self.wired.lock().unwrap();
            let prev = *wired;
            *wired = requested;
            self.events.lock().unwrap().push(format!("wired:{requested}"));
            Ok(prev)
        }

        fn exchange_cache_limit(&self, requested: u64) -> Result<u64, String> {
            if *self.fail_cache.lock().unwrap() {
                self.events.lock().unwrap().push("cache_fail".into());
                return Err("cache failed".into());
            }
            let mut cache = self.cache.lock().unwrap();
            let prev = *cache;
            *cache = requested;
            self.events.lock().unwrap().push(format!("cache:{requested}"));
            Ok(prev)
        }

        fn purge_tls_caches(&self) {
            self.events.lock().unwrap().push("purge_tls".into());
        }

        fn sync_all_streams(&self) -> Result<(), String> {
            if *self.fail_sync.lock().unwrap() {
                self.events.lock().unwrap().push("sync_fail".into());
                return Err("sync failed".into());
            }
            self.events.lock().unwrap().push("sync_all".into());
            Ok(())
        }

        fn clear_cache(&self) -> Result<(), String> {
            self.events.lock().unwrap().push("clear_cache".into());
            Ok(())
        }

        fn memory_counters(&self) -> Option<UnloadBarrierSnapshot> {
            self.events.lock().unwrap().push("sample".into());
            Some(UnloadBarrierSnapshot::default())
        }
    }

    #[test]
    fn temporary_vision_demand_settles_to_other_live_slots_after_a_fence() {
        let arbiter = WiredLimitArbiter::with_backend(MockBackend::new(10, 4), None, None);
        let demand = |bytes| WiredDemand {
            resident_wired_bytes: bytes,
            ..WiredDemand::default()
        };
        let text = arbiter.acquire_slot(demand(20)).unwrap();
        let _other = arbiter.acquire_slot(demand(30)).unwrap();
        arbiter.update_slot(text, demand(84)).unwrap();
        assert_eq!(arbiter.current_limits().0, Some(114));
        arbiter.update_slot(text, demand(20)).unwrap();
        assert_eq!(arbiter.current_limits().0, Some(114));
        arbiter.settle_wired_limit().unwrap();
        assert_eq!(arbiter.current_limits().0, Some(50));
        assert_eq!(*arbiter.backend.wired.lock().unwrap(), 50);
        assert!(arbiter.backend.events.lock().unwrap().ends_with(&[
            "sync_all".to_owned(), "clear_cache".to_owned(), "wired:50".to_owned(),
        ]));
    }

    #[test]
    fn cache_ceiling_respects_the_initial_limit_and_other_leases() {
        for baseline in [0, 2, 8] {
            let arbiter = WiredLimitArbiter::with_backend(MockBackend::new(10, baseline), None, None);
            let ceiling = arbiter.lease_with_ceiling(WiredDemand {
                cache_limit_bytes: Some(4),
                ..WiredDemand::default()
            }, true).unwrap();
            assert_eq!(*arbiter.backend.cache.lock().unwrap(), baseline.min(4));
            let temporary = arbiter.lease(WiredDemand {
                cache_limit_bytes: Some(1),
                ..WiredDemand::default()
            }).unwrap();
            assert_eq!(*arbiter.backend.cache.lock().unwrap(), 1);
            drop(temporary);
            assert_eq!(*arbiter.backend.cache.lock().unwrap(), baseline.min(4));
            drop(ceiling);
            assert_eq!(*arbiter.backend.cache.lock().unwrap(), baseline);
        }
    }

    #[test]
    fn terminal_release_drops_demand_and_keeps_limits_after_fence_failure() {
        let arbiter = WiredLimitArbiter::with_backend(MockBackend::new(10, 8), None, None);
        let demand = WiredDemand { target_wired_bytes: Some(20), ..WiredDemand::default() };
        let mut lease = arbiter.lease(demand).unwrap();
        *arbiter.backend.fail_sync.lock().unwrap() = true;
        assert!(lease.finish().is_err());
        assert_eq!(arbiter.active_slot_count(), 1);
        drop(lease);
        assert_eq!(arbiter.active_slot_count(), 0);
        assert_eq!(*arbiter.backend.wired.lock().unwrap(), 20);
        *arbiter.backend.fail_sync.lock().unwrap() = false;
        arbiter.restore_initial().unwrap();
        assert_eq!(*arbiter.backend.wired.lock().unwrap(), 10);
    }

    #[test]
    fn cache_lease_relaxation_does_not_drain_streams() {
        let arbiter = WiredLimitArbiter::with_backend(MockBackend::new(10, 8), None, None);
        let lease = arbiter.lease(WiredDemand {
            cache_limit_bytes: Some(2),
            ..WiredDemand::default()
        }).unwrap();
        arbiter.backend.take_events();
        drop(lease);
        assert_eq!(arbiter.backend.take_events(), ["cache:8"]);
    }

    #[test]
    fn concurrent_leases_restore_only_their_own_demands() {
        let arbiter = WiredLimitArbiter::with_backend(MockBackend::new(10, 8), None, None);
        let demand = |wired, cache| WiredDemand {
            resident_wired_bytes: wired,
            cache_limit_bytes: Some(cache),
            ..WiredDemand::default()
        };
        let first = arbiter.lease(demand(20, 4)).unwrap();
        std::thread::scope(|scope| {
            let (ready, ready_rx) = std::sync::mpsc::channel();
            let (release, release_rx) = std::sync::mpsc::channel();
            let arbiter = &arbiter;
            scope.spawn(move || {
                let _second = arbiter.lease(demand(30, 2)).unwrap();
                ready.send(()).unwrap();
                let _ = release_rx.recv();
            });
            ready_rx.recv().unwrap();
            assert_eq!(arbiter.current_limits(), (Some(50), Some(2)));
            drop(first);
            assert_eq!(arbiter.current_limits(), (Some(30), Some(2)));
            release.send(()).unwrap();
        });
        assert_eq!(arbiter.active_slot_count(), 0);
        assert_eq!(*arbiter.backend.wired.lock().unwrap(), 10);
        assert_eq!(*arbiter.backend.cache.lock().unwrap(), 8);
    }

    #[test]
    fn wired_arbiter_aggregates_orders_fence_before_lower_and_restores_initial() {
        let gib = 1_u64 << 30;
        let backend = MockBackend::new(10 * gib, 8 * gib);
        {
            let arbiter = WiredLimitArbiter::with_backend(backend, Some(64 * gib), None);
            let slot_a = arbiter
                .acquire_slot(WiredDemand {
                    resident_wired_bytes: 20 * gib,
                    target_wired_bytes: None,
                    cache_limit_bytes: Some(4 * gib),
                })
                .unwrap();
            assert_eq!(arbiter.current_limits(), (Some(20 * gib), Some(4 * gib)));
            assert_eq!(
                arbiter.backend.take_events(),
                vec![
                    format!("wired:{}", 20 * gib),
                    "sync_all".to_string(),
                    "clear_cache".to_string(),
                    format!("cache:{}", 4 * gib),
                ]
            );

            // Second co-resident model raises wired sum to 50 GiB and tightens cache to 2 GiB.
            let slot_b = arbiter
                .acquire_slot(WiredDemand {
                    resident_wired_bytes: 30 * gib,
                    target_wired_bytes: None,
                    cache_limit_bytes: Some(2 * gib),
                })
                .unwrap();
            assert_eq!(arbiter.current_limits(), (Some(50 * gib), Some(2 * gib)));
            assert_eq!(
                arbiter.backend.take_events(),
                vec![
                    format!("wired:{}", 50 * gib),
                    "sync_all".to_string(),
                    "clear_cache".to_string(),
                    format!("cache:{}", 2 * gib),
                ]
            );

            // Unload slot_b: purge -> sync_all -> clear_cache -> sample BEFORE lowering wired / relaxing cache.
            arbiter.complete_unload_barrier(slot_b).unwrap();
            assert_eq!(arbiter.current_limits(), (Some(20 * gib), Some(4 * gib)));
            assert_eq!(
                arbiter.backend.take_events(),
                vec![
                    "purge_tls".to_string(),
                    "sync_all".to_string(),
                    "clear_cache".to_string(),
                    "sample".to_string(),
                    format!("wired:{}", 20 * gib),
                    format!("cache:{}", 4 * gib),
                ]
            );

            // Unload slot_a: restores initial process wired (10 GiB) and cache (8 GiB) after fence.
            arbiter.complete_unload_barrier(slot_a).unwrap();
            assert_eq!(arbiter.current_limits(), (None, None));
            assert_eq!(*arbiter.backend.wired.lock().unwrap(), 10 * gib);
            assert_eq!(*arbiter.backend.cache.lock().unwrap(), 8 * gib);
        }
    }

    #[test]
    fn qwen4_moe_automatic_wired_pool_is_shared_and_respects_a_device_cap() {
        use crate::{engram_stream::StreamMode, load_policy};
        let gib = 1u64 << 30;
        let limits = [224 * gib, 232 * gib, 1, 0];
        let plan = load_policy::plan_text_wired(&[], limits, 256 * gib, 35 * gib, 0, 1).unwrap();
        let target = plan.selected().0;
        assert_eq!(target, 208 * gib);
        for (cap, shared, second_resident) in [(None, 208, 80), (Some(75 * gib), 75, 30)] {
            let arbiter = WiredLimitArbiter::with_backend(MockBackend::new(10 * gib, 8 * gib), cap, None);
            let first = arbiter.acquire_slot(WiredDemand {
                resident_wired_bytes: 35 * gib, target_wired_bytes: Some(target), cache_limit_bytes: None,
            }).unwrap();
            let second = arbiter.acquire_slot(WiredDemand {
                resident_wired_bytes: 30 * gib, target_wired_bytes: None, cache_limit_bytes: None,
            }).unwrap();
            let pool = arbiter.current_limits().0.unwrap();
            assert_eq!(pool, shared * gib);
            let placed = load_policy::resident_after_streaming(
                80 * gib, 50 * gib, StreamMode::Auto, 1, Some(limits), pool,
            );
            assert_eq!(placed, second_resident * gib);
            arbiter.update_slot(second, WiredDemand {
                resident_wired_bytes: placed, target_wired_bytes: None, cache_limit_bytes: None,
            }).unwrap();
            assert_eq!(arbiter.current_limits().0, Some(pool));
            arbiter.complete_unload_barrier(first).unwrap();
            assert_eq!(arbiter.current_limits().0, Some(placed));
            arbiter.complete_unload_barrier(second).unwrap();
            assert_eq!(arbiter.active_slot_count(), 0);
            assert_eq!(*arbiter.backend.wired.lock().unwrap(), 10 * gib);
        }
    }

    #[test]
    fn wired_arbiter_retains_slot_and_limits_when_barrier_sync_fails() {
        let gib = 1_u64 << 30;
        let backend = MockBackend::new(8 * gib, 8 * gib);
        let arbiter = WiredLimitArbiter::with_backend(backend, Some(64 * gib), None);
        let slot = arbiter
            .acquire_slot(WiredDemand {
                resident_wired_bytes: 24 * gib,
                target_wired_bytes: None,
                cache_limit_bytes: Some(2 * gib),
            })
            .unwrap();
        *arbiter.backend.fail_sync.lock().unwrap() = true;
        assert!(arbiter.complete_unload_barrier(slot).is_err());
        assert_eq!(arbiter.active_slot_count(), 1);
        assert_eq!(arbiter.current_limits(), (Some(24 * gib), Some(2 * gib)));
        assert_eq!(*arbiter.backend.wired.lock().unwrap(), 24 * gib);
        assert_eq!(*arbiter.backend.cache.lock().unwrap(), 2 * gib);
        *arbiter.backend.fail_sync.lock().unwrap() = false;
        arbiter.restore_initial().unwrap();
        assert_eq!(arbiter.active_slot_count(), 0);
        assert_eq!(*arbiter.backend.wired.lock().unwrap(), 8 * gib);
        assert_eq!(*arbiter.backend.cache.lock().unwrap(), 8 * gib);
    }

    #[test]
    fn wired_arbiter_rolls_back_partial_limits_and_state_on_tighten_failure() {
        let gib = 1_u64 << 30;
        let backend = MockBackend::new(10 * gib, 8 * gib);
        let arbiter = WiredLimitArbiter::with_backend(backend, Some(64 * gib), Some(6 * gib));

        // 1. acquire_slot fails at cache exchange after raising wired: rolls back both wired and slot.
        *arbiter.backend.fail_cache.lock().unwrap() = true;
        assert!(
            arbiter
                .acquire_slot(WiredDemand {
                    resident_wired_bytes: 20 * gib,
                    target_wired_bytes: None,
                    cache_limit_bytes: Some(4 * gib),
                })
                .is_err()
        );
        assert_eq!(arbiter.active_slot_count(), 0);
        assert_eq!(arbiter.current_limits(), (None, None));
        assert_eq!(*arbiter.backend.wired.lock().unwrap(), 10 * gib);

        // 2. configure & set_default_cache_limit restore previous config fields on failure.
        assert!(arbiter.configure(Some(32 * gib), Some(3 * gib)).is_err());
        assert!(arbiter.set_default_cache_limit(2 * gib).is_err());
        *arbiter.backend.fail_cache.lock().unwrap() = false;

        // Establish a working slot (retains initial default cache limit 6 GiB, verifying configure rolled back).
        let slot = arbiter
            .acquire_slot(WiredDemand {
                resident_wired_bytes: 20 * gib,
                target_wired_bytes: None,
                cache_limit_bytes: None,
            })
            .unwrap();
        assert_eq!(arbiter.current_limits(), (Some(20 * gib), Some(6 * gib)));

        // 3. update_slot raises wired to 30 GiB then fails cache tighten: rolls back wired AND slot demand.
        *arbiter.backend.fail_cache.lock().unwrap() = true;
        assert!(
            arbiter
                .update_slot(
                    slot,
                    WiredDemand {
                        resident_wired_bytes: 30 * gib,
                        target_wired_bytes: None,
                        cache_limit_bytes: Some(2 * gib),
                    },
                )
                .is_err()
        );
        assert_eq!(arbiter.current_limits(), (Some(20 * gib), Some(6 * gib)));
        assert_eq!(*arbiter.backend.wired.lock().unwrap(), 20 * gib);
        *arbiter.backend.fail_cache.lock().unwrap() = false;

        // Completing barrier restores wired to 10 GiB and relaxes cache to default 6 GiB.
        arbiter.complete_unload_barrier(slot).unwrap();
        let wired_after = *arbiter.backend.wired.lock().unwrap();
        let cache_after = *arbiter.backend.cache.lock().unwrap();
        assert_eq!(wired_after, 10 * gib);
        assert_eq!(cache_after, 6 * gib);
        arbiter.restore_initial().unwrap();
        let cache_restored = *arbiter.backend.cache.lock().unwrap();
        assert_eq!(cache_restored, 8 * gib);
    }

    #[test]
    fn wired_arbiter_clears_active_limits_when_equal_to_initial_for_looser_slot() {
        let gib = 1_u64 << 30;
        let backend = MockBackend::new(20 * gib, 4 * gib);
        let arbiter = WiredLimitArbiter::with_backend(backend, Some(64 * gib), None);
        let slot_a = arbiter
            .acquire_slot(WiredDemand {
                resident_wired_bytes: 20 * gib,
                target_wired_bytes: None,
                cache_limit_bytes: Some(4 * gib),
            })
            .unwrap();
        assert_eq!(arbiter.current_limits(), (Some(20 * gib), Some(4 * gib)));

        // Unloading slot_a finds backend already at initial 20 GiB / 4 GiB and still clears state.
        arbiter.complete_unload_barrier(slot_a).unwrap();
        assert_eq!(arbiter.current_limits(), (None, None));

        // Next looser slot (12 GiB / 6 GiB) must track 12 GiB instead of staying locked at 20 GiB.
        let slot_b = arbiter
            .acquire_slot(WiredDemand {
                resident_wired_bytes: 12 * gib,
                target_wired_bytes: None,
                cache_limit_bytes: Some(6 * gib),
            })
            .unwrap();
        assert_eq!(arbiter.current_limits(), (Some(12 * gib), Some(6 * gib)));
        arbiter.complete_unload_barrier(slot_b).unwrap();
        assert_eq!(arbiter.current_limits(), (None, None));
    }

    #[test]
    fn admission_keeps_os_reserve_even_without_pending_allocations() {
        let budget = DualGateBudget {
            metal_cap_bytes: 100,
            policy_cap_bytes: 100,
            os_reserve_bytes: 20,
            max_active_lanes: 1,
        };
        for (pending, available, admitted) in [(0, 19, false), (0, 20, true), (1, 20, false), (1, 21, true)] {
            assert_eq!(budget.check_admission(0, 0, pending, available).is_ok(), admitted);
        }
    }

    #[test]
    fn host_memory_budget_scales_small_hosts_and_preserves_64g_plus() {
        let gib = 1_u64 << 30;
        let mib = 1_u64 << 20;
        let cases = [
            (7 * gib, 7 * 3 * gib / 16, 7 * gib - 7 * 3 * gib / 16, 7 * gib - 7 * 3 * gib / 16 - 1536 * mib),
            (16 * gib, 3 * gib, 13 * gib, 11 * gib + 512 * mib),
            (24 * gib, 4 * gib + 512 * mib, 19 * gib + 512 * mib, 18 * gib),
            (32 * gib, 6 * gib, 26 * gib, 24 * gib),
            (36 * gib, 6 * gib + 768 * mib, 29 * gib + 256 * mib, 27 * gib),
            (48 * gib, 8 * gib, 40 * gib, 37 * gib),
            (64 * gib, 8 * gib, 56 * gib, 52 * gib),
            (256 * gib, 16 * gib, 240 * gib, 236 * gib),
        ];
        let mut prev_metal = 0;
        let mut prev_policy = 0;
        for (host, os_reserve, policy_cap, metal_cap) in cases {
            let budget = DualGateBudget::for_host_memory(host);
            assert_eq!(budget.os_reserve_bytes, os_reserve, "host={host}");
            assert_eq!(budget.policy_cap_bytes, policy_cap, "host={host}");
            assert_eq!(budget.metal_cap_bytes, metal_cap, "host={host}");
            assert!(budget.metal_cap_bytes <= budget.policy_cap_bytes);
            assert_eq!(budget.policy_cap_bytes + budget.os_reserve_bytes, host);
            assert!(budget.metal_cap_bytes >= prev_metal, "non-monotonic metal_cap at host={host}");
            assert!(budget.policy_cap_bytes >= prev_policy, "non-monotonic policy_cap at host={host}");
            prev_metal = budget.metal_cap_bytes;
            prev_policy = budget.policy_cap_bytes;
        }
    }

    #[test]
    fn dual_gate_budget_clamps_metal_cap_to_device_working_set() {
        let gib = 1_u64 << 30;
        let working_set_64g = 55_662_788_608_u64;
        let cases = [
            (64 * gib, working_set_64g, working_set_64g),
            (64 * gib, 0, 52 * gib),
            (64 * gib, 60 * gib, 52 * gib),
            (256 * gib, 240 * gib, 236 * gib),
        ];
        for (host, recommended, expected_metal_cap) in cases {
            let base = DualGateBudget::for_host_memory(host);
            let mut clamped = base;
            clamped.clamp_metal_cap(recommended);
            assert_eq!(clamped.metal_cap_bytes, expected_metal_cap);
            assert_eq!(clamped.policy_cap_bytes, base.policy_cap_bytes);
            assert_eq!(clamped.os_reserve_bytes, base.os_reserve_bytes);
            assert!(clamped.metal_cap_bytes <= clamped.policy_cap_bytes);
        }
    }
}
